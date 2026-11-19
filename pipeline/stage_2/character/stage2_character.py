import os
import gc
import json
import sqlite3
import logging
import traceback
from typing import Tuple, Optional, List, Dict

import torch
import torch.nn.functional as F
import timm
from PIL import Image
from imgutils.generic import multilabel_timm_predict

from .classify_character_tags import classify_tags

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CharacterPipeline:
    """
    Stage 2 Pipeline: Analyzes anime/character crops using CAFormer Danbooru models.
    Extracts character names, classified physical traits, and L2-normalized visual embedding vectors.
    """

    def __init__(self,
                 model_id: str = "animetimm/caformer_b36.dbv4-full",
                 hf_cache_dir: Optional[str] = None,
                 db_path: Optional[str] = None,
                 device: str = "cpu",
                 character_thres: float = 0.25,
                 tags_thres: float = 0.2,
                 top_n_tags: int = 20
                 ):
        self.pipeline_name = "stage2_character_pipeline"

        self.model_id = model_id
        self.hf_cache_dir = hf_cache_dir
        self.db_path = db_path

        target_device = "cuda" if device in ("gpu", "cuda") and torch.cuda.is_available() else "cpu"
        self.device = torch.device(target_device)

        self.character_thres = character_thres
        self.tags_thres = tags_thres
        self.top_n_tags = top_n_tags

        # Initialize attributes to None so release_vram doesn't fail if called early
        self.vector_extractor = None
        self.img_transforms = None

        logger.info(f"Initializing Character Pipeline on {self.device}")
        self.load_model()

    def load_model(self) -> None:
        """Initializes the timm vector extractor and image transforms."""
        try:
            logger.info(f"Loading vision model: {self.model_id}")
            self.vector_extractor = timm.create_model(
                f"hf_hub:{self.model_id}",
                cache_dir=self.hf_cache_dir,
                pretrained=True,
                num_classes=0
            ).to(self.device).eval()

            data_config = timm.data.resolve_model_data_config(self.vector_extractor)
            self.img_transforms = timm.data.create_transform(**data_config, is_training=False)
            logger.info("Model and transforms loaded successfully.")

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.release_vram()
            raise e

    def release_vram(self) -> None:
        """Safely unloads the model and clears CUDA cache to free up VRAM."""
        try:
            logger.info("Releasing Stage 2B Character VRAM...")

            if hasattr(self, "vector_extractor") and self.vector_extractor is not None:
                del self.vector_extractor
                self.vector_extractor = None

            if hasattr(self, "img_transforms") and self.img_transforms is not None:
                del self.img_transforms
                self.img_transforms = None

            gc.collect()

            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception as e:
                    logger.error(f"CUDA empty cache error: {e}")
                    logger.debug(traceback.format_exc())

            logger.info("Stage 2B Character VRAM release complete.")

        except Exception as e:
            logger.error(f"Error releasing VRAM: {e}")
            logger.debug(traceback.format_exc())

    def process_image(self,
                      detection_id: int,
                      crop_pil: Image.Image
                      ) -> Tuple[List[str], Dict[str, List[str]], List[float]]:
        """
        Analyzes a character crop to extract character names, classified Danbooru tags,
        and an L2-normalized CAFormer visual embedding vector.
        Returns: (character_names, classified_tags_dict, caformer_vector)
        """
        if self.vector_extractor is None or self.img_transforms is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        crop_rgb = crop_pil.convert("RGB")

        # PASS 1: Extract Danbooru Tags
        general_tags, character_tags, rating_tags = multilabel_timm_predict(
            image=crop_rgb,
            repo_id=self.model_id,
            fmt=('general', 'character', 'rating'),
            thresholds=self.character_thres,
            use_tag_thresholds=self.tags_thres
        )

        # Clamped confidence lookup map to satisfy SQLite CHECK(0.0 <= confidence <= 1.0)
        tag_scores: Dict[str, float] = {
            tag: round(float(max(0.0, min(1.0, score))), 4)
            for tag, score in {**general_tags, **character_tags, **rating_tags}.items()
        }

        # Sort character and general tags by confidence descending
        character_names = [
            tag for tag, _ in sorted(character_tags.items(), key=lambda x: x[1], reverse=True)
        ]

        # Only generate unknown_character_{id} placeholder when persisting to DB for HITL
        if character_names:
            final_names = character_names
        elif self.db_path:
            final_names = [f"unknown_character_{detection_id}"]
        else:
            final_names = []

        top_general = [
            tag for tag, _ in sorted(general_tags.items(), key=lambda x: x[1], reverse=True)[:self.top_n_tags]
        ]
        classified_tags_dict, unclassified_tags_list = classify_tags(top_general)
        classified_tags_dict = dict(classified_tags_dict)

        if unclassified_tags_list:
            classified_tags_dict['Unclassified'] = unclassified_tags_list

        if rating_tags:
            top_rating = max(rating_tags.items(), key=lambda x: x[1])[0]
            classified_tags_dict['rating'] = [top_rating]

        # PASS 2: Extract L2-Normalized Visual Embedding Vector
        with torch.no_grad():
            input_tensor = self.img_transforms(crop_rgb).unsqueeze(0).to(self.device)
            embedding = self.vector_extractor(input_tensor)
            embedding = F.normalize(embedding, p=2, dim=-1)
            vector_list = embedding.squeeze(0).cpu().tolist()

        # PASS 3: Persist to SQLite in a single transaction (Store Mode only)
        if self.db_path:
            self.save_character_data(
                detection_id=detection_id,
                character_names=final_names,
                classified_tags=classified_tags_dict,
                caformer_vector=vector_list,
                tag_scores=tag_scores
            )

        logger.info(f"Detection {detection_id} processed. Names: {final_names}, Tags: {classified_tags_dict}")
        return final_names, classified_tags_dict, vector_list

    def _get_or_create_tag(self,
                           cursor: sqlite3.Cursor,
                           tag_name: str,
                           tag_type: str) -> int:
        """Inserts a tag if it doesn't exist and returns its tag_id."""
        cursor.execute(
            "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
            (tag_name, tag_type)
        )
        cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (tag_name,))
        result = cursor.fetchone()

        if not result:
            raise RuntimeError(f"Database error: Could not retrieve tag_id for {tag_name}")

        return result[0]

    def save_character_data(self,
                            detection_id: int,
                            character_names: List[str],
                            classified_tags: Dict[str, List[str]],
                            caformer_vector: Optional[List[float]],
                            tag_scores: Optional[Dict[str, float]] = None,
                            default_confidence: float = 1.0
                            ) -> None:
        """
        Saves the complete Stage 2 character data for a given crop in a single ACID transaction,
        storing the true per-tag confidence score for every character name and trait tag.
        """
        if not self.db_path:
            return

        scores = tag_scores or {}

        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")

            # 1. Update the CAFormer vector
            if caformer_vector is not None:
                vector_json = json.dumps(caformer_vector)
                cursor.execute(
                    "UPDATE detections SET caformer_vector = ? WHERE detection_id = ?",
                    (vector_json, detection_id)
                )

            mappings_to_insert = []

            # 2. Process Character Identity Tags
            for name in character_names:
                char_tag_id = self._get_or_create_tag(cursor, name, "character_name")
                conf = scores.get(name, default_confidence)
                mappings_to_insert.append(
                    (detection_id, char_tag_id, self.pipeline_name, conf)
                )

            # 3. Process Classified Appearance & Rating Tags
            for category, tags in classified_tags.items():
                for tag in tags:
                    tag_id = self._get_or_create_tag(cursor, tag, category)
                    conf = scores.get(tag, default_confidence)
                    mappings_to_insert.append(
                        (detection_id, tag_id, self.pipeline_name, conf)
                    )

            # 4. Batch Insert
            if mappings_to_insert:
                cursor.executemany(
                    """
                    INSERT OR REPLACE INTO detection_tag_mapping
                    (detection_id, tag_id, pipeline_src, confidence)
                    VALUES (?, ?, ?, ?)
                    """,
                    mappings_to_insert
                )

    def __del__(self):
        """Ensures VRAM is released when the object is destroyed."""
        self.release_vram()

# EXAMPLE 
if __name__ == '__main__':
    # Configuration
    config = dotenv_values(".env")
    hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')
    
    image_dir = config.get('IMAGES', '.')
    sample_image = os.path.join('cropped', 'sample12_crop_5_automobile_con_0.53.png')
    image_path = os.path.join(image_dir, sample_image)
    
    db_path = config.get('DB_DIR')
    db_path  = os.path.join(db_path, "image_pipeline.db")

    device_type = "cuda" if torch.cuda.is_available() else "cpu"

    # Initialize the pipeline class
    pipeline = CharacterPipeline(
        model_id="animetimm/caformer_b36.dbv4-full",
        hf_cache_dir=hf_custom_cache_dir,
        db_path=None, #  none for skipping dbms updates 
        device=device_type
    )

    # Process an image
    if os.path.exists(image_path):
        image = Image.open(image_path).convert("RGB")
        pipeline.process_crop(detection_id=1, crop_pil=image)
    else:
        logger.error(f"Image not found at {image_path}")

    input("before del")
    
    del pipeline
    input("after del")