import os
import gc
import json
import sqlite3
import logging
import traceback
from typing import Tuple, Optional, List

import torch
import timm
from PIL import Image
from dotenv import dotenv_values
from imgutils.generic import multilabel_timm_predict

from .classify_character_tags import classify_tags

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class CharacterPipeline:
    """
    Pipeline for analyzing anime/character crops using CAFormer Danbooru models.
    Extracts character names, physical traits, and visual embedding vectors.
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
        self.pipline_name = "stage2_character_pipeline"

        self.model_id = model_id
        self.hf_cache_dir = hf_cache_dir
        self.db_path = db_path
        self.device = torch.device(device)
        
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
            logger.info("Releasing VRAM...")
            
            # Delete model and transforms if they exist
            if hasattr(self, "vector_extractor") and self.vector_extractor is not None:
                del self.vector_extractor
                self.vector_extractor = None
                
            if hasattr(self, "img_transforms") and self.img_transforms is not None:
                del self.img_transforms
                self.img_transforms = None

            # Force garbage collection
            gc.collect()

            # Clear CUDA cache if applicable
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect() # Clears memory used by multiprocessing, if any
                except Exception as e:
                    logger.error(f"CUDA empty cache error: {e}")
                    logger.debug(traceback.format_exc())
                    
            logger.info("VRAM release complete.")
            
        except Exception as e:
            logger.error(f"Error releasing VRAM: {e}")
            logger.debug(traceback.format_exc())

    def process_image(self, detection_id: int, crop_pil: Image.Image) -> Tuple[str, str]:
        """
        Analyzes an image crop to extract text tags and a visual embedding vector.
        """
        if self.vector_extractor is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        # PASS 1: Extract Text Tags
        general_tags, character_tags, rating_tags = multilabel_timm_predict(
                                                                    image=crop_pil,
                                                                    repo_id=self.model_id,
                                                                    fmt=('general', 'character', 'rating'),
                                                                    thresholds=self.character_thres,
                                                                    use_tag_thresholds=self.tags_thres
                                                                )
        # Create a master lookup dictionary for all confidence scores
        tag_scores = {**general_tags, **character_tags, **rating_tags}

        # print(general_tags)
        # print(character_tags)
        # print(rating_tags)

        character_names = [tag for tag in character_tags.keys()]
        final_names = character_names if character_names else [f"unknown_character_{detection_id}"] # Append the specific detection_id if no known character is found

        top_general = list(general_tags.keys())[:self.top_n_tags]
        classified_tags_dict, unclassified_tags_list = classify_tags(top_general)

        # Cast back to a standard dictionary to remove the defaultdict wrapper
        classified_tags_dict = dict(classified_tags_dict)
        
        # Merge unclassified back under an 'Other' or 'Unclassified' key if you want them saved
        if unclassified_tags_list:
            classified_tags_dict['Unclassified'] = unclassified_tags_list

        if list(rating_tags.keys())[:1]:
            classified_tags_dict['rating'] = list(rating_tags.keys())[:1]

        # PASS 2: Extract Visual Embedding Vector
        with torch.no_grad():
            input_tensor = self.img_transforms(crop_pil).unsqueeze(0).to(self.device)
            embedding = self.vector_extractor(input_tensor)
            vector_list = embedding.squeeze().cpu().tolist()

        # PASS 3: Update Database
        if self.db_path:
            # Instead of a flat string, you can now iterate through your classified dict
            # This allows ALICE to map 'tag_type' precisely!
            for category, tags_in_cat in classified_tags_dict.items():
                for tag in tags_in_cat:
                    # Fetch the real confidence score from the master dictionary
                    real_confidence = tag_scores.get(tag, 1.0)
                    self.save_character_data(detection_id=detection_id,
                                             character_names=final_names,
                                             classified_tags=classified_tags_dict,
                                             caformer_vector=vector_list,
                                             confidence=real_confidence  # Pass real confidence
                                             )
        logger.info(f"Detection {detection_id} processed. Name: '{final_names}', Tags : {classified_tags_dict}")
        return final_names, classified_tags_dict

    def _get_or_create_tag(self, 
                           cursor: sqlite3.Cursor, 
                           tag_name: str, 
                           tag_type: str) -> int:
        """
        Helper function: Inserts a tag if it doesn't exist, and returns its tag_id.
        """
        # Insert the tag (ignores if tag_name already exists due to UNIQUE constraint)
        cursor.execute(
            "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
            (tag_name, tag_type)
        )
        
        # Fetch the tag_id (whether it was just inserted or already existed)
        cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (tag_name,))
        result = cursor.fetchone()
        
        if not result:
            raise RuntimeError(f"Database error: Could not retrieve tag_id for {tag_name}")
            
        return result[0]
    
    def save_character_data(self, 
                            detection_id: int, 
                            character_names: List[str],  # Changed from str to List[str]
                            classified_tags: dict, 
                            caformer_vector: Optional[List[float]],
                            confidence: float = 1.0
                        ) -> None:
        """
        Saves the complete Stage 2 character data for a given crop in a single transaction.
        """
        if not self.db_path:
            return

        with sqlite3.connect(self.db_path) as conn:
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

            # 2. Process Character Identity Tags (Fix: Loop through the list)
            for name in character_names:
                char_tag_id = self._get_or_create_tag(cursor, name, "character_name")
                mappings_to_insert.append(
                    (detection_id, char_tag_id, self.pipline_name, confidence)
                )

            # 3. Process all Classified Appearance Tags
            for category, tags in classified_tags.items():
                for tag in tags:
                    tag_id = self._get_or_create_tag(cursor, tag, category)
                    mappings_to_insert.append(
                        (detection_id, tag_id, self.pipline_name, confidence)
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
        # Note: 'with sqlite3.connect' automatically calls conn.commit() here on success.
    
    def _update_database(
                        self, 
                        detection_id: int, 
                        label: str, 
                        tag_type: str, 
                        caformer_vector: Optional[List[float]],
                        confidence: float = 1.0
                    ) -> None:
        """Handles SQLite database insertions for tags and character vectors."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")

            # Update ONLY the caformer_vector column
            if caformer_vector is not None:
                vector_json = json.dumps(caformer_vector)
                cursor.execute(
                    "UPDATE detections SET caformer_vector = ? WHERE detection_id = ?",
                    (vector_json, detection_id)
                )

            # Insert tag and mapping logic remains the same
            cursor.execute(
                "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
                (label, tag_type)
            )
            
            cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (label,))
            tag_id = cursor.fetchone()[0]

            cursor.execute(
                """
                INSERT OR REPLACE INTO detection_tag_mapping 
                (detection_id, tag_id, pipeline_src, confidence) 
                VALUES (?, ?, ?, ?)
                """,
                (detection_id, tag_id, "stage2_caformer_dbv4", confidence)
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