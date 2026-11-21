import os
import gc
import csv
import json
import sqlite3
import logging
import traceback
from typing import Tuple, Optional, List, Dict, Any

import torch
import torch.nn.functional as F
import timm
from PIL import Image
from huggingface_hub import hf_hub_download

from .classify_character_tags import classify_tags

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CharacterPipeline:
    """
    Optimized Stage 2 Pipeline: Analyzes anime/character crops using CAFormer Danbooru models.
    Extracts character names, classified physical traits, and L2-normalized 768-D visual embeddings
    in a SINGLE batched FP16 GPU forward pass (eliminating duplicate model loading).
    """

    def __init__(self,
                 model_id: str = "animetimm/caformer_b36.dbv4-full",
                 hf_cache_dir: Optional[str] = None,
                 db_path: Optional[str] = None,
                 device: str = "cuda",
                 character_thres: float = 0.25,
                 tags_thres: float = 0.2,
                 top_n_tags: int = 20,
                 use_fp16: bool = True,
                 batch_size: int = 8
                 ):
        self.pipeline_name = "stage2_character_pipeline"

        self.model_id = model_id
        self.hf_cache_dir = hf_cache_dir
        self.db_path = db_path

        target_device = "cuda" if device in ("gpu", "cuda") and torch.cuda.is_available() else "cpu"
        self.device = torch.device(target_device)
        self.use_fp16 = bool(use_fp16 and self.device.type == "cuda")
        self.batch_size = max(1, int(batch_size))

        self.character_thres = character_thres
        self.tags_thres = tags_thres
        self.top_n_tags = top_n_tags

        self.model = None
        self.img_transforms = None
        self._single_pass_enabled: bool = False
        self._tag_names: List[str] = []
        self._tag_categories: List[int] = []
        self._tag_best_thresholds: Optional[List[float]] = None

        logger.info(f"Initializing Character Pipeline on {self.device} (fp16={self.use_fp16})")
        self.load_model()

    def _load_selected_tags_csv(self) -> bool:
        """Loads Danbooru tag vocabulary from local HuggingFace cache for single-pass GPU tagging."""
        csv_path = None
        for cache_candidate in (self.hf_cache_dir, None):
            try:
                csv_path = hf_hub_download(
                    repo_id=self.model_id,
                    filename="selected_tags.csv",
                    cache_dir=cache_candidate,
                    local_files_only=True
                )
                if csv_path and os.path.exists(csv_path):
                    break
            except Exception:
                continue

        if not csv_path or not os.path.exists(csv_path):
            return False

        names: List[str] = []
        cats: List[int] = []
        best_thrs: List[float] = []
        has_best_thr = True

        cat_name_map = {"general": 0, "character": 4, "rating": 9}

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                name = (row.get("name") or "").strip()
                raw_cat = (row.get("category") or "0").strip().lower()
                if raw_cat in cat_name_map:
                    cat_id = cat_name_map[raw_cat]
                else:
                    try:
                        cat_id = int(raw_cat)
                    except ValueError:
                        cat_id = 0

                names.append(name)
                cats.append(cat_id)

                raw_thr = row.get("best_threshold") or row.get("threshold")
                if raw_thr is not None and raw_thr != "":
                    try:
                        best_thrs.append(float(raw_thr))
                    except ValueError:
                        has_best_thr = False
                else:
                    has_best_thr = False

        if not names:
            return False

        self._tag_names = names
        self._tag_categories = cats
        self._tag_best_thresholds = best_thrs if (has_best_thr and len(best_thrs) == len(names)) else None
        return True

    def load_model(self) -> None:
        """Initializes the unified timm CAFormer model (head + backbone) and transforms."""
        try:
            tags_loaded = self._load_selected_tags_csv()
            logger.info(f"Loading CAFormer model: {self.model_id} (single_pass_csv={tags_loaded})")

            # Keep classifier head when CSV is available so 1 forward pass yields BOTH vector & tags
            create_kwargs: Dict[str, Any] = {
                "cache_dir": self.hf_cache_dir,
                "pretrained": True,
            }
            if not tags_loaded:
                create_kwargs["num_classes"] = 0

            self.model = timm.create_model(
                f"hf_hub:{self.model_id}",
                **create_kwargs
            ).to(self.device).eval()

            data_config = timm.data.resolve_model_data_config(self.model)
            self.img_transforms = timm.data.create_transform(**data_config, is_training=False)

            num_classes = getattr(self.model, "num_classes", 0)
            self._single_pass_enabled = bool(tags_loaded and num_classes == len(self._tag_names))

            if self._single_pass_enabled:
                logger.info(f"CharacterPipeline unified single-pass GPU mode active ({num_classes} tags).")
            else:
                logger.warning(
                    "selected_tags.csv unavailable or mismatched; falling back to imgutils for tags "
                    "(embeddings still run batched in FP16 on GPU)."
                )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.release_vram()
            raise e

    def release_vram(self) -> None:
        """Safely unloads the model and clears CUDA cache to free up VRAM."""
        try:
            logger.info("Releasing Stage 2B Character VRAM...")
            if hasattr(self, "model") and self.model is not None:
                del self.model
                self.model = None
            if hasattr(self, "img_transforms") and self.img_transforms is not None:
                del self.img_transforms
                self.img_transforms = None
            self._tag_names.clear()
            self._tag_categories.clear()
            self._tag_best_thresholds = None
            self._single_pass_enabled = False

            gc.collect()
            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception as e:
                    logger.error(f"CUDA empty cache error: {e}")
            logger.info("Stage 2B Character VRAM release complete.")
        except Exception as e:
            logger.error(f"Error releasing VRAM: {e}")
            logger.debug(traceback.format_exc())

    def _extract_768d_embeddings(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Extracts the exact 768-D L2-normalized backbone embedding matching num_classes=0
        without executing the classification MLP.
        """
        if hasattr(self.model, "head") and hasattr(self.model.head, "global_pool"):
            pooled = self.model.head.global_pool(feats)
            if hasattr(self.model.head, "norm") and self.model.head.norm is not None:
                pooled = self.model.head.norm(pooled)
            if hasattr(self.model.head, "flatten") and self.model.head.flatten is not None:
                pooled = self.model.head.flatten(pooled)
            else:
                pooled = pooled.flatten(1)
        else:
            pooled = self.model.forward_head(feats, pre_logits=True)
        return F.normalize(pooled.float(), p=2, dim=-1)

    def _decode_probs_to_tags(self, probs_1d: torch.Tensor) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
        """Decodes a 1-D sigmoid probability vector into (general, character, rating) dicts."""
        general_tags: Dict[str, float] = {}
        character_tags: Dict[str, float] = {}
        rating_tags: Dict[str, float] = {}

        # Filter candidates above the lowest possible threshold on CPU/NumPy fast
        min_thr = min(self.character_thres, self.tags_thres)
        candidate_indices = torch.nonzero(probs_1d >= min_thr, as_tuple=False).squeeze(-1).tolist()
        probs_list = probs_1d.tolist()

        for idx in candidate_indices:
            score = float(probs_list[idx])
            cat = self._tag_categories[idx]
            name = self._tag_names[idx]

            if cat == 4:  # character
                if score >= self.character_thres:
                    character_tags[name] = score
            elif cat == 9:  # rating
                rating_tags[name] = score
            elif cat == 0:  # general
                thr = self.tags_thres
                if score >= thr:
                    general_tags[name] = score

        # Ensure at least one rating tag is captured (top-1 among the 4 rating indices)
        if not rating_tags:
            for idx, cat in enumerate(self._tag_categories):
                if cat == 9:
                    rating_tags[self._tag_names[idx]] = float(probs_list[idx])

        return general_tags, character_tags, rating_tags

    def _package_tag_results(self,
                             detection_id: int,
                             general_tags: Dict[str, float],
                             character_tags: Dict[str, float],
                             rating_tags: Dict[str, float]
                             ) -> Tuple[List[str], Dict[str, List[str]], Dict[str, float]]:
        tag_scores: Dict[str, float] = {
            tag: round(float(max(0.0, min(1.0, score))), 4)
            for tag, score in {**general_tags, **character_tags, **rating_tags}.items()
        }

        character_names = [
            tag for tag, _ in sorted(character_tags.items(), key=lambda x: x[1], reverse=True)
        ]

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

        return final_names, classified_tags_dict, tag_scores

    def process_batch(self,
                      items: List[Tuple[int, Image.Image]]
                      ) -> Dict[int, Tuple[List[str], Dict[str, List[str]], List[float]]]:
        """
        Batch-processes (detection_id, crop_pil) character crops on GPU in FP16
        and persists all results in a single ACID SQLite transaction.
        """
        if self.model is None or self.img_transforms is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")
        if not items:
            return {}

        results_map: Dict[int, Tuple[List[str], Dict[str, List[str]], List[float]]] = {}
        db_batch_payload: List[Dict[str, Any]] = []

        fallback_predict = None
        if not self._single_pass_enabled:
            from imgutils.generic import multilabel_timm_predict
            fallback_predict = multilabel_timm_predict

        for start in range(0, len(items), self.batch_size):
            chunk = items[start:start + self.batch_size]
            rgb_crops = [
                pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
                for _, pil_img in chunk
            ]
            batch_tensor = torch.stack([self.img_transforms(im) for im in rgb_crops]).to(
                self.device, non_blocking=True
            )

            with torch.inference_mode(), torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=self.use_fp16
            ):
                if self._single_pass_enabled:
                    feats = self.model.forward_features(batch_tensor)
                    embeddings = self._extract_768d_embeddings(feats).cpu()
                    logits = self.model.forward_head(feats, pre_logits=False)
                    probs_batch = torch.sigmoid(logits.float()).cpu()
                else:
                    raw_emb = self.model(batch_tensor)
                    embeddings = F.normalize(raw_emb.float(), p=2, dim=-1).cpu()
                    probs_batch = None

            for idx, (det_id, _) in enumerate(chunk):
                vector_list = embeddings[idx].tolist()

                if self._single_pass_enabled and probs_batch is not None:
                    general_tags, character_tags, rating_tags = self._decode_probs_to_tags(probs_batch[idx])
                else:
                    general_tags, character_tags, rating_tags = fallback_predict(
                        image=rgb_crops[idx],
                        repo_id=self.model_id,
                        fmt=('general', 'character', 'rating'),
                        thresholds=self.character_thres,
                        use_tag_thresholds=self.tags_thres
                    )

                final_names, classified_tags_dict, tag_scores = self._package_tag_results(
                    det_id, general_tags, character_tags, rating_tags
                )

                results_map[det_id] = (final_names, classified_tags_dict, vector_list)
                if self.db_path:
                    db_batch_payload.append({
                        "detection_id": det_id,
                        "character_names": final_names,
                        "classified_tags": classified_tags_dict,
                        "caformer_vector": vector_list,
                        "tag_scores": tag_scores
                    })

            del batch_tensor, embeddings

        if self.db_path and db_batch_payload:
            self.save_character_batch(db_batch_payload)

        return results_map

    def process_image(self,
                      detection_id: int,
                      crop_pil: Image.Image
                      ) -> Tuple[List[str], Dict[str, List[str]], List[float]]:
        """Single-crop interface (backwards-compatible)."""
        return self.process_batch([(detection_id, crop_pil)])[detection_id]

    def _get_or_create_tag(self,
                           cursor: sqlite3.Cursor,
                           tag_name: str,
                           tag_type: str,
                           cache: Optional[Dict[str, int]] = None) -> int:
        if cache is not None and tag_name in cache:
            return cache[tag_name]
        cursor.execute(
            "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
            (tag_name, tag_type)
        )
        cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (tag_name,))
        result = cursor.fetchone()
        if not result:
            raise RuntimeError(f"Database error: Could not retrieve tag_id for {tag_name}")
        if cache is not None:
            cache[tag_name] = result[0]
        return result[0]

    def save_character_batch(self,
                             records: List[Dict[str, Any]],
                             default_confidence: float = 1.0) -> None:
        """Persists a batch of character detections + tags in one ACID transaction."""
        if not self.db_path or not records:
            return

        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA synchronous = NORMAL;")
            cursor.execute("PRAGMA temp_store = MEMORY;")

            tag_cache: Dict[str, int] = {}
            vector_updates = []
            mappings_to_insert = []

            for rec in records:
                detection_id = rec["detection_id"]
                caformer_vector = rec.get("caformer_vector")
                if caformer_vector is not None:
                    vector_updates.append((json.dumps(caformer_vector), detection_id))

                scores = rec.get("tag_scores") or {}

                for name in rec.get("character_names", []):
                    char_tag_id = self._get_or_create_tag(cursor, name, "character_name", cache=tag_cache)
                    conf = scores.get(name, default_confidence)
                    mappings_to_insert.append((detection_id, char_tag_id, self.pipeline_name, conf))

                for category, tags in rec.get("classified_tags", {}).items():
                    for tag in tags:
                        tag_id = self._get_or_create_tag(cursor, tag, category, cache=tag_cache)
                        conf = scores.get(tag, default_confidence)
                        mappings_to_insert.append((detection_id, tag_id, self.pipeline_name, conf))

            if vector_updates:
                cursor.executemany(
                    "UPDATE detections SET caformer_vector = ? WHERE detection_id = ?",
                    vector_updates
                )
            if mappings_to_insert:
                cursor.executemany(
                    """
                    INSERT OR REPLACE INTO detection_tag_mapping
                    (detection_id, tag_id, pipeline_src, confidence)
                    VALUES (?, ?, ?, ?)
                    """,
                    mappings_to_insert
                )

    def save_character_data(self,
                            detection_id: int,
                            character_names: List[str],
                            classified_tags: Dict[str, List[str]],
                            caformer_vector: Optional[List[float]],
                            tag_scores: Optional[Dict[str, float]] = None,
                            default_confidence: float = 1.0
                            ) -> None:
        """Single-detection persistence wrapper (backwards-compatible)."""
        self.save_character_batch([{
            "detection_id": detection_id,
            "character_names": character_names,
            "classified_tags": classified_tags,
            "caformer_vector": caformer_vector,
            "tag_scores": tag_scores
        }], default_confidence=default_confidence)

    def __del__(self):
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


# if __name__ == '__main__':
#     from dotenv import dotenv_values

#     config = dotenv_values(".env")
#     hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')
#     image_dir = config.get('IMAGES', '.')
#     sample_image = os.path.join('cropped', 'sample12_crop_5_automobile_con_0.53.png')
#     image_path = os.path.join(image_dir, sample_image)
#     device_type = "cuda" if torch.cuda.is_available() else "cpu"

#     pipeline = CharacterPipeline(
#         model_id="animetimm/caformer_b36.dbv4-full",
#         hf_cache_dir=hf_custom_cache_dir,
#         db_path=None,
#         device=device_type
#     )

#     if os.path.exists(image_path):
#         image = Image.open(image_path).convert("RGB")
#         print(pipeline.process_image(detection_id=1, crop_pil=image)[:2])
#     else:
#         logger.error(f"Image not found at {image_path}")

#     del pipeline