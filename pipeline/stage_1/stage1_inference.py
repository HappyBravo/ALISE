import os
import gc
import json
import logging
import sqlite3
import traceback
import hashlib
from typing import Tuple, List, Dict, Optional, Any, Set

import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image, ImageDraw, ImageFont

# Modular SAHI imports
from sahi.slicing import slice_image
from sahi.prediction import ObjectPrediction
from sahi.postprocess.combine import NMMPostprocess

from .stage1_image_metadata import get_visual_metadata

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class OWLv2Pipeline:
    """
    Stage 1 Pipeline for Open-Vocabulary Object Detection using OWLv2 and SAHI.
    Dynamically routes images between Sliced (SAHI), Standard, and Magnified inference,
    expands compound text prompts into atomic queries, and provides SQLite persistence
    with SHA-256 deduplication and resume tracking.
    """

    # Primary foreground categories that represent main image subjects
    FOREGROUND_CATEGORIES: Set[str] = {
        "person", "character", "animal", "vehicle", "food"
    }

    # Common large-subject hyponyms to reinforce broad categories if absent from JSON
    DEFAULT_CATEGORY_EXPANSIONS: Dict[str, List[str]] = {
        "animal": [
            "elephant", "lion", "tiger", "bear", "horse", "deer",
            "monkey", "wolf", "fox", "cow", "sheep", "rabbit", "wildlife", "animal"
        ],
        "person": ["person", "human", "man", "woman", "child", "portrait"],
        "character": ["anime character", "cartoon character", "game character", "cosplayer"],
        "vehicle": ["car", "truck", "bus", "motorcycle", "bicycle", "airplane", "boat"],
    }

    def __init__(self,
                 category_mapping: Dict[str, str],
                 model_id: str = "google/owlv2-base-patch16-ensemble",
                 hf_cache_dir: Optional[str] = None,
                 db_path: Optional[str] = None,
                 device: str = 'cuda',
                 visualize: Optional[bool] = False,
                 mode: Optional[str] = None,
                 expand_compound_prompts: bool = True,
                 prompt_chunk_size: int = 64
                 ):
        self.raw_category_mapping = category_mapping
        self.expand_compound_prompts = expand_compound_prompts
        self.prompt_chunk_size = prompt_chunk_size

        # Build atomic prompt -> clean_category lookup to prevent embedding dilution
        self.category_mapping = self._build_atomic_prompt_mapping(
            category_mapping, expand_compound=expand_compound_prompts
        )
        self.categories = list(self.category_mapping.keys())
        self.unique_short_categories = list(dict.fromkeys(self.category_mapping.values()))

        self.model_id = model_id
        self.hf_cache_dir = hf_cache_dir
        self.db_path = db_path
        self.visualize = visualize
        self.mode = mode

        # Safely resolve device ('gpu' -> 'cuda', fallback to 'cpu' if unavailable)
        target_device = 'cuda' if device in ('gpu', 'cuda') and torch.cuda.is_available() else 'cpu'
        self.device = torch.device(target_device)

        self.model = None
        self.processor = None

        logger.info(
            f"Initializing Stage 1 OWLv2 Pipeline on {self.device} "
            f"({len(self.categories)} atomic prompts -> {len(self.unique_short_categories)} target classes)"
        )
        self.load_model()

    @classmethod
    def _build_atomic_prompt_mapping(cls,
                                     raw_mapping: Dict[str, str],
                                     expand_compound: bool = True) -> Dict[str, str]:
        """
        Splits compound 'A or B or C' keys into individual single-concept queries
        so CLIP/OWLv2 text embeddings are not diluted across unrelated nouns.
        """
        atomic_mapping: Dict[str, str] = {}

        for prompt_key, target_label in raw_mapping.items():
            if expand_compound and " or " in prompt_key.lower():
                parts = [p.strip() for p in prompt_key.split(" or ") if p.strip()]
            else:
                parts = [prompt_key.strip()]

            for part in parts:
                if part and part not in atomic_mapping:
                    atomic_mapping[part] = target_label

        # Add high-value subject hyponyms for active target classes if not already present
        if expand_compound:
            active_targets = set(raw_mapping.values())
            for target_label, extra_terms in cls.DEFAULT_CATEGORY_EXPANSIONS.items():
                if target_label in active_targets:
                    for term in extra_terms:
                        if term not in atomic_mapping:
                            atomic_mapping[term] = target_label

        return atomic_mapping

    def load_model(self) -> None:
        """Initializes the Hugging Face OWLv2 model and processor."""
        try:
            logger.info(f"Loading OWLv2 model: {self.model_id}")
            self.processor = AutoProcessor.from_pretrained(
                self.model_id, cache_dir=self.hf_cache_dir
            )
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id, cache_dir=self.hf_cache_dir
            ).to(self.device).eval()
            logger.info("OWLv2 Model and processor loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load OWLv2 model: {e}")
            self.release_vram()
            raise e

    def release_vram(self) -> None:
        """Safely unloads the model and clears CUDA cache to free up VRAM."""
        try:
            logger.info("Releasing Stage 1 VRAM...")
            if hasattr(self, "model") and self.model is not None:
                del self.model
                self.model = None
            if hasattr(self, "processor") and self.processor is not None:
                del self.processor
                self.processor = None

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            logger.info("Stage 1 VRAM release complete.")
        except Exception as e:
            logger.error(f"Error releasing VRAM: {e}")
            logger.debug(traceback.format_exc())

    def _run_owlv2_pass(self,
                        pil_image: Image.Image,
                        confidence_threshold: float,
                        prompt_subset: Optional[List[str]] = None
                        ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        """
        Runs OWLv2 forward pass on a single PIL image/slice in manageable prompt chunks
        to avoid prompt overload and VRAM spikes.
        Returns: (boxes_cpu, scores_cpu, matched_prompt_strings)
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        active_prompts = prompt_subset if prompt_subset is not None else self.categories
        if not active_prompts:
            return torch.empty((0, 4)), torch.empty((0,)), []

        w, h = pil_image.size
        target_sizes = torch.tensor([(h, w)]).to(self.device)

        all_boxes: List[torch.Tensor] = []
        all_scores: List[torch.Tensor] = []
        all_prompts: List[str] = []

        for start_idx in range(0, len(active_prompts), self.prompt_chunk_size):
            chunk_prompts = active_prompts[start_idx:start_idx + self.prompt_chunk_size]
            inputs = self.processor(
                images=pil_image,
                text=[chunk_prompts],
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)

            results = self.processor.post_process_grounded_object_detection(
                outputs,
                target_sizes=target_sizes,
                threshold=confidence_threshold
            )[0]

            if len(results["boxes"]) > 0:
                all_boxes.append(results["boxes"].cpu())
                all_scores.append(results["scores"].cpu())
                all_prompts.extend([chunk_prompts[idx.item()] for idx in results["labels"].cpu()])

        if not all_boxes:
            return torch.empty((0, 4)), torch.empty((0,)), []

        return (
            torch.cat(all_boxes, dim=0),
            torch.cat(all_scores, dim=0),
            all_prompts
        )

    def _filter_and_build_predictions(self,
                                      boxes: torch.Tensor,
                                      scores: torch.Tensor,
                                      matched_prompts: List[str],
                                      shift_x: float,
                                      shift_y: float,
                                      img_width: int,
                                      img_height: int,
                                      foreground_threshold: float,
                                      background_threshold: float,
                                      center_crop_bounds: Optional[Tuple[int, int]] = None
                                      ) -> List[ObjectPrediction]:
        """Applies category-aware confidence thresholds and converts boxes to SAHI ObjectPredictions."""
        predictions: List[ObjectPrediction] = []

        for box, score, prompt_str in zip(boxes, scores, matched_prompts):
            conf = float(score.item())
            cat_id, clean_category = self._resolve_category_from_prompt(prompt_str)

            # Foreground subjects often score slightly lower when filling the frame
            required_conf = (
                foreground_threshold
                if clean_category in self.FOREGROUND_CATEGORIES
                else background_threshold
            )
            if conf < required_conf:
                continue

            xmin, ymin, xmax, ymax = box.tolist()

            if center_crop_bounds is not None:
                orig_w, orig_h = center_crop_bounds
                center_x, center_y = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
                if center_x > orig_w or center_y > orig_h:
                    continue

            s_xmin = max(0.0, min(float(img_width), xmin + shift_x))
            s_ymin = max(0.0, min(float(img_height), ymin + shift_y))
            s_xmax = max(0.0, min(float(img_width), xmax + shift_x))
            s_ymax = max(0.0, min(float(img_height), ymax + shift_y))

            if s_xmax <= s_xmin or s_ymax <= s_ymin:
                continue

            predictions.append(
                self._create_sahi_pred(
                    s_xmin, s_ymin, s_xmax, s_ymax,
                    cat_id, clean_category, conf, img_height, img_width
                )
            )

        return predictions

    def process_image(self,
                      image_path: str,
                      crop_dir: str = "",
                      annotation_dir: str = "",
                      visualize: bool = False,
                      confidence_threshold: float = 0.22,
                      foreground_threshold: float = 0.14,
                      enable_main_subject_fallback: bool = False,
                      max_data_loss: float = 0.20,
                      model_patch_dim: int = 960,
                      overlap_ratio: float = 0.2,
                      min_canvas_size: int = 480,
                      bbox_merge_threshold: float = 0.3,
                      bbox_merge_metric: str = "IOU",
                      auto_save: bool = False,
                      file_hash: Optional[str] = None
                      ) -> Tuple[Optional[int], Dict[str, Any], List[Dict[str, Any]], Optional[Image.Image]]:
        """
        Processes an image to detect, classify, and crop bounding boxes.
        Returns: (image_id, metadata, detections, viz_img)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Missing image element at target: '{image_path}'")

        image = Image.open(image_path).convert("RGB")
        image_file_name = os.path.splitext(os.path.basename(image_path))[0]

        width, height = image.size
        longest_edge = max(width, height)

        metadata = get_visual_metadata(image_path)
        metadata['file_size'] = os.path.getsize(image_path)

        # Dynamic Routing
        if longest_edge > model_patch_dim:
            data_loss = 1.0 - ((model_patch_dim / longest_edge) ** 2)
            strategy = "SAHI_SLICED" if data_loss > max_data_loss else "STANDARD"
        elif longest_edge < min_canvas_size:
            strategy = "CONTROLLED_MAGNIFICATION"
        else:
            strategy = "STANDARD"

        min_pass_threshold = min(confidence_threshold, foreground_threshold)
        full_image_predictions: List[ObjectPrediction] = []
        tile_predictions: List[ObjectPrediction] = []

        # TIER 1: Massive Images -> Modular SAHI Slicing + Full-Image Pass
        if strategy == "SAHI_SLICED":
            slice_result = slice_image(
                image=image,
                slice_height=model_patch_dim,
                slice_width=model_patch_dim,
                overlap_height_ratio=overlap_ratio,
                overlap_width_ratio=overlap_ratio,
            )
            logger.info(f"[{width}x{height}] Route: SAHI_SLICED ({len(slice_result.images)} tiles + 1 full pass)")

            # 1. Full-image pass (captures large main objects spanning across multiple tiles)
            boxes, scores, matched_prompts = self._run_owlv2_pass(image, min_pass_threshold)
            full_image_predictions.extend(
                self._filter_and_build_predictions(
                    boxes, scores, matched_prompts,
                    shift_x=0.0, shift_y=0.0,
                    img_width=width, img_height=height,
                    foreground_threshold=foreground_threshold,
                    background_threshold=confidence_threshold
                )
            )

            # 2. Sliced tiles pass (captures small/distant details)
            for slice_np, (shift_x, shift_y) in zip(slice_result.images, slice_result.starting_pixels):
                tile_img = Image.fromarray(slice_np)
                boxes, scores, matched_prompts = self._run_owlv2_pass(tile_img, min_pass_threshold)
                tile_predictions.extend(
                    self._filter_and_build_predictions(
                        boxes, scores, matched_prompts,
                        shift_x=float(shift_x), shift_y=float(shift_y),
                        img_width=width, img_height=height,
                        foreground_threshold=foreground_threshold,
                        background_threshold=confidence_threshold
                    )
                )

        # TIER 2: Tiny Images -> Controlled Magnification
        elif strategy == "CONTROLLED_MAGNIFICATION":
            canvas_w, canvas_h = max(min_canvas_size, width), max(min_canvas_size, height)
            logger.info(f"[{width}x{height}] Route: MAGNIFICATION (Canvas: {canvas_w}x{canvas_h})")

            canvas = Image.new("RGB", (canvas_w, canvas_h), color=(128, 128, 128))
            canvas.paste(image, (0, 0))

            boxes, scores, matched_prompts = self._run_owlv2_pass(canvas, min_pass_threshold)
            full_image_predictions.extend(
                self._filter_and_build_predictions(
                    boxes, scores, matched_prompts,
                    shift_x=0.0, shift_y=0.0,
                    img_width=width, img_height=height,
                    foreground_threshold=foreground_threshold,
                    background_threshold=confidence_threshold,
                    center_crop_bounds=(width, height)
                )
            )

        # TIER 3: Optimal Size Images -> Standard Inference
        elif strategy == "STANDARD":
            logger.info(f"[{width}x{height}] Route: STANDARD")
            boxes, scores, matched_prompts = self._run_owlv2_pass(image, min_pass_threshold)
            full_image_predictions.extend(
                self._filter_and_build_predictions(
                    boxes, scores, matched_prompts,
                    shift_x=0.0, shift_y=0.0,
                    img_width=width, img_height=height,
                    foreground_threshold=foreground_threshold,
                    background_threshold=confidence_threshold
                )
            )

        # Main-Subject Fallback Pass: if no primary foreground subject was found, retry at lower threshold
        has_foreground = any(
            pred.category.name in self.FOREGROUND_CATEGORIES
            for pred in (full_image_predictions + tile_predictions)
        )
        if enable_main_subject_fallback and not has_foreground:
            fg_prompts = [
                p for p, cat in self.category_mapping.items()
                if cat in self.FOREGROUND_CATEGORIES
            ]
            if fg_prompts:
                fallback_thresh = max(0.06, foreground_threshold * 0.7)
                logger.info(
                    f"No primary foreground subject detected in '{image_file_name}'. "
                    f"Running main-subject fallback pass (threshold={fallback_thresh:.2f})..."
                )
                fb_boxes, fb_scores, fb_prompts = self._run_owlv2_pass(
                    image, fallback_thresh, prompt_subset=fg_prompts
                )
                full_image_predictions.extend(
                    self._filter_and_build_predictions(
                        fb_boxes, fb_scores, fb_prompts,
                        shift_x=0.0, shift_y=0.0,
                        img_width=width, img_height=height,
                        foreground_threshold=fallback_thresh,
                        background_threshold=confidence_threshold
                    )
                )

        # Merge full-image and tile predictions using IOU (prevents partial tiles from swallowing whole objects)
        raw_predictions = full_image_predictions + tile_predictions
        if len(raw_predictions) > 1:
            postprocessor = NMMPostprocess(
                match_threshold=bbox_merge_threshold,
                match_metric=bbox_merge_metric,
                class_agnostic=False
            )
            merged_predictions = postprocessor(raw_predictions)
        else:
            merged_predictions = raw_predictions

        # Extraction and Visualization
        detections = []
        viz_img = image.copy() if visualize else None
        draw = ImageDraw.Draw(viz_img) if visualize else None
        font = self._get_font()

        for idx, obj_pred in enumerate(merged_predictions):
            clean_category = obj_pred.category.name
            conf_value = float(obj_pred.score.value)

            xmin, ymin, xmax, ymax = map(int, [
                obj_pred.bbox.minx, obj_pred.bbox.miny, obj_pred.bbox.maxx, obj_pred.bbox.maxy
            ])
            xmin, ymin = max(0, xmin), max(0, ymin)
            xmax, ymax = min(width, xmax), min(height, ymax)

            if xmax <= xmin or ymax <= ymin:
                continue

            cropped_image = image.crop((xmin, ymin, xmax, ymax))

            detections.append({
                "category": clean_category,
                "bbox": [xmin, ymin, xmax, ymax],
                "confidence": conf_value,
                "cropped_img_obj": cropped_image,
                "local_vector": []
            })

            if visualize:
                draw.rectangle([xmin, ymin, xmax, ymax], outline="cyan", width=3)
                label_text = f"{clean_category} ({conf_value:.2f})"
                text_bbox = draw.textbbox((0, 0), label_text, font=font)
                text_w = text_bbox[2] - text_bbox[0]
                text_h = text_bbox[3] - text_bbox[1]
                label_top = max(0, ymin - text_h - 6)
                draw.rectangle([xmin, label_top, xmin + text_w + 10, label_top + text_h + 6], fill="cyan")
                draw.text((xmin + 5, label_top + 2), label_text, fill="black", font=font)

                if crop_dir and os.path.exists(crop_dir):
                    crop_name = f"{image_file_name}_crop_{idx}_{clean_category}_con_{conf_value:.2f}.png"
                    crop_img_path = os.path.join(crop_dir, crop_name)
                    cropped_image.save(crop_img_path)
                    logger.info(f"Saved cropped {crop_img_path}")

        if visualize and annotation_dir and os.path.exists(annotation_dir):
            anno_name = f"annotated_{image_file_name}.png"
            viz_path = os.path.join(annotation_dir, anno_name)
            viz_img.save(viz_path)
            logger.info(f"Saved annotated Image to {viz_path}")

        image_id = None
        if auto_save and self.db_path:
            image_id, detections = self.save_to_database(
                db_path=self.db_path,
                image_path=image_path,
                metadata=metadata,
                global_vector=[],
                objects_found=detections,
                file_hash=file_hash
            )

        return image_id, metadata, detections, viz_img

    def process_directory(self,
                          image_dir: str,
                          crop_dir: str,
                          annotation_dir: str,
                          visualize: Optional[bool] = False,
                          **kwargs) -> None:
        """Helper to process an entire directory of images and save outputs."""
        visualize = self.visualize or visualize

        if crop_dir:
            os.makedirs(crop_dir, exist_ok=True)
        if annotation_dir:
            os.makedirs(annotation_dir, exist_ok=True)

        valid_files = sorted([
            os.path.join(image_dir, f) for f in os.listdir(image_dir)
            if os.path.isfile(os.path.join(image_dir, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])

        if self.db_path:
            pending_items, skipped = self.filter_unprocessed_files(self.db_path, valid_files)
            logger.info(f"Stage 1 Scan: {len(valid_files)} total | {skipped} skipped | {len(pending_items)} to process")
        else:
            pending_items = [(p, None) for p in valid_files]

        for image_path, f_hash in pending_items:
            file_name = os.path.basename(image_path)
            logger.info(f"Processing: {file_name}")

            try:
                image_id, metadata, objects, viz_img = self.process_image(
                    image_path,
                    crop_dir=crop_dir,
                    annotation_dir=annotation_dir,
                    visualize=visualize,
                    auto_save=bool(self.db_path),
                    file_hash=f_hash,
                    **kwargs
                )
                logger.info(f"Found {len(objects)} objects in {file_name}")
            except Exception as e:
                logger.error(f"Error processing {file_name}: {e}")

    # =========================================================================
    # HASHING, RESUME TRACKING & SQLITE PERSISTENCE
    # =========================================================================
    @staticmethod
    def compute_file_hash(file_path: str, chunk_size: int = 65536) -> str:
        """Computes a fast SHA-256 content hash for deduplication and resume tracking."""
        sha256 = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(chunk_size):
                sha256.update(chunk)
        return sha256.hexdigest()

    @staticmethod
    def ensure_tracking_schema(db_path: str) -> None:
        """Safely adds file_hash and is_processed columns if upgrading an existing DB."""
        with sqlite3.connect(db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(images);")
            existing_cols = {row[1] for row in cursor.fetchall()}

            if "file_hash" not in existing_cols:
                cursor.execute("ALTER TABLE images ADD COLUMN file_hash TEXT;")
            if "is_processed" not in existing_cols:
                cursor.execute("ALTER TABLE images ADD COLUMN is_processed INTEGER NOT NULL DEFAULT 0;")

            cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_images_file_hash ON images(file_hash);")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_is_processed ON images(is_processed);")

    @staticmethod
    def filter_unprocessed_files(db_path: str, file_paths: List[str]) -> Tuple[List[Tuple[str, str]], int]:
        """
        Checks candidate files against SQLite by SHA-256 hash:
        - Skips files already marked is_processed = 1.
        - Purges incomplete rows (is_processed = 0) so interrupted files re-ingest cleanly.
        Returns: ([(file_path, file_hash), ...], skipped_count)
        """
        OWLv2Pipeline.ensure_tracking_schema(db_path)
        pending: List[Tuple[str, str]] = []
        skipped_count = 0
        seen_batch_hashes = set()

        with sqlite3.connect(db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")

            for path in file_paths:
                file_hash = OWLv2Pipeline.compute_file_hash(path)

                if file_hash in seen_batch_hashes:
                    skipped_count += 1
                    continue
                seen_batch_hashes.add(file_hash)

                cursor.execute(
                    "SELECT image_id, is_processed FROM images WHERE file_hash = ?",
                    (file_hash,)
                )
                row = cursor.fetchone()

                if row is not None:
                    existing_id, is_processed = row
                    if int(is_processed) == 1:
                        skipped_count += 1
                        continue

                    logger.warning(
                        f"Found incomplete record (image_id={existing_id}) for '{os.path.basename(path)}'. "
                        "Cleaning up and re-queuing..."
                    )
                    cursor.execute("DELETE FROM images WHERE image_id = ?", (existing_id,))

                pending.append((path, file_hash))

        return pending, skipped_count

    @staticmethod
    def mark_images_processed(db_path: str, image_ids: List[int]) -> None:
        """Marks images as completely processed across all Stage 1 and Stage 2 pipelines."""
        if not image_ids:
            return
        unique_ids = list(dict.fromkeys(image_ids))
        placeholders = ", ".join(["?"] * len(unique_ids))
        with sqlite3.connect(db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"UPDATE images SET is_processed = 1 WHERE image_id IN ({placeholders})",
                unique_ids
            )
        logger.info(f"Marked {len(unique_ids)} image(s) as completely processed (is_processed=1).")

    @staticmethod
    def save_to_database(db_path: str,
                         image_path: str,
                         metadata: Dict[str, Any],
                         global_vector: List[float],
                         objects_found: List[Dict[str, Any]],
                         file_hash: Optional[str] = None
                         ) -> Tuple[int, List[Dict[str, Any]]]:
        """
        Saves image metadata, content hash, global embedding, and Stage 1 detections
        to SQLite with is_processed=0 (flipped to 1 once Stage 2 finishes).
        """
        dir_path = os.path.dirname(os.path.abspath(image_path))
        file_name = os.path.basename(image_path)
        resolved_hash = file_hash or OWLv2Pipeline.compute_file_hash(image_path)

        metadata_str = json.dumps(metadata) if isinstance(metadata, dict) else metadata
        global_vector_json = json.dumps(global_vector if global_vector else [])

        with sqlite3.connect(db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA journal_mode = WAL;")

            # 1. Resolve Directory ID
            cursor.execute("INSERT OR IGNORE INTO directories (dir_path) VALUES (?)", (dir_path,))
            cursor.execute("SELECT dir_id FROM directories WHERE dir_path = ?", (dir_path,))
            dir_id = cursor.fetchone()[0]

            # 2. Insert Main Image Record (provisional is_processed = 0)
            cursor.execute(
                """
                INSERT INTO images (dir_id, file_name, file_hash, metadata, global_vector, is_processed)
                VALUES (?, ?, ?, ?, ?, 0)
                """,
                (dir_id, file_name, resolved_hash, metadata_str, global_vector_json)
            )
            image_id = cursor.lastrowid
            logger.info(f"Saved {image_id} in images table (is_processed=0)")

            # 3. Insert Detections
            for obj in objects_found:
                bbox_json = json.dumps(obj["bbox"])
                local_vector_json = json.dumps(obj.get("local_vector", []))
                cursor.execute(
                    """
                    INSERT INTO detections (image_id, category, bbox, confidence, local_vector)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (image_id, obj["category"], bbox_json, float(obj["confidence"]), local_vector_json)
                )
                obj["image_id"] = image_id
                obj["detection_id"] = cursor.lastrowid
                logger.info(f"Saved {image_id} : {obj['detection_id']} in detections table")

        logger.info(f"Saved Image_ID {image_id} with {len(objects_found)} detections to SQLite.")
        return image_id, objects_found

    def _resolve_category_from_prompt(self, matched_prompt: str) -> Tuple[int, str]:
        clean_category = self.category_mapping[matched_prompt]
        return self.unique_short_categories.index(clean_category), clean_category

    def _create_sahi_pred(self, xmin, ymin, xmax, ymax, cat_id, clean_category, score, h, w) -> ObjectPrediction:
        return ObjectPrediction(
            bbox=[xmin, ymin, xmax, ymax],
            category_id=cat_id,
            category_name=clean_category,
            score=score,
            full_shape=[h, w]
        )

    def _get_font(self):
        try:
            return ImageFont.load_default()
        except Exception:
            return None

if __name__ == "__main__":
    # Load environment variables
    config = dotenv_values(".env")
    hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

    # Load Category Mappings
    mapping_file = "./category_mappings.json"
    with open(mapping_file, 'r', encoding='utf-8') as f:
        category_mapping = json.load(f)

    # Hardware config
    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Set up directories
    IMAGE_DIR = 'images'
    CROP_DIR = os.path.join(IMAGE_DIR, 'cropped')
    ANNOTATION_DIR = os.path.join(IMAGE_DIR, 'annotations')

    DB_DIR = config.get('DB_DIR', 'databases')
    DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

    # Initialize Pipeline
    stage1 = OWLv2Pipeline(
        category_mapping=category_mapping,
        hf_cache_dir=hf_custom_cache_dir,
        device=device_type,
        db_path=DB_PATH 
    )

    ### Run bulk processing
    stage1.process_directory(image_dir=IMAGE_DIR,
                             crop_dir=CROP_DIR,
                             annotation_dir=ANNOTATION_DIR,
                             confidence_threshold=0.15,
                             visualize=True,
                             bbox_merge_threshold=0.25
                            )

    ### TESING 1 IMAGE
    # _image = "sample34.jpg"
    # image_path = os.path.join(IMAGE_DIR, _image)

    # _, metadata, objects, viz_img = stage1.process_image(image_path, visualize=True)
    # print(metadata)
                    
    # for idx, obj in enumerate(objects):
    #     crop_name = f"{os.path.splitext(_image)[0]}_crop_{idx}_{obj['category']}_con_{obj['confidence']:.2f}.png"
    #     obj["cropped_img_obj"].save(os.path.join(CROP_DIR, crop_name))
        
    #     if viz_img:
    #         viz_path = os.path.join(ANNOTATION_DIR, f"annotated_{_image}")
    #         viz_img.save(viz_path)

    # Safely unload model when done testing
    del stage1