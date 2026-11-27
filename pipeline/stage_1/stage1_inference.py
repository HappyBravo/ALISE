import os
import gc
import math
import json
import sqlite3
import logging
import traceback
import hashlib
from types import SimpleNamespace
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
    Optimized Stage 1 Pipeline for Open-Vocabulary Object Detection using OWLv2 and SAHI.
    - FP16 GPU acceleration with pre-cached text query embeddings (no repeated text/vision passes).
    - Batched SAHI tile inference with adaptive tiling cap.
    - Cross-category duplicate suppression & per-image detection budget.
    - Batch SQLite persistence with SHA-256 deduplication and resume tracking.
    """

    # Primary foreground categories that represent main image subjects
    FOREGROUND_CATEGORIES: Set[str] = {
        "person", "character", "animal", "vehicle", "food"
    }

    # Generic/secondary classes that should yield when heavily overlapping a foreground subject
    SECONDARY_OVERLAP_CATEGORIES: Set[str] = {
        "objects", "object", "clothes", "accessory", "universal"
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
                 prompt_chunk_size: int = 64,
                 use_fp16: bool = True,
                 tile_batch_size: int = 4
                 ):
        self.raw_category_mapping = category_mapping
        self.expand_compound_prompts = expand_compound_prompts
        self.prompt_chunk_size = prompt_chunk_size
        self.tile_batch_size = max(1, int(tile_batch_size))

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
        self.use_fp16 = bool(use_fp16 and self.device.type == 'cuda')

        self.model = None
        self.processor = None
        # Cached prompt chunks: list of (chunk_prompts, query_embeds [1, Q, D], query_mask [1, Q])
        self._cached_text_chunks: List[Tuple[List[str], torch.Tensor, torch.Tensor]] = []
        self._fast_path_available: bool = False

        logger.info(
            f"Initializing Stage 1 OWLv2 Pipeline on {self.device} (fp16={self.use_fp16}) "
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
        """Initializes the Hugging Face OWLv2 model, processor, and caches text embeddings."""
        try:
            logger.info(f"Loading OWLv2 model: {self.model_id}")
            self.processor = AutoProcessor.from_pretrained(
                self.model_id, cache_dir=self.hf_cache_dir
            )
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id, cache_dir=self.hf_cache_dir
            ).to(self.device).eval()

            self._precompute_prompt_embeddings()
            logger.info(
                f"OWLv2 loaded successfully (cached_text_fast_path={self._fast_path_available}, "
                f"chunks={len(self._cached_text_chunks)})."
            )
        except Exception as e:
            logger.error(f"Failed to load OWLv2 model: {e}")
            self.release_vram()
            raise e

    def _encode_text_chunk(self, chunk_prompts: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes a list of text prompts once into OWLv2 query embeddings and mask."""
        text_inputs = self.processor(text=[chunk_prompts], return_tensors="pt")
        input_ids = text_inputs["input_ids"].to(self.device)
        attention_mask = text_inputs["attention_mask"].to(self.device)

        with torch.inference_mode(), torch.amp.autocast(
            device_type="cuda", dtype=torch.float16, enabled=self.use_fp16
        ):
            text_outputs = self.model.owlv2.get_text_features(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            if not isinstance(text_outputs, torch.Tensor):
                text_outputs = text_outputs.pooler_output
            # Shape: [1, num_queries, hidden_dim]
            query_embeds = text_outputs.unsqueeze(0).contiguous()
            query_mask = (input_ids[..., 0] > 0).unsqueeze(0).contiguous()

        return query_embeds, query_mask

    def _precompute_prompt_embeddings(self) -> None:
        """Pre-encodes all default category prompts once so the text encoder never re-runs per tile."""
        self._cached_text_chunks.clear()
        self._fast_path_available = False

        required_attrs = ("owlv2", "image_embedder", "class_predictor", "box_predictor")
        if not all(hasattr(self.model, attr) for attr in required_attrs):
            return

        try:
            for start_idx in range(0, len(self.categories), self.prompt_chunk_size):
                chunk_prompts = self.categories[start_idx:start_idx + self.prompt_chunk_size]
                q_embeds, q_mask = self._encode_text_chunk(chunk_prompts)
                self._cached_text_chunks.append((chunk_prompts, q_embeds, q_mask))
            self._fast_path_available = bool(self._cached_text_chunks)
        except Exception as e:
            logger.warning(f"OWLv2 text-cache fast path unavailable ({e}); using standard FP16 forward pass.")
            self._cached_text_chunks.clear()
            self._fast_path_available = False

    def release_vram(self) -> None:
        """Safely unloads the model and clears CUDA cache to free up VRAM."""
        try:
            logger.info("Releasing Stage 1 VRAM...")
            self._cached_text_chunks.clear()
            self._fast_path_available = False

            if hasattr(self, "model") and self.model is not None:
                del self.model
                self.model = None
            if hasattr(self, "processor") and self.processor is not None:
                del self.processor
                self.processor = None

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                # Removed torch.cuda.ipc_collect() from release_vram() to prevent Windows CUDA context stalls between sequential stages.

            logger.info("Stage 1 VRAM release complete.")
        except Exception as e:
            logger.error(f"Error releasing VRAM: {e}")
            logger.debug(traceback.format_exc())

    def _run_owlv2_batch(self,
                         pil_images: List[Image.Image],
                         confidence_threshold: float,
                         prompt_subset: Optional[List[str]] = None
                         ) -> List[Tuple[torch.Tensor, torch.Tensor, List[str]]]:
        """
        Runs OWLv2 on a batch of PIL images/tiles:
        - Runs vision encoder + box predictor ONCE per tile batch (in FP16).
        - Reuses cached text embeddings across all tiles and prompt chunks.
        Returns a list of (boxes_cpu, scores_cpu, matched_prompt_strings) aligned with pil_images.
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")
        if not pil_images:
            return []

        active_prompts = prompt_subset if prompt_subset is not None else self.categories
        if not active_prompts:
            return [(torch.empty((0, 4)), torch.empty((0,)), []) for _ in pil_images]

        # Prepare per-image output accumulators
        per_img_boxes: List[List[torch.Tensor]] = [[] for _ in pil_images]
        per_img_scores: List[List[torch.Tensor]] = [[] for _ in pil_images]
        per_img_prompts: List[List[str]] = [[] for _ in pil_images]

        use_fast = self._fast_path_available and (prompt_subset is None)

        for b_start in range(0, len(pil_images), self.tile_batch_size):
            batch_imgs = pil_images[b_start:b_start + self.tile_batch_size]
            bsz = len(batch_imgs)
            target_sizes = torch.tensor([(im.height, im.width) for im in batch_imgs], device=self.device)

            if use_fast:
                try:
                    img_inputs = self.processor(images=batch_imgs, return_tensors="pt")
                    pixel_values = img_inputs["pixel_values"].to(self.device, non_blocking=True)

                    with torch.inference_mode(), torch.amp.autocast(
                        device_type="cuda", dtype=torch.float16, enabled=self.use_fp16
                    ):
                        feature_map, _ = self.model.image_embedder(pixel_values=pixel_values)
                        _, num_patches, _, hidden_dim = feature_map.shape
                        image_feats = feature_map.reshape(bsz, num_patches * num_patches, hidden_dim)
                        pred_boxes = self.model.box_predictor(image_feats, feature_map)

                        for chunk_prompts, q_embeds, q_mask in self._cached_text_chunks:
                            q_e = q_embeds.expand(bsz, -1, -1)
                            q_m = q_mask.expand(bsz, -1)
                            pred_logits, _ = self.model.class_predictor(image_feats, q_e, q_m)

                            fake_out = SimpleNamespace(
                                logits=pred_logits.float(),
                                pred_boxes=pred_boxes.float()
                            )
                            batch_results = self.processor.post_process_grounded_object_detection(
                                fake_out,
                                target_sizes=target_sizes,
                                threshold=confidence_threshold
                            )

                            for local_i, res in enumerate(batch_results):
                                if len(res["boxes"]) > 0:
                                    global_i = b_start + local_i
                                    per_img_boxes[global_i].append(res["boxes"].cpu())
                                    per_img_scores[global_i].append(res["scores"].cpu())
                                    per_img_prompts[global_i].extend(
                                        chunk_prompts[idx.item()] for idx in res["labels"].cpu()
                                    )

                    del pixel_values, feature_map, image_feats, pred_boxes
                    continue
                except Exception as e:
                    logger.warning(f"OWLv2 fast path fallback triggered ({e}). Switching to standard FP16 forward.")
                    self._fast_path_available = False
                    use_fast = False

            # Standard fallback path (still FP16 + tile-batched)
            for start_idx in range(0, len(active_prompts), self.prompt_chunk_size):
                chunk_prompts = active_prompts[start_idx:start_idx + self.prompt_chunk_size]
                inputs = self.processor(
                    images=batch_imgs,
                    text=[chunk_prompts] * bsz,
                    return_tensors="pt"
                )
                inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}

                with torch.inference_mode(), torch.amp.autocast(
                    device_type="cuda", dtype=torch.float16, enabled=self.use_fp16
                ):
                    outputs = self.model(**inputs)

                batch_results = self.processor.post_process_grounded_object_detection(
                    SimpleNamespace(logits=outputs.logits.float(), pred_boxes=outputs.pred_boxes.float()),
                    target_sizes=target_sizes,
                    threshold=confidence_threshold
                )

                for local_i, res in enumerate(batch_results):
                    if len(res["boxes"]) > 0:
                        global_i = b_start + local_i
                        per_img_boxes[global_i].append(res["boxes"].cpu())
                        per_img_scores[global_i].append(res["scores"].cpu())
                        per_img_prompts[global_i].extend(
                            chunk_prompts[idx.item()] for idx in res["labels"].cpu()
                        )

                del inputs, outputs

        final_outputs: List[Tuple[torch.Tensor, torch.Tensor, List[str]]] = []
        for idx in range(len(pil_images)):
            if not per_img_boxes[idx]:
                final_outputs.append((torch.empty((0, 4)), torch.empty((0,)), []))
            else:
                final_outputs.append((
                    torch.cat(per_img_boxes[idx], dim=0),
                    torch.cat(per_img_scores[idx], dim=0),
                    per_img_prompts[idx]
                ))
        return final_outputs

    def _run_owlv2_pass(self,
                        pil_image: Image.Image,
                        confidence_threshold: float,
                        prompt_subset: Optional[List[str]] = None
                        ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        """Single-image wrapper around _run_owlv2_batch for backwards compatibility."""
        return self._run_owlv2_batch([pil_image], confidence_threshold, prompt_subset=prompt_subset)[0]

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

            required_conf = (
                foreground_threshold
                if clean_category.lower() in self.FOREGROUND_CATEGORIES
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

    @staticmethod
    def _compute_iou(box_a: Tuple[float, float, float, float],
                     box_b: Tuple[float, float, float, float]) -> float:
        ix1 = max(box_a[0], box_b[0])
        iy1 = max(box_a[1], box_b[1])
        ix2 = min(box_a[2], box_b[2])
        iy2 = min(box_a[3], box_b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
        area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 1e-6 else 0.0

    def _suppress_cross_category_duplicates(self,
                                            predictions: List[ObjectPrediction],
                                            max_detections: Optional[int] = 12) -> List[ObjectPrediction]:
        """
        Removes redundant cross-category boxes (e.g. generic 'objects' overlapping a higher-scoring
        'vehicle'/'person', or 'person' & 'character' detecting the exact same subject),
        and enforces a clean per-image detection budget prioritizing foreground subjects.
        """
        if not predictions:
            return []

        # Sort by (is_foreground, confidence) descending so primary subjects win overlaps
        ordered = sorted(
            predictions,
            key=lambda p: (p.category.name.lower() in self.FOREGROUND_CATEGORIES, float(p.score.value)),
            reverse=True
        )

        kept: List[ObjectPrediction] = []
        kept_boxes: List[Tuple[float, float, float, float]] = []

        for pred in ordered:
            cat = pred.category.name.lower()
            box = (pred.bbox.minx, pred.bbox.miny, pred.bbox.maxx, pred.bbox.maxy)

            drop = False
            for k_pred, k_box in zip(kept, kept_boxes):
                k_cat = k_pred.category.name.lower()
                iou = self._compute_iou(box, k_box)

                # 1. Generic secondary box covering the same region as an already-kept foreground object
                if cat in self.SECONDARY_OVERLAP_CATEGORIES and k_cat in self.FOREGROUND_CATEGORIES and iou >= 0.70:
                    drop = True
                    break

                # 2. Person vs Character duplicate on the exact same body box
                if {cat, k_cat} == {"person", "character"} and iou >= 0.75:
                    drop = True
                    break

                # 3. Near-identical box across any two non-text categories
                if cat != "text" and k_cat != "text" and iou >= 0.88:
                    drop = True
                    break

            if not drop:
                kept.append(pred)
                kept_boxes.append(box)

        if max_detections and len(kept) > max_detections:
            # Keep foreground + text first, then highest confidence
            kept.sort(
                key=lambda p: (
                    p.category.name.lower() in self.FOREGROUND_CATEGORIES or p.category.name.lower() == "text",
                    float(p.score.value)
                ),
                reverse=True
            )
            kept = kept[:max_detections]

        return kept

    def process_image(self,
                      image_path: str,
                      crop_dir: str = "",
                      annotation_dir: str = "",
                      visualize: bool = False,
                      confidence_threshold: float = 0.22,
                      foreground_threshold: float = 0.15,
                      enable_main_subject_fallback: bool = False,
                      max_data_loss: float = 0.60,        # Triggers SAHI above ~1520px instead of 1073px
                      model_patch_dim: int = 960,
                      overlap_ratio: float = 0.15,
                      max_sahi_tiles: int = 4,            # Caps SAHI grid to <=4 adaptive tiles (2x2)
                      min_canvas_size: int = 480,
                      bbox_merge_threshold: float = 0.3,
                      bbox_merge_metric: str = "IOU",
                      max_detections_per_image: int = 12,
                      auto_save: bool = False,
                      file_hash: Optional[str] = None
                      ) -> Tuple[Optional[int], Dict[str, Any], List[Dict[str, Any]], Optional[Image.Image]]:
        """
        Processes an image to detect, classify, and crop bounding boxes.
        Returns: (image_id, metadata, detections, viz_img)
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Missing image element at target: '{image_path}'")

        with Image.open(image_path) as raw_im:
            image = raw_im.convert("RGB")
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

        # TIER 1: Massive Images -> Adaptive Modular SAHI Slicing + Full-Image Pass (Batched!)
        if strategy == "SAHI_SLICED":
            # Dynamically scale slice size so 4K+ images stay within max_sahi_tiles (2x2 grid)
            if max_sahi_tiles and max_sahi_tiles > 0:
                grid_side = max(2, int(math.sqrt(max_sahi_tiles)))
                eff_slice_w = max(model_patch_dim, int(math.ceil(width / grid_side * (1.0 + overlap_ratio))))
                eff_slice_h = max(model_patch_dim, int(math.ceil(height / grid_side * (1.0 + overlap_ratio))))
            else:
                eff_slice_w, eff_slice_h = model_patch_dim, model_patch_dim

            slice_result = slice_image(
                image=image,
                slice_height=eff_slice_h,
                slice_width=eff_slice_w,
                overlap_height_ratio=overlap_ratio,
                overlap_width_ratio=overlap_ratio,
            )

            # Batch full image + all tiles together into _run_owlv2_batch
            batch_pils = [image] + [Image.fromarray(s_np) for s_np in slice_result.images]
            logger.info(
                f"[{width}x{height}] Route: SAHI_SLICED ({len(slice_result.images)} tiles + 1 full pass, "
                f"tile={eff_slice_w}x{eff_slice_h})"
            )

            batch_outputs = self._run_owlv2_batch(batch_pils, min_pass_threshold)

            # Index 0 is the full image
            f_boxes, f_scores, f_prompts = batch_outputs[0]
            full_image_predictions.extend(
                self._filter_and_build_predictions(
                    f_boxes, f_scores, f_prompts,
                    shift_x=0.0, shift_y=0.0,
                    img_width=width, img_height=height,
                    foreground_threshold=foreground_threshold,
                    background_threshold=confidence_threshold
                )
            )

            # Indices 1..N are tiles
            for (t_boxes, t_scores, t_prompts), (shift_x, shift_y) in zip(
                batch_outputs[1:], slice_result.starting_pixels
            ):
                tile_predictions.extend(
                    self._filter_and_build_predictions(
                        t_boxes, t_scores, t_prompts,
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
        else:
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

        # Main-Subject Fallback Pass
        has_foreground = any(
            pred.category.name.lower() in self.FOREGROUND_CATEGORIES
            for pred in (full_image_predictions + tile_predictions)
        )
        if enable_main_subject_fallback and not has_foreground:
            fg_prompts = [
                p for p, cat in self.category_mapping.items()
                if cat.lower() in self.FOREGROUND_CATEGORIES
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

        # Same-class merging (NMM)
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

        # Cross-category duplicate suppression + per-image detection budget
        merged_predictions = self._suppress_cross_category_duplicates(
            merged_predictions, max_detections=max_detections_per_image
        )

        # Extraction and optional Visualization
        detections = []
        viz_img = image.copy() if visualize else None
        draw = ImageDraw.Draw(viz_img) if visualize else None
        font = self._get_font() if visualize else None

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
                    cropped_image.save(crop_img_path, compress_level=1)

        if visualize and annotation_dir and os.path.exists(annotation_dir):
            anno_name = f"annotated_{image_file_name}.jpg"
            viz_path = os.path.join(annotation_dir, anno_name)
            viz_img.save(viz_path, format="JPEG", quality=88)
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
    def compute_file_hash(file_path: str, chunk_size: int = 131072) -> str:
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

            # Load existing hashes in one query instead of N queries
            cursor.execute("SELECT file_hash, image_id, is_processed FROM images WHERE file_hash IS NOT NULL")
            existing_map = {row[0]: (row[1], int(row[2])) for row in cursor.fetchall()}

            ids_to_delete: List[int] = []
            for path in file_paths:
                file_hash = OWLv2Pipeline.compute_file_hash(path)

                if file_hash in seen_batch_hashes:
                    skipped_count += 1
                    continue
                seen_batch_hashes.add(file_hash)

                if file_hash in existing_map:
                    existing_id, is_processed = existing_map[file_hash]
                    if is_processed == 1:
                        skipped_count += 1
                        continue
                    logger.warning(
                        f"Found incomplete record (image_id={existing_id}) for '{os.path.basename(path)}'. "
                        "Cleaning up and re-queuing..."
                    )
                    ids_to_delete.append(existing_id)

                pending.append((path, file_hash))

            if ids_to_delete:
                placeholders = ", ".join(["?"] * len(ids_to_delete))
                cursor.execute(f"DELETE FROM images WHERE image_id IN ({placeholders})", ids_to_delete)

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
    def save_batch_to_database(db_path: str,
                               batch_records: List[Dict[str, Any]]) -> List[Tuple[int, List[Dict[str, Any]]]]:
        """
        Persists a batch of images and all their Stage 1 detections in a single ACID transaction.
        Each item in batch_records expects:
          {'image_path', 'metadata', 'global_vector', 'objects_found', 'file_hash'}
        """
        if not batch_records:
            return []

        results: List[Tuple[int, List[Dict[str, Any]]]] = []
        dir_cache: Dict[str, int] = {}

        with sqlite3.connect(db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA journal_mode = WAL;")
            cursor.execute("PRAGMA synchronous = NORMAL;")
            cursor.execute("PRAGMA temp_store = MEMORY;")

            for rec in batch_records:
                image_path = rec["image_path"]
                metadata = rec["metadata"]
                global_vector = rec.get("global_vector") or []
                objects_found = rec.get("objects_found") or []
                file_hash = rec.get("file_hash")

                dir_path = os.path.dirname(os.path.abspath(image_path))
                file_name = os.path.basename(image_path)
                resolved_hash = file_hash or OWLv2Pipeline.compute_file_hash(image_path)

                dir_id = dir_cache.get(dir_path)
                if dir_id is None:
                    cursor.execute("INSERT OR IGNORE INTO directories (dir_path) VALUES (?)", (dir_path,))
                    cursor.execute("SELECT dir_id FROM directories WHERE dir_path = ?", (dir_path,))
                    dir_id = cursor.fetchone()[0]
                    dir_cache[dir_path] = dir_id

                metadata_str = json.dumps(metadata) if isinstance(metadata, dict) else metadata
                global_vector_json = json.dumps(global_vector)

                cursor.execute(
                    """
                    INSERT INTO images (dir_id, file_name, file_hash, metadata, global_vector, is_processed)
                    VALUES (?, ?, ?, ?, ?, 0)
                    """,
                    (dir_id, file_name, resolved_hash, metadata_str, global_vector_json)
                )
                image_id = cursor.lastrowid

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

                results.append((image_id, objects_found))

        total_dets = sum(len(dets) for _, dets in results)
        logger.info(f"Batch-saved {len(results)} image(s) with {total_dets} detection(s) to SQLite in 1 transaction.")
        return results

    @staticmethod
    def save_to_database(db_path: str,
                         image_path: str,
                         metadata: Dict[str, Any],
                         global_vector: List[float],
                         objects_found: List[Dict[str, Any]],
                         file_hash: Optional[str] = None
                         ) -> Tuple[int, List[Dict[str, Any]]]:
        """Single-image SQLite persistence wrapper (backwards-compatible)."""
        res = OWLv2Pipeline.save_batch_to_database(db_path, [{
            "image_path": image_path,
            "metadata": metadata,
            "global_vector": global_vector,
            "objects_found": objects_found,
            "file_hash": file_hash
        }])
        return res[0]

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


# if __name__ == "__main__":
#     from dotenv import dotenv_values

#     config = dotenv_values(".env")
#     hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

#     mapping_file = "./category_mappings.json"
#     with open(mapping_file, 'r', encoding='utf-8') as f:
#         category_mapping = json.load(f)

#     device_type = "cuda" if torch.cuda.is_available() else "cpu"

#     IMAGE_DIR = 'images'
#     CROP_DIR = os.path.join(IMAGE_DIR, 'cropped')
#     ANNOTATION_DIR = os.path.join(IMAGE_DIR, 'annotations')

#     DB_DIR = config.get('DB_DIR', 'databases')
#     DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

#     stage1 = OWLv2Pipeline(
#         category_mapping=category_mapping,
#         hf_cache_dir=hf_custom_cache_dir,
#         device=device_type,
#         db_path=DB_PATH
#     )

#     stage1.process_directory(
#         image_dir=IMAGE_DIR,
#         crop_dir=CROP_DIR,
#         annotation_dir=ANNOTATION_DIR,
#         confidence_threshold=0.22,
#         visualize=False,
#         bbox_merge_threshold=0.25
#     )

#     del stage1