import os
import gc
import json
import logging
import sqlite3
import traceback
from typing import Tuple, List, Dict, Optional, Any

import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image, ImageDraw, ImageFont
from dotenv import dotenv_values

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
    Dynamically routes images between Sliced (SAHI), Standard, and Magnified inference.
    """

    def __init__(self,
                category_mapping: Dict[str, str],
                model_id: str = "google/owlv2-base-patch16-ensemble",
                hf_cache_dir: Optional[str] = None,
                db_path: Optional[str] = None,
                device: str = 'gpu', #'cpu'
                visualize: Optional[bool] = False,
                mode: Optional[str] = None
                ):
        self.category_mapping = category_mapping
        self.categories = list(category_mapping.keys())
        self.unique_short_categories = list(dict.fromkeys(category_mapping.values()))
        
        self.model_id = model_id
        self.hf_cache_dir = hf_cache_dir
        self.db_path = db_path
        self.device = torch.device(device)
        self.visualize = visualize
        
        self.model = None
        self.processor = None
        
        logger.info(f"Initializing Stage 1 OWLv2 Pipeline on {self.device}")
        self.load_model()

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
                        confidence_threshold: float
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs the core OWLv2 forward pass on a single PIL image/slice."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Model is not loaded. Call load_model() first.")

        w, h = pil_image.size
        inputs = self.processor(images=pil_image, 
                                text=[self.categories], 
                                return_tensors="pt"
                            ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = torch.tensor([(h, w)]).to(self.device)
        results = self.processor.post_process_grounded_object_detection(outputs, 
                                                                        target_sizes=target_sizes, 
                                                                        threshold=confidence_threshold
                                                                    )[0]

        return (
            results["boxes"].cpu(),
            results["scores"].cpu(),
            results["labels"].cpu()
        )
    
    def _get_vision_embedding(self, pil_image: Image.Image) -> List[float]:
        """
        Extracts a 768-D visual embedding vector using OWLv2's vision backbone.
        Bypasses the text and object detection heads for faster execution.
        """
        if self.model is None or self.processor is None:
            return []
            
        try:
            # We only pass the image, no text required for pure visual extraction
            inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                # Access the underlying vision model directly
                vision_outputs = self.model.owlv2.vision_model(inputs.pixel_values)
                vector = vision_outputs.pooler_output.squeeze().cpu().tolist()
                
            return vector
            
        except Exception as e:
            logger.debug(f"Vision vector extraction failed: {e}")
            logger.debug(traceback.format_exc())
            return []

    def process_image(self,
                     image_path: str,
                     crop_dir: str = "",
                     annotation_dir: str = "",
                     visualize: bool = False,
                     confidence_threshold: float = 0.15,
                     max_data_loss: float = 0.20,
                     model_patch_dim: int = 960,
                     overlap_ratio: float = 0.2,
                     min_canvas_size: int = 480,
                     bbox_merge_threshold: float = 0.4,
                     bbox_merge_metric: str = "IOS"
                    ) -> Tuple[Optional[int], Dict[str, Any], List[Dict[str, Any]], Optional[Image.Image]]:
        """
        Processes an image to detect, classify, and extract bounding boxes.
        Dynamically routes between SAHI Slicing, Standard, and Controlled Magnification.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Missing image element at target: '{image_path}'")

        image = Image.open(image_path).convert("RGB")
        image_file_name =  os.path.splitext(os.path.basename(image_path))[0]  

        width, height = image.size
        longest_edge = max(width, height)

        metadata = get_visual_metadata(image_path)
        metadata['file_size'] = os.path.getsize(image_path)

        image_vectors = self._get_vision_embedding(image) if self.db_path else [] # EXTRAACT VECTORS IF STORE IN DATABASE, ELSE SKIP
        global_vector = image_vectors

        # Dynamic Routing
        if longest_edge > model_patch_dim:
            data_loss = 1.0 - ((model_patch_dim / longest_edge) ** 2)
            strategy = "SAHI_SLICED" if data_loss > max_data_loss else "STANDARD"
        elif longest_edge < min_canvas_size:
            strategy = "CONTROLLED_MAGNIFICATION"
        else:
            strategy = "STANDARD"

        raw_predictions: List[ObjectPrediction] = []

        # TIER 1: Massive Images -> Modular SAHI Slicing
        if strategy == "SAHI_SLICED":
            slice_result = slice_image(
                                    image=image,
                                    slice_height=model_patch_dim,
                                    slice_width=model_patch_dim,
                                    overlap_height_ratio=overlap_ratio,
                                    overlap_width_ratio=overlap_ratio,
                                )
            logger.info(f"[{width}x{height}] Route: SAHI_SLICED ({len(slice_result.images)} tiles + 1 full pass)")

            inference_queue = [(image, 0, 0)]
            for slice_np, (shift_x, shift_y) in zip(slice_result.images, slice_result.starting_pixels):
                inference_queue.append((Image.fromarray(slice_np), shift_x, shift_y))

            for tile_img, shift_x, shift_y in inference_queue:
                boxes, scores, label_ids = self._run_owlv2_pass(tile_img, confidence_threshold)

                for box, score, label_id in zip(boxes, scores, label_ids):
                    cat_id, clean_category = self._resolve_category(label_id.item())
                    xmin, ymin, xmax, ymax = box.tolist()

                    s_xmin = max(0.0, min(float(width), xmin + shift_x))
                    s_ymin = max(0.0, min(float(height), ymin + shift_y))
                    s_xmax = max(0.0, min(float(width), xmax + shift_x))
                    s_ymax = max(0.0, min(float(height), ymax + shift_y))

                    if s_xmax <= s_xmin or s_ymax <= s_ymin:
                        continue

                    raw_predictions.append(self._create_sahi_pred(s_xmin, s_ymin, s_xmax, s_ymax, cat_id, clean_category, score.item(), height, width))

        # TIER 2: Tiny Images -> Controlled Magnification
        elif strategy == "CONTROLLED_MAGNIFICATION":
            canvas_w, canvas_h = max(min_canvas_size, width), max(min_canvas_size, height)
            logger.info(f"[{width}x{height}] Route: MAGNIFICATION (Canvas: {canvas_w}x{canvas_h})")

            canvas = Image.new("RGB", (canvas_w, canvas_h), color=(128, 128, 128))
            canvas.paste(image, (0, 0))

            boxes, scores, label_ids = self._run_owlv2_pass(canvas, confidence_threshold)

            for box, score, label_id in zip(boxes, scores, label_ids):
                xmin, ymin, xmax, ymax = box.tolist()
                center_x, center_y = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0

                if center_x <= width and center_y <= height:
                    cat_id, clean_category = self._resolve_category(label_id.item())
                    s_xmin, s_ymin = max(0.0, xmin), max(0.0, ymin)
                    s_xmax, s_ymax = min(float(width), xmax), min(float(height), ymax)

                    if s_xmax > s_xmin and s_ymax > s_ymin:
                        raw_predictions.append(self._create_sahi_pred(s_xmin, s_ymin, s_xmax, s_ymax, cat_id, clean_category, score.item(), height, width))

        # TIER 3: Optimal Size Images -> Standard Inference
        elif strategy == "STANDARD":
            logger.info(f"[{width}x{height}] Route: STANDARD")
            boxes, scores, label_ids = self._run_owlv2_pass(image, confidence_threshold)

            for box, score, label_id in zip(boxes, scores, label_ids):
                cat_id, clean_category = self._resolve_category(label_id.item())
                xmin, ymin, xmax, ymax = box.tolist()
                
                s_xmin, s_ymin = max(0.0, xmin), max(0.0, ymin)
                s_xmax, s_ymax = min(float(width), xmax), min(float(height), ymax)

                if s_xmax > s_xmin and s_ymax > s_ymin:
                    raw_predictions.append(self._create_sahi_pred(s_xmin, s_ymin, s_xmax, s_ymax, cat_id, clean_category, score.item(), height, width))

        # SAHI Non-Maximum Merging (NMM)
        # Merge overlapping detections
        if len(raw_predictions) > 1:
            postprocessor = NMMPostprocess(match_threshold=bbox_merge_threshold, 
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

        # Add box to detected objects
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

            # EXTRACT LOCAL VECTOR (Cropped Object)
            local_vector = self._get_vision_embedding(cropped_image) if self.db_path else []

            detections.append({
                "category": clean_category,
                "bbox": [xmin, ymin, xmax, ymax],
                "confidence": conf_value,
                "cropped_img_obj": cropped_image,
                "owl_vector" : local_vector
            })

            if visualize:
                draw.rectangle([xmin, ymin, xmax, ymax], outline="cyan", width=3)
                label_text = f"{clean_category} ({conf_value:.2f})"
                draw.rectangle([xmin, max(0, ymin - 15), xmin + 120, ymin], fill="cyan")
                draw.text((xmin + 5, max(0, ymin - 13)), label_text, fill="black", font=font)

                # save objects in a crops folder
                if crop_dir and os.path.exists(crop_dir):
                    crop_name = f"{image_file_name}_crop_{idx}_{clean_category}_con_{conf_value:.2f}.png"
                    crop_img_path = os.path.join(crop_dir, crop_name)
                    cropped_image.save(crop_img_path)
                    logger.info(f"Saved cropped {crop_img_path}")


        if visualize and annotation_dir and os.path.exists(annotation_dir):
            # save annotations in annotation folder
            anno_name = f"annotated_{image_file_name}.png"
            viz_path = os.path.join(annotation_dir, anno_name)
            viz_img.save(viz_path)
            logger.info(f"Saved annotated Image to {viz_path}")

        
        image_id = None
        if self.db_path : # and os.path.exists(self.db_path):
            image_id, detections = self._save_to_database(image_path, 
                                                          metadata=metadata, 
                                                          global_vector=global_vector,
                                                          objects_found=detections)
            logger.info(f"Saved Image_ID {image_id} with {len(detections)} detections to SQLite.")

        return image_id, metadata, detections, viz_img

    def process_directory(self, image_dir: str, 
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

        valid_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for file_name in valid_files:
            image_path = os.path.join(image_dir, file_name)
            logger.info(f"Processing: {file_name}")
            
            try:
                image_id, metadata, objects, viz_img = self.process_image(image_path,
                                                                          crop_dir=crop_dir,
                                                                          annotation_dir=annotation_dir,
                                                                          visualize=visualize,
                                                                          **kwargs)
                
                logger.info(f"Found {len(objects)} objects in {file_name}")
               
            except Exception as e:
                logger.error(f"Error processing {file_name}: {e}")

    # Internal Helpers
    def _save_to_database(self, 
                          image_path: str, 
                          metadata: Dict[str, Any], 
                          global_vector: List,
                          objects_found: List[Dict[str, Any]]
                         ) -> Tuple[int, List[Dict[str, Any]]]:
        """
        Saves image metadata and Stage 1 detections to SQLite.
        Injects the generated 'detection_id' into each dictionary in 'objects_found'.
        """
        dir_path = os.path.dirname(os.path.abspath(image_path))
        file_name = os.path.basename(image_path)
        
        metadata_str = metadata
        if isinstance(metadata, Dict):
            metadata_str = json.dumps(metadata)

        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA journal_mode = WAL;")

            # 1. Resolve Directory ID
            cursor.execute("INSERT OR IGNORE INTO directories (dir_path) VALUES (?)", (dir_path,))
            cursor.execute("SELECT dir_id FROM directories WHERE dir_path = ?", (dir_path,))
            dir_id = cursor.fetchone()[0]

            # 2. Insert Main Image Record
            global_vector_json = json.dumps(global_vector if global_vector else [])
            cursor.execute(
                """
                INSERT INTO images (dir_id, file_name, metadata, global_vector)
                VALUES (?, ?, ?, ?)
                """,
                (dir_id, file_name, metadata_str, global_vector_json)
            )
            image_id = cursor.lastrowid
            logger.info(f"Saved {image_id} images table")

            # 3. Insert Detections
            for obj in objects_found:
                bbox_json = json.dumps(obj["bbox"])
                local_vector_json = json.dumps(obj.get("owl_vector", []))
                cursor.execute(
                    """
                    INSERT INTO detections (image_id, category, bbox, confidence, owl_vector)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (image_id, obj["category"], bbox_json, float(obj["confidence"]), local_vector_json)
                )
                obj["detection_id"] = cursor.lastrowid
                logger.info(f"Saved {image_id} : {obj["detection_id"]} in detections table")

        return image_id, objects_found

    def _resolve_category(self, label_id: int) -> Tuple[int, str]:
        matched_prompt = self.categories[label_id]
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