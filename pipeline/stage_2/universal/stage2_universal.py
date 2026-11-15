import os
import io
import gc
import json
import base64
import sqlite3
import logging
import traceback
from typing import Optional, Dict, List, Union

import torch
from PIL import Image
from dotenv import dotenv_values
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler

# Configure logging
logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class UniversalPipeline:
    """
    Stage 2 Pipeline: Universal Object Analysis using Qwen3-VL (GGUF).
    Analyzes non-character crops (Vehicles, Nature, City, Text, etc.).
    Extracts descriptive tags and a brief scene description.
    """

    def __init__(self,
                hf_cache_dir: str,
                db_path: Optional[str] = None,
                device: str = "cpu",
                context_size: int = 2048, # 2048 provides room for 768x768 image tokens + prompt context
                max_output_tokens: int = 256,
                temperature: float = 0.1
                ):
        self.pipeline_name = "stage2_universal_pipeline"
        
        self.hf_cache_dir = hf_cache_dir
        self.db_path = db_path
        
        self.device = torch.device(device)
        self.is_on_gpu = self.device.type == 'cuda'
        
        self.context_size = context_size
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.model_repeat_penalty = 1.2
        
        # Initialize attributes to safely support cleanup
        self.llm = None
        self.chat_handler = None
        
        logger.info(f"Initializing Universal Pipeline on {'GPU' if self.is_on_gpu else 'CPU'}")
        self.load_model()

    def load_model(self) -> None:
        """Downloads (if necessary) and initializes the Qwen3-VL GGUF model and vision handler."""
        try:
            os.makedirs(self.hf_cache_dir, exist_ok=True)
            
            repo_id = "Qwen/Qwen3-VL-4B-Instruct-GGUF" 
            llm_filename = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
            vision_filename = "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
            
            logger.info("Checking local HuggingFace cache for Qwen3-VL weights...")
            
            llm_path = hf_hub_download(repo_id=repo_id, 
                                        filename=llm_filename, 
                                        cache_dir=self.hf_cache_dir
                                    )
            
            vision_path = hf_hub_download(repo_id=repo_id, 
                                        filename=vision_filename,
                                        cache_dir=self.hf_cache_dir
                                        )
            
            logger.info("Initializing Llava15ChatHandler vision handler...")
            self.chat_handler = Llava15ChatHandler(clip_model_path=vision_path,
                                                    verbose=False
                                                    )
            
            logger.info("Loading Qwen3-VL into memory...")
            self.llm = Llama(model_path=llm_path,
                            chat_handler=self.chat_handler,
                            verbose=False,
                            repeat_penalty=self.model_repeat_penalty,
                            n_ctx=self.context_size,
                            n_gpu_layers=-1 if self.is_on_gpu else 0,
                            n_threads=4,
                            flash_attn=True
                            )
            logger.info("Universal Model loaded successfully.")
            
        except Exception as e:
            logger.error(f"Failed to load Qwen3-VL model: {e}")
            self.release_vram()
            raise e

    def release_vram(self) -> None:
        """Safely unloads the LLM and vision handler to free up VRAM."""
        try:
            logger.info("Releasing Qwen3-VL VRAM...")
            if hasattr(self, "llm") and self.llm is not None:
                del self.llm
                self.llm = None
                
            if hasattr(self, "chat_handler") and self.chat_handler is not None:
                del self.chat_handler
                self.chat_handler = None

            gc.collect()

            if torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                except Exception as e:
                    logger.error(f"CUDA empty cache error: {e}")
            
            logger.info("VRAM release complete.")
            
        except Exception as e:
            logger.error(f"Error releasing VRAM: {e}")
            logger.debug(traceback.format_exc())

    def _image_to_base64(self, image_input: Union[str, Image.Image], max_size: int = 768) -> str:
        """Reads, downscales, and converts an image to a base64 string."""
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image not found at {image_input}")
            img = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            img = image_input.copy()
        else:
            raise TypeError("Expected image path as string or PIL Image object.")
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        # Resizes in-place while keeping aspect ratio intact
        img.thumbnail((max_size, max_size))
        
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=85)
        encoded_string = base64.b64encode(buffer.getvalue()).decode('utf-8')
        buffer.close()
        
        return f"data:image/jpeg;base64,{encoded_string}"

    def _build_instruction(self, detected_category: str) -> str:
        """Constructs the strict delimiter prompt logic based on the object category."""
        
        if detected_category == "Text":
            return (
                "Analyze this image crop, which features text.\n\n"
                "Focus your analysis STRICTLY on identifying the language and transcribing the text exactly as written (OCR). "
                "Do not describe the visual appearance of the image.\n\n"
                "Output your response EXACTLY in this format, with no other text or numbers:\n"
                "DESCRIPTION: <insert exact transcribed text here>\n"
                "TAGS: [text, <insert language name here>]"
            )

        if detected_category == "Vehicle":
            focus = "State the vehicle type, color, make, design style, and count. Describe the scene around it."
        elif detected_category == "Nature":
            focus = "Identify the natural element (plant, tree, ocean, sky, etc.). Describe the objects and the overall nature scene."
        elif detected_category == "City":
            focus = "Identify the city objects or famous landmarks. Count the key objects and describe the urban scene."
        else:
            focus = "Identify and count the primary objects, then briefly describe the scene."
            detected_category = "Object"

        prompt = (
            f"Analyze this image crop, which features a primary subject classified as: {detected_category}.\n\n"
            f"Focus strictly on this {detected_category}. {focus}\n"
            f"Extract descriptive tags (objects, colors, weather, background).\n\n"
            f"CRITICAL RULES:\n"
            f"- DO NOT use numbered lists (1., 2.).\n"
            f"- DO NOT use key-value pairs (like color=blue). Just output the value (blue).\n"
            f"- If you identify a specific famous landmark, brand, or model, you MUST include its exact proper name as a tag (e.g., taj mahal, ford mustang).\n"
            f"- Output EXACTLY this format and nothing else:\n"
            f"DESCRIPTION: <insert brief description here>\n"
            f"TAGS: [tag1, tag2, tag3]"
        )
        
        return prompt

    def _parse_output(self, category: str, raw_output: str) -> Dict:
        """Parses the strict text delimiter format, safely handling LLM formatting quirks."""
        db_record = {
            "category": category, 
            "description": "",
            "tags": []
        }
        
        try:
            for line in raw_output.split('\n'):
                line = line.strip()
                line_upper = line.upper()
                
                if "DESCRIPTION:" in line_upper:
                    split_idx = line_upper.find("DESCRIPTION:") + 12
                    db_record["description"] = line[split_idx:].strip()
                    
                elif "TAGS:" in line_upper:
                    split_idx = line_upper.find("TAGS:") + 5
                    raw_tags = line[split_idx:].strip().strip('[]')
                    
                    cleaned_tags = []
                    for t in raw_tags.split(','):
                        t = t.strip()
                        if '=' in t:
                            t = t.split('=')[-1].strip()
                        if t and t != '?':
                            cleaned_tags.append(t.lower())
                            
                    db_record["tags"] = cleaned_tags

            # --- POST-PROCESSING FIX FOR TEXT CATEGORY ---
            if category == "Text" and db_record["tags"]:
                final_text_tags = ['text']
                for t in db_record["tags"]:
                    # Keep the tag only if it's the language name (not 'text' and not the transcribed text itself)
                    if t != 'text' and t not in db_record["description"].lower():
                        final_text_tags.append(t)
                db_record["tags"] = final_text_tags

            logger.info(f"[{category}] Extracted {len(db_record['tags'])} tags.")
            return db_record

        except Exception as e:
            logger.error(f"Parsing Error: {e}\nRaw Output:\n{raw_output}")
            return db_record
    
    def _normalize_category(self, raw_category: str) -> str:
        """Normalizes and maps raw object categories to standardized pipeline categories."""
        if not raw_category:
            return "Object"
            
        cat_lower = raw_category.strip().lower()
        
        # Define synonym mappings
        category_map = {
            "Vehicle": ["vehicle", "automobile", "car", "truck", "bus", "motorcycle", "bike", "boat", "airplane", "train"],
            "Nature":  ["nature", "landscape", "plant", "tree", "flower", "animal", "wildlife", "mountain", "ocean", "water"],
            "City":    ["city", "urban", "building", "architecture", "town", "street", "landmark", "monument", "house", "bridge"],
            "Text":    ["text", "words", "sign", "typography", "ocr", "document", "writing"]
        }
        
        # Check against synonyms
        for std_category, synonyms in category_map.items():
            if cat_lower in synonyms:
                return std_category
                
        # If it's a completely different category (e.g., "Food", "Furniture"), just capitalize it neatly
        return raw_category.capitalize()
    
    def process_crop(self, detection_id: int, crop_pil: Union[str, Image.Image], category: str, verbose = False) -> Dict:
        """Orchestrates base64 conversion, prompt building, VL inference, parsing, and database storage."""
        if self.llm is None:
            raise RuntimeError("LLM is not loaded. Call load_model() first.")
        
        if crop_pil.width < 30 or crop_pil.height < 30:
            print(f"Skipping image ({crop_pil.width}x{crop_pil.height})")
            # raise ValueError(f"Image dimensions ({crop_pil.width}x{crop_pil.height}) are smaller than the 30x30px minimum.")
            return {}
        
        # 1. Prepare data
        category = self._normalize_category(category)
        image_data = self._image_to_base64(crop_pil)
        text_prompt = self._build_instruction(category)

        if verbose :
            print(text_prompt)

        # 2. Execute Inference
        logger.info(f"Running Qwen3-VL inference for detection {detection_id} [{category}]...")
        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content" : "You are a precise data-extraction AI. Follow the requested format exactly."
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_prompt},
                        {"type": "image_url", "image_url": {"url": image_data}}
                    ]
                }
            ],
            max_tokens=self.max_output_tokens,
            temperature=self.temperature,
            repeat_penalty=self.model_repeat_penalty
        )

        # 3. Parse and structure output
        raw_output = response["choices"][0]["message"]["content"]
        if verbose:
            print(raw_output)

        parsed_record = self._parse_output(category, raw_output)
        if verbose :
            print(parsed_record)
            input()
        # --- SKIP DATABASE UPDATE IF NO TAGS FOUND ---
        if not parsed_record.get("tags"):
            logger.warning(f"Detection {detection_id} yielded no tags (LLM Description: '{parsed_record.get('description')}'). Skipping database insertion.")
            return parsed_record

        # 4. Save to Database
        if self.db_path:
            self.save_universal_data(
                            detection_id=detection_id,
                            parsed_record=parsed_record
                        )

        return parsed_record

    def _get_or_create_tag(self, cursor: sqlite3.Cursor, tag_name: str, tag_type: str) -> int:
        """Helper to manage the shared vocabulary and retrieve the tag_id."""
        cursor.execute(
                "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
                (tag_name, tag_type)
            )
        cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (tag_name,))
        result = cursor.fetchone()
        if not result:
            raise RuntimeError(f"Database error: Could not retrieve tag_id for {tag_name}")
        
        return result[0]

    def save_universal_data(self, detection_id: int, 
                            parsed_record: Dict, 
                            confidence: float = 1.0) -> None:
        """Saves Stage 2 Universal data in a single ACID-compliant transaction."""
        if not self.db_path:
            return

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            
            # 1. Update the Description in the detections table
            description = parsed_record.get("description", "")
            if description:
                cursor.execute(
                            "UPDATE detections SET description = ? WHERE detection_id = ?",
                            (description, detection_id)
                        )

            mappings_to_insert = []
            tag_type = parsed_record.get("category", "General Object")

            # 2. Prepare Tag Mappings
            for tag in parsed_record.get("tags", []):
                tag_id = self._get_or_create_tag(cursor, tag, tag_type)
                mappings_to_insert.append(
                                    (detection_id, tag_id, self.pipeline_name, confidence)
                                )

            # 3. Batch Execute Mappings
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
        self.release_vram()

if __name__ == "__main__":
    # Example Usage
    config = dotenv_values(".env")
    hf_cache = config.get('HF_CUSTOM_CACHE', './models')
    db_path = os.path.join(config.get('DB_DIR', 'databases'), "image_pipeline.db")
    image_dir = config.get('IMAGES', '.')
    sample_image = os.path.join(image_dir, 'cropped', 'sample7_crop_4_object_con_0.25.png')

    device_type = "cuda" if torch.cuda.is_available() else "cpu"

    pipeline = UniversalPipeline(
        hf_cache_dir=hf_cache,
        db_path=None,  # Set to db_path to enable SQLite writes
        device=device_type
    )

    if os.path.exists(sample_image):
        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category="Vehicle",
            verbose= True
        )
        logger.info(f"Final output: {output}")


    sample_image = "sample16_crop_23_text_con_0.19.png"
    sample_image = os.path.join(image_dir, 'cropped', sample_image)
    category = "Text"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")
        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")

    sample_image = "sample9_crop_2_text_con_0.19.png"
    sample_image = os.path.join(image_dir, 'cropped', sample_image)
    category = "Text"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")
    
    sample_image = "sample5_crop_1_city_con_0.46.png"
    sample_image = os.path.join(image_dir, 'cropped', sample_image)
    category = "Vehile"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")
    
    category = "Nature"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")
    
    category = "City"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")

    sample_image = "sample27_crop_7_city_con_0.42.png"
    sample_image = os.path.join(image_dir, 'cropped', sample_image)
    category = "City"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")

    sample_image = "sample19_crop_2_person_con_0.36.png"
    sample_image = os.path.join(image_dir, 'cropped', sample_image)
    category = "Person"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")
    
    sample_image = "sample25_crop_3_city_con_0.33.png"
    sample_image = os.path.join(image_dir, 'cropped', sample_image)
    category = "City"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")

    sample_image = "sample6_crop_0_automobile_con_0.54.png"
    sample_image = os.path.join(image_dir, 'cropped', sample_image)
    category = "Automobile"
    if os.path.exists(sample_image):
        print(f"Trying {sample_image}")

        image = Image.open(sample_image).convert("RGB")
        output = pipeline.process_crop(
            detection_id=1,
            crop_pil=image,
            category=category,
            verbose= True
        )
        logger.info(f"Final output: {output}")
        
    else:
        logger.error(f"Image not found at {sample_image}")

    del pipeline