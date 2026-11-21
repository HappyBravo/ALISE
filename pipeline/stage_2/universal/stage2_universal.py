import os
import io
import gc
import re
import json
import base64
import sqlite3
import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Dict, List, Union, Any, Set, Tuple

try:
    from nltk.stem import WordNetLemmatizer
    _LEMMATIZER = WordNetLemmatizer()
except Exception:
    _LEMMATIZER = None

import torch
from PIL import Image
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "and", "or", "that", "this", "it",
    "show", "me", "find", "search", "image", "images", "photo", "photos", "picture", "pictures"
}


class UniversalPipeline:
    """
    Optimized Stage 2 Pipeline: Universal Object Analysis & Search Query Expansion using Qwen3-VL (GGUF).
    - Adaptive image downscaling (448px general / 640px OCR) to slash vision prefill latency.
    - Background CPU prefetching for base64 encoding while GPU decodes.
    - Batched SQLite transactions (save_universal_batch).
    """

    def __init__(self,
                 hf_cache_dir: str,
                 db_path: Optional[str] = None,
                 device: str = "cpu",
                 context_size: int = 1024,          # Fits 448/640px vision tokens + compact prompt + output cleanly
                 max_output_tokens: int = 128,
                 temperature: float = 0.1,
                 load_vision: bool = True,
                 general_max_size: int = 448,
                 ocr_max_size: int = 640
                 ):
        self.pipeline_name = "stage2_universal_pipeline"

        self.hf_cache_dir = hf_cache_dir
        self.db_path = db_path
        self.load_vision = load_vision

        target_device = "cuda" if device in ("gpu", "cuda") and torch.cuda.is_available() else "cpu"
        self.device = torch.device(target_device)
        self.is_on_gpu = self.device.type == "cuda"

        self.context_size = context_size
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self.model_repeat_penalty = 1.15
        self.general_max_size = general_max_size
        self.ocr_max_size = ocr_max_size

        self.llm = None
        self.chat_handler = None

        mode_label = "Vision+Text" if self.load_vision else "Text-Only"
        logger.info(f"Initializing Universal Pipeline [{mode_label}] on {'GPU' if self.is_on_gpu else 'CPU'}")
        self.load_model()

    def load_model(self) -> None:
        """Loads Qwen3-VL GGUF model (and vision handler if enabled) from cache."""
        try:
            os.makedirs(self.hf_cache_dir, exist_ok=True)

            repo_id = "Qwen/Qwen3-VL-4B-Instruct-GGUF"
            llm_filename = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
            vision_filename = "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"

            logger.info("Checking local HuggingFace cache for Qwen3-VL weights...")
            llm_path = hf_hub_download(
                repo_id=repo_id,
                filename=llm_filename,
                cache_dir=self.hf_cache_dir
            )

            if self.load_vision:
                vision_path = hf_hub_download(
                    repo_id=repo_id,
                    filename=vision_filename,
                    cache_dir=self.hf_cache_dir
                )
                logger.info("Initializing Llava15ChatHandler vision handler...")
                self.chat_handler = Llava15ChatHandler(
                    clip_model_path=vision_path,
                    verbose=False
                )
            else:
                self.chat_handler = None
                logger.info("Skipping vision projector (load_vision=False) to save VRAM.")

            n_threads = max(4, (os.cpu_count() or 8) // 2)
            logger.info(f"Loading Qwen3-VL into memory (n_ctx={self.context_size}, n_threads={n_threads})...")
            self.llm = Llama(
                model_path=llm_path,
                chat_handler=self.chat_handler,
                verbose=False,
                repeat_penalty=self.model_repeat_penalty,
                n_ctx=self.context_size,
                n_batch=1024,
                n_gpu_layers=-1 if self.is_on_gpu else 0,
                n_threads=n_threads,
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

    # =========================================================================
    # IMAGE CROP ANALYSIS (INGEST & VISUAL SEARCH)
    # =========================================================================
    def _image_to_base64(self, image_input: Union[str, Image.Image], max_size: int = 448) -> str:
        """Reads, downscales, and converts an image to a JPEG base64 data URI."""
        if isinstance(image_input, str):
            if not os.path.exists(image_input):
                raise FileNotFoundError(f"Image not found at {image_input}")
            with Image.open(image_input) as opened:
                img = opened.convert('RGB')
        elif isinstance(image_input, Image.Image):
            img = image_input.copy()
            if img.mode != 'RGB':
                img = img.convert('RGB')
        else:
            raise TypeError("Expected image path as string or PIL Image object.")

        if max(img.size) > max_size:
            img.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=82)
        encoded_string = base64.b64encode(buffer.getvalue()).decode('utf-8')
        buffer.close()
        img.close()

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

        return (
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

    def _parse_output(self, category: str, raw_output: str) -> Dict[str, Any]:
        """Parses the strict text delimiter format for image crop analysis."""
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
                        t = t.strip().strip('"\'')
                        if '=' in t:
                            t = t.split('=')[-1].strip()
                        t = re.sub(r'^\d+\.\s*', '', t).strip()
                        if t and t != '?':
                            cleaned_tags.append(t.lower())

                    db_record["tags"] = list(dict.fromkeys(cleaned_tags))

            if category == "Text" and db_record["tags"]:
                final_text_tags = ['text']
                for t in db_record["tags"]:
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

        category_map = {
            "Person":    ["person", "people", "human", "man", "woman", "portrait", "face", "selfie"],
            "Character": ["character", "anime", "manga", "cartoon", "illustration", "waifu", "chibi", "vtuber"],
            "Vehicle":   ["vehicle", "automobile", "car", "truck", "bus", "motorcycle", "bike", "boat", "airplane", "train"],
            "Nature":    ["nature", "landscape", "plant", "tree", "flower", "animal", "wildlife", "mountain", "ocean", "water"],
            "City":      ["city", "urban", "building", "architecture", "town", "street", "landmark", "monument", "house", "bridge"],
            "Text":      ["text", "words", "sign", "typography", "ocr", "document", "writing", "screenshot", "quote"]
        }

        for std_category, synonyms in category_map.items():
            if cat_lower in synonyms:
                return std_category

        return raw_category.capitalize()

    def _infer_prepared_crop(self,
                             detection_id: int,
                             category: str,
                             image_data: str,
                             verbose: bool = False) -> Dict[str, Any]:
        """Runs VLM inference on a pre-encoded base64 crop."""
        text_prompt = self._build_instruction(category)
        if verbose:
            print(text_prompt)

        token_budget = max(self.max_output_tokens, 160) if category == "Text" else min(self.max_output_tokens, 110)

        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a concise data-extraction AI. Follow the exact 2-line format."
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text_prompt},
                        {"type": "image_url", "image_url": {"url": image_data}}
                    ]
                }
            ],
            max_tokens=token_budget,
            temperature=self.temperature,
            repeat_penalty=self.model_repeat_penalty
        )

        raw_output = response["choices"][0]["message"]["content"]
        if verbose:
            print(raw_output)

        parsed_record = self._parse_output(category, raw_output)
        if verbose:
            print(parsed_record)

        return parsed_record

    def process_crop(self,
                     detection_id: int,
                     crop_pil: Union[str, Image.Image],
                     category: str,
                     verbose: bool = False,
                     auto_save: bool = True) -> Dict[str, Any]:
        """Orchestrates base64 conversion, prompt building, VL inference, parsing, and DB storage."""
        if self.llm is None:
            raise RuntimeError("LLM is not loaded. Call load_model() first.")
        if not self.load_vision or self.chat_handler is None:
            raise RuntimeError("Vision handler is not loaded. Initialize with load_vision=True to process images.")

        if isinstance(crop_pil, Image.Image):
            if crop_pil.width < 30 or crop_pil.height < 30:
                return {}
        elif isinstance(crop_pil, str):
            with Image.open(crop_pil) as tmp_img:
                if tmp_img.width < 30 or tmp_img.height < 30:
                    return {}

        norm_cat = self._normalize_category(category)
        target_size = self.ocr_max_size if norm_cat == "Text" else self.general_max_size
        image_data = self._image_to_base64(crop_pil, max_size=target_size)

        parsed_record = self._infer_prepared_crop(detection_id, norm_cat, image_data, verbose=verbose)

        if not parsed_record.get("tags"):
            logger.warning(
                f"Detection {detection_id} yielded no tags "
                f"(LLM Description: '{parsed_record.get('description')}'). Skipping database insertion."
            )
            return parsed_record

        if auto_save and self.db_path:
            self.save_universal_data(detection_id=detection_id, parsed_record=parsed_record)

        return parsed_record

    def process_batch(self,
                      items: List[Tuple[int, Union[str, Image.Image], str]],
                      verbose: bool = False,
                      db_flush_every: int = 25,
                      cancel_check=None
                      ) -> Dict[int, Dict[str, Any]]:
        """
        Processes a list of (detection_id, crop_pil, category) items:
        - Prefetches base64 JPEG encoding on background CPU threads while GPU runs VLM inference.
        - Flushes parsed results to SQLite in batched ACID transactions.
        """
        if self.llm is None:
            raise RuntimeError("LLM is not loaded. Call load_model() first.")
        if not self.load_vision or self.chat_handler is None:
            raise RuntimeError("Vision handler is not loaded.")
        if not items:
            return {}

        results_map: Dict[int, Dict[str, Any]] = {}
        pending_db: List[Tuple[int, Dict[str, Any]]] = []

        def _prep_item(item: Tuple[int, Union[str, Image.Image], str]) -> Optional[Tuple[int, str, str]]:
            det_id, crop_obj, raw_cat = item
            if isinstance(crop_obj, Image.Image) and (crop_obj.width < 30 or crop_obj.height < 30):
                return None
            norm_cat = self._normalize_category(raw_cat)
            target_size = self.ocr_max_size if norm_cat == "Text" else self.general_max_size
            b64_uri = self._image_to_base64(crop_obj, max_size=target_size)
            return det_id, norm_cat, b64_uri

        # Bounded sliding-window prefetch (4 items ahead) keeps RAM usage minimal
        prefetch_window = 4
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = []
            next_submit = 0

            while next_submit < min(prefetch_window, len(items)):
                futures.append(pool.submit(_prep_item, items[next_submit]))
                next_submit += 1

            idx = 0
            while idx < len(futures):
                if cancel_check is not None:
                    cancel_check()

                prepared = futures[idx].result()
                futures[idx] = None  # Free future reference immediately

                if next_submit < len(items):
                    futures.append(pool.submit(_prep_item, items[next_submit]))
                    next_submit += 1

                idx += 1
                if prepared is None:
                    continue

                det_id, norm_cat, b64_uri = prepared
                parsed = self._infer_prepared_crop(det_id, norm_cat, b64_uri, verbose=verbose)
                results_map[det_id] = parsed

                if self.db_path and parsed.get("tags"):
                    pending_db.append((det_id, parsed))
                    if len(pending_db) >= db_flush_every:
                        self.save_universal_batch(pending_db)
                        pending_db.clear()

        if self.db_path and pending_db:
            self.save_universal_batch(pending_db)
            pending_db.clear()

        return results_map

    # =========================================================================
    # TEXT-ONLY QUERY EXPANSION (TEXT & HYBRID SEARCH)
    # =========================================================================
    def _lemmatize_word(self, word: str) -> str:
        w = re.sub(r"[^a-z0-9]+", "", word.lower())
        if not w or len(w) <= 1:
            return ""
        if _LEMMATIZER is not None:
            try:
                lemma = _LEMMATIZER.lemmatize(w, pos="n")
                if lemma == w:
                    lemma = _LEMMATIZER.lemmatize(w, pos="v")
                return lemma
            except LookupError:
                pass
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            return w[:-1]
        return w

    def normalize_expanded_tags(self, raw_tag_lines: List[str], include_phrases: bool = True) -> List[str]:
        """Turns Qwen's TAGS output into deduplicated atomic terms and underscore phrases."""
        result: List[str] = []
        seen: Set[str] = set()

        def _push(term: str) -> None:
            if term and term not in seen:
                seen.add(term)
                result.append(term)

        for item in raw_tag_lines:
            if not item or not item.strip():
                continue

            parts = re.split(r"[\s_\-/]+", item.strip().lower())
            lemmas = [
                lem for p in parts
                if (lem := self._lemmatize_word(p)) and lem not in _STOPWORDS
            ]
            if not lemmas:
                continue

            for tok in lemmas:
                _push(tok)

            if include_phrases and len(lemmas) >= 2:
                if len(lemmas) >= 3:
                    _push("_".join(lemmas[:2]))
                _push("_".join(lemmas))

        return result

    def _build_text_expansion_prompt(self,
                                     text_query: str,
                                     valid_categories: Optional[List[str]] = None) -> str:
        """Compact delimiter prompt (~100 tokens) to minimize KV cache and decode latency."""
        cats_str = ", ".join(
            valid_categories or ["Person", "Character", "Vehicle", "Nature", "City", "Text", "Accessory", "Clothes"]
        )

        return (
            f"Query: \"{text_query}\"\n"
            f"Valid Categories: [{cats_str}]\n\n"
            f"Rules: No explanations, numbering, or key=value pairs. "
            f"Include Danbooru tags (e.g., red_hair, 1girl) for anime queries, and exact names/brands/OCR in KEYWORDS. "
            f"Only output COLORS if explicitly mentioned or directly implied (e.g., snow->white, night->dark); NEVER guess colors, and never put colors in TAGS. "
            f"Keep VISUAL_QUERIES under 6 words each.\n"
            f"Output ONLY these 5 lines:\n"
            f"CATEGORIES: [matching valid categories or empty]\n"
            f"TAGS: [5-10 lowercase object/attribute tags, NO colors]\n"
            f"COLORS: [explicit colors only, else empty]\n"
            f"KEYWORDS: [exact names/brands/OCR or empty]\n"
            f"VISUAL_QUERIES: [2-3 short visual phrases (under 10 words each) for image-text embedding]"
        )

    @staticmethod
    def _parse_bracket_list(raw_value: str) -> List[str]:
        cleaned = raw_value.strip().strip('[]')
        if not cleaned or cleaned.lower() in ("none", "n/a", "null", "empty"):
            return []

        items = []
        for token in cleaned.split(','):
            token = token.strip().strip('"\'`')
            if '=' in token:
                token = token.split('=')[-1].strip()
            token = re.sub(r'^\d+\.\s*', '', token).strip()
            if token and token.lower() not in ("none", "n/a", "null", "?"):
                items.append(token.lower())
        return list(dict.fromkeys(items))

    def _parse_text_expansion(self, raw_output: str, original_query: str) -> Dict[str, Any]:
        parsed = {
            "original_query": original_query.strip(),
            "categories": [],
            "tags": [],
            "colors": [],
            "keywords": [],
            "visual_queries": []
        }

        field_prefixes = {
            "CATEGORIES:": "categories",
            "TAGS:": "tags",
            "COLORS:": "colors",
            "KEYWORDS:": "keywords",
            "VISUAL_QUERIES:": "visual_queries",
        }

        try:
            for line in raw_output.split('\n'):
                line_stripped = line.strip()
                line_upper = line_stripped.upper()

                for prefix, key in field_prefixes.items():
                    if prefix in line_upper:
                        split_idx = line_upper.find(prefix) + len(prefix)
                        parsed[key] = self._parse_bracket_list(line_stripped[split_idx:])
                        break

            parsed["categories"] = list(dict.fromkeys(
                self._normalize_category(c).lower() for c in parsed["categories"]
            ))

            expanded_tags = self.normalize_expanded_tags(
                raw_tag_lines=parsed["tags"] + parsed["colors"] + parsed["keywords"],
                include_phrases=True
            )

            query_lower = original_query.lower()
            lighting_cues = {"night", "dark", "sunset", "sunrise", "snow", "golden", "neon", "monochrome", "bw", "black and white"}
            has_lighting_cue = any(cue in query_lower for cue in lighting_cues)
            parsed["colors"] = [
                c for c in parsed["colors"]
                if c in query_lower or has_lighting_cue
            ]

            if not expanded_tags:
                raw_tokens = re.findall(r"[a-zA-Z0-9_'-]+", original_query.lower())
                expanded_tags = [t for t in raw_tokens if len(t) > 1 and t not in _STOPWORDS]

            parsed["tags"] = list(dict.fromkeys(expanded_tags))

            if not parsed["visual_queries"]:
                parsed["visual_queries"] = [original_query.strip()]
            elif original_query.strip().lower() not in [q.lower() for q in parsed["visual_queries"]]:
                if len(original_query.strip().split()) <= 10:
                    parsed["visual_queries"].insert(0, original_query.strip())

            parsed["visual_queries"] = parsed["visual_queries"][:3]

        except Exception as e:
            logger.error(f"Text expansion parsing error: {e}\nRaw Output:\n{raw_output}")
            parsed["visual_queries"] = [original_query.strip()]

        return parsed

    def expand_text_query(self,
                          text_query: str,
                          valid_categories: Optional[List[str]] = None,
                          verbose: bool = False) -> Dict[str, Any]:
        """Expands a user text query into structured search filters and visual phrases."""
        if self.llm is None:
            raise RuntimeError("LLM is not loaded. Call load_model() first.")
        if not text_query or not text_query.strip():
            return {
                "original_query": "",
                "categories": [],
                "tags": [],
                "colors": [],
                "keywords": [],
                "visual_queries": []
            }

        prompt = self._build_text_expansion_prompt(text_query.strip(), valid_categories)
        if verbose:
            print(prompt)

        logger.info(f"Expanding text query with Qwen3-VL: '{text_query}'")
        response = self.llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise search query expansion AI. Follow the requested format exactly."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=self.max_output_tokens,
            temperature=self.temperature,
            repeat_penalty=self.model_repeat_penalty
        )

        raw_output = response["choices"][0]["message"]["content"]
        if verbose:
            print(raw_output)

        parsed = self._parse_text_expansion(raw_output, text_query)
        if verbose:
            print(parsed)

        return parsed

    # =========================================================================
    # DATABASE PERSISTENCE
    # =========================================================================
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

    def save_universal_batch(self,
                             batch_entries: List[Tuple[int, Dict[str, Any]]],
                             confidence: float = 1.0) -> None:
        """Persists a batch of Stage 2 Universal records in one ACID transaction."""
        if not self.db_path or not batch_entries:
            return

        with sqlite3.connect(self.db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA synchronous = NORMAL;")
            cursor.execute("PRAGMA temp_store = MEMORY;")

            tag_cache: Dict[str, int] = {}
            desc_updates = []
            mappings_to_insert = []

            for detection_id, parsed_record in batch_entries:
                description = parsed_record.get("description", "")
                if description:
                    desc_updates.append((description, detection_id))

                tag_type = parsed_record.get("category", "General Object")
                for tag in parsed_record.get("tags", []):
                    tag_id = self._get_or_create_tag(cursor, tag, tag_type, cache=tag_cache)
                    mappings_to_insert.append((detection_id, tag_id, self.pipeline_name, confidence))

            if desc_updates:
                cursor.executemany(
                    "UPDATE detections SET description = ? WHERE detection_id = ?",
                    desc_updates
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

    def save_universal_data(self,
                            detection_id: int,
                            parsed_record: Dict[str, Any],
                            confidence: float = 1.0) -> None:
        """Single-detection persistence wrapper (backwards-compatible)."""
        self.save_universal_batch([(detection_id, parsed_record)], confidence=confidence)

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


# if __name__ == "__main__":
#     from dotenv import dotenv_values

#     config = dotenv_values(".env")
#     hf_cache = config.get('HF_CUSTOM_CACHE', './models')
#     image_dir = config.get('IMAGES', '.')
#     device_type = "cuda" if torch.cuda.is_available() else "cpu"

#     pipeline = UniversalPipeline(
#         hf_cache_dir=hf_cache,
#         db_path=None,
#         device=device_type
#     )

#     sample_image = os.path.join(image_dir, 'cropped', 'sample7_crop_4_object_con_0.25.png')
#     if os.path.exists(sample_image):
#         image = Image.open(sample_image).convert("RGB")
#         output = pipeline.process_crop(
#             detection_id=1,
#             crop_pil=image,
#             category="Vehicle",
#             verbose=True
#         )
#         logger.info(f"Final output: {output}")

#     del pipeline