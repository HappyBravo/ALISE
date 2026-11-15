# Stage 2: Universal Pipeline (Qwen3-VL)

**File Location:** `PROJECT_ROOT/pipeline/universal/stage2_universal.py`

This class handles Stage 2 analysis for all non-character objects detected by OWLv2 (e.g., Vehicles, Nature, Cityscapes, Furniture, Texts). It leverages Qwen3-VL-4B-Instruct running locally via `llama-cpp-python` and CUDA to dynamically extract descriptions and tags based on the object's structural category.

---

## 🏗️ Class Initialization

```python
from pipeline.universal.stage2_universal import UniversalPipeline

pipeline = UniversalPipeline(
    hf_cache_dir="./models",
    db_path="databases/image_pipeline.db", # Set to None to skip DB writes
    device="cuda",                         # "cuda" or "cpu"
    context_size=2048,                     # 2048 recommended for 768px images
    max_output_tokens=256,
    temperature=0.1                        # Low temp for strict data extraction
)

```

## 🛠️ Core Methods

### `process_crop(detection_id, crop_pil, category, verbose=False)`

**The primary entry point for inference.**
Orchestrates base64 image encoding, dynamic prompting, VLM inference, output parsing, and database storage.

* **Inputs:**
* `detection_id` (int): The SQLite primary key passed from Stage 1.
* `crop_pil` (str | PIL.Image): The cropped bounding box image.
* `category` (str): The raw object classification from OWLv2 (e.g., `"automobile"`).


* **Returns:** A dictionary containing `"category"`, `"description"`, and `"tags"`.

### `load_model()`

Automatically called during initialization. Downloads the Qwen3-VL `.gguf` weights and the multimodal projector to `hf_cache_dir` if they don't exist. Initializes the LLaVA chat handler and loads the model into RAM/VRAM.

### `release_vram()`

Automatically called on class deletion (`__del__`). Forcibly unloads the LLM, the vision projector, and triggers Python garbage collection and PyTorch `empty_cache()` to free up GPU memory.

---

## ⚙️ Internal & Helper Methods (Automatic)

* **`_normalize_category(raw_category)`:** Maps synonyms to core categories. For example, `"automobile"`, `"car"`, and `"truck"` automatically become `"Vehicle"`. Unknown categories are neatly capitalized.
* **`_build_instruction(detected_category)`:** Generates the highly restrictive prompt tailored to the normalized category, instructing the LLM to skip conversational filler and output only `DESCRIPTION:` and `TAGS:`.
* **`_parse_output(category, raw_output)`:** Safely extracts the data, stripping out LLM hallucinations like numbered lists (`1.`) or key-value pairs (`color=blue`).
* **`_image_to_base64(image_input, max_size=768)`:** Handles Pillow downscaling in-memory to keep LLM context token usage low.
* **`save_universal_data(detection_id, parsed_record)`:** An ACID-compliant batch SQLite execution. Dynamically manages the vocabulary in the `tags` table and saves mappings. *Fails silently and safely if the `description` column does not exist in the database.*

---

## ⚠️ Edge Cases Handled

* **The "Text" Category Bypass:** If OWLv2 categorizes a crop as `"Text"` (or `"OCR"`), the visual prompt is completely overridden. The model is forced to transcribe the exact text as the `DESCRIPTION` and output the language (e.g., `["text", "japanese"]`) as the `TAGS`.
* **LLM Formatting Rebellion:** If the model outputs `TAGS: [color=blue, style=modern]`, the parser strips the keys and saves `["blue", "modern"]`.
* **Empty Inference:** If the model fails to extract tags (e.g., a blurry image returns `[]`), the pipeline safely skips the SQLite database insertion to prevent polluting the mapping tables.
* **Specific Landmarks/Brands:** The prompt explicitly forces Qwen to extract proper nouns (like "Taj Mahal" or "Ford Mustang") into the `tags` array rather than hiding them solely inside the description paragraph.

```