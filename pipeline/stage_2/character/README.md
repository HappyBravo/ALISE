# Stage 2: Character Pipeline (CAFormer)

**File Location:** `PROJECT_ROOT/pipeline/character/stage2_character.py`

This class handles Stage 2 analysis exclusively for object bounding boxes categorized as `'character'` by OWLv2. It uses the `animetimm/caformer_b36.dbv4-full` vision model to extract highly accurate Danbooru tags, structural characteristics, canonical character identities, and a 768-dimensional deep visual embedding for facial/identity matching.

---

## 🏗️ Class Initialization

```python
from pipeline.character.stage2_character import CharacterPipeline

pipeline = CharacterPipeline(
    model_id="animetimm/caformer_b36.dbv4-full",
    hf_cache_dir="./models",
    db_path="databases/image_pipeline.db", # Set to None to skip DB writes
    device="cuda",                         # "cuda" or "cpu"
    character_thres=0.25,                  # Confidence threshold for character names
    tags_thres=0.2,                        # Confidence threshold for appearance tags
    top_n_tags=20                          # Max general tags to extract per crop
)

```

## 🛠️ Core Methods

### `process_crop(detection_id, crop_pil)`

**The primary entry point for inference.**
Orchestrates text tag extraction, identity formatting, tag classification, visual vector extraction, and bulk database storage.

* **Inputs:**
* `detection_id` (int): The SQLite primary key passed from Stage 1.
* `crop_pil` (PIL.Image): The cropped bounding box image object.


* **Returns:** A tuple of `(character_names_list, classified_tags_dict)`.

### `load_model()`

Automatically called during initialization. Loads the CAFormer model as a pure feature extractor (`num_classes=0`) via `timm`, alongside its specific image transformation requirements.

### `release_vram()`

Automatically called on class deletion (`__del__`). Forcibly unloads the PyTorch model and transformation pipeline, triggering Python garbage collection and `torch.cuda.empty_cache()` to prevent memory leaks during large batch runs.

---

## ⚙️ Internal & Helper Methods (Automatic)

* **`save_character_data(detection_id, character_names, classified_tags, caformer_vector, confidence)`:** An ACID-compliant batch SQLite execution. Dynamically manages the vocabulary in the `tags` table, links real inference confidence scores, updates the `caformer_vector`, and saves all mappings using `executemany`.
* **`_get_or_create_tag(cursor, tag_name, tag_type)`:** Checks if a tag exists in the shared vocabulary. If not, it inserts it under the specified category (e.g., `"Head"`, `"Action Pose"`) and returns the `tag_id`.

*(Note: The class also retains a legacy `_update_database` method, but `save_character_data` is the optimized batch-processor actively used by the pipeline).*

---

## ⚠️ Edge Cases Handled

* **Isolated "Unknown Characters":** If the model cannot confidently identify the character, it defaults to `["unknown_character_{detection_id}"]`. This isolates the unknown crop in the database, allowing ALICE to cluster it later using the `caformer_vector` or easily rename it during Human-In-The-Loop (HITL) review without accidentally renaming other unrelated unknown characters.
* **Multi-Character Crops:** If two or more characters are detected in the same bounding box (e.g., hugging or fighting), the pipeline returns a `List` of names and loops through them, assigning each canonical identity its own unique `tag_id` mapping instead of mashing them into a single broken string.
* **Semantic Tag Categorization:** Instead of dumping tags into a flat list, it uses the external `classify_tags` function to map tags to structural categories (e.g., `"purple hair"` -> `"Head"`). This enables highly complex semantic SQL queries later.
* **Real Confidence Scoring:** By merging the output dictionaries from `imgutils` into a master `tag_scores` lookup dictionary, the pipeline captures the exact AI confidence score for every individual tag and saves it directly to the database mapping table.

```