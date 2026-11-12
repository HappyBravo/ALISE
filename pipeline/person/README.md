# Stage 2: Person Pipeline (InsightFace)

**File Location:** `PROJECT_ROOT/pipeline/person/stage2_person.py`

This class handles Stage 2 analysis for object bounding boxes categorized as `'person'` by OWLv2. It utilizes InsightFace (`buffalo_l`) to detect faces, extract 512D ArcFace biometric embeddings, and perform multi-pose identity matching. 

To ensure privacy and security, all biometric data is mathematically encrypted via symmetric Fernet encryption and stored in an isolated, dedicated database vault (`face_vault.db`).

---

## 🏗️ Class Initialization

```python
from pipeline.person.stage2_person import PersonPipeline

pipeline = PersonPipeline(
    main_db_path="databases/image_pipeline.db", 
    face_db_path="databases/face_vault.db",      # The isolated biometric vault
    encryption_key="<YOUR_FERNET_KEY>",          # Required for decrypting the vault
    device="auto",                               # "cpu", "gpu", or "auto"
    model_pack="buffalo_l",                      # Best for side-profiles
    similarity_threshold=0.35,                   # Threshold for Cosine Similarity
    det_score_threshold=0.60,                    # RetinaFace confidence cutoff
    faces_output_dir="./images/cropped/faces",   # Optional: directory for saving face crops
    insightface_cache_dir="./models"             # Path to local ONNX models
)

```

## 🛠️ Core Methods

### `process_crop(detection_id, person_crop_pil, save_debug_faces=False)`

**The primary entry point for inference.**
Automatically pads the person crop to prevent edge distortion, detects faces, aligns them, extracts embeddings, matches them against the multi-pose gallery, and saves the secure sightings.

* **Inputs:**
* `detection_id` (int): The SQLite primary key passed from Stage 1.
* `person_crop_pil` (PIL.Image): The cropped bounding box image object.
* `save_debug_faces` (bool): If `True`, exports the isolated face crop to `faces_output_dir`.


* **Returns:** A List of strings containing the assigned names (e.g., `["unknown_face_12"]` or `["person_name"]`). Returns `["face_hidden"]` if no face is visible.

### `load_profiles_from_vault()`

Automatically called during initialization. Connects to `face_vault.db`, decrypts every historical sighting vector using the Fernet key, and stacks them into a 2D multi-pose identity matrix in RAM (`self.known_profiles`) to allow highly accurate side-profile matching.

### `rename_identity(old_name, new_name)`

**Human-in-the-Loop (HITL) Utility.**
Safely renames an identity across both the secure biometric vault and the main semantic database. It automatically updates mapping tables, resolves tag conflicts, and flags the rows as `is_human_verified = 1`.

---

## ⚙️ Internal & Helper Methods (Automatic)

* **`_init_face_vault()`:** Creates the secure schema for `face_identities` and `face_sightings` if they do not exist, complete with SQL audit triggers.
* **`_l2_normalize(vec)`:** Guarantees that the 512D ArcFace vectors have a unit L2 norm, allowing the pipeline to use rapid dot products to calculate exact Cosine Similarity.
* **`_encrypt_vector(encoding)` / `_decrypt_vector(blob)`:** Handles the binary-to-float32 serialization and Fernet encryption/decryption layer between the pipeline and the SQLite vault.
* **`_register_new_identity(cursor, encoding)`:** Creates a new primary key in the vault and generates a unique identity tag (e.g., `"unknown_face_105"`) when a face vector fails to pass the `similarity_threshold`.
* **`_update_main_database(detection_id, matched_results)`:** Syncs the detected identity names back to the main `image_pipeline.db` using the standard `tag_id` vocabulary mapping.

---

## ⚠️ Edge Cases Handled

* **Hardware Fallbacks:** InsightFace's ONNX runtime is notoriously strict about CUDA versions. The `__init__` block intercepts `CUDAExecutionProvider` failures and safely falls back to CPU execution, preventing pipeline crashes.
* **Edge-Touching Faces:** If a face is right on the edge of the Stage 1 bounding box, RetinaFace often fails to align the 5-point landmarks correctly. The pipeline automatically applies a 15% black border padding to the crop before inference to guarantee alignment accuracy.
* **Tiny Background Faces:** The pipeline calculates the absolute bounding box dimensions in pixels and actively ignores any face smaller than 40x40 to prevent indexing background crowd members or faces printed on t-shirts.
* **Multi-Pose Identity Growth:** Rather than averaging facial vectors together (which degrades side-profile matching), the pipeline stores an ever-growing matrix of `(N_poses, 512)` per identity. Every time a person is recognized from a new angle, that new angle is appended to the matrix in RAM, making the system smarter over time.

```
