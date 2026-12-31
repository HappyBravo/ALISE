# A.L.I.S.E. — Automated Local Image Search Engine

A local-first, privacy-preserving multimodal image indexing, search, and human-in-the-loop (HITL) curation system engineered to run entirely offline on consumer hardware (8 GB VRAM GPU / 16 GB RAM).

ALISE combines open-vocabulary object detection, multimodal vision-language embeddings, encrypted biometric facial clustering, anime character tagging, quantized VLM captioning/OCR, and a learned pairwise ranking network (`ALICERankNet`) behind a FastAPI web application and resource-gated background folder watcher.

---

## Key Features

* **100% Local & Offline Execution:** Runs completely on local hardware with zero cloud API dependencies once model weights are cached in `HF_CACHE/`.
* **8 GB VRAM-Safe Sequential Orchestration:** Loads and unloads heavy models one stage at a time during ingestion, while using an idle-timeout warm cache (180 s TTL) for sub-second interactive text searches.
* **Three Search Modes + Zero-GPU Fast Paths:**
  * **Text-Only Search:** Natural language queries expanded into structured categories, tags, colors, keywords, and visual phrases via quantized Qwen3-VL.
  * **Image-Only Search:** Global scene similarity, local crop matching, ArcFace biometric matching, and CAFormer character retrieval.
  * **Hybrid Multimodal Search:** Combines an uploaded reference image with text constraints (e.g., *"this person with Indian flag"*) using learned cross-modal weights.
  * **Instant Query Router (0 ms GPU):** Intercepts conversational chitchat/non-visual QA and answers pure attribute queries (color, orientation, aspect ratio, device wallpaper, resolution) directly from RAM.
* **Privacy-First Biometric Vault:** Human face embeddings (512-D ArcFace) are stored in a separate SQLite database (`face_vault.db`) encrypted at rest with symmetric Fernet (AES-128-CBC + HMAC-SHA256) encryption.
* **Learned Multimodal Ranking (`ALICERankNet`):** Pairwise neural ranker trained on 14 normalized visual, identity, metadata, and cross-modal interaction signals, hot-reloaded from `configs/scoring_weights.json`.
* **Resource-Gated Background Ingestion (`auto_ingest.py`):** Monitors configured folders via hot-reloaded `watch_config.json`, waits for write stability, defers batch ingestion when RAM/CPU/VRAM is constrained or a user search is active, tracks moved files via SHA-256 without re-running ML, and cascades deletions across both databases.
* **Dual Web Interfaces:**
  * **Main Search UI (`/`):** Drag-and-drop image upload, auto-expanding query box, mode-aware parameter accordion, responsive masonry gallery, and editable metadata modal.
  * **Dataset Curation & Identity Manager (`/curation`):** Interactive bounding-box canvas with spotlight dimming, per-detection editing/deletion, ranked tag autocomplete, and batch cluster renaming synced across SQLite and `face_vault.db`.

---

## System Architecture & End-to-End Workflow

### 1. Ingestion Pipeline (`stage_orchestrator.py` & `auto_ingest.py`)
Images are processed in incremental batches (default 15–50 images) with SHA-256 content hashing (`file_hash`) and `is_processed` completion flags for crash-safe resumption:

1. **Stage 1A — Detection & Visual Metadata (`pipeline/stage_1/`):**
   * `stage1_image_metadata.py` extracts dimensions, orientation, closest standard aspect ratio, brightness, saturation, and HSV K-Means dominant colors (`major`, `second`, `minor`).
   * `stage1_inference.py` runs FP16 **OWLv2** (`google/owlv2-base-patch16-ensemble`) with pre-cached atomic text prompt embeddings. Images are dynamically routed across three tiers:
     * **Standard:** Optimal resolution (`480px–1520px`).
     * **Controlled Magnification:** Small images padded onto a `480px` neutral canvas.
     * **Adaptive SAHI Slicing:** Large/4K images sliced into up to a 2×2 tile grid plus a full-image pass, batched on GPU, merged via NMM, and filtered via cross-category duplicate suppression (capped at 12 detections/image).
2. **Stage 1B — Multimodal Embeddings (`pipeline/embedding/image_embedder.py`):**
   * Runs FP16 **SigLIP 2** (`google/siglip2-large-patch16-384`, 1024-D; or `base`, 768-D) in cross-image batches to compute L2-normalized global scene vectors and local crop vectors.
   * Persists all images and detections into `databases/image_pipeline.db` in a single ACID SQLite transaction (`is_processed = 0`).
3. **Stage 2 — Class-Routed Specialized Analysis (`pipeline/stage_2/`):**
   * **Stage 2A — Person (`person/stage2_person.py`):** Runs **InsightFace `buffalo_l`** (RetinaFace + ArcFace) on `person` crops with 15% border padding, matches against the in-memory multi-pose gallery, registers unknown clusters (`unknown_face_N`), and stores Fernet-encrypted 512-D embeddings in `databases/face_vault.db`.
   * **Stage 2B — Character (`character/stage2_character.py`):** Runs single-pass FP16 **CAFormer** (`animetimm/caformer_b36.dbv4-full`) on `character` crops to extract both 768-D character vectors and Danbooru character/trait/rating tags grouped via `classify_character_tags.py`.
   * **Stage 2C — Universal & OCR (`universal/stage2_universal.py`):** Runs quantized **Qwen3-VL-4B-Instruct** (`Q4_K_M` GGUF + `mmproj-Q8_0`) via `llama-cpp-python` on up to 6 prioritized non-person/character crops per image (`448px` general / `640px` OCR) with background CPU base64 prefetching to generate concise descriptions, OCR transcriptions, and tags.
4. **Completion Commit:** Images without Stage 2 errors are atomically marked `is_processed = 1`.

### 2. Retrieval & Ranking Pipeline (`pipeline/search/`)
1. **Query Routing (`query_router.py`):** Filters out chitchat/non-visual prompts and extracts color, orientation, aspect-ratio, device, and resolution constraints. Pure metadata queries return in milliseconds with zero GPU usage.
2. **Zero-Write Feature Extraction:** Interactive searches run in read-only mode (no DB writes). Text-only searches use the warm-cached Qwen3-VL (text-only, no vision projector) + SigLIP 2 text encoder.
3. **In-Memory BLAS Vector Index (`db_helpers.py`):** `VectorIndex` maintains WAL-aware, L2-normalized float16 matrices for global, local, and CAFormer vectors with an atomic `.npz` disk cache for fast restarts.
4. **Multi-Signal Scoring & Fusion (`visual_search.py`, `text_search.py`, `search_engine.py`):** Scores visual candidates (global scene + color, ArcFace person, CAFormer character, batched universal crops) and text candidates (SigLIP 2 text cosine, indexed tag/keyword/OCR overlap, category & color match, named entity boosts), then fuses them using hot-reloaded weights from `configs/scoring_weights.json`.

### 3. Training & Weight Optimization (`training/`)
* `build_training_datasets.py` splits query buckets (`qXX` groups) into leakage-free stratified `train` (70%), `val` (15%), and `test` (15%) splits generating image-only, text-only (description + tag/color), and hybrid queries with graded relevance labels (`0`, `1`, `2`).
* `train_alice_ranker.py` loads the pre-ingested SQLite snapshot into RAM, encodes unique text queries, computes 14 normalized ranking features per `(query, candidate)` pair, trains `ALICERankNet` via pairwise softplus ranking loss with L2 prior anchoring, evaluates NDCG@10 / MRR / Pairwise Accuracy, saves diagnostic plots, and atomically exports `configs/scoring_weights.json`.

---

## Project Directory Structure
<details>
<summary>
File Tree 
</summary>

```text
ALISE/
├── configs/
│   └── scoring_weights.json          # Hot-reloaded RankNet scoring weights & thresholds
├── databases/
│   ├── image_pipeline.db             # Main SQLite WAL database (metadata, vectors, tags)
│   └── face_vault.db                 # Fernet-encrypted biometric face database
├── frontend/
│   ├── backgrounds/                  # Ambient wallpaper images for /api/random-bg
│   ├── css/
│   │   ├── style.css                 # Main Search UI styles
│   │   └── curation.css              # Curation UI styles
│   ├── js/
│   │   ├── app.js                    # Main Search UI logic
│   │   └── curation.js               # Curation UI canvas, filtering & editing logic
│   ├── index.html                    # Main Search UI
│   └── curation.html                 # Dataset Curation & Identity Manager UI
├── HF_CACHE/                         # Local HuggingFace & InsightFace model cache
├── images/                           # Default watched media folder
│   ├── annotations/                  # Optional debug annotated images
│   └── cropped/                      # Optional debug object & face crops
├── pipeline/
│   ├── embedding/
│   │   ├── __init__.py
│   │   └── image_embedder.py         # SigLIP 2 global/crop/text embedder
│   ├── search/
│   │   ├── __init__.py
│   │   ├── db_helpers.py             # WAL-aware float16 BLAS VectorIndex + SQLite helpers
│   │   ├── query_router.py           # Chitchat interception & metadata filter parser
│   │   ├── search_engine.py          # Multimodal score fusion & ranking engine
│   │   ├── text_search.py            # Text vector + indexed tag/OCR/color scorer
│   │   ├── visual_search.py          # Global, Person, Character & Universal visual scorer
│   │   └── weight_registry.py        # Hot-reloading scoring_weights.json loader
│   ├── stage_1/
│   │   ├── __init__.py
│   │   ├── colors_mapp.py            # Base RGB color reference dictionary
│   │   ├── stage1_image_metadata.py  # Dimensions, aspect ratio, HSV K-Means color extractor
│   │   └── stage1_inference.py       # OWLv2 + Adaptive SAHI detector & SQLite batch saver
│   └── stage_2/
│       ├── character/
│       │   ├── classify_character_tags.py
│       │   └── stage2_character.py   # CAFormer Danbooru tagger & 768-D embedder
│       ├── person/
│       │   └── stage2_person.py      # InsightFace ArcFace + Fernet Face Vault
│       └── universal/
│           └── stage2_universal.py   # Qwen3-VL-4B GGUF captioning, OCR & query expansion
├── training/
│   ├── artifacts/                    # Splits, feature cache, history JSON & plots
│   ├── build_training_datasets.py    # Stratified query split builder
│   └── train_alice_ranker.py         # Pairwise ALICERankNet trainer & weight exporter
├── training_data/
│   ├── download_training_data.ipynb  # Category dataset scraper
│   └── qwen_make_training_data.ipynb # Batched Qwen3-VL dataset annotator
├── .env                              # Environment variables & FACE_DB_KEY
├── auto_ingest.py                    # Resource-gated background folder watcher daemon
├── category_mappings.json            # OWLv2 prompt-to-category mapping
├── curation_router.py                # FastAPI router for /curation & /api/curation/*
├── init_db.py                        # SQLite schema & index initializer
├── requirements.txt                  # Python dependencies
├── server.py                         # FastAPI server (Search UI + Curation UI + Auto-Ingest)
├── stage_orchestrator.py             # Standalone backend CLI orchestrator
└── watch_config.json                 # Hot-reloaded watcher folder & resource thresholds
``` 
<br>
</details>

---

# Quick Start & Execution Modes

1. Environment Configuration (`.env`) Generate a persistent Fernet encryption key once:

    ```bash
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    ```
    
    Create `.env` in the ALISE/ root:
    ```text
    DB_DIR=databases
    IMAGES=images
    HF_CUSTOM_CACHE=HF_CACHE
    FACE_DB_KEY=<PASTE_GENERATED_FERNET_KEY>
    CATEGORY_MAPPING_PATH=category_mappings.json
    SCORING_WEIGHTS_PATH=configs/scoring_weights.json
    WATCH_CONFIG_PATH=watch_config.json
    EMBEDDER_TIER=large
    DEBUG_SEARCH=true
    DEBUG_JSON_PATH=search_debug.json
    UVICORN_RELOAD=false
    ```
2. Initialize Databases
    ```bash 
    python init_db.py
    ```

3. Choose Your Execution Mode


| **Mode** | **Command** | **Description** |
|---|---|---|
| Full Application (UI + API + Watcher) | `python server.py` | Starts FastAPI on `http://127.0.0.1:8000` (Main Search UI at `/`, Curation UI at `/curation`), warms up the float16 VectorIndex, and launches the background AutoIngestService. |
| Backend Pipeline CLI Only | `python stage_orchestrator.py` | Runs headless directory ingestion or CLI search (`ingest`, `image_search`, `text_search`, `hybrid_search` via `RUN_MODE` in `__main__`). |
| Background Watcher Daemon Only | `python auto_ingest.py` | Runs the standalone resource-gated folder watcher without starting the web server. Protected by `.auto_ingest.lock` so duplicate instances never collide with `server.py`. |
| Retrain Ranking Weights | `python training/build_training_datasets.py`<br>`python training/train_alice_ranker.py --epochs 1000` | Generates stratified splits, computes cached 14-D pair features, trains ALICERankNet, and hot-swaps `configs/scoring_weights.json`. |


# Key REST API Endpoints
- Search & Media: `POST /api/search`, `POST /api/search/cancel/{search_id}`, `GET /api/media/{image_id}?thumb=1`, `PATCH /api/images/{image_id}`, `GET /api/weights`, `GET /api/random-bg`

- Auto-Ingest Control: `GET /api/auto-ingest/status`,` POST /api/auto-ingest/scan`, `POST /api/auto-ingest/pause`, `POST /api/auto-ingest/resume`

- Curation UI: `GET /curation`, `GET /api/curation/images`, `GET /api/curation/images/{image_id}`, `GET /api/curation/filters`, `GET /api/curation/categories`, `GET /api/curation/tag-suggestions`, `PUT /api/curation/detections/{detection_id}`, `DELETE /api/curation/detections/{detection_id}`, `POST /api/curation/rename-identity`