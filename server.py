import asyncio
import json
import os
import random
import sqlite3
import tempfile
import threading
import time
import uuid
from collections import OrderedDict, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import dotenv_values
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
import uvicorn

from stage_orchestrator import ALICE_Orchestrator
from auto_ingest import AutoIngestService
from curation_router import router as curation_router
from pipeline.search.db_helpers import get_db_file_signature
from pipeline.search.query_router import route_query

# --- Paths & Config ---
PROJECT_ROOT = Path(__file__).resolve().parent
config = dotenv_values(".env")
db_dir = config.get("DB_DIR", "./databases")
DB_PATH = os.path.join(db_dir, "image_pipeline.db")
FACE_DB_PATH = os.path.join(db_dir, "face_vault.db")

IMAGE_DIR = config.get("IMAGES", "images")
CROP_DIR = os.path.join(IMAGE_DIR, "cropped")
ANNOTATION_DIR = os.path.join(IMAGE_DIR, "annotations")

FACE_DB_KEY = config.get("FACE_DB_KEY")
CATEGORY_MAPPING_PATH = config.get("CATEGORY_MAPPING_PATH") or "category_mappings.json"
HF_CACHE_DIR = config.get("HF_CUSTOM_CACHE") or "models_cache"
FACE_CROP_DIR = config.get("FACE_CROP_DIR") or os.path.join(CROP_DIR, "faces")
SCORING_WEIGHTS_PATH = config.get("SCORING_WEIGHTS_PATH") or os.path.join("configs", "scoring_weights.json")
WATCH_CONFIG_PATH = config.get("WATCH_CONFIG_PATH") or str(PROJECT_ROOT / "watch_config.json")

DEBUG_SEARCH = (config.get("DEBUG_SEARCH", "true") or "true").lower() == "true"
DEBUG_JSON_PATH = config.get("DEBUG_JSON_PATH", "search_debug.json")

BG_DIR = "frontend/backgrounds"
TEMP_UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "alice_temp_uploads")
THUMB_CACHE_DIR = os.path.join(TEMP_UPLOAD_DIR, "_thumbs")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

os.makedirs(BG_DIR, exist_ok=True)
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)
os.makedirs(THUMB_CACHE_DIR, exist_ok=True)

# --- Concurrency, Search Priority & Lightweight Caches ---
inference_lock = asyncio.Lock()
active_searches: dict[str, dict] = {}
pending_search_count: int = 0
last_search_ts: float = 0.0


class _BoundedTTLCache:
    """Thread-safe bounded LRU+TTL cache to keep RAM strictly capped."""

    def __init__(self, max_size: int = 64, ttl_sec: float = 300.0):
        self.max_size = max_size
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._data: OrderedDict[Any, Tuple[float, Any]] = OrderedDict()

    def get(self, key: Any) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            ts, value = entry
            if (now - ts) > self.ttl_sec:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return value

    def set(self, key: Any, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            self._data[key] = (now, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


text_search_cache = _BoundedTTLCache(max_size=64, ttl_sec=300.0)
media_path_cache = _BoundedTTLCache(max_size=4096, ttl_sec=600.0)
bg_files_cache: Tuple[float, List[str]] = (0.0, [])


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not FACE_DB_KEY:
        raise RuntimeError("FACE_DB_KEY is not set in your .env file.")

    if not os.path.isfile(CATEGORY_MAPPING_PATH):
        raise FileNotFoundError(f"Category mapping file not found: {CATEGORY_MAPPING_PATH}")

    with open(CATEGORY_MAPPING_PATH, "r", encoding="utf-8") as f:
        category_mapping = json.load(f)

    orchestrator = ALICE_Orchestrator(
        db_path=DB_PATH,
        face_db_path=FACE_DB_PATH,
        face_encryption_key=FACE_DB_KEY,
        category_mapping=category_mapping,
        hf_cache_dir=HF_CACHE_DIR,
        face_crop_dir=FACE_CROP_DIR,
        auto_fallback_to_base=False,
        weights_file=SCORING_WEIGHTS_PATH,
    )
    app.state.orchestrator = orchestrator

    def _on_auto_ingest_db_mutated(mutated_ids: List[int]) -> None:
        text_search_cache.clear()
        media_path_cache.clear()
        try:
            orchestrator.search_engine.vector_index.ensure_fresh()
        except Exception as exc:
            print(f"[WARN] VectorIndex refresh after auto-ingest failed: {exc}")

    auto_ingest_service = AutoIngestService(
        orchestrator=orchestrator,
        project_root=PROJECT_ROOT,
        config_path=Path(WATCH_CONFIG_PATH),
        inference_lock=inference_lock,
        is_search_busy_cb=lambda: (pending_search_count > 0) or bool(active_searches),
        last_search_ts_cb=lambda: last_search_ts,
        on_db_mutated_cb=_on_auto_ingest_db_mutated,
        crop_dir=CROP_DIR,
        annotation_dir=ANNOTATION_DIR,
        face_crop_dir=FACE_CROP_DIR,
    )
    app.state.auto_ingest = auto_ingest_service
    auto_ingest_service.start()

    warmup_task = asyncio.create_task(asyncio.to_thread(orchestrator.search_engine.warmup))
    try:
        yield
    finally:
        warmup_task.cancel()
        await auto_ingest_service.stop()
        for entry in active_searches.values():
            entry["cancel_event"].set()
            entry["task"].cancel()
        orchestrator.release_warm_cache()


app = FastAPI(lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.mount("/static", StaticFiles(directory="frontend"), name="static")
app.include_router(curation_router)


class MetadataUpdate(BaseModel):
    description: str = ""
    tags: list[str] | str = ""
    characters: list[str] | str = ""
    persons: list[str] | str = ""
    original_person_identities: list[dict[str, Any]] = Field(default_factory=list)


# ==============================================================================
# DEBUG MONITORING (Non-Blocking)
# ==============================================================================

def print_search_results(
    results: Dict[str, Any],
    dump_json_path: Optional[str] = "search_debug.json",
    search_params: Optional[Dict[str, Any]] = None,
) -> None:
    if dump_json_path:
        try:
            payload = {"search_params": search_params, **results} if search_params else results
            with open(dump_json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, default=str)
        except OSError as exc:
            print(f"[DEBUG] Failed to write {dump_json_path}: {exc}")

    qa = results.get("query_analysis", {}) or {}
    mode = str(results.get("search_mode", "unknown")).upper()
    weights_ver = qa.get("weights_version", "default")
    ret_ms = qa.get("retrieval_ms")
    ret_str = f" | RETRIEVAL: {ret_ms:.1f}ms" if ret_ms is not None else ""

    print("\n" + "=" * 84)
    print(
        f"MODE: {mode} | WEIGHTS: v{weights_ver} | DIM: {qa.get('embedding_dim')} | "
        f"QUERY DETECTIONS: {len(qa.get('detected_objects', []))} | "
        f"MATCHES: {results.get('total_matches', 0)}{ret_str}"
    )
    if search_params:
        img_w_str = f"{search_params['image_weight']:.2f}" if search_params["image_weight"] is not None else "auto"
        txt_w_str = f"{search_params['text_weight']:.2f}" if search_params["text_weight"] is not None else "auto"
        print(
            f"PARAMS: min_score={search_params['min_score']:.2f} | "
            f"top_k={search_params['top_k']} | "
            f"require_text_match={search_params['require_text_match']} | "
            f"img_w={img_w_str} | "
            f"txt_w={txt_w_str} | "
            f"det_conf={search_params['detection_confidence']:.2f}"
        )
    if qa.get("text_expansion"):
        print(f"TEXT EXPANSION: {qa['text_expansion']}")
    print("=" * 84)

    for rank, m in enumerate(results.get("matches", []), start=1):
        fname = os.path.basename(m.get("image_path") or f"image_{m.get('image_id')}")
        reasons = ", ".join(m.get("match_reasons", [])[:3])
        print(
            f"#{rank:<2} [ID:{m.get('image_id', '?'):<3}] {fname:<26} "
            f"Final={float(m.get('final_score', 0.0)):.4f} "
            f"(Vis={float(m.get('visual_score', 0.0)):.4f}, "
            f"Txt={float(m.get('text_score', 0.0)):.4f}) "
            f"| {reasons}"
        )

    if dump_json_path:
        print(f"\nFull detailed payload saved to: {dump_json_path}\n")


# ==============================================================================
# SQLITE HELPERS (Batched Reads & Safe Writes)
# ==============================================================================

def _get_db_connection(read_only: bool = False) -> sqlite3.Connection:
    if read_only and os.path.isfile(DB_PATH):
        ro_uri = f"{Path(DB_PATH).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True, timeout=15.0)
        conn.execute("PRAGMA query_only = ON;")
    else:
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def _get_face_db_connection(read_only: bool = False) -> Optional[sqlite3.Connection]:
    if not os.path.isfile(FACE_DB_PATH):
        return None
    if read_only:
        ro_uri = f"{Path(FACE_DB_PATH).resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(ro_uri, uri=True, timeout=15.0)
        conn.execute("PRAGMA query_only = ON;")
    else:
        conn = sqlite3.connect(FACE_DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def _normalize_list(value: list[str] | str) -> list[str]:
    raw_items = value.split(",") if isinstance(value, str) else value
    cleaned = []
    seen = set()
    for item in raw_items:
        text = item.strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            cleaned.append(text)
    return cleaned


def get_image_file_path(image_id: int) -> str | None:
    cached = media_path_cache.get(image_id)
    if cached is not None:
        return cached

    with _get_db_connection(read_only=True) as conn:
        row = conn.execute(
            """
            SELECT d.dir_path, i.file_name
            FROM images i
            JOIN directories d ON i.dir_id = d.dir_id
            WHERE i.image_id = ?
            """,
            (image_id,),
        ).fetchone()
    if not row:
        return None
    path = os.path.join(row["dir_path"], row["file_name"])
    media_path_cache.set(image_id, path)
    return path


def _get_or_create_thumbnail(image_id: int, file_path: str, max_dim: int = 512) -> str:
    """Generates and disk-caches a lightweight JPEG thumbnail (~25-50 KB) for masonry grid cards."""
    max_dim = max(128, min(1280, int(max_dim)))
    try:
        src_mtime = int(os.path.getmtime(file_path))
    except OSError:
        return file_path

    thumb_path = os.path.join(THUMB_CACHE_DIR, f"img_{image_id}_{max_dim}_{src_mtime}.jpg")
    if os.path.isfile(thumb_path):
        return thumb_path

    try:
        with Image.open(file_path) as im:
            im = ImageOps.exif_transpose(im)
            if max(im.size) <= max_dim and file_path.lower().endswith((".jpg", ".jpeg")):
                return file_path
            if im.mode != "RGB":
                im = im.convert("RGB")
            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            tmp_path = f"{thumb_path}.{uuid.uuid4().hex}.tmp"
            im.save(tmp_path, format="JPEG", quality=82, optimize=True)
            os.replace(tmp_path, thumb_path)
        return thumb_path
    except Exception:
        return file_path


def fetch_images_ui_metadata_batch(image_ids: List[int]) -> Dict[int, Dict[str, Any]]:
    """
    Fetches Stage 4 modal metadata (description, tags, characters, persons, person_identities)
    for ALL matched image_ids in 1 SQLite connection + 1 Face Vault connection (eliminates N+1 queries).
    """
    unique_ids = list(dict.fromkeys(int(i) for i in image_ids))
    if not unique_ids:
        return {}

    ph = ",".join("?" for _ in unique_ids)

    meta_by_img: Dict[int, Dict[str, Any]] = {iid: {} for iid in unique_ids}
    desc_by_img: Dict[int, List[str]] = defaultdict(list)
    img_tags_global: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    img_tags_local: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    det_to_img: Dict[int, int] = {}

    with _get_db_connection(read_only=True) as conn:
        # 1. Image metadata JSON
        for row in conn.execute(
            f"SELECT image_id, metadata FROM images WHERE image_id IN ({ph})",
            unique_ids,
        ):
            raw = row["metadata"]
            if raw:
                try:
                    meta_by_img[row["image_id"]] = json.loads(raw)
                except json.JSONDecodeError:
                    meta_by_img[row["image_id"]] = {}

        # 2. Detections (IDs for face vault + Qwen3-VL descriptions)
        for row in conn.execute(
            f"SELECT detection_id, image_id, description FROM detections WHERE image_id IN ({ph}) ORDER BY detection_id",
            unique_ids,
        ):
            iid = row["image_id"]
            det_to_img[row["detection_id"]] = iid
            desc = (row["description"] or "").strip()
            if desc and desc not in desc_by_img[iid]:
                desc_by_img[iid].append(desc)

        # 3. Global image_tag_mapping tags
        for row in conn.execute(
            f"""
            SELECT itm.image_id, t.tag_name, COALESCE(t.tag_type, '') AS tag_type
            FROM image_tag_mapping itm
            JOIN tags t ON itm.tag_id = t.tag_id
            WHERE itm.image_id IN ({ph})
            """,
            unique_ids,
        ):
            img_tags_global[row["image_id"]].append((row["tag_name"], row["tag_type"]))

        # 4. Local detection_tag_mapping tags
        for row in conn.execute(
            f"""
            SELECT d.image_id, t.tag_name, COALESCE(t.tag_type, '') AS tag_type
            FROM detections d
            JOIN detection_tag_mapping dtm ON d.detection_id = dtm.detection_id
            JOIN tags t ON dtm.tag_id = t.tag_id
            WHERE d.image_id IN ({ph})
            """,
            unique_ids,
        ):
            img_tags_local[row["image_id"]].append((row["tag_name"], row["tag_type"]))

    # 5. Batched Face Vault identities lookup
    faces_by_img: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    if det_to_img:
        face_conn = _get_face_db_connection(read_only=True)
        if face_conn is not None:
            try:
                all_det_ids = list(det_to_img.keys())
                det_ph = ",".join("?" for _ in all_det_ids)
                seen_pair: Dict[int, set] = defaultdict(set)
                for row in face_conn.execute(
                    f"""
                    SELECT fs.detection_id, fi.identity_id, fi.identity_name
                    FROM face_sightings fs
                    JOIN face_identities fi ON fs.identity_id = fi.identity_id
                    WHERE fs.detection_id IN ({det_ph})
                    ORDER BY fi.identity_id
                    """,
                    all_det_ids,
                ):
                    if not row["identity_name"]:
                        continue
                    iid = det_to_img.get(row["detection_id"])
                    if iid is not None and row["identity_id"] not in seen_pair[iid]:
                        seen_pair[iid].add(row["identity_id"])
                        faces_by_img[iid].append({
                            "identity_id": row["identity_id"],
                            "name": row["identity_name"],
                        })
            except sqlite3.Error:
                pass
            finally:
                face_conn.close()

    # Assemble per-image payload matching exact original semantics
    output: Dict[int, Dict[str, Any]] = {}
    for iid in unique_ids:
        meta = meta_by_img.get(iid, {})
        description = meta.get("description")
        if description is None:
            description = "\n".join(desc_by_img.get(iid, []))

        g_pairs = img_tags_global.get(iid, [])
        l_pairs = img_tags_local.get(iid, [])

        def _collect(verified_only: bool, mode: str) -> List[str]:
            source = g_pairs if verified_only else (g_pairs + l_pairs)
            matched = set()
            for t_name, t_type in source:
                if mode == "general":
                    if t_type not in ("character_name", "character", "person_identity"):
                        matched.add(t_name)
                elif mode == "character_name":
                    if t_type in ("character_name", "character"):
                        matched.add(t_name)
                elif t_type == mode:
                    matched.add(t_name)
            return sorted(matched)

        tags = _collect(bool(meta.get("tags_verified")), "general")
        characters = _collect(bool(meta.get("characters_verified")), "character_name")
        person_tags = _collect(bool(meta.get("persons_verified")), "person_identity")
        face_identities = faces_by_img.get(iid, [])

        persons: List[str] = []
        seen_persons = set()
        for ident in face_identities:
            name = ident["name"].strip()
            if name and name.lower() not in seen_persons:
                seen_persons.add(name.lower())
                persons.append(name)
        for name in person_tags:
            if name.lower() not in seen_persons:
                seen_persons.add(name.lower())
                persons.append(name)

        output[iid] = {
            "description": description,
            "tags": tags,
            "characters": characters,
            "persons": persons,
            "person_identities": face_identities,
        }

    return output


def fetch_image_ui_metadata(image_id: int) -> dict[str, Any]:
    """Single-image wrapper (backwards-compatible)."""
    return fetch_images_ui_metadata_batch([image_id]).get(image_id, {
        "description": "",
        "tags": [],
        "characters": [],
        "persons": [],
        "person_identities": [],
    })


def _sync_tag_group(
    conn: sqlite3.Connection,
    image_id: int,
    names: list[str],
    tag_type: str,
    clear_clause: str,
    clear_params: tuple,
) -> None:
    """Replaces image_tag_mapping entries for a specific tag category and syncs verified tags."""
    conn.execute(
        f"""
        DELETE FROM image_tag_mapping
        WHERE image_id = ? AND tag_id IN (
            SELECT tag_id FROM tags WHERE {clear_clause}
        )
        """,
        (image_id, *clear_params),
    )

    for tag_name in names:
        conn.execute(
            "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
            (tag_name, tag_type),
        )
        tag_row = conn.execute(
            "SELECT tag_id FROM tags WHERE tag_name = ?",
            (tag_name,),
        ).fetchone()
        if tag_row:
            conn.execute(
                """
                INSERT OR REPLACE INTO image_tag_mapping
                    (image_id, tag_id, confidence, is_human_verified)
                VALUES (?, ?, 1.0, 1)
                """,
                (image_id, tag_row["tag_id"]),
            )


def _rename_face_identities_in_vault(
    conn: sqlite3.Connection,
    image_id: int,
    original_identities: list[dict[str, Any]],
    updated_persons: list[str],
) -> list[dict[str, Any]]:
    if not original_identities:
        return []

    face_conn = _get_face_db_connection(read_only=False)
    if face_conn is None:
        return original_identities

    updated_identities: list[dict[str, Any]] = []
    try:
        for idx, ident in enumerate(original_identities):
            identity_id = ident.get("identity_id")
            old_name = (ident.get("name") or "").strip()
            if identity_id is None:
                continue

            if idx < len(updated_persons):
                new_name = updated_persons[idx].strip()
                if new_name and new_name != old_name:
                    face_conn.execute(
                        """
                        UPDATE face_identities
                        SET identity_name = ?, is_human_verified = 1
                        WHERE identity_id = ?
                        """,
                        (new_name, identity_id),
                    )
                    conn.execute(
                        "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, 'person_identity')",
                        (new_name,),
                    )
                    new_tag = conn.execute(
                        "SELECT tag_id FROM tags WHERE tag_name = ?",
                        (new_name,),
                    ).fetchone()
                    old_tag = conn.execute(
                        "SELECT tag_id FROM tags WHERE tag_name = ? AND tag_type = 'person_identity'",
                        (old_name,),
                    ).fetchone()
                    if new_tag and old_tag:
                        conn.execute(
                            """
                            UPDATE OR REPLACE detection_tag_mapping
                            SET tag_id = ?, is_human_verified = 1
                            WHERE tag_id = ? AND detection_id IN (
                                SELECT detection_id FROM detections WHERE image_id = ?
                            )
                            """,
                            (new_tag["tag_id"], old_tag["tag_id"], image_id),
                        )
                updated_identities.append({"identity_id": identity_id, "name": new_name or old_name})
            else:
                updated_identities.append({"identity_id": identity_id, "name": old_name})

        face_conn.commit()
    except sqlite3.Error as exc:
        print(f"[WARN] Could not sync face_vault.db rename: {exc}")
    finally:
        face_conn.close()

    return updated_identities


def update_image_metadata_db(
    image_id: int,
    description: str,
    tags: list[str],
    characters: list[str],
    persons: list[str],
    original_person_identities: list[dict[str, Any]],
) -> dict[str, Any]:
    """Persists edited description, tags, characters, and persons to SQLite & face_vault.db."""
    with _get_db_connection(read_only=False) as conn:
        row = conn.execute(
            "SELECT metadata FROM images WHERE image_id = ?",
            (image_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Image {image_id} not found.")

        try:
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
        except json.JSONDecodeError:
            meta = {}

        meta["description"] = description
        meta["tags_verified"] = True
        meta["characters_verified"] = True
        meta["persons_verified"] = True

        conn.execute(
            "UPDATE images SET metadata = ? WHERE image_id = ?",
            (json.dumps(meta), image_id),
        )

        _sync_tag_group(
            conn=conn,
            image_id=image_id,
            names=tags,
            tag_type="user",
            clear_clause="(tag_type IS NULL OR tag_type NOT IN ('character_name', 'character', 'person_identity'))",
            clear_params=(),
        )

        _sync_tag_group(
            conn=conn,
            image_id=image_id,
            names=characters,
            tag_type="character_name",
            clear_clause="tag_type IN ('character_name', 'character')",
            clear_params=(),
        )

        updated_identities = _rename_face_identities_in_vault(
            conn=conn,
            image_id=image_id,
            original_identities=original_person_identities,
            updated_persons=persons,
        )
        _sync_tag_group(
            conn=conn,
            image_id=image_id,
            names=persons,
            tag_type="person_identity",
            clear_clause="tag_type = ?",
            clear_params=("person_identity",),
        )

        conn.commit()

    # Invalidate cached text search results whenever metadata/tags change
    text_search_cache.clear()

    return {
        "status": "updated",
        "id": str(image_id),
        "description": description,
        "tags": tags,
        "characters": characters,
        "persons": persons,
        "person_identities": updated_identities,
    }


# ==============================================================================
# ROUTES
# ==============================================================================

@app.get("/")
async def read_index():
    return FileResponse("frontend/index.html")


@app.get("/api/random-bg")
async def get_random_bg():
    global bg_files_cache
    now = time.monotonic()
    cached_ts, files = bg_files_cache
    if (now - cached_ts) > 60.0 or not files:
        try:
            files = [
                f for f in os.listdir(BG_DIR)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
            ]
            bg_files_cache = (now, files)
        except Exception:
            files = []
    if not files:
        return JSONResponse({"url": ""})
    return JSONResponse({"url": f"/static/backgrounds/{random.choice(files)}"})


@app.get("/api/weights")
async def get_active_weights(request: Request):
    """Returns currently active scoring weights (hot-reloading if scoring_weights.json changed)."""
    orchestrator: ALICE_Orchestrator = request.app.state.orchestrator
    return JSONResponse(orchestrator.weight_registry.get_config())


# --- Auto-Ingest Monitoring & Control Endpoints ---
@app.get("/api/auto-ingest/status")
async def auto_ingest_status(request: Request):
    service: AutoIngestService = request.app.state.auto_ingest
    return JSONResponse(service.get_status())


@app.post("/api/auto-ingest/scan")
async def auto_ingest_trigger_scan(request: Request):
    service: AutoIngestService = request.app.state.auto_ingest
    service.trigger_scan_now()
    return JSONResponse({"status": "scan_triggered"})


@app.post("/api/auto-ingest/pause")
async def auto_ingest_pause(request: Request):
    service: AutoIngestService = request.app.state.auto_ingest
    service.pause()
    return JSONResponse({"status": "paused"})


@app.post("/api/auto-ingest/resume")
async def auto_ingest_resume(request: Request):
    service: AutoIngestService = request.app.state.auto_ingest
    service.resume()
    return JSONResponse({"status": "resumed"})


@app.get("/api/media/{image_id}")
async def serve_image(
    image_id: int,
    thumb: bool = Query(False),
    max_dim: int = Query(512, ge=128, le=1280),
):
    file_path = await asyncio.to_thread(get_image_file_path, image_id)
    if not file_path or not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Image file not found on disk.")

    target_path = (
        await asyncio.to_thread(_get_or_create_thumbnail, image_id, file_path, max_dim)
        if thumb
        else file_path
    )
    return FileResponse(
        target_path,
        headers={"Cache-Control": "private, max-age=3600"}
    )


@app.post("/api/search")
async def search_endpoint(
    request: Request,
    query: str = Form(""),
    search_id: str = Form(default_factory=lambda: uuid.uuid4().hex),
    min_score: float = Form(0.45),
    top_k: int = Form(12),
    detection_confidence: float = Form(0.18),
    require_text_match: bool = Form(False),
    image_weight: Optional[float] = Form(None),
    text_weight: Optional[float] = Form(None),
    image: UploadFile | None = File(None),
):
    global pending_search_count, last_search_ts

    clean_query = query.strip()
    if not clean_query and image is None:
        raise HTTPException(status_code=400, detail="Provide a text query or an image.")

    search_params = {
        "min_score": max(0.0, min(1.0, min_score)),
        "top_k": max(1, min(100, top_k)),
        "detection_confidence": max(0.01, min(1.0, detection_confidence)),
        "require_text_match": bool(require_text_match),
        "image_weight": max(0.0, min(1.0, image_weight)) if image_weight is not None else None,
        "text_weight": max(0.0, min(1.0, text_weight)) if text_weight is not None else None,
    }

    orchestrator: ALICE_Orchestrator = request.app.state.orchestrator
    last_search_ts = time.monotonic()

    # Fast cache hit for repeated Text-Only searches (auto-invalidated on DB/weights change)
    text_cache_key = None
    if image is None and clean_query:
        pre_route = route_query(clean_query, has_image=False)
        if pre_route.route_type == "chitchat":
            return {
                "search_mode": "chitchat",
                "bot_response": pre_route.bot_response,
                "weights_version": "router",
                "total_matches": 0,
                "results": [],
            }
        
        db_sig = get_db_file_signature(DB_PATH)
        weights_ver = str(orchestrator.weight_registry.get_config().get("version", "default"))
        text_cache_key = (
            clean_query.lower(),
            round(search_params["min_score"], 4),
            search_params["top_k"],
            weights_ver,
            db_sig,
        )
        cached_resp = text_search_cache.get(text_cache_key)
        if cached_resp is not None:
            return cached_resp

    temp_image_path = None
    if image is not None:
        ext = os.path.splitext(image.filename or "")[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Only JPG, JPEG, and PNG images are supported.")
        temp_image_path = os.path.join(TEMP_UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
        with open(temp_image_path, "wb") as f:
            f.write(await image.read())

    cancel_event = threading.Event()
    pending_search_count += 1

    def _sync_search() -> dict:
        try:
            if cancel_event.is_set():
                return {"results": [], "cancelled": True}

            raw_output = orchestrator.multimodal_search(
                query_image_path=temp_image_path,
                text_query=clean_query or None,
                min_score=search_params["min_score"],
                top_k=search_params["top_k"],
                detection_confidence=search_params["detection_confidence"],
                require_text_match=search_params["require_text_match"],
                image_weight=search_params["image_weight"],
                text_weight=search_params["text_weight"],
                verbose=False,
                cancel_event=cancel_event,
            )

            if cancel_event.is_set():
                return {"results": [], "cancelled": True}

            matches = raw_output.get("matches", [])
            matched_ids = [m["image_id"] for m in matches]
            ui_meta_batch = fetch_images_ui_metadata_batch(matched_ids)

            formatted_results = []
            for match in matches:
                img_id = match["image_id"]
                img_path = match.get("image_path", "")
                if img_path:
                    media_path_cache.set(img_id, img_path)
                filename = os.path.basename(img_path) if img_path else f"ALICE_image_{img_id}.jpg"
                ui_meta = ui_meta_batch.get(img_id, {
                    "description": "", "tags": [], "characters": [], "persons": [], "person_identities": []
                })

                formatted_results.append({
                    "id": str(img_id),
                    "filename": filename,
                    "url": f"/api/media/{img_id}",
                    "file_url": f"/api/media/{img_id}",
                    "thumb_url": f"/api/media/{img_id}?thumb=1",
                    "description": ui_meta["description"],
                    "tags": ui_meta["tags"],
                    "characters": ui_meta["characters"],
                    "persons": ui_meta["persons"],
                    "person_identities": ui_meta["person_identities"],
                    "score": round(float(match.get("final_score", 0.0)), 4),
                    "match_reasons": match.get("match_reasons", []),
                })

            response_payload = {
                "search_mode": str(raw_output.get("search_mode") or ""),
                "bot_response": raw_output.get("bot_response"),
                "weights_version": str((raw_output.get("query_analysis") or {}).get("weights_version", "default")),
                "total_matches": int(raw_output.get("total_matches", len(formatted_results))),
                "results": formatted_results,
            }

            if DEBUG_SEARCH:
                threading.Thread(
                    target=print_search_results,
                    args=(raw_output, DEBUG_JSON_PATH, search_params),
                    daemon=True,
                ).start()

            return response_payload
        finally:
            if temp_image_path and os.path.exists(temp_image_path):
                try:
                    os.remove(temp_image_path)
                except OSError:
                    pass

    async def _run_orchestrator():
        async with inference_lock:
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            return await asyncio.to_thread(_sync_search)

    task = asyncio.create_task(_run_orchestrator())
    active_searches[search_id] = {"task": task, "cancel_event": cancel_event}

    try:
        # Zero-delay return when task completes while still polling client disconnect every 200ms
        while not task.done():
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.2)
                break
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    cancel_event.set()
                    task.cancel()
                    raise HTTPException(status_code=499, detail="Search cancelled by client.")

        result = await task
        if result.get("cancelled"):
            raise HTTPException(status_code=499, detail="Search cancelled.")

        if text_cache_key is not None:
            text_search_cache.set(text_cache_key, result)

        return result
    except asyncio.CancelledError:
        cancel_event.set()
        raise HTTPException(status_code=499, detail="Search cancelled.")
    finally:
        pending_search_count = max(0, pending_search_count - 1)
        last_search_ts = time.monotonic()
        active_searches.pop(search_id, None)


@app.post("/api/search/cancel/{search_id}")
async def cancel_search_endpoint(search_id: str):
    entry = active_searches.get(search_id)
    if entry and not entry["task"].done():
        entry["cancel_event"].set()
        entry["task"].cancel()
        return {"status": "cancelled", "search_id": search_id}
    return {"status": "not_found_or_completed", "search_id": search_id}


@app.patch("/api/images/{image_id}")
async def update_image_endpoint(image_id: int, payload: MetadataUpdate):
    return await asyncio.to_thread(
        update_image_metadata_db,
        image_id,
        payload.description,
        _normalize_list(payload.tags),
        _normalize_list(payload.characters),
        _normalize_list(payload.persons),
        payload.original_person_identities,
    )


if __name__ == "__main__":
    enable_reload = (config.get("UVICORN_RELOAD", "false") or "false").lower() == "true"
    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8000,
        reload=enable_reload,
        reload_includes=["*.py"] if enable_reload else None,
        reload_excludes=["databases/*", "configs/*", "models_cache/*", "models/*", "images/*", "*.db*", "*.npz", "search_debug.json"],
    )