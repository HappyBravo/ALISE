import asyncio
import json
import os
import random
import sqlite3
import threading
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from dotenv import dotenv_values
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from stage_orchestrator import ALICE_Orchestrator
from curation_router import router as curation_router

# --- Paths & Config ---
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

# Debug Monitoring Controls (set DEBUG_SEARCH=false in .env to quiet logs)
DEBUG_SEARCH = (config.get("DEBUG_SEARCH", "true") or "true").lower() == "true"
DEBUG_JSON_PATH = config.get("DEBUG_JSON_PATH", "search_debug.json")

BG_DIR = "frontend/backgrounds"
TEMP_UPLOAD_DIR = "temp_uploads"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

os.makedirs(BG_DIR, exist_ok=True)
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)

# --- Concurrency & Cancellation State ---
inference_lock = asyncio.Lock()
active_searches: dict[str, dict] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not FACE_DB_KEY:
        raise RuntimeError("FACE_DB_KEY is not set in your .env file.")

    if not os.path.isfile(CATEGORY_MAPPING_PATH):
        raise FileNotFoundError(f"Category mapping file not found: {CATEGORY_MAPPING_PATH}")

    with open(CATEGORY_MAPPING_PATH, "r", encoding="utf-8") as f:
        category_mapping = json.load(f)

    app.state.orchestrator = ALICE_Orchestrator(
        db_path=DB_PATH,
        face_db_path=FACE_DB_PATH,
        face_encryption_key=FACE_DB_KEY,
        category_mapping=category_mapping,
        hf_cache_dir=HF_CACHE_DIR,
        face_crop_dir=FACE_CROP_DIR,
        auto_fallback_to_base=False,
        weights_file=SCORING_WEIGHTS_PATH,
    )
    yield
    for entry in active_searches.values():
        entry["cancel_event"].set()
        entry["task"].cancel()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="frontend"), name="static")
app.include_router(curation_router)


class MetadataUpdate(BaseModel):
    description: str = ""
    tags: list[str] | str = ""
    characters: list[str] | str = ""
    persons: list[str] | str = ""
    original_person_identities: list[dict[str, Any]] = Field(default_factory=list)


# ==============================================================================
# DEBUG MONITORING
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

    print("\n" + "=" * 84)
    print(
        f"MODE: {mode} | WEIGHTS: v{weights_ver} | DIM: {qa.get('embedding_dim')} | "
        f"QUERY DETECTIONS: {len(qa.get('detected_objects', []))} | "
        f"MATCHES: {results.get('total_matches', 0)}"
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
# SQLITE HELPERS (image_pipeline.db & face_vault.db)
# ==============================================================================

def _get_db_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def _get_face_db_connection() -> Optional[sqlite3.Connection]:
    if not os.path.isfile(FACE_DB_PATH):
        return None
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
    with _get_db_connection() as conn:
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
    return os.path.join(row["dir_path"], row["file_name"])


def _fetch_tags_by_type(
    conn: sqlite3.Connection,
    image_id: int,
    verified_only: bool,
    tag_type_filter: str,
) -> list[str]:
    if tag_type_filter == "general":
        type_clause = "(t.tag_type IS NULL OR t.tag_type NOT IN ('character_name', 'person_identity'))"
        params = (image_id,) if verified_only else (image_id, image_id)
    else:
        type_clause = "t.tag_type = ?"
        params = (image_id, tag_type_filter) if verified_only else (image_id, image_id, tag_type_filter)

    if verified_only:
        rows = conn.execute(
            f"""
            SELECT DISTINCT t.tag_name
            FROM image_tag_mapping itm
            JOIN tags t ON itm.tag_id = t.tag_id
            WHERE itm.image_id = ? AND {type_clause}
            ORDER BY t.tag_name
            """,
            params,
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT DISTINCT t.tag_name
            FROM tags t
            WHERE t.tag_id IN (
                SELECT tag_id FROM image_tag_mapping WHERE image_id = ?
                UNION
                SELECT dtm.tag_id
                FROM detection_tag_mapping dtm
                JOIN detections d ON dtm.detection_id = d.detection_id
                WHERE d.image_id = ?
            ) AND {type_clause}
            ORDER BY t.tag_name
            """,
            params,
        ).fetchall()
    return [r["tag_name"] for r in rows]


def _fetch_face_identities_for_image(
    conn: sqlite3.Connection,
    image_id: int,
) -> list[dict[str, Any]]:
    det_rows = conn.execute(
        "SELECT detection_id FROM detections WHERE image_id = ? ORDER BY detection_id",
        (image_id,),
    ).fetchall()
    detection_ids = [r["detection_id"] for r in det_rows]
    if not detection_ids:
        return []

    face_conn = _get_face_db_connection()
    if face_conn is None:
        return []

    try:
        placeholders = ",".join("?" for _ in detection_ids)
        rows = face_conn.execute(
            f"""
            SELECT DISTINCT fi.identity_id, fi.identity_name
            FROM face_sightings fs
            JOIN face_identities fi ON fs.identity_id = fi.identity_id
            WHERE fs.detection_id IN ({placeholders})
            ORDER BY fi.identity_id
            """,
            detection_ids,
        ).fetchall()
        return [
            {"identity_id": r["identity_id"], "name": r["identity_name"]}
            for r in rows
            if r["identity_name"]
        ]
    except sqlite3.Error:
        return []
    finally:
        face_conn.close()


def fetch_image_ui_metadata(image_id: int) -> dict[str, Any]:
    """Returns description, general tags, characters, and persons for Stage 4 modal."""
    with _get_db_connection() as conn:
        img_row = conn.execute(
            "SELECT metadata FROM images WHERE image_id = ?",
            (image_id,),
        ).fetchone()

        meta = {}
        if img_row and img_row["metadata"]:
            try:
                meta = json.loads(img_row["metadata"])
            except json.JSONDecodeError:
                meta = {}

        # Description: prefer human-edited description, else join Qwen3-VL descriptions
        description = meta.get("description")
        if description is None:
            det_rows = conn.execute(
                """
                SELECT DISTINCT description
                FROM detections
                WHERE image_id = ? AND description IS NOT NULL AND TRIM(description) != ''
                """,
                (image_id,),
            ).fetchall()
            description = "\n".join(r["description"].strip() for r in det_rows)

        tags = _fetch_tags_by_type(conn, image_id, bool(meta.get("tags_verified")), "general")
        characters = _fetch_tags_by_type(conn, image_id, bool(meta.get("characters_verified")), "character_name")

        face_identities = _fetch_face_identities_for_image(conn, image_id)
        person_tags = _fetch_tags_by_type(conn, image_id, bool(meta.get("persons_verified")), "person_identity")

        # Keep vault identity names first so positional renaming maps cleanly to face_identities
        persons: list[str] = []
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

    return {
        "description": description,
        "tags": tags,
        "characters": characters,
        "persons": persons,
        "person_identities": face_identities,
    }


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
    """
    If an image has detected faces in face_vault.db and the user edits their names
    in-place, renames those face_identities in face_vault.db and updates matching
    detection_tag_mapping entries in image_pipeline.db.
    """
    if not original_identities:
        return []

    face_conn = _get_face_db_connection()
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
    with _get_db_connection() as conn:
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

        # 1. Sync General Tags
        _sync_tag_group(
            conn=conn,
            image_id=image_id,
            names=tags,
            tag_type="user",
            clear_clause="(tag_type IS NULL OR tag_type NOT IN ('character_name', 'person_identity'))",
            clear_params=(),
        )

        # 2. Sync Characters (character_name)
        _sync_tag_group(
            conn=conn,
            image_id=image_id,
            names=characters,
            tag_type="character_name",
            clear_clause="tag_type = ?",
            clear_params=("character_name",),
        )

        # 3. Rename any detected faces in face_vault.db & sync Persons (person_identity)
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
    try:
        files = [
            f for f in os.listdir(BG_DIR)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
        ]
        if not files:
            return JSONResponse({"url": ""})
        return JSONResponse({"url": f"/static/backgrounds/{random.choice(files)}"})
    except Exception:
        return JSONResponse({"url": ""})


@app.get("/api/weights")
async def get_active_weights(request: Request):
    """Returns currently active scoring weights (hot-reloading if scoring_weights.json changed)."""
    orchestrator: ALICE_Orchestrator = request.app.state.orchestrator
    return JSONResponse(orchestrator.weight_registry.get_config())


@app.get("/api/media/{image_id}")
async def serve_image(image_id: int):
    file_path = await asyncio.to_thread(get_image_file_path, image_id)
    if not file_path or not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail="Image file not found on disk.")
    return FileResponse(file_path)


@app.post("/api/search")
async def search_endpoint(
    request: Request,
    query: str = Form(""),
    search_id: str = Form(default_factory=lambda: uuid.uuid4().hex),
    min_score: float = Form(0.45),
    top_k: int = Form(12),
    detection_confidence: float = Form(0.15),
    require_text_match: bool = Form(False),
    image_weight: Optional[float] = Form(None),
    text_weight: Optional[float] = Form(None),
    image: UploadFile | None = File(None),
):
    clean_query = query.strip()
    if not clean_query and image is None:
        raise HTTPException(status_code=400, detail="Provide a text query or an image.")

    # Clamp numeric hyperparameters to safe bounds; keep image/text weights as None
    # when not explicitly provided so SearchEngine uses learned RankNet ratios.
    search_params = {
        "min_score": max(0.0, min(1.0, min_score)),
        "top_k": max(1, min(100, top_k)),
        "detection_confidence": max(0.01, min(1.0, detection_confidence)),
        "require_text_match": bool(require_text_match),
        "image_weight": max(0.0, min(1.0, image_weight)) if image_weight is not None else None,
        "text_weight": max(0.0, min(1.0, text_weight)) if text_weight is not None else None,
    }

    temp_image_path = None
    if image is not None:
        ext = os.path.splitext(image.filename or "")[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(status_code=400, detail="Only JPG, JPEG, and PNG images are supported.")
        temp_image_path = os.path.join(TEMP_UPLOAD_DIR, f"{uuid.uuid4().hex}{ext}")
        with open(temp_image_path, "wb") as f:
            f.write(await image.read())

    cancel_event = threading.Event()
    orchestrator: ALICE_Orchestrator = request.app.state.orchestrator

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
                verbose=DEBUG_SEARCH,
                cancel_event=cancel_event,
            )

            if DEBUG_SEARCH:
                print_search_results(
                    raw_output,
                    dump_json_path=DEBUG_JSON_PATH,
                    search_params=search_params,
                )

            if cancel_event.is_set():
                return {"results": [], "cancelled": True}

            formatted_results = []
            for match in raw_output.get("matches", []):
                img_id = match["image_id"]
                img_path = match.get("image_path", "")
                filename = os.path.basename(img_path) if img_path else f"ALICE_image_{img_id}.jpg"
                ui_meta = fetch_image_ui_metadata(img_id)

                formatted_results.append({
                    "id": str(img_id),
                    "filename": filename,
                    "url": f"/api/media/{img_id}",
                    "file_url": f"/api/media/{img_id}",
                    "description": ui_meta["description"],
                    "tags": ui_meta["tags"],
                    "characters": ui_meta["characters"],
                    "persons": ui_meta["persons"],
                    "person_identities": ui_meta["person_identities"],
                    "score": round(float(match.get("final_score", 0.0)), 4),
                    "match_reasons": match.get("match_reasons", []),
                })

            return {
                "search_mode": str(raw_output.get("search_mode") or ""),
                "weights_version": str((raw_output.get("query_analysis") or {}).get("weights_version", "default")),
                "total_matches": int(raw_output.get("total_matches", len(formatted_results))),
                "results": formatted_results,
            }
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
        while not task.done():
            if await request.is_disconnected():
                cancel_event.set()
                task.cancel()
                raise HTTPException(status_code=499, detail="Search cancelled by client.")
            await asyncio.sleep(0.2)

        result = await task
        if result.get("cancelled"):
            raise HTTPException(status_code=499, detail="Search cancelled.")
        return result
    except asyncio.CancelledError:
        cancel_event.set()
        raise HTTPException(status_code=499, detail="Search cancelled.")
    finally:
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
    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_excludes=["temp_uploads/*", "databases/*", "configs/*", "*.db*", "search_debug.json"],
    )