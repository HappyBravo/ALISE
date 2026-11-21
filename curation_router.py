import io
import os
import json
import sqlite3
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Dict, Any

from dotenv import dotenv_values
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, Response
from PIL import Image, ImageOps
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
config = dotenv_values(PROJECT_ROOT / ".env")

DB_DIR = PROJECT_ROOT / config.get("DB_DIR", "databases")
DB_PATH = DB_DIR / "image_pipeline.db"
FACE_DB_PATH = DB_DIR / "face_vault.db"
FACE_KEY = config.get("FACE_DB_KEY")

CHARACTER_TAG_TYPES = ("character_name", "character")
CANONICAL_CHARACTER_TYPE = "character_name"

router = APIRouter()


@contextmanager
def db_connection(write: bool = False):
    """
    Transaction-safe SQLite context manager.
    - Enforces foreign keys and busy timeout.
    - Uses BEGIN IMMEDIATE for write operations.
    - Rolls back all changes on any error and always closes the connection.
    """
    if not DB_PATH.exists():
        raise HTTPException(status_code=500, detail=f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(str(DB_PATH), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        if write:
            conn.execute("BEGIN IMMEDIATE;")
        yield conn
        if write and conn.in_transaction:
            conn.execute("COMMIT;")
    except Exception:
        if write and conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise
    finally:
        conn.close()


def _get_tags_schema(conn: sqlite3.Connection) -> tuple[str, Optional[str]]:
    """Detects actual column names on the `tags` table."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(tags);").fetchall()}
    name_col = "tag_name" if "tag_name" in cols else "name"
    type_col = "tag_type" if "tag_type" in cols else ("type" if "type" in cols else None)
    return name_col, type_col


def _normalize_tag_type(raw_type: str) -> str:
    t = (raw_type or "").strip().lower()
    if t in CHARACTER_TAG_TYPES:
        return CANONICAL_CHARACTER_TYPE
    if t == "person_identity":
        return "person_identity"
    return t


def _build_insert_sql(
    conn: sqlite3.Connection,
    table_name: str,
    provided_values: Dict[str, Any],
) -> tuple[str, List[Any]]:
    """
    Inspects PRAGMA table_info(table_name) and supplies safe defaults for any
    NOT NULL columns without defaults so inserts never silently fail.
    """
    cols_info = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    final_cols: List[str] = []
    final_vals: List[Any] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for r in cols_info:
        c_name = r["name"]
        is_pk = bool(r["pk"])
        not_null = bool(r["notnull"])
        has_default = r["dflt_value"] is not None

        if c_name in provided_values:
            final_cols.append(c_name)
            final_vals.append(provided_values[c_name])
        elif not_null and not has_default and not is_pk:
            c_low = c_name.lower()
            if "conf" in c_low or "score" in c_low or "weight" in c_low:
                final_cols.append(c_name)
                final_vals.append(1.0)
            elif "verified" in c_low or "manual" in c_low or "active" in c_low:
                final_cols.append(c_name)
                final_vals.append(1)
            elif "source" in c_low or "origin" in c_low or "pipeline" in c_low:
                final_cols.append(c_name)
                final_vals.append("human_curation")
            elif "time" in c_low or "date" in c_low or "created" in c_low or "updated" in c_low:
                final_cols.append(c_name)
                final_vals.append(now_iso)
            else:
                final_cols.append(c_name)
                final_vals.append("")

    if not final_cols:
        raise RuntimeError(f"No matching columns found for table '{table_name}'")

    placeholders = ", ".join(["?"] * len(final_cols))
    cols_joined = ", ".join(final_cols)
    return f"INSERT INTO {table_name} ({cols_joined}) VALUES ({placeholders});", final_vals


def _parse_metadata_dict(raw_meta: Optional[str], image_id: int) -> Dict[str, Any]:
    """Parses images.metadata strictly; raises if corrupted instead of silently overwriting."""
    if not raw_meta:
        return {}
    try:
        parsed = json.loads(raw_meta)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Corrupted JSON in images.metadata for image_id={image_id}: {exc}")
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Unexpected non-object metadata for image_id={image_id}")
    return parsed


def _sync_face_vault_rename(old_name: str, new_name: str) -> bool:
    """
    Lightweight SQLite rename/merge directly on face_vault.db (no ONNX model load).
    Returns False if face vault is unavailable or old_name has no biometric record.
    Raises RuntimeError only on genuine SQLite errors so the parent transaction rolls back.
    """
    if not FACE_DB_PATH.exists():
        return False

    old_clean = old_name.strip()
    new_clean = new_name.strip()
    if not old_clean or not new_clean or old_clean.lower() == new_clean.lower():
        return False

    conn = sqlite3.connect(str(FACE_DB_PATH), timeout=15.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 10000;")
        conn.execute("BEGIN IMMEDIATE;")

        old_row = conn.execute(
            "SELECT identity_id FROM face_identities WHERE LOWER(identity_name) = ? LIMIT 1;",
            (old_clean.lower(),),
        ).fetchone()
        if not old_row:
            conn.execute("ROLLBACK;")
            return False

        old_id = old_row["identity_id"]
        target_row = conn.execute(
            "SELECT identity_id FROM face_identities WHERE LOWER(identity_name) = ? LIMIT 1;",
            (new_clean.lower(),),
        ).fetchone()

        if target_row and target_row["identity_id"] != old_id:
            target_id = target_row["identity_id"]
            conn.execute(
                "UPDATE face_sightings SET identity_id = ? WHERE identity_id = ?;",
                (target_id, old_id),
            )
            conn.execute(
                "UPDATE face_identities SET is_human_verified = 1 WHERE identity_id = ?;",
                (target_id,),
            )
            conn.execute("DELETE FROM face_identities WHERE identity_id = ?;", (old_id,))
        else:
            conn.execute(
                "UPDATE face_identities SET identity_name = ?, is_human_verified = 1 WHERE identity_id = ?;",
                (new_clean, old_id),
            )

        conn.execute("COMMIT;")
        return True
    except Exception as exc:
        if conn.in_transaction:
            conn.execute("ROLLBACK;")
        raise RuntimeError(f"Face vault rename failed ('{old_name}' -> '{new_name}'): {exc}")
    finally:
        conn.close()


def ensure_curation_indexes() -> None:
    """Creates lookup indexes and normalizes any legacy 'character' tag_type rows to 'character_name'."""
    if not DB_PATH.exists():
        return
    with db_connection(write=True) as conn:
        name_col, type_col = _get_tags_schema(conn)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_det_image_id ON detections(image_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_det_category ON detections(category);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_dtm_det_id ON detection_tag_mapping(detection_id);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_dtm_tag_id ON detection_tag_mapping(tag_id);")
        conn.execute(f"CREATE INDEX IF NOT EXISTS idx_tags_name ON tags({name_col});")
        if type_col:
            conn.execute(
                f"UPDATE tags SET {type_col} = ? WHERE LOWER({type_col}) = 'character';",
                (CANONICAL_CHARACTER_TYPE,),
            )


ensure_curation_indexes()


@lru_cache(maxsize=600)
def _render_thumbnail_bytes(full_path: str, mtime: float, max_dim: int = 240) -> bytes:
    with Image.open(full_path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=80, optimize=True)
        return buf.getvalue()


# ==============================================================================
# Request Models
# ==============================================================================
class RenameIdentityRequest(BaseModel):
    old_name: str
    new_name: str
    tag_type: str = "person_identity"


class UpdateDetectionRequest(BaseModel):
    category: str
    description: str = ""
    tags: List[str] = []
    person_name: Optional[str] = ""
    character_name: Optional[str] = ""


# ==============================================================================
# Read Endpoints
# ==============================================================================
@router.get("/curation")
def serve_curation_page():
    return FileResponse(FRONTEND_DIR / "curation.html")


@router.get("/api/curation/categories")
def get_available_categories() -> Dict[str, Any]:
    """Returns canonical categories from category_mappings.json merged with DB categories."""
    cats = set()
    mapping_file = PROJECT_ROOT / "category_mappings.json"
    if mapping_file.exists():
        try:
            with open(mapping_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, str) and v.strip():
                        cats.add(v.strip().lower())
                    elif isinstance(v, list) and k.strip():
                        cats.add(k.strip().lower())
        except Exception:
            pass

    with db_connection() as conn:
        for r in conn.execute(
            "SELECT DISTINCT LOWER(category) AS category FROM detections WHERE category IS NOT NULL;"
        ).fetchall():
            if r["category"]:
                cats.add(r["category"])

    return {"categories": sorted(cats)}


@router.get("/api/curation/filters")
def get_filters() -> Dict[str, Any]:
    with db_connection() as conn:
        name_col, _ = _get_tags_schema(conn)
        cats = [
            r["category"]
            for r in conn.execute(
                "SELECT DISTINCT LOWER(category) AS category FROM detections WHERE category IS NOT NULL ORDER BY category;"
            ).fetchall()
        ]
        unknown_persons = [
            dict(r)
            for r in conn.execute(f"""
                SELECT t.{name_col} AS tag_name, COUNT(DISTINCT d.image_id) AS image_count
                FROM tags t
                JOIN detection_tag_mapping m ON t.tag_id = m.tag_id
                JOIN detections d ON m.detection_id = d.detection_id
                WHERE LOWER(t.{name_col}) LIKE 'unknown_face%'
                GROUP BY t.{name_col}
                ORDER BY image_count DESC;
            """).fetchall()
        ]
        unknown_chars = [
            dict(r)
            for r in conn.execute(f"""
                SELECT t.{name_col} AS tag_name, COUNT(DISTINCT d.image_id) AS image_count
                FROM tags t
                JOIN detection_tag_mapping m ON t.tag_id = m.tag_id
                JOIN detections d ON m.detection_id = d.detection_id
                WHERE LOWER(t.{name_col}) LIKE 'unknown_character%'
                GROUP BY t.{name_col}
                ORDER BY image_count DESC;
            """).fetchall()
        ]
    return {
        "categories": cats,
        "unknown_persons": unknown_persons,
        "unknown_characters": unknown_chars,
    }


@router.get("/api/curation/tag-suggestions")
def get_tag_suggestions(
    q: str = Query(..., min_length=1),
    limit: int = Query(12, ge=1, le=30),
) -> Dict[str, Any]:
    compact = "".join(q.split()).lower()
    if len(compact) <= 3:
        return {"suggestions": []}

    raw_clean = q.strip().lower()
    underscore_variant = "_".join(raw_clean.split())
    like_raw = f"%{raw_clean}%"
    like_under = f"%{underscore_variant}%"

    with db_connection() as conn:
        name_col, type_col = _get_tags_schema(conn)
        type_select = f"t.{type_col} AS tag_type" if type_col else "'general' AS tag_type"
        group_by_type = f", t.{type_col}" if type_col else ""

        rows = conn.execute(
            f"""
            SELECT
                t.{name_col} AS tag_name,
                {type_select},
                COUNT(DISTINCT d.image_id) AS image_count
            FROM tags t
            JOIN detection_tag_mapping m ON t.tag_id = m.tag_id
            JOIN detections d ON m.detection_id = d.detection_id
            WHERE LOWER(t.{name_col}) LIKE ?
               OR LOWER(t.{name_col}) LIKE ?
            GROUP BY t.tag_id, t.{name_col}{group_by_type}
            ORDER BY
                CASE
                    WHEN LOWER(t.{name_col}) = ? OR LOWER(t.{name_col}) = ? THEN 0
                    WHEN LOWER(t.{name_col}) LIKE ? OR LOWER(t.{name_col}) LIKE ? THEN 1
                    ELSE 2
                END ASC,
                image_count DESC,
                t.{name_col} ASC
            LIMIT ?;
            """,
            (
                like_raw,
                like_under,
                raw_clean,
                underscore_variant,
                f"{raw_clean}%",
                f"{underscore_variant}%",
                limit,
            ),
        ).fetchall()

    return {
        "suggestions": [
            {
                "tag_name": r["tag_name"],
                "tag_type": r["tag_type"] or "general",
                "image_count": int(r["image_count"]),
            }
            for r in rows
        ]
    }


@router.get("/api/curation/images")
def list_images(
    category: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    unnamed_only: bool = Query(False),
    offset: int = Query(0, ge=0),
    limit: int = Query(24, ge=1, le=100),
) -> Dict[str, Any]:
    with db_connection() as conn:
        name_col, type_col = _get_tags_schema(conn)
        where_clauses = ["1=1"]
        params: List[Any] = []

        if category:
            where_clauses.append("""
                EXISTS (
                    SELECT 1 FROM detections d
                    WHERE d.image_id = i.image_id AND LOWER(d.category) = ?
                )
            """)
            params.append(category.strip().lower())

        if unnamed_only:
            where_clauses.append(f"""
                EXISTS (
                    SELECT 1 FROM detections d
                    JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
                    JOIN tags t ON m.tag_id = t.tag_id
                    WHERE d.image_id = i.image_id
                      AND (LOWER(t.{name_col}) LIKE 'unknown_face%' OR LOWER(t.{name_col}) LIKE 'unknown_character%')
                )
            """)

        if search:
            raw_s = search.strip().lower()
            kw = f"%{raw_s}%"
            kw_under = f"%{'_'.join(raw_s.split())}%"
            where_clauses.append(f"""
                (
                    LOWER(i.file_name) LIKE ?
                    OR LOWER(i.file_name) LIKE ?
                    OR LOWER(dir.dir_path) LIKE ?
                    OR CAST(i.image_id AS TEXT) = ?
                    OR EXISTS (
                        SELECT 1 FROM detections d
                        LEFT JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
                        LEFT JOIN tags t ON m.tag_id = t.tag_id
                        WHERE d.image_id = i.image_id
                          AND (
                              LOWER(t.{name_col}) LIKE ?
                              OR LOWER(t.{name_col}) LIKE ?
                              OR LOWER(COALESCE(d.description, '')) LIKE ?
                          )
                    )
                    OR EXISTS (
                        SELECT 1 FROM image_tag_mapping itm
                        JOIN tags t ON itm.tag_id = t.tag_id
                        WHERE itm.image_id = i.image_id
                          AND (LOWER(t.{name_col}) LIKE ? OR LOWER(t.{name_col}) LIKE ?)
                    )
                )
            """)
            params.extend([kw, kw_under, kw, raw_s, kw, kw_under, kw, kw, kw_under])

        where_sql = " AND ".join(where_clauses)

        total = conn.execute(
            f"""
            SELECT COUNT(*) AS cnt
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE {where_sql};
            """,
            params,
        ).fetchone()["cnt"]

        rows = conn.execute(
            f"""
            SELECT i.image_id, i.file_name, dir.dir_path
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE {where_sql}
            ORDER BY i.image_id ASC
            LIMIT ? OFFSET ?;
            """,
            params + [limit, offset],
        ).fetchall()

        image_ids = [r["image_id"] for r in rows]
        id_map: Dict[int, List[str]] = {iid: [] for iid in image_ids}

        if image_ids:
            ph = ", ".join(["?"] * len(image_ids))
            type_cond = (
                f"LOWER(t.{type_col}) IN ('person_identity', 'character_name', 'character') OR "
                if type_col
                else ""
            )
            tag_rows = conn.execute(
                f"""
                SELECT DISTINCT image_id, tag_name
                FROM (
                    SELECT d.image_id, t.{name_col} AS tag_name
                    FROM detections d
                    JOIN detection_tag_mapping m ON d.detection_id = m.detection_id
                    JOIN tags t ON m.tag_id = t.tag_id
                    WHERE d.image_id IN ({ph})
                      AND ({type_cond}LOWER(t.{name_col}) LIKE 'unknown_%')
                    UNION
                    SELECT itm.image_id, t.{name_col} AS tag_name
                    FROM image_tag_mapping itm
                    JOIN tags t ON itm.tag_id = t.tag_id
                    WHERE itm.image_id IN ({ph})
                      AND ({type_cond}LOWER(t.{name_col}) LIKE 'unknown_%')
                );
                """,
                image_ids + image_ids,
            ).fetchall()
            for tr in tag_rows:
                if len(id_map[tr["image_id"]]) < 3:
                    id_map[tr["image_id"]].append(tr["tag_name"])

        items = [
            {
                "image_id": r["image_id"],
                "file_name": r["file_name"],
                "folder": os.path.basename(r["dir_path"]),
                "identities": id_map.get(r["image_id"], []),
            }
            for r in rows
        ]

    return {"total": total, "items": items}


@router.get("/api/curation/thumbnail/{image_id}")
def serve_thumbnail(image_id: int):
    with db_connection() as conn:
        img = conn.execute(
            """
            SELECT i.file_name, dir.dir_path
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE i.image_id = ?;
            """,
            (image_id,),
        ).fetchone()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    full_path = os.path.join(img["dir_path"], img["file_name"])
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail="File missing on disk")

    thumb_bytes = _render_thumbnail_bytes(full_path, os.path.getmtime(full_path), 240)
    return Response(
        content=thumb_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.get("/api/curation/images/{image_id}")
def get_image_detail(image_id: int) -> Dict[str, Any]:
    with db_connection() as conn:
        name_col, type_col = _get_tags_schema(conn)
        type_select = f"t.{type_col} AS tag_type" if type_col else "'general' AS tag_type"

        img = conn.execute(
            """
            SELECT i.image_id, i.file_name, i.metadata, dir.dir_path
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE i.image_id = ?;
            """,
            (image_id,),
        ).fetchone()
        if not img:
            raise HTTPException(status_code=404, detail="Image not found")

        img_meta = json.loads(img["metadata"]) if img["metadata"] else {}
        curation_overrides = img_meta.get("curation_overrides", {}) if isinstance(img_meta, dict) else {}

        dets = conn.execute(
            """
            SELECT detection_id, category, bbox, confidence, description
            FROM detections
            WHERE image_id = ?
            ORDER BY confidence DESC;
            """,
            (image_id,),
        ).fetchall()

        # Batch-load all tags for every detection on this image in 1 SQL query
        tags_by_det: Dict[int, List[sqlite3.Row]] = defaultdict(list)
        det_ids = [d["detection_id"] for d in dets]
        if det_ids:
            ph = ", ".join(["?"] * len(det_ids))
            for row in conn.execute(
                f"""
                SELECT m.detection_id, t.{name_col} AS tag_name, {type_select}, m.confidence AS tag_conf
                FROM detection_tag_mapping m
                JOIN tags t ON m.tag_id = t.tag_id
                WHERE m.detection_id IN ({ph})
                ORDER BY m.confidence DESC, t.{name_col} ASC;
                """,
                det_ids,
            ).fetchall():
                tags_by_det[row["detection_id"]].append(row)

        det_list = []
        image_characters: List[str] = []
        image_persons: List[str] = []

        for d in dets:
            det_id = d["detection_id"]
            det_id_str = str(det_id)
            tags = tags_by_det.get(det_id, [])

            cat_lower = (d["category"] or "").strip().lower()
            person_names: List[str] = []
            character_names: List[str] = []
            general_tags: List[str] = []

            for t in tags:
                t_name = t["tag_name"]
                t_type = (t["tag_type"] or "").strip().lower()

                if t_type == "person_identity" or t_name.lower().startswith("unknown_face"):
                    if t_name not in person_names:
                        person_names.append(t_name)
                elif t_type in CHARACTER_TAG_TYPES or t_name.lower().startswith("unknown_character"):
                    if t_name not in character_names:
                        character_names.append(t_name)
                else:
                    general_tags.append(t_name)

            ov = curation_overrides.get(det_id_str, {}) if isinstance(curation_overrides, dict) else {}
            if isinstance(ov, dict) and "character_name" in ov:
                ov_chars = [c.strip() for c in str(ov["character_name"] or "").split(",") if c.strip()]
                character_names = ov_chars
            if isinstance(ov, dict) and "person_name" in ov:
                ov_persons = [p.strip() for p in str(ov["person_name"] or "").split(",") if p.strip()]
                person_names = ov_persons

            identity_set = {x.lower() for x in (person_names + character_names)}
            general_tags = [g for g in general_tags if g.lower() not in identity_set]

            for cn in character_names:
                if cn not in image_characters:
                    image_characters.append(cn)
            for pn in person_names:
                if pn not in image_persons:
                    image_persons.append(pn)

            det_list.append({
                "detection_id": det_id,
                "category": cat_lower,
                "bbox": json.loads(d["bbox"]) if d["bbox"] else [],
                "confidence": round(float(d["confidence"] or 0.0), 4),
                "description": d["description"] or "",
                "person_name": ", ".join(person_names),
                "character_name": ", ".join(character_names),
                "general_tags": general_tags,
                "tags": [{"name": t["tag_name"], "type": t["tag_type"]} for t in tags],
            })

        # Also merge any verified image-level character/person tags saved from Main UI (image_tag_mapping)
        img_level_rows = conn.execute(
            f"""
            SELECT t.{name_col} AS tag_name, {type_select}
            FROM image_tag_mapping itm
            JOIN tags t ON itm.tag_id = t.tag_id
            WHERE itm.image_id = ?
            ORDER BY t.{name_col} ASC;
            """,
            (image_id,),
        ).fetchall()
        for r in img_level_rows:
            t_name = r["tag_name"]
            t_type = (r["tag_type"] or "").strip().lower()
            if t_type in CHARACTER_TAG_TYPES and t_name not in image_characters:
                image_characters.append(t_name)
            elif t_type == "person_identity" and t_name not in image_persons:
                image_persons.append(t_name)

    return {
        "image_id": img["image_id"],
        "file_name": img["file_name"],
        "full_path": os.path.join(img["dir_path"], img["file_name"]),
        "metadata": img_meta,
        "characters": image_characters,
        "persons": image_persons,
        "detections": det_list,
    }


@router.get("/api/curation/raw-image/{image_id}")
def serve_raw_image(image_id: int):
    with db_connection() as conn:
        img = conn.execute(
            """
            SELECT i.file_name, dir.dir_path
            FROM images i
            JOIN directories dir ON i.dir_id = dir.dir_id
            WHERE i.image_id = ?;
            """,
            (image_id,),
        ).fetchone()
    if not img:
        raise HTTPException(status_code=404, detail="Image not found")
    full_path = os.path.join(img["dir_path"], img["file_name"])
    if not os.path.exists(full_path):
        raise HTTPException(status_code=404, detail=f"File missing on disk: {full_path}")
    return FileResponse(full_path, headers={"Cache-Control": "public, max-age=3600"})


# ==============================================================================
# Atomic Write Endpoints (All-or-Nothing Rollback + Explicit Verification)
# ==============================================================================
@router.post("/api/curation/rename-identity")
def rename_identity(req: RenameIdentityRequest) -> Dict[str, Any]:
    old_clean = req.old_name.strip().lower()
    old_under = "_".join(old_clean.split())
    new_clean = "_".join(req.new_name.strip().lower().split())
    canonical_type = _normalize_tag_type(req.tag_type)

    if not old_clean or not new_clean:
        raise HTTPException(status_code=400, detail="Both current tag and new name are required.")
    if old_clean == new_clean or old_under == new_clean:
        raise HTTPException(status_code=400, detail="New name must be different from the current tag.")
    if canonical_type not in {"person_identity", CANONICAL_CHARACTER_TYPE}:
        raise HTTPException(status_code=400, detail=f"Invalid tag_type '{req.tag_type}'.")

    try:
        with db_connection(write=True) as conn:
            name_col, type_col = _get_tags_schema(conn)

            old_row = conn.execute(
                f"SELECT tag_id, {name_col} AS tag_name FROM tags WHERE LOWER({name_col}) IN (?, ?) LIMIT 1;",
                (old_clean, old_under),
            ).fetchone()
            if not old_row:
                raise HTTPException(status_code=404, detail=f"Tag '{old_clean}' not found in SQLite.")

            old_tag_id = old_row["tag_id"]
            exact_old_name = old_row["tag_name"].lower()

            affected_rows = conn.execute(
                """
                SELECT m.detection_id, d.image_id
                FROM detection_tag_mapping m
                JOIN detections d ON m.detection_id = d.detection_id
                WHERE m.tag_id = ?;
                """,
                (old_tag_id,),
            ).fetchall()
            affected_det_ids = [r["detection_id"] for r in affected_rows]

            existing_new = conn.execute(
                f"SELECT tag_id FROM tags WHERE LOWER({name_col}) = ?;", (new_clean,)
            ).fetchone()

            if existing_new and existing_new["tag_id"] != old_tag_id:
                target_tag_id = existing_new["tag_id"]
                if type_col:
                    conn.execute(
                        f"UPDATE tags SET {type_col} = ? WHERE tag_id = ?;",
                        (canonical_type, target_tag_id),
                    )

                for det_id in affected_det_ids:
                    already = conn.execute(
                        "SELECT 1 FROM detection_tag_mapping WHERE detection_id = ? AND tag_id = ?;",
                        (det_id, target_tag_id),
                    ).fetchone()
                    if not already:
                        map_sql, map_params = _build_insert_sql(
                            conn,
                            "detection_tag_mapping",
                            {"detection_id": det_id, "tag_id": target_tag_id},
                        )
                        cur = conn.execute(map_sql, map_params)
                        if cur.rowcount != 1:
                            raise RuntimeError(
                                f"Failed to link detection #{det_id} to tag '{new_clean}'."
                            )

                conn.execute(
                    "UPDATE OR IGNORE image_tag_mapping SET tag_id = ?, is_human_verified = 1 WHERE tag_id = ?;",
                    (target_tag_id, old_tag_id),
                )
                conn.execute("DELETE FROM image_tag_mapping WHERE tag_id = ?;", (old_tag_id,))
                conn.execute("DELETE FROM detection_tag_mapping WHERE tag_id = ?;", (old_tag_id,))
                conn.execute("DELETE FROM tags WHERE tag_id = ?;", (old_tag_id,))
            else:
                target_tag_id = old_tag_id
                if type_col:
                    cur = conn.execute(
                        f"UPDATE tags SET {name_col} = ?, {type_col} = ? WHERE tag_id = ?;",
                        (new_clean, canonical_type, old_tag_id),
                    )
                else:
                    cur = conn.execute(
                        f"UPDATE tags SET {name_col} = ? WHERE tag_id = ?;",
                        (new_clean, old_tag_id),
                    )
                if cur.rowcount != 1:
                    raise RuntimeError(f"Failed to update tag row for '{exact_old_name}'.")

            if affected_det_ids:
                ph = ", ".join(["?"] * len(affected_det_ids))
                linked_cnt = conn.execute(
                    f"""
                    SELECT COUNT(DISTINCT detection_id) AS cnt
                    FROM detection_tag_mapping
                    WHERE tag_id = ? AND detection_id IN ({ph});
                    """,
                    [target_tag_id] + affected_det_ids,
                ).fetchone()["cnt"]
                if linked_cnt != len(set(affected_det_ids)):
                    raise RuntimeError(
                        f"Integrity check failed: expected {len(set(affected_det_ids))} linked detections, found {linked_cnt}."
                    )

            by_image: Dict[int, List[int]] = {}
            for r in affected_rows:
                by_image.setdefault(r["image_id"], []).append(r["detection_id"])

            override_key = "character_name" if canonical_type == CANONICAL_CHARACTER_TYPE else "person_name"
            for img_id, det_ids in by_image.items():
                img_row = conn.execute(
                    "SELECT metadata FROM images WHERE image_id = ?;", (img_id,)
                ).fetchone()
                img_meta = _parse_metadata_dict(img_row["metadata"] if img_row else None, img_id)
                overrides = img_meta.setdefault("curation_overrides", {})
                for det_id in det_ids:
                    det_ov = overrides.setdefault(str(det_id), {})
                    det_ov[override_key] = new_clean
                conn.execute(
                    "UPDATE images SET metadata = ? WHERE image_id = ?;",
                    (json.dumps(img_meta), img_id),
                )

            vault_updated = False
            if canonical_type == "person_identity":
                vault_updated = _sync_face_vault_rename(exact_old_name, new_clean)

        return {
            "status": "ok",
            "old_name": exact_old_name,
            "new_name": new_clean,
            "tag_type": canonical_type,
            "updated_detections": len(set(affected_det_ids)),
            "face_vault_synced": vault_updated,
        }
    except HTTPException:
        raise
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail=f"SQL constraint violation (rolled back): {exc}")
    except sqlite3.OperationalError as exc:
        raise HTTPException(status_code=503, detail=f"Database busy/unavailable (rolled back): {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rename aborted & rolled back: {exc}")


@router.put("/api/curation/detections/{detection_id}")
def update_detection(detection_id: int, req: UpdateDetectionRequest) -> Dict[str, Any]:
    clean_cat = req.category.strip().lower()
    clean_desc = req.description.strip()

    clean_persons = list(dict.fromkeys(
        "_".join(p.strip().lower().split())
        for p in (req.person_name or "").split(",")
        if p.strip()
    ))
    clean_chars = list(dict.fromkeys(
        "_".join(c.strip().lower().split())
        for c in (req.character_name or "").split(",")
        if c.strip()
    ))
    clean_person_str = ", ".join(clean_persons)
    clean_char_str = ", ".join(clean_chars)

    if not clean_cat:
        raise HTTPException(status_code=400, detail="Category cannot be empty.")

    try:
        with db_connection(write=True) as conn:
            name_col, type_col = _get_tags_schema(conn)
            type_select = f"t.{type_col} AS tag_type" if type_col else "'general' AS tag_type"

            det_row = conn.execute(
                "SELECT image_id FROM detections WHERE detection_id = ?;", (detection_id,)
            ).fetchone()
            if not det_row:
                raise HTTPException(status_code=404, detail=f"Detection #{detection_id} not found.")
            image_id = det_row["image_id"]

            # 1. Read existing identity tags on this detection (supports both character_name & legacy character)
            existing_rows = conn.execute(
                f"""
                SELECT t.{name_col} AS tag_name, {type_select}
                FROM detection_tag_mapping m
                JOIN tags t ON m.tag_id = t.tag_id
                WHERE m.detection_id = ?;
                """,
                (detection_id,),
            ).fetchall()

            old_person_tags = {
                r["tag_name"].lower()
                for r in existing_rows
                if (r["tag_type"] or "").lower() == "person_identity"
                or r["tag_name"].lower().startswith("unknown_face")
            }
            old_char_tags = {
                r["tag_name"].lower()
                for r in existing_rows
                if (r["tag_type"] or "").lower() in CHARACTER_TAG_TYPES
                or r["tag_name"].lower().startswith("unknown_character")
            }

            # 2. Update detections row
            det_cols = {r["name"] for r in conn.execute("PRAGMA table_info(detections);").fetchall()}
            if "is_human_verified" in det_cols:
                cur = conn.execute(
                    "UPDATE detections SET category = ?, description = ?, is_human_verified = 1 WHERE detection_id = ?;",
                    (clean_cat, clean_desc, detection_id),
                )
            else:
                cur = conn.execute(
                    "UPDATE detections SET category = ?, description = ? WHERE detection_id = ?;",
                    (clean_cat, clean_desc, detection_id),
                )
            if cur.rowcount != 1:
                raise RuntimeError(f"Failed to update detections row #{detection_id}.")

            # 3. Persist exact character_name & person_name in images.metadata curation_overrides
            img_row = conn.execute(
                "SELECT metadata FROM images WHERE image_id = ?;", (image_id,)
            ).fetchone()
            if not img_row:
                raise RuntimeError(f"Parent image #{image_id} not found.")
            img_meta = _parse_metadata_dict(img_row["metadata"], image_id)
            overrides = img_meta.setdefault("curation_overrides", {})
            overrides[str(detection_id)] = {
                "character_name": clean_char_str,
                "person_name": clean_person_str,
            }
            cur_img = conn.execute(
                "UPDATE images SET metadata = ? WHERE image_id = ?;",
                (json.dumps(img_meta), image_id),
            )
            if cur_img.rowcount != 1:
                raise RuntimeError(f"Failed to update metadata on image #{image_id}.")

            # 4. Build deduplicated (tag_name, tag_type) list using canonical 'character_name'
            stale_identities = (old_person_tags - set(clean_persons)) | (old_char_tags - set(clean_chars))
            general_tags = [
                "_".join(t.strip().lower().split())
                for t in req.tags
                if t.strip() and "_".join(t.strip().lower().split()) not in stale_identities
            ]

            ordered_tags: List[tuple[str, str]] = []
            if clean_cat == "character":
                for cn in clean_chars:
                    ordered_tags.append((cn, CANONICAL_CHARACTER_TYPE))
                for pn in clean_persons:
                    ordered_tags.append((pn, "person_identity"))
            else:
                for pn in clean_persons:
                    ordered_tags.append((pn, "person_identity"))
                for cn in clean_chars:
                    ordered_tags.append((cn, CANONICAL_CHARACTER_TYPE))

            for gt in general_tags:
                ordered_tags.append((gt, "general"))

            seen = set()
            final_tags: List[tuple[str, str]] = []
            for t_name, t_type in ordered_tags:
                if t_name not in seen:
                    seen.add(t_name)
                    final_tags.append((t_name, t_type))

            # 5. Rewrite detection_tag_mapping strictly
            conn.execute("DELETE FROM detection_tag_mapping WHERE detection_id = ?;", (detection_id,))

            for tag_name, tag_type in final_tags:
                row = conn.execute(
                    f"SELECT tag_id FROM tags WHERE LOWER({name_col}) = ?;", (tag_name,)
                ).fetchone()

                if row:
                    tag_id = row["tag_id"]
                    if type_col and tag_type in ("person_identity", CANONICAL_CHARACTER_TYPE):
                        conn.execute(
                            f"UPDATE tags SET {type_col} = ? WHERE tag_id = ?;",
                            (tag_type, tag_id),
                        )
                else:
                    tag_vals = {name_col: tag_name}
                    if type_col:
                        tag_vals[type_col] = tag_type
                    ins_tag_sql, ins_tag_params = _build_insert_sql(conn, "tags", tag_vals)
                    cur_tag = conn.execute(ins_tag_sql, ins_tag_params)
                    if cur_tag.rowcount != 1 or not cur_tag.lastrowid:
                        raise RuntimeError(f"Failed to insert new tag '{tag_name}'.")
                    tag_id = cur_tag.lastrowid

                map_sql, map_params = _build_insert_sql(
                    conn,
                    "detection_tag_mapping",
                    {"detection_id": detection_id, "tag_id": tag_id},
                )
                cur_map = conn.execute(map_sql, map_params)
                if cur_map.rowcount != 1:
                    raise RuntimeError(f"Failed to map tag '{tag_name}' to detection #{detection_id}.")

            # 6. Verify final mapping count
            verified_count = conn.execute(
                "SELECT COUNT(*) AS cnt FROM detection_tag_mapping WHERE detection_id = ?;",
                (detection_id,),
            ).fetchone()["cnt"]
            if verified_count != len(final_tags):
                raise RuntimeError(
                    f"Integrity check failed: expected {len(final_tags)} tag mappings, stored {verified_count}."
                )

            # 7. Sync face_vault.db if a single person identity was renamed on this box
            if len(clean_persons) == 1 and old_person_tags:
                new_p = clean_persons[0]
                for old_p in old_person_tags:
                    if old_p != new_p:
                        _sync_face_vault_rename(old_p, new_p)

        return {
            "status": "ok",
            "detection_id": detection_id,
            "category": clean_cat,
            "person_name": clean_person_str,
            "character_name": clean_char_str,
            "tags": [t[0] for t in final_tags],
        }
    except HTTPException:
        raise
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail=f"SQL constraint violation (rolled back): {exc}")
    except sqlite3.OperationalError as exc:
        raise HTTPException(status_code=503, detail=f"Database busy/unavailable (rolled back): {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Save aborted & rolled back: {exc}")


@router.delete("/api/curation/detections/{detection_id}")
def delete_detection(detection_id: int) -> Dict[str, Any]:
    try:
        with db_connection(write=True) as conn:
            name_col, _ = _get_tags_schema(conn)

            det_row = conn.execute(
                "SELECT image_id FROM detections WHERE detection_id = ?;",
                (detection_id,),
            ).fetchone()
            if not det_row:
                raise HTTPException(status_code=404, detail=f"Detection #{detection_id} not found.")
            image_id = det_row["image_id"]

            img_row = conn.execute(
                "SELECT metadata FROM images WHERE image_id = ?;", (image_id,)
            ).fetchone()
            if img_row and img_row["metadata"]:
                img_meta = _parse_metadata_dict(img_row["metadata"], image_id)
                if isinstance(img_meta.get("curation_overrides"), dict):
                    if str(detection_id) in img_meta["curation_overrides"]:
                        del img_meta["curation_overrides"][str(detection_id)]
                        conn.execute(
                            "UPDATE images SET metadata = ? WHERE image_id = ?;",
                            (json.dumps(img_meta), image_id),
                        )

            conn.execute(
                "DELETE FROM detection_tag_mapping WHERE detection_id = ?;",
                (detection_id,),
            )
            cur_del = conn.execute(
                "DELETE FROM detections WHERE detection_id = ?;",
                (detection_id,),
            )
            if cur_del.rowcount != 1:
                raise RuntimeError(f"Failed to delete detection #{detection_id}.")

            conn.execute(
                f"""
                DELETE FROM tags
                WHERE (LOWER({name_col}) LIKE 'unknown_face%' OR LOWER({name_col}) LIKE 'unknown_character%')
                  AND NOT EXISTS (
                      SELECT 1 FROM detection_tag_mapping m WHERE m.tag_id = tags.tag_id
                  );
                """
            )

        return {"status": "ok", "deleted_detection_id": detection_id, "image_id": image_id}
    except HTTPException:
        raise
    except sqlite3.IntegrityError as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete detection #{detection_id} because another table references it (rolled back): {exc}",
        )
    except sqlite3.OperationalError as exc:
        raise HTTPException(status_code=503, detail=f"Database busy/unavailable (rolled back): {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Delete aborted & rolled back: {exc}")