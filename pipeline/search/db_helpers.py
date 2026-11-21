import os
import json
import time
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import duckdb
import numpy as np

try:
    from PIL import Image as PILImage
except ImportError:
    PILImage = None

logger = logging.getLogger(__name__)

MIN_IMAGE_PX = 45
_DUCKDB_SQLITE_EXT_INSTALLED = False
_DUCKDB_EXT_LOCK = threading.Lock()


def connect_sqlite_readonly(db_path: str) -> sqlite3.Connection:
    """Opens a fast, lock-free read-only SQLite connection (WAL-compatible)."""
    ro_uri = f"{Path(db_path).resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=15.0)
    conn.execute("PRAGMA query_only = ON;")
    conn.execute("PRAGMA temp_store = MEMORY;")
    conn.execute("PRAGMA cache_size = -16000;")  # ~16 MB read page cache
    return conn


def connect_duckdb_readonly(db_path: str) -> duckdb.DuckDBPyConnection:
    """
    Opens an in-memory DuckDB session with the SQLite database attached READ_ONLY.
    Avoids re-running INSTALL sqlite on every call.
    """
    global _DUCKDB_SQLITE_EXT_INSTALLED
    con = duckdb.connect()
    try:
        con.execute("LOAD sqlite;")
    except Exception:
        with _DUCKDB_EXT_LOCK:
            if not _DUCKDB_SQLITE_EXT_INSTALLED:
                con.execute("INSTALL sqlite;")
                _DUCKDB_SQLITE_EXT_INSTALLED = True
        con.execute("LOAD sqlite;")

    safe_db_path = os.path.abspath(db_path).replace("\\", "/").replace("'", "''")
    con.execute(f"ATTACH '{safe_db_path}' AS sqlite_db (TYPE sqlite, READ_ONLY);")
    return con


def extract_color_terms(metadata: Optional[Dict[str, Any]]) -> List[str]:
    """Extracts normalized color keywords from get_visual_metadata() output."""
    if not metadata or not isinstance(metadata, dict):
        return []
    colors_dict = metadata.get("colors", {})
    terms: List[str] = []
    for key in ("major_color_name", "second_color_name"):
        val = colors_dict.get(key)
        if val and isinstance(val, str) and val.lower() != "none":
            for part in val.split("/"):
                cleaned = part.strip().lower()
                if cleaned:
                    terms.append(cleaned)
    return list(dict.fromkeys(terms))


def build_color_match_sql(color_terms: List[str], alias: str = "i") -> Tuple[str, List[str]]:
    """
    Builds a weighted SQL expression in [0.0, 1.0] matching color terms against
    images.metadata JSON (major=1.0, second=0.6, minor=0.3).
    """
    if not color_terms:
        return "0.0", []

    major_expr = f"COALESCE(json_extract_string({alias}.metadata, '$.colors.major_color_name'), '')"
    second_expr = f"COALESCE(json_extract_string({alias}.metadata, '$.colors.second_color_name'), '')"
    minor_expr = f"COALESCE(json_extract_string({alias}.metadata, '$.colors.minor_color_name'), '')"

    term_scores = []
    params: List[str] = []
    for term in color_terms:
        like_pat = f"%{term.lower()}%"
        term_scores.append(
            f"CASE "
            f"WHEN {major_expr} ILIKE ? THEN 1.0 "
            f"WHEN {second_expr} ILIKE ? THEN 0.6 "
            f"WHEN {minor_expr} ILIKE ? THEN 0.3 "
            f"ELSE 0.0 END"
        )
        params.extend([like_pat, like_pat, like_pat])

    avg_expr = f"(({' + '.join(term_scores)}) / {float(len(color_terms))})"
    return avg_expr, params


def get_db_file_signature(db_path: str) -> Tuple[int, int, int, int]:
    """
    Fast WAL-aware filesystem signature (db_mtime_ns, db_size, wal_mtime_ns, wal_size).
    Detects SQLite writes immediately even before a WAL checkpoint occurs.
    """
    try:
        st = os.stat(db_path)
        db_m, db_s = st.st_mtime_ns, st.st_size
    except OSError:
        return (0, 0, 0, 0)

    wal_path = db_path + "-wal"
    try:
        wst = os.stat(wal_path)
        wal_m, wal_s = wst.st_mtime_ns, wst.st_size
    except OSError:
        wal_m, wal_s = 0, 0

    return (db_m, db_s, wal_m, wal_s)


def _extract_dims_from_meta(meta: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    if not isinstance(meta, dict):
        return None, None
    for src in (meta, meta.get("dimensions") if isinstance(meta.get("dimensions"), dict) else {}):
        w = src.get("width") or src.get("image_width")
        h = src.get("height") or src.get("image_height")
        if w is not None and h is not None:
            try:
                return int(w), int(h)
            except (TypeError, ValueError):
                pass
    return None, None


def _l2_normalize_matrix(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def _chunked_cosine_matmul(matrix_f16: np.ndarray,
                           queries_f32: np.ndarray,
                           chunk_size: int = 8192) -> np.ndarray:
    """
    Computes exact cosine similarities between L2-normalized float16 matrix (N, D)
    and L2-normalized float32 queries (Q, D) -> (N, Q) float32 with bounded peak RAM.
    """
    n_rows = matrix_f16.shape[0]
    n_q = queries_f32.shape[0]
    if n_rows == 0 or n_q == 0:
        return np.empty((n_rows, n_q), dtype=np.float32)

    q_t = np.ascontiguousarray(queries_f32.T, dtype=np.float32)
    if n_rows <= chunk_size:
        return matrix_f16.astype(np.float32, copy=False) @ q_t

    out = np.empty((n_rows, n_q), dtype=np.float32)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        out[start:end] = matrix_f16[start:end].astype(np.float32) @ q_t
    return out


class VectorIndex:
    """
    Lightweight, WAL-aware float16 BLAS Vector & Metadata Index for ALICE.
    - Eliminates per-query JSON float parsing across SQLite/DuckDB.
    - Keeps RAM usage low (~40 MB for 1,800 images / 14k crops; ~210 MB for 10k images).
    - Persists an atomic .npz cache beside image_pipeline.db for near-instant restarts.
    """

    CACHE_SCHEMA_VERSION = 1

    def __init__(self, db_path: str, enable_disk_cache: bool = True):
        self.db_path = os.path.abspath(db_path)
        self.enable_disk_cache = enable_disk_cache
        self.cache_path = os.path.join(
            os.path.dirname(self.db_path),
            f".{os.path.splitext(os.path.basename(self.db_path))[0]}_vecindex.npz"
        )

        self._lock = threading.RLock()
        self._file_sig: Tuple[int, int, int, int] = (0, 0, 0, 0)
        self._logical_sig: str = ""
        self._loaded: bool = False

        # Image metadata lookup: image_id -> dict(image_path, dir_path, file_name, metadata, width, height, valid_size, colors)
        self.images: Dict[int, Dict[str, Any]] = {}
        # Pre-parsed color tuples for fast in-memory color matching: list of (image_id, major, second, minor)
        self._color_entries: List[Tuple[int, str, str, str]] = []
        self._color_by_image: Dict[int, Tuple[str, str, str]] = {}

        # Detection metadata lookup: detection_id -> dict(image_id, category, confidence, bbox, valid_bbox)
        self.detections: Dict[int, Dict[str, Any]] = {}

        # Contiguous float16 vector banks bucketed by dimension:
        # global_by_dim[dim]   = (image_ids_int64, valid_size_bool, matrix_f16)
        # local_by_dim[dim]    = (det_ids_int64, img_ids_int64, cats_str_list, confs_f32, valid_bool, matrix_f16)
        # caformer_by_dim[dim] = (det_ids_int64, img_ids_int64, valid_bool, det_id_to_row, matrix_f16)
        self.global_by_dim: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self.local_by_dim: Dict[int, Tuple[np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray, np.ndarray]] = {}
        self.caformer_by_dim: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, int], np.ndarray]] = {}

    def _compute_logical_signature(self, conn: sqlite3.Connection) -> str:
        """Fast SQLite content signature to detect inserts, deletes, or metadata updates."""
        cur = conn.cursor()
        img_stats = cur.execute(
            "SELECT COUNT(*), COALESCE(MAX(image_id), 0), COALESCE(MAX(updated_at), '') FROM images"
        ).fetchone()
        det_stats = cur.execute(
            "SELECT COUNT(*), COALESCE(MAX(detection_id), 0), COALESCE(MAX(updated_at), '') FROM detections"
        ).fetchone()
        return f"v{self.CACHE_SCHEMA_VERSION}|i:{img_stats[0]}:{img_stats[1]}:{img_stats[2]}|d:{det_stats[0]}:{det_stats[1]}:{det_stats[2]}"

    def ensure_fresh(self) -> None:
        """Ensures the in-memory index matches the latest SQLite state (O(1) stat check when unchanged)."""
        if not os.path.exists(self.db_path):
            return

        current_file_sig = get_db_file_signature(self.db_path)
        if self._loaded and current_file_sig == self._file_sig:
            return

        with self._lock:
            current_file_sig = get_db_file_signature(self.db_path)
            if self._loaded and current_file_sig == self._file_sig:
                return

            with connect_sqlite_readonly(self.db_path) as conn:
                logical_sig = self._compute_logical_signature(conn)

                if self._loaded and logical_sig == self._logical_sig:
                    self._file_sig = current_file_sig
                    return

                # Attempt fast disk cache reload on cold boot
                if not self._loaded and self.enable_disk_cache and self._try_load_disk_cache(logical_sig, conn):
                    self._file_sig = current_file_sig
                    self._logical_sig = logical_sig
                    self._loaded = True
                    return

                self._rebuild_from_sqlite(conn, logical_sig)
                self._file_sig = current_file_sig
                self._logical_sig = logical_sig
                self._loaded = True

    def _load_relational_metadata(self, conn: sqlite3.Connection) -> None:
        """Loads compact image & detection metadata (no vector strings) into RAM."""
        self.images.clear()
        self._color_entries.clear()
        self._color_by_image.clear()
        self.detections.clear()

        cur = conn.cursor()
        for img_id, d_path, f_name, meta_raw in cur.execute(
            """
            SELECT i.image_id, d.dir_path, i.file_name, i.metadata
            FROM images i
            JOIN directories d ON i.dir_id = d.dir_id
            """
        ):
            meta = {}
            if meta_raw:
                try:
                    meta = json.loads(meta_raw)
                except json.JSONDecodeError:
                    meta = {}

            full_path = os.path.join(d_path, f_name)
            w, h = _extract_dims_from_meta(meta)
            valid_size = not (w is not None and h is not None and (w < MIN_IMAGE_PX or h < MIN_IMAGE_PX))

            colors_dict = meta.get("colors", {}) if isinstance(meta, dict) else {}
            major = str(colors_dict.get("major_color_name") or "").lower()
            second = str(colors_dict.get("second_color_name") or "").lower()
            minor = str(colors_dict.get("minor_color_name") or "").lower()

            self.images[img_id] = {
                "image_id": img_id,
                "image_path": full_path,
                "dir_path": d_path,
                "file_name": f_name,
                "metadata": meta,
                "width": w,
                "height": h,
                "valid_size": valid_size,
            }
            self._color_entries.append((img_id, major, second, minor))
            self._color_by_image[img_id] = (major, second, minor)

        for det_id, img_id, cat, bbox_raw, conf in cur.execute(
            "SELECT detection_id, image_id, category, bbox, confidence FROM detections"
        ):
            bbox = [0, 0, 0, 0]
            valid_bbox = True
            if bbox_raw:
                try:
                    parsed = json.loads(bbox_raw)
                    if isinstance(parsed, list) and len(parsed) == 4:
                        bbox = parsed
                        bw = float(parsed[2]) - float(parsed[0])
                        bh = float(parsed[3]) - float(parsed[1])
                        valid_bbox = (bw >= MIN_IMAGE_PX and bh >= MIN_IMAGE_PX)
                except Exception:
                    pass

            self.detections[det_id] = {
                "detection_id": det_id,
                "image_id": img_id,
                "category": (cat or "").lower(),
                "confidence": float(conf or 0.0),
                "bbox": bbox,
                "valid_bbox": valid_bbox,
            }

    def _rebuild_from_sqlite(self, conn: sqlite3.Connection, logical_sig: str) -> None:
        t0 = time.perf_counter()
        self._load_relational_metadata(conn)

        cur = conn.cursor()

        # 1. Global SigLIP 2 vectors
        g_buckets_ids: Dict[int, List[int]] = {}
        g_buckets_vecs: Dict[int, List[List[float]]] = {}
        for img_id, vec_str in cur.execute(
            "SELECT image_id, global_vector FROM images WHERE global_vector IS NOT NULL AND global_vector != '[]'"
        ):
            try:
                vec = json.loads(vec_str)
                if isinstance(vec, list) and len(vec) > 0:
                    dim = len(vec)
                    g_buckets_ids.setdefault(dim, []).append(img_id)
                    g_buckets_vecs.setdefault(dim, []).append(vec)
            except Exception:
                continue

        self.global_by_dim.clear()
        for dim, ids in g_buckets_ids.items():
            mat = np.asarray(g_buckets_vecs[dim], dtype=np.float32)
            mat_f16 = _l2_normalize_matrix(mat).astype(np.float16)
            id_arr = np.asarray(ids, dtype=np.int64)
            valid_arr = np.asarray(
                [self.images.get(int(i), {}).get("valid_size", True) for i in ids],
                dtype=bool
            )
            self.global_by_dim[dim] = (id_arr, valid_arr, mat_f16)
            del mat

        # 2. Local SigLIP 2 vectors & CAFormer character vectors (1 pass over detections)
        l_buckets_det: Dict[int, List[int]] = {}
        l_buckets_img: Dict[int, List[int]] = {}
        l_buckets_vecs: Dict[int, List[List[float]]] = {}

        c_buckets_det: Dict[int, List[int]] = {}
        c_buckets_img: Dict[int, List[int]] = {}
        c_buckets_vecs: Dict[int, List[List[float]]] = {}

        for det_id, img_id, local_str, caf_str in cur.execute(
            """
            SELECT detection_id, image_id, local_vector, caformer_vector
            FROM detections
            WHERE (local_vector IS NOT NULL AND local_vector != '[]')
               OR (caformer_vector IS NOT NULL AND caformer_vector != '[]')
            """
        ):
            if local_str and local_str != "[]":
                try:
                    vec = json.loads(local_str)
                    if isinstance(vec, list) and len(vec) > 0:
                        dim = len(vec)
                        l_buckets_det.setdefault(dim, []).append(det_id)
                        l_buckets_img.setdefault(dim, []).append(img_id)
                        l_buckets_vecs.setdefault(dim, []).append(vec)
                except Exception:
                    pass

            if caf_str and caf_str != "[]":
                try:
                    vec = json.loads(caf_str)
                    if isinstance(vec, list) and len(vec) > 0:
                        dim = len(vec)
                        c_buckets_det.setdefault(dim, []).append(det_id)
                        c_buckets_img.setdefault(dim, []).append(img_id)
                        c_buckets_vecs.setdefault(dim, []).append(vec)
                except Exception:
                    pass

        self.local_by_dim.clear()
        for dim, det_ids in l_buckets_det.items():
            mat = np.asarray(l_buckets_vecs[dim], dtype=np.float32)
            mat_f16 = _l2_normalize_matrix(mat).astype(np.float16)
            det_arr = np.asarray(det_ids, dtype=np.int64)
            img_arr = np.asarray(l_buckets_img[dim], dtype=np.int64)
            cats = [self.detections.get(int(d), {}).get("category", "") for d in det_ids]
            confs = np.asarray(
                [self.detections.get(int(d), {}).get("confidence", 0.0) for d in det_ids],
                dtype=np.float32
            )
            valid_arr = np.asarray(
                [
                    self.detections.get(int(d), {}).get("valid_bbox", True)
                    and self.images.get(int(i), {}).get("valid_size", True)
                    for d, i in zip(det_ids, l_buckets_img[dim])
                ],
                dtype=bool
            )
            self.local_by_dim[dim] = (det_arr, img_arr, cats, confs, valid_arr, mat_f16)
            del mat

        self.caformer_by_dim.clear()
        for dim, det_ids in c_buckets_det.items():
            mat = np.asarray(c_buckets_vecs[dim], dtype=np.float32)
            mat_f16 = _l2_normalize_matrix(mat).astype(np.float16)
            det_arr = np.asarray(det_ids, dtype=np.int64)
            img_arr = np.asarray(c_buckets_img[dim], dtype=np.int64)
            valid_arr = np.asarray(
                [
                    self.detections.get(int(d), {}).get("valid_bbox", True)
                    and self.images.get(int(i), {}).get("valid_size", True)
                    for d, i in zip(det_ids, c_buckets_img[dim])
                ],
                dtype=bool
            )
            det_map = {int(d): idx for idx, d in enumerate(det_ids)}
            self.caformer_by_dim[dim] = (det_arr, img_arr, valid_arr, det_map, mat_f16)
            del mat

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_g = sum(v[0].size for v in self.global_by_dim.values())
        n_l = sum(v[0].size for v in self.local_by_dim.values())
        n_c = sum(v[0].size for v in self.caformer_by_dim.values())
        logger.info(
            f"[VectorIndex] Built in {elapsed_ms:.1f} ms "
            f"(global={n_g}, local={n_l}, caformer={n_c}, dtype=float16)"
        )

        if self.enable_disk_cache:
            self._save_disk_cache(logical_sig)

    def _save_disk_cache(self, logical_sig: str) -> None:
        try:
            arrays: Dict[str, Any] = {
                "logical_sig": np.array(logical_sig),
                "g_dims": np.asarray(list(self.global_by_dim.keys()), dtype=np.int32),
                "l_dims": np.asarray(list(self.local_by_dim.keys()), dtype=np.int32),
                "c_dims": np.asarray(list(self.caformer_by_dim.keys()), dtype=np.int32),
            }
            for dim, (ids, _, mat) in self.global_by_dim.items():
                arrays[f"g_{dim}_ids"] = ids
                arrays[f"g_{dim}_mat"] = mat
            for dim, (det_ids, img_ids, _, _, _, mat) in self.local_by_dim.items():
                arrays[f"l_{dim}_det"] = det_ids
                arrays[f"l_{dim}_img"] = img_ids
                arrays[f"l_{dim}_mat"] = mat
            for dim, (det_ids, img_ids, _, _, mat) in self.caformer_by_dim.items():
                arrays[f"c_{dim}_det"] = det_ids
                arrays[f"c_{dim}_img"] = img_ids
                arrays[f"c_{dim}_mat"] = mat

            tmp_path = self.cache_path + ".tmp.npz"
            np.savez(tmp_path, **arrays)
            os.replace(tmp_path, self.cache_path)
        except Exception as exc:
            logger.warning(f"[VectorIndex] Could not persist disk cache: {exc}")

    def _try_load_disk_cache(self, expected_sig: str, conn: sqlite3.Connection) -> bool:
        if not os.path.isfile(self.cache_path):
            return False
        t0 = time.perf_counter()
        try:
            with np.load(self.cache_path, allow_pickle=False) as data:
                cached_sig = str(data["logical_sig"].item())
                if cached_sig != expected_sig:
                    return False

                self._load_relational_metadata(conn)

                self.global_by_dim.clear()
                for dim in data["g_dims"].tolist():
                    ids = data[f"g_{dim}_ids"]
                    mat = data[f"g_{dim}_mat"]
                    valid_arr = np.asarray(
                        [self.images.get(int(i), {}).get("valid_size", True) for i in ids],
                        dtype=bool
                    )
                    self.global_by_dim[dim] = (ids, valid_arr, mat)

                self.local_by_dim.clear()
                for dim in data["l_dims"].tolist():
                    det_ids = data[f"l_{dim}_det"]
                    img_ids = data[f"l_{dim}_img"]
                    mat = data[f"l_{dim}_mat"]
                    cats = [self.detections.get(int(d), {}).get("category", "") for d in det_ids]
                    confs = np.asarray(
                        [self.detections.get(int(d), {}).get("confidence", 0.0) for d in det_ids],
                        dtype=np.float32
                    )
                    valid_arr = np.asarray(
                        [
                            self.detections.get(int(d), {}).get("valid_bbox", True)
                            and self.images.get(int(i), {}).get("valid_size", True)
                            for d, i in zip(det_ids, img_ids)
                        ],
                        dtype=bool
                    )
                    self.local_by_dim[dim] = (det_ids, img_ids, cats, confs, valid_arr, mat)

                self.caformer_by_dim.clear()
                for dim in data["c_dims"].tolist():
                    det_ids = data[f"c_{dim}_det"]
                    img_ids = data[f"c_{dim}_img"]
                    mat = data[f"c_{dim}_mat"]
                    valid_arr = np.asarray(
                        [
                            self.detections.get(int(d), {}).get("valid_bbox", True)
                            and self.images.get(int(i), {}).get("valid_size", True)
                            for d, i in zip(det_ids, img_ids)
                        ],
                        dtype=bool
                    )
                    det_map = {int(d): idx for idx, d in enumerate(det_ids)}
                    self.caformer_by_dim[dim] = (det_ids, img_ids, valid_arr, det_map, mat)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(f"[VectorIndex] Loaded disk cache in {elapsed_ms:.1f} ms")
            return True
        except Exception as exc:
            logger.warning(f"[VectorIndex] Disk cache load skipped ({exc}); rebuilding from SQLite.")
            return False

    # -------------------------------------------------------------------------
    # FAST IN-MEMORY COLOR & VECTOR SEARCH OPERATIONS
    # -------------------------------------------------------------------------
    def compute_color_scores(self, color_terms: List[str],
                             image_ids: Optional[List[int]] = None) -> Dict[int, float]:
        """Exact equivalent of build_color_match_sql() evaluated in-memory (< 1 ms)."""
        if not color_terms:
            return {}
        terms = [t.strip().lower() for t in color_terms if t and t.strip()]
        if not terms:
            return {}

        denom = float(len(terms))
        scores: Dict[int, float] = {}

        if image_ids is not None:
            iterable = (
                (iid, *self._color_by_image[iid])
                for iid in image_ids
                if iid in self._color_by_image
            )
        else:
            iterable = self._color_entries

        for iid, major, second, minor in iterable:
            total = 0.0
            for term in terms:
                if term in major:
                    total += 1.0
                elif term in second:
                    total += 0.6
                elif term in minor:
                    total += 0.3
            if total > 0.0:
                scores[iid] = total / denom

        return scores

    def max_text_vector_sim_by_image(self, text_vectors: List[List[float]]) -> Dict[int, float]:
        """
        Computes MAX cosine similarity across all text_vectors over BOTH global and local
        SigLIP 2 vectors per image_id using chunked BLAS matrix multiplication.
        """
        if not text_vectors:
            return {}

        vec_dim = len(text_vectors[0])
        q_mat = _l2_normalize_matrix(np.asarray(text_vectors, dtype=np.float32))
        max_by_img: Dict[int, float] = {}

        if vec_dim in self.global_by_dim:
            img_ids, _, mat = self.global_by_dim[vec_dim]
            sims = _chunked_cosine_matmul(mat, q_mat).max(axis=1)
            for iid, sim in zip(img_ids.tolist(), sims.tolist()):
                max_by_img[iid] = sim

        if vec_dim in self.local_by_dim:
            _, img_ids, _, _, _, mat = self.local_by_dim[vec_dim]
            sims = _chunked_cosine_matmul(mat, q_mat).max(axis=1)
            for iid, sim in zip(img_ids.tolist(), sims.tolist()):
                prev = max_by_img.get(iid)
                if prev is None or sim > prev:
                    max_by_img[iid] = sim

        return max_by_img

    def search_global_vectors(self, global_vec: List[float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (image_ids, valid_size_mask, cosine_sims) for matching dim."""
        vec_dim = len(global_vec)
        if vec_dim not in self.global_by_dim:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool), np.empty(0, dtype=np.float32)

        img_ids, valid_mask, mat = self.global_by_dim[vec_dim]
        q_mat = _l2_normalize_matrix(np.asarray([global_vec], dtype=np.float32))
        sims = _chunked_cosine_matmul(mat, q_mat)[:, 0]
        return img_ids, valid_mask, sims

    def search_local_vectors_batch(self, local_vecs: List[List[float]]):
        """
        Computes (N_local, K_crops) cosine similarities in ONE BLAS call for all crops of matching dim.
        Returns (det_ids, img_ids, cats, confs, valid_mask, sims_2d) or None.
        """
        if not local_vecs:
            return None
        vec_dim = len(local_vecs[0])
        if vec_dim not in self.local_by_dim:
            return None

        det_ids, img_ids, cats, confs, valid_mask, mat = self.local_by_dim[vec_dim]
        q_mat = _l2_normalize_matrix(np.asarray(local_vecs, dtype=np.float32))
        sims_2d = _chunked_cosine_matmul(mat, q_mat)
        return det_ids, img_ids, cats, confs, valid_mask, sims_2d

    def search_caformer_vectors(self,
                                query_vec: List[float],
                                candidate_det_ids: Optional[List[int]] = None
                                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes CAFormer cosine similarities against either a filtered subset of detection_ids
        or all indexed character detections of matching dim.
        Returns (det_ids, img_ids, valid_mask, sims).
        """
        vec_dim = len(query_vec)
        if vec_dim not in self.caformer_by_dim:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=bool),
                np.empty(0, dtype=np.float32),
            )

        det_ids, img_ids, valid_mask, det_map, mat = self.caformer_by_dim[vec_dim]
        q_mat = _l2_normalize_matrix(np.asarray([query_vec], dtype=np.float32))

        if candidate_det_ids:
            row_idxs = [det_map[d] for d in candidate_det_ids if d in det_map]
            if row_idxs:
                idx_arr = np.asarray(row_idxs, dtype=np.int64)
                sub_mat = mat[idx_arr]
                sims = _chunked_cosine_matmul(sub_mat, q_mat)[:, 0]
                return det_ids[idx_arr], img_ids[idx_arr], valid_mask[idx_arr], sims

        sims = _chunked_cosine_matmul(mat, q_mat)[:, 0]
        return det_ids, img_ids, valid_mask, sims