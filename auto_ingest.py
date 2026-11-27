import asyncio
import ctypes
import json
import logging
import os
import sqlite3
import sys
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch
from PIL import Image

from pipeline.stage_1.stage1_inference import OWLv2Pipeline

try:
    import psutil
except ImportError:
    psutil = None

if os.name == "nt":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

MIN_IMAGE_PX = 45

DEFAULT_WATCH_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "watched_folders": ["images"],
    "recursive": False,
    "allowed_extensions": [".jpg", ".jpeg", ".png"],
    "scan_interval_sec": 10,
    "file_stability_sec": 3,
    "batch_size": 15,
    "resources": {
        "min_free_vram_mb": 3500.0,
        "min_free_ram_mb": 3000.0,
        "max_cpu_percent": 75.0,
        "min_user_idle_sec": 20.0,
        "retry_interval_sec": 15,
    },
    "ingestion": {
        "confidence_threshold": 0.22,
        "foreground_threshold": 0.15,
        "bbox_merge_threshold": 0.25,
        "bbox_merge_metric": "IOS",
        "max_detections_per_image": 12,
        "max_universal_crops_per_image": 6,
        "visualize": False,
    },
    "deletion": {
        "delete_missing_from_db": True,
        "clean_face_vault": True,
        "clean_orphan_unknown_tags": True,
        "safety_skip_if_root_missing": True,
    },
}


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# =============================================================================
# CROSS-PLATFORM RESOURCE MONITOR (Zero Mandatory Dependencies)
# =============================================================================
class ResourceMonitor:
    """Checks free RAM, CPU utilization, GPU VRAM, and active user search idle state."""

    @staticmethod
    def get_free_ram_mb() -> float:
        if psutil is not None:
            return psutil.virtual_memory().available / (1024 ** 2)

        if os.name == "nt":
            try:
                class MEMORYSTATUSEX(ctypes.Structure):
                    _fields_ = [
                        ("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                    ]

                stat = MEMORYSTATUSEX()
                stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                    return stat.ullAvailPhys / (1024 ** 2)
            except Exception:
                pass

        if os.path.exists("/proc/meminfo"):
            try:
                with open("/proc/meminfo", "r", encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("MemAvailable:"):
                            kb = float(line.split()[1])
                            return kb / 1024.0
            except Exception:
                pass

        return float("inf")

    @staticmethod
    def get_cpu_percent(sample_sec: float = 0.25) -> float:
        if psutil is not None:
            return float(psutil.cpu_percent(interval=sample_sec))

        if os.name == "nt":
            try:
                class FILETIME(ctypes.Structure):
                    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

                def _ft_to_int(ft: FILETIME) -> int:
                    return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

                idle1, kern1, user1 = FILETIME(), FILETIME(), FILETIME()
                idle2, kern2, user2 = FILETIME(), FILETIME(), FILETIME()
                get_times = ctypes.windll.kernel32.GetSystemTimes
                if get_times(ctypes.byref(idle1), ctypes.byref(kern1), ctypes.byref(user1)):
                    time.sleep(sample_sec)
                    if get_times(ctypes.byref(idle2), ctypes.byref(kern2), ctypes.byref(user2)):
                        d_idle = _ft_to_int(idle2) - _ft_to_int(idle1)
                        d_sys = (_ft_to_int(kern2) - _ft_to_int(kern1)) + (_ft_to_int(user2) - _ft_to_int(user1))
                        if d_sys > 0:
                            return max(0.0, min(100.0, (1.0 - (d_idle / d_sys)) * 100.0))
            except Exception:
                pass

        if hasattr(os, "getloadavg"):
            try:
                load1 = os.getloadavg()[0]
                cores = os.cpu_count() or 1
                return min(100.0, (load1 / cores) * 100.0)
            except Exception:
                pass

        return 0.0

    @staticmethod
    def get_free_vram_mb(device: str = "cuda") -> Optional[float]:
        if device != "cuda" or not torch.cuda.is_available():
            return None
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            return free_bytes / (1024 ** 2)
        except Exception:
            return None

    def check_host_resources(self,
                             res_cfg: Dict[str, Any],
                             is_search_busy: bool = False,
                             seconds_since_search: float = float("inf")) -> Tuple[bool, str, Dict[str, Any]]:
        """Checks non-VRAM gates first (user activity, RAM, CPU)."""
        min_idle = float(res_cfg.get("min_user_idle_sec", 20.0))
        min_ram = float(res_cfg.get("min_free_ram_mb", 3000.0))
        max_cpu = float(res_cfg.get("max_cpu_percent", 75.0))

        free_ram = self.get_free_ram_mb()
        cpu_pct = self.get_cpu_percent(sample_sec=0.25)

        snapshot: Dict[str, Any] = {
            "checked_at": _utc_now_iso(),
            "free_ram_mb": round(free_ram, 1) if free_ram != float("inf") else None,
            "cpu_percent": round(cpu_pct, 1),
            "is_search_busy": is_search_busy,
            "seconds_since_search": round(seconds_since_search, 1) if seconds_since_search != float("inf") else None,
        }

        if is_search_busy:
            return False, "user search currently active", snapshot
        if seconds_since_search < min_idle:
            return False, f"waiting for user idle cooldown ({seconds_since_search:.0f}s/{min_idle:.0f}s)", snapshot
        if free_ram < min_ram:
            return False, f"low system RAM ({free_ram:.0f} MB free < {min_ram:.0f} MB required)", snapshot
        if cpu_pct > max_cpu:
            return False, f"high CPU load ({cpu_pct:.1f}% > {max_cpu:.1f}% limit)", snapshot

        return True, "host_ok", snapshot

    def check_vram(self,
                   res_cfg: Dict[str, Any],
                   device: str = "cuda") -> Tuple[bool, str, Optional[float]]:
        """Checks live CUDA free VRAM after any internal warm cache has been released."""
        if device != "cuda" or not torch.cuda.is_available():
            return True, "cpu_mode", None

        min_vram = float(res_cfg.get("min_free_vram_mb", 3500.0))
        free_vram = self.get_free_vram_mb(device=device)
        if free_vram is None:
            return True, "vram_unknown", None
        if free_vram < min_vram:
            return False, f"low GPU VRAM ({free_vram:.0f} MB free < {min_vram:.0f} MB required)", round(free_vram, 1)
        return True, "vram_ok", round(free_vram, 1)


# =============================================================================
# AUTO-INGEST & DELETION WATCHER SERVICE
# =============================================================================
class AutoIngestService:
    """
    Background folder monitor for ALICE:
    - Hot-reloads watch_config.json from the project root.
    - Tracks new images (waiting for file write stability), queues them when resources
      are constrained, and ingests in safe batches once GPU/RAM/CPU are free.
    - Automatically pauses when a user search is active or within the idle cooldown.
    - Detects moved/renamed files via SHA-256 and updates SQLite paths without re-running ML.
    - Detects deleted files and cascades deletion across image_pipeline.db & face_vault.db.
    """

    def __init__(self,
                 orchestrator: Any,
                 project_root: Path,
                 config_path: Optional[Path] = None,
                 inference_lock: Optional[asyncio.Lock] = None,
                 is_search_busy_cb: Optional[Callable[[], bool]] = None,
                 last_search_ts_cb: Optional[Callable[[], float]] = None,
                 on_db_mutated_cb: Optional[Callable[[List[int]], None]] = None,
                 crop_dir: str = "",
                 annotation_dir: str = "",
                 face_crop_dir: str = ""):
        self.orchestrator = orchestrator
        self.project_root = Path(project_root).resolve()
        self.config_path = Path(config_path) if config_path else (self.project_root / "watch_config.json")

        self.inference_lock = inference_lock or asyncio.Lock()
        self.is_search_busy_cb = is_search_busy_cb or (lambda: False)
        self.last_search_ts_cb = last_search_ts_cb or (lambda: 0.0)
        self.on_db_mutated_cb = on_db_mutated_cb

        self.crop_dir = crop_dir
        self.annotation_dir = annotation_dir
        self.face_crop_dir = face_crop_dir

        self.resource_monitor = ResourceMonitor()
        self._config: Dict[str, Any] = json.loads(json.dumps(DEFAULT_WATCH_CONFIG))
        self._config_mtime: Optional[float] = None
        self._schema_verified: bool = False

        self._state_lock = threading.RLock()
        self._staging_files: Dict[str, Tuple[str, int, int, float]] = {}
        self._pending_queue: OrderedDict[str, str] = OrderedDict()
        self._ignored_files: Dict[str, Tuple[int, int, str]] = {}

        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._manual_paused: bool = False
        self._task: Optional[asyncio.Task] = None
        self._is_ingesting: bool = False

        self._last_scan_at: Optional[str] = None
        self._last_resource_status: Dict[str, Any] = {"ok": True, "reason": "idle"}
        self._last_error: Optional[str] = None
        self._total_ingested: int = 0
        self._total_moved: int = 0
        self._total_deleted: int = 0

        self._ensure_config_exists()
        self._reload_config_if_changed(force=True)

    # -------------------------------------------------------------------------
    # CONFIG MANAGEMENT (Hot-Reload)
    # -------------------------------------------------------------------------
    def _ensure_config_exists(self) -> None:
        if not self.config_path.exists():
            try:
                with open(self.config_path, "w", encoding="utf-8") as f:
                    json.dump(DEFAULT_WATCH_CONFIG, f, indent=2)
                logger.info(f"[AutoIngest] Created default config at {self.config_path}")
            except OSError as exc:
                logger.warning(f"[AutoIngest] Could not create {self.config_path}: {exc}")

    def _reload_config_if_changed(self, force: bool = False) -> None:
        if not self.config_path.exists():
            return
        try:
            mtime = self.config_path.stat().st_mtime
        except OSError:
            return
        if not force and self._config_mtime == mtime:
            return

        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = json.load(f)

            merged = json.loads(json.dumps(DEFAULT_WATCH_CONFIG))
            for k, v in raw.items():
                if isinstance(v, dict) and isinstance(merged.get(k), dict):
                    merged[k].update(v)
                else:
                    merged[k] = v

            self._config = merged
            self._config_mtime = mtime
            logger.info(
                f"[AutoIngest] Loaded {self.config_path.name} "
                f"(enabled={merged['enabled']}, folders={len(merged.get('watched_folders', []))}, "
                f"recursive={merged.get('recursive', False)})"
            )
        except Exception as exc:
            logger.error(f"[AutoIngest] Failed to parse {self.config_path}: {exc}")
            self._last_error = f"Config parse error: {exc}"

    def _resolve_watched_folders(self) -> List[Tuple[str, bool]]:
        raw_folders = self._config.get("watched_folders") or []
        resolved: List[Tuple[str, bool]] = []
        seen: Set[str] = set()

        for entry in raw_folders:
            if not isinstance(entry, str) or not entry.strip():
                continue
            p = Path(entry.strip())
            if not p.is_absolute():
                p = (self.project_root / p).resolve()
            abs_str = str(p)
            norm = _norm_path(abs_str)
            if norm in seen:
                continue
            seen.add(norm)
            resolved.append((abs_str, p.is_dir()))
        return resolved

    # -------------------------------------------------------------------------
    # FILESYSTEM SCANNING & DB STATE RECONCILIATION
    # -------------------------------------------------------------------------
    @staticmethod
    def _is_path_under_folder(file_dir_norm: str, folder_norm: str, recursive: bool) -> bool:
        if not recursive:
            return file_dir_norm == folder_norm
        return file_dir_norm == folder_norm or file_dir_norm.startswith(folder_norm + os.sep)

    def _scan_disk_images(self,
                          existing_folders: List[str],
                          recursive: bool,
                          allowed_exts: Set[str]) -> Dict[str, Tuple[str, int, int]]:
        found: Dict[str, Tuple[str, int, int]] = {}

        def _walk_dir(target_dir: str) -> None:
            try:
                with os.scandir(target_dir) as it:
                    for entry in it:
                        try:
                            if entry.is_dir(follow_symlinks=False):
                                if recursive and not entry.name.startswith(("_", ".")):
                                    if entry.name.lower() not in ("cropped", "annotations", "faces"):
                                        _walk_dir(entry.path)
                                continue
                            if not entry.is_file(follow_symlinks=False):
                                continue
                            ext = os.path.splitext(entry.name)[1].lower()
                            if ext not in allowed_exts:
                                continue
                            st = entry.stat(follow_symlinks=False)
                            if st.st_size <= 0:
                                continue
                            abs_p = os.path.abspath(entry.path)
                            found[_norm_path(abs_p)] = (abs_p, st.st_size, st.st_mtime_ns)
                        except OSError:
                            continue
            except OSError as exc:
                logger.warning(f"[AutoIngest] Could not scan '{target_dir}': {exc}")

        for folder in existing_folders:
            _walk_dir(folder)

        return found

    def _query_db_images_in_watched_folders(self,
                                            existing_folders: List[str],
                                            recursive: bool) -> Tuple[Dict[str, Tuple[int, Optional[str], int]], Set[str]]:
        db_path = self.orchestrator.db_path
        if not db_path or not os.path.exists(db_path):
            return {}, set()

        if not self._schema_verified:
            OWLv2Pipeline.ensure_tracking_schema(db_path)
            self._schema_verified = True

        folder_norms = [_norm_path(f) for f in existing_folders]
        db_watched: Dict[str, Tuple[int, Optional[str], int]] = {}
        all_processed_hashes: Set[str] = set()

        with sqlite3.connect(db_path, timeout=20.0) as conn:
            cur = conn.cursor()
            rows = cur.execute(
                """
                SELECT i.image_id, d.dir_path, i.file_name, i.file_hash, i.is_processed
                FROM images i
                JOIN directories d ON i.dir_id = d.dir_id
                """
            ).fetchall()

            for img_id, d_path, f_name, f_hash, is_proc in rows:
                if f_hash and int(is_proc or 0) == 1:
                    all_processed_hashes.add(f_hash)
                dir_norm = _norm_path(d_path)
                if any(self._is_path_under_folder(dir_norm, fn, recursive) for fn in folder_norms):
                    full_norm = _norm_path(os.path.join(d_path, f_name))
                    db_watched[full_norm] = (int(img_id), f_hash, int(is_proc or 0))

        return db_watched, all_processed_hashes

    def _relocate_moved_image(self, image_id: int, new_path: str) -> bool:
        db_path = self.orchestrator.db_path
        dir_path = os.path.dirname(os.path.abspath(new_path))
        file_name = os.path.basename(new_path)

        try:
            with sqlite3.connect(db_path, timeout=20.0) as conn:
                cur = conn.cursor()
                cur.execute("PRAGMA foreign_keys = ON;")
                cur.execute("INSERT OR IGNORE INTO directories (dir_path) VALUES (?)", (dir_path,))
                dir_id = cur.execute(
                    "SELECT dir_id FROM directories WHERE dir_path = ?",
                    (dir_path,)
                ).fetchone()[0]
                cur.execute(
                    "UPDATE images SET dir_id = ?, file_name = ? WHERE image_id = ?",
                    (dir_id, file_name, image_id)
                )
            logger.info(f"[AutoIngest] Detected moved/renamed image_id={image_id} -> '{new_path}' (no re-ingest needed).")
            return True
        except sqlite3.Error as exc:
            logger.warning(f"[AutoIngest] Could not relocate image_id={image_id} -> '{new_path}': {exc}")
            return False

    def _delete_images_from_databases(self,
                                      image_ids: List[int],
                                      clean_face_vault: bool = True,
                                      clean_orphan_tags: bool = True) -> List[int]:
        if not image_ids:
            return []

        unique_ids = list(dict.fromkeys(int(i) for i in image_ids))
        db_path = self.orchestrator.db_path
        face_db_path = self.orchestrator.face_db_path
        ph = ", ".join(["?"] * len(unique_ids))

        det_ids_to_clean: List[int] = []

        with sqlite3.connect(db_path, timeout=30.0) as conn:
            cur = conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")

            det_ids_to_clean = [
                r[0] for r in cur.execute(
                    f"SELECT detection_id FROM detections WHERE image_id IN ({ph})",
                    unique_ids
                ).fetchall()
            ]

            cur.execute(f"DELETE FROM images WHERE image_id IN ({ph})", unique_ids)

            if clean_orphan_tags:
                cur.execute(
                    """
                    DELETE FROM tags
                    WHERE (LOWER(tag_name) LIKE 'unknown_face%' OR LOWER(tag_name) LIKE 'unknown_character%')
                      AND NOT EXISTS (SELECT 1 FROM detection_tag_mapping m WHERE m.tag_id = tags.tag_id)
                      AND NOT EXISTS (SELECT 1 FROM image_tag_mapping im WHERE im.tag_id = tags.tag_id)
                    """
                )

        if clean_face_vault and det_ids_to_clean and face_db_path and os.path.exists(face_db_path):
            try:
                det_ph = ", ".join(["?"] * len(det_ids_to_clean))
                with sqlite3.connect(face_db_path, timeout=20.0) as f_conn:
                    f_cur = f_conn.cursor()
                    f_cur.execute("PRAGMA foreign_keys = ON;")
                    f_cur.execute(
                        f"DELETE FROM face_sightings WHERE detection_id IN ({det_ph})",
                        det_ids_to_clean
                    )
                    f_cur.execute(
                        """
                        DELETE FROM face_identities
                        WHERE is_human_verified = 0
                          AND LOWER(identity_name) LIKE 'unknown_face%'
                          AND NOT EXISTS (
                              SELECT 1 FROM face_sightings fs WHERE fs.identity_id = face_identities.identity_id
                          )
                        """
                    )
            except sqlite3.Error as exc:
                logger.warning(f"[AutoIngest] Face vault cleanup warning: {exc}")

        logger.info(
            f"[AutoIngest] Deleted {len(unique_ids)} missing image(s) "
            f"({len(det_ids_to_clean)} detection(s)) from database."
        )
        return unique_ids

    @staticmethod
    def _is_too_small_image(file_path: str) -> bool:
        try:
            with Image.open(file_path) as im:
                return im.width < MIN_IMAGE_PX or im.height < MIN_IMAGE_PX
        except Exception:
            return False

    def _scan_and_reconcile_sync(self) -> Tuple[int, List[int]]:
        self._reload_config_if_changed()
        if not self._config.get("enabled", True):
            return len(self._pending_queue), []

        now = time.monotonic()
        recursive = bool(self._config.get("recursive", False))
        allowed_exts = {
            e.strip().lower() for e in (self._config.get("allowed_extensions") or [".jpg", ".jpeg", ".png"])
        }
        stability_sec = max(0.0, float(self._config.get("file_stability_sec", 3.0)))
        del_cfg = self._config.get("deletion") or {}
        safety_skip = bool(del_cfg.get("safety_skip_if_root_missing", True))

        folder_checks = self._resolve_watched_folders()
        existing_folders = [f for f, exists in folder_checks if exists]
        for folder, exists in folder_checks:
            if not exists and safety_skip:
                logger.debug(f"[AutoIngest] Watched folder missing/unmounted (skipped safely): {folder}")

        if not existing_folders:
            self._last_scan_at = _utc_now_iso()
            return len(self._pending_queue), []

        disk_files = self._scan_disk_images(existing_folders, recursive, allowed_exts)
        db_watched, all_processed_hashes = self._query_db_images_in_watched_folders(existing_folders, recursive)

        with self._state_lock:
            for stale_norm in list(self._staging_files.keys()):
                if stale_norm not in disk_files:
                    self._staging_files.pop(stale_norm, None)
            for stale_norm in list(self._pending_queue.keys()):
                if stale_norm not in disk_files:
                    self._pending_queue.pop(stale_norm, None)
            for stale_norm in list(self._ignored_files.keys()):
                if stale_norm not in disk_files:
                    self._ignored_files.pop(stale_norm, None)

        missing_in_db: Dict[str, Tuple[int, Optional[str], int]] = {
            norm_p: info for norm_p, info in db_watched.items() if norm_p not in disk_files
        }
        missing_by_hash: Dict[str, Tuple[str, int]] = {
            f_hash: (norm_p, img_id)
            for norm_p, (img_id, f_hash, _) in missing_in_db.items()
            if f_hash
        }

        relocated_missing_norms: Set[str] = set()
        mutated_ids: List[int] = []

        for norm_p, (orig_p, size, mtime_ns) in disk_files.items():
            db_entry = db_watched.get(norm_p)
            if db_entry is not None and db_entry[2] == 1:
                continue

            with self._state_lock:
                if norm_p in self._pending_queue:
                    continue
                ign = self._ignored_files.get(norm_p)
                if ign is not None and ign[0] == size and ign[1] == mtime_ns:
                    continue

                staged = self._staging_files.get(norm_p)
                if staged is None or staged[1] != size or staged[2] != mtime_ns:
                    self._staging_files[norm_p] = (orig_p, size, mtime_ns, now)
                    if stability_sec > 0:
                        continue
                elif (now - staged[3]) < stability_sec:
                    continue

                self._staging_files.pop(norm_p, None)

            if self._is_too_small_image(orig_p):
                logger.info(f"[AutoIngest] Ignoring small image (< {MIN_IMAGE_PX}px): {os.path.basename(orig_p)}")
                with self._state_lock:
                    self._ignored_files[norm_p] = (size, mtime_ns, "below_min_px")
                continue

            try:
                file_hash = OWLv2Pipeline.compute_file_hash(orig_p)
            except OSError:
                continue

            if file_hash in missing_by_hash:
                old_norm, old_img_id = missing_by_hash.pop(file_hash)
                if self._relocate_moved_image(old_img_id, orig_p):
                    relocated_missing_norms.add(old_norm)
                    mutated_ids.append(old_img_id)
                    with self._state_lock:
                        self._total_moved += 1
                    continue

            if file_hash in all_processed_hashes and db_entry is None:
                logger.info(f"[AutoIngest] Ignoring duplicate content image: {os.path.basename(orig_p)}")
                with self._state_lock:
                    self._ignored_files[norm_p] = (size, mtime_ns, "duplicate_hash")
                continue

            with self._state_lock:
                self._pending_queue[norm_p] = orig_p
            logger.info(f"[AutoIngest] Queued new image: {orig_p}")

        deleted_ids: List[int] = []
        if bool(del_cfg.get("delete_missing_from_db", True)) and missing_in_db:
            ids_to_delete = [
                img_id for norm_p, (img_id, _, _) in missing_in_db.items()
                if norm_p not in relocated_missing_norms
            ]
            if ids_to_delete:
                deleted_ids = self._delete_images_from_databases(
                    image_ids=ids_to_delete,
                    clean_face_vault=bool(del_cfg.get("clean_face_vault", True)),
                    clean_orphan_tags=bool(del_cfg.get("clean_orphan_unknown_tags", True)),
                )
                mutated_ids.extend(deleted_ids)
                with self._state_lock:
                    self._total_deleted += len(deleted_ids)

        self._last_scan_at = _utc_now_iso()
        return len(self._pending_queue), mutated_ids

    # -------------------------------------------------------------------------
    # RESOURCE-GATED BATCH INGESTION LOOP
    # -------------------------------------------------------------------------
    async def _try_process_pending_batch(self) -> bool:
        if self._manual_paused:
            self._last_resource_status = {"ok": False, "reason": "paused by user"}
            return False

        with self._state_lock:
            if not self._pending_queue:
                return False

        res_cfg = self._config.get("resources") or {}
        ingest_cfg = self._config.get("ingestion") or {}
        batch_size = max(1, int(self._config.get("batch_size", 15)))

        last_search_ts = self.last_search_ts_cb()
        sec_since_search = (time.monotonic() - last_search_ts) if last_search_ts > 0 else float("inf")

        host_ok, reason, snapshot = await asyncio.to_thread(
            self.resource_monitor.check_host_resources,
            res_cfg,
            self.is_search_busy_cb() or self.inference_lock.locked(),
            sec_since_search,
        )
        if not host_ok:
            self._last_resource_status = {"ok": False, "reason": reason, **snapshot}
            logger.info(f"[AutoIngest] Deferred ({len(self._pending_queue)} queued): {reason}")
            return False

        if self.inference_lock.locked():
            self._last_resource_status = {"ok": False, "reason": "inference lock busy", **snapshot}
            return False

        async with self.inference_lock:
            if self._manual_paused or self.is_search_busy_cb():
                return False

            if hasattr(self.orchestrator, "has_warm_cache") and self.orchestrator.has_warm_cache():
                await asyncio.to_thread(self.orchestrator.release_warm_cache)

            vram_ok, vram_reason, free_vram = await asyncio.to_thread(
                self.resource_monitor.check_vram,
                res_cfg,
                self.orchestrator.device,
            )
            snapshot["free_vram_mb"] = free_vram
            if not vram_ok:
                self._last_resource_status = {"ok": False, "reason": vram_reason, **snapshot}
                logger.info(f"[AutoIngest] Deferred ({len(self._pending_queue)} queued): {vram_reason}")
                return False

            self._last_resource_status = {"ok": True, "reason": "ready", **snapshot}

            batch_pairs: List[Tuple[str, str]] = []
            with self._state_lock:
                for norm_p, orig_p in list(self._pending_queue.items()):
                    if len(batch_pairs) >= batch_size:
                        break
                    if os.path.isfile(orig_p):
                        batch_pairs.append((norm_p, orig_p))
                    else:
                        self._pending_queue.pop(norm_p, None)

            if not batch_pairs:
                return False

            batch_paths = [orig_p for _, orig_p in batch_pairs]
            self._is_ingesting = True
            logger.info(
                f"[AutoIngest] Resources available (RAM={snapshot.get('free_ram_mb')}MB, "
                f"CPU={snapshot.get('cpu_percent')}%, VRAM={free_vram}MB). "
                f"Ingesting {len(batch_paths)} file(s)..."
            )
            try:
                await asyncio.to_thread(
                    self.orchestrator.ingest_files,
                    file_paths=batch_paths,
                    crop_dir=self.crop_dir,
                    annotation_dir=self.annotation_dir,
                    face_crop_dir=self.face_crop_dir,
                    confidence_threshold=float(ingest_cfg.get("confidence_threshold", 0.22)),
                    foreground_threshold=float(ingest_cfg.get("foreground_threshold", 0.15)),
                    visualize=bool(ingest_cfg.get("visualize", False)),
                    bbox_merge_threshold=float(ingest_cfg.get("bbox_merge_threshold", 0.25)),
                    bbox_merge_metric=str(ingest_cfg.get("bbox_merge_metric", "IOS")),
                    max_detections_per_image=int(ingest_cfg.get("max_detections_per_image", 12)),
                    max_universal_crops_per_image=int(ingest_cfg.get("max_universal_crops_per_image", 6)),
                    batch_size=len(batch_paths),
                    verbose=False,
                )

                with self._state_lock:
                    for norm_p, _ in batch_pairs:
                        self._pending_queue.pop(norm_p, None)
                    self._total_ingested += len(batch_paths)
                    self._last_error = None

                if self.on_db_mutated_cb:
                    await asyncio.to_thread(self.on_db_mutated_cb, [])
                return True

            except Exception as exc:
                self._last_error = str(exc)
                logger.error(f"[AutoIngest] Batch ingestion failed: {exc}")
                return False
            finally:
                self._is_ingesting = False

    async def _sleep_interruptible(self, timeout_sec: float) -> None:
        """Waits for stop_event, wake_event, or timeout without leaking background tasks."""
        stop_t = asyncio.create_task(self._stop_event.wait())
        wake_t = asyncio.create_task(self._wake_event.wait())
        try:
            done, pending = await asyncio.wait(
                {stop_t, wake_t},
                timeout=timeout_sec,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
        except asyncio.CancelledError:
            stop_t.cancel()
            wake_t.cancel()
            await asyncio.gather(stop_t, wake_t, return_exceptions=True)
            raise

    async def _run_loop(self) -> None:
        logger.info(f"[AutoIngest] Background watcher started (config={self.config_path}).")
        while not self._stop_event.is_set():
            try:
                pending_count, mutated_ids = await asyncio.to_thread(self._scan_and_reconcile_sync)

                if mutated_ids and self.on_db_mutated_cb:
                    await asyncio.to_thread(self.on_db_mutated_cb, mutated_ids)

                ran_batch = False
                if pending_count > 0 and self._config.get("enabled", True) and not self._manual_paused:
                    ran_batch = await self._try_process_pending_batch()

                if ran_batch and len(self._pending_queue) > 0:
                    wait_sec = 2.0
                elif pending_count > 0:
                    wait_sec = max(3.0, float((self._config.get("resources") or {}).get("retry_interval_sec", 15)))
                else:
                    wait_sec = max(2.0, float(self._config.get("scan_interval_sec", 10)))

            except asyncio.CancelledError:
                break
            except Exception as exc:
                self._last_error = str(exc)
                logger.error(f"[AutoIngest] Loop error: {exc}")
                wait_sec = 15.0

            self._wake_event.clear()
            await self._sleep_interruptible(wait_sec)

        logger.info("[AutoIngest] Background watcher stopped.")

    def start(self) -> None:
        if not self._acquire_instance_lock(): 
            logger.warning("[AutoIngest] Another instance is already running; skipping watcher start."); 
            return

        if self._task is None or self._task.done():
            self._stop_event.clear()
            self._task = asyncio.create_task(self._run_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        self._wake_event.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        self._release_instance_lock()

    def pause(self) -> None:
        self._manual_paused = True

    def resume(self) -> None:
        self._manual_paused = False
        self._wake_event.set()

    def trigger_scan_now(self) -> None:
        """Wakes the watcher immediately (e.g., via POST /api/auto-ingest/scan)."""
        self._wake_event.set()

    def get_status(self) -> Dict[str, Any]:
        self._reload_config_if_changed()
        folders = [
            {"path": p, "exists": exists}
            for p, exists in self._resolve_watched_folders()
        ]
        with self._state_lock:
            pending_list = list(self._pending_queue.values())
            staging_count = len(self._staging_files)
            ignored_count = len(self._ignored_files)
            totals = {
                "ingested": self._total_ingested,
                "moved": self._total_moved,
                "deleted": self._total_deleted,
            }

        return {
            "enabled": bool(self._config.get("enabled", True)),
            "paused": self._manual_paused,
            "running": bool(self._task is not None and not self._task.done()),
            "is_ingesting_now": self._is_ingesting,
            "config_path": str(self.config_path),
            "watched_folders": folders,
            "recursive": bool(self._config.get("recursive", False)),
            "staging_count": staging_count,
            "pending_count": len(pending_list),
            "pending_preview": pending_list[:20],
            "ignored_count": ignored_count,
            "last_scan_at": self._last_scan_at,
            "last_resource_status": self._last_resource_status,
            "totals": totals,
            "last_error": self._last_error,
        }
    
    def _acquire_instance_lock(self) -> bool:
        lock_path = Path(self.orchestrator.db_path).resolve().parent / ".auto_ingest.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(lock_path, "a+")
        try:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.seek(0)
            fh.truncate()
            fh.write(str(os.getpid()))
            fh.flush()
            self._instance_lock_fh = fh
            return True
        except OSError:
            fh.close()
            return False

    def _release_instance_lock(self) -> None:
        fh = getattr(self, "_instance_lock_fh", None)
        if fh is None:
            return
        try:
            if os.name == "nt":
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            fh.close()
            self._instance_lock_fh = None


# =============================================================================
# STANDALONE DAEMON RUNNER (python auto_ingest.py)
# =============================================================================
async def _run_standalone() -> None:
    from dotenv import dotenv_values
    from stage_orchestrator import ALICE_Orchestrator

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    project_root = Path(__file__).resolve().parent
    config = dotenv_values(project_root / ".env")

    db_dir = config.get("DB_DIR", "./databases")
    db_path = os.path.join(db_dir, "image_pipeline.db")
    face_db_path = os.path.join(db_dir, "face_vault.db")
    face_key = config.get("FACE_DB_KEY")
    hf_cache = config.get("HF_CUSTOM_CACHE", "./models")
    cat_path = config.get("CATEGORY_MAPPING_PATH") or str(project_root / "category_mappings.json")
    image_dir = config.get("IMAGES", "images")
    crop_dir = os.path.join(image_dir, "cropped")
    annotation_dir = os.path.join(image_dir, "annotations")
    face_crop_dir = os.path.join(crop_dir, "faces")

    with open(cat_path, "r", encoding="utf-8") as f:
        category_mapping = json.load(f)

    orchestrator = ALICE_Orchestrator(
        db_path=db_path,
        face_db_path=face_db_path,
        face_encryption_key=face_key,
        category_mapping=category_mapping,
        hf_cache_dir=hf_cache,
        face_crop_dir=face_crop_dir,
        mode="store",
        visualize=False,
    )

    service = AutoIngestService(
        orchestrator=orchestrator,
        project_root=project_root,
        crop_dir=crop_dir,
        annotation_dir=annotation_dir,
        face_crop_dir=face_crop_dir,
    )
    service.start()
    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, asyncio.CancelledError):
        await service.stop()


if __name__ == "__main__":
    try:
        asyncio.run(_run_standalone())
    except KeyboardInterrupt:
        sys.exit(0) 