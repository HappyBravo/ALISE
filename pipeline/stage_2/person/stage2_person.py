import os
import gc
import json
import sqlite3
import logging
from collections import defaultdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any

import cv2
import numpy as np
from PIL import Image
import onnxruntime as ort
from insightface.app import FaceAnalysis
from cryptography.fernet import Fernet

logging.basicConfig(level=logging.ERROR, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class PersonPipeline:
    """
    Stage 2 Pipeline: Detects, aligns, encrypts, and identifies human faces within person crops
    using InsightFace (RetinaFace + ArcFace).
    Features multi-pose gallery matching, batch DB commits, border-padded landmark alignment,
    and zero-write search mode.
    """

    def __init__(self,
                 main_db_path: Optional[str] = None,
                 face_db_path: str = "face_vault.db",
                 encryption_key: Optional[str] = None,
                 device: str = "auto",                 # 'auto', 'cpu', 'gpu', 'cuda'
                 model_pack: str = "buffalo_l",        # 'buffalo_l' (ResNet50 - best for side profiles) or 'buffalo_s'
                 similarity_threshold: float = 0.35,   # Cosine similarity threshold (0.35-0.42 ideal for cross-pose ArcFace)
                 det_score_threshold: float = 0.60,    # Minimum RetinaFace confidence to prevent false positives
                 faces_output_dir: Optional[str] = None,
                 insightface_cache_dir: Optional[str] = None,
                 read_only: bool = False               # True in Search Mode: zero writes to face_vault.db or main_db
                 ):
        self.pipeline_name = "stage2_person_pipeline"

        self.read_only = read_only
        self.main_db_path = None if read_only else main_db_path
        self.face_db_path = face_db_path
        self.model_pack = model_pack
        self.similarity_threshold = similarity_threshold
        self.det_score_threshold = det_score_threshold
        self.faces_output_dir = None if read_only else faces_output_dir

        # Initialize attributes early so __del__ never throws AttributeError if __init__ fails
        self.known_profiles: Dict[int, Tuple[str, np.ndarray]] = {}
        self.app = None

        # 1. HARDWARE AUTO-DETECTION (ONNX)
        available_providers = ort.get_available_providers()
        if device in ("auto", "gpu", "cuda"):
            if 'CUDAExecutionProvider' in available_providers:
                self.device_mode = "gpu"
                providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
                logger.info(f"ONNX CUDA detected! Initializing InsightFace ({model_pack}) on GPU.")
            else:
                self.device_mode = "cpu"
                providers = ['CPUExecutionProvider']
                if device in ("gpu", "cuda"):
                    logger.warning("GPU requested, but 'CUDAExecutionProvider' is unavailable. Falling back to CPU.")
                else:
                    logger.info(f"Using ONNX CPUExecutionProvider for InsightFace ({model_pack}).")
        else:
            self.device_mode = "cpu"
            providers = ['CPUExecutionProvider']
            logger.info(f"Manual override: Using CPU for InsightFace ({model_pack}) to preserve VRAM.")

        kwargs: Dict[str, Any] = {
            'name': self.model_pack,
            'providers': providers,
            'allowed_modules': ['detection', 'recognition']
        }
        if insightface_cache_dir:
            os.makedirs(insightface_cache_dir, exist_ok=True)
            kwargs['root'] = insightface_cache_dir

        self.app = FaceAnalysis(**kwargs)
        self.app.prepare(
            ctx_id=0 if self.device_mode == "gpu" else -1,
            det_thresh=self.det_score_threshold,
            det_size=(640, 640)
        )

        # 2. BIOMETRIC ENCRYPTION SETUP
        if not encryption_key:
            if self.read_only:
                raise ValueError("encryption_key is required in read_only search mode to decrypt face_vault.db.")
            generated_key = Fernet.generate_key().decode('utf-8')
            logger.warning(
                f"No FACE_DB_KEY provided! Generated temporary key: {generated_key} "
                f"-> Save this in your .env file as FACE_DB_KEY to persist access!"
            )
            encryption_key = generated_key

        self.cipher = Fernet(encryption_key.strip().encode('utf-8'))

        # 3. VAULT INITIALIZATION
        if self.read_only:
            if self.face_db_path and os.path.exists(self.face_db_path):
                self.load_profiles_from_vault()
            else:
                logger.warning(f"Read-only search mode: face vault not found at '{self.face_db_path}'.")
        else:
            self._init_face_vault()
            self.load_profiles_from_vault()

        if self.faces_output_dir:
            os.makedirs(self.faces_output_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # SECURE FACE VAULT MANAGEMENT
    # -------------------------------------------------------------------------
    def _connect_vault(self, read_only: bool = False) -> sqlite3.Connection:
        """Opens SQLite connection to face_vault.db (strictly read-only URI when requested)."""
        if read_only:
            ro_uri = f"{Path(self.face_db_path).resolve().as_uri()}?mode=ro"
            return sqlite3.connect(ro_uri, uri=True, timeout=30.0)
        conn = sqlite3.connect(self.face_db_path, timeout=30.0)
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    def _init_face_vault(self) -> None:
        """Creates the isolated biometric database if it does not exist."""
        os.makedirs(os.path.dirname(os.path.abspath(self.face_db_path)), exist_ok=True)

        with self._connect_vault(read_only=False) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA journal_mode = WAL;")

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS face_identities (
                    identity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    identity_name TEXT NOT NULL UNIQUE,
                    encrypted_encoding BLOB NOT NULL,
                    is_human_verified BOOLEAN DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS face_sightings (
                    sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detection_id INTEGER NOT NULL,
                    identity_id INTEGER NOT NULL,
                    face_bbox TEXT NOT NULL,
                    distance REAL NOT NULL,
                    encrypted_encoding BLOB NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (identity_id) REFERENCES face_identities (identity_id) ON DELETE CASCADE
                );
            """)

            cursor.execute("""
                CREATE TRIGGER IF NOT EXISTS trg_update_face_identities
                AFTER UPDATE ON face_identities
                FOR EACH ROW
                BEGIN
                    UPDATE face_identities SET updated_at = CURRENT_TIMESTAMP WHERE rowid = NEW.rowid;
                END;
            """)

    @staticmethod
    def _l2_normalize(vec: np.ndarray) -> np.ndarray:
        """Guarantees unit L2 norm so dot product equals exact Cosine Similarity."""
        vec = vec.astype(np.float32).flatten()
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-12 else vec

    def _encrypt_vector(self, encoding: np.ndarray) -> bytes:
        """Encrypts a normalized 512D float32 numpy array."""
        norm_vec = self._l2_normalize(encoding)
        return self.cipher.encrypt(norm_vec.tobytes())

    def _decrypt_vector(self, encrypted_blob: bytes) -> np.ndarray:
        """Decrypts and validates a 512D float32 numpy array."""
        decrypted_bytes = self.cipher.decrypt(encrypted_blob)
        vec = np.frombuffer(decrypted_bytes, dtype=np.float32)
        if vec.shape != (512,):
            raise ValueError(
                f"Corrupted or legacy vector dimension {vec.shape} (expected (512,)). "
                f"Delete old dlib face_vault.db and re-run."
            )
        return self._l2_normalize(vec)

    def load_profiles_from_vault(self) -> None:
        """
        Loads known identities AND all historical sighting vectors in two flat queries
        (eliminating N+1 query overhead).
        """
        self.known_profiles.clear()
        if not self.face_db_path or not os.path.exists(self.face_db_path):
            return

        with self._connect_vault(read_only=self.read_only) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT identity_id, identity_name, encrypted_encoding FROM face_identities")
            identity_rows = cursor.fetchall()

            sightings_by_id: Dict[int, List[bytes]] = defaultdict(list)
            cursor.execute("SELECT identity_id, encrypted_encoding FROM face_sightings")
            for ident_id, s_blob in cursor.fetchall():
                sightings_by_id[ident_id].append(s_blob)

            for identity_id, name, enc_blob in identity_rows:
                try:
                    vectors = [self._decrypt_vector(enc_blob)]
                    for sighting_blob in sightings_by_id.get(identity_id, []):
                        try:
                            vectors.append(self._decrypt_vector(sighting_blob))
                        except Exception:
                            pass
                    self.known_profiles[identity_id] = (name, np.vstack(vectors))
                except Exception as e:
                    logger.error(f"Failed to load identity_id {identity_id} ({name}): {e}")

        logger.info(f"Loaded {len(self.known_profiles)} identities into multi-pose memory cache.")

    def _register_new_identity(self, cursor: sqlite3.Cursor, encoding: np.ndarray) -> Tuple[int, str]:
        norm_encoding = self._l2_normalize(encoding)
        encrypted_blob = self._encrypt_vector(norm_encoding)
        temp_name = f"temp_{os.urandom(4).hex()}"

        cursor.execute(
            "INSERT INTO face_identities (identity_name, encrypted_encoding) VALUES (?, ?)",
            (temp_name, encrypted_blob)
        )
        new_id = cursor.lastrowid
        final_name = f"unknown_face_{new_id}"

        cursor.execute(
            "UPDATE face_identities SET identity_name = ? WHERE identity_id = ?",
            (final_name, new_id)
        )
        self.known_profiles[new_id] = (final_name, norm_encoding.reshape(1, 512))
        logger.info(f"Registered new face identity: '{final_name}' (ID: {new_id})")
        return new_id, final_name

    # -------------------------------------------------------------------------
    # SHARED FACE DETECTION & MATCHING HELPERS
    # -------------------------------------------------------------------------
    def _extract_faces(self, person_crop_pil: Image.Image) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Applies 15% border padding, detects faces with RetinaFace, filters tiny false positives,
        and returns (rgb_orig, valid_faces).
        """
        if self.app is None:
            raise RuntimeError("InsightFace app is not loaded.")

        rgb_orig = np.array(person_crop_pil if person_crop_pil.mode == "RGB" else person_crop_pil.convert("RGB"))
        orig_h, orig_w = rgb_orig.shape[:2]
        bgr_orig = cv2.cvtColor(rgb_orig, cv2.COLOR_RGB2BGR)

        pad_y = max(32, int(orig_h * 0.15))
        pad_x = max(32, int(orig_w * 0.15))
        bgr_padded = cv2.copyMakeBorder(
            bgr_orig, pad_y, pad_y, pad_x, pad_x,
            borderType=cv2.BORDER_CONSTANT, value=[0, 0, 0]
        )

        raw_faces = self.app.get(bgr_padded)
        valid_faces: List[Dict[str, Any]] = []

        for face in raw_faces:
            bbox_w = face.bbox[2] - face.bbox[0]
            bbox_h = face.bbox[3] - face.bbox[1]
            if bbox_w < 40 or bbox_h < 40:
                continue

            raw_emb = getattr(face, 'normed_embedding', None)
            if raw_emb is None:
                raw_emb = face.embedding
            target_encoding = self._l2_normalize(raw_emb)

            padded_bbox = face.bbox.astype(int)
            left = int(np.clip(padded_bbox[0] - pad_x, 0, orig_w))
            top = int(np.clip(padded_bbox[1] - pad_y, 0, orig_h))
            right = int(np.clip(padded_bbox[2] - pad_x, 0, orig_w))
            bottom = int(np.clip(padded_bbox[3] - pad_y, 0, orig_h))

            valid_faces.append({
                "bbox": [left, top, right, bottom],
                "embedding": target_encoding
            })

        return rgb_orig, valid_faces

    def _match_against_gallery(self,
                               target_encoding: np.ndarray,
                               threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Computes max multi-pose cosine similarity against every identity in memory.
        Returns all identities meeting threshold, sorted descending by similarity.
        """
        thresh = self.similarity_threshold if threshold is None else threshold
        matches: List[Dict[str, Any]] = []

        for identity_id, (name, gallery_matrix) in self.known_profiles.items():
            max_pose_sim = float(np.max(np.dot(gallery_matrix, target_encoding)))
            if max_pose_sim >= thresh:
                matches.append({
                    "identity_id": identity_id,
                    "identity": name,
                    "similarity": round(float(np.clip(max_pose_sim, 0.0, 1.0)), 4)
                })

        matches.sort(key=lambda x: x["similarity"], reverse=True)
        return matches

    # -------------------------------------------------------------------------
    # SEARCH MODE (ZERO-WRITE, RETURNS SCORED IDENTITIES)
    # -------------------------------------------------------------------------
    def search_crop(self,
                    person_crop_pil: Image.Image,
                    similarity_threshold: Optional[float] = None,
                    top_k_identities: int = 3) -> List[Dict[str, Any]]:
        """Read-only face matching for Search Mode (zero writes)."""
        _, valid_faces = self._extract_faces(person_crop_pil)
        if not valid_faces:
            return []

        results: List[Dict[str, Any]] = []
        for face in valid_faces:
            candidates = self._match_against_gallery(
                face["embedding"],
                threshold=similarity_threshold
            )[:top_k_identities]

            best = candidates[0] if candidates else None
            results.append({
                "face_bbox": face["bbox"],
                "matched_identity": best["identity"] if best else None,
                "similarity": best["similarity"] if best else 0.0,
                "candidates": candidates
            })

        return results

    # -------------------------------------------------------------------------
    # STORE / INGEST MODE (BATCH + SINGLE-CROP)
    # -------------------------------------------------------------------------
    def _process_single_within_cursor(self,
                                      detection_id: int,
                                      person_crop_pil: Image.Image,
                                      vault_cursor: sqlite3.Cursor,
                                      save_debug_faces: bool = False
                                      ) -> Tuple[List[str], List[Tuple[str, str, float]]]:
        """Processes one crop using an already-open vault cursor."""
        rgb_orig, valid_faces = self._extract_faces(person_crop_pil)
        if not valid_faces:
            return ["face_hidden"], [("face_hidden", "face_status", 1.0)]

        assigned_names: List[str] = []
        main_db_payload: List[Tuple[str, str, float]] = []

        for face_idx, face in enumerate(valid_faces):
            target_encoding = face["embedding"]
            bbox = face["bbox"]
            left, top, right, bottom = bbox

            matches = self._match_against_gallery(target_encoding)

            if matches:
                matched_id = matches[0]["identity_id"]
                assigned_name = matches[0]["identity"]
                best_similarity = matches[0]["similarity"]
                curr_name, curr_matrix = self.known_profiles[matched_id]
                self.known_profiles[matched_id] = (
                    curr_name,
                    np.vstack([curr_matrix, target_encoding.reshape(1, 512)])
                )
            else:
                matched_id, assigned_name = self._register_new_identity(vault_cursor, target_encoding)
                best_similarity = 1.0

            cosine_distance = round(float(max(0.0, 1.0 - best_similarity)), 4)

            vault_cursor.execute(
                """
                INSERT INTO face_sightings
                (detection_id, identity_id, face_bbox, distance, encrypted_encoding)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    detection_id,
                    matched_id,
                    json.dumps(bbox),
                    cosine_distance,
                    self._encrypt_vector(target_encoding)
                )
            )

            confidence = round(float(np.clip(best_similarity, 0.0, 1.0)), 4)
            assigned_names.append(assigned_name)
            main_db_payload.append((assigned_name, "person_identity", confidence))

            if save_debug_faces and self.faces_output_dir and right > left and bottom > top:
                face_crop_rgb = rgb_orig[top:bottom, left:right]
                debug_filename = f"det_{detection_id}_face{face_idx}_{assigned_name}_sim{confidence:.2f}.png"
                debug_path = os.path.join(self.faces_output_dir, debug_filename)
                Image.fromarray(face_crop_rgb).save(debug_path, compress_level=1)

        return assigned_names, main_db_payload

    def process_batch(self,
                      items: List[Tuple[int, Image.Image]],
                      save_debug_faces: bool = False
                      ) -> Dict[int, List[str]]:
        """
        Processes a batch of (detection_id, person_crop_pil) tuples using a single
        face_vault.db transaction and a single image_pipeline.db transaction.
        """
        if not items:
            return {}

        if self.read_only:
            return {
                det_id: self.process_image(det_id, pil_img, save_debug_faces=False)
                for det_id, pil_img in items
            }

        results_map: Dict[int, List[str]] = {}
        all_main_db_entries: List[Tuple[int, List[Tuple[str, str, float]]]] = []

        with self._connect_vault(read_only=False) as vault_conn:
            vault_cursor = vault_conn.cursor()
            vault_cursor.execute("PRAGMA foreign_keys = ON;")

            for det_id, crop_pil in items:
                names, payload = self._process_single_within_cursor(
                    detection_id=det_id,
                    person_crop_pil=crop_pil,
                    vault_cursor=vault_cursor,
                    save_debug_faces=save_debug_faces
                )
                results_map[det_id] = names
                if payload:
                    all_main_db_entries.append((det_id, payload))

        if self.main_db_path and all_main_db_entries:
            self._update_main_database_batch(all_main_db_entries)

        return results_map

    def process_image(self,
                      detection_id: int,
                      person_crop_pil: Image.Image,
                      save_debug_faces: bool = False
                      ) -> List[str]:
        """Single-crop processing (backwards-compatible)."""
        if self.read_only:
            search_hits = self.search_crop(person_crop_pil, top_k_identities=1)
            if not search_hits:
                return ["face_hidden"]
            matched_names = [h["matched_identity"] for h in search_hits if h["matched_identity"]]
            return matched_names if matched_names else ["unknown_face"]

        return self.process_batch(
            [(detection_id, person_crop_pil)],
            save_debug_faces=save_debug_faces
        ).get(detection_id, ["face_hidden"])

    # -------------------------------------------------------------------------
    # MAIN DB & HITL IDENTITY MANAGEMENT
    # -------------------------------------------------------------------------
    def _get_or_create_tag(self, cursor: sqlite3.Cursor, tag_name: str, tag_type: str,
                           cache: Optional[Dict[str, int]] = None) -> int:
        if cache is not None and tag_name in cache:
            return cache[tag_name]
        cursor.execute("INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)", (tag_name, tag_type))
        cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (tag_name,))
        row = cursor.fetchone()
        if not row:
            raise RuntimeError(f"Failed to retrieve tag_id for '{tag_name}'")
        if cache is not None:
            cache[tag_name] = row[0]
        return row[0]

    def _update_main_database_batch(self,
                                    batch_entries: List[Tuple[int, List[Tuple[str, str, float]]]]) -> None:
        if self.read_only or not self.main_db_path or not os.path.exists(self.main_db_path):
            return

        with sqlite3.connect(self.main_db_path, timeout=30.0) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.execute("PRAGMA synchronous = NORMAL;")
            tag_cache: Dict[str, int] = {}
            mappings = []
            for detection_id, matched_results in batch_entries:
                for t_name, t_type, conf in matched_results:
                    tag_id = self._get_or_create_tag(cursor, t_name, t_type, cache=tag_cache)
                    mappings.append((detection_id, tag_id, self.pipeline_name, conf))

            if mappings:
                cursor.executemany(
                    """
                    INSERT OR REPLACE INTO detection_tag_mapping
                    (detection_id, tag_id, pipeline_src, confidence)
                    VALUES (?, ?, ?, ?)
                    """,
                    mappings
                )

    def _update_main_database(self, detection_id: int, matched_results: List[Tuple[str, str, float]]) -> None:
        self._update_main_database_batch([(detection_id, matched_results)])

    def rename_identity(self, old_name: str, new_name: str) -> None:
        """
        Renames an identity across face_vault.db and image_pipeline.db.
        If new_name already exists, safely merges old_name's sightings into new_name.
        """
        if self.read_only:
            raise RuntimeError("Cannot rename identities when PersonPipeline is initialized in read_only mode.")

        old_name = old_name.strip()
        new_name = new_name.strip()
        if not old_name or not new_name:
            raise ValueError("Both old_name and new_name must be non-empty.")

        with self._connect_vault(read_only=False) as vault_conn:
            v_cursor = vault_conn.cursor()
            v_cursor.execute("PRAGMA foreign_keys = ON;")

            v_cursor.execute("SELECT identity_id FROM face_identities WHERE identity_name = ?", (old_name,))
            old_row = v_cursor.fetchone()
            if not old_row:
                raise ValueError(f"Identity '{old_name}' not found in face vault.")
            old_id = old_row[0]

            v_cursor.execute("SELECT identity_id FROM face_identities WHERE identity_name = ?", (new_name,))
            existing_target = v_cursor.fetchone()

            if existing_target and existing_target[0] != old_id:
                target_id = existing_target[0]
                v_cursor.execute(
                    "UPDATE face_sightings SET identity_id = ? WHERE identity_id = ?",
                    (target_id, old_id)
                )
                v_cursor.execute(
                    "UPDATE face_identities SET is_human_verified = 1 WHERE identity_id = ?",
                    (target_id,)
                )
                v_cursor.execute("DELETE FROM face_identities WHERE identity_id = ?", (old_id,))
            else:
                v_cursor.execute(
                    "UPDATE face_identities SET identity_name = ?, is_human_verified = 1 WHERE identity_id = ?",
                    (new_name, old_id)
                )

        self.load_profiles_from_vault()

        if self.main_db_path and os.path.exists(self.main_db_path):
            with sqlite3.connect(self.main_db_path, timeout=30.0) as main_conn:
                m_cursor = main_conn.cursor()
                m_cursor.execute("PRAGMA foreign_keys = ON;")
                new_tag_id = self._get_or_create_tag(m_cursor, new_name, "person_identity")

                m_cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (old_name,))
                row = m_cursor.fetchone()
                if row and row[0] != new_tag_id:
                    m_cursor.execute(
                        "UPDATE OR REPLACE detection_tag_mapping SET tag_id = ?, is_human_verified = 1 WHERE tag_id = ?",
                        (new_tag_id, row[0])
                    )
                    m_cursor.execute("DELETE FROM tags WHERE tag_id = ?", (row[0],))

        logger.info(f"HITL Update Complete: '{old_name}' -> '{new_name}'")

    def release_resources(self) -> None:
        if hasattr(self, 'known_profiles') and self.known_profiles is not None:
            self.known_profiles.clear()
        if hasattr(self, 'app') and self.app is not None:
            del self.app
            self.app = None
        gc.collect()

    def release_vram(self) -> None:
        """Alias for orchestrator interface consistency."""
        self.release_resources()

    def __del__(self):
        self.release_resources()

# EXAMPLE USAGE
if __name__ == "__main__":
    
    # Generate a persistent key once for your .env file:
    # python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
      
    config = dotenv_values(".env")
    
    face_key = config.get("FACE_DB_KEY")
    
    db_dir = config.get('DB_DIR', 'databases')
    main_db = os.path.join(db_dir, "image_pipeline.db")
    face_vault_db = os.path.join(db_dir, "face_vault.db")

    project_models_dir = config.get('HF_CUSTOM_CACHE')

    image_dir = config.get('IMAGES', '.')
    faces_crop_dir = os.path.join(image_dir, "cropped", "faces")

    pipeline = PersonPipeline(
        main_db_path=main_db,
        face_db_path=face_vault_db,
        encryption_key=face_key,
        similarity_threshold=0.3,
        faces_output_dir=faces_crop_dir,  # Pass the debug directory here
        insightface_cache_dir=project_models_dir,
        device='cpu'
    )
    sample_image = "sample7_crop_0_person_con_0.21.png"
    # sample_image = "sample23_crop_1_person_con_0.33.png"
    sample_image = "sample23_crop_1_person_con_0.34_2.png"
    sample_image = "sample23_crop_1_person_con_0.34.png"

    sample_crop_path = os.path.join(image_dir, "cropped", sample_image)

    if os.path.exists(sample_crop_path):
        crop_img = Image.open(sample_crop_path)
        # Turn the flag to True for testing
        names = pipeline.process_crop(
            detection_id=1, 
            person_crop_pil=crop_img,
            save_debug_faces=True
        )
        print(f"Detected & Assigned: {names}")
    else:
        print(f"Sample crop not found at {sample_crop_path}")


# if __name__ == "__main__":
#     from dotenv import dotenv_values

#     config = dotenv_values(".env")
#     face_key = config.get("FACE_DB_KEY")
#     db_dir = config.get('DB_DIR', 'databases')
#     main_db = os.path.join(db_dir, "image_pipeline.db")
#     face_vault_db = os.path.join(db_dir, "face_vault.db")
#     project_models_dir = config.get('HF_CUSTOM_CACHE')
#     image_dir = config.get('IMAGES', '.')
#     faces_crop_dir = os.path.join(image_dir, "cropped", "faces")

#     pipeline = PersonPipeline(
#         main_db_path=main_db,
#         face_db_path=face_vault_db,
#         encryption_key=face_key,
#         similarity_threshold=0.35,
#         faces_output_dir=faces_crop_dir,
#         insightface_cache_dir=project_models_dir,
#         device='auto'
#     )
#     sample_image = "sample23_crop_1_person_con_0.34.png"
#     sample_crop_path = os.path.join(image_dir, "cropped", sample_image)

#     if os.path.exists(sample_crop_path):
#         crop_img = Image.open(sample_crop_path)
#         names = pipeline.process_image(
#             detection_id=1,
#             person_crop_pil=crop_img,
#             save_debug_faces=True
#         )
#         print(f"Detected & Assigned: {names}")
#     else:
#         print(f"Sample crop not found at {sample_crop_path}")
