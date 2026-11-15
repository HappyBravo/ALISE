import os
import gc
import json
import sqlite3
import logging
from typing import List, Tuple, Optional, Dict

import numpy as np
from PIL import Image
import face_recognition
from dotenv import dotenv_values
from cryptography.fernet import Fernet

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class PersonPipeline:
    """
    Stage 2 Pipeline: Detects, encrypts, and identifies human faces within person crops.
    Maintains a separate encrypted biometric vault (face_vault.db) and syncs 
    identity tags to the main ALICE database (image_pipeline.db).
    """

    def __init__(self,
                main_db_path: Optional[str] = None,
                face_db_path: str = "face_vault.db",
                encryption_key: Optional[str] = None,
                detection_model: str = "auto",  # 'hog' (fast CPU) or 'cnn' (accurate GPU)
                distance_threshold: float = 0.48,
                faces_output_dir: Optional[str] = None  # Added for debug face saving
            ):
        self.main_db_path = main_db_path
        self.face_db_path = face_db_path
        self.detection_model = detection_model
        self.distance_threshold = distance_threshold
        self.faces_output_dir = faces_output_dir
        
        if detection_model == "auto":
            # Check if dlib was compiled with CUDA and if PyTorch sees the GPU
            if getattr(dlib, "DLIB_USE_CUDA", False) and torch.cuda.is_available():
                self.detection_model = "cnn"
                logger.info("GPU (CUDA) detected! Using high-accuracy 'cnn' model for faces.")
            else:
                self.detection_model = "hog"
                logger.warning("No CUDA GPU available for dlib. Falling back to fast 'hog' CPU model.")
        else:
            # Allow manual override (e.g., forcing 'hog' even if GPU is present)
            self.detection_model = detection_model
            logger.info(f"Manual override: using '{self.detection_model}' face model.")

        # 1. Initialize Biometric Encryption (AES-128-CBC + HMAC-SHA256)
        if not encryption_key:
            generated_key = Fernet.generate_key().decode('utf-8')
            logger.warning(
                f"No FACE_DB_KEY provided! Generated temporary key: {generated_key} "
                f"-> Save this in your .env file as FACE_DB_KEY to persist access!"
            )
            encryption_key = generated_key
            
        self.cipher = Fernet(encryption_key.encode('utf-8'))

        # 2. In-memory cache for fast vector distance math: {identity_id: (identity_name, np.ndarray)}
        self.known_profiles: Dict[int, Tuple[str, np.ndarray]] = {}

        # 3. Initialize Vault DB and load existing profiles
        self._init_face_vault()
        self.load_profiles_from_vault()

        # Ensure debug directory exists if provided
        if self.faces_output_dir:
            os.makedirs(self.faces_output_dir, exist_ok=True)

    # 1. SECURE FACE VAULT MANAGEMENT
    def _init_face_vault(self) -> None:
        """Creates the isolated biometric database if it does not exist."""
        os.makedirs(os.path.dirname(os.path.abspath(self.face_db_path)), exist_ok=True)
        
        with sqlite3.connect(self.face_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")

            # Master table of unique individuals
            cursor.execute("""
                            CREATE TABLE IF NOT EXISTS face_identities (
                                identity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                                identity_name TEXT NOT NULL UNIQUE,
                                encrypted_encoding BLOB NOT NULL,
                                is_human_verified BOOLEAN DEFAULT 0,
                                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                            );
                            """
                        )

            # Sightings table linking ALICE detection_id to specific faces in the crop
            cursor.execute("""
                            CREATE TABLE IF NOT EXISTS face_sightings (
                                sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                                detection_id INTEGER NOT NULL,
                                identity_id INTEGER NOT NULL,
                                face_bbox TEXT NOT NULL, -- '[top, right, bottom, left]' relative to crop
                                distance REAL NOT NULL,
                                encrypted_encoding BLOB NOT NULL,
                                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                                FOREIGN KEY (identity_id) REFERENCES face_identities (identity_id) ON DELETE CASCADE
                            );
                            """
                        )

            cursor.execute("""
                            CREATE TRIGGER IF NOT EXISTS trg_update_face_identities
                            AFTER UPDATE ON face_identities
                            FOR EACH ROW
                            BEGIN
                                UPDATE face_identities SET updated_at = CURRENT_TIMESTAMP WHERE rowid = NEW.rowid;
                            END;
                            """
                        )

    def _encrypt_vector(self, encoding: np.ndarray) -> bytes:
        """Encrypts a 128D float64 numpy array into ciphertext bytes."""
        raw_bytes = encoding.astype(np.float64).tobytes()
        return self.cipher.encrypt(raw_bytes)

    def _decrypt_vector(self, encrypted_blob: bytes) -> np.ndarray:
        """Decrypts ciphertext bytes back into a 128D float64 numpy array."""
        decrypted_bytes = self.cipher.decrypt(encrypted_blob)
        return np.frombuffer(decrypted_bytes, dtype=np.float64)

    def load_profiles_from_vault(self) -> None:
        """Loads and decrypts known face encodings into memory for fast matching."""
        self.known_profiles.clear()
        with sqlite3.connect(self.face_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT identity_id, identity_name, encrypted_encoding FROM face_identities")
            rows = cursor.fetchall()

            for identity_id, name, enc_blob in rows:
                try:
                    vector = self._decrypt_vector(enc_blob)
                    self.known_profiles[identity_id] = (name, vector)
                except Exception as e:
                    logger.error(f"Failed to decrypt identity_id {identity_id} ({name}): {e}")

        logger.info(f"Loaded {len(self.known_profiles)} known face profiles from secure vault.")

    def _register_new_identity(self, cursor: sqlite3.Cursor, encoding: np.ndarray) -> Tuple[int, str]:
        """
        Creates a new 'unknown_face_{id}' entry in the vault using AUTOINCREMENT 
        to guarantee zero naming collisions.
        """
        encrypted_blob = self._encrypt_vector(encoding)
        
        # Insert with a temporary unique placeholder to get the AUTOINCREMENT identity_id
        temp_name = f"temp_{os.urandom(4).hex()}"
        cursor.execute(
            "INSERT INTO face_identities (identity_name, encrypted_encoding) VALUES (?, ?)",
            (temp_name, encrypted_blob)
        )
        new_id = cursor.lastrowid
        final_name = f"unknown_face_{new_id}"

        # Update with the canonical unknown_face_{number} name
        cursor.execute(
            "UPDATE face_identities SET identity_name = ? WHERE identity_id = ?",
            (final_name, new_id)
        )

        # Update in-memory cache immediately so subsequent faces in the same batch match it
        self.known_profiles[new_id] = (final_name, encoding)
        logger.info(f"Registered new face identity: '{final_name}' (ID: {new_id})")
        return new_id, final_name

    # 2. CORE STAGE 2 PROCESSING
    def process_crop(self, detection_id: int, 
                     person_crop_pil: Image.Image,
                     save_debug_faces: bool = False  # Flag for testing
                     ) -> List[str]:
        """
        Scans a cropped person image for all visible faces, matches or registers 
        them in the secure face vault, and updates the main ALICE database.
        """
        rgb_image = np.array(person_crop_pil.convert("RGB"))

        # Detect all faces inside the person crop
        boxes = face_recognition.face_locations(rgb_image, model=self.detection_model)
        encodings = face_recognition.face_encodings(rgb_image, boxes)

        # Case 1: No face detected (e.g., person facing away or occluded)
        if not encodings:
            if self.main_db_path:
                self._update_main_database(
                    detection_id=detection_id,
                    matched_results=[("face_hidden", "face_status", 1.0)]
                )
            logger.info(f"Detection {detection_id}: No visible face detected ('face_hidden').")
            return ["face_hidden"]

        # Case 2: Process EACH face detected inside the crop
        assigned_names: List[str] = []
        main_db_Payload: List[Tuple[str, str, float]] = []

        with sqlite3.connect(self.face_db_path) as vault_conn:
            vault_cursor = vault_conn.cursor()
            vault_cursor.execute("PRAGMA foreign_keys = ON;")

            # Use enumerate to keep track of face index if multiple faces exist in one crop
            for face_idx, (bbox, target_encoding) in enumerate(zip(boxes, encodings)):
                matched_id = None
                assigned_name = None
                best_distance = 1.0

                if self.known_profiles:
                    known_ids = list(self.known_profiles.keys())
                    known_names = [self.known_profiles[k][0] for k in known_ids]
                    known_vecs = [self.known_profiles[k][1] for k in known_ids]

                    distances = face_recognition.face_distance(known_vecs, target_encoding)
                    best_idx = int(np.argmin(distances))
                    best_distance = float(distances[best_idx])

                    if best_distance < self.distance_threshold:
                        matched_id = known_ids[best_idx]
                        assigned_name = known_names[best_idx]

                # Incremental Learning: Register new unknown_face_{number} if no match
                if matched_id is None:
                    matched_id, assigned_name = self._register_new_identity(vault_cursor, target_encoding)
                    best_distance = 0.0  # Distance to itself is 0.0

                # Log this specific sighting in the secure vault
                vault_cursor.execute(
                    """
                    INSERT INTO face_sightings 
                    (detection_id, identity_id, face_bbox, distance, encrypted_encoding)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        detection_id,
                        matched_id,
                        json.dumps(list(bbox)),
                        best_distance,
                        self._encrypt_vector(target_encoding)
                    )
                )

                # Convert Euclidean distance to a [0.0, 1.0] confidence score for main DB
                confidence = round(max(0.0, 1.0 - best_distance), 4)
                assigned_names.append(assigned_name)
                main_db_Payload.append((assigned_name, "person_identity", confidence))

                # --- DEBUGGING: SAVE THE FACE CROP ---
                if save_debug_faces and self.faces_output_dir:
                    # face_recognition bbox format is (top, right, bottom, left)
                    top, right, bottom, left = bbox
                    
                    # Slice the numpy array and convert back to PIL
                    face_array = rgb_image[top:bottom, left:right]
                    face_pil = Image.fromarray(face_array)
                    
                    # Save with a highly descriptive filename
                    debug_filename = f"det_{detection_id}_face{face_idx}_{assigned_name}.png"
                    debug_path = os.path.join(self.faces_output_dir, debug_filename)
                    face_pil.save(debug_path)
                    logger.info(f"Saved debug face crop to: {debug_path}")

        # Sync non-biometric identity tags to the main ALICE database
        if self.main_db_path and main_db_Payload:
            self._update_main_database(detection_id, main_db_Payload)

        logger.info(f"Detection {detection_id} processed. Identified faces: {assigned_names}")
        return assigned_names

    # 3. MAIN ALICE DATABASE SYNCHRONIZATION
    def _get_or_create_tag(self, cursor: sqlite3.Cursor, tag_name: str, tag_type: str) -> int:
        """Inserts a tag into image_pipeline.db if missing and returns its tag_id."""
        cursor.execute(
            "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
            (tag_name, tag_type)
        )
        cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (tag_name,))
        result = cursor.fetchone()
        if not result:
            raise RuntimeError(f"Failed to retrieve tag_id for '{tag_name}'")
        return result[0]

    def _update_main_database(
        self,
        detection_id: int,
        matched_results: List[Tuple[str, str, float]]
    ) -> None:
        """
        Saves the assigned person names into image_pipeline.db in a single transaction.
        No biometric vectors are written here.
        """
        with sqlite3.connect(self.main_db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")

            mappings_to_insert = []
            for tag_name, tag_type, confidence in matched_results:
                tag_id = self._get_or_create_tag(cursor, tag_name, tag_type)
                mappings_to_insert.append(
                    (detection_id, tag_id, "stage2_face_recognition", confidence)
                )

            if mappings_to_insert:
                cursor.executemany(
                    """
                    INSERT OR REPLACE INTO detection_tag_mapping 
                    (detection_id, tag_id, pipeline_src, confidence) 
                    VALUES (?, ?, ?, ?)
                    """,
                    mappings_to_insert
                )

    # 4. HUMAN-IN-THE-LOOP (HITL) RENAMING
    def rename_identity(self, old_name: str, new_name: str) -> None:
        """
        HITL Utility: Renames an 'unknown_face_{id}' to a real name across both 
        the secure face vault and the main ALICE database, marking it human-verified.
        """
        # 1. Update Secure Face Vault
        with sqlite3.connect(self.face_db_path) as vault_conn:
            v_cursor = vault_conn.cursor()
            v_cursor.execute(
                """
                UPDATE face_identities 
                SET identity_name = ?, is_human_verified = 1 
                WHERE identity_name = ?
                """,
                (new_name, old_name)
            )
            if v_cursor.rowcount == 0:
                raise ValueError(f"Identity '{old_name}' not found in face vault.")

        # Refresh memory cache
        self.load_profiles_from_vault()

        # 2. Update Main ALICE Database
        if self.main_db_path and os.path.exists(self.main_db_path):
            with sqlite3.connect(self.main_db_path) as main_conn:
                m_cursor = main_conn.cursor()
                m_cursor.execute("PRAGMA foreign_keys = ON;")

                # Ensure the target real name exists in tags
                new_tag_id = self._get_or_create_tag(m_cursor, new_name, "person_identity")

                # Find the old unknown_face tag_id
                m_cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (old_name,))
                row = m_cursor.fetchone()
                if row:
                    old_tag_id = row[0]
                    # Remap all detections to the real name and flag as human-verified
                    m_cursor.execute(
                        """
                        UPDATE OR REPLACE detection_tag_mapping 
                        SET tag_id = ?, is_human_verified = 1 
                        WHERE tag_id = ?
                        """,
                        (new_tag_id, old_tag_id)
                    )
                    # Clean up the orphaned unknown_face tag
                    m_cursor.execute("DELETE FROM tags WHERE tag_id = ?", (old_tag_id,))

        logger.info(f"HITL Update Complete: '{old_name}' -> '{new_name}'")

    def release_resources(self) -> None:
        """Clears cached encodings from RAM."""
        self.known_profiles.clear()
        gc.collect()
        logger.info("PersonPipeline memory cache cleared.")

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

    image_dir = config.get('IMAGES', '.')
    faces_crop_dir = os.path.join(image_dir, "cropped", "faces")

    pipeline = PersonPipeline(
        main_db_path=main_db,
        face_db_path=face_vault_db,
        encryption_key=face_key,
        detection_model="hog",
        distance_threshold=0.48,
        faces_output_dir=faces_crop_dir  # Pass the debug directory here
    )
    sample_image = "sample7_crop_1_person_con_0.24.png"
    sample_image = "sample23_crop_1_person_con_0.33.png"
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