import os
import sqlite3

DB_DIR = "databases"
DB_FILE = "image_pipeline.db"
DB_PATH = os.path.join(DB_DIR, DB_FILE)


def init_database():
    # 1. Ensure the directory exists
    if not os.path.exists(DB_DIR):
        print(f"Creating directory: {DB_DIR}")
        os.makedirs(DB_DIR)

    # 2. Connect to SQLite database (creates the file if it doesn't exist)
    print(f"Connecting to database at: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Enable foreign keys and persistent Write-Ahead Logging (WAL)
    cursor.execute("PRAGMA foreign_keys = ON;")
    cursor.execute("PRAGMA journal_mode = WAL;")
    cursor.execute("PRAGMA synchronous = NORMAL;")

    print("Initializing tables...")

    # Table 1: Directories
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS directories (
            dir_id INTEGER PRIMARY KEY AUTOINCREMENT,
            dir_path TEXT NOT NULL UNIQUE
        );
        """
    )

    # Table 2: Images (Global Scope)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS images (
            image_id INTEGER PRIMARY KEY AUTOINCREMENT,
            dir_id INTEGER NOT NULL,
            file_name TEXT NOT NULL,
            file_hash TEXT UNIQUE,       -- SHA-256 content hash for deduplication & resume tracking
            date_added DATETIME DEFAULT CURRENT_TIMESTAMP,
            global_vector TEXT NOT NULL, -- Serialized JSON array of SigLIP 2 float embeddings (1024-D / 768-D)
            metadata TEXT NOT NULL,      -- Serialized JSON object for dimensions, colors, etc.
            is_processed INTEGER NOT NULL DEFAULT 0, -- 0 = in-progress/incomplete, 1 = all Stage 1 & 2 pipelines finished
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (dir_id, file_name),
            FOREIGN KEY (dir_id) REFERENCES directories (dir_id) ON DELETE CASCADE
        );
        """
    )

    # Table 3: Detections / Bounding Boxes (Local Scope - Dual Vector)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS detections (
            detection_id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_id INTEGER NOT NULL,
            category TEXT NOT NULL,      -- e.g., 'character', 'person', 'vehicle', 'nature'
            bbox TEXT NOT NULL,          -- JSON string '[x_min, y_min, x_max, y_max]'
            confidence REAL NOT NULL,
            local_vector TEXT,           -- SigLIP 2 crop vector (1024-D / 768-D, Stage 1B)
            caformer_vector TEXT,        -- 768-D CAFormer vector (Stage 2B, characters only)
            description TEXT,            -- Qwen3-VL description or OCR text (Stage 2C)
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (image_id) REFERENCES images (image_id) ON DELETE CASCADE
        );
        """
    )

    # Table 4: Tags (The Vocabulary)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS tags (
            tag_id INTEGER PRIMARY KEY AUTOINCREMENT,
            tag_name TEXT NOT NULL UNIQUE,
            tag_type TEXT,               -- e.g., 'character_name', 'person_identity', 'Vehicle', 'hair'
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    # Table 5A: Image_Tag_Mapping (Global Scene Mappings)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS image_tag_mapping (
            image_id INTEGER NOT NULL,
            tag_id INTEGER NOT NULL,
            confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
            is_human_verified BOOLEAN DEFAULT 0, -- 0 for AI, 1 for Human correction
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (image_id, tag_id),
            FOREIGN KEY (image_id) REFERENCES images (image_id) ON DELETE CASCADE,
            FOREIGN KEY (tag_id) REFERENCES tags (tag_id) ON DELETE CASCADE
        );
        """
    )

    # Table 5B: Detection_Tag_Mapping (Local Crop Mappings)
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS detection_tag_mapping (
            detection_id INTEGER NOT NULL,
            tag_id INTEGER NOT NULL,
            pipeline_src TEXT NOT NULL, -- e.g., 'character_pipeline'
            confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
            is_human_verified BOOLEAN DEFAULT 0,
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (detection_id, tag_id),
            FOREIGN KEY (detection_id) REFERENCES detections (detection_id) ON DELETE CASCADE,
            FOREIGN KEY (tag_id) REFERENCES tags (tag_id) ON DELETE CASCADE
        );
        """
    )

    print("Creating audit triggers...")
    tables_to_audit = [
        "images",
        "detections",
        "tags",
        "image_tag_mapping",
        "detection_tag_mapping"
    ]

    for table in tables_to_audit:
        cursor.execute(f"""
            CREATE TRIGGER IF NOT EXISTS trg_update_{table}
            AFTER UPDATE ON {table}
            FOR EACH ROW
            BEGIN
                UPDATE {table}
                SET updated_at = CURRENT_TIMESTAMP
                WHERE rowid = NEW.rowid;
            END;
        """)

    # 4. Create Indexes for optimization
    print("Creating database indexes for query performance...")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_dir ON images(dir_id);")
    cursor.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_images_file_hash ON images(file_hash);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_images_is_processed ON images(is_processed);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_image ON detections(image_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_detections_category_lower ON detections(LOWER(category));")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tags_name_lower ON tags(LOWER(tag_name));")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_img_tag_map_tag ON image_tag_mapping(tag_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_det_tag_map_tag ON detection_tag_mapping(tag_id);")

    # Commit changes and close connection
    conn.commit()
    conn.close()
    print("Database initialization complete successfully!")


if __name__ == "__main__":
    init_database()