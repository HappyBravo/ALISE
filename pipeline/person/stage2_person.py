import face_recognition
import numpy as np
import os
import pickle
import json
import sqlite3

# Define paths
DB_DIR = "../../databases"
DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")
PROFILES_FILE = os.path.join(DB_DIR, "face_profiles.pkl")

# --- 1. KNOWLEDGE BASE MANAGER ---
def load_profiles():
    """Loads the master face encodings dictionary."""
    if os.path.exists(PROFILES_FILE):
        with open(PROFILES_FILE, "rb") as f:
            return pickle.load(f)
    return {}

def save_profiles(profiles):
    """Saves the master face encodings dictionary."""
    with open(PROFILES_FILE, "wb") as f:
        pickle.dump(profiles, f)

# Initialize profiles into memory
master_profiles = load_profiles()


# --- 2. THE STAGE 2 PIPELINE ---
def process_person_crop(DB_Path, detection_id, person_crop_pil, conf_threshold=0.48):
    """
    Takes a cropped person image from Stage 1, extracts the face, 
    identifies them incrementally, and updates the database.
    """
    global master_profiles

    # 1. Convert PIL image crop to NumPy RGB array for face_recognition
    rgb_image = np.array(person_crop_pil)
    
    # 2. Detect face in the CROP (extremely fast because the image is small)
    # We use 'hog' but you can change to 'cnn' if you have a powerful GPU
    boxes = face_recognition.face_locations(rgb_image, model="hog")
    encodings = face_recognition.face_encodings(rgb_image, boxes)

    if not encodings:
        # No face visible in this person crop (e.g., they are facing away)
        update_database(detection_id, "Unknown_Face_Hidden", None, DB_PATH = DB_Path)
        return "Unknown_Face_Hidden"

    # We assume the largest/first face in the person crop is the target
    target_encoding = encodings[0]
    
    known_names = list(master_profiles.keys())
    known_encodings = list(master_profiles.values())
    
    assigned_name = None

    # 3. Match against known profiles
    if known_encodings:
        face_distances = face_recognition.face_distance(known_encodings, target_encoding)
        best_match_index = np.argmin(face_distances)
        
        if face_distances[best_match_index] < conf_threshold:
            assigned_name = known_names[best_match_index]

    # 4. Incremental Learning (If no match, create a new identity)
    if not assigned_name:
        new_id_num = len(known_names) + 1
        assigned_name = f"Person_{new_id_num}"
        
        # Add new profile to our dictionary and save to disk
        master_profiles[assigned_name] = target_encoding
        save_profiles(master_profiles)
        print(f"[*] New identity registered: {assigned_name}")

    # 5. Update SQLite Database with Identity and 128D Vector
    update_database(detection_id, assigned_name, target_encoding.tolist(), DB_PATH = DB_Path)
    
    return assigned_name


# --- 3. DATABASE SYNCHRONIZATION ---
def update_database(detection_id, identity_name, vector_list, DB_PATH = DB_PATH):
    """
    Inserts the 128D vector into the detection row and links the identity tag.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

    # 1. Update the local vector in the detections table
    if vector_list:
        vector_json = json.dumps(vector_list)
        cursor.execute(
            "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
            (vector_json, detection_id)
        )

    # 2. Ensure the Tag exists in the vocabulary
    cursor.execute(
        "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
        (identity_name, "identity")
    )
    
    # Get the Tag_ID
    cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (identity_name,))
    tag_id = cursor.fetchone()[0]

    # 3. Map the Tag to the specific Detection (Bounding Box)
    pipeline_source = "stage2_face_recognition"
    cursor.execute(
        """
        INSERT OR REPLACE INTO detection_tag_mapping 
        (detection_id, tag_id, pipeline_src, confidence) 
        VALUES (?, ?, ?, ?)
        """,
        (detection_id, tag_id, pipeline_source, 1.0) # Confidence is 1.0 for the matched cluster
    )

    conn.commit()
    conn.close()

# Example usage standalone testing:
if __name__ == "__main__":
    print(f"Loaded {len(master_profiles)} known profiles.")
    # In practice, this is called directly from your main pipeline loop.