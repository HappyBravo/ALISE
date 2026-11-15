import face_recognition
import cv2
import os
import pickle
import numpy as np
import shutil

database_file = "face_profiles.pkl"
new_images_folder = "./new_incoming_photos"
clusters_folder = "./clustered_people"

# --- 1. LOAD KNOWLEDGE BASE ---
if not os.path.exists(database_file):
    print("Database not found. Run save_profiles.py first.")
    exit()

with open(database_file, "rb") as f:
    master_profiles = pickle.load(f)

known_names = list(master_profiles.keys())
known_encodings = list(master_profiles.values())

# --- 2. PROCESS NEW IMAGES ---
for filename in os.listdir(new_images_folder):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    image_path = os.path.join(new_images_folder, filename)
    image = cv2.imread(image_path)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Detect all faces in the new image
    boxes = face_recognition.face_locations(rgb_image, model="hog")
    encodings = face_recognition.face_encodings(rgb_image, boxes)
    
    faces_found = []

    # --- 3. MATCH AGAINST PROFILES ---
    for (top, right, bottom, left), encoding in zip(boxes, encodings):
        name = "Unknown_New"
        
        if known_encodings:
            # Calculate distance to all known profiles (lower distance = closer match)
            face_distances = face_recognition.face_distance(known_encodings, encoding)
            best_match_index = np.argmin(face_distances)
            
            # 0.48 is our strict cutoff threshold
            if face_distances[best_match_index] < 0.48:
                name = known_names[best_match_index]
        
        faces_found.append((name, top, right, bottom, left))

    # --- 4. ANNOTATE AND ROUTE THE IMAGE ---
    for (name, top, right, bottom, left) in faces_found:
        # Draw box and label
        cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(image, (left, bottom), (right, bottom + 35), (0, 255, 0), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(image, name, (left + 6, bottom + 25), font, 0.7, (255, 255, 255), 1)

        # Route a copy of the annotated image to the person's folder
        person_dir = os.path.join(clusters_folder, name)
        os.makedirs(person_dir, exist_ok=True)
        
        # Save into the matched folder
        output_path = os.path.join(person_dir, filename)
        cv2.imwrite(output_path, image)
        
    print(f"Processed {filename}: Found {[f[0] for f in faces_found]}")

    # Optional: Delete or move the original from the 'new_incoming_photos' folder so it isn't processed twice
    # os.remove(image_path)