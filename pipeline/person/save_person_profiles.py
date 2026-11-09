# save initial profiles

import face_recognition
import os
import pickle
import numpy as np

clusters_folder = "./clustered_people"
database_file = "face_profiles.pkl"

master_profiles = {}

print("Building Master Signatures from folders...")

for person_name in os.listdir(clusters_folder):
    person_dir = os.path.join(clusters_folder, person_name)
    
    if not os.path.isdir(person_dir):
        continue

    person_encodings = []
    
    # Process up to 5 images per person to build a robust average signature
    # (Using too many slows this down; 5 good angles is plenty)
    image_files = [f for f in os.listdir(person_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:5]
    
    for filename in image_files:
        image_path = os.path.join(person_dir, filename)
        image = face_recognition.load_image_file(image_path)
        
        # We assume the largest face in the crop is the target person
        encodings = face_recognition.face_encodings(image)
        if encodings:
            person_encodings.append(encodings[0])
            
    if person_encodings:
        # Calculate the mathematical average (centroid) of all face vectors for this person
        master_profiles[person_name] = np.mean(person_encodings, axis=0)
        print(f"Saved profile for: {person_name}")

# Save the dictionary of names and vectors to a file
with open(database_file, "wb") as f:
    pickle.dump(master_profiles, f)

print(f"\nKnowledge base saved to {database_file}!")