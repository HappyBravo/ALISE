import face_recognition
import cv2
import os
import shutil
import numpy as np
from sklearn.cluster import DBSCAN

gallery_folder = "./my_gallery"
output_folder = "./clustered_people"

# --- PHASE 1: EXTRACTION ---
# We will store dictionaries containing the image path, the face bounding box, and the 128D vector
face_data = []

print("Scanning gallery and extracting face embeddings...")
for filename in os.listdir(gallery_folder):
    if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue

    image_path = os.path.join(gallery_folder, filename)
    image = cv2.imread(image_path)
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Detect faces and extract embeddings
    boxes = face_recognition.face_locations(rgb_image, model="hog")
    encodings = face_recognition.face_encodings(rgb_image, boxes)

    # Save each face's data independently 
    for box, encoding in zip(boxes, encodings):
        face_data.append({
            "image_path": image_path,
            "filename": filename,
            "box": box,
            "encoding": encoding
        })

print(f"Extracted {len(face_data)} total faces.")

# --- PHASE 2: CLUSTERING ---
# Convert the list of encodings into a 2D NumPy array
encodings_array = np.array([data["encoding"] for data in face_data])

print("Clustering faces...")
# eps (epsilon): The maximum distance between two samples for them to be considered the same person.
# Lower = Stricter (creates more, smaller clusters). 0.45 - 0.55 is standard for this model.
# min_samples: Minimum number of photos a person must be in to form a cluster.
clusterer = DBSCAN(eps=0.48, min_samples=2, metric="euclidean", n_jobs=-1)
clusterer.fit(encodings_array)

# Get the cluster labels assigned to each face
labels = clusterer.labels_

# --- PHASE 3: ORGANIZATION AND ANNOTATION ---
print("Organizing into folders...")
for i, data in enumerate(face_data):
    label = labels[i]
    
    # Label -1 means DBSCAN considers this face an outlier/noise
    if label == -1:
        person_name = "Unknown_Noise"
    else:
        person_name = f"Person_{label}"

    # Create a directory for this specific person
    person_dir = os.path.join(output_folder, person_name)
    os.makedirs(person_dir, exist_ok=True)

    # Read the original image to draw the bounding box
    image = cv2.imread(data["image_path"])
    top, right, bottom, left = data["box"]

    # Draw the box and the temporary label
    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.rectangle(image, (left, bottom), (right, bottom + 35), (0, 255, 0), cv2.FILLED)
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(image, person_name, (left + 6, bottom + 25), font, 0.7, (255, 255, 255), 1)

    # Save the annotated image into the person's cluster folder
    # Note: If an image has 3 people, it will be saved into all 3 folders!
    output_path = os.path.join(person_dir, data["filename"])
    cv2.imwrite(output_path, image)

print(f"Clustering complete! Check the '{output_folder}' directory.")