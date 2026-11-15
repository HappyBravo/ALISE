# import torch
# import easyocr
# import numpy as np
# import sqlite3
# import json
# import os
# import cv2
# from PIL import Image
# from transformers import TrOCRProcessor, VisionEncoderDecoderModel
# from dotenv import dotenv_values

# DB_DIR = "../../databases"
# DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

# use_gpu = torch.cuda.is_available()
# device = torch.device("cuda" if use_gpu else "cpu")
# print(f"Text OCR Pipeline initialized. Using device: {device}")

# config = dotenv_values(".env")
# ocr_custom_dir = config.get('OCR_CUSTOM_CACHE')

# # ==========================================
# # 1. INITIALIZE FRONT-LINE MULTILINGUAL OCR (EasyOCR)
# # ==========================================
# readers = {
#     "english": easyocr.Reader(['en'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
#     "japanese": easyocr.Reader(['en', 'ja'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
#     "hindi": easyocr.Reader(['en', 'hi'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
#     "korean": easyocr.Reader(['en', 'ko'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
#     "chinese_tr": easyocr.Reader(['en', 'ch_tra'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
#     "chinese_sm": easyocr.Reader(['en', 'ch_sim'], model_storage_directory=ocr_custom_dir, gpu=use_gpu)
# }

# # ==========================================
# # 2. INITIALIZE FALLBACK EXPERT (TrOCR - Handwriting)
# # ==========================================
# print("Loading TrOCR Handwriting Expert...")
# TROCR_MODEL = "microsoft/trocr-base-handwritten" # >1 GB, heavy
# # TROCR_MODEL = "microsoft/trocr-small-handwritten"

# trocr_processor = TrOCRProcessor.from_pretrained(TROCR_MODEL, cache_dir=ocr_custom_dir)
# trocr_model = VisionEncoderDecoderModel.from_pretrained(TROCR_MODEL, cache_dir=ocr_custom_dir).to(device)


# def run_easyocr_voting(image_matrix):
#     """Runs the EasyOCR multi-language voting system."""
#     highest_confidence = 0.0
#     best_text = None
#     rotation_angles = list(range(0, 361, 45))

#     for lang_name, reader in readers.items():
#         results = reader.readtext(
#             image_matrix, 
#             rotation_info=rotation_angles,
#             adjust_contrast=True,
#             mag_ratio=2.5,
#             text_threshold=0.5
#         )
        
#         if not results:
#             continue
            
#         total_conf = sum(line[2] for line in results)
#         avg_conf = total_conf / len(results)
        
#         if avg_conf > highest_confidence:
#             highest_confidence = avg_conf
#             text_segments = [line[1].strip() for line in results if line[1].strip()]
#             best_text = " ".join(text_segments)
            
#     return best_text


# def run_trocr(pil_image):
#     """Runs the TrOCR transformer model designed for cursive and messy watermarks."""
#     # Convert image to RGB (TrOCR requirement)
#     if pil_image.mode != "RGB":
#         pil_image = pil_image.convert("RGB")
        
#     pixel_values = trocr_processor(pil_image, return_tensors="pt").pixel_values.to(device)
    
#     with torch.no_grad():
#         generated_ids = trocr_model.generate(pixel_values)
        
#     generated_text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
#     return generated_text.strip()


# def process_text_crop(detection_id, text_crop_pil, DB_Path=DB_PATH):
#     """
#     Extracts text using a hybrid approach:
#     1. EasyOCR (Multilingual)
#     2. OpenCV Darkroom + EasyOCR (For faint text)
#     3. TrOCR (For cursive, overlapping watermarks, and messy handwriting)
#     """
#     img_array = np.array(text_crop_pil)
#     pipeline_used = "stage2_easyocr"
    
#     # --- PASS 1: Standard EasyOCR Read ---
#     best_text = run_easyocr_voting(img_array)

#     # --- PASS 2: OpenCV Darkroom Enhancement ---
#     if not best_text:
#         cv_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
#         gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
#         clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
#         enhanced_gray = clahe.apply(gray)
#         enhanced_array = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
        
#         best_text = run_easyocr_voting(enhanced_array)

#     # --- PASS 3: THE HEAVY ARTILLERY (TrOCR) ---
#     # If the text is overlapping (like @50x48x48) or purely cursive, EasyOCR will fail.
#     # We pass the original, un-edited PIL crop directly to TrOCR.
#     if not best_text:
#         best_text = run_trocr(text_crop_pil)
#         pipeline_used = "stage2_trocr"

#     # If all 3 passes fail to find anything legible
#     if not best_text:
#         return None

#     # --- DATABASE UPDATE ---
#     dummy_vector = [0.0] * 768
#     update_text_database(detection_id, best_text, dummy_vector, pipeline_used, DB_PATH=DB_Path)

#     return best_text


# def update_text_database(detection_id, extracted_text, vector_list, pipeline_src, DB_PATH=DB_PATH):
#     conn = sqlite3.connect(DB_PATH)
#     cursor = conn.cursor()
#     cursor.execute("PRAGMA foreign_keys = ON;")

#     vector_json = json.dumps(vector_list)
#     cursor.execute(
#         "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
#         (vector_json, detection_id)
#     )

#     cursor.execute(
#         "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
#         (extracted_text, "extracted_text")
#     )
    
#     cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (extracted_text,))
#     tag_id = cursor.fetchone()[0]

#     cursor.execute(
#         """
#         INSERT OR REPLACE INTO detection_tag_mapping 
#         (detection_id, tag_id, pipeline_src, confidence) 
#         VALUES (?, ?, ?, ?)
#         """,
#         (detection_id, tag_id, pipeline_src, 1.0)
#     )

#     conn.commit()
#     conn.close()


import torch
import easyocr
import numpy as np
import sqlite3
import json
import os
import cv2  # <-- Added for the faint-text enhancement pass
from dotenv import dotenv_values

DB_DIR = "../../databases"
DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

use_gpu = torch.cuda.is_available()
print(f"Text OCR Pipeline initialized. Using GPU: {use_gpu}")

config = dotenv_values(".env")
ocr_custom_dir = config.get('OCR_CUSTOM_CACHE')

# 1. Initialize Multiple Specialized Readers
# All readers are now neatly packed into the voting dictionary
readers = {
    "english": easyocr.Reader(['en'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
    "japanese": easyocr.Reader(['en', 'ja'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
    "hindi": easyocr.Reader(['en', 'hi'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
    "korean": easyocr.Reader(['en', 'ko'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
    "chinese_tr": easyocr.Reader(['en', 'ch_tra'], model_storage_directory=ocr_custom_dir, gpu=use_gpu),
    "chinese_sm": easyocr.Reader(['en', 'ch_sim'], model_storage_directory=ocr_custom_dir, gpu=use_gpu)
}

def run_ocr_voting(image_matrix):
    """
    Helper function to run the multi-language voting on a specific image matrix.
    Applies magnification and contrast adjustments for difficult text.
    """
    highest_confidence = 0.0
    best_text = None
    
    # Testing multiple angles as you specified (0, 45, 90, 135, 180, 225, 270, 315, 360)
    rotation_angles = list(range(0, 361, 45))

    for lang_name, reader in readers.items():
        results = reader.readtext(
            image_matrix, 
            rotation_info=rotation_angles,
            adjust_contrast=True,  # Boosts light text on light backgrounds
            mag_ratio=2.5,         # Zooms in to help read thin/handwritten strokes
            text_threshold=0.5     # Lowers strictness for "text" vs "paint"
        )
        
        if not results:
            continue
            
        # Calculate the average confidence of all text blocks found by this reader
        total_conf = sum(line[2] for line in results)
        avg_conf = total_conf / len(results)
        
        if avg_conf > highest_confidence:
            highest_confidence = avg_conf
            
            # Combine all text blocks into one clean string
            text_segments = [line[1].strip() for line in results if line[1].strip()]
            best_text = " ".join(text_segments)
            
    return best_text


def process_text_crop(detection_id, text_crop_pil, DB_Path=DB_PATH):
    """
    Extracts text utilizing a multi-model voting system and a 
    fallback OpenCV pass for extremely faint or handwritten text.
    """
    img_array = np.array(text_crop_pil)
    
    # --- PASS 1: Standard Optimized Read ---
    best_text = run_ocr_voting(img_array)

    # --- PASS 2: OpenCV Darkroom Enhancement ---
    # If Pass 1 found nothing, we artificially darken the faint lines and try again
    if not best_text:
        # Convert RGB array to OpenCV BGR
        cv_img = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        
        # Convert to Grayscale
        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        enhanced_gray = clahe.apply(gray)
        
        # Convert back to RGB format for EasyOCR
        enhanced_array = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2RGB)
        
        # Try reading the artificially darkened image
        best_text = run_ocr_voting(enhanced_array)

    # 3. Handle Empty Results
    if not best_text:
        return None

    # 4. Database Storage
    # Populate vector with 768 zeros to maintain strict DB schema layout
    dummy_vector = [0.0] * 768
    update_text_database(detection_id, best_text, dummy_vector, DB_PATH=DB_Path)

    return best_text


def update_text_database(detection_id, extracted_text, vector_list, DB_PATH=DB_PATH):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

    vector_json = json.dumps(vector_list)
    cursor.execute(
        "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
        (vector_json, detection_id)
    )

    cursor.execute(
        "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
        (extracted_text, "extracted_text")
    )
    
    cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (extracted_text,))
    tag_id = cursor.fetchone()[0]

    cursor.execute(
        """
        INSERT OR REPLACE INTO detection_tag_mapping 
        (detection_id, tag_id, pipeline_src, confidence) 
        VALUES (?, ?, ?, ?)
        """,
        (detection_id, tag_id, "stage2_easyocr", 1.0)
    )

    conn.commit()
    conn.close()