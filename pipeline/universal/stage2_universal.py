import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import sqlite3
import json
import os
from dotenv import dotenv_values

config = dotenv_values(".env")
hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

DB_DIR = "../../databases"
DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Initialize BLIP Large
MODEL_ID = "Salesforce/blip-image-captioning-large"

MODEL_ID = "Salesforce/blip-image-captioning-base"

processor = BlipProcessor.from_pretrained(MODEL_ID, cache_dir=hf_custom_cache_dir)
model = BlipForConditionalGeneration.from_pretrained(
    MODEL_ID, 
    cache_dir=hf_custom_cache_dir
).to(device)
model.eval()

def process_universal_crop(detection_id, crop_pil, category, DB_Path = DB_PATH):
    """
    Analyzes any crop using unconstrained Beam Search captioning 
    to prevent prompt-based hallucinations on polluted crops.
    """
    # FIX: Pass ONLY the image. No text prompt prefix to prevent language model derailment.
    inputs = processor(images=crop_pil, return_tensors="pt").to(device)

    with torch.no_grad():
        # FIX: Added num_beams and repetition_penalty to suppress random hallucinations
        out = model.generate(
            **inputs, 
            max_new_tokens=30,
            num_beams=5,           # Explores multiple sentence paths for high-probability tokens
            repetition_penalty=1.2, # Penalizes loops and weird repeating gibberish
            no_repeat_ngram_size=2  # Prevents repeating phrases
        )
        
        best_label = processor.decode(out[0], skip_special_tokens=True).strip()
        confidence_score = 1.0

        # Extract vector embedding for database visual search
        vision_outputs = model.vision_model(pixel_values=inputs.pixel_values)
        vector_list = vision_outputs.pooler_output.squeeze().cpu().tolist()

    # Update database
    update_universal_database(detection_id, best_label, category, vector_list, DB_PATH = DB_Path)

    return best_label


def update_universal_database(detection_id, label, category, vector_list, DB_PATH = DB_PATH):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

    # 1. Update vector
    vector_json = json.dumps(vector_list)
    cursor.execute(
        "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
        (vector_json, detection_id)
    )

    # 2. Insert Tag
    cursor.execute(
        "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
        (label, category)
    )
    
    cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (label,))
    tag_id = cursor.fetchone()[0]

    # 3. Map Tag
    cursor.execute(
        """
        INSERT OR REPLACE INTO detection_tag_mapping 
        (detection_id, tag_id, pipeline_src, confidence) 
        VALUES (?, ?, ?, ?)
        """,
        (detection_id, tag_id, "stage2_blip_universal", 1.0)
    )

    conn.commit()
    conn.close()



# ---------------------------------


# import torch
# from transformers import BlipProcessor, BlipForConditionalGeneration
# import sqlite3
# import json
# import os
# from dotenv import dotenv_values

# config = dotenv_values(".env")
# hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

# DB_DIR = "../../databases"
# DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# # Initialize BLIP Large
# MODEL_ID = "Salesforce/blip-image-captioning-large"
# processor = BlipProcessor.from_pretrained(MODEL_ID, cache_dir=hf_custom_cache_dir)
# model = BlipForConditionalGeneration.from_pretrained(
#     MODEL_ID, 
#     cache_dir=hf_custom_cache_dir
# ).to(device)
# model.eval()

# def process_universal_crop(detection_id, crop_pil, category, DB_Path = DB_PATH):
#     """
#     Runs a 2-Pass semantic extraction on the provided image crop:
#     Pass 1: Unconstrained safe contextual description via stable Beam Search.
#     Pass 2: Conditional prompt interrogation targeting specific makes, models, species, or landmarks.
#     """
#     # ==========================================
#     # PASS 1: Safe Contextual Description
#     # ==========================================
#     inputs = processor(images=crop_pil, return_tensors="pt").to(device)

#     with torch.no_grad():
#         out_context = model.generate(
#             **inputs, 
#             max_new_tokens=30,
#             num_beams=5,           # Explores multiple sentence paths for high-probability tokens
#             repetition_penalty=1.2, # Penalizes loops and weird repeating gibberish
#             no_repeat_ngram_size=2  # Prevents repeating phrases
#         )
        
#         context_label = processor.decode(out_context[0], skip_special_tokens=True).strip()

#         # Extract vector embedding for database visual search (Only extracted once)
#         vision_outputs = model.vision_model(pixel_values=inputs.pixel_values)
#         vector_list = vision_outputs.pooler_output.squeeze().cpu().tolist()

#     # Commit Pass 1 Context descriptive results to the database
#     update_universal_database(detection_id, context_label, category, vector_list, DB_PATH = DB_Path)

#     # ==========================================
#     # PASS 2: Explicit Specificity Interrogation
#     # ==========================================
#     # specific_prompts = {
#     #     "automobile": "The specific vehicle(s) is/are",
#     #     "nature": "The specific plant(s) or animal(s) is/are",
#     #     "city": "The specific name of this landmark(s) or building(s) is/are"
#     # }
#     # FIX 1: Shorter, colon-based prompts prevent grammatical derailment
#     specific_prompts = {
#         "automobile": "car make and model:",
#         "nature": "exact species:",
#         "city": "specific landmark name:"
#     }

#     prompt = specific_prompts.get(category)
#     specific_label = None

#     if prompt:
#         # Pass both image and guiding conditional prompt string
#         inputs_specific = processor(images=crop_pil, text=prompt, return_tensors="pt").to(device)
        
#         with torch.no_grad():
#             out_specific = model.generate(**inputs_specific, 
#                                           max_new_tokens=15, 
#                                           num_beams=3,
#                                           repetition_penalty=1.2, # Penalizes loops and weird repeating gibberish
#                                           no_repeat_ngram_size=2  # Prevents repeating phrases
#                                           )
#             raw_specific = processor.decode(out_specific[0], skip_special_tokens=True).strip()
            
#             # Clean up output (Remove prompt repetition and edge-case noise)
#             specific_label = raw_specific.replace(prompt, "").replace("unknown", "").strip()
            
#             # FIX 2: Case-insensitive prompt stripping
#             if raw_specific.lower().startswith(prompt.lower()):
#                 clean_label = raw_specific[len(prompt):].strip()
#             else:
#                 clean_label = raw_specific.lower().replace(prompt.lower(), "").strip()
            
#             # Clean up residual punctuation
#             clean_label = clean_label.replace(":", "").replace("-", " ").strip()

#             # FIX 3: The "Noun Filter"
#             # If the model panicked and wrote a full sentence, or used verbs, throw it away.
#             word_count = len(clean_label.split())
#             bad_words = [" is ", " are ", " on ", " in ", " parked ", " standing ", " unknown "]
            
#             is_valid_noun = True

#             # Specific names are usually 1 to 4 words. If it's longer, it's a hallucinated sentence.
#             if word_count > 5 or word_count == 0:  
#                 is_valid_noun = False
                
#             # Check for generic verbs/filler
#             for bad_word in bad_words:
#                 if bad_word in f" {clean_label} ":  
#                     is_valid_noun = False

#             # Filter generic recursive fallbacks
#             generic_filters = set([
#                                 "a car", "a vehicle", "a building", "a tree", "none", "an object", "an animal", "a plant",
#                                "car", "vehicle", "building", "tree", "none", "object", 
#                                 "animal", "plant", "race track", "city", "race car" 
#                                 ])
#             if clean_label in generic_filters:
#                 is_valid_noun = False

#             if is_valid_noun and specific_label and specific_label.lower() not in generic_filters :
#                 # Pass vector_list as None so it adds the extra metadata tags without altering the visual vector
#                 update_universal_database(
#                     detection_id, 
#                     specific_label, 
#                     f"{category}_specific", 
#                     None, 
#                     DB_PATH = DB_Path
#                 )

#     # Return both labels to the orchestrator for downstream logging
#     return context_label, specific_label


# def update_universal_database(detection_id, label, category, vector_list, DB_PATH = DB_PATH):
#     conn = sqlite3.connect(DB_PATH)
#     cursor = conn.cursor()
#     cursor.execute("PRAGMA foreign_keys = ON;")

#     # 1. Update vector (Only execute if vector data is present)
#     if vector_list is not None:
#         vector_json = json.dumps(vector_list)
#         cursor.execute(
#             "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
#             (vector_json, detection_id)
#         )

#     # 2. Insert Tag
#     cursor.execute(
#         "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
#         (label, category)
#     )
    
#     cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (label,))
#     tag_id = cursor.fetchone()[0]

#     # 3. Map Tag
#     cursor.execute(
#         """
#         INSERT OR REPLACE INTO detection_tag_mapping 
#         (detection_id, tag_id, pipeline_src, confidence) 
#         VALUES (?, ?, ?, ?)
#         """,
#         (detection_id, tag_id, "stage2_blip_universal", 1.0)
#     )

#     conn.commit()
#     conn.close()

# ---------------------------------



# import torch
# from transformers import BlipProcessor, BlipForConditionalGeneration
# import sqlite3
# import json
# import os
# from dotenv import dotenv_values

# config = dotenv_values(".env")
# hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

# DB_DIR = "../../databases"
# DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Universal Pipeline using device: {device}")

# # 1. Initialize the Universal Model (BLIP Large)
# # We use the 'large' model here because it has significantly deeper "world knowledge"
# # for identifying specific car brands, rare animals, and global landmarks without a list.
# MODEL_ID = "Salesforce/blip-image-captioning-large"

# processor = BlipProcessor.from_pretrained(MODEL_ID, cache_dir=hf_custom_cache_dir)
# model = BlipForConditionalGeneration.from_pretrained(
#     MODEL_ID, 
#     cache_dir=hf_custom_cache_dir
# ).to(device)

# model.eval()

# def process_universal_crop(detection_id, crop_pil, category, DB_Path = DB_PATH):
#     """
#     Analyzes any crop (vehicle, nature, city) to generate a dynamic text description,
#     extracts the 768D vision vector, and updates the database.
#     """
#     # 1. Conditional Prompting based on the Stage 1 category
#     # This gently guides the model so it doesn't just say "a photo of a thing"
#     prompts = {
#         "automobile": "a photo of a vehicle,",
#         "nature": "a photo of a natural element,",
#         "city": "a photo of a landmark or urban element,"
#     }
    
#     # Fallback prompt if category is unrecognized
#     text_prompt = prompts.get(category, "a photo of")

#     # 2. Prepare input
#     inputs = processor(images=crop_pil, text=text_prompt, return_tensors="pt").to(device)

#     with torch.no_grad():
#         # --- A. Generate the Dynamic Label ---
#         # max_new_tokens=15 allows enough room for specific names (e.g. "the statue of liberty")
#         out = model.generate(**inputs, max_new_tokens=15)
        
#         # Decode and clean up the prompt text from the final output
#         raw_output = processor.decode(out[0], skip_special_tokens=True)
#         best_label = raw_output.replace(text_prompt, "").strip()
#         confidence_score = 1.0

#         # --- B. Get the Universal Vector Embedding ---
#         # Tap into the vision backbone directly for the visual search vector
#         vision_outputs = model.vision_model(pixel_values=inputs.pixel_values)
#         vector_list = vision_outputs.pooler_output.squeeze().cpu().tolist()

#     # 3. Update the Database
#     update_universal_database(detection_id, best_label, category, vector_list, DB_PATH=DB_Path)

#     return best_label


# def update_universal_database(detection_id, label, category, vector_list, DB_PATH = DB_PATH):
#     """
#     Updates the database with the generated description and 768D embedding.
#     """
#     conn = sqlite3.connect(DB_PATH)
#     cursor = conn.cursor()
#     cursor.execute("PRAGMA foreign_keys = ON;")

#     # 1. Update the local vector
#     vector_json = json.dumps(vector_list)
#     cursor.execute(
#         "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
#         (vector_json, detection_id)
#     )

#     # 2. Insert Tag
#     cursor.execute(
#         "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
#         (label, category) # Maps the tag type to 'automobile', 'nature', or 'city'
#     )
    
#     cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (label,))
#     tag_id = cursor.fetchone()[0]

#     # 3. Map Tag to Detection
#     pipeline_source = f"stage2_blip_universal"
#     cursor.execute(
#         """
#         INSERT OR REPLACE INTO detection_tag_mapping 
#         (detection_id, tag_id, pipeline_src, confidence) 
#         VALUES (?, ?, ?, ?)
#         """,
#         (detection_id, tag_id, pipeline_source, 1.0)
#     )

#     conn.commit()
#     conn.close()