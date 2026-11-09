import torch
import timm
import sqlite3
import json
import os
from PIL import Image
from dotenv import dotenv_values
# from huggingface_hub import login
from imgutils.generic import multilabel_timm_predict

# I AM ALREADY LOGGED-IN
# # 1. Environment & Authentication
# config = dotenv_values(".env")
# hf_token = config.get('HF_TOKEN')
# if hf_token:
#     login(token=hf_token) # Authenticate to access the gated DeepGHS model

DB_DIR = "../../databases"
DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

CHARACTER_THRES = 0.25
TAGS_THRES = 0.2
TOP_N_TAGS_COUNT = 20

config = dotenv_values(".env")
hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Character CAFormer Pipeline initialized. Using device: {device}")

# 2. Initialize the PyTorch CAFormer Backbone (For Vector Extraction Only)
# We load the model without the classifier head (num_classes=0) to get the pure visual embedding.
MODEL_ID = "animetimm/caformer_b36.dbv4-full"
vector_extractor = timm.create_model(
    f"hf_hub:{MODEL_ID}", 
    cache_dir=hf_custom_cache_dir,
    pretrained=True, 
    num_classes=0 
).to(device).eval()

# Retrieve the model's specific normalization requirements
data_config = timm.data.resolve_model_data_config(vector_extractor)
img_transforms = timm.data.create_transform(**data_config, is_training=False)


def process_character_crop(detection_id, crop_pil, DB_Path=DB_PATH):
    """
    Analyzes an anime/character crop using the CAFormer Danbooru model.
    Extracts explicit character names, physical traits, and the visual embedding vector.
    """
    # ==========================================
    # PASS 1: Extract Text Tags (Using DeepGHS imgutils)
    # ==========================================
    # The library automatically separates the thousands of possible outputs into logical buckets
    general_tags, character_tags, rating_tags = multilabel_timm_predict(
        image=crop_pil, 
        repo_id=MODEL_ID, 
        fmt=('general', 'character', 'rating'),
        thresholds= CHARACTER_THRES,
        use_tag_thresholds= TAGS_THRES
    )

    # Convert the tag dictionaries (which contain confidence scores) into clean comma-separated strings
    # Example character_string: "hatsune miku, kagamine rin"
    character_string = ", ".join([tag.replace("_", " ") for tag in character_tags.keys()])
    
    # Example traits_string: "1girl, blue hair, twintails, school uniform"
    # We take the top 8 general tags to prevent database bloat
    top_traits = list(general_tags.keys())[:TOP_N_TAGS_COUNT] + list(rating_tags.keys())[:1]
    traits_string = ", ".join([tag.replace("_", " ") for tag in top_traits])

    # ==========================================
    # PASS 2: Extract Deep Visual Embedding Vector (Using pure TIMM)
    # ==========================================
    with torch.no_grad():
        # Apply standard ImageNet-style normalization required by CAFormer
        input_tensor = img_transforms(crop_pil).unsqueeze(0).to(device)
        
        # Extract the deep metric vector
        embedding = vector_extractor(input_tensor)
        vector_list = embedding.squeeze().cpu().tolist()

    # ==========================================
    # DATABASE UPDATES
    # ==========================================
    # 1. Save Identity
    final_name = character_string if character_string else "unknown character"
    update_character_database(detection_id, final_name, "character_name", vector_list, DB_PATH=DB_Path)

    # 2. Save Appearance Traits
    if traits_string:
        update_character_database(detection_id, traits_string, "character_appearance", None, DB_PATH=DB_Path)

    return final_name, traits_string


def update_character_database(detection_id, label, tag_type, vector_list, DB_PATH=DB_PATH):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

    if vector_list is not None:
        vector_json = json.dumps(vector_list)
        cursor.execute(
            "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
            (vector_json, detection_id)
        )

    cursor.execute(
        "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
        (label, tag_type)
    )
    
    cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (label,))
    tag_id = cursor.fetchone()[0]

    cursor.execute(
        """
        INSERT OR REPLACE INTO detection_tag_mapping 
        (detection_id, tag_id, pipeline_src, confidence) 
        VALUES (?, ?, ?, ?)
        """,
        (detection_id, tag_id, "stage2_caformer_dbv4", 1.0)
    )

    conn.commit()
    conn.close()