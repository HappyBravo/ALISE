import torch
import timm
import sqlite3
import json
import os
from PIL import Image
from dotenv import dotenv_values
from imgutils.generic import multilabel_timm_predict


CHARACTER_THRES = 0.25
TAGS_THRES = 0.2
TOP_N_TAGS_COUNT = 20

def init_animetimm(model_id = None, hf_custom_cache_dir = "", 
                   device = "cpu", 
                   verbose = False):

    if verbose : 
        print(f"Character CAFormer Pipeline initialized. Using device: {device}")
    
    if not model_id : 
        model_id = "animetimm/caformer_b36.dbv4-full" # DEFAULT MODEL FOR CHARACTERS 

    vector_extractor = timm.create_model(
                                    f"hf_hub:{model_id}", 
                                    cache_dir=hf_custom_cache_dir,
                                    pretrained=True, 
                                    num_classes=0
                                    ).to(device).eval()

    # Retrieve the model's specific normalization requirements
    data_config = timm.data.resolve_model_data_config(vector_extractor)
    img_transforms = timm.data.create_transform(**data_config, is_training=False)

    if verbose :
        print("model loaded...")

    return vector_extractor, img_transforms


def process_character_crop(detection_id, model_id,
                           vector_extractor, img_transforms, crop_pil, 
                           device = 'cpu', DB_Path=None, verbose = False):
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
                                                                    repo_id=model_id, 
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
    if DB_Path:
        update_character_database(detection_id, final_name, "character_name", vector_list, DB_PATH=DB_Path)

    # 2. Save Appearance Traits
    if traits_string and DB_Path:
        update_character_database(detection_id, traits_string, "character_appearance", None, DB_PATH=DB_Path)

    if verbose :
        print(f"Final_name : {final_name},\nTraits : {traits_string}")
    return final_name, traits_string


def update_character_database(detection_id, label, tag_type, vector_list, DB_PATH=''):
    if not DB_PATH:
        raise RuntimeError("Database path (DB_Path) is not defined.")
    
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

# Example usage 
if __name__ == '__main__' :

    config = dotenv_values(".env") # RUN FROM PROJECT ROOT FOLDER
    hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

    DB_DIR = "../../databases"
    DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = "animetimm/caformer_b36.dbv4-full"

    IMAGE_DIR = config.get('IMAGES')
    SAMPLE_IMAGE = "sample12.jpg" 
    SAMPLE_IMAGE = os.path.join('cropped', 'sample12_crop_5_automobile_con_0.53.png')
    
    _image_path = os.path.join(IMAGE_DIR, SAMPLE_IMAGE)
    print(_image_path)

    _image = Image.open(_image_path).convert("RGB")

    vector_extrator, img_transform = init_animetimm(model_id=model_id, 
                                                    hf_custom_cache_dir=hf_custom_cache_dir, 
                                                    device=device, verbose=True)
    process_character_crop(1, model_id=model_id, vector_extractor=vector_extrator
                           , img_transforms=img_transform, 
                           crop_pil=_image,
                           DB_Path='',
                           device=device,
                           verbose=True 
                           )