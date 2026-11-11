import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import sqlite3
import json
import os
from dotenv import dotenv_values
from PIL import Image

import base64
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
import io

def image_to_base64(image_path, max_size: int = 768) -> str:
    """Reads an image, downscales it if it's too large, and converts to base64.
    
    768-dimension is for Qwen 3.5 VL models
        
    A 768x768 image will generate roughly 800 to 1,000 tokens. 
    A context window of 2048 leaves plenty of room for the image tokens, your system prompt, and the model's generated text response, while keeping VRAM/RAM usage strictly minimized."""

    img = None 
    if isinstance(image_path, str):
        img = Image.open(image_path)
    elif isinstance(image_path, Image.Image):
        img = image_path.copy()
    else:
        print("Error reading passed image...")
        return
    
    # with Image.open(image_path) as img:
    # Convert to RGB if it's a PNG with transparency
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    # thumbnail() resizes the image in-place, keeping the aspect ratio intact
    # It only shrinks the image; it will not upscale small images.
    img.thumbnail((max_size, max_size))
    
    # Save the resized image to a temporary memory buffer
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=85)
    
    # Encode the buffer to base64
    encoded_string = base64.b64encode(buffer.getvalue()).decode('utf-8')
    buffer.close()
    
    return f"data:image/jpeg;base64,{encoded_string}"

def download_qwen3_vl_gguf(hf_custom_cache_dir):
    """Downloads the main model and vision projector from Hugging Face."""
    models_dir = hf_custom_cache_dir
    os.makedirs(models_dir, exist_ok=True)
    
    print("Checking for model files in ./models/...")
    
    repo_id = "Qwen/Qwen3-VL-4B-Instruct-GGUF" 
    llm_filename = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    # vision_filename = "mmproj-Qwen3VL-4B-Instruct-F16.gguf"
    vision_filename = "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
    
    # Download main LLM
    llm_path = hf_hub_download(
        repo_id=repo_id, 
        filename=llm_filename, 
        cache_dir=models_dir
    )
       
    # Download Vision Projector
    vision_path = hf_hub_download(
        repo_id=repo_id, 
        filename=vision_filename,
        cache_dir=models_dir
    )
    
    print("Models are ready locally.")
    return llm_path, vision_path

def init_qwen(hf_custom_cache_dir,
               context_size = 1024,
               isOnGPU = False # True for GPU, False for CPU
               ):
    # 1. Ensure models are downloaded
    llm_path, vision_path = download_qwen3_vl_gguf(hf_custom_cache_dir)

    # 2. Initialize the multimodal projector
    print("Initializing vision handler...")
    chat_handler = Llava15ChatHandler(clip_model_path=vision_path,
                                        verbose=False  # <-- Add this line to stop the handler from printing the prompt
                                    )
    
    # 3. Load the model with GPU acceleration
    print("Loading Qwen3-VL into GPU VRAM...")
    llm = Llama(
        model_path=llm_path,
        chat_handler=chat_handler,
        verbose=False,
        repeat_penalty=1.2,  # <-- Forces the model to stop looping "0"
        n_ctx=context_size,           # Context window for image tokens and text
        n_gpu_layers=isOnGPU*(-1),   # Offload entirely to the GPU for development speed
        n_threads=4,          # CPU threads for data loading
        flash_attn=True       # <-- Enables Flash Attention to slash KV cache RAM
    )

    return llm

def build_qwen_instruction(detected_category: str) -> str:
    # Mimic your original conditional logic based on the OWLv2 category
    if detected_category == "Vehicle":
        focus = "State the vehicle type, color, make/company, design style, and count. Describe the scene around the vehicle."
    elif detected_category == "Nature":
        focus = "Identify the natural element (plant, tree, ocean, sky, etc.). Describe the objects and the overall nature scene."
    elif detected_category == "City":
        focus = "Identify the city objects or famous landmarks. Count the key objects and describe the urban scene."
    elif detected_category == "Text":
        focus = "Identify the language and transcribe the text exactly as written (OCR)."
    else:
        focus = "Identify and count the primary objects, then briefly describe the scene."
        detected_category = "Object" # Fallback

    # Build the strict delimiter prompt
    prompt = f"""Analyze this image crop, which features a primary subject classified as: {detected_category}.

Focus your analysis strictly on this {detected_category}. {focus}
Extract as many descriptive tags as possible (objects, colors, weather, background conditions).

Output your response EXACTLY in this format, with no other text:
DESCRIPTION: [Brief description]
TAGS: [tag1, tag2, tag3, ...]"""

    return prompt

def build_qwen_output_json(category, raw_output, verbose = False):
    try:
        # Pre-fill the known category from Stage 1!
        db_record = {
            "category": category, 
            "description": "",
            "tags": []
        }

        if not all([keyy.lower() in 'category '+raw_output.lower() for keyy in db_record.keys()]):
            raise RuntimeWarning(f"Raw output does not conatin all {', '.join(db_record.keys())} keys.")
        
        for line in raw_output.split('\n'):
            line = line.strip()
            if line.startswith("DESCRIPTION:"):
                db_record["description"] = line.replace("DESCRIPTION:", "").strip()
            elif line.startswith("TAGS:"):
                raw_tags = line.replace("TAGS:", "").strip()
                raw_tags = raw_tags.strip('[]')
                db_record["tags"] = [t.strip() for t in raw_tags.split(',') if t.strip()]

        if verbose: 
            print(f"[{db_record['category']}] Extracted {len(db_record['tags'])} tags.")
        
        # You now have db_record['category'], db_record['description'], and db_record['tags']
        # ready for the SentenceTransformer embedding and SQLite insertion.
        return db_record

    except Exception as e:
        print(f" -> Parsing Error on crop {e}\nRaw Output:\n{raw_output}")
        return raw_output

def run_vision_inference(image_path, text_prompt, hf_custom_cache_dir, llm,
                         category = '',
                         isOnGPU = False, # True for GPU, False for CPU,
                         context_size = 1024,
                         max_output_token = 256,
                         temperature = 0.1,
                         verbose = False):
    
    # 4. Prepare image and instruction
    # image_path = "sample_image.jpg" # Make sure to place an image with this name in your folder
    image_path = image_path

    if isinstance(image_path, str) and not os.path.exists(image_path):
        print(f"Error: Please place a '{image_path}' in the same directory as this script.")
        return
    elif image_path is None:
        # It's an empty object 
        print("Error: Received an empty image object from the slicer.")
        return
        
    image_data = image_to_base64(image_path) 
    # instruction = "List all the vehicles and people in this image. Describe the weather."

    instructions = text_prompt

    print("Processing image instruction...")

    # 5. Execute inference
    response = llm.create_chat_completion(
        messages=[
            {
                "role": "system",
                # "content": "You are a precise data-extraction AI. Output only valid JSON."
                "content" : "You are a precise data-extraction AI. Follow the requested format exactly."
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instructions},
                    {"type": "image_url", "image_url": {"url": image_data}}
                ]
            }
        ],
        max_tokens=max_output_token,
        temperature=temperature, # Lower temperature for more accurate extraction
        repeat_penalty=1.15

        # ,response_format={
        #     "type": "json_object" # REMOVE RESPONSE FORMAT TO SPEED UP THE INFERECE PROCESS
        # }
    )

    # 6. Print results
    output = response["choices"][0]["message"]["content"]

    output = build_qwen_output_json(category = category,
                                raw_output=output,
                                verbose=verbose)
    if not isinstance(output, dict):
        return 
    
    output = 'tags : ' + str(output['tags']) + ', description : ' + output['description']

    if verbose : 
        print("\n" + "="*40)
        print("--- Model Output ---")
        print("="*40)
        print(output)
        print("="*40)

    return output 

def process_universal_crop(detection_id, 
                           crop_pil,
                           category,
                           llm = None,
                           DB_Path = None,
                           update_DB = True,
                           verbose = False,
                           device = 'cpu',
                           hf_custom_cache_dir = '',
                           temperature = 0.1,
                           max_output_tokens = 256,
                           context_size = 1024
                           ):
#     text_prompt = """Analyze this image and classify the primary subject into exactly one of these categories: Vehicle, Nature, City, Text, or Other. 

# Extract as many descriptive tags as possible. Include all visible objects, background details, colors, weather conditions, text snippets, and visual traits.

# Output ONLY valid JSON using this exact structure:
# {
#   "category": "Vehicle | Nature | City | Text | Other",
#   "tags": ["tag1", "tag2", "tag3", "tag4", "..."],
#   "count": "Total number of primary objects (use 0 if uncountable)",
#   "description": "Brief description of the scene"
# }"""

    text_prompt = build_qwen_instruction(detected_category=category)

    isOnGPU = False
    if isinstance(device, str) and device == 'cuda':
        isOnGPU = True
    elif isinstance(device, torch.device) and device.type == 'cuda':
        isOnGPU = True

    if llm is None:
        raise RuntimeError("LLM is None...")
    
    _output = run_vision_inference(image_path=crop_pil,
                                text_prompt=text_prompt,
                                llm=llm,
                                category = category,
                                hf_custom_cache_dir=hf_custom_cache_dir,
                                isOnGPU=isOnGPU,
                                temperature=temperature,
                                context_size=context_size,
                                max_output_token=max_output_tokens,
                                verbose=verbose
                                )    
    
    return _output


# def init_model(model_id='', device='', cache_dir = '',
#                verbose = False):
#     # Initialize BLIP Large
#     if not model_id : 
#         if verbose : 
#             print("loading default model")
#         model_id = "Salesforce/blip-image-captioning-large"
#         model_id = "Salesforce/blip-image-captioning-base" # DEFAULT MODEL FOR THIS TASK

#     if not device : 
#         if verbose : 
#                     print("device cannot be empty, loading default device")
#         device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     processor = BlipProcessor.from_pretrained(model_id, 
#                                               cache_dir=cache_dir)
#     model = BlipForConditionalGeneration.from_pretrained(model_id, 
#                                                          cache_dir=cache_dir
#                                                          ).to(device)
#     model.eval()

#     if verbose:
#          print(f"{model_id} - model loaded...")

#     return model, processor

# def process_universal_crop(detection_id, 
#                            crop_pil, 
#                            category,
#                            DB_Path = None,
#                            update_DB = True,
#                            verbose = False,
#                            device = 'cpu',
#                            hf_custom_cache_dir = '',
#                            ):
#     """
#     Analyzes any crop using unconstrained Beam Search captioning 
#     to prevent prompt-based hallucinations on polluted crops.
#     """

#     model, processor = init_model(cache_dir=hf_custom_cache_dir, 
#                                   device = device,
#                                   verbose=verbose)
    
#     # FIX: Pass ONLY the image. No text prompt prefix to prevent language model derailment.
#     inputs = processor(images=crop_pil, text = "",return_tensors="pt").to(device)

#     with torch.no_grad():
#         # FIX: Added num_beams and repetition_penalty to suppress random hallucinations
#         out = model.generate(
#             **inputs, 
#             max_new_tokens=450,
#             num_beams=10,           # Explores multiple sentence paths for high-probability tokens
#             repetition_penalty=0.7, # Penalizes loops and weird repeating gibberish
#             no_repeat_ngram_size=3  # Prevents repeating phrases
#         )
        
#         best_label = processor.decode(out[0], skip_special_tokens=True).strip()
#         confidence_score = 1.0

#         if verbose:
#             print(f"Best label for {crop_pil} : '{best_label}'")

#         # # Extract vector embedding for database visual search
#         # vision_outputs = model.vision_model(pixel_values=inputs.pixel_values)
#         # vector_list = vision_outputs.pooler_output.squeeze().cpu().tolist()

#     # Update database
#     if DB_Path is None :
#         raise ValueError("Missing DB_Path : 'DB_Path' cannot be None. Please pass a valid database path.")
    
#     if update_DB and DB_Path:
#         update_universal_database(detection_id, best_label, category, vector_list, DB_PATH = DB_Path)

#     return best_label


def update_universal_database(detection_id, label, category, vector_list, DB_PATH = None):
    pass 
    # if DB_PATH is None :
    #         raise ValueError("Missing DB_Path : 'DB_Path' cannot be None. Please pass a valid database path.")
        
    # conn = sqlite3.connect(DB_PATH)
    # cursor = conn.cursor()
    # cursor.execute("PRAGMA foreign_keys = ON;")

    # # 1. Update vector
    # vector_json = json.dumps(vector_list)
    # cursor.execute(
    #     "UPDATE detections SET local_vector = ? WHERE detection_id = ?",
    #     (vector_json, detection_id)
    # )

    # # 2. Insert Tag
    # cursor.execute(
    #     "INSERT OR IGNORE INTO tags (tag_name, tag_type) VALUES (?, ?)",
    #     (label, category)
    # )
    
    # cursor.execute("SELECT tag_id FROM tags WHERE tag_name = ?", (label,))
    # tag_id = cursor.fetchone()[0]

    # # 3. Map Tag
    # cursor.execute(
    #     """
    #     INSERT OR REPLACE INTO detection_tag_mapping 
    #     (detection_id, tag_id, pipeline_src, confidence) 
    #     VALUES (?, ?, ?, ?)
    #     """,
    #     (detection_id, tag_id, "stage2_blip_universal", 1.0)
    # )

    # conn.commit()
    # conn.close()


if __name__ == "__main__":

    config = dotenv_values(".env") # RUN THE FILE FROM PROJECT FOLDER TO GET THIS FILE
    hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')
    DB_DIR = config.get('DB_DIR')
    DB_PATH = os.path.join(DB_DIR, "image_pipeline.db")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    IMAGE_DIR = config.get('IMAGES')
    SAMPLE_IMAGE = "sample12.jpg" 
    SAMPLE_IMAGE = os.path.join('cropped', 'sample12_crop_5_automobile_con_0.53.png')

    llm = init_qwen(hf_custom_cache_dir=hf_custom_cache_dir, isOnGPU=True)

    _image_path = os.path.join(IMAGE_DIR, SAMPLE_IMAGE)
    print(_image_path)

    image = Image.open(_image_path).convert("RGB")


    process_universal_crop(1, 
                           image, 
                           '', 
                           llm = llm,
                            DB_Path=None, 
                            update_DB=False, 
                            verbose=True, 
                            device = device,
                            hf_custom_cache_dir=hf_custom_cache_dir
                            )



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