import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image, ImageDraw, ImageFont
import json
import os
from dotenv import dotenv_values

config = dotenv_values(".env")
hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

# Force local GPU execution if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. Initialize the OWLv2 Model and Processor
MODEL_ID = "google/owlv2-base-patch16-ensemble"

processor = AutoProcessor.from_pretrained(MODEL_ID, 
                                          cache_dir=hf_custom_cache_dir)
model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID, 
                                                            cache_dir=hf_custom_cache_dir).to(device)
model.eval()

def run_stage1_inference(image_path, confidence_threshold=0.15, visualize=False):
    """
    Processes an image to detect, classify, and extract bounding boxes.
    If visualize=True, returns a copy of the image with drawn bounding boxes and labels.
    """
    # Load image and get dimensions
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    # Define specific routing categories as candidate text prompts
    # categories = ["a character or a anime character or drawing", "a person or a portrait", "nature or plants or sky", "an automobile or car or jet planes or aeroplane or rocket"]
    
    category_mapping = {
        "a character or drawing or sketch": "character",
        "cosplay or anime character or game character or manga" : "character",
        "a person or a portrait": "person",
        "nature or plants or sky": "nature",
        "animal or dog or cat or bird" : "nature",
        "rainbow or water or river" : "nature",
        "an automobile or car or jet planes or aeroplane or rocket" : "automobile"
    }
    categories = list(category_mapping.keys())

    # 2. Preprocess input for the model
    inputs = processor(text=[categories], images=image, return_tensors="pt").to(device)

    # 3. Model Forward Pass
    with torch.no_grad():
        outputs = model(**inputs)

    # 4. Post-Process Target Detections
    target_sizes = torch.tensor([(height, width)]).to(device)
    results = processor.post_process_grounded_object_detection(
        outputs, target_sizes=target_sizes, threshold=confidence_threshold
    )[0]

    detections = []
    
    # Create a canvas copy for drawing if visualization flag is active
    visualization_img = image.copy() if visualize else None
    draw = ImageDraw.Draw(visualization_img) if visualize else None

    # Try to load a default font, fall back if not available natively
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    # 5. Extract and format data for the pipeline
    boxes = results["boxes"].cpu()
    scores = results["scores"].cpu()
    label_ids = results["labels"].cpu()

    for box, score, label_id in zip(boxes, scores, label_ids):
        matched_prompt = categories[label_id.item()]
        clean_category = category_mapping[matched_prompt]
        conf_value = float(score.item())
        
        # Convert bounding box coordinates to clean integers [xmin, ymin, xmax, ymax]
        xmin, ymin, xmax, ymax = map(int, box.tolist())
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(width, xmax), min(height, ymax)

        if xmax <= xmin or ymax <= ymin:
            continue

        # Extract/Crop the region of interest (ROI)
        cropped_image = image.crop((xmin, ymin, xmax, ymax))

        # Append data dictionary
        detections.append({
            "category": clean_category,
            "bbox": [xmin, ymin, xmax, ymax],
            "confidence": conf_value,
            "cropped_img_obj": cropped_image
        })

        # Render bounding boxes dynamically onto visualization canvas if requested
        if visualize:
            # Draw rectangle outline (thickness = 3 pixels)
            draw.rectangle([xmin, ymin, xmax, ymax], outline="cyan", width=3)
            # Create text label string
            label_text = f"{clean_category} ({conf_value:.2f})"
            # Draw text banner background for visibility
            draw.rectangle([xmin, max(0, ymin - 15), xmin + 120, ymin], fill="cyan")
            # Write label on the image
            draw.text((xmin + 5, max(0, ymin - 13)), label_text, fill="black", font=font)

    image_metadata = {
        "width": width,
        "height": height,
        "file_size": os.path.getsize(image_path) if os.path.exists(image_path) else 0 
    }

    return image_metadata, detections, visualization_img

# Example Execution Workflow:
if __name__ == "__main__":
    IMAGE_DIR = 'images'
    SAMPLE_IMAGE = "sample2.jpg" 
    CROP_DIR = os.path.join(IMAGE_DIR, 'cropped')
    
    # Ensure standard pipeline directories exist locally
    os.makedirs(CROP_DIR, exist_ok=True)

    _image_path = os.path.join(IMAGE_DIR, SAMPLE_IMAGE)

    # -------------------------------------------------------------
    # RUNTIME CONTROLS (Simulating your slider and checkbox flags)
    # -------------------------------------------------------------
    CONFIDENCE_SLIDER = 0.25  # Adjust this value to filter loose bounding boxes
    VISUALIZE_BOXES_FLAG = True  # Toggle TRUE to generate labeled compound overview image
    # -------------------------------------------------------------

    try:
        metadata, objects_found, viz_image = run_stage1_inference(
            _image_path, 
            confidence_threshold=CONFIDENCE_SLIDER, 
            visualize=VISUALIZE_BOXES_FLAG
        )
        
        print(f"\n--- Global Metrics ---")
        print(f"Dimensions: {metadata['width']}x{metadata['height']}")
        
        print(f"\n--- Objects Detected: {len(objects_found)} (Threshold: {CONFIDENCE_SLIDER}) ---")
        for idx, obj in enumerate(objects_found):
            print(f"[{idx}] Label: {obj['category']} | Conf: {obj['confidence']:.2f} | BBox: {obj['bbox']}")
            
            # Save the isolated cropped instances
            crop_name = f"{os.path.splitext(SAMPLE_IMAGE)[0]}_crop_{idx}_{obj['category']}.png"
            obj["cropped_img_obj"].save(os.path.join(CROP_DIR, crop_name))
            
        # If visualization flag is high, export the generated composite layout
        if VISUALIZE_BOXES_FLAG and viz_image:
            output_viz_path = os.path.join(IMAGE_DIR, f"annotated_{SAMPLE_IMAGE}")
            viz_image.save(output_viz_path)
            print(f"\n[Success] Labeled overview image exported safely to: {output_viz_path}")
            
    except FileNotFoundError:
        print(f"Please verify your source path. Missing image element at target: '{_image_path}'")