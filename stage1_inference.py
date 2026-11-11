import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image, ImageDraw, ImageFont
import json
import os
from dotenv import dotenv_values

# Modular SAHI imports
from sahi.slicing import slice_image
from sahi.prediction import ObjectPrediction
from sahi.postprocess.combine import NMMPostprocess,GreedyNMMPostprocess 

def _run_owlv2_pass(pil_image, 
                    categories, 
                    confidence_threshold = 0.5,
                    model = None,
                    processor = None,
                    device = None):
    """
    Your exact working OWLv2 forward pass isolated into a reusable helper.
    Takes any PIL image (full, slice, or padded canvas) and returns raw tensors.
    """
    if model is None:
        raise ValueError("Missing required argument: 'model' cannot be None. Please pass a valid OWLv2 model instance.")
    if processor is None:
        raise ValueError("Missing required argument: 'processor' cannot be None. Please pass the corresponding OWLv2 processor.")
    if device is None:
        raise ValueError("Missing required argument: 'device' cannot be None. Please specify a valid device (e.g., 'cuda', 'cpu', or 'mps').")

    w, h = pil_image.size
    inputs = processor(images=pil_image, 
                       text=[categories], 
                       return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    target_sizes = torch.tensor([(h, w)]).to(device)
    results = processor.post_process_grounded_object_detection(outputs, 
                                                               target_sizes=target_sizes, 
                                                               threshold=confidence_threshold
                                                            )[0]

    return (
        results["boxes"].cpu(),
        results["scores"].cpu(),
        results["labels"].cpu()
    )


def run_stage1_inference(
    image_path, 
    processor,
    model,
    device,
    confidence_threshold=0.15, 
    visualize=False,
    category_mapping = {},
    max_data_loss=0.20,
    model_patch_dim = 960, # HEIGHT AND WIDTH CAN CHANGE... ASSUMMED SQUARE
    overlap_height_ratio=0.2,
    overlap_width_ratio=0.2,
    min_canvas_size=480,
    bounding_box_merge_threshold = 0.4, # HOW MUCH THE BOXES SHOULD OVERLAP TO MERGE THEM
    bounding_box_merge_method = "IOS" # "IOS" or "IOU"
):
    """
    Processes an image to detect, classify, and extract bounding boxes.
    Dynamically routes between SAHI Slicing, Standard, and Controlled Magnification.
    """
    # Load image and get dimensions
    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    category_mapping = category_mapping
    categories = list(category_mapping.keys())
    unique_short_categories = list(dict.fromkeys(category_mapping.values()))

    # -------------------------------------------------------------
    # 2. Dynamic Routing Decision
    # -------------------------------------------------------------
    longest_edge = max(width, height)
    if longest_edge > 960:
        data_loss = 1.0 - ((960 / longest_edge) ** 2)
        strategy = "SAHI_SLICED" if data_loss > max_data_loss else "STANDARD"
    elif longest_edge < min_canvas_size:
        strategy = "CONTROLLED_MAGNIFICATION"
    else:
        strategy = "STANDARD"

    raw_predictions = []  # Holds SAHI ObjectPrediction items

    # =============================================================
    # TIER 1: Massive Images -> Modular SAHI Slicing + Full Pass
    # =============================================================
    if strategy == "SAHI_SLICED":
        # Slice image into overlapping 960x960 tiles using SAHI
        slice_result = slice_image(
            image = image,
            slice_height = model_patch_dim,
            slice_width = model_patch_dim,
            overlap_height_ratio = overlap_height_ratio,
            overlap_width_ratio = overlap_width_ratio,
        )
        print(f"[{width}x{height}] Route: SAHI_SLICED ({len(slice_result.images)} tiles + 1 full pass)")

        # Build list of (pil_img, shift_x, shift_y) starting with full image (perform_standard_pred)
        inference_queue = [(image, 0, 0)]
        for slice_np, (shift_x, shift_y) in zip(slice_result.images, slice_result.starting_pixels):
            inference_queue.append((Image.fromarray(slice_np), shift_x, shift_y))

        # Run your working PyTorch code on every slice
        for tile_img, shift_x, shift_y in inference_queue:
            boxes, scores, label_ids = _run_owlv2_pass(tile_img, 
                                                       model=model,
                                                       device=device,
                                                       processor=processor,
                                                       categories= categories, 
                                                       confidence_threshold=confidence_threshold)

            for box, score, label_id in zip(boxes, scores, label_ids):
                matched_prompt = categories[label_id.item()]
                clean_category = category_mapping[matched_prompt]
                cat_id = unique_short_categories.index(clean_category)

                xmin, ymin, xmax, ymax = box.tolist()
                # Shift slice coordinates back to the original image canvas
                s_xmin = max(0.0, min(float(width), xmin + shift_x))
                s_ymin = max(0.0, min(float(height), ymin + shift_y))
                s_xmax = max(0.0, min(float(width), xmax + shift_x))
                s_ymax = max(0.0, min(float(height), ymax + shift_y))

                if s_xmax <= s_xmin or s_ymax <= s_ymin:
                    continue

                raw_predictions.append(
                    ObjectPrediction(
                        bbox=[s_xmin, s_ymin, s_xmax, s_ymax],
                        category_id=cat_id,
                        category_name=clean_category,
                        score=float(score.item()),
                        full_shape=[height, width]
                    )
                )

    # =============================================================
    # TIER 2: Tiny Images -> Controlled Magnification
    # =============================================================
    elif strategy == "CONTROLLED_MAGNIFICATION":
        canvas_w, canvas_h = max(min_canvas_size, width), max(min_canvas_size, height)
        print(f"[{width}x{height}] Route: CONTROLLED_MAGNIFICATION (Canvas: {canvas_w}x{canvas_h})")

        canvas = Image.new("RGB", (canvas_w, canvas_h), color=(128, 128, 128))
        canvas.paste(image, (0, 0))

        boxes, scores, label_ids = _run_owlv2_pass(canvas,  
                                                model=model,
                                                device=device,
                                                processor=processor,
                                                categories= categories, 
                                                confidence_threshold=confidence_threshold)

        for box, score, label_id in zip(boxes, scores, label_ids):
            xmin, ymin, xmax, ymax = box.tolist()
            center_x, center_y = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0

            # Ignore boxes hallucinated in the grey border padding
            if center_x <= width and center_y <= height:
                matched_prompt = categories[label_id.item()]
                clean_category = category_mapping[matched_prompt]
                cat_id = unique_short_categories.index(clean_category)

                s_xmin, s_ymin = max(0.0, xmin), max(0.0, ymin)
                s_xmax, s_ymax = min(float(width), xmax), min(float(height), ymax)

                if s_xmax <= s_xmin or s_ymax <= s_ymin:
                    continue

                raw_predictions.append(
                    ObjectPrediction(
                        bbox=[s_xmin, s_ymin, s_xmax, s_ymax],
                        category_id=cat_id,
                        category_name=clean_category,
                        score=float(score.item()),
                        full_shape=[height, width]
                    )
                )

    # =============================================================
    # TIER 3: Optimal Size Images -> Standard Inference
    # =============================================================
    elif strategy == "STANDARD":
        print(f"[{width}x{height}] Route: STANDARD")
        boxes, scores, label_ids = _run_owlv2_pass(image,
                                                    model=model,
                                                    device=device,
                                                    processor=processor,
                                                    categories= categories, 
                                                    confidence_threshold=confidence_threshold)

        for box, score, label_id in zip(boxes, scores, label_ids):
            matched_prompt = categories[label_id.item()]
            clean_category = category_mapping[matched_prompt]
            cat_id = unique_short_categories.index(clean_category)

            xmin, ymin, xmax, ymax = box.tolist()
            s_xmin, s_ymin = max(0.0, xmin), max(0.0, ymin)
            s_xmax, s_ymax = min(float(width), xmax), min(float(height), ymax)

            if s_xmax <= s_xmin or s_ymax <= s_ymin:
                continue

            raw_predictions.append(
                ObjectPrediction(
                    bbox=[s_xmin, s_ymin, s_xmax, s_ymax],
                    category_id=cat_id,
                    category_name=clean_category,
                    score=float(score.item()),
                    full_shape=[height, width]
                )
            )

    # -------------------------------------------------------------
    # 3. SAHI Non-Maximum Merging (NMM)
    # Merges duplicate boxes from overlapping slices AND merges boxes 
    # where two prompts mapped to the same short category (e.g., "character")
    # -------------------------------------------------------------
    if len(raw_predictions) > 1:
        postprocessor = NMMPostprocess(match_threshold=bounding_box_merge_threshold, 
                                    #    match_metric="IOU", 
                                       match_metric="IOS", 
                                       class_agnostic=False) # FINETUNE THE PARAMETERS
        # postprocessor = GreedyNMMPostprocess(match_threshold=0.7, match_metric="IOS")
        merged_predictions = postprocessor(raw_predictions)
    else:
        merged_predictions = raw_predictions

    # -------------------------------------------------------------
    # 4. Extract, Print, Crop, and Visualize (Your Original Logic)
    # -------------------------------------------------------------
    detections = []
    visualization_img = image.copy() if visualize else None
    draw = ImageDraw.Draw(visualization_img) if visualize else None

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    for obj_pred in merged_predictions:
        clean_category = obj_pred.category.name
        conf_value = float(obj_pred.score.value)

        xmin, ymin, xmax, ymax = map(int, [
                                        obj_pred.bbox.minx,
                                        obj_pred.bbox.miny,
                                        obj_pred.bbox.maxx,
                                        obj_pred.bbox.maxy
                                    ])
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(width, xmax), min(height, ymax)

        if xmax <= xmin or ymax <= ymin:
            continue

        # Print detected object details
        print(
            f"Detected: {clean_category.upper():<12} | "
            f"Conf: {conf_value:.2f} | "
            f"Location: [X:{xmin}, Y:{ymin}, W:{xmax-xmin}, H:{ymax-ymin}]"
        )

        # Extract/Crop the region of interest (ROI)
        cropped_image = image.crop((xmin, ymin, xmax, ymax))

        detections.append({
            "category": clean_category,
            "bbox": [xmin, ymin, xmax, ymax],
            "confidence": conf_value,
            "cropped_img_obj": cropped_image
        })

        # Render bounding boxes dynamically onto visualization canvas if requested
        if visualize:
            draw.rectangle([xmin, ymin, xmax, ymax], outline="cyan", width=3)
            label_text = f"{clean_category} ({conf_value:.2f})"
            draw.rectangle([xmin, max(0, ymin - 15), xmin + 120, ymin], fill="cyan")
            draw.text((xmin + 5, max(0, ymin - 13)), label_text, fill="black", font=font)

    image_metadata = {
        "width": width,
        "height": height,
        "file_size": os.path.getsize(image_path) if os.path.exists(image_path) else 0 
    }

    return image_metadata, detections, visualization_img

# Example Execution Workflow:
if __name__ == "__main__":
    
    config = dotenv_values(".env")
    hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

    # LOAD CATEGORIES 
    category_mapping_file = "./category_mappings.json"
    with open(category_mapping_file, 'r', encoding='utf-8') as file:
        category_mapping = json.load(file)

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

    # --------------------------------
    # --------------------------------
    # --------------------------------
    
    IMAGE_DIR = 'images'
    SAMPLE_IMAGE = "sample12.jpg" 
    CROP_DIR = os.path.join(IMAGE_DIR, 'cropped')
    
    ANNOTATION_DIR = os.path.join(IMAGE_DIR, 'annotations')
        
    # Ensure standard pipeline directories exist locally
    os.makedirs(CROP_DIR, exist_ok=True)
    os.makedirs(ANNOTATION_DIR, exist_ok=True)

    _image_path = os.path.join(IMAGE_DIR, SAMPLE_IMAGE)

    category_mapping_file = "./category_mappings.json"
    with open(category_mapping_file, 'r', encoding='utf-8') as file:
        category_mapping = json.load(file)

    # -------------------------------------------------------------
    # RUNTIME CONTROLS
    # -------------------------------------------------------------
    CONFIDENCE_SLIDER = 0.2   # Adjust this value to filter loose bounding boxes (0.15-0.25)
    VISUALIZE_BOXES_FLAG = True # Toggle TRUE to generate labeled compound overview image
    # -------------------------------------------------------------

    try:
        metadata, objects_found, viz_image = run_stage1_inference(_image_path,
                                                                  confidence_threshold=CONFIDENCE_SLIDER, 
                                                                  visualize=VISUALIZE_BOXES_FLAG,
                                                                  category_mapping=category_mapping,
                                                                  processor = processor,
                                                                  model = model,
                                                                  device = device                                                              
                                                                  )
        
        print(f"\n--- Global Metrics ---")
        print(f"Dimensions: {metadata['width']}x{metadata['height']}")
        
        print(f"\n--- Objects Detected: {len(objects_found)} (Threshold: {CONFIDENCE_SLIDER}) ---")
        for idx, obj in enumerate(objects_found):
            print(f"[{idx}] Label: {obj['category']} | Conf: {obj['confidence']:.2f} | BBox: {obj['bbox']}")
            
            crop_name = f"{os.path.splitext(SAMPLE_IMAGE)[0]}_crop_{idx}_{obj['category']}.png"
            obj["cropped_img_obj"].save(os.path.join(CROP_DIR, crop_name))
            
        if VISUALIZE_BOXES_FLAG and viz_image:
            output_viz_path = os.path.join(ANNOTATION_DIR, f"annotated_{SAMPLE_IMAGE}")
            viz_image.save(output_viz_path)
            print(f"\n[Success] Labeled overview image exported safely to: {output_viz_path}")
            
    except FileNotFoundError:
        print(f"Please verify your source path. Missing image element at target: '{_image_path}'")