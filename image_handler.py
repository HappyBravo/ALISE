import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection, CLIPProcessor, CLIPVisionModelWithProjection

class ImageHandler:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Open Vocabulary Object Detector
        self.detector_processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
        self.detector_model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(self.device)
        
        # CLIP Vision Encoder
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_vision = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(self.device)

    def extract_global_vector(self, image_path):
        image = Image.open(image_path).convert("RGB")
        inputs = self.clip_processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.clip_vision(**inputs)
            global_embed = outputs.image_embeds[0].cpu().numpy().tolist()
        return global_embed, image.width, image.height, image

    def detect_and_crop(self, image, target_categories=["character", "person", "scenery", "automobile"]):
        inputs = self.detector_processor(text=[target_categories], images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.detector_model(**inputs)
        
        target_sizes = torch.tensor([image.size[::-1]])
        results = self.detector_processor.post_process_object_detection(outputs, target_sizes=target_sizes, threshold=0.2)[0]
        
        detections = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            box = [round(i, 2) for i in box.tolist()]
            category = target_categories[label.item()]
            
            cropped_img = image.crop((box[0], box[1], box[2], box[3]))
            crop_inputs = self.clip_processor(images=cropped_img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                crop_outputs = self.clip_vision(**crop_inputs)
                local_embed = crop_outputs.image_embeds[0].cpu().numpy().tolist()
                
            detections.append({
                "category": category,
                "bbox": box,
                "confidence": round(score.item(), 3),
                "local_vector": local_embed
            })
        return detections