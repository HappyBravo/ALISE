import torch
from transformers import CLIPProcessor, CLIPTextModelWithProjection

class NLPHandler:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_text = CLIPTextModelWithProjection.from_pretrained("openai/clip-vit-base-patch32").to(self.device)

    def vectorize_text(self, text_query):
        inputs = self.clip_processor(text=text_query, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            outputs = self.clip_text(**inputs)
            text_embed = outputs.text_embeds[0].cpu().numpy().tolist()
        return text_embed