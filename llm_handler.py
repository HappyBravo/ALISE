import torch
from transformers import pipeline

class LLMHandler:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        # Using a highly capable local Instruct model for semantic structuring
        self.pipe = pipeline(
            "text-generation", 
            model="meta-llama/Meta-Llama-3-8B-Instruct", 
            device=self.device, 
            model_kwargs={"torch_dtype": torch.bfloat16}
        )

    def clean_tags(self, raw_description):
        prompt = f"Convert the following scene description into a clean JSON list of descriptive tags. Description: {raw_description}"
        result = self.pipe(prompt, max_new_tokens=50, return_full_text=False)
        return result[0]['generated_text']