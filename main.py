import torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from PIL import Image, ImageDraw, ImageFont
import json
import os
import gc, sys
from dotenv import dotenv_values

# Modular SAHI imports
from sahi.slicing import slice_image
from sahi.prediction import ObjectPrediction
from sahi.postprocess.combine import NMMPostprocess,GreedyNMMPostprocess 

config = dotenv_values(".env")
hf_custom_cache_dir = config.get('HF_CUSTOM_CACHE')

# LOAD CATEGORIES 
category_mapping_file = "./category_mappings.json"
with open(category_mapping_file, 'r', encoding='utf-8') as file:
    category_mapping = json.load(file)

# Force local GPU execution if available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")


# 1. Initialize the OWLv2 Model and Processor
MODEL_ID = "google/owlv2-base-patch16-ensemble"
processor = AutoProcessor.from_pretrained(MODEL_ID,
                                          cache_dir=hf_custom_cache_dir)

model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID,
                                                            cache_dir=hf_custom_cache_dir).to(device)
model.eval()