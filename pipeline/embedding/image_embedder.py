import gc
import logging
import traceback
from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


SIGLIP2_PRESETS: Dict[str, str] = {
    "large": "google/siglip2-large-patch16-384",  # 1024-D (~1.68 GB VRAM in fp16)
    "base": "google/siglip2-base-patch16-384",    # 768-D  (~0.74 GB VRAM in fp16)
}


class ImageEmbedder:
    """
    Dedicated Multimodal Embedding Module using SigLIP 2 (< 2 GB VRAM in fp16).
    Supports:
      - 'large' -> 'google/siglip2-large-patch16-384' (1024-D, default)
      - 'base'  -> 'google/siglip2-base-patch16-384'  (768-D, low-VRAM / constrained devices)
    """

    def __init__(self,
                 model_id: str = "google/siglip2-large-patch16-384",
                 hf_cache_dir: Optional[str] = None,
                 device: str = "cuda",
                 use_fp16: bool = True,
                 auto_fallback_to_base: bool = False):
        self.hf_cache_dir = hf_cache_dir

        target_device = "cuda" if device in ("cuda", "gpu") and torch.cuda.is_available() else "cpu"
        self.device = torch.device(target_device)
        self.dtype = torch.float16 if (use_fp16 and self.device.type == "cuda") else torch.float32

        resolved_id = self._resolve_model_id(model_id)
        if auto_fallback_to_base and resolved_id == SIGLIP2_PRESETS["large"]:
            if not self._has_enough_vram(min_free_mb=2048.0):
                logger.warning("Low GPU VRAM or CPU mode detected; falling back to SigLIP 2 'base' (768-D).")
                resolved_id = SIGLIP2_PRESETS["base"]

        self.model_id = resolved_id
        self.model = None
        self.processor = None

        logger.info(f"Initializing ImageEmbedder ({self.model_id}) on {self.device} ({self.dtype})")
        self.load_model()

    @staticmethod
    def _resolve_model_id(model_id_or_preset: str) -> str:
        key = (model_id_or_preset or "large").strip().lower()
        return SIGLIP2_PRESETS.get(key, model_id_or_preset)

    def _has_enough_vram(self, min_free_mb: float = 2048.0) -> bool:
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return False
        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
            return (free_bytes / (1024 ** 2)) >= min_free_mb
        except Exception:
            return True

    def load_model(self) -> None:
        """Loads SigLIP 2 processor and model weights directly in target dtype."""
        try:
            try:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    cache_dir=self.hf_cache_dir,
                    local_files_only=True
                )
            except Exception:
                self.processor = AutoProcessor.from_pretrained(
                    self.model_id,
                    cache_dir=self.hf_cache_dir
                )

            # Loads SigLIP 2 directly in float16 with 
            # low_cpu_mem_usage=True, 
            # torch_dtype=self.dtype, and 
            # local_files_only=True (with fallback)
            # so it avoids a 3.5 GB CPU RAM spike.

            load_kwargs = {
                "cache_dir": self.hf_cache_dir,
                "torch_dtype": self.dtype,
                "low_cpu_mem_usage": True,
            }
            try:
                model = AutoModel.from_pretrained(
                    self.model_id,
                    local_files_only=True,
                    **load_kwargs
                )
            except Exception:
                model = AutoModel.from_pretrained(
                    self.model_id,
                    **load_kwargs
                )

            self.model = model.to(self.device).eval()
            logger.info("ImageEmbedder loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load ImageEmbedder ({self.model_id}): {e}")
            self.release_vram()
            raise e

    def release_vram(self) -> None:
        """Unloads model weights and clears CUDA cache safely on Windows & Linux."""
        try:
            logger.info("Releasing ImageEmbedder VRAM...")
            if hasattr(self, "model") and self.model is not None:
                del self.model
                self.model = None
            if hasattr(self, "processor") and self.processor is not None:
                del self.processor
                self.processor = None

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("ImageEmbedder VRAM release complete.")
        except Exception as e:
            logger.error(f"Error releasing ImageEmbedder VRAM: {e}")
            logger.debug(traceback.format_exc())

    @staticmethod
    def _to_rgb_pil(image_input: Union[str, Image.Image]) -> Image.Image:
        if isinstance(image_input, str):
            with Image.open(image_input) as img:
                return img.convert("RGB")
        if isinstance(image_input, Image.Image):
            return image_input if image_input.mode == "RGB" else image_input.convert("RGB")
        raise TypeError("Expected file path (str) or PIL.Image.Image.")

    def embed_image(self,
                    image_input: Union[str, Image.Image],
                    include_mirror: bool = False) -> List[float]:
        """
        Extracts an L2-normalized embedding for a single image or crop.
        When include_mirror=True (search mode), averages original + horizontally mirrored
        embeddings before normalizing for flip/edit invariance.
        """
        if self.model is None or self.processor is None:
            raise RuntimeError("ImageEmbedder is not loaded. Call load_model() first.")

        try:
            rgb_img = self._to_rgb_pil(image_input)
            batch_imgs = [rgb_img, ImageOps.mirror(rgb_img)] if include_mirror else [rgb_img]

            inputs = self.processor(images=batch_imgs, return_tensors="pt")
            inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}
            if self.dtype == torch.float16 and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

            with torch.inference_mode():
                features = self.model.get_image_features(**inputs)
                if not isinstance(features, torch.Tensor):
                    features = features.pooler_output
                features = F.normalize(features.float(), p=2, dim=-1)

                if include_mirror:
                    pooled = F.normalize(features.mean(dim=0, keepdim=True), p=2, dim=-1)
                else:
                    pooled = features

                return pooled.squeeze(0).cpu().tolist()

        except Exception as e:
            logger.error(f"Image embedding failed: {e}")
            logger.debug(traceback.format_exc())
            return []

    def embed_images_batch(self,
                           images: List[Union[str, Image.Image]],
                           batch_size: int = 16,
                           include_mirror: bool = False) -> List[List[float]]:
        """Batch-embeds multiple images or crops efficiently while keeping peak VRAM bounded."""
        if self.model is None or self.processor is None:
            raise RuntimeError("ImageEmbedder is not loaded. Call load_model() first.")
        if not images:
            return []

        if include_mirror:
            return [self.embed_image(im, include_mirror=True) for im in images]

        all_vectors: List[List[float]] = []
        try:
            for start in range(0, len(images), batch_size):
                chunk_raw = images[start:start + batch_size]
                chunk = [self._to_rgb_pil(im) for im in chunk_raw]
                inputs = self.processor(images=chunk, return_tensors="pt")
                inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}
                if self.dtype == torch.float16 and "pixel_values" in inputs:
                    inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

                with torch.inference_mode():
                    features = self.model.get_image_features(**inputs)
                    if not isinstance(features, torch.Tensor):
                        features = features.pooler_output
                    features = F.normalize(features.float(), p=2, dim=-1)
                    all_vectors.extend(features.cpu().tolist())

                del inputs, features, chunk

            return all_vectors

        except Exception as e:
            logger.error(f"Batch image embedding failed: {e}")
            logger.debug(traceback.format_exc())
            return [[] for _ in images]

    def embed_text(self, text: str) -> List[float]:
        """Extracts an L2-normalized text embedding in SigLIP 2's shared image-text space."""
        if self.model is None or self.processor is None or not text or not text.strip():
            return []

        try:
            clean_text = text.strip().lower()
            inputs = self.processor(
                text=[clean_text],
                padding="max_length",
                max_length=64,
                truncation=True,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device, non_blocking=True) for k, v in inputs.items()}

            with torch.inference_mode():
                features = self.model.get_text_features(**inputs)
                if not isinstance(features, torch.Tensor):
                    features = features.pooler_output
                features = F.normalize(features.float(), p=2, dim=-1)
                return features.squeeze(0).cpu().tolist()

        except Exception as e:
            logger.error(f"Text embedding failed for '{text}': {e}")
            logger.debug(traceback.format_exc())
            return []

    def __del__(self):
        self.release_vram()