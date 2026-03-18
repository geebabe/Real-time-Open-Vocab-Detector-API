import logging
from PIL import Image
import torch
import numpy as np

# Setup logging
logger = logging.getLogger(__name__)

def preprocess_image(image: Image.Image, target_size: int = 1008) -> Image.Image:
    """
    Ensure image is in RGB and resized to target size for DART.
    """
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # DART expects images divisible by 14 (ViT patch size)
    if target_size % 14 != 0:
        target_size = (target_size // 14) * 14
        
    # Maintain aspect ratio? SAM3/DART often uses square padding or direct resize.
    # The demo uses direct resize for the backbone.
    return image.resize((target_size, target_size), Image.Resampling.BILINEAR)

def postprocess_results(results: dict, class_names: list) -> list:
    """
    Convert DART results to API-friendly format.
    """
    formatted_results = []
    scores = results["scores"].cpu().numpy()
    boxes = results["boxes"].cpu().numpy()
    res_class_names = results["class_names"]
    
    for i in range(len(scores)):
        formatted_results.append({
            "label": res_class_names[i],
            "score": float(scores[i]),
            "bbox": boxes[i].tolist()
        })
    return formatted_results
