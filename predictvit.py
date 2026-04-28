"""
Single-image prediction script for the Vision Transformer (ViT) Pipeline.
Fully self-contained — does NOT import from predict.py, train.py, or config.py.

Outputs:
  - Top-1 predicted class name
  - Confidence score for all classes (sorted descending)

Usage:
  python predictvit.py --image_path /path/to/image.jpg --model_path models_vit/vit_b_16.pth
  python predictvit.py --image_path /path/to/image.jpg --model_path models_vit/vit_b_16.pth --model_name vit_b_16
"""

import os
import json
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
from torchvision import models, transforms

from configvit import ViTTrainingConfig, IMAGE_SIZE, MEAN, STD
from preprocessingvit import get_vit_transforms


# ============================================================
# MODEL FACTORY  (standalone copy)
# COPIED FROM: trainvit.py — get_vit_model() (no base_weights / freeze args needed)
# ============================================================

def get_vit_model(model_name: str, num_classes: int) -> nn.Module:
    """
    Build a ViT model for inference (pretrained weights, custom head).
    COPIED FROM: trainvit.py — get_vit_model()
    """
    weight_map = {
        'vit_b_16': (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
        'vit_b_32': (models.vit_b_32, models.ViT_B_32_Weights.IMAGENET1K_V1),
        'vit_l_16': (models.vit_l_16, models.ViT_L_16_Weights.IMAGENET1K_V1),
        'vit_l_32': (models.vit_l_32, models.ViT_L_32_Weights.IMAGENET1K_V1),
    }
    if model_name not in weight_map:
        raise ValueError(f"Unsupported model: {model_name}. "
                         f"Choose from {list(weight_map.keys())}")
    model_fn, weights = weight_map[model_name]
    model = model_fn(weights=weights)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


# ============================================================
# PREDICTION FUNCTION
# COPIED FROM: predict.py — predict() (adapted for ViT transforms and multi-class output)
# ============================================================

def predict(image_path: str, model_path: str, model_name: str = None):
    """
    Run inference on a single image.

    Args:
        image_path: Path to the input image
        model_path: Path to the trained .pth checkpoint
        model_name: ViT variant (inferred from filename if not provided)

    COPIED FROM: predict.py — predict()
    Differences:
      - Uses get_vit_transforms('val') instead of inline transforms
      - Prints full probability distribution for all classes
      - model_name is inferred from the .pth filename if not given
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Load class mapping ---
    # COPIED FROM: predict.py — predict() class mapping section
    mapping_path = os.path.splitext(model_path)[0] + '_class_to_idx.json'
    if not os.path.exists(mapping_path):
        print(f"ERROR: Class mapping file not found at {mapping_path}")
        return
    with open(mapping_path, 'r') as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes  = len(idx_to_class)

    # --- Resolve model name ---
    # COPIED FROM: predict.py — predict() model name inference
    if model_name is None:
        model_name = os.path.basename(os.path.splitext(model_path)[0])
        # Handle stage suffix, e.g. 'vit_b_16_stage2' -> 'vit_b_16'
        for available in ViTTrainingConfig.AVAILABLE_MODELS:
            if model_name.startswith(available):
                model_name = available
                break
    if model_name not in ViTTrainingConfig.AVAILABLE_MODELS:
        print(f"ERROR: Could not resolve model name '{model_name}'.")
        print(f"Please pass --model_name explicitly. "
              f"Available: {ViTTrainingConfig.AVAILABLE_MODELS}")
        return

    # --- Load model ---
    model = get_vit_model(model_name, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # --- Prepare image ---
    # COPIED FROM: predict.py — predict() image preparation section
    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: Could not read image at {image_path}")
        return
    image = cv2.resize(image, IMAGE_SIZE)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    transform   = get_vit_transforms('val')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # --- Inference ---
    with torch.no_grad():
        outputs       = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)[0]
        predicted_idx = outputs.argmax(dim=1).item()

    predicted_class = idx_to_class[predicted_idx]
    confidence      = probabilities[predicted_idx].item()

    # --- Results ---
    print("\n" + "=" * 50)
    print(f"  Image:            {os.path.basename(image_path)}")
    print(f"  Predicted Class:  {predicted_class}")
    print(f"  Confidence:       {confidence:.2%}")
    print("=" * 50)

    # Full probability distribution (sorted descending)
    print("\nAll class probabilities:")
    sorted_classes = sorted(idx_to_class.items(), key=lambda x: probabilities[x[0]].item(), reverse=True)
    for idx, cls in sorted_classes:
        prob = probabilities[idx].item()
        bar  = "█" * int(prob * 30)
        print(f"  {cls:<25} {prob:6.2%}  {bar}")

    return predicted_class, confidence


# ============================================================
# CLI ENTRY POINT
# COPIED FROM: predict.py — __main__ block
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Run ViT inference on a single image.')
    parser.add_argument('--image_path',  type=str, required=True,
                        help='Path to the input image.')
    parser.add_argument('--model_path',  type=str, required=True,
                        help='Path to the trained .pth checkpoint.')
    parser.add_argument('--model_name',  type=str, default=None,
                        choices=ViTTrainingConfig.AVAILABLE_MODELS,
                        help='ViT variant (inferred from filename if omitted).')
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        parser.error(f"image_path not found: {args.image_path}")
    if not os.path.exists(args.model_path):
        parser.error(f"model_path not found: {args.model_path}")

    predict(args.image_path, args.model_path, args.model_name)
