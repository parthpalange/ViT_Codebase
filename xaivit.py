"""
Explainable AI (XAI) module for the Vision Transformer (ViT) Pipeline.
Fully self-contained — does NOT import from xai.py, train.py, or config.py.

Techniques:
  1. Attention Rollout     — ViT-native: rolls multi-head attention across all layers
  2. Grad-CAM++            — gradient-based, hooks on the last encoder LayerNorm
     (COPIED FROM: xai.py — GradCAMPlusPlus, adapted for ViT layer target)

Usage:
  # Single image
  python xaivit.py --image_path img.jpg --model_path models_vit/vit_b_16.pth

  # Batch (folder of class sub-dirs)
  python xaivit.py --test_dir dataset/test --model_path models_vit/vit_b_16.pth
"""

import os
import json
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import models

from configvit import ViTTrainingConfig, IMAGE_SIZE, MEAN, STD
from preprocessingvit import get_vit_transforms


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# MODEL FACTORY  (standalone copy)
# COPIED FROM: trainvit.py — get_vit_model()
# ============================================================

def _build_vit(model_name: str, num_classes: int) -> nn.Module:
    weight_map = {
        'vit_b_16': (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
        'vit_b_32': (models.vit_b_32, models.ViT_B_32_Weights.IMAGENET1K_V1),
        'vit_l_16': (models.vit_l_16, models.ViT_L_16_Weights.IMAGENET1K_V1),
        'vit_l_32': (models.vit_l_32, models.ViT_L_32_Weights.IMAGENET1K_V1),
    }
    if model_name not in weight_map:
        raise ValueError(f"Unsupported model: {model_name}")
    fn, w = weight_map[model_name]
    m = fn(weights=w)
    m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    return m


# ============================================================
# ATTENTION ROLLOUT  (ViT-native — not present in xai.py)
# ============================================================

class AttentionRollout:
    """
    Attention Rollout for torchvision ViT models.
    Rolls attention weights through all encoder layers to produce a
    spatial importance map relative to the [CLS] token.

    Reference: Abnar & Zuidema (2020) — "Quantifying Attention Flow in Transformers"
    """

    def __init__(self, model: nn.Module, discard_ratio: float = 0.9,
                 head_fusion: str = 'mean'):
        """
        Args:
            model:        A torchvision ViT model (eval mode).
            discard_ratio: Fraction of lowest attention values to zero out per layer.
            head_fusion:   How to merge multi-head attention — 'mean', 'max', or 'min'.
        """
        self.model        = model
        self.discard_ratio = discard_ratio
        self.head_fusion  = head_fusion
        self._attentions  = []
        self._hooks       = []
        self._register_hooks()

    def _register_hooks(self):
        """Hook into every MultiheadAttention module in the encoder."""
        for layer in self.model.encoder.layers:
            h = layer.self_attention.register_forward_hook(self._attn_hook)
            self._hooks.append(h)

    def _attn_hook(self, module, input, output):
        # torchvision MultiheadAttention returns (attn_output, attn_weights)
        # when need_weights=True (default). We capture attn_weights.
        if isinstance(output, tuple) and output[1] is not None:
            self._attentions.append(output[1].detach().cpu())

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def __call__(self, input_tensor: torch.Tensor) -> np.ndarray:
        """
        Args:
            input_tensor: [1, 3, H, W] image tensor (preprocessed).

        Returns:
            2-D numpy array (patch_grid × patch_grid) of rolled attention scores,
            normalised to [0, 1]. Resize to image size for overlay.
        """
        self._attentions = []
        self.model.eval()
        with torch.no_grad():
            _ = self.model(input_tensor)

        # Build the rollout matrix
        # Each attention tensor shape: [1, num_heads, num_tokens, num_tokens]
        result = torch.eye(self._attentions[0].shape[-1])  # identity [T, T]

        for attn in self._attentions:
            attn = attn.squeeze(0)  # [heads, T, T]

            if self.head_fusion == 'mean':
                attn_fused = attn.mean(dim=0)
            elif self.head_fusion == 'max':
                attn_fused = attn.max(dim=0).values
            else:
                attn_fused = attn.min(dim=0).values

            # Discard lowest attention values
            flat      = attn_fused.view(-1)
            threshold = flat.kthvalue(int(flat.shape[0] * self.discard_ratio)).values
            attn_fused = torch.where(attn_fused >= threshold,
                                     attn_fused,
                                     torch.zeros_like(attn_fused))

            # Add identity (residual connection) and normalise rows
            attn_fused = attn_fused + torch.eye(attn_fused.shape[0])
            attn_fused = attn_fused / attn_fused.sum(dim=-1, keepdim=True).clamp(min=1e-9)

            result = torch.matmul(attn_fused, result)

        # CLS token row → patch tokens (skip index 0 = CLS itself)
        cls_attn = result[0, 1:]
        num_patches = cls_attn.shape[0]
        grid_size   = int(math.sqrt(num_patches))

        # Reshape to grid
        mask = cls_attn.reshape(grid_size, grid_size).numpy()
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-9)
        return mask


# ============================================================
# GRAD-CAM++  (for ViT)
# COPIED FROM: xai.py — GradCAMPlusPlus (identical implementation)
# Target layer for ViT: last encoder block's first LayerNorm (ln_1)
# ============================================================

class GradCAMPlusPlus:
    """
    Grad-CAM++ for any model layer.
    COPIED FROM: xai.py — GradCAMPlusPlus
    Adapted for ViT: target layer is model.encoder.layers[-1].ln_1
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model       = model
        self.target_layer = target_layer
        self.gradients   = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        # COPIED FROM: xai.py — GradCAMPlusPlus._register_hooks
        def fwd(module, inp, out):
            self.activations = out.detach()

        def bwd(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(fwd)
        self.target_layer.register_backward_hook(bwd)

    def generate(self, input_tensor: torch.Tensor,
                 target_class: int = None) -> np.ndarray:
        """
        Generate a Grad-CAM++ heatmap.
        COPIED FROM: xai.py — GradCAMPlusPlus.generate()

        For ViT the activations are [B, T, C] (token sequence), not [B, C, H, W].
        We skip the CLS token, reshape patch tokens to a grid, and produce a 2-D map.
        """
        self.model.eval()
        with torch.enable_grad():
            input_tensor = input_tensor.clone().requires_grad_(True)
            output = self.model(input_tensor)
            if target_class is None:
                target_class = output.argmax(dim=1).item()
            self.model.zero_grad()
            output[0, target_class].backward(retain_graph=True)

        grads = self.gradients   # [B, T, C]  (ViT token sequence)
        acts  = self.activations # [B, T, C]

        if grads is None or acts is None:
            return np.zeros((14, 14))

        # Grad-CAM++ weight computation
        # COPIED FROM: xai.py — GradCAMPlusPlus.generate()
        grad_2   = grads.pow(2)
        grad_3   = grads.pow(3)
        sum_acts = (acts * grad_3).sum(dim=(1, 2), keepdim=True)
        alpha    = grad_2 / (2 * grad_2 + sum_acts + 1e-10)
        weights  = (alpha * F.relu(grads)).sum(dim=(1, 2), keepdim=True)  # [B,1,1]

        # Weighted sum over channels for each token
        cam = (weights * acts).sum(dim=2).squeeze(0)  # [T]
        cam = F.relu(cam)

        # Drop CLS token, reshape to patch grid
        cam  = cam[1:]  # skip CLS
        n    = cam.shape[0]
        g    = int(math.sqrt(n))
        cam  = cam.reshape(g, g).cpu().numpy()

        # Normalise — COPIED FROM: xai.py
        lo, hi = np.percentile(cam, 2), np.percentile(cam, 98)
        if hi > lo:
            cam = np.clip((cam - lo) / (hi - lo), 0, 1)
        cam = np.power(cam, 0.8)
        return cam


# ============================================================
# UTILITIES
# COPIED FROM: xai.py — overlay_heatmap()
# ============================================================

def overlay_heatmap(image_rgb: np.ndarray, heatmap: np.ndarray,
                    alpha: float = 0.5) -> np.ndarray:
    """
    Blend a heatmap onto an RGB image.
    COPIED FROM: xai.py — overlay_heatmap()
    """
    h, w = image_rgb.shape[:2]
    hm   = cv2.resize(heatmap, (w, h))
    hm_c = cv2.applyColorMap((hm * 255).astype(np.uint8), cv2.COLORMAP_JET)
    hm_c = cv2.cvtColor(hm_c, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image_rgb, 1 - alpha, hm_c, alpha, 0)


def _load_model_and_mapping(model_path: str, model_name: str = None):
    """Load class mapping and model weights. Shared helper."""
    mapping_path = os.path.splitext(model_path)[0] + '_class_to_idx.json'
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"Class mapping not found: {mapping_path}")
    with open(mapping_path) as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes  = len(idx_to_class)

    if model_name is None:
        stem = os.path.basename(os.path.splitext(model_path)[0])
        for avail in ViTTrainingConfig.AVAILABLE_MODELS:
            if stem.startswith(avail):
                model_name = avail
                break
        if model_name is None:
            model_name = ViTTrainingConfig.MODEL_NAME

    model = _build_vit(model_name, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model, model_name, class_to_idx, idx_to_class


def _preprocess_image(image_path: str):
    """Load, resize, and apply ViT val transforms to an image."""
    img_cv = cv2.imread(image_path)
    if img_cv is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    img_cv    = cv2.resize(img_cv, IMAGE_SIZE)
    img_rgb   = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
    transform = get_vit_transforms('val')
    tensor    = transform(img_rgb).unsqueeze(0).to(DEVICE)
    return img_rgb, tensor


# ============================================================
# SINGLE-IMAGE EXPLAINABILITY
# COPIED FROM: xai.py — explain_single_prediction() (structure)
# Extended with Attention Rollout panel (new for ViT)
# ============================================================

def explain_single_prediction(image_path: str, model_path: str,
                               model_name: str = None,
                               output_dir: str = None,
                               true_label: str = None):
    """
    Generate a comprehensive explainability report for one image.

    Outputs:
      - xaivit_<filename>.png  : main report (original | rollout | grad-cam++ | overlay | probs)
      - attn_<filename>.png    : detailed attention rollout at 3 thresholds

    COPIED FROM: xai.py — explain_single_prediction() (report layout and style)
    Extended: adds Attention Rollout column (ViT-native)
    """
    model, model_name, class_to_idx, idx_to_class = _load_model_and_mapping(
        model_path, model_name)
    num_classes = len(idx_to_class)
    img_rgb, tensor = _preprocess_image(image_path)

    # --- Predict ---
    with torch.no_grad():
        out   = model(tensor)
        probs = torch.softmax(out, dim=1)[0]
        pred_idx = out.argmax(dim=1).item()
    pred_class = idx_to_class[pred_idx]
    confidence = probs[pred_idx].item()

    print(f"\n{'='*60}")
    print(f"  Image:      {os.path.basename(image_path)}")
    print(f"  Prediction: {pred_class}  ({confidence:.2%})")
    print(f"{'='*60}")
    for idx in sorted(idx_to_class.keys()):
        print(f"  {idx_to_class[idx]:<25} {probs[idx].item():.4f}")

    # --- Attention Rollout ---
    rollout = AttentionRollout(model, discard_ratio=0.9, head_fusion='mean')
    rollout_map = rollout(tensor)
    rollout.remove_hooks()

    # --- Grad-CAM++ ---
    target_layer = model.encoder.layers[-1].ln_1   # last block LayerNorm
    gcpp  = GradCAMPlusPlus(model, target_layer)
    gcam  = gcpp.generate(tensor, target_class=pred_idx)

    # --- Build report figure ---
    # Layout: 3 rows × 3 cols
    # Row 0-1: original | rollout overlay | gradcam++ overlay
    # Row 2:   probability bar chart | analysis summary
    # COPIED FROM: xai.py — explain_single_prediction() figure layout
    fig = plt.figure(figsize=(18, 11))
    gs  = fig.add_gridspec(3, 3, hspace=0.25, wspace=0.15)
    fig.suptitle(
        f'ViT Explainability Report — {pred_class} ({confidence:.1%})',
        fontsize=17, fontweight='bold', y=0.97
    )

    # Col 0: original image
    ax0 = fig.add_subplot(gs[0:2, 0])
    ax0.imshow(img_rgb)
    ax0.set_title(f"Original\nActual: {true_label or 'Unknown'}", fontsize=12, fontweight='bold')
    ax0.axis('off')

    # Col 1: Attention Rollout overlay (ViT-native, NEW — not in xai.py)
    ax1 = fig.add_subplot(gs[0:2, 1])
    ax1.imshow(overlay_heatmap(img_rgb, rollout_map, alpha=0.55))
    ax1.set_title("Attention Rollout Overlay\n(ViT-native)", fontsize=12,
                  fontweight='bold', color='navy')
    ax1.axis('off')

    # Col 2: Grad-CAM++ overlay
    ax2 = fig.add_subplot(gs[0:2, 2])
    ax2.imshow(overlay_heatmap(img_rgb, gcam, alpha=0.55))
    ax2.set_title(f"Grad-CAM++ Overlay\nPred: {pred_class}", fontsize=12,
                  fontweight='bold', color='darkred')
    ax2.axis('off')

    # Row 2, cols 0-1: probability bars
    # COPIED FROM: xai.py — explain_single_prediction() bar chart section
    ax3 = fig.add_subplot(gs[2, 0:2])
    classes    = [idx_to_class[i] for i in range(num_classes)]
    conf_vals  = [probs[i].item() for i in range(num_classes)]
    bar_colors = ['#2ecc71' if c == pred_class else '#3498db' for c in classes]
    bars = ax3.barh(classes, conf_vals, color=bar_colors,
                    edgecolor='black', linewidth=1.5, height=0.55)
    for bar, v in zip(bars, conf_vals):
        ax3.text(v + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{v:.1%}', va='center', fontweight='bold', fontsize=10)
    ax3.set_xlabel('Confidence Score', fontsize=11)
    ax3.set_title('Model Confidence per Class', fontsize=13, fontweight='bold')
    ax3.set_xlim(0, 1.15)
    ax3.grid(axis='x', alpha=0.25, linestyle='--')

    # Row 2, col 2: analysis summary
    # COPIED FROM: xai.py — explain_single_prediction() stats text box
    ax4 = fig.add_subplot(gs[2, 2])
    ax4.axis('off')
    sorted_vals  = sorted(conf_vals, reverse=True)
    second_best  = classes[conf_vals.index(sorted_vals[1])] if len(sorted_vals) > 1 else '-'
    second_conf  = sorted_vals[1] if len(sorted_vals) > 1 else 0.0
    roll_spread  = float(np.std(rollout_map))
    roll_hot_pct = float(np.sum(rollout_map > 0.7) / rollout_map.size * 100)
    gcam_spread  = float(np.std(gcam))
    stats = (
        f"ANALYSIS SUMMARY\n"
        f"{'─'*22}\n"
        f"Prediction:   {pred_class}\n"
        f"Confidence:   {confidence:.1%}\n\n"
        f"Attention Rollout:\n"
        f"  Spread (std): {roll_spread:.3f}\n"
        f"  Hot area:     {roll_hot_pct:.1f}%\n\n"
        f"Grad-CAM++:\n"
        f"  Spread (std): {gcam_spread:.3f}\n\n"
        f"Runner-up:\n"
        f"  {second_best}: {second_conf:.1%}"
    )
    ax4.text(0.02, 0.95, stats, transform=ax4.transAxes, fontsize=9.5,
             va='top', fontfamily='monospace',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.6))

    if output_dir is None:
        output_dir = os.path.dirname(model_path) or '.'
    os.makedirs(output_dir, exist_ok=True)

    base     = os.path.splitext(os.path.basename(image_path))[0]
    out_path = os.path.join(output_dir, f'xaivit_{base}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Report saved → {out_path}")

    # --- Detailed Attention Rollout at 3 thresholds ---
    # COPIED FROM: xai.py — explain_single_prediction() detailed attention section
    fig2, axes2 = plt.subplots(2, 3, figsize=(18, 10))
    fig2.suptitle(f'Detailed Attention Rollout — {pred_class}',
                  fontsize=15, fontweight='bold')
    for col, thr in enumerate([0.25, 0.5, 0.75]):
        masked = np.where(rollout_map > thr, rollout_map, 0)
        axes2[0, col].imshow(masked, cmap='hot')
        axes2[0, col].set_title(f'Rollout threshold > {thr}', fontsize=11, fontweight='bold')
        axes2[0, col].axis('off')
        axes2[1, col].imshow(overlay_heatmap(img_rgb, masked, alpha=0.6))
        axes2[1, col].set_title(f'Overlay threshold > {thr}', fontsize=11, fontweight='bold')
        axes2[1, col].axis('off')
    attn_path = os.path.join(output_dir, f'attn_{base}.png')
    fig2.savefig(attn_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ✓ Attention map saved → {attn_path}")


# ============================================================
# BATCH EXPLAIN
# COPIED FROM: xai.py — batch_explain() (adapted for ViT)
# ============================================================

def batch_explain(test_dir: str, model_path: str,
                  model_name: str = None,
                  output_dir: str = None,
                  num_samples_per_class: int = 2):
    """
    Generate explainability reports for N images per class in a folder.
    COPIED FROM: xai.py — batch_explain()
    """
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(model_path) or '.', 'xai_outputs')
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nGenerating batch ViT XAI reports from: {test_dir}")

    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    for class_name in sorted(os.listdir(test_dir)):
        class_dir = os.path.join(test_dir, class_name)
        if not os.path.isdir(class_dir):
            continue
        print(f"\nClass: {class_name}")
        imgs = [f for f in os.listdir(class_dir) if f.lower().endswith(valid_exts)]
        for img_file in imgs[:num_samples_per_class]:
            img_path = os.path.join(class_dir, img_file)
            label    = img_file.split('Actual_')[1].split('_Pred')[0] \
                       if 'Actual_' in img_file else class_name
            try:
                explain_single_prediction(img_path, model_path, model_name,
                                          output_dir, true_label=label)
            except Exception as e:
                print(f"  ✗ {img_file}: {e}")


# ============================================================
# CLI ENTRY POINT
# COPIED FROM: xai.py — __main__ block (adapted for ViT)
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Explainable AI (XAI) for Vision Transformer (ViT) models.')
    parser.add_argument('--image_path',   type=str, default=None,
                        help='Path to a single image.')
    parser.add_argument('--test_dir',     type=str, default=None,
                        help='Folder with class sub-dirs for batch explain.')
    parser.add_argument('--model_path',   type=str, required=True,
                        help='Path to the trained .pth checkpoint.')
    parser.add_argument('--model_name',   type=str, default=None,
                        choices=ViTTrainingConfig.AVAILABLE_MODELS)
    parser.add_argument('--output_dir',   type=str, default=None)
    parser.add_argument('--num_samples',  type=int, default=2,
                        help='Images per class in batch mode.')
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        parser.error(f"model_path not found: {args.model_path}")

    if args.image_path:
        if not os.path.exists(args.image_path):
            parser.error(f"image_path not found: {args.image_path}")
        label = os.path.basename(os.path.dirname(args.image_path))
        explain_single_prediction(args.image_path, args.model_path,
                                  args.model_name, args.output_dir,
                                  true_label=label)
    elif args.test_dir:
        if not os.path.isdir(args.test_dir):
            parser.error(f"test_dir not found: {args.test_dir}")
        batch_explain(args.test_dir, args.model_path,
                      args.model_name, args.output_dir, args.num_samples)
    else:
        parser.error("Provide either --image_path or --test_dir.")
