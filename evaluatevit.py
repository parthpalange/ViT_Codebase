"""
Evaluation script for the Vision Transformer (ViT) Pipeline.
Fully self-contained — does NOT import from evaluate.py, train.py, or config.py.

Outputs per split (train / val / test):
  - Classification report  (.txt + .png table)
  - Confusion matrix        (.png heatmap)
  - Error analysis CSV      (FP, FN, Precision, Recall per class)
  - Misclassified samples   (saved as images)
  - Per-class prediction grid (.png)

Usage:
  python evaluatevit.py --data_dir /path/to/dataset/test --model_path models_vit/vit_b_16.pth
  python evaluatevit.py --data_dir /path/to/dataset/test --model_path models_vit/vit_b_16.pth --model_name vit_b_16
"""

import os
import json
import argparse
from collections import defaultdict

import torch
import torch.nn as nn
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from torchvision import models
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix

from configvit import ViTTrainingConfig, MEAN, STD
from preprocessingvit import get_vit_transforms


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATASET
# COPIED FROM: train.py — PlantDiseaseDataset (identical logic, renamed)
# ============================================================

class ViTDataset(Dataset):
    """Folder-based image dataset. COPIED FROM: train.py — PlantDiseaseDataset"""

    def __init__(self, data_dir, transform=None):
        self.data_dir     = data_dir
        self.transform    = transform
        self.classes      = sorted(os.listdir(data_dir))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for i, c in enumerate(self.classes)}
        self.samples      = self._make_dataset()

    def _make_dataset(self):
        samples = []
        for cls in self.classes:
            d = os.path.join(self.data_dir, cls)
            if not os.path.isdir(d):
                continue
            for root, _, fnames in sorted(os.walk(d)):
                for fname in sorted(fnames):
                    samples.append((os.path.join(root, fname), self.class_to_idx[cls]))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(img)
        return img, target


# ============================================================
# MODEL FACTORY  (standalone copy — no import from trainvit.py)
# COPIED FROM: trainvit.py — get_vit_model()
# ============================================================

def get_vit_model(model_name: str, num_classes: int) -> nn.Module:
    """
    Build a ViT model and replace the classification head.
    COPIED FROM: trainvit.py — get_vit_model()
    """
    weight_map = {
        'vit_b_16': (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
        'vit_b_32': (models.vit_b_32, models.ViT_B_32_Weights.IMAGENET1K_V1),
        'vit_l_16': (models.vit_l_16, models.ViT_L_16_Weights.IMAGENET1K_V1),
        'vit_l_32': (models.vit_l_32, models.ViT_L_32_Weights.IMAGENET1K_V1),
    }
    if model_name not in weight_map:
        raise ValueError(f"Unsupported model: {model_name}")
    model_fn, weights = weight_map[model_name]
    model = model_fn(weights=weights)
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


# ============================================================
# REPORT UTILITIES
# COPIED FROM: evaluate.py — save_classification_report_image()
# ============================================================

def save_classification_report_image(report_dict, class_names, output_path, font_size=20):
    """Render classification report as a table image. COPIED FROM: evaluate.py"""
    fig, ax = plt.subplots(figsize=(12, len(class_names) * 0.6 + 3))
    ax.axis("off")
    headers    = ["precision", "recall", "f1-score", "support"]
    table_data = [
        [f"{report_dict[cls]['precision']:.3f}",
         f"{report_dict[cls]['recall']:.3f}",
         f"{report_dict[cls]['f1-score']:.3f}",
         int(report_dict[cls]['support'])]
        for cls in class_names
    ]
    table = ax.table(cellText=table_data, rowLabels=class_names,
                     colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(font_size)
    table.scale(1, 1.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def save_misclassified_samples(misclassified_data, idx_to_class, output_dir, max_images=50):
    """Save misclassified images to disk. COPIED FROM: evaluate.py"""
    os.makedirs(output_dir, exist_ok=True)
    mean_t = torch.tensor(MEAN).view(3, 1, 1)
    std_t  = torch.tensor(STD).view(3, 1, 1)
    for i, (img, gt, pr) in enumerate(misclassified_data[:max_images]):
        img = img * std_t + mean_t
        img = img.permute(1, 2, 0).numpy()
        img = np.clip(img * 255, 0, 255).astype(np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        fname = f"err_{i}_Actual_{idx_to_class[gt]}_Pred_{idx_to_class[pr]}.jpg"
        cv2.imwrite(os.path.join(output_dir, fname), img)


def visualize_predictions(model, loader, idx_to_class, output_dir,
                           num_samples_per_class=4):
    """
    Save a grid of sample predictions per class.
    COPIED FROM: evaluate.py — visualize_predictions()
    """
    images_by_class = defaultdict(list)
    for images, labels in loader:
        for i in range(len(labels)):
            images_by_class[labels[i].item()].append(images[i])

    num_classes = len(images_by_class)
    if num_classes == 0:
        return

    fig, axes = plt.subplots(
        nrows=num_classes, ncols=num_samples_per_class,
        figsize=(num_samples_per_class * 3, num_classes * 3.5)
    )
    if num_classes == 1:
        axes = [axes]

    mean_t = torch.tensor(MEAN).view(3, 1, 1)
    std_t  = torch.tensor(STD).view(3, 1, 1)

    for row, cls in enumerate(sorted(images_by_class.keys())):
        samples = images_by_class[cls][:num_samples_per_class]
        batch   = torch.stack(samples).to(DEVICE)
        with torch.no_grad():
            preds = torch.argmax(model(batch), 1)

        for col in range(len(samples)):
            ax  = axes[row][col] if num_classes > 1 else axes[col]
            img = samples[col].cpu() * std_t + mean_t
            img = img.permute(1, 2, 0).clamp(0, 1)
            ax.imshow(img)
            ax.axis("off")
            color = "green" if preds[col].item() == cls else "red"
            ax.set_title(
                f"Pred: {idx_to_class[preds[col].item()]}\nActual: {idx_to_class[cls]}",
                color=color, fontsize=9
            )

    split_name = os.path.basename(os.path.normpath(loader.dataset.data_dir))
    out_path = os.path.join(output_dir, f"{split_name}_class_predictions.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# ============================================================
# MAIN EVALUATE FUNCTION
# COPIED FROM: evaluate.py — evaluate() (adapted for ViT)
# ============================================================

def evaluate(data_dir: str, model_name: str, model_path: str):
    """
    Run full evaluation on a dataset split.

    Args:
        data_dir:   Path to a split folder (e.g., .../test)
        model_name: ViT variant name (e.g., 'vit_b_16')
        model_path: Path to the trained .pth checkpoint

    COPIED FROM: evaluate.py — evaluate()
    """
    split_name = os.path.basename(os.path.normpath(data_dir))
    output_dir = os.path.join(os.path.splitext(model_path)[0], "eval", split_name)
    os.makedirs(output_dir, exist_ok=True)

    # --- Load class mapping ---
    mapping_path = os.path.splitext(model_path)[0] + "_class_to_idx.json"
    if not os.path.exists(mapping_path):
        print(f"ERROR: Class mapping not found at {mapping_path}")
        return
    with open(mapping_path) as f:
        class_to_idx = json.load(f)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    class_names  = [idx_to_class[i] for i in range(len(idx_to_class))]

    # --- Dataset & loader ---
    transform = get_vit_transforms('val')
    dataset   = ViTDataset(data_dir, transform=transform)
    loader    = DataLoader(dataset, batch_size=ViTTrainingConfig.BATCH_SIZE, shuffle=False)

    # --- Model ---
    model = get_vit_model(model_name, len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # --- Inference ---
    all_preds, all_labels = [], []
    misclassified_data    = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            mask = preds != labels
            if mask.any():
                for img, gt, pr in zip(images[mask], labels[mask], preds[mask]):
                    misclassified_data.append((img.cpu(), gt.item(), pr.item()))

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- Classification Report ---
    # COPIED FROM: evaluate.py — evaluate() report section
    report_text = classification_report(all_labels, all_preds,
                                        target_names=class_names, digits=4)
    report_dict = classification_report(all_labels, all_preds,
                                        target_names=class_names, output_dict=True)

    txt_path = os.path.join(output_dir, f"classification_report_{split_name}.txt")
    with open(txt_path, "w") as f:
        f.write(report_text)
    print(f"Classification report saved → {txt_path}")

    img_path = os.path.join(output_dir, f"classification_report_{split_name}.png")
    save_classification_report_image(report_dict, class_names, img_path, font_size=22)
    print(f"Report image saved → {img_path}")

    # --- Confusion Matrix ---
    # COPIED FROM: evaluate.py — evaluate() confusion matrix section
    cm    = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)

    plt.figure(figsize=(max(8, len(class_names) * 1.5), max(6, len(class_names) * 1.2)))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", annot_kws={"size": 13})
    plt.title(f"Confusion Matrix — {split_name}", fontsize=16)
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, f"confusion_matrix_{split_name}.png")
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Confusion matrix saved → {cm_path}")

    # --- Error Metrics CSV ---
    # COPIED FROM: evaluate.py — evaluate() error metrics section
    error_metrics = []
    for i, cls in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        error_metrics.append({
            "Class":           cls,
            "False Positives": fp,
            "False Negatives": fn,
            "Precision":       tp / (tp + fp) if (tp + fp) else 0,
            "Recall":          tp / (tp + fn) if (tp + fn) else 0,
        })
    csv_path = os.path.join(output_dir, f"error_analysis_metrics_{split_name}.csv")
    pd.DataFrame(error_metrics).to_csv(csv_path, index=False)
    print(f"Error metrics saved → {csv_path}")

    # --- Misclassified Samples ---
    save_misclassified_samples(
        misclassified_data, idx_to_class,
        os.path.join(output_dir, "misclassified")
    )

    # --- Prediction Visualization Grid ---
    visualize_predictions(model, loader, idx_to_class, output_dir)

    print(f"\nEvaluation complete. All outputs in: {output_dir}")


# ============================================================
# CLI ENTRY POINT
# COPIED FROM: evaluate.py — __main__ block
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained ViT model.")
    parser.add_argument("--data_dir",   required=True,
                        help="Path to dataset split folder (e.g., .../test)")
    parser.add_argument("--model_name", default=ViTTrainingConfig.MODEL_NAME,
                        choices=ViTTrainingConfig.AVAILABLE_MODELS)
    parser.add_argument("--model_path", required=True,
                        help="Path to the trained .pth checkpoint")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        parser.error(f"data_dir does not exist: {args.data_dir}")
    if not os.path.exists(args.model_path):
        parser.error(f"model_path not found: {args.model_path}")

    evaluate(args.data_dir, args.model_name, args.model_path)
