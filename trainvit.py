"""
Training script for the Vision Transformer (ViT) Pipeline.
Fully self-contained — does NOT import from train.py or config.py.

Supports all 4 torchvision ViT variants:
  vit_b_16 | vit_b_32 | vit_l_16 | vit_l_32

Two-stage training:
  Stage 1 (Warmup)    — backbone frozen, only classification head trained
  Stage 2 (Fine-Tune) — top encoder block(s) + head unfrozen, lower LR

Usage:
  python trainvit.py --data_dir /path/to/processed_dataset_vit
  python trainvit.py --data_dir /path/to/dataset --model_name vit_l_16 --epochs 20
"""

import os
import json
import shutil
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import cv2

from configvit import ViTTrainingConfig
from preprocessingvit import get_vit_transforms


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# ============================================================
# DATASET
# COPIED FROM: train.py — class PlantDiseaseDataset (identical logic)
# ============================================================

class ViTDataset(Dataset):
    """
    Folder-based image dataset for ViT training.
    Expects structure: root/<class_name>/<image_file>

    COPIED FROM: train.py — PlantDiseaseDataset
    """

    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.classes      = sorted(os.listdir(data_dir))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.idx_to_class = {i: c for i, c in enumerate(self.classes)}
        self.samples      = self._make_dataset()

    def _make_dataset(self):
        # COPIED FROM: train.py — PlantDiseaseDataset._make_dataset
        samples = []
        for target_class in self.classes:
            target_dir = os.path.join(self.data_dir, target_class)
            if not os.path.isdir(target_dir):
                continue
            for root, _, fnames in sorted(os.walk(target_dir)):
                for fname in sorted(fnames):
                    samples.append((os.path.join(root, fname),
                                    self.class_to_idx[target_class]))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # COPIED FROM: train.py — PlantDiseaseDataset.__getitem__
        path, target = self.samples[idx]
        img = cv2.imread(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform:
            img = self.transform(img)
        return img, target


# ============================================================
# MODEL FACTORY
# COPIED FROM: train.py — get_model() adapted for ViT variants only
# ============================================================

def get_vit_model(model_name: str, num_classes: int,
                  base_weights_path: str = None,
                  freeze_until: str = None) -> nn.Module:
    """
    Build and configure a torchvision ViT model.

    Args:
        model_name:        One of ViTTrainingConfig.AVAILABLE_MODELS
        num_classes:       Number of output classes
        base_weights_path: Optional path to a .pth file with custom weights
        freeze_until:      Prefix of the first layer to keep trainable;
                           all layers before it are frozen

    Returns:
        Configured nn.Module ready for training

    COPIED FROM: train.py — get_model() (ViT branches only)
    """
    # --- 1. Load pretrained weights ---
    weight_map = {
        'vit_b_16': (models.vit_b_16, models.ViT_B_16_Weights.IMAGENET1K_V1),
        'vit_b_32': (models.vit_b_32, models.ViT_B_32_Weights.IMAGENET1K_V1),
        'vit_l_16': (models.vit_l_16, models.ViT_L_16_Weights.IMAGENET1K_V1),
        'vit_l_32': (models.vit_l_32, models.ViT_L_32_Weights.IMAGENET1K_V1),
    }
    if model_name not in weight_map:
        raise ValueError(f"Model '{model_name}' not supported. "
                         f"Choose from: {list(weight_map.keys())}")

    model_fn, weights = weight_map[model_name]
    model = model_fn(weights=weights)

    # --- 2. Load custom base weights (optional) ---
    if base_weights_path:
        print(f"Loading custom base weights from: {base_weights_path}")
        model.load_state_dict(torch.load(base_weights_path,
                                          map_location='cpu'), strict=False)

    # --- 3. Freeze layers up to freeze_until ---
    # COPIED FROM: train.py — get_model() freeze logic
    if freeze_until:
        print(f"Freezing layers until (and including): {freeze_until}")
        freezing = True
        for name, param in model.named_parameters():
            if name.startswith(freeze_until):
                freezing = False
            param.requires_grad = not freezing

    # --- 4. Replace classification head ---
    # COPIED FROM: train.py — get_model() ViT head replacement
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    return model


# ============================================================
# TRAINING LOOP
# COPIED FROM: train.py — train_model_stage() (identical logic)
# ============================================================

def train_model_stage(model, train_loader, val_loader,
                      epochs, lr, model_path, model_dir, stage_name):
    """
    Run one training stage (warmup or fine-tuning).

    Saves the best checkpoint (by val accuracy).
    Applies early stopping and StepLR scheduling.
    Plots and saves a loss curve after the stage completes.

    COPIED FROM: train.py — train_model_stage()
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=ViTTrainingConfig.LR_SCHEDULER_STEP_SIZE,
        gamma=ViTTrainingConfig.LR_SCHEDULER_GAMMA
    )

    best_val_loss = float('inf')
    best_val_acc  = 0.0
    epochs_no_improve = 0
    train_loss_history, val_loss_history = [], []

    print(f"Starting {stage_name} — lr={lr}, epochs={epochs}")

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        epoch_loss = running_loss / len(train_loader.dataset)
        train_loss_history.append(epoch_loss)

        # --- Validate ---
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                total   += labels.size(0)
                correct += (preds == labels).sum().item()

        val_epoch_loss = val_loss / len(val_loader.dataset)
        val_acc        = correct / total
        val_loss_history.append(val_epoch_loss)

        print(f"[{stage_name}] Epoch {epoch+1}/{epochs} | "
              f"Train Loss: {epoch_loss:.4f} | "
              f"Val Loss: {val_epoch_loss:.4f} | "
              f"Val Acc: {val_acc:.4f}")

        scheduler.step()

        # Save best checkpoint
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_path)
            print(f"  ✓ Best model saved → {model_path}  (acc={best_val_acc:.4f})")

        # Early stopping
        if ViTTrainingConfig.APPLY_EARLY_STOPPING:
            if val_epoch_loss < best_val_loss - ViTTrainingConfig.EARLY_STOPPING_MIN_DELTA:
                best_val_loss     = val_epoch_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                print(f"  Early stopping counter: "
                      f"{epochs_no_improve}/{ViTTrainingConfig.EARLY_STOPPING_PATIENCE}")
            if epochs_no_improve >= ViTTrainingConfig.EARLY_STOPPING_PATIENCE:
                print(f"  Stopping early — no improvement for "
                      f"{ViTTrainingConfig.EARLY_STOPPING_PATIENCE} epochs.")
                break

    # --- Loss plot ---
    # COPIED FROM: train.py — train_model_stage() plot section
    plt.figure(figsize=(10, 6))
    plt.plot(train_loss_history, label='Training Loss')
    plt.plot(val_loss_history,   label='Validation Loss')
    plt.title(f'{stage_name} Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join(model_dir,
                             f'loss_plot_{stage_name.lower().replace(" ", "_")}.png')
    plt.savefig(plot_path)
    plt.close()
    print(f"Loss plot saved → {plot_path}")


# ============================================================
# MAIN TRAIN FUNCTION
# COPIED FROM: train.py — train() (adapted for ViT-only pipeline)
# ============================================================

def train(data_dir, model_name, epochs, lr, batch_size, model_path, model_dir):
    """
    Full two-stage ViT training pipeline.

    Stage 1 (Warmup):    freeze backbone, train only classification head
    Stage 2 (Fine-Tune): unfreeze top encoder block(s), retrain at lower LR

    COPIED FROM: train.py — train()
    """
    train_transform = get_vit_transforms('train')
    val_transform   = get_vit_transforms('val')

    train_dataset = ViTDataset(os.path.join(data_dir, 'train'), transform=train_transform)
    val_dataset   = ViTDataset(os.path.join(data_dir, 'val'),   transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    num_classes = len(train_dataset.classes)
    print(f"Classes ({num_classes}): {train_dataset.classes}")

    # ── STAGE 1: WARMUP ──────────────────────────────────────
    print("\n" + "=" * 60)
    print("STAGE 1: Warmup Training (backbone frozen)")
    print("=" * 60)

    model = get_vit_model(
        model_name, num_classes,
        base_weights_path=ViTTrainingConfig.BASE_MODEL_PATH,
        freeze_until=ViTTrainingConfig.WARMUP_FREEZE_LAYER
    )
    model.to(DEVICE)

    stage1_path = os.path.join(model_dir, f'best_{model_name}_stage1.pth')
    train_model_stage(model, train_loader, val_loader,
                      epochs=epochs, lr=lr,
                      model_path=stage1_path,
                      model_dir=model_dir,
                      stage_name="Stage 1 (Warmup)")

    final_path = stage1_path

    # ── STAGE 2: FINE-TUNING ─────────────────────────────────
    ft_cfg = ViTTrainingConfig.FINE_TUNING_CONFIG
    if ft_cfg.get('ENABLED', False):
        print("\n" + "=" * 60)
        print("STAGE 2: Fine-Tuning (top encoder block unfrozen)")
        print("=" * 60)

        unfreeze_map = ft_cfg.get('UNFREEZE_LAYERS', {})
        stage2_freeze = (unfreeze_map[model_name]
                         if isinstance(unfreeze_map, dict)
                         else unfreeze_map)

        model = get_vit_model(model_name, num_classes,
                              base_weights_path=None,
                              freeze_until=stage2_freeze)

        if os.path.exists(stage1_path):
            print(f"Loading Stage 1 weights from {stage1_path} ...")
            model.load_state_dict(torch.load(stage1_path, map_location='cpu'))
        else:
            print(f"ERROR: Stage 1 model not found at {stage1_path}. Aborting Stage 2.")
            return

        model.to(DEVICE)
        stage2_path = os.path.join(model_dir, f'best_{model_name}_stage2.pth')

        train_model_stage(model, train_loader, val_loader,
                          epochs=ft_cfg.get('EPOCHS', 10),
                          lr=ft_cfg.get('LEARNING_RATE', lr * 0.1),
                          model_path=stage2_path,
                          model_dir=model_dir,
                          stage_name="Stage 2 (Fine-Tuning)")
        final_path = stage2_path

    # Copy best model to the requested output path
    if model_path != final_path:
        print(f"Copying best model → {model_path}")
        shutil.copy(final_path, model_path)

    # Save class mapping
    # COPIED FROM: train.py — train() class_to_idx save section
    mapping_path = os.path.splitext(model_path)[0] + '_class_to_idx.json'
    with open(mapping_path, 'w') as f:
        json.dump(train_dataset.class_to_idx, f, indent=2)
    print(f"Class mapping saved → {mapping_path}")


# ============================================================
# CLI ENTRY POINT
# COPIED FROM: train.py — __main__ block (adapted for ViT)
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a Vision Transformer (ViT) model.')
    parser.add_argument('--data_dir',      type=str, default=None,
                        help='Root directory with train/val subfolders')
    parser.add_argument('--processed_dir', type=str, default=None,
                        help='Alias for --data_dir (overrides it if both given)')
    parser.add_argument('--model_name',    type=str,
                        default=ViTTrainingConfig.MODEL_NAME,
                        choices=ViTTrainingConfig.AVAILABLE_MODELS,
                        help='ViT variant to train')
    parser.add_argument('--epochs',     type=int,   default=ViTTrainingConfig.EPOCHS)
    parser.add_argument('--lr',         type=float, default=ViTTrainingConfig.LEARNING_RATE)
    parser.add_argument('--batch_size', type=int,   default=ViTTrainingConfig.BATCH_SIZE)
    parser.add_argument('--model_path', type=str,   default=None,
                        help='Where to save the final .pth model')
    args = parser.parse_args()

    if not args.data_dir and not args.processed_dir:
        default_path = r"processed_dataset_vit"
        print(f"No data_dir provided. Defaulting to: {default_path}")
        args.data_dir = default_path

    data_root = args.processed_dir if args.processed_dir else args.data_dir

    if not os.path.isdir(data_root):
        parser.error(f"Data directory does not exist: {data_root}")
    for sub in ('train', 'val'):
        if not os.path.isdir(os.path.join(data_root, sub)):
            parser.error(f"Required subdirectory missing: {os.path.join(data_root, sub)}")

    if not args.model_path:
        default_dir = os.path.join(os.getcwd(), 'models_vit')
        os.makedirs(default_dir, exist_ok=True)
        args.model_path = os.path.join(default_dir, f'{args.model_name}.pth')
        print(f"No --model_path provided. Defaulting to: {args.model_path}")

    model_dir = os.path.dirname(args.model_path) or '.'
    os.makedirs(model_dir, exist_ok=True)

    train(data_root, args.model_name, args.epochs,
          args.lr, args.batch_size, args.model_path, model_dir)
