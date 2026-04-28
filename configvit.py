"""
Configuration file for Vision Transformer (ViT) Pipeline
All tunable parameters for ViT training, preprocessing, and inference are defined here.
This file is fully self-contained and does NOT import from any other pipeline file.
"""

import os
import cv2
import numpy as np


# ============================================================
# ViT-SPECIFIC TRAINING CONFIGURATION
# ============================================================
# COPIED FROM: config.py (class TrainingConfig) — adapted for ViT models only

class ViTTrainingConfig:
    """Configuration class for Vision Transformer training parameters"""

    # --- Model Selection ---
    MODEL_NAME = 'vit_b_16'  # Default ViT model to train
    AVAILABLE_MODELS = [
        'vit_b_16',   # ViT-Base  / patch 16 / input 224
        'vit_b_32',   # ViT-Base  / patch 32 / input 224
        'vit_l_16',   # ViT-Large / patch 16 / input 224
        'vit_l_32',   # ViT-Large / patch 32 / input 224
    ]

    # Metadata: embed_dim and num_heads per variant (informational)
    MODEL_METADATA = {
        'vit_b_16': {'embed_dim': 768,  'num_heads': 12, 'num_layers': 12, 'patch_size': 16},
        'vit_b_32': {'embed_dim': 768,  'num_heads': 12, 'num_layers': 12, 'patch_size': 32},
        'vit_l_16': {'embed_dim': 1024, 'num_heads': 16, 'num_layers': 24, 'patch_size': 16},
        'vit_l_32': {'embed_dim': 1024, 'num_heads': 16, 'num_layers': 24, 'patch_size': 32},
    }

    # --- Custom Base Weights ---
    # Path to a pre-trained .pth file to use as starting point.
    # Set to None to use default ImageNet weights from torchvision.
    BASE_MODEL_PATH = None

    # --- Layer Freezing ---
    # Stage 1 (Warmup): freeze the entire transformer backbone, train only the head.
    # 'heads' is the classification head in torchvision ViT models.
    WARMUP_FREEZE_LAYER = 'heads'

    # --- Training Hyperparameters ---
    EPOCHS = 10
    LEARNING_RATE = 0.001
    BATCH_SIZE = 32

    # --- Early Stopping ---
    # COPIED FROM: config.py (class TrainingConfig) — same logic, ViT default values
    APPLY_EARLY_STOPPING = True
    EARLY_STOPPING_PATIENCE = 5      # Stop if no improvement for N epochs
    EARLY_STOPPING_MIN_DELTA = 0.001  # Minimum change to count as improvement

    # --- Learning Rate Scheduler ---
    # COPIED FROM: config.py (class TrainingConfig) — StepLR parameters
    LR_SCHEDULER_STEP_SIZE = 7
    LR_SCHEDULER_GAMMA = 0.1

    # --- Stage 2: Fine-Tuning Configuration ---
    # COPIED FROM: config.py (class TrainingConfig FINE_TUNING_CONFIG) — adapted for ViT
    FINE_TUNING_CONFIG = {
        'ENABLED': True,
        # Layer to unfreeze from (inclusive) — everything from this layer onward is trainable.
        # For ViT-Base (12 layers): unfreeze from encoder_layer_11 (last encoder block) + heads
        # For ViT-Large (24 layers): unfreeze from encoder_layer_23 (last encoder block) + heads
        'UNFREEZE_LAYERS': {
            'vit_b_16': 'encoder.layers.encoder_layer_11',
            'vit_b_32': 'encoder.layers.encoder_layer_11',
            'vit_l_16': 'encoder.layers.encoder_layer_23',
            'vit_l_32': 'encoder.layers.encoder_layer_23',
        },
        'LEARNING_RATE': 0.0001,  # Lower LR for fine-tuning
        'EPOCHS': 10,
    }


# ============================================================
# IMAGE SIZE AND NORMALIZATION CONSTANTS
# ============================================================
# COPIED FROM: config.py (module-level constants) — same ImageNet values, ViT also uses 224x224

IMAGE_SIZE = (224, 224)          # Standard ViT input resolution
MEAN = [0.485, 0.456, 0.406]     # ImageNet channel means (RGB)
STD  = [0.229, 0.224, 0.225]     # ImageNet channel stds  (RGB)


# ============================================================
# ViT PREPROCESSING CONFIGURATION
# ============================================================
# COPIED FROM: config.py (class PreprocessingConfig) — full copy, adapted comments for ViT

class ViTPreprocessingConfig:
    """
    Configuration for dataset preprocessing used by the ViT pipeline.
    Controls duplicate removal, resizing, augmentation, and train/val/test splits.
    This is a standalone copy — does NOT reference config.PreprocessingConfig.
    """

    # ==================== PATH CONFIGURATION ====================
    INPUT_DIR   = r"D:\Chanakya\Parth\Crop models\Codebase\crops_datasets"
    OUTPUT_DIR  = r"processed_dataset_vit"   # Separate output dir from CNN pipeline
    DUPLICATES_DIR = r"duplicates_vit"

    # ==================== DUPLICATE REMOVAL ====================
    # COPIED FROM: config.py PreprocessingConfig
    MOVE_DUPLICATES = True  # If False, duplicates are deleted instead

    # ==================== RESIZING ====================
    # COPIED FROM: config.py PreprocessingConfig
    TARGET_SIZE = (224, 224)                      # ViT requires 224×224
    INTERPOLATION_METHOD = cv2.INTER_LANCZOS4     # High-quality downscaling

    # ==================== NORMALIZATION ====================
    # COPIED FROM: config.py PreprocessingConfig
    # Keep False here — torchvision transforms handle normalization at runtime
    APPLY_NORMALIZATION = False
    NORMALIZATION_METHOD = 'minmax'
    NORMALIZATION_MEAN = [0.485, 0.456, 0.406]
    NORMALIZATION_STD  = [0.229, 0.224, 0.225]

    # ==================== AUGMENTATION ====================
    # COPIED FROM: config.py PreprocessingConfig — same strategy flags

    TARGET_IMAGES_PER_CLASS = 0   # 0 = use max class count as target

    CLASS_AUGMENTATION_TARGETS = {
        "Healthy":   500,
        "Pod_borer": 700,
    }

    AUGMENTATION_OPERATIONS = [
        'rotation', 'flip', 'translation', 'scale', 'shear',
        'color_jitter', 'gaussian_noise', 'blur', 'random_crop'
    ]

    RANDOMIZE_AUGMENTATION_OPERATIONS = True
    APPLY_COLOR_JITTER    = False
    APPLY_GAUSSIAN_NOISE  = False
    APPLY_BLUR            = False
    APPLY_RANDOM_CROP     = False
    AUGMENTATION_EQUAL_DISTRIBUTION      = True
    AUGMENTATION_MAX_ATTEMPTS_PER_SOURCE = None
    MAX_AUG_PER_IMAGE = 10

    COLOR_JITTER_BRIGHTNESS  = 0.2
    COLOR_JITTER_CONTRAST    = 0.2
    COLOR_JITTER_SATURATION  = 0.15
    GAUSSIAN_NOISE_STD       = 5.0
    BLUR_KERNEL_SIZES        = [3, 5]
    RANDOM_CROP_RANGE        = (0.8, 1.0)

    DOWNSAMPLE_METHOD      = 'sharpness_then_diversity'
    DOWNSAMPLE_POOL_FACTOR = 2

    APPLY_ROTATION   = True
    ROTATION_ANGLES  = [-15, -10, -5, 5, 10, 15]
    APPLY_FLIP       = True
    FLIP_HORIZONTAL  = True
    FLIP_VERTICAL    = True
    FLIP_BOTH        = True
    APPLY_TRANSLATION   = True
    TRANSLATION_RANGE   = 0.1
    APPLY_SCALE      = True
    SCALE_RANGE      = (0.9, 1.1)
    APPLY_SHEAR      = True
    SHEAR_RANGE      = 10

    # ==================== TRAIN/VAL/TEST SPLIT ====================
    # COPIED FROM: config.py PreprocessingConfig
    TRAIN_RATIO  = 0.85
    VAL_RATIO    = 0.14
    TEST_RATIO   = 0.01
    RANDOM_SEED  = 42
    CREATE_SPLIT_DIRS = True

    # ==================== TESTING / DEBUG ====================
    TEST_MODE = False
    TEST_SIZE = 50
    VERBOSE   = True

    # ==================== VALIDATION ====================
    # COPIED FROM: config.py PreprocessingConfig.validate()
    @classmethod
    def validate(cls):
        """Validate configuration parameters"""
        errors = []

        if not os.path.exists(cls.INPUT_DIR):
            errors.append(f"Input directory does not exist: {cls.INPUT_DIR}")
        if not (isinstance(cls.TARGET_SIZE, tuple) and len(cls.TARGET_SIZE) == 2):
            errors.append("TARGET_SIZE must be a tuple of (width, height)")
        if cls.TARGET_IMAGES_PER_CLASS < 0:
            errors.append("TARGET_IMAGES_PER_CLASS must be >= 0")
        if not (0 <= cls.TRANSLATION_RANGE <= 0.5):
            errors.append("TRANSLATION_RANGE must be between 0 and 0.5")
        if cls.SCALE_RANGE[0] >= cls.SCALE_RANGE[1]:
            errors.append("SCALE_RANGE must be (min, max) where min < max")

        total_ratio = cls.TRAIN_RATIO + cls.VAL_RATIO + cls.TEST_RATIO
        if abs(total_ratio - 1.0) > 0.001:
            errors.append(f"Train/Val/Test ratios must sum to 1.0 (current: {total_ratio})")
        if cls.TRAIN_RATIO <= 0 or cls.VAL_RATIO <= 0 or cls.TEST_RATIO <= 0:
            errors.append("All split ratios must be > 0")

        if errors:
            raise ValueError("ViT Configuration validation failed:\n" + "\n".join(errors))
        return True

    # COPIED FROM: config.py PreprocessingConfig.compute_augmentation_plan()
    @classmethod
    def compute_augmentation_plan(cls, class_name: str, current_count: int, target: int):
        """
        Return a dict mapping augmentation operation -> number of images to generate.
        Distributes required images as evenly as possible across enabled operations.
        """
        target = cls.CLASS_AUGMENTATION_TARGETS.get(class_name, target)
        need = target - current_count

        enabled = []
        for op in cls.AUGMENTATION_OPERATIONS:
            if   op == 'rotation'       and cls.APPLY_ROTATION:      enabled.append(op)
            elif op == 'flip'           and cls.APPLY_FLIP:          enabled.append(op)
            elif op == 'translation'    and cls.APPLY_TRANSLATION:   enabled.append(op)
            elif op == 'scale'          and cls.APPLY_SCALE:         enabled.append(op)
            elif op == 'shear'          and cls.APPLY_SHEAR:         enabled.append(op)
            elif op == 'color_jitter'   and cls.APPLY_COLOR_JITTER:  enabled.append(op)
            elif op == 'gaussian_noise' and cls.APPLY_GAUSSIAN_NOISE: enabled.append(op)
            elif op == 'blur'           and cls.APPLY_BLUR:          enabled.append(op)
            elif op == 'random_crop'    and cls.APPLY_RANDOM_CROP:   enabled.append(op)

        if not enabled:
            enabled = ['rotation']  # Fallback

        plan = {op: 0 for op in enabled}

        if cls.AUGMENTATION_EQUAL_DISTRIBUTION:
            base = need // len(enabled)
            rem  = need % len(enabled)
            for i, op in enumerate(enabled):
                plan[op] = base + (1 if i < rem else 0)
        else:
            weights = np.array([
                2.0 if op in ('rotation', 'flip', 'translation', 'scale', 'shear') else 1.0
                for op in enabled
            ])
            weights = weights / np.sum(weights)
            counts  = np.floor(weights * need).astype(int)
            diff    = need - np.sum(counts)
            idx     = 0
            while diff > 0:
                counts[idx % len(counts)] += 1
                idx  += 1
                diff -= 1
            for op, c in zip(enabled, counts):
                plan[op] = int(c)

        return plan

    # COPIED FROM: config.py PreprocessingConfig.select_images_to_keep()
    @classmethod
    def select_images_to_keep(cls, file_paths, target=None):
        """
        Select a diverse, sharp subset of images when a class exceeds the target count.
        Strategy controlled by DOWNSAMPLE_METHOD:
          'random'                 -> random sample
          'sharpness'              -> top-N by Laplacian variance
          'sharpness_then_diversity' -> top-N by sharpness, then greedy diversity via HSV histograms
        """
        if target is None:
            target = cls.TARGET_IMAGES_PER_CLASS

        n = len(file_paths)
        if n <= target:
            return list(file_paths)

        if cls.DOWNSAMPLE_METHOD == 'random':
            rng = np.random.default_rng(cls.RANDOM_SEED)
            return list(rng.choice(file_paths, size=target, replace=False))

        from tqdm import tqdm
        print(f"Computing sharpness scores for {len(file_paths)} images...")
        scores = []
        for p in tqdm(file_paths, desc="Computing sharpness", unit="img"):
            try:
                img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                scores.append((p, float(cv2.Laplacian(img, cv2.CV_64F).var()) if img is not None else -1.0))
            except Exception:
                scores.append((p, -1.0))

        scores.sort(key=lambda x: x[1], reverse=True)

        if cls.DOWNSAMPLE_METHOD == 'sharpness':
            return [p for p, _ in scores[:target]]

        # sharpness_then_diversity
        pool_size = min(len(scores), int(target * cls.DOWNSAMPLE_POOL_FACTOR))
        pool      = [p for p, _ in scores[:pool_size]]

        print(f"Computing HSV histograms for diversity selection ({pool_size} images)...")
        hists = []
        for p in tqdm(pool, desc="Computing histograms", unit="img"):
            img = cv2.imread(p)
            if img is None:
                hists.append(None)
                continue
            hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256])
            hists.append(cv2.normalize(hist, hist).flatten())

        print(f"Selecting {target} diverse images from pool...")
        selected       = [pool[0]]
        selected_hists = [hists[0]]

        def hist_distance(a, b):
            if a is None or b is None:
                return 0.0
            return 1.0 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

        from tqdm import tqdm as _tqdm
        idxs = list(range(1, len(pool)))
        pbar = _tqdm(total=target - 1, desc="Selecting diverse images", unit="img")
        while len(selected) < target and idxs:
            best_idx, best_score = None, -1.0
            for i in idxs:
                min_d = min(hist_distance(hists[i], sh) for sh in selected_hists)
                if min_d > best_score:
                    best_score, best_idx = min_d, i
            if best_idx is None:
                break
            selected.append(pool[best_idx])
            selected_hists.append(hists[best_idx])
            idxs.remove(best_idx)
            pbar.update(1)
        pbar.close()

        if len(selected) < target:
            extras = [p for p, _ in scores if p not in selected]
            for e in extras:
                if len(selected) >= target:
                    break
                selected.append(e)

        return selected

    # COPIED FROM: config.py PreprocessingConfig.print_config()
    @classmethod
    def print_config(cls):
        """Print current ViT preprocessing configuration"""
        print("=" * 60)
        print("VIT PREPROCESSING CONFIGURATION")
        print("=" * 60)
        print(f"Input Directory:  {cls.INPUT_DIR}")
        print(f"Output Directory: {cls.OUTPUT_DIR}")
        print(f"Test Mode: {cls.TEST_MODE} (Size: {cls.TEST_SIZE if cls.TEST_MODE else 'N/A'})")
        print("\nResizing:")
        print(f"  Target Size: {cls.TARGET_SIZE}  (ViT standard)")
        print(f"  Interpolation: cv2.INTER_LANCZOS4")
        print("\nNormalization (disk save):")
        print(f"  Apply: {cls.APPLY_NORMALIZATION}  (handled by torchvision transforms at runtime)")
        print("\nAugmentation:")
        print(f"  Target images per class: {cls.TARGET_IMAGES_PER_CLASS}")
        print(f"  Rotation: {cls.APPLY_ROTATION}  Angles: {cls.ROTATION_ANGLES}")
        print(f"  Flip: H={cls.FLIP_HORIZONTAL}, V={cls.FLIP_VERTICAL}, Both={cls.FLIP_BOTH}")
        print(f"  Translation: {cls.APPLY_TRANSLATION}  Range: {cls.TRANSLATION_RANGE}")
        print(f"  Scale: {cls.APPLY_SCALE}  Range: {cls.SCALE_RANGE}")
        print(f"  Shear: {cls.APPLY_SHEAR}  Range: +/-{cls.SHEAR_RANGE} deg")
        print("\nTrain/Val/Test Split:")
        print(f"  Train: {cls.TRAIN_RATIO * 100:.0f}%")
        print(f"  Val:   {cls.VAL_RATIO   * 100:.0f}%")
        print(f"  Test:  {cls.TEST_RATIO  * 100:.0f}%")
        print(f"  Random Seed: {cls.RANDOM_SEED}")
        print("=" * 60)
