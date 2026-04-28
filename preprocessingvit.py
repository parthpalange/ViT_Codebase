"""
Preprocessing pipeline for the Vision Transformer (ViT) pipeline.
Fully self-contained — does NOT import from preprocessing.py or config.py.

Includes:
  - ViTImagePreprocessor  : duplicate removal, resize, augmentation, train/val/test split
                            (logic COPIED FROM: preprocessing.py — ImagePreprocessor)
  - get_vit_transforms()  : torchvision transform pipelines for ViT train / val / test splits
"""

import os
import cv2
import numpy as np
import hashlib
import shutil
import random
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from tqdm import tqdm

from torchvision import transforms

from configvit import ViTPreprocessingConfig as Config
from configvit import IMAGE_SIZE, MEAN, STD


# ============================================================
# TORCHVISION TRANSFORM PIPELINES  (ViT-specific)
# ============================================================

def get_vit_transforms(split: str) -> transforms.Compose:
    """
    Return the appropriate torchvision transform pipeline for ViT.

    Args:
        split: one of 'train', 'val', 'test'

    Returns:
        transforms.Compose object

    ViT training transforms apply stronger spatial and colour augmentation
    (RandomResizedCrop, RandomHorizontalFlip, ColorJitter) to improve
    generalisation. Val/test transforms use deterministic CenterCrop only.
    """
    if split == 'train':
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop(IMAGE_SIZE[0], scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3,
                                   saturation=0.2, hue=0.05),
            transforms.RandomRotation(degrees=15),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(int(IMAGE_SIZE[0] * 1.14)),   # 256 for 224 target
            transforms.CenterCrop(IMAGE_SIZE[0]),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])


# ============================================================
# VIT IMAGE PREPROCESSOR
# COPIED FROM: preprocessing.py — class ImagePreprocessor (full copy, ViT config wired in)
# ============================================================

class ViTImagePreprocessor:
    """
    Image preprocessing pipeline for ViT dataset preparation.
    Steps: duplicate removal (MD5), resize, normalise, augment, train/val/test split.

    COPIED FROM: preprocessing.py — ImagePreprocessor
    Differences:
      - Uses ViTPreprocessingConfig (configvit.py) instead of PreprocessingConfig
      - Output directory defaults to 'processed_dataset_vit'
    """

    def __init__(self, config=None):
        self.config = config or Config
        self.config.validate()

        # COPIED FROM: preprocessing.py — ImagePreprocessor.__init__
        self.stats = {
            'total_images': 0,
            'duplicates_found': 0,
            'images_per_class': {},
            'augmented_per_class': {},
            'final_count_per_class': {'train': {}, 'val': {}, 'test': {}},
            'train_count': 0,
            'val_count': 0,
            'test_count': 0,
            'errors': []
        }
        self.log_messages = []
        random.seed(self.config.RANDOM_SEED)
        np.random.seed(self.config.RANDOM_SEED)

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.log
    # ----------------------------------------------------------
    def log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_msg = f"[{timestamp}] {message}"
        if self.config.VERBOSE:
            print(log_msg)
        self.log_messages.append(log_msg)

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.get_images_by_class
    # ----------------------------------------------------------
    def get_images_by_class(self, directory):
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        images_by_class = defaultdict(list)
        for class_name in os.listdir(directory):
            class_path = os.path.join(directory, class_name)
            if not os.path.isdir(class_path):
                continue
            for root, _, files in os.walk(class_path):
                for file in files:
                    if Path(file).suffix.lower() in image_extensions:
                        images_by_class[class_name].append(os.path.join(root, file))
        return images_by_class

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.calculate_md5
    # ----------------------------------------------------------
    def calculate_md5(self, image_path):
        with open(image_path, 'rb') as f:
            return hashlib.md5(f.read()).hexdigest()

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.remove_duplicates
    # ----------------------------------------------------------
    def remove_duplicates(self, images_by_class):
        self.log("=" * 60)
        self.log("STEP 1: DUPLICATE REMOVAL (MD5)")
        self.log("=" * 60)

        unique_images_by_class = {}
        total_duplicates = 0
        os.makedirs(self.config.DUPLICATES_DIR, exist_ok=True)

        for class_name, image_paths in images_by_class.items():
            self.log(f"\nProcessing class: {class_name} ({len(image_paths)} images)")
            md5_dict, unique_images, duplicates = {}, [], []

            for img_path in tqdm(image_paths, desc=f"Hashing {class_name}"):
                try:
                    md5_hash = self.calculate_md5(img_path)
                    if md5_hash in md5_dict:
                        duplicates.append(img_path)
                    else:
                        md5_dict[md5_hash] = img_path
                        unique_images.append(img_path)
                except Exception as e:
                    self.log(f"Error processing {img_path}: {e}")
                    self.stats['errors'].append((img_path, str(e)))

            for dup in duplicates:
                try:
                    if self.config.MOVE_DUPLICATES:
                        rel = os.path.relpath(dup, self.config.INPUT_DIR)
                        dest = os.path.join(self.config.DUPLICATES_DIR, rel)
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        shutil.move(dup, dest)
                    else:
                        os.remove(dup)
                except Exception as e:
                    self.log(f"Error handling duplicate {dup}: {e}")

            unique_images_by_class[class_name] = unique_images
            total_duplicates += len(duplicates)
            self.log(f"  Found {len(duplicates)} duplicates, {len(unique_images)} unique")
            self.stats['images_per_class'][class_name] = len(unique_images)

        self.stats['duplicates_found'] = total_duplicates
        self.log(f"\nTotal duplicates removed: {total_duplicates}")
        return unique_images_by_class

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.normalize_image
    # ----------------------------------------------------------
    def normalize_image(self, image):
        if not self.config.APPLY_NORMALIZATION:
            return image
        if self.config.NORMALIZATION_METHOD == 'minmax':
            return image.astype(np.float32) / 255.0
        elif self.config.NORMALIZATION_METHOD == 'standardize':
            img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            mean = np.array(self.config.NORMALIZATION_MEAN, dtype=np.float32)
            std  = np.array(self.config.NORMALIZATION_STD,  dtype=np.float32)
            normalized = (img_rgb - mean) / std
            return cv2.cvtColor(normalized, cv2.COLOR_RGB2BGR)
        return image

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.process_and_save_images
    # ----------------------------------------------------------
    def process_and_save_images(self, image_paths_by_class, output_dir):
        processed = defaultdict(list)
        for class_name, image_paths in image_paths_by_class.items():
            self.log(f"\nProcessing {len(image_paths)} images for class: {class_name}")
            class_out = os.path.join(output_dir, class_name)
            os.makedirs(class_out, exist_ok=True)

            for img_path in tqdm(image_paths, desc=f"Processing {class_name}"):
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        self.log(f"Failed to read: {img_path}")
                        self.stats['errors'].append((img_path, "Failed to read"))
                        continue
                    resized = cv2.resize(img, self.config.TARGET_SIZE,
                                         interpolation=self.config.INTERPOLATION_METHOD)
                    if self.config.APPLY_NORMALIZATION:
                        norm = self.normalize_image(resized)
                        img_to_save = (norm * 255).astype(np.uint8) if norm.dtype != np.uint8 else norm
                    else:
                        img_to_save = resized
                    out_path = os.path.join(class_out, os.path.basename(img_path))
                    cv2.imwrite(out_path, img_to_save)
                    processed[class_name].append(out_path)
                except Exception as e:
                    self.log(f"Error processing {img_path}: {e}")
                    self.stats['errors'].append((img_path, str(e)))
        return processed

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor._split_paths
    # ----------------------------------------------------------
    def _split_paths(self, images_by_class):
        train_p, val_p, test_p = defaultdict(list), defaultdict(list), defaultdict(list)
        for class_name, paths in images_by_class.items():
            random.shuffle(paths)
            t_end = int(len(paths) * self.config.TRAIN_RATIO)
            v_end = t_end + int(len(paths) * self.config.VAL_RATIO)
            train_p[class_name] = paths[:t_end]
            val_p[class_name]   = paths[t_end:v_end]
            test_p[class_name]  = paths[v_end:]
        return train_p, val_p, test_p

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.augment_to_target
    # ----------------------------------------------------------
    def augment_to_target(self, images_by_class, output_dir):
        self.log("=" * 60)
        self.log("STEP 5: COPYING ORIGINALS AND AUGMENTING TRAINING SET")
        self.log("=" * 60)

        _class_sizes = {cls: len(paths) for cls, paths in images_by_class.items()}
        target_count = max(_class_sizes.values())

        for class_name, image_paths in images_by_class.items():
            current_count = len(image_paths)
            if self.config.TARGET_IMAGES_PER_CLASS != 0:
                target_count = self.config.TARGET_IMAGES_PER_CLASS
            effective_target     = self.config.CLASS_AUGMENTATION_TARGETS.get(class_name, target_count)
            needed_augmentations = max(0, effective_target - current_count)

            self.log(f"\nClass: {class_name}")
            self.log(f"  Current: {current_count}  Target: {effective_target}  Need: {needed_augmentations}")

            class_out = os.path.join(output_dir, class_name)
            os.makedirs(class_out, exist_ok=True)

            for img_path in image_paths:
                try:
                    shutil.copy2(img_path, os.path.join(class_out, os.path.basename(img_path)))
                except Exception as e:
                    self.log(f"Error copying {img_path}: {e}")

            if needed_augmentations == 0:
                self.stats['augmented_per_class'][class_name] = 0
                self.stats['final_count_per_class']['train'][class_name] = current_count
                continue

            plan = self.config.compute_augmentation_plan(class_name, current_count, effective_target)
            if not plan or sum(plan.values()) == 0:
                plan = {'rotation': needed_augmentations}

            tasks = []
            for op, cnt in plan.items():
                tasks.extend([op] * cnt)
            if self.config.RANDOMIZE_AUGMENTATION_OPERATIONS:
                random.shuffle(tasks)

            augmented_count = 0
            img_idx = 0
            for op in tasks:
                if augmented_count >= needed_augmentations:
                    break
                max_attempts = len(image_paths) * (self.config.MAX_AUG_PER_IMAGE or 10)
                attempts = 0
                while augmented_count < needed_augmentations and attempts < max_attempts:
                    src = image_paths[img_idx % len(image_paths)]
                    img_idx += 1
                    attempts += 1
                    try:
                        img = cv2.imread(src)
                        if img is None:
                            continue
                        augmented, suffix = self._apply_op(img, op, src)
                        if augmented is None:
                            continue
                        fname = f"{Path(src).stem}_aug{augmented_count}_{suffix}{Path(src).suffix}"
                        cv2.imwrite(os.path.join(class_out, fname), augmented)
                        augmented_count += 1
                    except Exception as e:
                        self.stats['errors'].append((src, str(e)))

            self.stats['augmented_per_class'][class_name] = augmented_count
            self.stats['final_count_per_class']['train'][class_name] = current_count + augmented_count

    def _apply_op(self, img, op, src_path):
        """Helper: apply one augmentation op and return (augmented_img, suffix)."""
        # COPIED FROM: preprocessing.py — ImagePreprocessor.augment_to_target (inline logic)
        if op == 'rotation':
            param = random.choice(self.config.ROTATION_ANGLES)
            return self._rotate(img, param), f"rot{param}"
        elif op == 'flip':
            opts = []
            if self.config.FLIP_HORIZONTAL: opts.append('flip_h')
            if self.config.FLIP_VERTICAL:   opts.append('flip_v')
            if self.config.FLIP_BOTH:       opts.append('flip_both')
            t = random.choice(opts) if opts else 'flip_h'
            flip_map = {'flip_h': 1, 'flip_v': 0, 'flip_both': -1}
            return cv2.flip(img, flip_map[t]), t
        elif op == 'translation':
            tx = random.uniform(-self.config.TRANSLATION_RANGE, self.config.TRANSLATION_RANGE)
            ty = random.uniform(-self.config.TRANSLATION_RANGE, self.config.TRANSLATION_RANGE)
            M  = np.float32([[1, 0, int(img.shape[1]*tx)], [0, 1, int(img.shape[0]*ty)]])
            return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                   borderMode=cv2.BORDER_REFLECT), f"trans{tx:.2f}_{ty:.2f}"
        elif op == 'scale':
            s  = random.uniform(*self.config.SCALE_RANGE)
            nh, nw = int(img.shape[0]*s), int(img.shape[1]*s)
            sc = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
            h, w = img.shape[:2]
            if s > 1.0:
                sy, sx = (nh-h)//2, (nw-w)//2
                return sc[sy:sy+h, sx:sx+w], f"scale{s:.2f}"
            else:
                out = np.zeros_like(img)
                sy, sx = (h-nh)//2, (w-nw)//2
                out[sy:sy+nh, sx:sx+nw] = sc
                return out, f"scale{s:.2f}"
        elif op == 'shear':
            a = random.uniform(-self.config.SHEAR_RANGE, self.config.SHEAR_RANGE)
            M = np.float32([[1, np.tan(np.radians(a)), 0], [0, 1, 0]])
            return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                                   borderMode=cv2.BORDER_REFLECT), f"shear{int(a)}"
        elif op == 'color_jitter':
            return self._color_jitter(img), 'cj'
        elif op == 'gaussian_noise':
            noise = np.random.normal(0, random.uniform(0, self.config.GAUSSIAN_NOISE_STD), img.shape)
            return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8), 'gn'
        elif op == 'blur':
            k = random.choice(self.config.BLUR_KERNEL_SIZES)
            return cv2.GaussianBlur(img, (k, k), 0), 'blur'
        elif op == 'random_crop':
            h, w = img.shape[:2]
            frac = random.uniform(*self.config.RANDOM_CROP_RANGE)
            nh, nw = int(h*frac), int(w*frac)
            y0 = random.randint(0, max(0, h-nh))
            x0 = random.randint(0, max(0, w-nw))
            crop = img[y0:y0+nh, x0:x0+nw]
            return cv2.resize(crop, (w, h), interpolation=self.config.INTERPOLATION_METHOD), 'rcrop'
        return None, ''

    def _rotate(self, img, angle):
        # COPIED FROM: preprocessing.py — ImagePreprocessor._rotate_image
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
        return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    def _color_jitter(self, img):
        # COPIED FROM: preprocessing.py — ImagePreprocessor._apply_color_jitter
        f = img.astype(np.float32)
        b = random.uniform(-self.config.COLOR_JITTER_BRIGHTNESS, self.config.COLOR_JITTER_BRIGHTNESS)
        f += b * 255
        c = random.uniform(1.0-self.config.COLOR_JITTER_CONTRAST, 1.0+self.config.COLOR_JITTER_CONTRAST)
        f = (f - 127.5) * c + 127.5
        hsv = cv2.cvtColor(np.clip(f, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        s   = random.uniform(1.0-self.config.COLOR_JITTER_SATURATION, 1.0+self.config.COLOR_JITTER_SATURATION)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * s, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # ----------------------------------------------------------
    # COPIED FROM: preprocessing.py — ImagePreprocessor.run_pipeline
    # ----------------------------------------------------------
    def run_pipeline(self):
        """Run the complete ViT preprocessing pipeline."""
        self.log("\n" + "=" * 60)
        self.log("VIT IMAGE PREPROCESSING PIPELINE")
        self.log("=" * 60)
        self.config.print_config()
        start = datetime.now()

        images_by_class = self.get_images_by_class(self.config.INPUT_DIR)
        if self.config.TEST_MODE:
            self.log(f"\nTEST MODE: Limiting to {self.config.TEST_SIZE} images per class")
            for cls in images_by_class:
                images_by_class[cls] = images_by_class[cls][:self.config.TEST_SIZE]

        self.stats['total_images'] = sum(len(p) for p in images_by_class.values())
        unique_by_class = self.remove_duplicates(images_by_class)

        self.log("\n" + "=" * 60)
        self.log("STEP 2: SPLITTING DATA INTO TRAIN/VAL/TEST SETS")
        self.log("=" * 60)
        train_p, val_p, test_p = self._split_paths(unique_by_class)

        train_dir = os.path.join(self.config.OUTPUT_DIR, 'train')
        val_dir   = os.path.join(self.config.OUTPUT_DIR, 'val')
        test_dir  = os.path.join(self.config.OUTPUT_DIR, 'test')
        for d in (train_dir, val_dir, test_dir):
            os.makedirs(d, exist_ok=True)

        self.log("\n" + "=" * 60)
        self.log("STEP 3: PROCESSING VALIDATION AND TEST SETS")
        self.log("=" * 60)
        pv = self.process_and_save_images(val_p,  val_dir)
        pt = self.process_and_save_images(test_p, test_dir)
        for cls, paths in pv.items(): self.stats['final_count_per_class']['val'][cls]  = len(paths)
        for cls, paths in pt.items(): self.stats['final_count_per_class']['test'][cls] = len(paths)

        self.log("\n" + "=" * 60)
        self.log("STEP 4: PROCESSING ORIGINAL TRAINING SET (temp)")
        self.log("=" * 60)
        temp_dir = os.path.join(self.config.OUTPUT_DIR, 'temp_train_originals')
        os.makedirs(temp_dir, exist_ok=True)
        processed_temp = self.process_and_save_images(train_p, temp_dir)

        # Downsample oversized classes
        self.log("\nSTEP 4.5: DOWNSAMPLING OVERSIZED CLASSES (if any)")
        ds_dir = os.path.join(self.config.DUPLICATES_DIR, 'downsampled_removed')
        os.makedirs(ds_dir, exist_ok=True)
        for cls in list(processed_temp.keys()):
            cls_dir = os.path.join(temp_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
            files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                     if Path(f).suffix.lower() in exts]
            if self.config.TARGET_IMAGES_PER_CLASS > 0 and len(files) > self.config.TARGET_IMAGES_PER_CLASS:
                keep = self.config.select_images_to_keep(files, self.config.TARGET_IMAGES_PER_CLASS)
                keep_set = set(keep)
                for rp in [f for f in files if f not in keep_set]:
                    dest = os.path.join(ds_dir, cls)
                    os.makedirs(dest, exist_ok=True)
                    try:
                        shutil.move(rp, os.path.join(dest, os.path.basename(rp)))
                    except Exception:
                        try: os.remove(rp)
                        except Exception: pass
                processed_temp[cls] = keep

        self.log("\n" + "=" * 60)
        self.log("STEP 5: AUGMENTING TRAINING SET")
        self.log("=" * 60)
        self.augment_to_target(processed_temp, train_dir)
        shutil.rmtree(temp_dir)

        final_train_count = 0
        for cls in os.listdir(train_dir):
            cp = os.path.join(train_dir, cls)
            if os.path.isdir(cp):
                n = len(os.listdir(cp))
                final_train_count += n
                self.stats['final_count_per_class']['train'][cls] = n
        self.stats['train_count'] = final_train_count
        self.stats['val_count']   = sum(self.stats['final_count_per_class']['val'].values())
        self.stats['test_count']  = sum(self.stats['final_count_per_class']['test'].values())

        duration = (datetime.now() - start).total_seconds()
        self.log("\n" + "=" * 60)
        self.log("VIT PREPROCESSING PIPELINE COMPLETE")
        self.log("=" * 60)
        self.log(f"Total time:        {duration:.2f} seconds")
        self.log(f"Train images:      {self.stats['train_count']}")
        self.log(f"Validation images: {self.stats['val_count']}")
        self.log(f"Test images:       {self.stats['test_count']}")
        self.log(f"Errors:            {len(self.stats['errors'])}")


if __name__ == "__main__":
    preprocessor = ViTImagePreprocessor()
    preprocessor.run_pipeline()
    print(f"\nPreprocessing complete! Check '{Config.OUTPUT_DIR}' for the dataset.")
