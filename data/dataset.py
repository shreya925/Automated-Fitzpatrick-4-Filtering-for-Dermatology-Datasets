"""
fitzpatrick_classifier/data/dataset.py
---------------------------------------
Lesion-robust skin tone dataset for Fitzpatrick I–VI classification.

Lesion suppression strategy:
  1. Convert RGB → LAB; use A/B channels (chrominance) to detect redness.
  2. Build a soft redness/lesion mask using A-channel thresholding in LAB space.
  3. Inpaint or attenuate masked regions using surrounding skin pixels before
     forwarding the image to the backbone.
  4. Optionally replace masked pixels with the median skin tone of the image.

Label cleaning:
  - Drop QC-failed samples (qc != 1 if column present).
  - Drop out-of-range Fitzpatrick labels (< 1 or > 6).
  - Optionally apply soft label smoothing downstream.
"""

import os
import hashlib
import logging
import warnings
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageFile

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import albumentations as A
from albumentations.pytorch import ToTensorV2

ImageFile.LOAD_TRUNCATED_IMAGES = True
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
FITZPATRICK_CLASSES = [1, 2, 3, 4, 5, 6]
IMG_SIZE = 299  # Inception-v3 native resolution

# LAB redness thresholds (A channel in OpenCV LAB: 0–255; neutral ≈ 128)
# Values > LAB_A_RED_THRESH indicate redness/erythema
LAB_A_RED_THRESH = 148       # ~+20 in standard LAB
LAB_A_RED_THRESH_HIGH = 200  # severe redness
# Saturation mask for YCbCr: Cr channel > threshold signals redness
YCBCR_CR_RED_THRESH = 155

# Morphological kernel for mask cleanup
MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


# ─────────────────────────────────────────────
# Lesion suppression utilities
# ─────────────────────────────────────────────

def build_redness_mask(img_bgr: np.ndarray, method: str = "lab") -> np.ndarray:
    """
    Return a binary uint8 mask (0 = healthy skin, 255 = lesion/redness).

    Parameters
    ----------
    img_bgr : np.ndarray  HxWx3 BGR uint8
    method  : 'lab' | 'ycbcr' | 'combined'
    """
    mask = np.zeros(img_bgr.shape[:2], dtype=np.uint8)

    if method in ("lab", "combined"):
        lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
        a_channel = lab[:, :, 1].astype(np.float32)
        # Redness: high A value; hypopigmentation/blue lesions: low A ignored here
        red_mask_lab = (a_channel > LAB_A_RED_THRESH).astype(np.uint8) * 255
        mask = cv2.bitwise_or(mask, red_mask_lab)

    if method in ("ycbcr", "combined"):
        ycbcr = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        cr_channel = ycbcr[:, :, 1]  # Cr channel
        red_mask_cr = (cr_channel > YCBCR_CR_RED_THRESH).astype(np.uint8) * 255
        mask = cv2.bitwise_or(mask, red_mask_cr)

    # Morphological cleanup: close small holes, remove tiny noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return mask


def attenuate_lesions(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    strategy: str = "median_fill",
) -> np.ndarray:
    """
    Suppress lesion regions in an image.

    Parameters
    ----------
    img_bgr  : HxWx3 BGR uint8
    mask     : HxW uint8, 255 = lesion
    strategy : 'median_fill'   – fill with per-channel median of unmasked pixels
               'inpaint'       – OpenCV Navier-Stokes inpainting
               'blur_blend'    – blend lesion region with heavy Gaussian blur

    Returns
    -------
    img_out  : HxWx3 BGR uint8, lesion-attenuated
    """
    if mask.sum() == 0:
        return img_bgr.copy()

    img_out = img_bgr.copy().astype(np.float32)
    mask_bool = mask > 0

    if strategy == "median_fill":
        for c in range(3):
            channel = img_bgr[:, :, c]
            healthy_pixels = channel[~mask_bool]
            if healthy_pixels.size > 0:
                median_val = float(np.median(healthy_pixels))
            else:
                median_val = 128.0
            img_out[:, :, c][mask_bool] = median_val

    elif strategy == "inpaint":
        img_out = cv2.inpaint(img_bgr, mask, inpaintRadius=5,
                               flags=cv2.INPAINT_NS).astype(np.float32)

    elif strategy == "blur_blend":
        blurred = cv2.GaussianBlur(img_bgr, (51, 51), 0).astype(np.float32)
        alpha = (mask.astype(np.float32) / 255.0)[..., None]  # HxWx1
        img_out = img_out * (1 - alpha) + blurred * alpha

    return np.clip(img_out, 0, 255).astype(np.uint8)


def suppress_lesions(
    img_bgr: np.ndarray,
    mask_method: str = "combined",
    fill_strategy: str = "median_fill",
    return_mask: bool = False,
):
    """Full lesion suppression pipeline."""
    mask = build_redness_mask(img_bgr, method=mask_method)
    img_clean = attenuate_lesions(img_bgr, mask, strategy=fill_strategy)
    if return_mask:
        return img_clean, mask
    return img_clean


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """CLAHE on L channel of LAB to normalise illumination."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ─────────────────────────────────────────────
# QC and label utilities
# ─────────────────────────────────────────────

def load_and_clean_metadata(csv_path: str) -> pd.DataFrame:
    """
    Load Fitzpatrick17k metadata CSV and apply quality filters.

    Handles the real Fitzpatrick17k CSV quirks:
      - fitzpatrick_scale = -1 means unlabelled → dropped
      - qc column is mostly NaN; when present uses text like "1 Diagnostic"
        rather than integer 1 → we keep rows where qc is NaN (majority)
        or starts with "1" or "2" (diagnostic / characteristic quality)
      - label column (not disease_label)
    """
    df = pd.read_csv(csv_path)
    n_raw = len(df)
    logger.info(f"Loaded {n_raw} rows from {csv_path}")

    # QC filter — keep rows where qc is NaN (not reviewed) OR rated 1/2 quality
    if "qc" in df.columns:
        qc = df["qc"].astype(str).str.strip()
        keep = df["qc"].isna() | qc.str.startswith("1") | qc.str.startswith("2")
        df = df[keep].copy()
        logger.info(f"After QC filter: {len(df)} rows ({n_raw - len(df)} dropped)")

    # Drop rows with missing URLs
    if "url" in df.columns:
        before = len(df)
        df = df[df["url"].notna() & df["url"].str.startswith("http")].copy()
        logger.info(f"After URL filter: {len(df)} rows ({before - len(df)} dropped)")

    # Fitzpatrick label range — drop -1 (unlabelled) and out-of-range
    df = df.dropna(subset=["fitzpatrick_scale"])
    df["fitzpatrick_scale"] = pd.to_numeric(df["fitzpatrick_scale"], errors="coerce")
    df = df.dropna(subset=["fitzpatrick_scale"])
    df["fitzpatrick_scale"] = df["fitzpatrick_scale"].astype(int)
    df = df[df["fitzpatrick_scale"].between(1, 6)].copy()
    logger.info(f"After label range filter (dropping -1 etc): {len(df)} rows")

    # Deduplicate by hash
    if "md5hash" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["md5hash"]).copy()
        logger.info(f"Deduplication: removed {before - len(df)} duplicates")

    df = df.reset_index(drop=True)
    logger.info(f"Final clean dataset: {len(df)} rows")
    logger.info(f"Fitzpatrick distribution:\n{df['fitzpatrick_scale'].value_counts().sort_index().to_string()}")
    return df


def leakage_aware_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
    stratify_col: str = "fitzpatrick_scale",
    group_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Stratified train/val/test split.  If group_col (e.g. disease_label) is
    provided, keep all instances of a disease group in the same split to
    prevent leakage of correlated samples.
    """
    from sklearn.model_selection import train_test_split

    test_frac = 1.0 - train_frac - val_frac

    if group_col and group_col in df.columns:
        # Group-aware split: split at group level
        groups = df[group_col].unique()
        rng = np.random.default_rng(seed)
        rng.shuffle(groups)
        n = len(groups)
        n_train = int(n * train_frac)
        n_val = int(n * val_frac)
        train_groups = set(groups[:n_train])
        val_groups = set(groups[n_train:n_train + n_val])
        train_df = df[df[group_col].isin(train_groups)].copy()
        val_df = df[df[group_col].isin(val_groups)].copy()
        test_df = df[~df[group_col].isin(train_groups | val_groups)].copy()
    else:
        train_df, temp_df = train_test_split(
            df, test_size=(val_frac + test_frac),
            stratify=df[stratify_col], random_state=seed
        )
        relative_val = val_frac / (val_frac + test_frac)
        val_df, test_df = train_test_split(
            temp_df, test_size=(1 - relative_val),
            stratify=temp_df[stratify_col], random_state=seed
        )

    logger.info(f"Split sizes → train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ─────────────────────────────────────────────
# Albumentations transforms
# ─────────────────────────────────────────────

def build_transforms(split: str = "train", img_size: int = IMG_SIZE) -> A.Compose:
    """
    Build albumentations pipeline.  Augmentations are designed to be
    skin-tone-preserving:
      - No hue jitter (would corrupt Fitzpatrick signal)
      - Limited brightness/contrast jitter
      - Brightness jitter NOT applied to red channel independently
    """
    if split == "train":
        return A.Compose([
            A.Resize(img_size + 32, img_size + 32),
            A.RandomCrop(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.Rotate(limit=30, p=0.5),
            # Conservative brightness/contrast – no hue shift
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.5
            ),
            # Simulate different camera white-balance / skin lighting conditions
            A.RandomGamma(gamma_limit=(85, 115), p=0.3),
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GaussNoise(var_limit=(5.0, 20.0), p=0.2),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2(),
        ])
    else:  # val / test
        return A.Compose([
            A.Resize(img_size, img_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2(),
        ])


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────

class FitzpatrickSkinToneDataset(Dataset):
    """
    Lesion-robust Fitzpatrick skin tone dataset.

    Parameters
    ----------
    df             : metadata DataFrame (from load_and_clean_metadata)
    image_dir      : directory containing images named by md5hash + extension
    split          : 'train' | 'val' | 'test'
    suppress       : apply lesion suppression preprocessing
    mask_method    : 'lab' | 'ycbcr' | 'combined'
    fill_strategy  : 'median_fill' | 'inpaint' | 'blur_blend'
    use_clahe      : apply CLAHE illumination normalisation before masking
    transform      : optional override Albumentations Compose
    img_ext        : image file extension
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        split: str = "train",
        suppress: bool = True,
        mask_method: str = "combined",
        fill_strategy: str = "median_fill",
        use_clahe: bool = True,
        transform: Optional[A.Compose] = None,
        img_ext: str = ".jpg",
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.split = split
        self.suppress = suppress
        self.mask_method = mask_method
        self.fill_strategy = fill_strategy
        self.use_clahe = use_clahe
        self.transform = transform or build_transforms(split)
        self.img_ext = img_ext

        # Map Fitzpatrick 1–6 → 0–5 for CrossEntropyLoss
        self.label_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}

        # Pre-compute class weights for weighted loss
        counts = self.df["fitzpatrick_scale"].value_counts().sort_index()
        total = len(self.df)
        self.class_weights = torch.tensor(
            [total / (6 * counts.get(c, 1)) for c in FITZPATRICK_CLASSES],
            dtype=torch.float32
        )

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, md5hash: str) -> Optional[np.ndarray]:
        """Load image as BGR numpy array; returns None on failure."""
        path = self.image_dir / f"{md5hash}{self.img_ext}"
        if not path.exists():
            # try common extensions
            for ext in [".png", ".jpeg", ".jpg", ".JPG", ".PNG"]:
                alt = self.image_dir / f"{md5hash}{ext}"
                if alt.exists():
                    path = alt
                    break
            else:
                logger.warning(f"Image not found: {md5hash}")
                return None

        img = cv2.imread(str(path))
        if img is None:
            logger.warning(f"Failed to decode: {path}")
            return None
        return img  # BGR

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        md5hash = row["md5hash"]
        label_raw = int(row["fitzpatrick_scale"])
        label = self.label_map[label_raw]

        img_bgr = self._load_image(md5hash)

        # Fallback: black image if file missing/corrupt
        if img_bgr is None:
            img_bgr = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

        # CLAHE illumination normalisation
        if self.use_clahe:
            img_bgr = apply_clahe(img_bgr)

        # Lesion suppression
        if self.suppress:
            img_bgr = suppress_lesions(
                img_bgr,
                mask_method=self.mask_method,
                fill_strategy=self.fill_strategy,
            )

        # BGR → RGB for albumentations / torchvision
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Albumentations transform
        augmented = self.transform(image=img_rgb)
        image_tensor = augmented["image"]  # CxHxW float32 normalised

        # Ancillary metadata for fairness analysis
        # Column is "label" in Fitzpatrick17k CSV (not "disease_label")
        meta = {
            "md5hash": md5hash,
            "fitzpatrick_raw": label_raw,
            "disease_label": str(row.get("label", row.get("disease_label", ""))),
            "three_partition": str(row.get("three_partition_label", "")),
        }

        return {
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "meta": meta,
        }
