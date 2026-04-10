"""Shared configuration for IALA buoy classification benchmark."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_ROOT = Path(__file__).resolve().parent.parent / "dataset"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
SPLITS_DIR = RESULTS_DIR / "splits"
EMBEDDINGS_DIR = RESULTS_DIR / "embeddings"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# ── Reproducibility ────────────────────────────────────────────────────────────
SEED = 42
N_FOLDS = 5

# ── Classes (canonical order = sorted folder names) ────────────────────────────
CLASS_NAMES = [
    "cardinal_east",
    "cardinal_north",
    "cardinal_south",
    "cardinal_west",
    "lateral_green",
    "lateral_red",
    "mooring",
    "other",
    "safe_water",
    "special",
]

# Pretty display names for paper figures / tables
CLASS_DISPLAY = {
    "cardinal_east": "Cardinal E",
    "cardinal_north": "Cardinal N",
    "cardinal_south": "Cardinal S",
    "cardinal_west": "Cardinal W",
    "lateral_green": "Lateral Stbd (A)",
    "lateral_red": "Lateral Port (A)",
    "mooring": "Mooring",
    "other": "Other",
    "safe_water": "Safe Water",
    "special": "Special",
}

# Display order for figures: lateral (stbd before port), cardinal, then non-MBS
PLOT_ORDER = [
    "lateral_green", "lateral_red",
    "cardinal_north", "cardinal_east", "cardinal_south", "cardinal_west",
    "safe_water", "special", "mooring", "other",
]

# ── MBS groups ─────────────────────────────────────────────────────────────────
MBS_GROUPS = {
    "cardinal": ["cardinal_east", "cardinal_north", "cardinal_south", "cardinal_west"],
    "lateral": ["lateral_green", "lateral_red"],
    "safe_water": ["safe_water"],
    "special": ["special"],
    "mooring": ["mooring"],
    "other": ["other"],
}

# ── Safety cost matrix (10×10) ─────────────────────────────────────────────────
# Row = true, Col = predicted.  Costs encode navigation hazard severity,
# designed with maritime navigation expertise.
#
# Cost tiers:
#   10  Cardinal opposite (N↔S, E↔W) — vessel heads into hazard (180° error)
#    8  Lateral port↔starboard — wrong side of channel in confined waters
#    8  Cardinal → safe_water — "all clear" when hazard exists (miss hazard)
#    5  Cardinal adjacent (90° pairs) — vessel clips hazard at right angle
#    3  Cardinal/lateral → non-MBS — navigator ignores hazard warning entirely
#    3  Safe_water → cardinal — false alarm, overcautious (not dangerous)
#    2  Safe_water → non-MBS — navigator ignores fairway mark
#    1  All other off-diagonal errors
#    0  Diagonal (correct)
#
# The cardinal↔safe_water costs are asymmetric: missing a hazard (cardinal
# predicted as safe_water, cost 8) is far more dangerous than a false alarm
# (safe_water predicted as cardinal, cost 3).

def _build_cost_matrix() -> np.ndarray:
    n = len(CLASS_NAMES)
    idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    C = np.ones((n, n), dtype=np.float64)
    np.fill_diagonal(C, 0.0)

    cardinals = ["cardinal_north", "cardinal_east", "cardinal_south", "cardinal_west"]
    laterals = ["lateral_red", "lateral_green"]
    non_mbs = ["other", "mooring", "special"]

    # Cardinal opposite pairs (180° error → vessel heads into hazard)
    for a, b in [("cardinal_north", "cardinal_south"),
                 ("cardinal_east", "cardinal_west")]:
        C[idx[a], idx[b]] = 10.0
        C[idx[b], idx[a]] = 10.0

    # Cardinal adjacent pairs (90° error → vessel clips hazard)
    for i_c in range(len(cardinals)):
        for j_c in range(i_c + 1, len(cardinals)):
            a, b = cardinals[i_c], cardinals[j_c]
            if C[idx[a], idx[b]] == 1.0:  # not already set as opposite
                C[idx[a], idx[b]] = 5.0
                C[idx[b], idx[a]] = 5.0

    # Lateral port ↔ starboard (wrong side of channel)
    C[idx["lateral_red"], idx["lateral_green"]] = 8.0
    C[idx["lateral_green"], idx["lateral_red"]] = 8.0

    # Cardinal ↔ safe_water (ASYMMETRIC)
    for card in cardinals:
        C[idx[card], idx["safe_water"]] = 8.0   # hazard exists, predicted all-clear
        C[idx["safe_water"], idx[card]] = 3.0    # all-clear, predicted hazard (cautious)

    # Safety-critical marks → non-MBS (navigator ignores hazard warning)
    for critical in cardinals + laterals:
        for benign in non_mbs:
            C[idx[critical], idx[benign]] = 3.0

    # Safe water → non-MBS (navigator ignores fairway mark)
    for benign in non_mbs:
        C[idx["safe_water"], idx[benign]] = 2.0

    return C


SAFETY_COST_MATRIX = _build_cost_matrix()


# ── CLIP zero-shot prompts ─────────────────────────────────────────────────────
IALA_PROMPTS = {
    "cardinal_north": [
        "a cardinal north buoy with black top and yellow bottom",
        "a north cardinal mark with two upward-pointing cone topmarks",
        "a black over yellow navigation buoy indicating pass to the north",
        "a pillar buoy with black upper half and yellow lower half",
        "a cardinal north maritime buoyage mark",
    ],
    "cardinal_east": [
        "a cardinal east buoy with black-yellow-black horizontal bands",
        "an east cardinal mark with two cones pointing base to base",
        "a navigation buoy with black top, yellow middle, black bottom",
        "a pillar buoy indicating pass to the east of hazard",
        "a cardinal east maritime buoyage mark",
    ],
    "cardinal_south": [
        "a cardinal south buoy with yellow top and black bottom",
        "a south cardinal mark with two downward-pointing cone topmarks",
        "a yellow over black navigation buoy indicating pass to the south",
        "a pillar buoy with yellow upper half and black lower half",
        "a cardinal south maritime buoyage mark",
    ],
    "cardinal_west": [
        "a cardinal west buoy with yellow-black-yellow horizontal bands",
        "a west cardinal mark with two cones pointing apex to apex",
        "a navigation buoy with yellow top, black middle, yellow bottom",
        "a pillar buoy indicating pass to the west of hazard",
        "a cardinal west maritime buoyage mark",
    ],
    "lateral_green": [
        "a green conical starboard buoy",
        "a green navigation buoy marking the starboard side of a channel",
        "a green lateral mark for Region A maritime navigation",
        "a conical green buoy with optional green light",
        "a starboard hand lateral buoy",
    ],
    "lateral_red": [
        "a red cylindrical port buoy",
        "a red navigation buoy marking the port side of a channel",
        "a red lateral mark for Region A maritime navigation",
        "a can-shaped red buoy with optional red light",
        "a port hand lateral buoy",
    ],
    "safe_water": [
        "a safe water buoy with red and white vertical stripes",
        "a spherical buoy with alternating red and white vertical stripes",
        "a mid-channel fairway buoy with red and white stripes",
        "a navigation mark indicating safe water all around",
        "a red and white striped safe water mark",
    ],
    "special": [
        "a yellow special mark buoy",
        "a yellow buoy with X-shaped topmark",
        "a special purpose navigation buoy painted yellow",
        "a yellow maritime buoy marking a special area",
        "a special mark for cables pipelines or exercise zones",
        "a yellow buoy marking a special area without topmark",
    ],
    "mooring": [
        "a white mooring buoy with blue horizontal band",
        "a mooring buoy for vessel attachment",
        "a white buoy used for mooring boats",
        "a round mooring buoy in a harbor or anchorage",
        "a mooring buoy with ring or chain attachment",
    ],
    "other": [
        "a navigation buoy of unknown or non-standard type",
        "a maritime buoy that does not match standard IALA categories",
        "a miscellaneous floating navigation marker",
        "a non-standard buoy or floating mark",
        "an unidentified maritime buoy",
        "an inland waterway buoy",
        "a non-IALA navigation marker",
    ],
}

# ── DINOv2 preprocessing ──────────────────────────────────────────────────────
def build_dinov2_transform():
    """Standard ImageNet-style preprocessing for DINOv2."""
    return T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


# ── Training augmentation for supervised fine-tuning ───────────────────────────
def build_train_transform():
    """Augmentation for supervised training. NO vertical flip (band order is semantic)."""
    return T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def build_val_transform():
    """Validation/test preprocessing (same as DINOv2)."""
    return build_dinov2_transform()


# ── Image extensions ───────────────────────────────────────────────────────────
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ── FocalLoss for class-balance experiment ────────────────────────────────

class FocalLoss(nn.Module):
    """Focal Loss (Lin et al., 2017) with per-class alpha weighting."""

    def __init__(self, alpha: torch.Tensor | None = None, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal = alpha_t * focal
        return focal.mean()


# ── Augmentation configs for augmentation study ──────────────────────────

_NORM = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

AUGMENTATION_CONFIGS = {
    "full": T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.ToTensor(),
        _NORM,
    ]),
    "none": T.Compose([
        T.Resize(256, interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(224),
        T.ToTensor(),
        _NORM,
    ]),
    "hflip_only": T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        _NORM,
    ]),
    "color_only": T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.ToTensor(),
        _NORM,
    ]),
    "with_vflip": T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        T.ToTensor(),
        _NORM,
    ]),
}


# ── Curriculum learning phases ────────────────────────────────────────────

CURRICULUM_PHASES = [
    {
        "name": "easy",
        "classes": ["lateral_green", "lateral_red", "other"],
        "epochs": 10,
    },
    {
        "name": "medium",
        "classes": ["lateral_green", "lateral_red", "other",
                    "safe_water", "special", "mooring"],
        "epochs": 10,
    },
    {
        "name": "hard",
        "classes": CLASS_NAMES,  # all 10
        "epochs": 10,
    },
]


# ── IALA color band patterns (HSV-based) ─────────────────────────────────
# Each entry: list of dominant color names from top strip to bottom strip.
# Used by the band-order detector (D1 experiment).

IALA_BAND_PATTERNS = {
    "cardinal_north": ["black", "black", "yellow", "yellow", "yellow"],
    "cardinal_east":  ["black", "yellow", "yellow", "yellow", "black"],
    "cardinal_south": ["yellow", "yellow", "yellow", "black", "black"],
    "cardinal_west":  ["yellow", "black", "black", "black", "yellow"],
    "lateral_green":  ["green", "green", "green", "green", "green"],
    "lateral_red":    ["red", "red", "red", "red", "red"],
    "safe_water":     ["red_white", "red_white", "red_white", "red_white", "red_white"],
    "special":        ["yellow", "yellow", "yellow", "yellow", "yellow"],
    "mooring":        ["white", "white", "blue", "white", "white"],
    "other":          [],  # no canonical pattern
}
