"""Publication figures for the IALA buoy classification paper.

Generates:
  1. class_samples.pdf             — 10×5 grid of class examples
  2. confusion_matrix_dinov3.pdf   — 10×10 row-normalized heatmap (DINOv3-B)
  3. umap_embedding.pdf            — DINOv2 embedding UMAP visualization
  4. learning_curves.pdf           — Accuracy vs N_per_class for k-NN
  5. per_class_f1.pdf              — Grouped bar chart of per-class F1
  6. dataset_stats.pdf             — Class distribution + source diversity
  7. umap_embedding_dinov3.pdf     — DINOv3 embedding UMAP visualization

Usage:
    python benchmark/visualize.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import umap
from PIL import Image
from sklearn.metrics import confusion_matrix

from config import (
    CLASS_DISPLAY,
    CLASS_NAMES,
    DATA_ROOT,
    EMBEDDINGS_DIR,
    FIGURES_DIR,
    IMG_EXTS,
    METRICS_DIR,
    MBS_GROUPS,
    PLOT_ORDER,
    SAFETY_COST_MATRIX,
    SEED,
)

# ── Style ──────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Color palette: one color per MBS group (IALA-aligned hues)
MBS_COLORS = {
    # Cardinals: dominant band color per IALA spec; black adjusted for visibility
    "cardinal_north": "#3a3a3a",   # near-black (N = black over yellow → black dominant)
    "cardinal_east":  "#7a5a00",   # dark amber (E = black-yellow-black → balanced dark)
    "cardinal_south": "#b89000",   # dark gold  (S = yellow over black → yellow dominant)
    "cardinal_west":  "#9a8000",   # olive gold (W = yellow-black-yellow → yellow exterior)
    # Laterals: direct IALA colors
    "lateral_green":  "#009639",   # IALA green (starboard)
    "lateral_red":    "#cc0000",   # IALA red   (port)
    # Other MBS
    "safe_water":     "#dd4477",   # pink (red-white stripe → blended magenta-pink)
    "special":        "#e08000",   # orange (IALA yellow shifted for contrast vs cardinal gold)
    "mooring":        "#0055a4",   # IALA blue
    "other":          "#888888",   # IALA gray
}

# Directional markers for cardinals (matches IALA topmark conventions); circles elsewhere
UMAP_MARKERS = {
    "cardinal_north": "^",   # ▲ upward triangle   (N topmark = two cones up)
    "cardinal_east":  ">",   # ▶ right triangle    (E topmark = cones base-to-base)
    "cardinal_south": "v",   # ▼ downward triangle (S topmark = two cones down)
    "cardinal_west":  "<",   # ◀ left triangle     (W topmark = cones apex-to-apex)
}


def _display(cls: str) -> str:
    return CLASS_DISPLAY.get(cls, cls)


# ── Figure 1: Class Samples Grid ──────────────────────────────────────────────

# Short column header labels (classes as columns)
_SAMPLE_HEADER = {
    "lateral_green":   "Lat. Stbd",
    "lateral_red":     "Lat. Port",
    "cardinal_north":  "Card. N",
    "cardinal_east":   "Card. E",
    "cardinal_south":  "Card. S",
    "cardinal_west":   "Card. W",
    "safe_water":      "Safe Water",
    "special":         "Special",
    "mooring":         "Mooring",
    "other":           "Other",
}


def plot_class_samples(n_rows: int = 3, seed: int = 119):
    """3×10 grid: classes as columns, 3 random samples per class as rows.

    Two-level column headers:
      Row 0 (group):  "Lateral" spanning cols 0-1, "Cardinal" spanning cols 2-5
      Row 1 (class):  individual short label per column

    Both header rows use a dedicated GridSpec slice so all labels sit at a
    uniform height regardless of individual image aspect ratios.
    """
    rng = np.random.RandomState(seed)
    n_cls = len(PLOT_ORDER)

    _COLUMN_GROUPS = [
        ("Lateral",  0, 2),
        ("Cardinal", 2, 6),
    ]

    group_ratio = 0.18
    title_ratio = 0.22
    fig = plt.figure(figsize=(7.0, n_rows * 0.75 + 0.75))
    gs = gridspec.GridSpec(
        n_rows + 2, n_cls,
        height_ratios=[group_ratio, title_ratio] + [1.0] * n_rows,
        wspace=0.03, hspace=0.05,
        figure=fig,
    )

    # ── Group header row (row 0) ───────────────────────────────────────────
    for label, c0, c1 in _COLUMN_GROUPS:
        ax_grp = fig.add_subplot(gs[0, c0:c1])
        ax_grp.axis("off")
        ax_grp.text(0.5, 0.62, label,
                    ha="center", va="center", fontsize=7, fontweight="bold",
                    transform=ax_grp.transAxes)
        ax_grp.plot([0.04, 0.96], [0.18, 0.18], transform=ax_grp.transAxes,
                    color="#555555", linewidth=0.6, clip_on=False)

    # ── Column header row (row 1) ──────────────────────────────────────────
    for col, cls_name in enumerate(PLOT_ORDER):
        ax_hdr = fig.add_subplot(gs[1, col])
        ax_hdr.axis("off")
        ax_hdr.text(0.5, 0.5, _SAMPLE_HEADER.get(cls_name, cls_name),
                    ha="center", va="center", fontsize=6.5,
                    transform=ax_hdr.transAxes)

    # ── Image rows (rows 2 … n_rows+1) ────────────────────────────────────
    for col, cls_name in enumerate(PLOT_ORDER):
        cls_dir = DATA_ROOT / cls_name
        images = sorted([p for p in cls_dir.iterdir()
                         if p.is_file() and p.suffix.lower() in IMG_EXTS])
        selected = rng.choice(len(images), min(n_rows, len(images)), replace=False)

        for row in range(n_rows):
            ax = fig.add_subplot(gs[row + 2, col])
            ax.axis("off")
            if row < len(selected):
                img = Image.open(images[selected[row]]).convert("RGB")
                ax.imshow(img)

    out = FIGURES_DIR / "class_samples.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ── Safety Cost Matrix Heatmap ────────────────────────────────────────────────

def plot_safety_cost_matrix():
    """10×10 safety cost matrix heatmap with integer annotations."""
    # Reorder from CLASS_NAMES order to PLOT_ORDER
    idx = [CLASS_NAMES.index(c) for c in PLOT_ORDER]
    cm = SAFETY_COST_MATRIX[np.ix_(idx, idx)]

    display_names = [_display(c) for c in PLOT_ORDER]

    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    im = ax.imshow(cm, cmap="YlOrRd", vmin=0, vmax=10, aspect="equal")

    # Annotate with integer cost values
    for i in range(len(PLOT_ORDER)):
        for j in range(len(PLOT_ORDER)):
            val = int(cm[i, j])
            color = "white" if cm[i, j] > 6 else "black"
            weight = "bold" if val >= 5 else "normal"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=5, color=color, fontweight=weight)

    ax.set_xticks(range(len(PLOT_ORDER)))
    ax.set_yticks(range(len(PLOT_ORDER)))
    ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=6)
    ax.set_yticklabels(display_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Cost")

    out = FIGURES_DIR / "safety_cost_matrix.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")


# ── Figure 2: Confusion Matrix ────────────────────────────────────────────────

def _plot_confusion_matrix_from_file(cm_path: Path, title: str, out_stem: str):
    """Row-normalized 10×10 heatmap with count annotations."""
    if not cm_path.exists():
        print(f"Skipping confusion matrix (not found: {cm_path})")
        return

    cm = np.load(cm_path)
    # Reorder rows/cols from CLASS_NAMES order to PLOT_ORDER
    idx = [CLASS_NAMES.index(c) for c in PLOT_ORDER]
    cm = cm[np.ix_(idx, idx)]
    # Row-normalize (recall)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = cm / np.maximum(row_sums, 1)

    display_names = [_display(c) for c in PLOT_ORDER]

    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1, aspect="equal")

    # Annotate with counts
    for i in range(len(PLOT_ORDER)):
        for j in range(len(PLOT_ORDER)):
            val = cm[i, j]
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            if val > 0:
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=5, color=color)

    ax.set_xticks(range(len(PLOT_ORDER)))
    ax.set_yticks(range(len(PLOT_ORDER)))
    ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=6)
    ax.set_yticklabels(display_names, fontsize=6)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Recall")

    out = FIGURES_DIR / f"{out_stem}.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")


def plot_confusion_matrix():
    """Plot confusion matrix for DINOv3-B (best model)."""
    _plot_confusion_matrix_from_file(
        METRICS_DIR / "confusion_matrix_dinov3.npy",
        "Confusion Matrix (DINOv3-B/16 + LogReg, 5-fold CV)",
        "confusion_matrix_dinov3",
    )


# ── Figure 3: UMAP Embedding ──────────────────────────────────────────────────

def plot_umap():
    """UMAP visualization of DINOv2-B embeddings colored by class."""
    import torch

    X = torch.load(EMBEDDINGS_DIR / "dinov2_vitb14.pt", weights_only=True).numpy()
    with (EMBEDDINGS_DIR / "labels.json").open("r") as f:
        labels = np.array(json.load(f))

    print("  Computing UMAP (this may take a minute)...")
    reducer = umap.UMAP(
        n_neighbors=20,
        min_dist=0.05,
        metric="cosine",
        random_state=SEED,
    )
    coords = reducer.fit_transform(X)

    fig, ax = plt.subplots(figsize=(7, 6))

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        mask = labels == cls_idx
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=MBS_COLORS[cls_name],
            label=_display(cls_name),
            s=12, alpha=0.7, edgecolors="none",
        )

    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7,
              markerscale=1.5, frameon=False)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("DINOv2 ViT-B/14 Embedding Space (UMAP)")
    ax.set_xticks([])
    ax.set_yticks([])

    out = FIGURES_DIR / "umap_embedding.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")


# ── Figure 7: DINOv3 UMAP Embedding ─────────────────────────────────────

def plot_umap_dinov3():
    """UMAP visualization of DINOv3 ViT-B/16 embeddings colored by class."""
    import torch

    emb_path = EMBEDDINGS_DIR / "dinov3_vitb16.pt"
    if not emb_path.exists():
        print(f"Skipping DINOv3 UMAP (not found: {emb_path})")
        return

    X = torch.load(emb_path, weights_only=True).numpy()
    with (EMBEDDINGS_DIR / "labels.json").open("r") as f:
        labels = np.array(json.load(f))

    print("  Computing UMAP for DINOv3 (this may take a minute)...")
    reducer = umap.UMAP(
        n_neighbors=20,
        min_dist=0.05,
        metric="cosine",
        random_state=SEED,
    )
    coords = reducer.fit_transform(X)

    fig, ax = plt.subplots(figsize=(7, 6))

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        mask = labels == cls_idx
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=MBS_COLORS[cls_name],
            label=_display(cls_name),
            s=12, alpha=0.7, edgecolors="none",
        )

    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7,
              markerscale=1.5, frameon=False)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title("DINOv3 ViT-B/16 Embedding Space (UMAP)")
    ax.set_xticks([])
    ax.set_yticks([])

    out = FIGURES_DIR / "umap_embedding_dinov3.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")


def plot_umap_paper():
    """Single-column DINOv3-B UMAP for the main paper figure."""
    import torch

    emb_path = EMBEDDINGS_DIR / "dinov3_vitb16.pt"
    if not emb_path.exists():
        print(f"Skipping UMAP paper figure (not found: {emb_path})")
        return

    X = torch.load(emb_path, weights_only=True).numpy()
    with (EMBEDDINGS_DIR / "labels.json").open("r") as f:
        labels = np.array(json.load(f))

    print("  Computing UMAP for paper figure...")
    reducer = umap.UMAP(n_neighbors=20, min_dist=0.05,
                        metric="cosine", random_state=SEED)
    coords = reducer.fit_transform(X)

    fig, ax = plt.subplots(figsize=(3.4, 3.2))

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        mask = labels == cls_idx
        marker = UMAP_MARKERS.get(cls_name, "o")
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=MBS_COLORS[cls_name],
                   marker=marker,
                   label=_display(cls_name),
                   s=12, alpha=0.75, edgecolors="none")

    ax.legend(loc="upper right", fontsize=5.5, markerscale=1.2, ncol=2,
              frameon=True, framealpha=0.88, edgecolor="#cccccc",
              handletextpad=0.3, borderpad=0.4, columnspacing=0.5)
    ax.set_xlabel("UMAP 1", fontsize=7)
    ax.set_ylabel("UMAP 2", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_xticks([])
    ax.set_yticks([])

    out = FIGURES_DIR / "umap_embedding_dinov3.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ── Figure 4: Few-Shot Learning Curves ────────────────────────────────────────

def plot_learning_curves():
    """Accuracy vs N_per_class for k=1,3,5 for DINOv2-B and DINOv3-B."""
    csv_path = METRICS_DIR / "e3_few_shot.csv"
    if not csv_path.exists():
        print(f"Skipping learning curves (not found: {csv_path})")
        return

    df = pd.read_csv(csv_path)

    # Determine backbones available
    has_backbone_col = "backbone" in df.columns
    if has_backbone_col:
        backbones = [b for b in ["DINOv2-B", "DINOv3-B"] if b in df["backbone"].unique()]
    else:
        backbones = ["DINOv2-B"]

    # Use macro-F1 as the primary few-shot metric
    metric_col = "macro_f1"
    ylabel = "Macro F1"

    # Sort n_per_class numerically, with "all" at the end
    all_n = df["n_per_class"].unique()
    numeric_n = sorted([v for v in all_n if str(v) != "all"], key=lambda x: int(x))
    if any(str(v) == "all" for v in all_n):
        numeric_n = numeric_n + ["all"]
    n_values = numeric_n

    backbone_colors  = {"DINOv2-B": "#1f77b4", "DINOv3-B": "#2ca02c"}
    backbone_markers = {"DINOv2-B": "o",       "DINOv3-B": "s"}
    backbone_lines   = {"DINOv2-B": "--",       "DINOv3-B": "-"}
    backbone_labels  = {"DINOv2-B": "DINOv2-B (k=5)", "DINOv3-B": "DINOv3-B (k=5)"}

    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    for backbone in backbones:
        df_b = df[df["backbone"] == backbone] if has_backbone_col else df
        means, stds, x_pos = [], [], []
        for i, n in enumerate(n_values):
            sub = df_b[(df_b["n_per_class"] == n) & (df_b["k"] == 5)]
            if len(sub) > 0:
                means.append(sub[metric_col].mean())
                stds.append(sub[metric_col].std())
                x_pos.append(i)

        ax.errorbar(x_pos, means, yerr=stds,
                    label=backbone_labels.get(backbone, backbone),
                    marker=backbone_markers.get(backbone, "o"),
                    color=backbone_colors.get(backbone, "C0"),
                    capsize=3, linewidth=1.5, markersize=4,
                    linestyle=backbone_lines.get(backbone, "-"), alpha=0.9)

    ax.set_xticks(range(len(n_values)))
    ax.set_xticklabels([str(n) for n in n_values], fontsize=7)
    ax.set_xlabel("Labeled Examples per Class", fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.legend(fontsize=7, handlelength=2.5)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    fig.tight_layout()
    out = FIGURES_DIR / "learning_curves.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ── Figure 5: Per-Class F1 Bar Chart ──────────────────────────────────────────

def plot_per_class_f1():
    """Paired dot plot: one row per class, two backbone pairs offset vertically.

    For each class, DINOv2-B and DINOv3-B each show an RGB dot and a Grayscale
    dot connected by a line whose length encodes the F1 drop from removing color.
    """
    gray_path = METRICS_DIR / "exp_grayscale.csv"
    if not gray_path.exists():
        print(f"Skipping per-class F1 (not found: {gray_path})")
        return

    df = pd.read_csv(gray_path)
    df = df[df["class"] != "OVERALL"]

    display_names = [_display(c) for c in PLOT_ORDER]
    n_cls = len(PLOT_ORDER)
    y = np.arange(n_cls)
    offset = 0.15  # vertical offset between backbones

    # Colors: each backbone gets a distinct hue, filled=RGB, open=Grayscale
    v2_color = "#1f77b4"
    v3_color = "#2ca02c"
    drop_alpha = 0.4

    fig, ax = plt.subplots(figsize=(3.4, 3.8))

    for bi, (backbone, color, label_prefix) in enumerate([
        ("DINOv2-B", v2_color, "DINOv2-B"),
        ("DINOv3-B", v3_color, "DINOv3-B"),
    ]):
        dy = -offset if bi == 0 else offset
        sub_rgb = df[(df["backbone"] == backbone) & (df["mode"] == "RGB")]
        sub_gray = df[(df["backbone"] == backbone) & (df["mode"] == "Grayscale")]

        f1_rgb, f1_gray = [], []
        for cls in PLOT_ORDER:
            row_r = sub_rgb[sub_rgb["class"] == cls]
            row_g = sub_gray[sub_gray["class"] == cls]
            f1_rgb.append(row_r["f1"].values[0] if len(row_r) > 0 else 0)
            f1_gray.append(row_g["f1"].values[0] if len(row_g) > 0 else 0)

        f1_rgb = np.array(f1_rgb)
        f1_gray = np.array(f1_gray)

        # Connecting lines
        for i in range(n_cls):
            ax.plot([f1_gray[i], f1_rgb[i]], [y[i] + dy, y[i] + dy],
                    color=color, linewidth=1.5, alpha=drop_alpha, zorder=1)

        # RGB dots (filled)
        ax.scatter(f1_rgb, y + dy, color=color, s=28, zorder=2,
                   edgecolors="white", linewidths=0.3,
                   label=f"{label_prefix} RGB")
        # Grayscale dots (open/diamond)
        ax.scatter(f1_gray, y + dy, facecolors="white", edgecolors=color,
                   s=28, zorder=2, linewidths=1.0, marker="D",
                   label=f"{label_prefix} Gray")

    ax.set_yticks(y)
    ax.set_yticklabels(display_names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0.1, 1.02)
    ax.set_xlabel("F1 Score", fontsize=8)
    ax.grid(axis="x", alpha=0.2)
    ax.tick_params(axis="x", labelsize=7)
    ax.legend(loc="lower left", fontsize=5.5, ncol=1, handletextpad=0.3,
              columnspacing=0.8)

    out = FIGURES_DIR / "per_class_f1.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ── Figure 6: Dataset Statistics ──────────────────────────────────────────────

def plot_dataset_stats():
    """Class distribution horizontal bar chart with IALA-accurate band colors."""
    from matplotlib.patches import Rectangle

    counts = {}
    for cls_name in CLASS_NAMES:
        cls_dir = DATA_ROOT / cls_name
        if not cls_dir.is_dir():
            counts[cls_name] = 0
            continue
        files = [p for p in cls_dir.iterdir()
                 if p.is_file() and p.suffix.lower() in IMG_EXTS]
        counts[cls_name] = len(files)

    # IALA band patterns: list of colors from top to bottom within each bar.
    # Horizontal bars are drawn bottom-up, so bands[0] = topmost stripe.
    IALA_BLACK = "#1a1a1a"
    IALA_YELLOW = "#FFD300"
    IALA_RED = "#CC0000"
    IALA_GREEN = "#009639"
    IALA_WHITE = "#FFFFFF"
    IALA_BLUE = "#0055A4"
    IALA_GRAY = "#999999"

    band_patterns = {
        "cardinal_north":    [IALA_BLACK, IALA_YELLOW],
        "cardinal_east":     [IALA_BLACK, IALA_YELLOW, IALA_BLACK],
        "cardinal_south":    [IALA_YELLOW, IALA_BLACK],
        "cardinal_west":     [IALA_YELLOW, IALA_BLACK, IALA_YELLOW],
        "lateral_red":       [IALA_RED],
        "lateral_green":     [IALA_GREEN],
        "safe_water":        [IALA_RED, IALA_WHITE, IALA_RED, IALA_WHITE,
                              IALA_RED, IALA_WHITE, IALA_RED],
        "special":           [IALA_YELLOW],
        "mooring":           [IALA_WHITE, IALA_BLUE, IALA_WHITE],
        "other":             [IALA_GRAY],
    }

    fig, ax = plt.subplots(figsize=(3.4, 2.8))

    plot_order = PLOT_ORDER

    display_names = [_display(c) for c in plot_order]
    bar_height = 0.7
    y_positions = np.arange(len(plot_order))

    for i, cls_name in enumerate(plot_order):
        width = counts[cls_name]
        bands = band_patterns[cls_name]
        n_bands = len(bands)
        y_base = y_positions[i] - bar_height / 2

        if cls_name == "safe_water":
            # Vertical stripes along bar width (matching actual buoy appearance)
            n_stripes = len(bands)
            stripe_w = width / n_stripes
            for j, color in enumerate(bands):
                rect = Rectangle((j * stripe_w, y_base), stripe_w, bar_height,
                                  facecolor=color, edgecolor="none")
                ax.add_patch(rect)
        else:
            # Horizontal bands: bands[0] = top of buoy = visual top.
            # With inverted y-axis, lower y values appear higher on screen,
            # so bands[0] is drawn at y_base (lowest y = visual top).
            stripe_h = bar_height / n_bands
            for j, color in enumerate(bands):
                y_stripe = y_base + j * stripe_h
                rect = Rectangle((0, y_stripe), width, stripe_h,
                                  facecolor=color, edgecolor="none")
                ax.add_patch(rect)

        # Thin black border around the full bar
        border = Rectangle((0, y_base), width, bar_height,
                            facecolor="none", edgecolor="#333333", linewidth=0.5)
        ax.add_patch(border)

        # Count annotation
        ax.text(width + 3, y_positions[i], str(width),
                va="center", fontsize=6)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(display_names)
    ax.invert_yaxis()
    ax.set_xlabel("Number of Images", fontsize=8)
    ax.set_xlim(0, max(counts.values()) * 1.15)
    ax.set_ylim(len(CLASS_NAMES) - 0.5, -0.5)
    ax.tick_params(axis='y', labelsize=7)
    ax.tick_params(axis='x', labelsize=7)
    plt.tight_layout()

    out = FIGURES_DIR / "dataset_stats.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")

# ── Figure 8: Augmentation Comparison ────────────────────────────────────

def plot_augmentation_comparison():
    """Grouped bar chart comparing augmentation configs across architectures."""
    csv_path = METRICS_DIR / "exp_augmentation.csv"
    if not csv_path.exists():
        print(f"Skipping augmentation comparison (not found: {csv_path})")
        return

    df = pd.read_csv(csv_path)
    methods = df["method"].unique()
    aug_configs = df["aug_config"].unique()

    fig, ax = plt.subplots(figsize=(8, 4))
    n_methods = len(methods)
    width = 0.8 / n_methods
    x = np.arange(len(aug_configs))

    for i, method in enumerate(methods):
        sub = df[df["method"] == method]
        vals = [sub[sub["aug_config"] == a]["macro_f1"].values[0]
                if len(sub[sub["aug_config"] == a]) > 0 else 0 for a in aug_configs]
        offset = (i - n_methods / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=method, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(aug_configs, rotation=30, ha="right")
    ax.set_ylabel("Macro F1")
    ax.set_title("Augmentation Strategy Comparison")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)

    out = FIGURES_DIR / "augmentation_comparison.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")


# ── Figure 9: Hierarchical vs Flat ───────────────────────────────────────

def plot_hierarchical_comparison():
    """Bar chart comparing grouped, flat, and hierarchical classification accuracy."""
    hier_path = METRICS_DIR / "exp_hierarchical.csv"
    e2_path = METRICS_DIR / "e2_linear_probe.csv"
    grouped_path = METRICS_DIR / "exp_grouped.csv"
    if not hier_path.exists() or not e2_path.exists():
        print(f"Skipping hierarchical comparison (missing files)")
        return

    df_hier = pd.read_csv(hier_path)
    df_flat = pd.read_csv(e2_path)
    df_grouped = pd.read_csv(grouped_path) if grouped_path.exists() else None

    backbones = df_hier["backbone"].unique()
    fig, ax = plt.subplots(figsize=(6, 4))
    x = np.arange(len(backbones))
    n_bars = 3 if df_grouped is not None else 2
    width = 0.8 / n_bars

    hier_f1 = [df_hier[df_hier["backbone"] == b]["macro_f1"].values[0]
               for b in backbones]

    flat_f1 = []
    for b in backbones:
        # Match backbone name (e.g. "DINOv3-B") to e2 method (e.g. "DINOv3-B/16 + LogReg")
        match = df_flat[df_flat["method"].str.startswith(b)]
        flat_f1.append(match["macro_f1_mean"].values[0] if len(match) > 0 else 0)

    if df_grouped is not None:
        grouped_f1 = []
        for b in backbones:
            match = df_grouped[df_grouped["backbone"] == b]
            grouped_f1.append(match["macro_f1"].values[0] if len(match) > 0 else 0)
        ax.bar(x - width, grouped_f1, width, label="Grouped (6-class)", color="#2ca02c", alpha=0.85)
        ax.bar(x, flat_f1, width, label="Flat (10-class)", color="#1f77b4", alpha=0.85)
        ax.bar(x + width, hier_f1, width, label="Hierarchical (2-stage)", color="#ff7f0e", alpha=0.85)
    else:
        ax.bar(x - width/2, flat_f1, width, label="Flat (10-class)", color="#1f77b4", alpha=0.85)
        ax.bar(x + width/2, hier_f1, width, label="Hierarchical (2-stage)", color="#ff7f0e", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(backbones, fontsize=8)
    ax.set_ylabel("Macro F1")
    ax.set_title("Classification Granularity Comparison")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0.4, 1.0)

    out = FIGURES_DIR / "hierarchical_comparison.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")


# ── Figure 10: Curriculum Learning Progression ───────────────────────────

def plot_curriculum_progression():
    """Line plot showing curriculum vs standard training progression."""
    csv_path = METRICS_DIR / "exp_curriculum.csv"
    if not csv_path.exists():
        print(f"Skipping curriculum progression (not found: {csv_path})")
        return

    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for method in df["method"].unique():
        sub = df[df["method"] == method]
        ax.bar(method, sub["macro_f1"].values[0], alpha=0.85,
               color="#1f77b4" if "curriculum" in method.lower() else "#ff7f0e")

    ax.set_ylabel("Macro F1")
    ax.set_title("Curriculum vs Standard Training (ConvNeXt-Tiny)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 1.05)

    out = FIGURES_DIR / "curriculum_progression.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print(f"Saved: {out}")


# ── Cardinal UMAP with topmark markers ────────────────────────────────────────

def _make_topmark_marker(direction: str) -> plt.matplotlib.path.Path:
    """Create a matplotlib Path shaped like the IALA cardinal topmark.

    North: ▲▲  two upward cones stacked
    South: ▼▼  two downward cones stacked
    East:  ▲▼  base-to-base (points away)
    West:  ▼▲  point-to-point (points toward)
    """
    from matplotlib.path import Path

    gap = 0.15  # vertical gap between the two cones

    def _up_cone(cy):
        """Upward-pointing triangle centered at cy."""
        return [(0, cy + 0.5), (-0.4, cy - 0.3), (0.4, cy - 0.3), (0, cy + 0.5)]

    def _down_cone(cy):
        """Downward-pointing triangle centered at cy."""
        return [(0, cy - 0.5), (-0.4, cy + 0.3), (0.4, cy + 0.3), (0, cy - 0.5)]

    if direction == "north":
        top = _up_cone(0.5 + gap / 2)
        bot = _up_cone(-0.5 - gap / 2)
    elif direction == "south":
        top = _down_cone(0.5 + gap / 2)
        bot = _down_cone(-0.5 - gap / 2)
    elif direction == "east":
        # bases together: top points up, bottom points down
        top = _up_cone(0.5 + gap / 2)
        bot = _down_cone(-0.5 - gap / 2)
    elif direction == "west":
        # points together: top points down, bottom points up
        top = _down_cone(0.5 + gap / 2)
        bot = _up_cone(-0.5 - gap / 2)
    else:
        raise ValueError(f"Unknown direction: {direction}")

    verts = top + bot
    codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY] * 2
    return Path(verts, codes)


def _scatter_cardinal(ax, coords, labels_card, cardinal_classes, show_legend=True):
    """Plot cardinal points with topmark markers on a given axes."""
    colors = {
        "cardinal_north": "#1a1a1a",   # near-black
        "cardinal_south": "#f0c808",   # yellow
        "cardinal_east":  "#1f77b4",   # blue
        "cardinal_west":  "#d62728",   # red
    }
    edge_colors = {
        "cardinal_north": "#f0c808",   # yellow edge on black fill
        "cardinal_south": "#1a1a1a",   # black edge on yellow fill
        "cardinal_east":  "#1a1a1a",   # black edge
        "cardinal_west":  "#1a1a1a",   # black edge
    }
    for cls_name, cls_idx in cardinal_classes.items():
        direction = cls_name.split("_")[1]
        mask = labels_card == cls_idx
        marker = _make_topmark_marker(direction)
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            marker=marker,
            s=120,
            c=colors[cls_name],
            edgecolors=edge_colors[cls_name],
            linewidths=0.8,
            label=_display(cls_name) if show_legend else None,
            alpha=0.85,
            zorder=3,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def plot_umap_cardinal():
    """Side-by-side cardinal UMAP: raw DINOv3-B vs DINOv3-B + Band features."""
    import torch

    emb_path = EMBEDDINGS_DIR / "dinov3_vitb16.pt"
    band_path = EMBEDDINGS_DIR / "band_features.pt"
    if not emb_path.exists():
        print(f"Skipping cardinal UMAP (not found: {emb_path})")
        return
    if not band_path.exists():
        print(f"Skipping cardinal UMAP (not found: {band_path})")
        return

    X_dino = torch.load(emb_path, weights_only=True).numpy()
    X_band = torch.load(band_path, weights_only=True).numpy()
    with (EMBEDDINGS_DIR / "labels.json").open("r") as f:
        labels = np.array(json.load(f))

    # Fused embeddings: DINOv3-B + Band, L2-normalized
    X_fused = np.concatenate([X_dino, X_band], axis=1)
    norms = np.linalg.norm(X_fused, axis=1, keepdims=True)
    X_fused = X_fused / np.maximum(norms, 1e-8)

    cardinal_classes = {
        "cardinal_north": CLASS_NAMES.index("cardinal_north"),
        "cardinal_east":  CLASS_NAMES.index("cardinal_east"),
        "cardinal_south": CLASS_NAMES.index("cardinal_south"),
        "cardinal_west":  CLASS_NAMES.index("cardinal_west"),
    }
    cardinal_mask = np.isin(labels, list(cardinal_classes.values()))
    labels_card = labels[cardinal_mask]
    print(f"  Cardinal points: {cardinal_mask.sum()}")

    # Compute UMAP on full dataset for both feature sets
    umap_kw = dict(n_neighbors=20, min_dist=0.05, metric="cosine",
                   random_state=SEED)

    print("  Computing UMAP (DINOv3-B only)...")
    coords_dino = umap.UMAP(**umap_kw).fit_transform(X_dino)

    print("  Computing UMAP (DINOv3-B + Band)...")
    coords_fused = umap.UMAP(**umap_kw).fit_transform(X_fused)

    # Extract cardinal subsets
    coords_dino_card = coords_dino[cardinal_mask]
    coords_fused_card = coords_fused[cardinal_mask]

    # Two-panel figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 3.5))

    _scatter_cardinal(ax1, coords_dino_card, labels_card, cardinal_classes,
                      show_legend=False)
    ax1.set_title("DINOv3-B", fontsize=9)

    _scatter_cardinal(ax2, coords_fused_card, labels_card, cardinal_classes,
                      show_legend=True)
    ax2.set_title("DINOv3-B + Band", fontsize=9)
    ax2.legend(fontsize=7, markerscale=0.7, frameon=True, framealpha=0.9,
               edgecolor="#cccccc", loc="best")

    fig.tight_layout()
    out = FIGURES_DIR / "umap_cardinal.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


# ── Main───────────────────────────────────────────────────────────────────────

def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating publication figures...\n")

    print("[1/12] Class samples grid")
    plot_class_samples()

    print("\n[2/12] Safety cost matrix")
    plot_safety_cost_matrix()

    print("\n[3/12] Confusion matrix (DINOv3-B)")
    plot_confusion_matrix()

    print("\n[4/13] UMAP embedding (DINOv2)")
    plot_umap()

    print("\n[5/13] UMAP embedding (DINOv3 — paper figure)")
    plot_umap_paper()

    print("\n[6/13] Learning curves")
    plot_learning_curves()

    print("\n[7/13] Per-class F1")
    plot_per_class_f1()

    print("\n[8/13] Dataset statistics")
    plot_dataset_stats()

    print("\n[9/13] Augmentation comparison")
    plot_augmentation_comparison()

    print("\n[10/13] Hierarchical vs flat")
    plot_hierarchical_comparison()

    print("\n[11/11] Cardinal UMAP")
    plot_umap_cardinal()

    print(f"\nAll figures saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
