"""Qualitative examples figure: correct and incorrect high-safety-cost classifications.

Re-runs DINOv3-B + Band features + LogReg (best model) across 5-fold CV,
collects per-sample predictions, and generates a horizontal figure with
4 boxed groups (2 examples each) arranged side-by-side.

Usage:
    python benchmark/plot_qualitative.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from config import (
    CLASS_DISPLAY,
    CLASS_NAMES,
    DATA_ROOT,
    EMBEDDINGS_DIR,
    FIGURES_DIR,
    SAFETY_COST_MATRIX,
    SEED,
)
from splits import load_splits

# Chosen qualitative seed (v02 selected from 10 variants)
_QUAL_SEED = 34

# ── Style (match visualize.py) ───────────────────────────────────────────────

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

# Short display names for sub-image labels (prefix omitted — clear from group title)
_SHORT = {
    "cardinal_east": "E",
    "cardinal_north": "N",
    "cardinal_south": "S",
    "cardinal_west": "W",
    "lateral_green": "Stbd",
    "lateral_red": "Port",
    "safe_water": "Safe Wtr",
    "special": "Special",
    "mooring": "Mooring",
    "other": "Other",
}


def _short(cls_idx: int) -> str:
    return _SHORT.get(CLASS_NAMES[cls_idx], CLASS_NAMES[cls_idx])


def collect_predictions() -> list[dict]:
    """Re-run best model (DINOv3-B + Band + LogReg) and collect per-sample predictions."""
    import torch

    folds, rel_paths, _ = load_splits()
    labels = np.array(json.load(open(EMBEDDINGS_DIR / "labels.json")))

    X_dino3 = torch.load(EMBEDDINGS_DIR / "dinov3_vitb16.pt", weights_only=True).numpy()
    X_band = torch.load(EMBEDDINGS_DIR / "band_features.pt", weights_only=True).numpy()

    # Fused: concat + L2-normalize
    X = np.concatenate([X_dino3, X_band], axis=1)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-8)

    samples = []
    for fold_data in folds:
        train_idx = np.array(fold_data["train_indices"])
        val_idx = np.array(fold_data["val_indices"])

        clf = GridSearchCV(
            LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial"),
            {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
            cv=3, scoring="accuracy", n_jobs=-1,
        )
        clf.fit(X[train_idx], labels[train_idx])
        y_pred = clf.predict(X[val_idx])

        for idx, pred in zip(val_idx, y_pred):
            true_label = int(labels[idx])
            pred_label = int(pred)
            cost = float(SAFETY_COST_MATRIX[true_label, pred_label])
            samples.append({
                "path": rel_paths[idx],
                "y_true": true_label,
                "y_pred": pred_label,
                "cost": cost,
                "correct": true_label == pred_label,
            })

    return samples


def plot_qualitative_examples(samples: list[dict], seed: int = _QUAL_SEED):
    """Create a full-width figure with 4 boxed groups side-by-side, 2 examples each.

    Layout (horizontal):
      [ Opposite cardinal ] [ Lateral port/stbd ] [ Adjacent cardinal ] [ Correct high-stakes ]
      [  img1    img2     ] [  img1    img2     ] [  img1    img2     ] [  img1    img2       ]
      [  lbl1    lbl2     ] [  lbl1    lbl2     ] [  lbl1    lbl2     ] [  lbl1    lbl2       ]

    Each group has a title on top, 2 images, labels below, and a box around the group.
    """
    rng = np.random.RandomState(seed)
    n_per_group = 2

    # ── Collect error pools ───────────────────────────────────────────────
    opposite_cardinal = [s for s in samples if not s["correct"] and s["cost"] == 10]
    lateral_errors = [s for s in samples if not s["correct"] and s["cost"] == 8]
    adjacent_cardinal = [s for s in samples if not s["correct"] and s["cost"] == 5]

    def _pick(pool, n):
        if len(pool) <= n:
            return pool
        idx = rng.choice(len(pool), n, replace=False)
        return [pool[i] for i in idx]

    # Correct high-stakes: one cardinal + one lateral for diversity
    correct_diverse = []
    for cls_name in ["cardinal_east", "lateral_red"]:
        cls_idx = CLASS_NAMES.index(cls_name)
        pool = [s for s in samples if s["correct"] and s["y_true"] == cls_idx]
        if pool:
            correct_diverse.append(pool[rng.randint(len(pool))])

    groups = [
        ("Opposite cardinal\n(cost 10)", _pick(opposite_cardinal, n_per_group), True),
        ("Lateral port/stbd\n(cost 8)", _pick(lateral_errors, n_per_group), True),
        ("Adjacent cardinal\n(cost 5)", _pick(adjacent_cardinal, n_per_group), True),
        ("Correct\nhigh-stakes", correct_diverse, False),
    ]

    # Filter out empty groups
    groups = [(label, exs, is_err) for label, exs, is_err in groups if exs]
    n_groups = len(groups)

    # ── Figure layout ─────────────────────────────────────────────────────
    # Full-width CVPR figure: ~7 inches wide
    fig_w = 7.0
    fig_h = 2.6

    fig = plt.figure(figsize=(fig_w, fig_h))

    # Outer GridSpec: 1 row × n_groups columns (one per group)
    outer_gs = gridspec.GridSpec(
        1, n_groups, wspace=0.20, figure=fig,
        left=0.01, right=0.99, top=0.95, bottom=0.02,
    )

    for g, (group_label, examples, is_error) in enumerate(groups):
        # Inner GridSpec within each group: 3 rows × 2 cols
        # Row 0: title, Row 1: images, Row 2: labels
        inner_gs = gridspec.GridSpecFromSubplotSpec(
            3, n_per_group,
            subplot_spec=outer_gs[0, g],
            height_ratios=[0.30, 1.0, 0.18],
            wspace=0.10, hspace=0.06,
        )

        border_color = "#cc0000" if is_error else "#009639"
        text_color = "#cc0000" if is_error else "#006400"

        # Title spanning both columns
        ax_title = fig.add_subplot(inner_gs[0, :])
        ax_title.axis("off")
        ax_title.text(0.5, 0.5, group_label,
                      ha="center", va="center",
                      fontsize=9, fontweight="bold",
                      color=text_color,
                      transform=ax_title.transAxes)

        # Images and labels
        for c in range(n_per_group):
            ax_img = fig.add_subplot(inner_gs[1, c])
            ax_lbl = fig.add_subplot(inner_gs[2, c])
            ax_lbl.axis("off")

            if c < len(examples):
                ex = examples[c]
                img_path = DATA_ROOT / ex["path"]
                img = Image.open(img_path).convert("RGB")

                # Turn off axis completely, then show image
                ax_img.axis("off")
                ax_img.imshow(img)

                # Sub-image label
                if is_error:
                    lbl = f"{_short(ex['y_true'])} -> {_short(ex['y_pred'])}"
                else:
                    lbl = _short(ex["y_true"])
                ax_lbl.text(0.5, 0.9, lbl, ha="center", va="top",
                            fontsize=7.5, color="#333333",
                            transform=ax_lbl.transAxes)
            else:
                ax_img.axis("off")

        # ── Draw box around entire group using figure-level coordinates ───
        bbox = outer_gs[0, g].get_position(fig)

        pad_x = 0.006
        pad_y = 0.012
        rect = mpatches.FancyBboxPatch(
            (bbox.x0 - pad_x, bbox.y0 - pad_y),
            bbox.width + 2 * pad_x,
            bbox.height + 2 * pad_y,
            boxstyle="round,pad=0.006",
            linewidth=1.2,
            edgecolor=border_color,
            facecolor="none",
            transform=fig.transFigure,
            clip_on=False,
        )
        fig.patches.append(rect)

    out = FIGURES_DIR / "qualitative_examples.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out}")


def generate_variants(samples: list[dict], n_variants: int = 10):
    """Generate N qualitative figure variants with different random seeds."""
    import shutil
    var_dir = FIGURES_DIR / "qualitative_variants"
    var_dir.mkdir(exist_ok=True)
    for v in range(1, n_variants + 1):
        seed = v * 17
        print(f"  Variant v{v:02d} (seed={seed})...")
        plot_qualitative_examples(samples, seed=seed)
        shutil.copy(FIGURES_DIR / "qualitative_examples.png",
                    var_dir / f"qualitative_v{v:02d}.png")
    print(f"Variants saved to {var_dir}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", action="store_true",
                        help="Generate 10 seed variants for visual review")
    args = parser.parse_args()

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Collecting per-sample predictions (DINOv3-B + Band + LogReg)...")
    samples = collect_predictions()

    n_correct = sum(1 for s in samples if s["correct"])
    n_errors = len(samples) - n_correct
    print(f"  Total: {len(samples)} samples, {n_correct} correct, {n_errors} errors")

    # Print high-cost error summary
    high_cost = [s for s in samples if not s["correct"] and s["cost"] >= 5]
    print(f"  High-cost errors (cost >= 5): {len(high_cost)}")
    pair_counts = Counter(
        (CLASS_NAMES[s["y_true"]], CLASS_NAMES[s["y_pred"]], s["cost"])
        for s in high_cost
    )
    for (true_cls, pred_cls, cost), count in pair_counts.most_common():
        print(f"    {true_cls} -> {pred_cls} (cost {int(cost)}): {count}")

    # ── Dangerous confusion rates (DCR) ──────────────────────────────────
    dangerous_pairs = [
        ("Cardinal N↔S", "cardinal_north", "cardinal_south"),
        ("Cardinal E↔W", "cardinal_east", "cardinal_west"),
        ("Lateral Port↔Stbd", "lateral_red", "lateral_green"),
    ]
    print("\n  Dangerous Confusion Rates (DINOv3-B + Band + LogReg):")
    for label, cls_a, cls_b in dangerous_pairs:
        idx_a = CLASS_NAMES.index(cls_a)
        idx_b = CLASS_NAMES.index(cls_b)
        pool = [s for s in samples if s["y_true"] in (idx_a, idx_b)]
        confused = [s for s in pool if
                    (s["y_true"] == idx_a and s["y_pred"] == idx_b) or
                    (s["y_true"] == idx_b and s["y_pred"] == idx_a)]
        rate = len(confused) / max(len(pool), 1) * 100
        print(f"    {label}: {rate:.1f}% ({len(confused)}/{len(pool)})")

    if args.variants:
        print("\nGenerating 10 seed variants...")
        generate_variants(samples)
    else:
        print("\nGenerating figure...")
        plot_qualitative_examples(samples)


if __name__ == "__main__":
    main()
