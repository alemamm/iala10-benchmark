"""Load pre-computed stratified group 5-fold cross-validation splits.

The splits are shipped as JSON files under results/splits/ and should not
be regenerated.  They were created with stratified group k-fold splitting
using source-image grouping (all crops from the same photograph stay in the
same fold) to prevent data leakage.

Usage:
    python benchmark/splits.py          # print split statistics
"""
from __future__ import annotations

import json
from pathlib import Path

from config import CLASS_NAMES, N_FOLDS, SPLITS_DIR


def load_splits() -> tuple[list[dict], list[str], list[int]]:
    """Load the pre-computed splits and manifest.

    Returns (folds, paths, labels) where folds is a list of dicts with
    'fold', 'train_indices', and 'val_indices' keys, and paths/labels
    are ordered lists matching the index space of the folds.

    Raises FileNotFoundError if split files are missing.
    """
    manifest_path = SPLITS_DIR / "manifest.json"
    fold0_path = SPLITS_DIR / "fold_0.json"

    if not manifest_path.exists() or not fold0_path.exists():
        raise FileNotFoundError(
            f"Pre-computed splits not found in {SPLITS_DIR}. "
            "These are shipped with the repository and should not be regenerated."
        )

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    paths = manifest["paths"]
    labels = manifest["labels"]

    folds = []
    for i in range(N_FOLDS):
        with (SPLITS_DIR / f"fold_{i}.json").open("r", encoding="utf-8") as f:
            folds.append(json.load(f))

    return folds, paths, labels


def main():
    print(f"Splits directory: {SPLITS_DIR}")

    folds, paths, labels = load_splits()
    print(f"Loaded {len(paths)} images across {len(CLASS_NAMES)} classes")

    # Print class distribution
    from collections import Counter
    counts = Counter(labels)
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        print(f"  {cls_name}: {counts.get(cls_idx, 0)}")

    # Print fold stats
    for fold in folds:
        i = fold["fold"]
        print(f"  Fold {i}: train={len(fold['train_indices'])}, val={len(fold['val_indices'])}")

    print("\nDone.")


if __name__ == "__main__":
    main()
