"""All experiments and metrics for the IALA buoy classification benchmark.

Experiments:
  E1: Supervised fine-tuning (ResNet-50, ConvNeXt-Tiny)
  E2: Foundation model linear probing (DINOv2-B, DINOv2-L, CLIP-L, DINOv3-S, DINOv3-B × LogReg)
  E3: Few-shot learning curves (DINOv2-B + k-NN)
  E4: CLIP zero-shot classification
  Hybrid: DINOv2 + color features ablation
  Grayscale: DINOv2-B grayscale ablation
  Augmentation: Data augmentation strategy comparison
  Class Balance: Loss/sampling strategy comparison
  Hierarchical: Two-stage MBS group → subtype classification
  SupCon: Supervised contrastive fine-tuning
  Curriculum: Curriculum learning with phased class introduction
  Band Order: IALA color band pattern detection
Usage:
    python benchmark/evaluate.py [--experiments e1 e2 ...] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from config import (
    AUGMENTATION_CONFIGS,
    CLASS_NAMES,
    CURRICULUM_PHASES,
    DATA_ROOT,
    EMBEDDINGS_DIR,
    FocalLoss,
    IALA_BAND_PATTERNS,
    IALA_PROMPTS,
    MBS_GROUPS,
    METRICS_DIR,
    N_FOLDS,
    SAFETY_COST_MATRIX,
    SEED,
    build_train_transform,
    build_val_transform,
)
from splits import load_splits


# ── Metrics ────────────────────────────────────────────────────────────────────

def compute_all_metrics(y_true, y_pred) -> dict:
    """Compute standard classification metrics."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def per_class_metrics(y_true, y_pred) -> dict[str, dict]:
    """Per-class precision, recall, F1."""
    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    return {cls: report[cls] for cls in CLASS_NAMES if cls in report}


def dangerous_confusion_rates(y_true, y_pred) -> dict[str, float]:
    """Rates for safety-critical confusion pairs."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    idx = {c: i for i, c in enumerate(CLASS_NAMES)}

    pairs = {
        "cardinal_N↔S": (idx["cardinal_north"], idx["cardinal_south"]),
        "cardinal_E↔W": (idx["cardinal_east"], idx["cardinal_west"]),
        "lateral_port↔stbd": (idx["lateral_red"], idx["lateral_green"]),
    }

    rates = {}
    for name, (a, b) in pairs.items():
        total_a = cm[a].sum()
        total_b = cm[b].sum()
        confused_ab = cm[a, b] if total_a > 0 else 0
        confused_ba = cm[b, a] if total_b > 0 else 0
        rate = (confused_ab + confused_ba) / max(total_a + total_b, 1)
        rates[name] = rate
    return rates


def safety_cost(y_true, y_pred) -> float:
    """Mean weighted cost of misclassifications using the safety cost matrix."""
    n = len(y_true)
    if n == 0:
        return 0.0
    total = sum(SAFETY_COST_MATRIX[t, p] for t, p in zip(y_true, y_pred))
    return total / n


# ── Helpers ────────────────────────────────────────────────────────────────────

def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_embeddings(name: str) -> np.ndarray:
    """Load cached embeddings from .pt file."""
    path = EMBEDDINGS_DIR / f"{name}.pt"
    return torch.load(path, weights_only=True).numpy()


def load_labels() -> np.ndarray:
    """Load label indices matching embedding row order."""
    path = EMBEDDINGS_DIR / "labels.json"
    with path.open("r") as f:
        return np.array(json.load(f))


# ── E1: Supervised Fine-Tuning ─────────────────────────────────────────────────

class ImageFolderFromPaths(Dataset):
    """Dataset from explicit path + label lists."""
    def __init__(self, paths: list[Path], labels: list[int], transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        img = self.transform(img)
        return img, self.labels[idx]


def _create_model(arch: str, num_classes: int):
    """Create pretrained model with replaced classification head."""
    import torchvision.models as models

    if arch == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_params = list(model.fc.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    elif arch == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        in_feats = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_feats, num_classes)
        head_params = list(model.classifier[2].parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    elif arch == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        in_feats = model.heads.head.in_features
        model.heads.head = nn.Linear(in_feats, num_classes)
        head_params = list(model.heads.head.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    elif arch == "swin_tiny":
        model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
        in_feats = model.head.in_features
        model.head = nn.Linear(in_feats, num_classes)
        head_params = list(model.head.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    else:
        raise ValueError(f"Unknown architecture: {arch}")

    return model, backbone_params, head_params


def train_supervised(arch: str, train_paths, train_labels, val_paths, val_labels,
                     device: str, epochs: int = 15, freeze_epochs: int = 3,
                     train_transform=None, loss_fn=None,
                     use_sampler: bool = True) -> dict:
    """Train one model on one fold. Returns metrics dict.

    Args:
        train_transform: Optional override for training augmentation.
        loss_fn: Optional override for loss function (nn.Module, already on device).
        use_sampler: Whether to use WeightedRandomSampler (default True).
    """
    set_seed()
    num_classes = len(CLASS_NAMES)
    model, backbone_params, head_params = _create_model(arch, num_classes)
    model = model.to(device)

    # Class-weighted loss (default)
    class_counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    weights = 1.0 / np.maximum(class_counts, 1)
    weights = weights / weights.sum() * num_classes
    if loss_fn is not None:
        criterion = loss_fn
    else:
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    tfm = train_transform if train_transform is not None else build_train_transform()
    train_ds = ImageFolderFromPaths(train_paths, train_labels, tfm)
    val_ds = ImageFolderFromPaths(val_paths, val_labels, build_val_transform())

    # Weighted sampler for class imbalance
    if use_sampler:
        sample_weights = weights[train_labels]
        sampler = WeightedRandomSampler(sample_weights, len(train_ds), replacement=True)
        train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4,
                                  pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4,
                                  pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4,
                            pin_memory=True)

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": 1e-4},
        {"params": head_params, "lr": 1e-3},
    ], weight_decay=0.01)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Freeze backbone for first N epochs
    for p in backbone_params:
        p.requires_grad = False

    best_val_acc = 0.0
    best_state = None
    patience = 3
    patience_counter = 0

    epoch_bar = tqdm(range(epochs), desc=f"{arch}", leave=False)
    for epoch in epoch_bar:
        if epoch == freeze_epochs:
            for p in backbone_params:
                p.requires_grad = True

        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Validate
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(device)
                preds = model(imgs).argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_true.extend(lbls.numpy())

        val_acc = accuracy_score(all_true, all_preds)
        avg_loss = epoch_loss / max(n_batches, 1)
        epoch_bar.set_postfix(loss=f"{avg_loss:.3f}", val_acc=f"{val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience and epoch >= freeze_epochs:
                break

    # Evaluate with best model
    model.load_state_dict(best_state)
    model.eval()
    all_preds, all_true = [], []
    with torch.no_grad():
        for imgs, lbls in val_loader:
            imgs = imgs.to(device)
            preds = model(imgs).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(lbls.numpy())

    y_true = np.array(all_true)
    y_pred = np.array(all_preds)
    metrics = compute_all_metrics(y_true, y_pred)
    metrics["safety_cost"] = safety_cost(y_true, y_pred)
    return metrics


def run_e1_supervised(device: str):
    """E1: Supervised fine-tuning across folds."""
    print("\n" + "=" * 60)
    print("E1: Supervised Fine-Tuning")
    print("=" * 60)

    folds, rel_paths, labels = load_splits()
    abs_paths = [DATA_ROOT / p for p in rel_paths]
    labels = np.array(labels)

    archs = ["resnet50", "convnext_tiny"]
    rows = []

    for arch in archs:
        fold_metrics = []
        for fold_data in folds:
            fold_idx = fold_data["fold"]
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            train_paths = [abs_paths[i] for i in train_idx]
            train_labels = labels[train_idx]
            val_paths = [abs_paths[i] for i in val_idx]
            val_labels = labels[val_idx]

            print(f"  {arch} fold {fold_idx}...")
            t0 = time.time()
            m = train_supervised(arch, train_paths, train_labels.tolist(),
                                 val_paths, val_labels.tolist(), device)
            dt = time.time() - t0
            m["fold"] = fold_idx
            m["arch"] = arch
            m["time_s"] = dt
            fold_metrics.append(m)
            print(f"    acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  ({dt:.0f}s)")

        # Average across folds
        avg = {k: np.mean([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
        std = {k: np.std([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1"]}
        rows.append({
            "method": arch,
            "accuracy": f"{avg['accuracy']:.4f} ± {std['accuracy']:.4f}",
            "macro_f1": f"{avg['macro_f1']:.4f} ± {std['macro_f1']:.4f}",
            "weighted_f1": f"{avg['weighted_f1']:.4f} ± {std['weighted_f1']:.4f}",
            "safety_cost": f"{avg['safety_cost']:.4f}",
            "accuracy_mean": avg["accuracy"],
            "macro_f1_mean": avg["macro_f1"],
        })

        # Save per-fold details
        for m in fold_metrics:
            rows.append({
                "method": f"{arch}_fold{m['fold']}",
                "accuracy": f"{m['accuracy']:.4f}",
                "macro_f1": f"{m['macro_f1']:.4f}",
                "weighted_f1": f"{m['weighted_f1']:.4f}",
                "safety_cost": f"{m['safety_cost']:.4f}",
                "accuracy_mean": m["accuracy"],
                "macro_f1_mean": m["macro_f1"],
            })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "e1_supervised.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── E2: Linear Probing ────────────────────────────────────────────────────────

def run_e2_linear_probe(device: str = None):
    """E2: Foundation model linear probing with hyperparameter search."""
    print("\n" + "=" * 60)
    print("E2: Foundation Model Linear Probing")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    embedding_configs = [
        ("DINOv2-S/14", "dinov2_vits14"),
        ("DINOv2-B/14", "dinov2_vitb14"),
        ("DINOv2-L/14", "dinov2_vitl14"),
        ("CLIP-L/14", "clip_vitl14"),
        ("DINOv3-S/16", "dinov3_vits16"),
        ("DINOv3-B/16", "dinov3_vitb16"),
        ("DINOv3-L/16", "dinov3_vitl16"),
    ]

    classifiers = [
        ("LogReg", lambda: GridSearchCV(
            LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial"),
            {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
            cv=3, scoring="accuracy", n_jobs=-1
        )),
    ]

    rows = []

    for emb_name, emb_file in embedding_configs:
        X = load_embeddings(emb_file)
        print(f"\n  {emb_name}: {X.shape}")

        for clf_name, clf_factory in classifiers:
            fold_metrics = []

            for fold_data in folds:
                fold_idx = fold_data["fold"]
                train_idx = np.array(fold_data["train_indices"])
                val_idx = np.array(fold_data["val_indices"])

                X_train, y_train = X[train_idx], labels[train_idx]
                X_val, y_val = X[val_idx], labels[val_idx]

                clf = clf_factory()
                clf.fit(X_train, y_train)
                y_pred = clf.predict(X_val)

                m = compute_all_metrics(y_val, y_pred)
                m["safety_cost"] = safety_cost(y_val, y_pred)
                m["fold"] = fold_idx
                fold_metrics.append(m)

            avg = {k: np.mean([m[k] for m in fold_metrics])
                   for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
            std = {k: np.std([m[k] for m in fold_metrics])
                   for k in ["accuracy", "macro_f1", "weighted_f1"]}

            method = f"{emb_name} + {clf_name}"
            print(f"    {method}: acc={avg['accuracy']:.4f}±{std['accuracy']:.4f}  "
                  f"F1={avg['macro_f1']:.4f}±{std['macro_f1']:.4f}")

            rows.append({
                "method": method,
                "embedding": emb_name,
                "classifier": clf_name,
                "accuracy": f"{avg['accuracy']:.4f} ± {std['accuracy']:.4f}",
                "macro_f1": f"{avg['macro_f1']:.4f} ± {std['macro_f1']:.4f}",
                "weighted_f1": f"{avg['weighted_f1']:.4f} ± {std['weighted_f1']:.4f}",
                "safety_cost": f"{avg['safety_cost']:.4f}",
                "accuracy_mean": avg["accuracy"],
                "macro_f1_mean": avg["macro_f1"],
            })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "e2_linear_probe.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── E3: Few-Shot Learning Curves ──────────────────────────────────────────────

def knn_classify(X_train, y_train, X_val, k: int) -> np.ndarray:
    """k-NN via cosine similarity (embeddings are L2-normalized)."""
    sims = X_val @ X_train.T  # (n_val, n_train)
    preds = []
    for i in range(len(X_val)):
        top_k = np.argsort(sims[i])[::-1][:k]
        top_labels = y_train[top_k]
        # Weighted majority vote
        scores = defaultdict(float)
        for j, lbl in zip(top_k, top_labels):
            scores[lbl] += sims[i, j]
        preds.append(max(scores, key=scores.get))
    return np.array(preds)


def run_e3_few_shot(device: str = None):
    """E3: Few-shot learning curves with DINOv2-B and DINOv3-B + k-NN."""
    print("\n" + "=" * 60)
    print("E3: Few-Shot Learning Curves")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    backbones = [
        ("dinov2_vitb14", "DINOv2-B"),
        ("dinov3_vitb16", "DINOv3-B"),
    ]

    n_per_class_values = [1, 2, 3, 5, 10, 20, -1]  # -1 = all available
    k_values = [1, 3, 5]
    n_subsamples = 5

    rows = []

    for emb_file, backbone_name in backbones:
        X = load_embeddings(emb_file)
        print(f"\n  Backbone: {backbone_name} ({emb_file})")

        for fold_data in folds:
            fold_idx = fold_data["fold"]
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            X_train_full, y_train_full = X[train_idx], labels[train_idx]
            X_val, y_val = X[val_idx], labels[val_idx]

            for n_per in n_per_class_values:
                for sub in range(n_subsamples):
                    # Subsample training set
                    if n_per == -1:
                        X_train_sub, y_train_sub = X_train_full, y_train_full
                        actual_n = "all"
                    else:
                        rng = np.random.RandomState(SEED + fold_idx * 100 + sub)
                        sel = []
                        for cls_idx in range(len(CLASS_NAMES)):
                            cls_mask = np.where(y_train_full == cls_idx)[0]
                            n_take = min(n_per, len(cls_mask))
                            sel.extend(rng.choice(cls_mask, n_take, replace=False))
                        sel = np.array(sel)
                        X_train_sub = X_train_full[sel]
                        y_train_sub = y_train_full[sel]
                        actual_n = n_per

                    for k in k_values:
                        effective_k = min(k, len(X_train_sub))
                        y_pred = knn_classify(X_train_sub, y_train_sub, X_val, effective_k)
                        m = compute_all_metrics(y_val, y_pred)
                        rows.append({
                            "backbone": backbone_name,
                            "fold": fold_idx,
                            "subsample": sub,
                            "n_per_class": actual_n,
                            "k": k,
                            "n_train": len(X_train_sub),
                            "accuracy": m["accuracy"],
                            "macro_f1": m["macro_f1"],
                            "weighted_f1": m["weighted_f1"],
                        })

            print(f"    {backbone_name} fold {fold_idx} done")

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "e3_few_shot.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")

    # Print summary
    for emb_file, backbone_name in backbones:
        df_bb = df[df["backbone"] == backbone_name]
        print(f"\n  {backbone_name}:")
        for n_per in n_per_class_values:
            key = "all" if n_per == -1 else n_per
            sub = df_bb[df_bb["n_per_class"] == key]
            if len(sub) == 0:
                continue
            for k in k_values:
                sub_k = sub[sub["k"] == k]
                if len(sub_k) > 0:
                    print(f"    n={key:>3}, k={k}: acc={sub_k['accuracy'].mean():.4f}  "
                          f"F1={sub_k['macro_f1'].mean():.4f}")

    return df


# ── E4: CLIP Zero-Shot ─────────────────────────────────────────────────────────

def run_e4_clip_zeroshot(device: str = None):
    """E4: CLIP zero-shot classification with 3 prompt strategies."""
    print("\n" + "=" * 60)
    print("E4: CLIP Zero-Shot Classification")
    print("=" * 60)

    labels = load_labels()
    X_img = load_embeddings("clip_vitl14")
    X_text = load_embeddings("clip_text")  # (10, 768)

    # Strategy 1: Basic prompts
    from transformers import CLIPModel, CLIPProcessor
    clip_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(clip_device).eval()

    strategies = {}

    def _get_text_embs(prompts):
        with torch.no_grad():
            inputs = processor(text=prompts, return_tensors="pt", padding=True).to(clip_device)
            feats = model.get_text_features(input_ids=inputs["input_ids"],
                                             attention_mask=inputs["attention_mask"])
            if not isinstance(feats, torch.Tensor):
                feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
            feats = feats / feats.norm(dim=-1, keepdim=True)
            return feats.cpu().numpy()

    # Basic: "a photo of a {class} buoy"
    basic_prompts = [f"a photo of a {cls.replace('_', ' ')} buoy" for cls in CLASS_NAMES]
    strategies["basic"] = _get_text_embs(basic_prompts)

    # IALA-informed: single best prompt per class
    informed_prompts = [IALA_PROMPTS[cls][0] for cls in CLASS_NAMES]
    strategies["iala_informed"] = _get_text_embs(informed_prompts)

    # Ensemble: averaged multi-prompt (from extract_features.py)
    strategies["ensemble"] = X_text

    del model  # free GPU memory

    rows = []
    for strat_name, text_embs in strategies.items():
        # Cosine similarity → argmax
        sims = X_img @ text_embs.T  # (N, 10)
        y_pred = sims.argmax(axis=1)

        m = compute_all_metrics(labels, y_pred)
        m["safety_cost"] = safety_cost(labels, y_pred)
        dcr = dangerous_confusion_rates(labels, y_pred)

        print(f"  {strat_name}: acc={m['accuracy']:.4f}  F1={m['macro_f1']:.4f}")

        rows.append({
            "strategy": strat_name,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "safety_cost": m["safety_cost"],
            **{f"dcr_{k}": v for k, v in dcr.items()},
        })

        # Per-class breakdown
        pc = per_class_metrics(labels, y_pred)
        for cls_name, cls_m in pc.items():
            rows.append({
                "strategy": f"{strat_name}_{cls_name}",
                "accuracy": cls_m.get("precision", 0),
                "macro_f1": cls_m.get("f1-score", 0),
                "weighted_f1": cls_m.get("recall", 0),
            })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "e4_clip_zeroshot.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── Hybrid: DINOv2 + Color Features ───────────────────────────────────────────

def run_hybrid(device: str = None):
    """DINOv2-B / DINOv3-B + color feature ablation."""
    print("\n" + "=" * 60)
    print("Hybrid: DINOv2/DINOv3 + Color Feature Ablation")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    X_dino2 = load_embeddings("dinov2_vitb14")
    X_dino3 = load_embeddings("dinov3_vitb16")
    X_color = load_embeddings("color_features")

    # Concatenate and re-normalize
    X_hybrid2 = np.concatenate([X_dino2, X_color], axis=1)
    norms = np.linalg.norm(X_hybrid2, axis=1, keepdims=True)
    X_hybrid2 = X_hybrid2 / np.maximum(norms, 1e-8)

    X_hybrid3 = np.concatenate([X_dino3, X_color], axis=1)
    norms = np.linalg.norm(X_hybrid3, axis=1, keepdims=True)
    X_hybrid3 = X_hybrid3 / np.maximum(norms, 1e-8)

    configs = [
        ("DINOv2-B only", X_dino2),
        ("Color only", X_color),
        ("DINOv2-B + Color", X_hybrid2),
        ("DINOv3-B only", X_dino3),
        ("DINOv3-B + Color", X_hybrid3),
    ]

    rows = []
    for feat_name, X in configs:
        clf_name = "LogReg"
        clf_factory = lambda: GridSearchCV(
            LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial"),
            {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
            cv=3, scoring="accuracy", n_jobs=-1
        )

        fold_metrics = []
        for fold_data in folds:
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            X_train, y_train = X[train_idx], labels[train_idx]
            X_val, y_val = X[val_idx], labels[val_idx]

            clf = clf_factory()
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_val)

            m = compute_all_metrics(y_val, y_pred)
            m["safety_cost"] = safety_cost(y_val, y_pred)
            fold_metrics.append(m)

        avg = {k: np.mean([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
        std = {k: np.std([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1"]}

        method = f"{feat_name} + {clf_name}"
        print(f"  {method}: acc={avg['accuracy']:.4f}±{std['accuracy']:.4f}  "
              f"F1={avg['macro_f1']:.4f}±{std['macro_f1']:.4f}")

        rows.append({
            "method": method,
            "features": feat_name,
            "classifier": clf_name,
            "accuracy": f"{avg['accuracy']:.4f} ± {std['accuracy']:.4f}",
            "macro_f1": f"{avg['macro_f1']:.4f} ± {std['macro_f1']:.4f}",
            "weighted_f1": f"{avg['weighted_f1']:.4f} ± {std['weighted_f1']:.4f}",
            "safety_cost": f"{avg['safety_cost']:.4f}",
            "accuracy_mean": avg["accuracy"],
            "macro_f1_mean": avg["macro_f1"],
        })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_hybrid.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── Grayscale Ablation ─────────────────────────────────────────────────────────

def run_grayscale(device: str = None):
    """DINOv2-B and DINOv3-B grayscale vs RGB per-class comparison."""
    print("\n" + "=" * 60)
    print("Grayscale Ablation: RGB vs Grayscale (DINOv2-B & DINOv3-B)")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    backbone_configs = [
        ("DINOv2-B", "dinov2_vitb14", "dinov2_vitb14_gray"),
        ("DINOv3-B", "dinov3_vitb16", "dinov3_vitb16_gray"),
    ]

    rows = []
    for backbone_name, rgb_file, gray_file in backbone_configs:
        X_rgb = load_embeddings(rgb_file)
        X_gray = load_embeddings(gray_file)

        for feat_name, X in [("RGB", X_rgb), ("Grayscale", X_gray)]:
            mode_label = f"{backbone_name} {feat_name}"
            all_y_true, all_y_pred = [], []

            for fold_data in folds:
                train_idx = np.array(fold_data["train_indices"])
                val_idx = np.array(fold_data["val_indices"])

                clf = GridSearchCV(
                    LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial"),
                    {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
                    cv=3, scoring="accuracy", n_jobs=-1
                )
                clf.fit(X[train_idx], labels[train_idx])
                y_pred = clf.predict(X[val_idx])

                all_y_true.extend(labels[val_idx])
                all_y_pred.extend(y_pred)

            all_y_true = np.array(all_y_true)
            all_y_pred = np.array(all_y_pred)

            overall = compute_all_metrics(all_y_true, all_y_pred)
            pc = per_class_metrics(all_y_true, all_y_pred)
            dcr = dangerous_confusion_rates(all_y_true, all_y_pred)

            print(f"\n  {mode_label}: acc={overall['accuracy']:.4f}  F1={overall['macro_f1']:.4f}")

            for cls_name in CLASS_NAMES:
                f1 = pc[cls_name]["f1-score"] if cls_name in pc else 0
                rows.append({
                    "backbone": backbone_name,
                    "mode": feat_name,
                    "class": cls_name,
                    "f1": f1,
                    "precision": pc.get(cls_name, {}).get("precision", 0),
                    "recall": pc.get(cls_name, {}).get("recall", 0),
                })
                print(f"    {cls_name}: F1={f1:.4f}")

            # Overall row
            rows.append({
                "backbone": backbone_name,
                "mode": feat_name,
                "class": "OVERALL",
                "f1": overall["macro_f1"],
                "precision": overall["macro_precision"],
                "recall": overall["macro_recall"],
                **{f"dcr_{k}": v for k, v in dcr.items()},
            })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_grayscale.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── Confusion Matrix Export (for visualization) ───────────────────────────────

def export_confusion_matrix(device: str = None):
    """Export confusion matrix for best model (DINOv3-B + LogReg)."""
    print("\nExporting confusion matrices...")

    folds, _, _ = load_splits()
    labels = load_labels()

    models = [
        ("dinov3_vitb16", "confusion_matrix_dinov3.npy"),
    ]

    for emb_file, out_name in models:
        X = load_embeddings(emb_file)

        all_y_true, all_y_pred = [], []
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

            all_y_true.extend(labels[val_idx])
            all_y_pred.extend(y_pred)

        cm = confusion_matrix(np.array(all_y_true), np.array(all_y_pred),
                              labels=list(range(len(CLASS_NAMES))))
        np.save(METRICS_DIR / out_name, cm)
        print(f"  Saved: {METRICS_DIR / out_name}")


# ── A1: Data Augmentation Study ──────────────────────────────────────────────

def run_augmentation_study(device: str):
    """A1: Compare augmentation configs on E1 architectures."""
    print("\n" + "=" * 60)
    print("A1: Data Augmentation Study")
    print("=" * 60)

    folds, rel_paths, labels = load_splits()
    abs_paths = [DATA_ROOT / p for p in rel_paths]
    labels = np.array(labels)

    archs = ["resnet50", "convnext_tiny"]
    aug_names = list(AUGMENTATION_CONFIGS.keys())
    rows = []

    for arch in archs:
        for aug_name in aug_names:
            tfm = AUGMENTATION_CONFIGS[aug_name]
            fold_metrics = []

            for fold_data in folds:
                fold_idx = fold_data["fold"]
                train_idx = np.array(fold_data["train_indices"])
                val_idx = np.array(fold_data["val_indices"])

                train_paths = [abs_paths[i] for i in train_idx]
                train_labels = labels[train_idx]
                val_paths = [abs_paths[i] for i in val_idx]
                val_labels = labels[val_idx]

                print(f"  {arch} aug={aug_name} fold {fold_idx}...")
                t0 = time.time()
                m = train_supervised(arch, train_paths, train_labels.tolist(),
                                     val_paths, val_labels.tolist(), device,
                                     train_transform=tfm)
                dt = time.time() - t0
                m["fold"] = fold_idx
                fold_metrics.append(m)
                print(f"    acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  ({dt:.0f}s)")

            avg = {k: np.mean([m[k] for m in fold_metrics])
                   for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
            std = {k: np.std([m[k] for m in fold_metrics])
                   for k in ["accuracy", "macro_f1", "weighted_f1"]}

            rows.append({
                "method": arch,
                "aug_config": aug_name,
                "accuracy": avg["accuracy"],
                "accuracy_std": std["accuracy"],
                "macro_f1": avg["macro_f1"],
                "macro_f1_std": std["macro_f1"],
                "weighted_f1": avg["weighted_f1"],
                "safety_cost": avg["safety_cost"],
            })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_augmentation.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── A2: Class-Balanced Training ──────────────────────────────────────────────

def run_class_balance(device: str):
    """A2: Compare loss/sampling strategies on ConvNeXt-Tiny."""
    print("\n" + "=" * 60)
    print("A2: Class-Balanced Training")
    print("=" * 60)

    folds, rel_paths, labels = load_splits()
    abs_paths = [DATA_ROOT / p for p in rel_paths]
    labels = np.array(labels)

    num_classes = len(CLASS_NAMES)
    rows = []

    strategies = ["weighted_ce", "focal", "oversample"]

    for strat in strategies:
        fold_metrics = []
        for fold_data in folds:
            fold_idx = fold_data["fold"]
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            train_paths = [abs_paths[i] for i in train_idx]
            train_labels = labels[train_idx]
            val_paths = [abs_paths[i] for i in val_idx]
            val_labels = labels[val_idx]

            # Build loss / sampler config
            class_counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
            weights = 1.0 / np.maximum(class_counts, 1)
            weights = weights / weights.sum() * num_classes

            if strat == "weighted_ce":
                loss_fn = nn.CrossEntropyLoss(
                    weight=torch.tensor(weights, device=device, dtype=torch.float32))
                use_sampler = True
            elif strat == "focal":
                loss_fn = FocalLoss(
                    alpha=torch.tensor(weights, dtype=torch.float32),
                    gamma=2.0).to(device)
                use_sampler = True
            elif strat == "oversample":
                loss_fn = nn.CrossEntropyLoss()  # uniform CE
                use_sampler = True  # WeightedRandomSampler handles upsampling
            else:
                raise ValueError(f"Unknown strategy: {strat}")

            print(f"  {strat} fold {fold_idx}...")
            t0 = time.time()
            m = train_supervised("convnext_tiny", train_paths, train_labels.tolist(),
                                 val_paths, val_labels.tolist(), device,
                                 loss_fn=loss_fn, use_sampler=use_sampler)
            dt = time.time() - t0
            m["fold"] = fold_idx
            fold_metrics.append(m)
            print(f"    acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  ({dt:.0f}s)")

        avg = {k: np.mean([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
        std = {k: np.std([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1"]}

        rows.append({
            "method": f"convnext_tiny_{strat}",
            "strategy": strat,
            "accuracy": avg["accuracy"],
            "accuracy_std": std["accuracy"],
            "macro_f1": avg["macro_f1"],
            "macro_f1_std": std["macro_f1"],
            "weighted_f1": avg["weighted_f1"],
            "safety_cost": avg["safety_cost"],
        })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_class_balance.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── A3: Fine-tuned ViTs (extend E1) ─────────────────────────────────────────

def run_e1_vit(device: str):
    """A3: Add ViT-B/16 and Swin-T to supervised fine-tuning (appends to e1_supervised.csv)."""
    print("\n" + "=" * 60)
    print("A3: ViT Fine-Tuning (ViT-B/16, Swin-T)")
    print("=" * 60)

    folds, rel_paths, labels = load_splits()
    abs_paths = [DATA_ROOT / p for p in rel_paths]
    labels = np.array(labels)

    archs = ["vit_b_16", "swin_tiny"]
    rows = []

    for arch in archs:
        fold_metrics = []
        for fold_data in folds:
            fold_idx = fold_data["fold"]
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            train_paths = [abs_paths[i] for i in train_idx]
            train_labels = labels[train_idx]
            val_paths = [abs_paths[i] for i in val_idx]
            val_labels = labels[val_idx]

            print(f"  {arch} fold {fold_idx}...")
            t0 = time.time()
            m = train_supervised(arch, train_paths, train_labels.tolist(),
                                 val_paths, val_labels.tolist(), device)
            dt = time.time() - t0
            m["fold"] = fold_idx
            m["arch"] = arch
            m["time_s"] = dt
            fold_metrics.append(m)
            print(f"    acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  ({dt:.0f}s)")

        avg = {k: np.mean([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
        std = {k: np.std([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1"]}
        rows.append({
            "method": arch,
            "accuracy": f"{avg['accuracy']:.4f} ± {std['accuracy']:.4f}",
            "macro_f1": f"{avg['macro_f1']:.4f} ± {std['macro_f1']:.4f}",
            "weighted_f1": f"{avg['weighted_f1']:.4f} ± {std['weighted_f1']:.4f}",
            "safety_cost": f"{avg['safety_cost']:.4f}",
            "accuracy_mean": avg["accuracy"],
            "macro_f1_mean": avg["macro_f1"],
        })

        for m in fold_metrics:
            rows.append({
                "method": f"{arch}_fold{m['fold']}",
                "accuracy": f"{m['accuracy']:.4f}",
                "macro_f1": f"{m['macro_f1']:.4f}",
                "weighted_f1": f"{m['weighted_f1']:.4f}",
                "safety_cost": f"{m['safety_cost']:.4f}",
                "accuracy_mean": m["accuracy"],
                "macro_f1_mean": m["macro_f1"],
            })

    # Append to existing e1_supervised.csv if it exists
    out = METRICS_DIR / "e1_supervised.csv"
    df_new = pd.DataFrame(rows)
    if out.exists():
        df_existing = pd.read_csv(out)
        # Remove any existing vit/swin rows to avoid duplicates
        df_existing = df_existing[~df_existing["method"].str.startswith(("vit_b_16", "swin_tiny"))]
        df = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df_new


# ── B0: Grouped (MBS-level) Classification ────────────────────────────────────

def run_grouped(device: str = None):
    """B0: Classification with cardinal/lateral subtypes merged into MBS groups (6 classes)."""
    print("\n" + "=" * 60)
    print("B0: Grouped (MBS-level) Classification")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    # Build group labels
    group_names = sorted(MBS_GROUPS.keys())
    group_to_idx = {g: i for i, g in enumerate(group_names)}
    class_to_group = {}
    for group, classes in MBS_GROUPS.items():
        for cls in classes:
            class_to_group[cls] = group

    group_labels = np.array([group_to_idx[class_to_group[CLASS_NAMES[l]]] for l in labels])

    backbone_configs = [
        ("DINOv2-B", "dinov2_vitb14"),
        ("DINOv3-S", "dinov3_vits16"),
        ("DINOv3-B", "dinov3_vitb16"),
    ]

    rows = []
    for backbone_name, emb_file in backbone_configs:
        X = load_embeddings(emb_file)
        print(f"\n  {backbone_name}:")

        fold_metrics = []
        for fold_data in folds:
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            clf = GridSearchCV(
                LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial"),
                {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
                cv=3, scoring="accuracy", n_jobs=-1
            )
            clf.fit(X[train_idx], group_labels[train_idx])
            y_pred = clf.predict(X[val_idx])

            m = {
                "accuracy": accuracy_score(group_labels[val_idx], y_pred),
                "macro_f1": f1_score(group_labels[val_idx], y_pred, average="macro", zero_division=0),
                "weighted_f1": f1_score(group_labels[val_idx], y_pred, average="weighted", zero_division=0),
            }
            fold_metrics.append(m)

        avg = {k: np.mean([m[k] for m in fold_metrics]) for k in fold_metrics[0]}
        std = {k: np.std([m[k] for m in fold_metrics]) for k in fold_metrics[0]}

        print(f"    acc={avg['accuracy']:.4f}±{std['accuracy']:.4f}  "
              f"F1={avg['macro_f1']:.4f}±{std['macro_f1']:.4f}")

        rows.append({
            "backbone": backbone_name,
            "n_classes": len(group_names),
            "classes": ", ".join(group_names),
            "accuracy": avg["accuracy"],
            "accuracy_std": std["accuracy"],
            "macro_f1": avg["macro_f1"],
            "macro_f1_std": std["macro_f1"],
            "weighted_f1": avg["weighted_f1"],
        })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_grouped.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── B1: Hierarchical Classification ─────────────────────────────────────────

def run_hierarchical(device: str = None):
    """B1: Two-stage hierarchical classification (MBS group → subtype)."""
    print("\n" + "=" * 60)
    print("B1: Hierarchical Classification")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    # Build group labels
    class_to_group = {}
    group_names = sorted(MBS_GROUPS.keys())
    group_to_idx = {g: i for i, g in enumerate(group_names)}
    for group, classes in MBS_GROUPS.items():
        for cls in classes:
            class_to_group[cls] = group

    group_labels = np.array([group_to_idx[class_to_group[CLASS_NAMES[l]]] for l in labels])

    # Multi-class groups (need stage 2)
    multi_groups = {g: classes for g, classes in MBS_GROUPS.items() if len(classes) > 1}

    backbone_configs = [
        ("DINOv2-B", "dinov2_vitb14"),
        ("DINOv3-S", "dinov3_vits16"),
        ("DINOv3-B", "dinov3_vitb16"),
    ]

    rows = []
    for backbone_name, emb_file in backbone_configs:
        X = load_embeddings(emb_file)
        print(f"\n  {backbone_name}:")

        all_y_true, all_y_pred = [], []
        all_stage1_correct = 0
        all_stage1_total = 0

        for fold_data in folds:
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            # Stage 1: group-level classification
            clf_group = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs",
                                           multi_class="multinomial")
            clf_group.fit(X[train_idx], group_labels[train_idx])
            pred_groups = clf_group.predict(X[val_idx])
            true_groups = group_labels[val_idx]

            stage1_correct = (pred_groups == true_groups).sum()
            all_stage1_correct += stage1_correct
            all_stage1_total += len(val_idx)

            # Stage 2: within multi-class groups, train specialized classifiers
            group_classifiers = {}
            for group_name, group_classes in multi_groups.items():
                g_idx = group_to_idx[group_name]
                # Get class indices within this group
                class_indices = [CLASS_NAMES.index(c) for c in group_classes]
                # Local label mapping
                local_map = {ci: li for li, ci in enumerate(class_indices)}

                # Filter training data for this group
                train_mask = np.isin(labels[train_idx], class_indices)
                if train_mask.sum() < 2:
                    continue
                X_grp = X[train_idx[train_mask]]
                y_grp = np.array([local_map[l] for l in labels[train_idx[train_mask]]])

                clf_sub = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs",
                                             multi_class="multinomial")
                clf_sub.fit(X_grp, y_grp)
                group_classifiers[group_name] = (clf_sub, class_indices, local_map)

            # Cascade: for each val sample, use group prediction then subtype
            final_preds = []
            for i, vi in enumerate(val_idx):
                g_pred = pred_groups[i]
                g_name = group_names[g_pred]

                if g_name in group_classifiers:
                    clf_sub, class_indices, local_map = group_classifiers[g_name]
                    local_pred = clf_sub.predict(X[vi:vi+1])[0]
                    # Map back to global class index
                    inv_map = {v: k for k, v in local_map.items()}
                    final_preds.append(inv_map[local_pred])
                else:
                    # Single-class group — directly map
                    group_classes = MBS_GROUPS[g_name]
                    final_preds.append(CLASS_NAMES.index(group_classes[0]))

            all_y_true.extend(labels[val_idx])
            all_y_pred.extend(final_preds)

        y_true = np.array(all_y_true)
        y_pred = np.array(all_y_pred)
        m = compute_all_metrics(y_true, y_pred)
        m["safety_cost"] = safety_cost(y_true, y_pred)
        stage1_acc = all_stage1_correct / max(all_stage1_total, 1)

        print(f"    stage1_acc={stage1_acc:.4f}  final_acc={m['accuracy']:.4f}  "
              f"F1={m['macro_f1']:.4f}  safety={m['safety_cost']:.4f}")

        rows.append({
            "backbone": backbone_name,
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "safety_cost": m["safety_cost"],
            "stage1_accuracy": stage1_acc,
        })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_hierarchical.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── C1: Supervised Contrastive Fine-Tuning ───────────────────────────────────

class SupConLoss(nn.Module):
    """Supervised Contrastive Loss (Khosla et al., 2020)."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """features: (B, D) L2-normalized embeddings, labels: (B,)."""
        device = features.device
        batch_size = features.shape[0]

        # Similarity matrix
        sim = features @ features.T / self.temperature  # (B, B)

        # Mask: same label pairs (excluding self)
        labels = labels.unsqueeze(1)
        mask = (labels == labels.T).float().to(device)
        mask.fill_diagonal_(0)

        # Log-softmax over columns (exclude self from denominator)
        logits_mask = torch.ones_like(sim)
        logits_mask.fill_diagonal_(0)

        # Numerical stability
        logits_max = sim.detach().max(dim=1, keepdim=True).values
        logits = sim - logits_max

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-8)

        # Mean log-likelihood over positive pairs
        mean_log_prob = (mask * log_prob).sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        loss = -mean_log_prob.mean()
        return loss


class ProjectionHead(nn.Module):
    """MLP projection head for contrastive learning: D → 256 → 128."""

    def __init__(self, in_dim: int = 768, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_supcon(device: str):
    """C1: Supervised contrastive fine-tuning of DINOv3-B."""
    print("\n" + "=" * 60)
    print("C1: Supervised Contrastive (SupCon) Fine-Tuning")
    print("=" * 60)

    from transformers import AutoModel
    from config import build_dinov2_transform

    folds, rel_paths, labels_list = load_splits()
    labels = load_labels()
    abs_paths = [DATA_ROOT / p for p in rel_paths]

    hf_id = "facebook/dinov3-vitb16-pretrain-lvd1689m"
    supcon_loss = SupConLoss(temperature=0.07).to(device)
    proj_dim = 128
    hidden_dim = 256
    backbone_dim = 768
    epochs = 10
    batch_size = 32
    lr = 1e-4

    rows = []
    fold_metrics = []

    for fold_data in folds:
        fold_idx = fold_data["fold"]
        train_idx = np.array(fold_data["train_indices"])
        val_idx = np.array(fold_data["val_indices"])

        print(f"  Fold {fold_idx}: loading backbone...")
        set_seed()

        # Load fresh backbone for each fold
        backbone = AutoModel.from_pretrained(hf_id).to(device)
        proj_head = ProjectionHead(backbone_dim, hidden_dim, proj_dim).to(device)

        # Training data
        train_tfm = build_train_transform()
        val_tfm = build_dinov2_transform()
        train_ds = ImageFolderFromPaths(
            [abs_paths[i] for i in train_idx],
            labels[train_idx].tolist(), train_tfm)
        val_ds = ImageFolderFromPaths(
            [abs_paths[i] for i in val_idx],
            labels[val_idx].tolist(), val_tfm)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=4, pin_memory=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                num_workers=4, pin_memory=True)

        optimizer = optim.AdamW(
            list(backbone.parameters()) + list(proj_head.parameters()),
            lr=lr, weight_decay=0.01)

        # Phase 1: SupCon fine-tuning
        print(f"    SupCon training ({epochs} epochs)...")
        backbone.train()
        proj_head.train()

        for epoch in range(epochs):
            total_loss = 0
            n_batches = 0
            for imgs, lbls in train_loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                optimizer.zero_grad()

                outputs = backbone(pixel_values=imgs)
                if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                    feats = outputs.pooler_output
                else:
                    feats = outputs.last_hidden_state[:, 0]

                proj = proj_head(feats)
                proj = proj / proj.norm(dim=-1, keepdim=True)

                loss = supcon_loss(proj, lbls)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                n_batches += 1

            if (epoch + 1) % 5 == 0:
                print(f"      epoch {epoch+1}: loss={total_loss/n_batches:.4f}")

        # Phase 2: Extract embeddings from fine-tuned backbone (discard proj head)
        backbone.eval()
        all_embs = []
        all_labels_fold = []

        with torch.no_grad():
            for loader, idx_set in [(train_loader, "train"), (val_loader, "val")]:
                for imgs, lbls in loader:
                    imgs = imgs.to(device)
                    outputs = backbone(pixel_values=imgs)
                    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                        feats = outputs.pooler_output
                    else:
                        feats = outputs.last_hidden_state[:, 0]
                    feats = feats / feats.norm(dim=-1, keepdim=True)
                    all_embs.append(feats.cpu().numpy())
                    all_labels_fold.append(lbls.numpy())

        # Split back into train/val
        n_train_batches = (len(train_idx) + batch_size - 1) // batch_size
        train_embs = np.vstack(all_embs[:n_train_batches])
        train_labels_arr = np.concatenate(all_labels_fold[:n_train_batches])
        val_embs = np.vstack(all_embs[n_train_batches:])
        val_labels_arr = np.concatenate(all_labels_fold[n_train_batches:])

        # Linear probe on fine-tuned embeddings
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs",
                                 multi_class="multinomial")
        clf.fit(train_embs, train_labels_arr)
        y_pred = clf.predict(val_embs)

        m = compute_all_metrics(val_labels_arr, y_pred)
        m["safety_cost"] = safety_cost(val_labels_arr, y_pred)
        print(f"    fold {fold_idx}: acc={m['accuracy']:.4f}  F1={m['macro_f1']:.4f}  "
              f"safety={m['safety_cost']:.4f}")
        fold_metrics.append(m)

        # Clean up GPU
        del backbone, proj_head
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    avg = {k: np.mean([m[k] for m in fold_metrics])
           for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
    std = {k: np.std([m[k] for m in fold_metrics])
           for k in ["accuracy", "macro_f1", "weighted_f1"]}

    print(f"\n  Mean: acc={avg['accuracy']:.4f}±{std['accuracy']:.4f}  "
          f"F1={avg['macro_f1']:.4f}±{std['macro_f1']:.4f}  "
          f"safety={avg['safety_cost']:.4f}")

    rows.append({
        "method": "DINOv3-B + SupCon + LogReg",
        "accuracy": avg["accuracy"],
        "accuracy_std": std["accuracy"],
        "macro_f1": avg["macro_f1"],
        "macro_f1_std": std["macro_f1"],
        "weighted_f1": avg["weighted_f1"],
        "safety_cost": avg["safety_cost"],
    })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_supcon.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── C2: Curriculum Learning ──────────────────────────────────────────────────

def run_curriculum(device: str):
    """C2: Curriculum learning with phased class introduction vs standard."""
    print("\n" + "=" * 60)
    print("C2: Curriculum Learning")
    print("=" * 60)

    folds, rel_paths, labels = load_splits()
    abs_paths = [DATA_ROOT / p for p in rel_paths]
    labels = np.array(labels)

    num_classes = len(CLASS_NAMES)
    arch = "convnext_tiny"
    rows = []

    # Standard training (baseline)
    print("  Standard training...")
    std_fold_metrics = []
    for fold_data in folds:
        fold_idx = fold_data["fold"]
        train_idx = np.array(fold_data["train_indices"])
        val_idx = np.array(fold_data["val_indices"])

        train_paths = [abs_paths[i] for i in train_idx]
        train_labels = labels[train_idx]
        val_paths = [abs_paths[i] for i in val_idx]
        val_labels = labels[val_idx]

        m = train_supervised(arch, train_paths, train_labels.tolist(),
                             val_paths, val_labels.tolist(), device)
        std_fold_metrics.append(m)
        print(f"    fold {fold_idx}: acc={m['accuracy']:.4f}")

    avg_std = {k: np.mean([m[k] for m in std_fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
    rows.append({
        "method": "convnext_tiny_standard",
        "accuracy": avg_std["accuracy"],
        "macro_f1": avg_std["macro_f1"],
        "weighted_f1": avg_std["weighted_f1"],
        "safety_cost": avg_std["safety_cost"],
    })

    # Curriculum training
    print("\n  Curriculum training...")
    cur_fold_metrics = []
    for fold_data in folds:
        fold_idx = fold_data["fold"]
        train_idx = np.array(fold_data["train_indices"])
        val_idx = np.array(fold_data["val_indices"])

        all_train_paths = [abs_paths[i] for i in train_idx]
        all_train_labels = labels[train_idx]
        val_paths = [abs_paths[i] for i in val_idx]
        val_labels = labels[val_idx]

        set_seed()
        model, backbone_params, head_params = _create_model(arch, num_classes)
        model = model.to(device)

        optimizer = optim.AdamW([
            {"params": backbone_params, "lr": 1e-4},
            {"params": head_params, "lr": 1e-3},
        ], weight_decay=0.01)

        # Freeze backbone initially
        for p in backbone_params:
            p.requires_grad = False

        for phase_i, phase in enumerate(CURRICULUM_PHASES):
            phase_classes = phase["classes"]
            phase_class_idx = [CLASS_NAMES.index(c) for c in phase_classes]
            phase_mask = np.isin(all_train_labels, phase_class_idx)

            p_paths = [all_train_paths[i] for i in range(len(all_train_paths)) if phase_mask[i]]
            p_labels = all_train_labels[phase_mask].tolist()

            if len(p_paths) == 0:
                continue

            # Unfreeze backbone after first phase
            if phase_i == 1:
                for p in backbone_params:
                    p.requires_grad = True

            train_ds = ImageFolderFromPaths(p_paths, p_labels, build_train_transform())
            train_loader = DataLoader(train_ds, batch_size=32, shuffle=True,
                                      num_workers=4, pin_memory=True)

            # Class-weighted loss for this phase
            p_counts = np.bincount(p_labels, minlength=num_classes).astype(np.float32)
            p_weights = np.where(p_counts > 0, 1.0 / p_counts, 0.0)
            p_weights = p_weights / (p_weights.sum() + 1e-8) * num_classes
            criterion = nn.CrossEntropyLoss(
                weight=torch.tensor(p_weights, device=device, dtype=torch.float32))

            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase["epochs"])

            model.train()
            for epoch in range(phase["epochs"]):
                for imgs, lbls in train_loader:
                    imgs, lbls = imgs.to(device), lbls.to(device)
                    optimizer.zero_grad()
                    out = model(imgs)
                    loss = criterion(out, lbls)
                    loss.backward()
                    optimizer.step()
                scheduler.step()

        # Evaluate on full val set (all 10 classes)
        val_ds = ImageFolderFromPaths(val_paths, val_labels.tolist(), build_val_transform())
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=4,
                                pin_memory=True)

        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs = imgs.to(device)
                preds = model(imgs).argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_true.extend(lbls.numpy())

        m = compute_all_metrics(np.array(all_true), np.array(all_preds))
        m["safety_cost"] = safety_cost(np.array(all_true), np.array(all_preds))
        cur_fold_metrics.append(m)
        print(f"    fold {fold_idx}: acc={m['accuracy']:.4f}")

    avg_cur = {k: np.mean([m[k] for m in cur_fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
    rows.append({
        "method": "convnext_tiny_curriculum",
        "accuracy": avg_cur["accuracy"],
        "macro_f1": avg_cur["macro_f1"],
        "weighted_f1": avg_cur["weighted_f1"],
        "safety_cost": avg_cur["safety_cost"],
    })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_curriculum.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── D1: Color Band Order Detection ──────────────────────────────────────────

def run_band_order(device: str = None):
    """D1: IALA color band pattern features — standalone and fused with DINOv3."""
    print("\n" + "=" * 60)
    print("D1: Color Band Order Detection")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    band_path = EMBEDDINGS_DIR / "band_features.pt"
    if not band_path.exists():
        print(f"  Band features not found ({band_path}). Run extract_features.py first.")
        return pd.DataFrame()

    X_band = load_embeddings("band_features")
    X_dino3 = load_embeddings("dinov3_vitb16")

    # Fused: concat + re-normalize
    X_fused = np.concatenate([X_dino3, X_band], axis=1)
    norms = np.linalg.norm(X_fused, axis=1, keepdims=True)
    X_fused = X_fused / np.maximum(norms, 1e-8)

    X_dino2 = load_embeddings("dinov2_vitb14")

    # Fused DINOv2-B + Band
    X_fused_d2 = np.concatenate([X_dino2, X_band], axis=1)
    norms_d2 = np.linalg.norm(X_fused_d2, axis=1, keepdims=True)
    X_fused_d2 = X_fused_d2 / np.maximum(norms_d2, 1e-8)

    configs = [
        ("Band features only", X_band),
        ("DINOv2-B only", X_dino2),
        ("DINOv2-B + Band", X_fused_d2),
        ("DINOv3-B only", X_dino3),
        ("DINOv3-B + Band", X_fused),
    ]

    # Add segmented band feature variants if available
    for seg_name, seg_file in [("SAM", "band_features_sam")]:
        seg_path = EMBEDDINGS_DIR / f"{seg_file}.pt"
        if seg_path.exists():
            X_seg = load_embeddings(seg_file)
            configs.append((f"Band-{seg_name} only", X_seg))
            X_seg_fused = np.concatenate([X_dino3, X_seg], axis=1)
            norms = np.linalg.norm(X_seg_fused, axis=1, keepdims=True)
            X_seg_fused = X_seg_fused / np.maximum(norms, 1e-8)
            configs.append((f"DINOv3-B + Band-{seg_name}", X_seg_fused))

    rows = []
    for feat_name, X in configs:
        clf_name = "LogReg"
        clf_factory = lambda: GridSearchCV(
            LogisticRegression(max_iter=2000, solver="lbfgs", multi_class="multinomial"),
            {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
            cv=3, scoring="accuracy", n_jobs=-1
        )

        fold_metrics = []
        for fold_data in folds:
            train_idx = np.array(fold_data["train_indices"])
            val_idx = np.array(fold_data["val_indices"])

            clf = clf_factory()
            clf.fit(X[train_idx], labels[train_idx])
            y_pred = clf.predict(X[val_idx])

            m = compute_all_metrics(labels[val_idx], y_pred)
            m["safety_cost"] = safety_cost(labels[val_idx], y_pred)
            fold_metrics.append(m)

        avg = {k: np.mean([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
        std = {k: np.std([m[k] for m in fold_metrics])
               for k in ["accuracy", "macro_f1", "weighted_f1"]}

        method = f"{feat_name} + {clf_name}"
        print(f"  {method}: acc={avg['accuracy']:.4f}±{std['accuracy']:.4f}  "
              f"F1={avg['macro_f1']:.4f}")

        rows.append({
            "method": method,
            "features": feat_name,
            "classifier": clf_name,
            "accuracy": avg["accuracy"],
            "accuracy_std": std["accuracy"],
            "macro_f1": avg["macro_f1"],
            "macro_f1_std": std["macro_f1"],
            "weighted_f1": avg["weighted_f1"],
            "safety_cost": avg["safety_cost"],
        })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_band_order.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── Pooling Strategy Experiment ────────────────────────────────────────────────

def run_pooling(device: str = None):
    """Compare CLS-only, patch-mean, CLS+patch-mean, and GeM pooling for DINOv3."""
    print("\n" + "=" * 60)
    print("Pooling Strategy Experiment")
    print("=" * 60)

    folds, rel_paths, _ = load_splits()
    labels = load_labels()

    embedding_configs = [
        ("DINOv3-B/16 CLS",        "dinov3_vitb16"),
        ("DINOv3-B/16 patch_mean", "dinov3_vitb16_patch_mean"),
        ("DINOv3-B/16 cls_patch",  "dinov3_vitb16_cls_patch"),
        ("DINOv3-B/16 GeM",        "dinov3_vitb16_gem"),
        ("DINOv3-L/16 CLS",        "dinov3_vitl16"),
        ("DINOv3-L/16 patch_mean", "dinov3_vitl16_patch_mean"),
        ("DINOv3-L/16 cls_patch",  "dinov3_vitl16_cls_patch"),
        ("DINOv3-L/16 GeM",        "dinov3_vitl16_gem"),
    ]

    classifiers = [
        ("LogReg", "logreg"),
        ("kNN-5",  "knn"),
    ]

    rows = []
    for emb_name, emb_file in embedding_configs:
        emb_path = EMBEDDINGS_DIR / f"{emb_file}.pt"
        if not emb_path.exists():
            print(f"  Skipping {emb_name} — {emb_path} not found")
            continue

        X = load_embeddings(emb_file)
        print(f"\n  {emb_name}: {X.shape}")

        for clf_name, clf_tag in classifiers:
            fold_metrics = []

            for fold_data in folds:
                train_idx = np.array(fold_data["train_indices"])
                val_idx = np.array(fold_data["val_indices"])

                X_train, y_train = X[train_idx], labels[train_idx]
                X_val, y_val = X[val_idx], labels[val_idx]

                if clf_tag == "logreg":
                    clf = GridSearchCV(
                        LogisticRegression(max_iter=2000, solver="lbfgs",
                                           multi_class="multinomial"),
                        {"C": [0.01, 0.1, 1.0, 10.0, 100.0]},
                        cv=3, scoring="accuracy", n_jobs=-1,
                    )
                    clf.fit(X_train, y_train)
                    y_pred = clf.predict(X_val)
                else:
                    y_pred = knn_classify(X_train, y_train, X_val, k=5)

                m = compute_all_metrics(y_val, y_pred)
                m["safety_cost"] = safety_cost(y_val, y_pred)
                fold_metrics.append(m)

            avg = {k: np.mean([m[k] for m in fold_metrics])
                   for k in ["accuracy", "macro_f1", "weighted_f1", "safety_cost"]}
            std = {k: np.std([m[k] for m in fold_metrics])
                   for k in ["accuracy", "macro_f1", "weighted_f1"]}

            print(f"    {clf_name}: acc={avg['accuracy']:.4f}±{std['accuracy']:.4f}  "
                  f"F1={avg['macro_f1']:.4f}±{std['macro_f1']:.4f}")

            rows.append({
                "backbone": emb_name,
                "embedding_file": emb_file,
                "classifier": clf_name,
                "accuracy": avg["accuracy"],
                "accuracy_std": std["accuracy"],
                "macro_f1": avg["macro_f1"],
                "macro_f1_std": std["macro_f1"],
                "weighted_f1": avg["weighted_f1"],
                "safety_cost": avg["safety_cost"],
            })

    df = pd.DataFrame(rows)
    out = METRICS_DIR / "exp_pooling.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved: {out}")
    return df


# ── Main ───────────────────────────────────────────────────────────────────────

ALL_EXPERIMENTS = [
    "e1", "e2", "e3", "e4", "hybrid", "grayscale",
    "augmentation", "class_balance", "vit", "grouped", "hierarchical",
    "supcon", "curriculum", "band_order", "pooling",
]


def main():
    parser = argparse.ArgumentParser(description="IALA benchmark evaluation")
    parser.add_argument("--experiments", nargs="+", default=ALL_EXPERIMENTS,
                        choices=ALL_EXPERIMENTS,
                        help="Which experiments to run (default: all)")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    set_seed()

    # Fast embedding-based experiments first
    if "e2" in args.experiments:
        run_e2_linear_probe(device)

    if "e3" in args.experiments:
        run_e3_few_shot(device)

    if "e4" in args.experiments:
        run_e4_clip_zeroshot(device)

    if "hybrid" in args.experiments:
        run_hybrid(device)

    if "grayscale" in args.experiments:
        run_grayscale(device)

    if "grouped" in args.experiments:
        run_grouped(device)

    if "hierarchical" in args.experiments:
        run_hierarchical(device)

    if "band_order" in args.experiments:
        run_band_order(device)

    if "pooling" in args.experiments:
        run_pooling(device)

    # GPU-intensive training experiments
    if "e1" in args.experiments:
        run_e1_supervised(device)

    if "vit" in args.experiments:
        run_e1_vit(device)

    if "augmentation" in args.experiments:
        run_augmentation_study(device)

    if "class_balance" in args.experiments:
        run_class_balance(device)

    if "curriculum" in args.experiments:
        run_curriculum(device)

    if "supcon" in args.experiments:
        run_supcon(device)

    # Always export confusion matrix if e2 ran
    if "e2" in args.experiments:
        export_confusion_matrix(device)

    print("\n" + "=" * 60)
    print("All requested experiments complete.")
    print(f"Results in: {METRICS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
