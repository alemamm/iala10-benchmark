"""Feature extraction for all backbone models.

Extracts and caches:
  - DINOv2 ViT-B/14  (768-d)
  - DINOv2 ViT-L/14  (1024-d)
  - DINOv2 ViT-B/14 grayscale  (768-d)
  - CLIP ViT-L/14 image embeddings  (768-d)
  - CLIP ViT-L/14 text embeddings per class  (768 × 10)
  - Color histograms + IALA color ratios  (76-d)
  - DINOv3 ViT-B/16  (768-d)
  - DINOv3 ViT-L/16  (1024-d)
  - DINOv3 ViT-B/16 grayscale  (768-d)

All image embeddings are L2-normalized.  Run once; subsequent scripts load
the cached .pt files from results/embeddings/.

Usage:
    python benchmark/extract_features.py [--device cuda]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm

from config import (
    CLASS_NAMES,
    DATA_ROOT,
    EMBEDDINGS_DIR,
    IALA_PROMPTS,
    IMG_EXTS,
    build_dinov2_transform,
)


# ── Dataset scanning ───────────────────────────────────────────────────────────

def scan_dataset() -> tuple[list[Path], list[int]]:
    """Return (absolute paths, label indices) for the whole dataset.

    Uses the manifest order from results/splits/manifest.json when available,
    so that embedding row indices match the fold index space.  Falls back to
    alphabetical scan if the manifest is missing.
    """
    from splits import load_splits
    try:
        _, rel_paths, labels = load_splits()
        paths = [DATA_ROOT / p for p in rel_paths]
        return paths, labels
    except FileNotFoundError:
        pass

    # Fallback: alphabetical scan
    paths, labels = [], []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = DATA_ROOT / cls_name
        if not cls_dir.is_dir():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                paths.append(p)
                labels.append(cls_idx)
    return paths, labels


# ── DINOv2 extraction ──────────────────────────────────────────────────────────

@torch.no_grad()
def extract_dinov2(paths: list[Path], model_name: str, device: str,
                   batch_size: int = 32, grayscale: bool = False) -> np.ndarray:
    """Extract L2-normalized DINOv2 CLS embeddings."""
    print(f"Loading {model_name} via torch.hub...")
    model = torch.hub.load("facebookresearch/dinov2", model_name)
    model.eval().to(device)

    tfm = build_dinov2_transform()
    all_embs = []

    for i in tqdm(range(0, len(paths), batch_size), desc=f"DINOv2 ({model_name})"):
        batch_paths = paths[i : i + batch_size]
        imgs = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            if grayscale:
                img = img.convert("L").convert("RGB")  # grayscale → 3-channel
            imgs.append(tfm(img))
        batch = torch.stack(imgs).to(device)
        feats = model(batch)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embs.append(feats.cpu().numpy().astype(np.float32))

    return np.vstack(all_embs)


# ── DINOv3 extraction ──────────────────────────────────────────────────────

DINOV3_MODELS = {
    "dinov3_vits16": "facebook/dinov3-vits16-pretrain-lvd1689m",
    "dinov3_vitb16": "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "dinov3_vitl16": "facebook/dinov3-vitl16-pretrain-lvd1689m",
}


@torch.no_grad()
def extract_dinov3(paths: list[Path], model_key: str, device: str,
                   batch_size: int = 32, grayscale: bool = False) -> np.ndarray:
    """Extract L2-normalized DINOv3 CLS embeddings via HuggingFace."""
    from transformers import AutoImageProcessor, AutoModel

    hf_id = DINOV3_MODELS[model_key]
    print(f"Loading {hf_id} via AutoModel...")
    processor = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(device).eval()

    all_embs = []
    for i in tqdm(range(0, len(paths), batch_size), desc=f"DINOv3 ({model_key})"):
        batch_paths = paths[i : i + batch_size]
        images = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            if grayscale:
                img = img.convert("L").convert("RGB")
            images.append(img)

        inputs = processor(images=images, return_tensors="pt").to(device)
        outputs = model(**inputs)

        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            feats = outputs.pooler_output
        else:
            feats = outputs.last_hidden_state[:, 0]

        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embs.append(feats.cpu().numpy().astype(np.float32))

    return np.vstack(all_embs)


def _gem_pool(x: torch.Tensor, p: float = 3.0) -> torch.Tensor:
    """Generalized Mean Pooling over spatial dim.  x: (B, N, D) → (B, D)."""
    return x.clamp(min=1e-6).pow(p).mean(dim=1).pow(1.0 / p)


@torch.no_grad()
def extract_dinov3_pooled(paths: list[Path], model_key: str, device: str,
                          batch_size: int = 32, pool: str = "cls_patch",
                          gem_p: float = 3.0) -> np.ndarray:
    """Extract DINOv3 embeddings with configurable pooling.

    pool: "patch_mean" | "cls_patch" | "gem"
    """
    from transformers import AutoImageProcessor, AutoModel

    hf_id = DINOV3_MODELS[model_key]
    print(f"Loading {hf_id} via AutoModel (pool={pool})...")
    processor = AutoImageProcessor.from_pretrained(hf_id)
    model = AutoModel.from_pretrained(hf_id).to(device).eval()

    n_patches = (224 // 16) ** 2  # 196

    all_embs = []
    for i in tqdm(range(0, len(paths), batch_size), desc=f"DINOv3 ({model_key}, {pool})"):
        batch_paths = paths[i : i + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]

        inputs = processor(images=images, return_tensors="pt").to(device)
        outputs = model(**inputs)

        hidden = outputs.last_hidden_state          # (B, seq_len, D)
        cls_token = hidden[:, 0]                    # (B, D)
        patches = hidden[:, -n_patches:]            # last 196 = spatial patches

        if pool == "patch_mean":
            feats = patches.mean(dim=1)
        elif pool == "cls_patch":
            feats = torch.cat([cls_token, patches.mean(dim=1)], dim=-1)
        elif pool == "gem":
            feats = _gem_pool(patches, p=gem_p)
        else:
            raise ValueError(f"Unknown pool strategy: {pool}")

        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embs.append(feats.cpu().numpy().astype(np.float32))

    return np.vstack(all_embs)


# ── CLIP extraction ────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_clip_image(paths: list[Path], device: str,
                       batch_size: int = 32) -> np.ndarray:
    """Extract L2-normalized CLIP ViT-L/14 image embeddings."""
    from transformers import CLIPModel, CLIPProcessor

    model_id = "openai/clip-vit-large-patch14"
    print(f"Loading {model_id}...")
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device).eval()

    all_embs = []
    for i in tqdm(range(0, len(paths), batch_size), desc="CLIP images"):
        batch_paths = paths[i : i + batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]
        inputs = processor(images=images, return_tensors="pt", padding=True).to(device)
        feats = model.get_image_features(pixel_values=inputs["pixel_values"])
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embs.append(feats.cpu().numpy().astype(np.float32))

    return np.vstack(all_embs)


@torch.no_grad()
def extract_clip_text(device: str) -> np.ndarray:
    """Extract CLIP text embeddings: average prompt ensemble per class → (10, 768)."""
    from transformers import CLIPModel, CLIPProcessor

    model_id = "openai/clip-vit-large-patch14"
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device).eval()

    class_embs = []
    for cls_name in CLASS_NAMES:
        prompts = IALA_PROMPTS[cls_name]
        inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        feats = model.get_text_features(input_ids=inputs["input_ids"],
                                         attention_mask=inputs["attention_mask"])
        if not isinstance(feats, torch.Tensor):
            feats = feats.pooler_output if hasattr(feats, "pooler_output") else feats[0]
        feats = feats / feats.norm(dim=-1, keepdim=True)
        # Average the prompt ensemble
        avg = feats.mean(dim=0)
        avg = avg / avg.norm()
        class_embs.append(avg.cpu().numpy().astype(np.float32))

    return np.stack(class_embs)  # (10, 768)


# ── Color features ─────────────────────────────────────────────────────────────

def _iala_color_ratios(img_bgr: np.ndarray) -> np.ndarray:
    """Compute fraction of pixels matching each IALA-significant color in HSV."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    n = h.size

    # Red (wraps around 0/180 in OpenCV HSV)
    red_mask = ((h < 10) | (h > 170)) & (s > 50) & (v > 50)
    # Green
    green_mask = (h > 35) & (h < 85) & (s > 50) & (v > 50)
    # Yellow
    yellow_mask = (h > 20) & (h < 35) & (s > 50) & (v > 50)
    # Black
    black_mask = (v < 50)
    # White
    white_mask = (s < 30) & (v > 200)
    # Blue
    blue_mask = (h > 100) & (h < 130) & (s > 50) & (v > 50)

    ratios = np.array([
        red_mask.sum() / n,
        green_mask.sum() / n,
        yellow_mask.sum() / n,
        black_mask.sum() / n,
        white_mask.sum() / n,
        blue_mask.sum() / n,
    ], dtype=np.float32)

    return ratios


def extract_color_features(paths: list[Path]) -> np.ndarray:
    """Extract 76-dim color features: 36H + 16S + 16V + 6 IALA ratios + 2 shape."""
    all_feats = []
    for p in tqdm(paths, desc="Color features"):
        img_bgr = cv2.imread(str(p))
        if img_bgr is None:
            # Fallback: zeros
            all_feats.append(np.zeros(76, dtype=np.float32))
            continue

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        # Histograms (normalized)
        h_hist = cv2.calcHist([hsv], [0], None, [36], [0, 180]).flatten()
        h_hist = h_hist / (h_hist.sum() + 1e-8)
        s_hist = cv2.calcHist([hsv], [1], None, [16], [0, 256]).flatten()
        s_hist = s_hist / (s_hist.sum() + 1e-8)
        v_hist = cv2.calcHist([hsv], [2], None, [16], [0, 256]).flatten()
        v_hist = v_hist / (v_hist.sum() + 1e-8)

        # IALA color ratios
        ratios = _iala_color_ratios(img_bgr)

        # Shape proxies
        h_px, w_px = img_bgr.shape[:2]
        aspect_ratio = w_px / max(h_px, 1)
        relative_area = (h_px * w_px) / (1024 * 1024)  # normalized to ~1MP

        feat = np.concatenate([
            h_hist,       # 36
            s_hist,       # 16
            v_hist,       # 16
            ratios,       # 6
            np.array([aspect_ratio, relative_area], dtype=np.float32),  # 2
        ])  # total = 76
        all_feats.append(feat)

    feats = np.stack(all_feats).astype(np.float32)
    # L2 normalize
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-8)
    return feats


def extract_band_features(paths: list[Path]) -> np.ndarray:
    """Extract horizontal strip HSV features for band-order detection.
    
    Divides each crop into 5 horizontal strips.
    Per strip: mean H, S, V → 15 dims.
    Plus 4 band transition features (H-diff between adjacent strips) → 19 dims total.
    """
    all_feats = []
    for p in tqdm(paths, desc="Band features"):
        img_bgr = cv2.imread(str(p))
        if img_bgr is None:
            all_feats.append(np.zeros(19, dtype=np.float32))
            continue

        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        h_img, w_img = hsv.shape[:2]
        strip_h = max(h_img // 5, 1)

        strip_means = []
        for s in range(5):
            y0 = s * strip_h
            y1 = min((s + 1) * strip_h, h_img)
            strip = hsv[y0:y1, :, :]
            strip_means.append(strip.mean(axis=(0, 1)))  # (3,) = H, S, V

        strip_means = np.array(strip_means)  # (5, 3)
        # Normalize H to [0,1] (OpenCV H is 0-180), S and V to [0,1] (0-255)
        strip_means[:, 0] /= 180.0
        strip_means[:, 1] /= 255.0
        strip_means[:, 2] /= 255.0

        flat = strip_means.flatten()  # 15 dims

        # Band transitions: absolute H difference between adjacent strips
        h_vals = strip_means[:, 0]
        transitions = np.abs(np.diff(h_vals))  # 4 values

        feat = np.concatenate([flat, transitions])  # 19 dims
        all_feats.append(feat)

    feats = np.stack(all_feats).astype(np.float32)
    # L2 normalize
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-8)
    return feats


# ── Segmented band features ───────────────────────────────────────────────────


def _compute_band_features_masked(hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute 19-dim band features using only masked (foreground) pixels.

    Same structure as extract_band_features but computes per-strip means
    only over pixels where mask == 1.
    """
    h_img, w_img = hsv.shape[:2]
    strip_h = max(h_img // 5, 1)

    strip_means = []
    for s in range(5):
        y0 = s * strip_h
        y1 = min((s + 1) * strip_h, h_img)
        strip_hsv = hsv[y0:y1, :, :]
        strip_mask = mask[y0:y1, :]
        fg_pixels = strip_hsv[strip_mask == 1]

        if len(fg_pixels) > 0:
            strip_means.append(fg_pixels.mean(axis=0))
        else:
            # No foreground in this strip — use zeros
            strip_means.append(np.zeros(3, dtype=np.float32))

    strip_means = np.array(strip_means)  # (5, 3)
    strip_means[:, 0] /= 180.0
    strip_means[:, 1] /= 255.0
    strip_means[:, 2] /= 255.0

    flat = strip_means.flatten()  # 15 dims
    h_vals = strip_means[:, 0]
    transitions = np.abs(np.diff(h_vals))  # 4 values

    return np.concatenate([flat, transitions])  # 19 dims


def _load_cached_masks(name: str) -> list[np.ndarray] | None:
    """Load cached segmentation masks if they exist."""
    mask_path = EMBEDDINGS_DIR / f"masks_{name}.pt"
    if mask_path.exists():
        print(f"  Loading cached masks from {mask_path}")
        return torch.load(mask_path, weights_only=False)
    return None


def _save_masks(name: str, masks: list[np.ndarray]) -> None:
    """Cache segmentation masks for reuse with different band feature configs."""
    mask_path = EMBEDDINGS_DIR / f"masks_{name}.pt"
    torch.save(masks, mask_path)
    print(f"  Cached {len(masks)} masks → {mask_path}")


def _compute_band_from_masks(paths: list[Path], masks: list[np.ndarray]) -> np.ndarray:
    """Compute band features from pre-computed masks."""
    all_feats = []
    for p, mask in zip(paths, masks):
        img_bgr = cv2.imread(str(p))
        if img_bgr is None or mask is None:
            all_feats.append(np.zeros(19, dtype=np.float32))
            continue
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        feat = _compute_band_features_masked(hsv, mask)
        all_feats.append(feat)

    feats = np.stack(all_feats).astype(np.float32)
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    feats = feats / np.maximum(norms, 1e-8)
    return feats




@torch.no_grad()
def extract_segmented_band_features_sam(paths: list[Path], device: str,
                                        batch_size: int = 16) -> np.ndarray:
    """Extract band features using SAM-ViT-Base point-prompted segmentation.

    Uses center-point prompt (buoy is centered in crop). Much faster than
    text-prompted SAM3. Masks are cached for reuse.
    """
    cache_name = "sam"
    cached_masks = _load_cached_masks(cache_name)
    if cached_masks is not None and len(cached_masks) == len(paths):
        return _compute_band_from_masks(paths, cached_masks)

    from transformers import SamModel, SamProcessor

    model_id = "facebook/sam-vit-base"
    print(f"Loading {model_id} for point-prompted segmentation...")
    processor = SamProcessor.from_pretrained(model_id)
    model = SamModel.from_pretrained(model_id).to(device).eval()

    all_masks = [None] * len(paths)
    for i in tqdm(range(0, len(paths), batch_size), desc="SAM segmentation"):
        batch_paths = paths[i : i + batch_size]
        images = []
        for p in batch_paths:
            images.append(Image.open(p).convert("RGB"))

        # Center point prompt for each image (buoy is centered in crop)
        input_points = [[[img.width // 2, img.height // 2]] for img in images]

        inputs = processor(
            images=images,
            input_points=input_points,
            return_tensors="pt",
        ).to(device)

        outputs = model(**inputs)

        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )

        for j in range(len(batch_paths)):
            mask_tensor = masks[j]
            if mask_tensor.dim() == 4:
                mask_tensor = mask_tensor.squeeze(0)
            scores = outputs.iou_scores[j].cpu()
            best_idx = scores.argmax().item()
            binary_mask = mask_tensor[best_idx].numpy().astype(np.uint8)

            if binary_mask.sum() < 0.05 * binary_mask.size:
                binary_mask = np.ones_like(binary_mask)

            all_masks[i + j] = binary_mask

    _save_masks(cache_name, all_masks)
    return _compute_band_from_masks(paths, all_masks)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Feature extraction")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip extraction if output file already exists")
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    # Scan dataset
    paths, labels = scan_dataset()
    print(f"Dataset: {len(paths)} images, {len(CLASS_NAMES)} classes")

    # Save path manifest (row order for all embeddings)
    paths_file = EMBEDDINGS_DIR / "paths.json"
    rel_paths = [str(p.relative_to(DATA_ROOT)) for p in paths]
    with paths_file.open("w", encoding="utf-8") as f:
        json.dump(rel_paths, f, indent=2)
    print(f"Path manifest: {paths_file}")

    # Also save labels
    labels_file = EMBEDDINGS_DIR / "labels.json"
    with labels_file.open("w", encoding="utf-8") as f:
        json.dump(labels, f)

    def _save(name: str, data: np.ndarray):
        out = EMBEDDINGS_DIR / f"{name}.pt"
        torch.save(torch.from_numpy(data), out)
        print(f"  → {out}  shape={data.shape}")

    def _exists(name: str) -> bool:
        return (EMBEDDINGS_DIR / f"{name}.pt").exists()

    # 1a. DINOv2 ViT-S/14
    if args.skip_existing and _exists("dinov2_vits14"):
        print("Skipping dinov2_vits14 (exists)")
    else:
        print("\n[1a/14] DINOv2 ViT-S/14")
        embs = extract_dinov2(paths, "dinov2_vits14", device, args.batch_size)
        _save("dinov2_vits14", embs)

    # 1b. DINOv2 ViT-B/14
    if args.skip_existing and _exists("dinov2_vitb14"):
        print("Skipping dinov2_vitb14 (exists)")
    else:
        print("\n[1b/14] DINOv2 ViT-B/14")
        embs = extract_dinov2(paths, "dinov2_vitb14", device, args.batch_size)
        _save("dinov2_vitb14", embs)

    # 2. DINOv2 ViT-L/14
    if args.skip_existing and _exists("dinov2_vitl14"):
        print("Skipping dinov2_vitl14 (exists)")
    else:
        print("\n[2/13] DINOv2 ViT-L/14")
        embs = extract_dinov2(paths, "dinov2_vitl14", device, args.batch_size)
        _save("dinov2_vitl14", embs)

    # 3. DINOv2 ViT-B/14 grayscale
    if args.skip_existing and _exists("dinov2_vitb14_gray"):
        print("Skipping dinov2_vitb14_gray (exists)")
    else:
        print("\n[3/13] DINOv2 ViT-B/14 (grayscale)")
        embs = extract_dinov2(paths, "dinov2_vitb14", device, args.batch_size, grayscale=True)
        _save("dinov2_vitb14_gray", embs)

    # 4. CLIP ViT-L/14 images
    if args.skip_existing and _exists("clip_vitl14"):
        print("Skipping clip_vitl14 (exists)")
    else:
        print("\n[4/13] CLIP ViT-L/14 (images)")
        embs = extract_clip_image(paths, device, args.batch_size)
        _save("clip_vitl14", embs)

    # 5. CLIP text embeddings
    if args.skip_existing and _exists("clip_text"):
        print("Skipping clip_text (exists)")
    else:
        print("\n[5/13] CLIP ViT-L/14 (text prompts)")
        text_embs = extract_clip_text(device)
        _save("clip_text", text_embs)

    # 6. Color features
    if args.skip_existing and _exists("color_features"):
        print("Skipping color_features (exists)")
    else:
        print("\n[6/13] Color histograms + IALA ratios")
        color = extract_color_features(paths)
        _save("color_features", color)

    # 7. DINOv3 ViT-S/16
    if args.skip_existing and _exists("dinov3_vits16"):
        print("Skipping dinov3_vits16 (exists)")
    else:
        print("\n[7/13] DINOv3 ViT-S/16")
        embs = extract_dinov3(paths, "dinov3_vits16", device, args.batch_size)
        _save("dinov3_vits16", embs)

    # 8. DINOv3 ViT-B/16
    if args.skip_existing and _exists("dinov3_vitb16"):
        print("Skipping dinov3_vitb16 (exists)")
    else:
        print("\n[8/13] DINOv3 ViT-B/16")
        embs = extract_dinov3(paths, "dinov3_vitb16", device, args.batch_size)
        _save("dinov3_vitb16", embs)

    # 9. DINOv3 ViT-L/16
    if args.skip_existing and _exists("dinov3_vitl16"):
        print("Skipping dinov3_vitl16 (exists)")
    else:
        print("\n[9/13] DINOv3 ViT-L/16")
        embs = extract_dinov3(paths, "dinov3_vitl16", device, args.batch_size)
        _save("dinov3_vitl16", embs)

    # 9b-9g. DINOv3 pooled variants (patch_mean, cls_patch, gem) × (B, L)
    pooled_configs = [
        ("dinov3_vitb16_patch_mean", "dinov3_vitb16", "patch_mean"),
        ("dinov3_vitb16_cls_patch",  "dinov3_vitb16", "cls_patch"),
        ("dinov3_vitb16_gem",        "dinov3_vitb16", "gem"),
        ("dinov3_vitl16_patch_mean", "dinov3_vitl16", "patch_mean"),
        ("dinov3_vitl16_cls_patch",  "dinov3_vitl16", "cls_patch"),
        ("dinov3_vitl16_gem",        "dinov3_vitl16", "gem"),
    ]
    for out_name, model_key, pool in pooled_configs:
        if args.skip_existing and _exists(out_name):
            print(f"Skipping {out_name} (exists)")
        else:
            print(f"\n  DINOv3 pooled: {out_name}")
            embs = extract_dinov3_pooled(paths, model_key, device, args.batch_size, pool=pool)
            _save(out_name, embs)

    # 10. DINOv3 ViT-B/16 grayscale
    if args.skip_existing and _exists("dinov3_vitb16_gray"):
        print("Skipping dinov3_vitb16_gray (exists)")
    else:
        print("\n[10/13] DINOv3 ViT-B/16 (grayscale)")
        embs = extract_dinov3(paths, "dinov3_vitb16", device, args.batch_size, grayscale=True)
        _save("dinov3_vitb16_gray", embs)

    # 11. Band features (horizontal strip HSV)
    if args.skip_existing and _exists("band_features"):
        print("Skipping band_features (exists)")
    else:
        print("\n[12/13] Band features (horizontal strip HSV)")
        band = extract_band_features(paths)
        _save("band_features", band)

    # 13. Segmented band features (SAM-ViT-Base point-prompted, GPU)
    if args.skip_existing and _exists("band_features_sam"):
        print("Skipping band_features_sam (exists)")
    else:
        print("\n[13/13] Segmented band features (SAM point-prompted)")
        band_sam = extract_segmented_band_features_sam(paths, device, batch_size=16)
        _save("band_features_sam", band_sam)

    print("\nAll extractions complete.")


if __name__ == "__main__":
    main()
