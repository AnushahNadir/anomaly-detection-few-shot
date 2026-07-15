#!/usr/bin/env python3
"""
Baseline comparison: PatchCore, WinCLIP, AnomalyCLIP, FastFlow.

Each model is evaluated under the same multi-draw few-shot protocol
used by the main PROTO-FiLM framework:
  - K support images drawn N times with deterministic per-draw seeds
  - seed_draw = hash((category, draw_idx, global_seed)) & 0xFFFFFFFF
  - Image AUROC and pixel AUPRO reported as mean ± std over draws

Run (example):
  python scripts/baseline_comparison.py \
    --data_root data/mvtec --fold 0 --k_support 5 --n_draws 10

Results saved to:
  outputs/baseline_comparison/fold{N}_k{K}.json
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as T
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.mvtec import FOLDS, MVTecDataset, get_fold_categories
from src.evaluation.metrics import compute_aupro, compute_image_auroc

_trapz = getattr(np, "trapezoid", np.trapz)  # NumPy 2.0 compat

# ── Transforms ─────────────────────────────────────────────────────────────────
_IMAGENET_NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
_CLIP_NORM = T.Normalize(
    [0.48145466, 0.4578275, 0.40821073],
    [0.26862954, 0.26130258, 0.27577711],
)


def _imagenet_tf(size: int = 224) -> T.Compose:
    return T.Compose(
        [T.Resize(256), T.CenterCrop(size), T.ToTensor(), _IMAGENET_NORM]
    )


def _clip_tf(size: int = 224) -> T.Compose:
    return T.Compose(
        [
            T.Resize(size, interpolation=T.InterpolationMode.BICUBIC),
            T.CenterCrop(size),
            T.ToTensor(),
            _CLIP_NORM,
        ]
    )


# ── Model singletons (loaded once, reused across categories) ───────────────────
_CLIP_CACHE: Dict[str, object] = {}
_WRN_CACHE: Dict[str, object] = {}


def _get_clip(device: str):
    if device not in _CLIP_CACHE:
        import open_clip

        m, _, _ = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=device
        )
        m.eval()
        _CLIP_CACHE[device] = m
    return _CLIP_CACHE[device]


def _get_wrn50(device: str):
    if device not in _WRN_CACHE:
        m = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(device)
        m.eval()
        _WRN_CACHE[device] = m
    return _WRN_CACHE[device]


# ── WRN-50 feature extraction ──────────────────────────────────────────────────
@torch.no_grad()
def _extract_wrn_patches(
    pil_images: List[Image.Image], device: str, batch_size: int = 8
) -> torch.Tensor:
    """Returns [N, 1536, 28, 28] — layer2 (512) + layer3 upsampled (1024) concat."""
    tf = _imagenet_tf()
    wrn = _get_wrn50(device)
    all_feats = []
    for i in range(0, len(pil_images), batch_size):
        x = torch.stack([tf(img) for img in pil_images[i : i + batch_size]]).to(device)
        x = wrn.maxpool(wrn.relu(wrn.bn1(wrn.conv1(x))))
        x = wrn.layer1(x)
        feat2 = wrn.layer2(x)  # [B, 512, 28, 28]
        feat3 = wrn.layer3(feat2)  # [B, 1024, 14, 14]
        feat3_up = F.interpolate(feat3, size=(28, 28), mode="bilinear", align_corners=False)
        all_feats.append(torch.cat([feat2, feat3_up], dim=1).cpu())
    return torch.cat(all_feats, dim=0)  # [N, 1536, 28, 28]


@torch.no_grad()
def _extract_wrn_layer3(
    pil_images: List[Image.Image], device: str, batch_size: int = 8
) -> torch.Tensor:
    """Returns [N, 1024, 14, 14] layer3 feature maps."""
    tf = _imagenet_tf()
    wrn = _get_wrn50(device)
    all_feats = []
    for i in range(0, len(pil_images), batch_size):
        x = torch.stack([tf(img) for img in pil_images[i : i + batch_size]]).to(device)
        x = wrn.maxpool(wrn.relu(wrn.bn1(wrn.conv1(x))))
        x = wrn.layer1(x)
        x = wrn.layer2(x)
        all_feats.append(wrn.layer3(x).cpu())
    return torch.cat(all_feats, dim=0)


# ── CLIP patch token extraction ────────────────────────────────────────────────
@torch.no_grad()
def _extract_clip_patches(
    pil_images: List[Image.Image],
    device: str,
    apply_proj: bool = False,
    batch_size: int = 8,
) -> torch.Tensor:
    """Returns [N, 256, D] CLIP ViT-L/14 patch tokens (after last resblock).

    Handles both seq-first [L,B,D] and batch-first [B,L,D] hook outputs.
    D = 1024 (raw) or 768 (with visual.proj applied, for text-space comparison).
    """
    clip = _get_clip(device)
    tf = _clip_tf()
    hook_out: List[Optional[torch.Tensor]] = [None]

    def _hook(module, inp, out):
        hook_out[0] = out.detach()

    handle = clip.visual.transformer.resblocks[-1].register_forward_hook(_hook)
    all_patches = []

    try:
        for i in range(0, len(pil_images), batch_size):
            batch = torch.stack(
                [tf(img) for img in pil_images[i : i + batch_size]]
            ).to(device)
            B = batch.shape[0]
            clip.encode_image(batch)  # triggers hook

            raw = hook_out[0]  # [L, B, D] or [B, L, D]
            # Normalise to batch-first [B, L, D]
            feats = raw if raw.shape[0] == B else raw.permute(1, 0, 2)
            patches = feats[:, 1:, :]  # skip CLS → [B, 256, D]

            if apply_proj:
                if hasattr(clip.visual, "ln_post"):
                    patches = clip.visual.ln_post(patches)
                if hasattr(clip.visual, "proj") and clip.visual.proj is not None:
                    patches = patches @ clip.visual.proj.to(patches.dtype)

            all_patches.append(patches.cpu())
    finally:
        handle.remove()

    return torch.cat(all_patches, dim=0)  # [N, 256, D]


# ── Chunked min-L2 distance ────────────────────────────────────────────────────
def _chunked_min_dist(
    queries: torch.Tensor, bank: torch.Tensor, chunk: int = 512
) -> torch.Tensor:
    """queries [Q, D], bank [M, D] → min L2 dist [Q]."""
    dists = []
    for start in range(0, queries.shape[0], chunk):
        q = queries[start : start + chunk].float().unsqueeze(0)  # [1, C, D]
        d = torch.cdist(q, bank.float().unsqueeze(0)).squeeze(0)  # [C, M]
        dists.append(d.min(dim=1).values)
    return torch.cat(dists)


# ══════════════════════════════════════════════════════════════════════════════
#  Baseline models
# ══════════════════════════════════════════════════════════════════════════════


class PatchCoreBaseline:
    """WRN-50 two-level patch memory bank (layer2 + layer3) + chunked min-L2."""

    name = "PatchCore"
    _BATCH = 8

    def __init__(self, device: str) -> None:
        self.device = device
        self.bank: Optional[torch.Tensor] = None  # [M, 1536]

    def fit(self, support_pil: List[Image.Image], category_name: str = "") -> None:
        feats = _extract_wrn_patches(support_pil, self.device, self._BATCH)
        B, C, H, W = feats.shape
        self.bank = feats.permute(0, 2, 3, 1).reshape(-1, C)  # [B*H*W, 1536]

    def score(
        self, test_pil: List[Image.Image]
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.bank is not None, "call fit() first"
        feats = _extract_wrn_patches(test_pil, self.device, self._BATCH)
        B, C, H, W = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(B, H * W, C)  # [N, 784, 1536]

        maps = []
        for b in range(B):
            d = _chunked_min_dist(patches[b], self.bank)  # [784]
            maps.append(d.reshape(H, W))

        score_maps = torch.stack(maps)  # [N, 28, 28]
        score_maps = F.interpolate(
            score_maps.unsqueeze(1).float(), size=(224, 224),
            mode="bilinear", align_corners=False,
        ).squeeze(1)
        img_scores = score_maps.flatten(1).max(dim=1).values
        return score_maps.numpy(), img_scores.numpy()


class WinCLIPBaseline:
    """CLIP ViT-L/14 patch visual bank + max-cosine-similarity scoring."""

    name = "WinCLIP"
    _BATCH = 8
    _N_PATCHES = 256  # (224/14)^2

    def __init__(self, device: str) -> None:
        self.device = device
        self.bank: Optional[torch.Tensor] = None  # [K*256, D]

    def fit(self, support_pil: List[Image.Image], category_name: str = "") -> None:
        patches = _extract_clip_patches(
            support_pil, self.device, apply_proj=False, batch_size=self._BATCH
        )
        K, N, D = patches.shape
        bank = patches.reshape(-1, D)  # [K*256, 1024]
        self.bank = F.normalize(bank, dim=-1)  # unit-norm for cosine sim

    def score(
        self, test_pil: List[Image.Image]
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.bank is not None
        patches = _extract_clip_patches(
            test_pil, self.device, apply_proj=False, batch_size=self._BATCH
        )
        B, N, D = patches.shape
        patches_norm = F.normalize(patches, dim=-1)  # [B, 256, D]
        bank = self.bank  # [K*256, D]

        maps = []
        for b in range(B):
            sim = (patches_norm[b] @ bank.T).max(dim=-1).values  # [256]
            maps.append((1.0 - sim).reshape(16, 16))

        score_maps = torch.stack(maps)  # [B, 16, 16]
        score_maps = F.interpolate(
            score_maps.unsqueeze(1).float(), size=(224, 224),
            mode="bilinear", align_corners=False,
        ).squeeze(1)
        img_scores = score_maps.flatten(1).max(dim=1).values
        return score_maps.numpy(), img_scores.numpy()


# ── AnomalyCLIP text templates ─────────────────────────────────────────────────
_ANOMALY_TEMPLATES = [
    "a photo of {} with anomaly",
    "a photo of damaged {}",
    "a photo of {} with defect",
    "a photo of {} with scratch",
    "a photo of {} with crack",
    "a photo of {} with contamination",
    "a photo of {} with hole",
    "a photo of {} with missing part",
    "a photo of {} with bent part",
    "a photo of {} with broken surface",
]
_NORMAL_TEMPLATES = [
    "a photo of {}",
    "a photo of a normal {}",
    "a photo of a good {}",
    "a photo of {} without anomaly",
    "a photo of {} with no defect",
    "a photo of a perfect {}",
]


class AnomalyCLIPBaseline:
    """CLIP ViT-L/14: text anomaly/normal prompts + visual support bank (equal weight).

    Pure text-only scoring is draw-invariant (identical scores each draw).
    Adding the visual matching term makes results support-set dependent, which
    is required for a meaningful few-shot comparison.
    """

    name = "AnomalyCLIP"
    _BATCH = 8

    def __init__(self, device: str) -> None:
        self.device = device
        self.anomaly_emb: Optional[torch.Tensor] = None
        self.normal_emb: Optional[torch.Tensor] = None
        self.visual_bank: Optional[torch.Tensor] = None  # [K*256, 768]

    def fit(self, support_pil: List[Image.Image], category_name: str) -> None:
        import open_clip

        clip = _get_clip(self.device)
        tok = open_clip.get_tokenizer("ViT-L-14")

        def _encode_text(templates: List[str]) -> torch.Tensor:
            texts = [t.format(category_name) for t in templates]
            tokens = tok(texts).to(self.device)
            with torch.no_grad():
                emb = clip.encode_text(tokens).float()
            return F.normalize(emb, dim=-1).cpu()

        self.anomaly_emb = _encode_text(_ANOMALY_TEMPLATES)  # [T_a, 768]
        self.normal_emb  = _encode_text(_NORMAL_TEMPLATES)   # [T_n, 768]

        # Build visual support bank in the projected (text-compatible) space
        patches = _extract_clip_patches(
            support_pil, self.device, apply_proj=True, batch_size=self._BATCH
        )  # [K, 256, 768]
        K, N, D = patches.shape
        bank = patches.reshape(-1, D)  # [K*256, 768]
        self.visual_bank = F.normalize(bank, dim=-1).cpu()

    def score(
        self, test_pil: List[Image.Image]
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.anomaly_emb is not None, "call fit() first"
        patches = _extract_clip_patches(
            test_pil, self.device, apply_proj=True, batch_size=self._BATCH
        )
        B, N, D = patches.shape  # [B, 256, 768]
        patches_norm = F.normalize(patches, dim=-1)

        a_emb = self.anomaly_emb   # [T_a, 768]
        n_emb = self.normal_emb    # [T_n, 768]
        v_bank = self.visual_bank  # [K*256, 768]

        maps = []
        for b in range(B):
            p = patches_norm[b]  # [256, 768]
            # Text guidance: higher = more anomalous
            text_score = (p @ a_emb.T).mean(dim=-1) - (p @ n_emb.T).mean(dim=-1)
            # Visual support: 1 - max cosine sim to normal support patches
            visual_score = 1.0 - (p @ v_bank.T).max(dim=-1).values
            maps.append((0.5 * text_score + 0.5 * visual_score).reshape(16, 16))

        score_maps = torch.stack(maps)
        score_maps = F.interpolate(
            score_maps.unsqueeze(1).float(), size=(224, 224),
            mode="bilinear", align_corners=False,
        ).squeeze(1)
        img_scores = score_maps.flatten(1).max(dim=1).values
        return score_maps.numpy(), img_scores.numpy()


class FastFlowBaseline:
    """WRN-50 layer3 → PCA(128) → FrEIA 4-block NF, scored by patch NLL."""

    name = "FastFlow"
    _BATCH = 8
    _PCA_DIM = 128
    _N_FLOW_BLOCKS = 4
    _FLOW_EPOCHS = 150
    _FLOW_LR = 1e-3

    def __init__(self, device: str) -> None:
        self.device = device
        self.pca_mean: Optional[torch.Tensor] = None
        self.pca_W: Optional[torch.Tensor] = None    # [1024, 128]
        self.feat_mean: Optional[torch.Tensor] = None
        self.feat_std: Optional[torch.Tensor] = None
        self.flow = None

    def fit(self, support_pil: List[Image.Image], category_name: str = "") -> None:
        import FrEIA.framework as Ff
        import FrEIA.modules as Fm
        import torch.nn as nn

        feats = _extract_wrn_layer3(support_pil, self.device, self._BATCH)
        B, C, H, W = feats.shape  # [K, 1024, 14, 14]

        patches = feats.permute(0, 2, 3, 1).reshape(-1, C).float()  # [K*196, 1024]
        self._H, self._W = H, W

        # PCA via truncated SVD
        self.pca_mean = patches.mean(dim=0)
        centered = patches - self.pca_mean
        _, _, Vt = torch.linalg.svd(centered, full_matrices=False)
        self.pca_W = Vt[: self._PCA_DIM].T  # [1024, 128]

        proj = centered @ self.pca_W  # [K*196, 128]
        self.feat_mean = proj.mean(dim=0)
        self.feat_std = proj.std(dim=0).clamp(min=1e-6)
        proj_norm = (proj - self.feat_mean) / self.feat_std

        # Build normalizing flow
        def _subnet(in_d: int, out_d: int) -> nn.Module:
            return nn.Sequential(
                nn.Linear(in_d, 256), nn.ReLU(), nn.Linear(256, out_d)
            )

        self.flow = Ff.SequenceINN(self._PCA_DIM)
        for _ in range(self._N_FLOW_BLOCKS):
            self.flow.append(
                Fm.AllInOneBlock, subnet_constructor=_subnet, permute_soft=True
            )
        self.flow = self.flow.to(self.device)

        opt = torch.optim.Adam(self.flow.parameters(), lr=self._FLOW_LR)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(proj_norm.to(self.device)),
            batch_size=256,
            shuffle=True,
        )

        self.flow.train()
        for _ in range(self._FLOW_EPOCHS):
            for (x_batch,) in loader:
                z, log_jac = self.flow(x_batch)
                loss = 0.5 * (z ** 2).sum(dim=1).mean() - log_jac.mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.flow.eval()

    def score(
        self, test_pil: List[Image.Image]
    ) -> Tuple[np.ndarray, np.ndarray]:
        assert self.flow is not None, "call fit() first"
        feats = _extract_wrn_layer3(test_pil, self.device, self._BATCH)
        B, C, H, W = feats.shape

        patches = feats.permute(0, 2, 3, 1).reshape(-1, C).float()
        pca_mean = self.pca_mean.to(self.device)
        pca_W = self.pca_W.to(self.device)
        feat_mean = self.feat_mean.to(self.device)
        feat_std = self.feat_std.to(self.device)

        proj = (patches.to(self.device) - pca_mean) @ pca_W
        proj_norm = (proj - feat_mean) / feat_std

        with torch.no_grad():
            z, log_jac = self.flow(proj_norm)
            nll = 0.5 * (z ** 2).sum(dim=1) - log_jac  # [B*H*W]

        score_maps = nll.reshape(B, H, W).cpu()  # [B, 14, 14]
        score_maps = F.interpolate(
            score_maps.unsqueeze(1).float(), size=(224, 224),
            mode="bilinear", align_corners=False,
        ).squeeze(1)
        img_scores = score_maps.flatten(1).max(dim=1).values
        return score_maps.numpy(), img_scores.numpy()


# ══════════════════════════════════════════════════════════════════════════════
#  Evaluation
# ══════════════════════════════════════════════════════════════════════════════


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def _load_test_set(
    data_root: str, category: str
) -> Tuple[List[Image.Image], List[int], List[str]]:
    ds = MVTecDataset(data_root, category, split="test")
    pil_imgs = [Image.open(s["image_path"]).convert("RGB") for s in ds.samples]
    labels = [s["label"] for s in ds.samples]
    mask_paths = [s["mask_path"] or "" for s in ds.samples]
    return pil_imgs, labels, mask_paths


def evaluate_model(
    model,
    category: str,
    data_root: str,
    k_support: int,
    n_draws: int,
    seed: int,
) -> dict:
    """Multi-draw evaluation for one baseline model on one MVTec category."""
    test_pil, labels, mask_paths = _load_test_set(data_root, category)

    train_ds = MVTecDataset(data_root, category, split="train")
    all_normal = [
        Image.open(s["image_path"]).convert("RGB")
        for s in train_ds.samples
        if s["label"] == 0
    ]

    k = min(k_support, len(all_normal))
    if k < k_support:
        print(f"  [WARN] {category}: only {len(all_normal)} normal train images")

    draw_aurocs, draw_aupros = [], []

    for draw_idx in range(n_draws):
        draw_seed = hash((category, draw_idx, seed)) & 0xFFFFFFFF
        support = random.Random(draw_seed).sample(all_normal, k)

        model.fit(support, category)
        raw_maps, raw_scores = model.score(test_pil)

        norm_maps = _minmax_norm(raw_maps)
        norm_scores = _minmax_norm(raw_scores)

        if len(set(labels)) < 2:
            print(f"  [WARN] {category} draw {draw_idx}: no anomalous samples")
            continue

        try:
            auroc = compute_image_auroc(norm_scores.tolist(), labels)
        except ValueError:
            continue
        draw_aurocs.append(auroc)

        aupros = []
        for idx, (label, mp) in enumerate(zip(labels, mask_paths)):
            if label == 1 and mp:
                ap = compute_aupro(torch.tensor(norm_maps[idx]), mp)
                if not np.isnan(ap):
                    aupros.append(ap)
        if aupros:
            draw_aupros.append(float(np.mean(aupros)))

        line = f"  draw {draw_idx + 1}/{n_draws}: AUROC={auroc:.4f}"
        if aupros:
            line += f"  AUPRO={np.mean(aupros):.4f}"
        print(line)

    return {
        "auroc_mean": float(np.mean(draw_aurocs)) if draw_aurocs else float("nan"),
        "auroc_std": float(np.std(draw_aurocs)) if draw_aurocs else float("nan"),
        "aupro_mean": float(np.mean(draw_aupros)) if draw_aupros else float("nan"),
        "aupro_std": float(np.std(draw_aupros)) if draw_aupros else float("nan"),
        "n_draws": len(draw_aurocs),
    }


def _print_table(
    results: Dict[str, Dict], models: List[str], categories: List[str]
) -> None:
    col = 11
    sep = "=" * (16 + len(models) * col * 2)
    print(f"\n{sep}")
    hdr = f"{'':16}" + "".join(f"{m:>{col * 2}}" for m in models)
    sub = f"{'Category':16}" + "".join(
        f"{'AUROC':>{col}}{'AUPRO':>{col}}" for _ in models
    )
    print(hdr)
    print(sub)
    print("-" * (16 + len(models) * col * 2))

    for cat in categories:
        row = f"{cat:16}"
        for m in models:
            r = results.get(m, {}).get(cat, {})
            auroc = r.get("auroc_mean", float("nan"))
            aupro = r.get("aupro_mean", float("nan"))
            row += f"{auroc:>{col}.4f}{aupro:>{col}.4f}"
        print(row)

    print("-" * (16 + len(models) * col * 2))
    row = f"{'MEAN':16}"
    for m in models:
        cat_res = [results.get(m, {}).get(c, {}) for c in categories]
        auroc_m = float(np.nanmean([r.get("auroc_mean", float("nan")) for r in cat_res]))
        aupro_m = float(np.nanmean([r.get("aupro_mean", float("nan")) for r in cat_res]))
        row += f"{auroc_m:>{col}.4f}{aupro_m:>{col}.4f}"
    print(row)
    print(sep)


# ── CLI ────────────────────────────────────────────────────────────────────────
_MODEL_REGISTRY = {
    "PatchCore": PatchCoreBaseline,
    "WinCLIP": WinCLIPBaseline,
    "AnomalyCLIP": AnomalyCLIPBaseline,
    "FastFlow": FastFlowBaseline,
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Few-shot baseline comparison on MVTec AD"
    )
    parser.add_argument("--data_root", default="data/mvtec")
    parser.add_argument("--fold", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--k_support", type=int, default=5)
    parser.add_argument("--n_draws", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="outputs/baseline_comparison")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(_MODEL_REGISTRY),
        choices=list(_MODEL_REGISTRY),
        metavar="MODEL",
        help=f"Models to run (default: all). Choices: {list(_MODEL_REGISTRY)}",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=None,
        help="Override test categories (default: fold test set)",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Fold   : {args.fold}  |  k={args.k_support}  draws={args.n_draws}  seed={args.seed}")

    test_cats, _ = get_fold_categories(args.fold)
    categories = args.categories or test_cats
    print(f"Categories : {categories}\n")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict] = {}

    for name in args.models:
        print(f"\n{'='*60}")
        print(f"  {name}")
        print(f"{'='*60}")
        model = _MODEL_REGISTRY[name](device)
        results[name] = {}

        for cat in categories:
            print(f"\n[{name}] {cat}")
            res = evaluate_model(model, cat, args.data_root,
                                 args.k_support, args.n_draws, args.seed)
            results[name][cat] = res
            print(
                f"  → AUROC {res['auroc_mean']:.4f} ± {res['auroc_std']:.4f}  "
                f"AUPRO {res['aupro_mean']:.4f} ± {res['aupro_std']:.4f}"
            )

    out_path = out_dir / f"fold{args.fold}_k{args.k_support}.json"
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nResults → {out_path}")

    _print_table(results, args.models, categories)


if __name__ == "__main__":
    main()
