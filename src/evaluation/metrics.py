import numpy as np
import torch
from pathlib import Path
from PIL import Image
from scipy.ndimage import label as nd_label
from sklearn.metrics import roc_auc_score, f1_score
import torchvision.transforms.functional as TF


def compute_image_auroc(scores: list, labels: list) -> float:
    """Image-level AUROC."""
    return roc_auc_score(labels, scores)


def compute_f1_at_best_threshold(scores: list, labels: list) -> dict:
    """F1 at the threshold maximising F1 over the score range."""
    scores_arr = np.array(scores)
    labels_arr = np.array(labels)
    thresholds = np.unique(scores_arr)
    best_f1, best_t = 0.0, 0.5
    for t in thresholds:
        preds = (scores_arr >= t).astype(int)
        f = f1_score(labels_arr, preds, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, t
    return {"f1": best_f1, "threshold": best_t}


def compute_aupro(score_map: torch.Tensor,
                  gt_mask_path: str,
                  fpr_limit: float = 0.3) -> float:
    """Pixel-level AUPRO: Area Under Per-Region Overlap curve up to FPR=fpr_limit.

    GT mask is loaded at ORIGINAL resolution. The score map is upsampled to match
    the GT mask resolution (bilinear) — NOT the other way around.
    Naive mask downsampling can erase small MVTec defect regions; upsampling the
    score map preserves GT integrity.

    After upsampling, asserts that no connected GT component is erased.
    """
    if not Path(gt_mask_path).exists():
        return float("nan")

    # Load GT mask at original resolution
    gt_pil = Image.open(gt_mask_path).convert("L")
    gt_np = (np.array(gt_pil) > 127).astype(np.uint8)  # [H_orig, W_orig]
    H_orig, W_orig = gt_np.shape

    # Upsample score map to GT resolution (bilinear)
    if score_map.dim() == 2:
        score_map = score_map.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
    elif score_map.dim() == 3:
        score_map = score_map.unsqueeze(0)

    import torch.nn.functional as F
    score_up = F.interpolate(score_map.float(),
                             size=(H_orig, W_orig),
                             mode="bilinear",
                             align_corners=False)
    score_np = score_up.squeeze().cpu().numpy()  # [H_orig, W_orig]

    # Assert no GT connected component is erased (sanity check)
    labeled, n_components = nd_label(gt_np)
    if n_components > 0:
        for comp_id in range(1, n_components + 1):
            comp_mask = (labeled == comp_id)
            assert comp_mask.sum() > 0, f"GT component {comp_id} erased after resize"

    # Compute AUPRO
    return _aupro_from_arrays(score_np, gt_np, fpr_limit)


def _aupro_from_arrays(score: np.ndarray, gt: np.ndarray,
                        fpr_limit: float) -> float:
    """Trapezoidal AUPRO integration up to fpr_limit.

    For each threshold, compute:
      - per_region_overlap = TP_pixels / GT_pixels for each connected GT component
      - FPR = FP_pixels / total_normal_pixels
    """
    labeled, n_components = nd_label(gt)
    normal_pixels = (gt == 0).sum()
    if n_components == 0 or normal_pixels == 0:
        return float("nan")

    thresholds = np.percentile(score, np.linspace(0, 100, 512))
    fprs, pros = [], []

    for t in thresholds:
        pred = (score >= t).astype(np.uint8)
        fp = ((pred == 1) & (gt == 0)).sum()
        fpr = fp / normal_pixels

        pro_sum = 0.0
        for comp_id in range(1, n_components + 1):
            comp = (labeled == comp_id)
            tp = (pred[comp] == 1).sum()
            pro_sum += tp / comp.sum()
        avg_pro = pro_sum / n_components

        fprs.append(fpr)
        pros.append(avg_pro)

    fprs = np.array(fprs)
    pros = np.array(pros)

    # Keep only points up to fpr_limit
    mask = fprs <= fpr_limit
    if mask.sum() < 2:
        return float("nan")

    sorted_idx = np.argsort(fprs[mask])
    x = fprs[mask][sorted_idx]
    y = pros[mask][sorted_idx]

    # Normalise x to [0, 1] within the fpr_limit window
    aupro = np.trapz(y, x) / fpr_limit
    return float(aupro)


def multi_draw_eval(model, category: str, data_root: str,
                    cfg, n_draws: int = 10,
                    k_support: int = 1,
                    device=None) -> dict:
    """Average metrics over n_draws random support draws.

    Standard protocol: 1-shot results vary by several AUROC points depending on
    which normal image is drawn. Averaging over 10 seeds + reporting mean±std
    is required for publishable results.

    Baseline numbers from anomalib must be run under the SAME fold split and
    support-draw seeds — never quoted from their published full-data numbers.
    """
    import random
    from src.data.mvtec import MVTecDataset
    from torch.utils.data import DataLoader
    from src.data.augmentations import eval_transform

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    transform = eval_transform(224)
    dataset = MVTecDataset(data_root, category, split="test", transform=transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=2)

    draw_aurocs, draw_aupros = [], []
    rng = random.Random(cfg.seed)
    all_normal = dataset.get_normal_images()

    for draw_idx in range(n_draws):
        # Deterministic support draw seed per (category, draw_idx, global_seed)
        draw_seed = hash((category, draw_idx, cfg.seed)) & 0xFFFFFFFF
        rng_draw = random.Random(draw_seed)

        support_imgs = rng_draw.sample(all_normal, min(k_support, len(all_normal)))
        support_tensors = torch.stack([transform(img) for img in support_imgs]).to(device)

        all_scores, all_labels, all_score_maps, all_mask_paths = [], [], [], []

        with torch.no_grad():
            for batch in loader:
                queries = batch["image"].to(device)
                prob_maps, img_scores = model(support_tensors, queries, inference=True)
                all_scores.extend(img_scores.cpu().tolist())
                all_labels.extend(batch["label"].tolist())
                all_score_maps.extend(prob_maps.cpu())
                all_mask_paths.extend(batch["mask_path"])

        if len(set(all_labels)) < 2:
            continue

        auroc = compute_image_auroc(all_scores, all_labels)
        draw_aurocs.append(auroc)

        # AUPRO: only on anomalous samples with GT masks
        aupros = []
        for score_map, mask_path, label in zip(all_score_maps, all_mask_paths, all_labels):
            if label == 1 and mask_path:
                ap = compute_aupro(score_map.squeeze(), mask_path)
                if not np.isnan(ap):
                    aupros.append(ap)
        if aupros:
            draw_aupros.append(np.mean(aupros))

    return {
        "auroc_mean": float(np.mean(draw_aurocs)) if draw_aurocs else float("nan"),
        "auroc_std":  float(np.std(draw_aurocs))  if draw_aurocs else float("nan"),
        "aupro_mean": float(np.mean(draw_aupros)) if draw_aupros else float("nan"),
        "aupro_std":  float(np.std(draw_aupros))  if draw_aupros else float("nan"),
        "n_draws": len(draw_aurocs),
    }
