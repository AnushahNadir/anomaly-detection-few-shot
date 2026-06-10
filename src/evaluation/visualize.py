"""Anomaly heatmap visualization.

Gaussian smoothing is applied HERE (eval/viz only) — NOT during training.
Training loss operates on pre-smooth logits to preserve sharp supervision signal.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from PIL import Image


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD  = np.array([0.229, 0.224, 0.225])


def _denorm(tensor: torch.Tensor) -> np.ndarray:
    """[3,H,W] normalised tensor → [H,W,3] uint8."""
    arr = tensor.permute(1, 2, 0).cpu().numpy()
    arr = (arr * IMAGENET_STD + IMAGENET_MEAN).clip(0, 1)
    return (arr * 255).astype(np.uint8)


def overlay_heatmap(image_tensor: torch.Tensor,
                    prob_map: torch.Tensor,
                    gt_mask: torch.Tensor | None = None,
                    alpha: float = 0.5,
                    title: str = "") -> plt.Figure:
    """Overlay anomaly probability map on the original image.

    image_tensor: [3, 224, 224] normalised
    prob_map:     [1, 224, 224] or [224, 224] in [0, 1] (post-smooth sigmoid)
    gt_mask:      [1, 224, 224] optional ground truth
    """
    img_np = _denorm(image_tensor)
    H, W = img_np.shape[:2]

    prob = prob_map.squeeze().cpu().numpy()
    heatmap = cm.jet(prob)[:, :, :3]  # [H, W, 3] RGB in [0, 1]
    overlay = ((1 - alpha) * img_np / 255.0 + alpha * heatmap).clip(0, 1)

    n_cols = 3 if gt_mask is not None else 2
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))

    axes[0].imshow(img_np)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(overlay)
    axes[1].set_title("Anomaly Map")
    axes[1].axis("off")

    if gt_mask is not None:
        axes[2].imshow(gt_mask.squeeze().cpu().numpy(), cmap="gray")
        axes[2].set_title("GT Mask")
        axes[2].axis("off")

    if title:
        fig.suptitle(title)
    plt.tight_layout()
    return fig


def save_eval_grid(results: list, output_dir: str, tag: str = ""):
    """Save a grid of heatmap overlays for qualitative inspection.

    results: list of dicts with keys image, prob_map, gt_mask (opt), label, score
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for i, r in enumerate(results):
        title = f"score={r['score']:.3f} label={'anom' if r['label'] else 'normal'}"
        fig = overlay_heatmap(r["image"], r["prob_map"],
                               r.get("gt_mask"), title=title)
        fname = out / f"{tag}_{i:04d}.png"
        fig.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved {len(results)} visualisations to {out}")
