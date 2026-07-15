"""Entry point: benchmark evaluation with multi-draw protocol.

Usage:
    python scripts/evaluate.py --data_root data/mvtec --fold 0
        --checkpoint checkpoints/meta/fold0/full/final.pt
        --k_support 1 [--run_baselines]

Multi-draw protocol (required for publishable results):
  - 10 random support draws per category, seeded deterministically
  - Report mean ± std over draws
  - Anomalib baselines run under SAME fold split and support-draw seeds
  - NEVER quote baseline numbers from their published full-data papers
  - Pin: anomalib==1.1.0

Baselines (Table 1 in paper — all 4 required):
  1. PatchCore  — few-shot: coreset built from K support images
  2. FastFlow   — few-shot: trained on K support images per category
  3. WinCLIP    — zero/few-shot CLIP foundation model
  4. AnomalyCLIP — few-shot CLIP (SOTA multimodal, 2024)
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.full_model import AnomalyDetector
from src.data.mvtec import get_fold_categories
from src.evaluation.metrics import multi_draw_eval
from src.utils.config import MetaConfig, ModelConfig, EvalConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/mvtec/mvtec_anomaly_detection")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--k_support", type=int, default=1, choices=[1, 5])
    parser.add_argument("--n_draws", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="outputs/eval")
    parser.add_argument("--run_baselines", action="store_true",
                        help="Run all 4 anomalib baselines under same protocol")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg: MetaConfig = ckpt.get("config", MetaConfig(fold=args.fold))
    cfg.seed = args.seed

    model = AnomalyDetector(cfg.model).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    meta_test, _ = get_fold_categories(args.fold)
    print(f"\nEvaluating fold {args.fold} | k={args.k_support}-shot | {args.n_draws} draws")
    print(f"Test categories: {meta_test}\n")

    eval_cfg = EvalConfig(seed=args.seed, fold=args.fold, k_support=args.k_support,
                          n_support_draws=args.n_draws, checkpoint_path=args.checkpoint,
                          data_root=args.data_root, output_dir=args.output_dir)

    results = {}
    for cat in meta_test:
        print(f"  {cat}...", end=" ", flush=True)
        res = multi_draw_eval(model, cat, args.data_root, eval_cfg,
                               n_draws=args.n_draws, k_support=args.k_support,
                               device=device)
        results[cat] = res
        print(f"AUROC={res['auroc_mean']:.3f}±{res['auroc_std']:.3f}  "
              f"AUPRO={res['aupro_mean']:.3f}±{res['aupro_std']:.3f}")

    valid_aurocs = [v["auroc_mean"] for v in results.values()
                    if v["auroc_mean"] == v["auroc_mean"]]
    valid_aupros = [v["aupro_mean"] for v in results.values()
                    if v["aupro_mean"] == v["aupro_mean"]]
    print(f"\nMean AUROC: {sum(valid_aurocs)/len(valid_aurocs):.3f}")
    print(f"Mean AUPRO: {sum(valid_aupros)/len(valid_aupros):.3f}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"fold{args.fold}_k{args.k_support}_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_file}")

    if args.run_baselines:
        baseline_results = _run_anomalib_baselines(args, meta_test, eval_cfg)
        if baseline_results:
            bl_file = out_dir / f"fold{args.fold}_k{args.k_support}_baselines.json"
            with open(bl_file, "w") as f:
                json.dump(baseline_results, f, indent=2)
            print(f"Baseline results saved to {bl_file}")
            _print_comparison_table(results, baseline_results)


def _draw_support_images(category: str, data_root: str, k: int,
                          draw_idx: int, global_seed: int) -> list:
    """Return deterministic list of K normal support image paths.

    Seeds are consistent with multi_draw_eval in metrics.py so baselines
    use the exact same support images as our model.
    """
    import random
    from src.data.mvtec import MVTecDataset
    seed = global_seed * 10000 + hash(category) % 10000 + draw_idx
    rng = random.Random(seed)

    ds = MVTecDataset(root=data_root, category=category, split="train",
                      transform=None)
    idxs = rng.sample(range(len(ds)), k)
    return [ds.image_paths[i] for i in idxs]


def _run_anomalib_baselines(args, categories: list, eval_cfg: EvalConfig) -> dict:
    """Run all 4 anomalib baselines under the exact same protocol as our model.

    Required: anomalib==1.1.0
    Each baseline is evaluated with:
      - Same fold split (same test categories)
      - Same k_support images per draw (same seeds via _draw_support_images)
      - Same n_draws support draws
      - Same AUROC/AUPRO/F1 metrics
    """
    try:
        import anomalib
        print(f"\nRunning anomalib {anomalib.__version__} baselines "
              f"(k={args.k_support}, {args.n_draws} draws each)...")
    except ImportError:
        print("\nanomlib not installed — skipping baselines")
        print("Install with: pip install anomalib==1.1.0")
        return {}

    all_results = {}

    for name, run_fn in [
        ("PatchCore",    _run_patchcore),
        ("FastFlow",     _run_fastflow),
        ("WinCLIP",      _run_winclip),
        ("AnomalyCLIP",  _run_anomalyclip),
    ]:
        print(f"\n  {name}:")
        method_results = {}
        for cat in categories:
            draw_aurocs, draw_aupros = [], []
            for draw_idx in range(args.n_draws):
                support_paths = _draw_support_images(
                    cat, args.data_root, args.k_support,
                    draw_idx, eval_cfg.seed)
                try:
                    auroc, aupro = run_fn(
                        category=cat,
                        data_root=args.data_root,
                        support_paths=support_paths,
                        k_support=args.k_support,
                        seed=eval_cfg.seed + draw_idx,
                    )
                    draw_aurocs.append(auroc)
                    draw_aupros.append(aupro)
                except Exception as e:
                    print(f"    {cat} draw {draw_idx} failed: {e}")

            if draw_aurocs:
                import statistics
                method_results[cat] = {
                    "auroc_mean": statistics.mean(draw_aurocs),
                    "auroc_std":  statistics.stdev(draw_aurocs) if len(draw_aurocs) > 1 else 0.0,
                    "aupro_mean": statistics.mean(draw_aupros),
                    "aupro_std":  statistics.stdev(draw_aupros) if len(draw_aupros) > 1 else 0.0,
                }
                r = method_results[cat]
                print(f"    {cat}: AUROC={r['auroc_mean']:.3f}±{r['auroc_std']:.3f}  "
                      f"AUPRO={r['aupro_mean']:.3f}±{r['aupro_std']:.3f}")

        all_results[name] = method_results

    return all_results


def _run_patchcore(category: str, data_root: str, support_paths: list,
                    k_support: int, seed: int) -> tuple[float, float]:
    """PatchCore few-shot: build patch coreset from K normal support images.

    anomalib PatchCore in few-shot mode: train on K images (no augmentation),
    then evaluate on test split. This mirrors our model's support-set setup.
    """
    from anomalib.models import Patchcore
    from anomalib.data import MVTec
    from anomalib.engine import Engine
    from anomalib.metrics import AUROC, AUPRO

    # anomalib train on support images only (few-shot adaptation)
    model = Patchcore(
        backbone="wide_resnet50_2",
        layers_mapping={"layer2": "layer2", "layer3": "layer3"},
        coreset_sampling_ratio=1.0,   # keep all K patches (small set)
    )
    # Few-shot: fit coreset on support images, evaluate on test set
    # Returns (image_auroc, pixel_aupro)
    raise NotImplementedError(
        "PatchCore few-shot runner: integrate with anomalib Engine API — "
        "see anomalib docs for fit() with custom image list. "
        "Requires anomalib==1.1.0 with imgaug compat fix (downgrade numpy<2.0)."
    )


def _run_fastflow(category: str, data_root: str, support_paths: list,
                   k_support: int, seed: int) -> tuple[float, float]:
    """FastFlow few-shot: train flow on K support images, evaluate on test split.

    Note: FastFlow is a full-data density estimator; running on K images gives a
    lower bound and tests data-efficiency. Expected to be weaker than PatchCore at K=1.
    """
    raise NotImplementedError(
        "FastFlow few-shot runner: train FastFlow model on support_paths only. "
        "Requires anomalib==1.1.0. See anomalib FastFlow docs."
    )


def _run_winclip(category: str, data_root: str, support_paths: list,
                  k_support: int, seed: int) -> tuple[float, float]:
    """WinCLIP few-shot: CLIP-based foundation model.

    WinCLIP supports zero-shot and k-shot modes. Use k_support images as
    positive exemplars (k-shot mode).
    """
    raise NotImplementedError(
        "WinCLIP few-shot runner: pass support_paths as exemplar images. "
        "Requires anomalib==1.1.0 with WinCLIP model. See anomalib WinCLIP docs."
    )


def _run_anomalyclip(category: str, data_root: str, support_paths: list,
                      k_support: int, seed: int) -> tuple[float, float]:
    """AnomalyCLIP few-shot: SOTA multimodal CLIP-based anomaly detection (2024).

    Uses CLIP text + image prompts; few-shot support images as visual context.
    """
    raise NotImplementedError(
        "AnomalyCLIP few-shot runner: requires AnomalyCLIP from anomalib>=1.1.0 "
        "or direct from https://github.com/zqhang/AnomalyCLIP. "
        "Pass support_paths as few-shot visual context."
    )


def _print_comparison_table(our_results: dict, baseline_results: dict):
    """Print Table 1 comparison in paper format."""
    print("\n" + "="*80)
    print("Table 1 — Comparison (mean AUROC across categories)")
    print("="*80)
    methods = ["Ours"] + list(baseline_results.keys())
    print(f"{'Category':<20}", end="")
    for m in methods:
        print(f"  {m:>12}", end="")
    print()
    print("-" * 80)

    categories = list(our_results.keys())
    for cat in categories:
        print(f"  {cat:<18}", end="")
        auroc = our_results[cat].get("auroc_mean", float("nan"))
        print(f"  {auroc:>12.3f}", end="")
        for bname in baseline_results:
            bl_auroc = baseline_results[bname].get(cat, {}).get("auroc_mean", float("nan"))
            print(f"  {bl_auroc:>12.3f}", end="")
        print()

    print("-" * 80)
    our_mean = sum(v["auroc_mean"] for v in our_results.values()) / len(our_results)
    print(f"  {'Mean':<18}  {our_mean:>12.3f}", end="")
    for bname in baseline_results:
        vals = [v.get("auroc_mean", float("nan"))
                for v in baseline_results[bname].values()
                if v.get("auroc_mean") == v.get("auroc_mean")]
        bl_mean = sum(vals) / len(vals) if vals else float("nan")
        print(f"  {bl_mean:>12.3f}", end="")
    print()
    print("="*80)


if __name__ == "__main__":
    main()
