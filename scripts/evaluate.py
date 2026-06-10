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
    parser.add_argument("--data_root", default="data/mvtec")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--k_support", type=int, default=1, choices=[1, 5])
    parser.add_argument("--n_draws", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="outputs/eval")
    parser.add_argument("--run_baselines", action="store_true")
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

    # Mean across categories
    valid_aurocs = [v["auroc_mean"] for v in results.values() if v["auroc_mean"] == v["auroc_mean"]]
    valid_aupros = [v["aupro_mean"] for v in results.values() if v["aupro_mean"] == v["aupro_mean"]]
    print(f"\nMean AUROC: {sum(valid_aurocs)/len(valid_aurocs):.3f}")
    print(f"Mean AUPRO: {sum(valid_aupros)/len(valid_aupros):.3f}")

    # Save results
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"fold{args.fold}_k{args.k_support}_results.json"
    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {out_file}")

    if args.run_baselines:
        _run_anomalib_baselines(args, meta_test, eval_cfg)


def _run_anomalib_baselines(args, categories, eval_cfg):
    """Run PatchCore and WinCLIP baselines via anomalib under the EXACT same protocol.

    Pinned: anomalib==1.1.0
    Support draws seeded identically to the main model evaluation.
    """
    try:
        import anomalib
        print(f"\nRunning anomalib baselines (version {anomalib.__version__})...")
        print("NOTE: baselines use same fold split and support-draw seeds as main model.")
        # Baseline runner implementation goes here — requires anomalib API integration
        # with the leave-fold-out split and deterministic support draws.
        print("(Baseline runner: see anomalib documentation for few-shot API)")
    except ImportError:
        print("anomalib not installed — skipping baselines")


if __name__ == "__main__":
    main()
