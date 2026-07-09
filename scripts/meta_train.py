"""Entry point: episodic meta-training (Stage 2).

Usage:
    python scripts/meta_train.py --data_root data/mvtec --fold 0
    python scripts/meta_train.py --data_root data/mvtec --fold 0 --ablation patchcore_baseline
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.training.meta_trainer import train_meta
from src.utils.config import MetaConfig, ModelConfig


ABLATION_OVERRIDES = {
    "patchcore_baseline": {"use_film_head": False, "use_task_encoder": False,
                            "ssl_finetuned": False, "local_crop_ssl": False},
    "film_constant_z":    {"use_film_head": True,  "use_task_encoder": False},
    "no_ssl_finetune":    {"ssl_finetuned": False,  "local_crop_ssl": False},
    "no_local_crop":      {"local_crop_ssl": False},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/mvtec/mvtec_anomaly_detection")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_episodes", type=int, default=50_000)
    parser.add_argument("--backbone_ckpt", default=None,
                        help="Path to SSL backbone checkpoint (Stage 1 output)")
    parser.add_argument("--domain_encoder_ckpt", default=None,
                        help="Path to domain encoder checkpoint (Stage 2 output)")
    parser.add_argument("--ablation", default=None,
                        choices=list(ABLATION_OVERRIDES.keys()),
                        help="Ablation configuration name")
    args = parser.parse_args()

    model_cfg = ModelConfig(seed=args.seed)
    if args.ablation and args.ablation in ABLATION_OVERRIDES:
        for k, v in ABLATION_OVERRIDES[args.ablation].items():
            setattr(model_cfg, k, v)
        print(f"Ablation '{args.ablation}' applied: {ABLATION_OVERRIDES[args.ablation]}")

    ckpt_tag = args.ablation or "full"
    cfg = MetaConfig(
        seed=args.seed,
        fold=args.fold,
        n_episodes=args.n_episodes,
        checkpoint_dir=f"checkpoints/meta/fold{args.fold}/{ckpt_tag}",
        model=model_cfg,
    )

    print(f"Meta-training fold {args.fold}")
    print(f"  Episode categories (9): {cfg.episode_categories}")
    print(f"  Val category (monitor only): {cfg.val_categories[args.fold]}")
    print(f"  Model: film_head={model_cfg.use_film_head}, "
          f"task_encoder={model_cfg.use_task_encoder}, "
          f"ssl={model_cfg.ssl_finetuned}")

    train_meta(cfg, args.data_root, args.backbone_ckpt, args.domain_encoder_ckpt)


if __name__ == "__main__":
    main()
