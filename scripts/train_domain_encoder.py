"""Entry point: domain encoder training (Stage 2).

Usage:
    python scripts/train_domain_encoder.py --data_root data/mvtec --fold 0
        --ssl_checkpoint checkpoints/ssl/fold0/backbone_ssl.pt

Stage 2 trains a discriminative embed head on top of the frozen SSL backbone.
The embed head learns to separate meta-train categories in a 256-d space.
At meta-training/test time, z = mean of K support embeddings in this space
(Prototypical Networks applied to task conditioning).

Sanity targets:
  - Validation accuracy > 70% by epoch 30 on meta-train categories
  - t-SNE of 256-d embeddings should show category clusters
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.mvtec import get_fold_categories
from src.training.domain_encoder_trainer import (
    collect_category_paths,
    train_domain_encoder,
)
from src.utils.config import DomainEncoderConfig, BackboneConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/mvtec/mvtec_anomaly_detection")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ssl_checkpoint", default=None,
                        help="SSL backbone checkpoint from Stage 1")
    args = parser.parse_args()

    meta_test, meta_train = get_fold_categories(args.fold)
    print(f"Fold {args.fold}: meta-test={meta_test}")
    print(f"Domain encoder will train on {len(meta_train)} categories: {meta_train}")

    image_paths, labels = collect_category_paths(args.data_root, meta_train)
    print(f"Total training images: {len(image_paths)}")

    cfg = DomainEncoderConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_dir=f"checkpoints/domain_encoder/fold{args.fold}",
        backbone=BackboneConfig(),
    )

    save_path = f"checkpoints/domain_encoder/fold{args.fold}/domain_encoder.pt"
    train_domain_encoder(
        cfg=cfg,
        image_paths=image_paths,
        labels=labels,
        n_categories=len(meta_train),
        backbone_checkpoint=args.ssl_checkpoint,
        save_path=save_path,
    )
    print(f"\nDone. Use this checkpoint in Stage 3:")
    print(f"  python scripts/meta_train.py --fold {args.fold} "
          f"--backbone_ckpt checkpoints/ssl/fold{args.fold}/backbone_ssl.pt "
          f"--domain_encoder_ckpt {save_path}")


if __name__ == "__main__":
    main()
