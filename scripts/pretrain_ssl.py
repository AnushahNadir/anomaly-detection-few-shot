"""Entry point: SSL backbone fine-tuning (Stage 1).

Usage:
    python scripts/pretrain_ssl.py --data_root data/mvtec --fold 0 [--dry_run]

Excludes meta-test categories from SSL training to avoid leakage.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.mvtec import get_fold_categories, ALL_CATEGORIES
from src.training.ssl_trainer import collect_image_paths, train_ssl
from src.utils.config import SSLConfig, BackboneConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="data/mvtec/mvtec_anomaly_detection")
    parser.add_argument("--fold", type=int, default=0,
                        help="Fold index (0,1,2); meta-test categories excluded from SSL")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--dry_run", action="store_true",
                        help="Run 1 batch only (shape/loss sanity check)")
    args = parser.parse_args()

    meta_test, meta_train = get_fold_categories(args.fold)
    print(f"Fold {args.fold}: meta-test={meta_test}")
    print(f"SSL will train on: {meta_train}")

    cfg = SSLConfig(
        seed=args.seed,
        epochs=1 if args.dry_run else args.epochs,
        batch_size=args.batch_size,
        exclude_categories=meta_test,
        checkpoint_dir=f"checkpoints/ssl/fold{args.fold}",
        backbone=BackboneConfig(),
    )

    # Collect normal images from meta-train categories only
    paths = collect_image_paths(args.data_root, meta_train)
    print(f"Total SSL training images: {len(paths)}")

    if args.dry_run:
        paths = paths[:cfg.batch_size * 2]
        print(f"Dry run: using {len(paths)} images, 1 epoch")

    save_path = f"checkpoints/ssl/fold{args.fold}/backbone_ssl.pt"
    train_ssl(cfg, paths, save_path)


if __name__ == "__main__":
    main()
