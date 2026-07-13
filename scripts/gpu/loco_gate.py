"""
LOCO GATE (the go/no-go for the whole pivot).

Question: does per-task PCA (the SubspaceAD-style patch method that beats us on
standard MVTec) COLLAPSE on *logical* anomalies? If yes -> there is a real opening
for a relational method, and we go. If no -> rethink.

It reports few-shot image-AUROC per category, split into:
  - good vs STRUCTURAL anomalies  (patch methods can often catch these)
  - good vs LOGICAL anomalies      (patch methods should FAIL here <- the gate)

Self-contained: extracts features on the fly (no separate cache step), reuses the
DINOv2 extractor from cache_features.py. Run on a GPU machine.

Usage:
    python scripts/gpu/loco_gate.py --data data/mvtec_loco --img_size 448 --draws 5
    # quick check on one category:
    python scripts/gpu/loco_gate.py --data data/mvtec_loco --smoke

Report back: the printed table (especially the LOGICAL column).
DECISION RULE: if mean LOGICAL AUROC is markedly below STRUCTURAL (e.g. logical
< ~0.70 while structural > ~0.85), the gate PASSES -> the opening is real.
"""
import os, sys, glob, argparse, random
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))  # repo root -> src
sys.path.insert(0, os.path.abspath(HERE))                            # this dir -> cache_features
from cache_features import make_extractor, build_transform  # noqa
from src.models.subspace import direct_pca_subspace, subspace_residual   # noqa

SHOTS = (1, 2, 4, 8)
LOCO_CATS = ["breakfast_box", "juice_bottle", "pushpins", "screw_bag",
             "splicing_connectors"]


def l2n(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-6)


def load_split(extract, tfm, cat_dir, subfolder, device, limit=None):
    """Extract patch features for every image in test/<subfolder> or train/good."""
    files = sorted(glob.glob(os.path.join(cat_dir, subfolder, "*.png")))
    if limit:
        files = files[:limit]
    feats = []
    for i in range(0, len(files), 8):
        batch = torch.stack([tfm(Image.open(f).convert("RGB")) for f in files[i:i + 8]])
        feats.append(extract(batch).float())          # [b, P, D]
    return torch.cat(feats) if feats else torch.empty(0)


@torch.no_grad()
def image_scores(test_feats, mu, U):
    """Per image: max patch residual to the subspace."""
    scores = []
    for j in range(len(test_feats)):
        r = subspace_residual(l2n(test_feats[j]), mu, U)
        scores.append(r.max().item())
    return np.array(scores)


def gate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| backbone:", args.backbone, "| img_size:", args.img_size)
    extract = make_extractor(args.backbone, device)
    tfm = build_transform(args.img_size)

    cats = LOCO_CATS[:1] if args.smoke else LOCO_CATS
    draws = 2 if args.smoke else args.draws
    rows = {}
    for c in cats:
        cdir = os.path.join(args.data, c)
        if not os.path.isdir(cdir):
            print("MISSING category dir:", cdir); continue
        train = load_split(extract, tfm, cdir, os.path.join("train", "good"), device,
                           limit=50 if args.smoke else None)
        good = load_split(extract, tfm, cdir, os.path.join("test", "good"), device)
        logi = load_split(extract, tfm, cdir, os.path.join("test", "logical_anomalies"), device)
        stru = load_split(extract, tfm, cdir, os.path.join("test", "structural_anomalies"), device)
        print(f"{c}: train {len(train)} good {len(good)} logical {len(logi)} structural {len(stru)}")

        for K in SHOTS:
            auc_log, auc_str = [], []
            for d in range(draws):
                g = torch.Generator().manual_seed(100 * K + d)
                idx = torch.randperm(len(train), generator=g)[:K]
                supp = l2n(train[idx].reshape(-1, train.shape[-1]))
                mu, U = direct_pca_subspace(supp, rank=args.rank)
                s_good = image_scores(good, mu, U)
                if len(logi):
                    s_log = image_scores(logi, mu, U)
                    y = np.r_[np.zeros(len(s_good)), np.ones(len(s_log))]
                    auc_log.append(roc_auc_score(y, np.r_[s_good, s_log]))
                if len(stru):
                    s_str = image_scores(stru, mu, U)
                    y = np.r_[np.zeros(len(s_good)), np.ones(len(s_str))]
                    auc_str.append(roc_auc_score(y, np.r_[s_good, s_str]))
            rows.setdefault(K, {})[c] = (
                float(np.mean(auc_log)) if auc_log else float("nan"),
                float(np.mean(auc_str)) if auc_str else float("nan"))

    print("\n==== per-task PCA on MVTec-LOCO (image-AUROC) ====")
    print(f"{'K':>3} {'category':22} {'LOGICAL':>9} {'STRUCTURAL':>11}")
    for K in SHOTS:
        if K not in rows:
            continue
        for c, (lg, st) in rows[K].items():
            print(f"{K:>3} {c:22} {lg:>9.3f} {st:>11.3f}")
        ls = [v[0] for v in rows[K].values() if v[0] == v[0]]
        ss = [v[1] for v in rows[K].values() if v[1] == v[1]]
        print(f"{K:>3} {'MEAN':22} {np.mean(ls):>9.3f} {np.mean(ss):>11.3f}\n")
    print("GATE PASSES if LOGICAL << STRUCTURAL (e.g. logical<0.70, structural>0.85).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec_loco", help="MVTec-LOCO root")
    ap.add_argument("--backbone", choices=["dinov2", "wrn50"], default="dinov2")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    gate(ap.parse_args())
