"""
First relational method for few-shot LOGICAL anomaly detection (MVTec-LOCO).

Idea (from the gate result): patch-MAX scoring fails on logical anomalies because a
logical defect (missing/extra/misplaced item) changes the image's *composition*, not its
worst local patch. So score an image by HOW ITS MIX OF PARTS differs from normal.

Method — Compositional Histogram Distance (CHD), few-shot, training-free:
  1. Codebook: k-means over the K support images' patch features -> k "part" prototypes.
  2. Each image -> normalized histogram over prototypes = its composition signature.
  3. Reference = mean support histogram. Score = Hellinger distance to reference.
     (missing item -> fewer patches in that part's bin -> larger distance.)

Reports, per category and shot K, image-AUROC for LOGICAL and STRUCTURAL, for:
  - PCA-max   (baseline = what the gate showed failing)
  - CHD       (ours)
so you get a direct head-to-head in one run.

Usage:
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --img_size 448 --k 64 --draws 5
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --smoke
Report the table back — especially whether CHD's LOGICAL column clears ~0.55-0.60.
"""
import os, sys, argparse
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(HERE))
from cache_features import make_extractor, build_transform  # noqa
from src.models.subspace import direct_pca_subspace, subspace_residual  # noqa
from loco_gate import load_split, l2n, LOCO_CATS  # noqa

SHOTS = (1, 2, 4, 8)


def histogram(patches_2d, km):
    """patches_2d: [P, D] numpy -> normalized part histogram [k]."""
    labels = km.predict(patches_2d)
    h = np.bincount(labels, minlength=km.n_clusters).astype(np.float64)
    return h / (h.sum() + 1e-9)


def hellinger(a, b):
    return np.sqrt(((np.sqrt(a) - np.sqrt(b)) ** 2).sum()) / np.sqrt(2)


@torch.no_grad()
def pca_scores(test_feats, mu, U):
    return np.array([subspace_residual(l2n(test_feats[j]), mu, U).max().item()
                     for j in range(len(test_feats))])


def chd_scores(test_feats, km, ref_hist):
    out = []
    for j in range(len(test_feats)):
        h = histogram(l2n(test_feats[j]).cpu().numpy(), km)
        out.append(hellinger(h, ref_hist))
    return np.array(out)


def auroc(good, bad):
    if len(bad) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(good)), np.ones(len(bad))]
    return roc_auc_score(y, np.r_[good, bad])


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "| img_size:", args.img_size, "| k:", args.k)
    extract = make_extractor(args.backbone, device)
    tfm = build_transform(args.img_size)
    cats = LOCO_CATS[:1] if args.smoke else LOCO_CATS
    draws = 2 if args.smoke else args.draws
    rows = {}
    for c in cats:
        cdir = os.path.join(args.data, c)
        if not os.path.isdir(cdir):
            print("MISSING:", cdir); continue
        train = load_split(extract, tfm, cdir, os.path.join("train", "good"), device,
                           limit=50 if args.smoke else None)
        good = load_split(extract, tfm, cdir, os.path.join("test", "good"), device)
        logi = load_split(extract, tfm, cdir, os.path.join("test", "logical_anomalies"), device)
        stru = load_split(extract, tfm, cdir, os.path.join("test", "structural_anomalies"), device)
        print(f"{c}: train {len(train)} good {len(good)} logi {len(logi)} stru {len(stru)}")
        for K in SHOTS:
            acc = {"pca": [[], []], "chd": [[], []]}   # [logical, structural]
            for d in range(draws):
                g = torch.Generator().manual_seed(100 * K + d)
                idx = torch.randperm(len(train), generator=g)[:K]
                supp = l2n(train[idx].reshape(-1, train.shape[-1]))
                # baseline PCA
                mu, U = direct_pca_subspace(supp, rank=min(32, supp.shape[0] - 1))
                gp = pca_scores(good, mu, U)
                acc["pca"][0].append(auroc(gp, pca_scores(logi, mu, U)))
                acc["pca"][1].append(auroc(gp, pca_scores(stru, mu, U)))
                # ours: CHD
                sp = supp.cpu().numpy()
                km = KMeans(n_clusters=min(args.k, len(sp)), n_init=3,
                            random_state=d).fit(sp)
                ref = np.mean([histogram(l2n(train[i]).cpu().numpy(), km)
                               for i in idx.tolist()], axis=0)
                gc = chd_scores(good, km, ref)
                acc["chd"][0].append(auroc(gc, chd_scores(logi, km, ref)))
                acc["chd"][1].append(auroc(gc, chd_scores(stru, km, ref)))
            rows.setdefault(K, {})[c] = {m: (np.nanmean(v[0]), np.nanmean(v[1]))
                                         for m, v in acc.items()}

    print("\n==== LOCO few-shot: PCA-max vs CHD (image-AUROC) ====")
    print(f"{'K':>3} {'category':22} {'PCA_log':>8}{'CHD_log':>8}  {'PCA_str':>8}{'CHD_str':>8}")
    for K in SHOTS:
        if K not in rows:
            continue
        for c, m in rows[K].items():
            print(f"{K:>3} {c:22} {m['pca'][0]:>8.3f}{m['chd'][0]:>8.3f}  "
                  f"{m['pca'][1]:>8.3f}{m['chd'][1]:>8.3f}")
        pl = np.mean([m['pca'][0] for m in rows[K].values()])
        cl = np.mean([m['chd'][0] for m in rows[K].values()])
        ps = np.mean([m['pca'][1] for m in rows[K].values()])
        cs = np.mean([m['chd'][1] for m in rows[K].values()])
        print(f"{K:>3} {'MEAN':22} {pl:>8.3f}{cl:>8.3f}  {ps:>8.3f}{cs:>8.3f}\n")
    print("WIN if CHD_log >> PCA_log (and ideally > ~0.60). That = compositional scoring "
          "beats patch scoring on logical anomalies -> our contribution has legs.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec_loco")
    ap.add_argument("--backbone", choices=["dinov2", "wrn50"], default="dinov2")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    run(ap.parse_args())
