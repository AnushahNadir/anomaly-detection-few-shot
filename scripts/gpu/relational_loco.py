"""
Compositional Histogram Distance (CHD) for few-shot LOGICAL anomaly detection (MVTec-LOCO),
with mean +/- std and a k / img_size robustness sweep.

Method (few-shot, training-free):
  1. Codebook: k-means over the K support images' patch features -> k "part" prototypes.
  2. Each image -> normalized histogram over prototypes = composition signature.
  3. Reference = mean support histogram. Score = Hellinger distance to reference.
Baseline PCA = per-task PCA + max-patch residual (the method the gate showed failing).

Usage:
    # single config, with std:
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --img_size 448 --k 64 --draws 5
    # robustness sweep (k x img_size), saves results/loco_sweep.json:
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --sweep --draws 3
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --smoke
"""
import os, sys, json, argparse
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
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
os.makedirs(OUT, exist_ok=True)


def histogram(patches_np, km):
    h = np.bincount(km.predict(patches_np), minlength=km.n_clusters).astype(np.float64)
    return h / (h.sum() + 1e-9)


def hellinger(a, b):
    return np.sqrt(((np.sqrt(a) - np.sqrt(b)) ** 2).sum()) / np.sqrt(2)


def auroc(good, bad):
    if len(bad) == 0 or len(good) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(good)), np.ones(len(bad))]
    return roc_auc_score(y, np.r_[good, bad])


@torch.no_grad()
def pca_scores(feats, mu, U):
    return np.array([subspace_residual(l2n(feats[j]), mu, U).max().item()
                     for j in range(len(feats))])


def chd_scores(feats, km, ref):
    return np.array([hellinger(histogram(l2n(feats[j]).cpu().numpy(), km), ref)
                     for j in range(len(feats))])


def extract_category(extract, tfm, cdir, device, smoke):
    lim = 50 if smoke else None
    return {
        "train": load_split(extract, tfm, cdir, os.path.join("train", "good"), device, limit=lim),
        "good": load_split(extract, tfm, cdir, os.path.join("test", "good"), device),
        "logi": load_split(extract, tfm, cdir, os.path.join("test", "logical_anomalies"), device),
        "stru": load_split(extract, tfm, cdir, os.path.join("test", "structural_anomalies"), device),
    }


def eval_category(feat, k, draws):
    """Return per-K dict of per-draw AUROC lists for pca/chd x logical/structural."""
    train, good, logi, stru = feat["train"], feat["good"], feat["logi"], feat["stru"]
    res = {}
    for K in SHOTS:
        acc = {"pca_log": [], "chd_log": [], "pca_str": [], "chd_str": []}
        for d in range(draws):
            g = torch.Generator().manual_seed(100 * K + d)
            idx = torch.randperm(len(train), generator=g)[:K]
            supp = l2n(train[idx].reshape(-1, train.shape[-1]))
            mu, U = direct_pca_subspace(supp, rank=min(32, supp.shape[0] - 1))
            gp = pca_scores(good, mu, U)
            acc["pca_log"].append(auroc(gp, pca_scores(logi, mu, U)))
            acc["pca_str"].append(auroc(gp, pca_scores(stru, mu, U)))
            sp = supp.cpu().numpy()
            km = KMeans(n_clusters=min(k, len(sp)), n_init=3, random_state=d).fit(sp)
            ref = np.mean([histogram(l2n(train[i]).cpu().numpy(), km) for i in idx.tolist()], 0)
            gc = chd_scores(good, km, ref)
            acc["chd_log"].append(auroc(gc, chd_scores(logi, km, ref)))
            acc["chd_str"].append(auroc(gc, chd_scores(stru, km, ref)))
        res[K] = acc
    return res


def summarize(all_res):
    """all_res: {cat: per-K acc}. Aggregate mean/std over (cat,draw) per K."""
    out = {}
    for K in SHOTS:
        agg = {m: [] for m in ("pca_log", "chd_log", "pca_str", "chd_str")}
        for cat, r in all_res.items():
            for m in agg:
                agg[m].extend(r[K][m])
        out[K] = {m: (float(np.nanmean(v)), float(np.nanstd(v))) for m, v in agg.items()}
    return out


def print_summary(summ, tag=""):
    print(f"\n==== CHD vs PCA on LOCO {tag} (image-AUROC, mean+/-std over cat x draw) ====")
    print(f"{'K':>3}  {'PCA logical':>14} {'CHD logical':>14}   {'PCA struct':>14} {'CHD struct':>14}")
    for K in SHOTS:
        s = summ[K]
        f = lambda t: f"{t[0]:.3f}+/-{t[1]:.3f}"
        print(f"{K:>3}  {f(s['pca_log']):>14} {f(s['chd_log']):>14}   "
              f"{f(s['pca_str']):>14} {f(s['chd_str']):>14}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec_loco")
    ap.add_argument("--backbone", choices=["dinov2", "wrn50"], default="dinov2")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--k", type=int, default=64)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cats = LOCO_CATS[:1] if args.smoke else LOCO_CATS
    draws = 2 if args.smoke else args.draws
    img_sizes = [224, 448] if args.sweep else [args.img_size]
    ks = [16, 32, 64, 128] if args.sweep else [args.k]

    sweep_out = {}
    for img_size in img_sizes:
        print(f"\n### extracting features at img_size={img_size} ...")
        extract = make_extractor(args.backbone, device)
        tfm = build_transform(img_size)
        feats = {}
        for c in cats:
            cdir = os.path.join(args.data, c)
            if not os.path.isdir(cdir):
                print("MISSING:", cdir); continue
            feats[c] = extract_category(extract, tfm, cdir, device, args.smoke)
        for k in ks:
            all_res = {c: eval_category(f, k, draws) for c, f in feats.items()}
            summ = summarize(all_res)
            print_summary(summ, tag=f"[img={img_size}, k={k}]")
            sweep_out[f"img{img_size}_k{k}"] = {str(K): summ[K] for K in SHOTS}

    path = os.path.join(OUT, "loco_sweep.json" if args.sweep else "loco_chd_single.json")
    json.dump(sweep_out, open(path, "w"), indent=2)
    print("\nSaved", path)
    if args.sweep:
        print("\nRobustness: CHD_logical at K=8 across configs ->")
        for cfg, r in sweep_out.items():
            print(f"  {cfg:16} CHD_log={r['8']['chd_log'][0]:.3f}  PCA_log={r['8']['pca_log'][0]:.3f}")


if __name__ == "__main__":
    main()
