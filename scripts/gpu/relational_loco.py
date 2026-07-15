"""
Compositional Histogram Distance (CHD) for few-shot LOGICAL anomaly detection (MVTec-LOCO).
Reports mean +/- std, a k / img_size sweep, and an optional SPATIAL-PYRAMID variant.

  CHD  : k-means codebook over support patches -> per-image part-histogram -> Hellinger.
  SCHD : spatial-pyramid CHD -- G x G grid of histograms (catches misplacement). --spatial G.
  PCA  : per-task PCA + max-patch residual baseline (the method the gate showed failing).

Usage:
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --img_size 448 --k 16 --draws 5
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --img_size 448 --k 16 --spatial 3
    python scripts/gpu/relational_loco.py --data data/mvtec_loco --sweep --draws 3
"""
import os, sys, json, argparse, math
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


def spatial_hist(patches_np, km, G):
    """patches_np [P,D] over side x side grid -> [G*G*k] (G=1 -> global histogram)."""
    P = patches_np.shape[0]
    side = int(round(math.sqrt(P)))
    labels = km.predict(patches_np).reshape(side, side)
    hs = []
    for rb in np.array_split(np.arange(side), G):
        for cb in np.array_split(np.arange(side), G):
            block = labels[np.ix_(rb, cb)].ravel()
            h = np.bincount(block, minlength=km.n_clusters).astype(np.float64)
            hs.append(h / (h.sum() + 1e-9))
    return np.concatenate(hs)


def hellinger(a, b):
    return np.sqrt(((np.sqrt(a) - np.sqrt(b)) ** 2).sum())


def auroc(good, bad):
    if len(bad) == 0 or len(good) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(good)), np.ones(len(bad))]
    return roc_auc_score(y, np.r_[good, bad])


@torch.no_grad()
def pca_scores(feats, mu, U):
    return np.array([subspace_residual(l2n(feats[j]), mu, U).max().item()
                     for j in range(len(feats))])


def hist_scores(feats, km, ref, G):
    return np.array([hellinger(spatial_hist(l2n(feats[j]).cpu().numpy(), km, G), ref)
                     for j in range(len(feats))])


def extract_category(extract, tfm, cdir, device, smoke):
    lim = 50 if smoke else None
    return {
        "train": load_split(extract, tfm, cdir, os.path.join("train", "good"), device, limit=lim),
        "good": load_split(extract, tfm, cdir, os.path.join("test", "good"), device),
        "logi": load_split(extract, tfm, cdir, os.path.join("test", "logical_anomalies"), device),
        "stru": load_split(extract, tfm, cdir, os.path.join("test", "structural_anomalies"), device),
    }


def eval_category(feat, k, draws, G):
    train, good, logi, stru = feat["train"], feat["good"], feat["logi"], feat["stru"]
    metrics = ["pca_log", "chd_log", "pca_str", "chd_str"]
    if G > 1:
        metrics += ["schd_log", "schd_str"]
    res = {}
    for K in SHOTS:
        acc = {m: [] for m in metrics}
        for d in range(draws):
            g = torch.Generator().manual_seed(100 * K + d)
            idx = torch.randperm(len(train), generator=g)[:K]
            supp = l2n(train[idx].reshape(-1, train.shape[-1]))
            mu, U = direct_pca_subspace(supp, rank=min(32, supp.shape[0] - 1))
            gp = pca_scores(good, mu, U)
            acc["pca_log"].append(auroc(gp, pca_scores(logi, mu, U)))
            acc["pca_str"].append(auroc(gp, pca_scores(stru, mu, U)))
            km = KMeans(n_clusters=min(k, len(supp)), n_init=3,
                        random_state=d).fit(supp.cpu().numpy())
            ref1 = np.mean([spatial_hist(l2n(train[i]).cpu().numpy(), km, 1)
                            for i in idx.tolist()], 0)
            gc = hist_scores(good, km, ref1, 1)
            acc["chd_log"].append(auroc(gc, hist_scores(logi, km, ref1, 1)))
            acc["chd_str"].append(auroc(gc, hist_scores(stru, km, ref1, 1)))
            if G > 1:
                refG = np.mean([spatial_hist(l2n(train[i]).cpu().numpy(), km, G)
                                for i in idx.tolist()], 0)
                gs = hist_scores(good, km, refG, G)
                acc["schd_log"].append(auroc(gs, hist_scores(logi, km, refG, G)))
                acc["schd_str"].append(auroc(gs, hist_scores(stru, km, refG, G)))
        res[K] = acc
    return res


def summarize(all_res, metrics):
    out = {}
    for K in SHOTS:
        agg = {m: [] for m in metrics}
        for r in all_res.values():
            for m in metrics:
                agg[m].extend(r[K][m])
        out[K] = {m: (float(np.nanmean(v)), float(np.nanstd(v))) for m, v in agg.items()}
    return out


def print_summary(summ, metrics, tag=""):
    print("\n==== LOCO %s (image-AUROC, mean+/-std over cat x draw) ====" % tag)
    print("%3s  %s" % ("K", "  ".join("%16s" % m for m in metrics)))
    for K in SHOTS:
        s = summ[K]
        cells = "  ".join(("%.3f+/-%.3f" % (s[m][0], s[m][1])).rjust(16) for m in metrics)
        print("%3d  %s" % (K, cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec_loco")
    ap.add_argument("--backbone", choices=["dinov2", "wrn50"], default="dinov2")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--spatial", type=int, default=1, help="G for GxG spatial pyramid (>=2)")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cats = LOCO_CATS[:1] if args.smoke else LOCO_CATS
    draws = 2 if args.smoke else args.draws
    G = args.spatial
    metrics = ["pca_log", "chd_log", "pca_str", "chd_str"] + (["schd_log", "schd_str"] if G > 1 else [])
    img_sizes = [224, 448] if args.sweep else [args.img_size]
    ks = [16, 32, 64, 128] if args.sweep else [args.k]

    sweep_out = {}
    for img_size in img_sizes:
        print("\n### extracting features at img_size=%d ..." % img_size)
        extract = make_extractor(args.backbone, device)
        tfm = build_transform(img_size)
        feats = {}
        for c in cats:
            cdir = os.path.join(args.data, c)
            if not os.path.isdir(cdir):
                print("MISSING:", cdir); continue
            feats[c] = extract_category(extract, tfm, cdir, device, args.smoke)
        for k in ks:
            all_res = {c: eval_category(f, k, draws, G) for c, f in feats.items()}
            summ = summarize(all_res, metrics)
            print_summary(summ, metrics, tag="[img=%d, k=%d, G=%d]" % (img_size, k, G))
            sweep_out["img%d_k%d_G%d" % (img_size, k, G)] = {str(K): summ[K] for K in SHOTS}

    name = "loco_sweep.json" if args.sweep else ("loco_spatial.json" if G > 1 else "loco_chd_single.json")
    json.dump(sweep_out, open(os.path.join(OUT, name), "w"), indent=2)
    print("\nSaved", os.path.join(OUT, name))
    print("\nK=8 across configs:")
    for cfg, r in sweep_out.items():
        r8 = r["8"]
        extra = "  S-CHD=%.3f" % r8["schd_log"][0] if G > 1 else ""
        print("  %-20s CHD=%.3f  PCA=%.3f%s" % (cfg, r8["chd_log"][0], r8["pca_log"][0], extra))


if __name__ == "__main__":
    main()
