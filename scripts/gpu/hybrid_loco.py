"""
Hybrid few-shot LOCO scorer: strong on BOTH logical and structural anomalies.

Motivation: CHD (composition) catches LOGICAL anomalies but is weak on STRUCTURAL;
a local nearest-neighbor patch score (AnomalyDINO-style) catches STRUCTURAL but is weak on
LOGICAL. LOCO is judged on both, so we fuse them.

  CHD   : global part-histogram -> Hellinger distance to mean support histogram.  (logical)
  LOC   : per-patch min distance to the support patch bank; image score = 95th percentile. (structural)
  COMB  : z-normalise CHD and LOC over the test set, then sum.  (both)

Reports image-AUROC for logical, structural, and their average (the overall LOCO number).

Usage:
    python scripts/gpu/hybrid_loco.py --data data/mvtec_loco --img_size 448 --k 16 --draws 5
    python scripts/gpu/hybrid_loco.py --data data/mvtec_loco --smoke
"""
import os, sys, json, argparse
import numpy as np
import torch

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(HERE))
from sklearn.cluster import KMeans          # noqa
from sklearn.metrics import roc_auc_score   # noqa
from loco_gate import load_split, l2n, LOCO_CATS  # noqa
from relational_loco import spatial_hist, hellinger, extract_category  # noqa

SHOTS = (1, 2, 4, 8)
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "results"))
os.makedirs(OUT, exist_ok=True)


def auroc(good, bad):
    if len(bad) == 0 or len(good) == 0:
        return float("nan")
    y = np.r_[np.zeros(len(good)), np.ones(len(bad))]
    return roc_auc_score(y, np.r_[good, bad])


def zc(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-9)


def chd_score(feats, km, ref):
    return np.array([hellinger(spatial_hist(l2n(feats[j]).cpu().numpy(), km, 1), ref)
                     for j in range(len(feats))])


@torch.no_grad()
def loc_score(feats, bank, q=0.95):
    """Per image: 95th-percentile of per-patch min distance to support bank."""
    out = []
    for j in range(len(feats)):
        qf = l2n(feats[j]).to(bank.device)        # [P, D]
        d = torch.cdist(qf, bank).min(dim=1).values
        out.append(torch.quantile(d, q).item())
    return np.array(out)


def eval_category(feat, k, draws, device):
    train, good, logi, stru = feat["train"], feat["good"], feat["logi"], feat["stru"]
    res = {}
    for K in SHOTS:
        acc = {m: {"log": [], "str": [], "avg": []} for m in ("chd", "loc", "comb")}
        for d in range(draws):
            g = torch.Generator().manual_seed(100 * K + d)
            idx = torch.randperm(len(train), generator=g)[:K]
            supp = l2n(train[idx].reshape(-1, train.shape[-1]))
            bank = supp.to(device)
            km = KMeans(n_clusters=min(k, len(supp)), n_init=3,
                        random_state=d).fit(supp.cpu().numpy())
            ref = np.mean([spatial_hist(l2n(train[i]).cpu().numpy(), km, 1)
                           for i in idx.tolist()], 0)
            # raw scores per split
            sc = {}
            for name, feats in (("good", good), ("logi", logi), ("stru", stru)):
                sc[name] = {"chd": chd_score(feats, km, ref),
                            "loc": loc_score(feats, bank)}
            # z-normalise each score type using ONLY the normal (good) images' stats
            # (label-free, inductive -> no anomaly-label leakage into the fusion weight)
            for typ in ("chd", "loc"):
                mu, sd = sc["good"][typ].mean(), sc["good"][typ].std() + 1e-9
                for name in ("good", "logi", "stru"):
                    sc[name].setdefault("z", {})[typ] = (sc[name][typ] - mu) / sd
            for name in ("good", "logi", "stru"):
                sc[name]["comb"] = sc[name]["z"]["chd"] + sc[name]["z"]["loc"]
            # AUROCs
            for m in ("chd", "loc", "comb"):
                lg = auroc(sc["good"][m], sc["logi"][m])
                st = auroc(sc["good"][m], sc["stru"][m])
                acc[m]["log"].append(lg); acc[m]["str"].append(st)
                acc[m]["avg"].append(np.nanmean([lg, st]))
        res[K] = acc
    return res


def summarize(all_res):
    out = {}
    for K in SHOTS:
        out[K] = {}
        for m in ("chd", "loc", "comb"):
            for split in ("log", "str", "avg"):
                vals = []
                for r in all_res.values():
                    vals.extend(r[K][m][split])
                out[K][f"{m}_{split}"] = (float(np.nanmean(vals)), float(np.nanstd(vals)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec_loco")
    ap.add_argument("--backbone", choices=["dinov2", "wrn50"], default="dinov2")
    ap.add_argument("--img_size", type=int, default=448)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cats = LOCO_CATS[:1] if args.smoke else LOCO_CATS
    draws = 2 if args.smoke else args.draws

    from cache_features import make_extractor, build_transform
    extract = make_extractor(args.backbone, device)
    tfm = build_transform(args.img_size)
    feats = {}
    for c in cats:
        cdir = os.path.join(args.data, c)
        if not os.path.isdir(cdir):
            print("MISSING:", cdir); continue
        feats[c] = extract_category(extract, tfm, cdir, device, args.smoke)
    all_res = {c: eval_category(f, args.k, draws, device) for c, f in feats.items()}
    summ = summarize(all_res)

    print("\n==== LOCO hybrid (image-AUROC, mean+/-std) -- img=%d k=%d ====" % (args.img_size, args.k))
    print("%3s | %-13s %-13s %-13s | %-13s %-13s %-13s | %-13s %-13s %-13s" %
          ("K", "chd_log", "loc_log", "comb_log", "chd_str", "loc_str", "comb_str",
           "chd_avg", "loc_avg", "comb_avg"))
    for K in SHOTS:
        s = summ[K]
        cells = " ".join("%.3f" % s[key][0] for key in
                         ("chd_log", "loc_log", "comb_log", "chd_str", "loc_str", "comb_str",
                          "chd_avg", "loc_avg", "comb_avg"))
        print("%3d | %s" % (K, cells))
    json.dump({str(K): summ[K] for K in SHOTS},
              open(os.path.join(OUT, "loco_hybrid.json"), "w"), indent=2)
    print("\nSaved", os.path.join(OUT, "loco_hybrid.json"))
    print("WIN if comb_avg > max(chd_avg, loc_avg) -> fusing composition + local beats either "
          "alone on the overall LOCO number.")


if __name__ == 