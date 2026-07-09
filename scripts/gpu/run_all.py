"""
STEP 2 (GPU): meta-train the amortized subspace predictor (Version B) and evaluate
it against per-task PCA (Version A) on held-out MVTec categories (leave-one-category-out).

Reads the feature cache from cache_features.py. Writes one JSON per target category
to --out. Both A and B use the IDENTICAL residual scorer and rank -> fair comparison.

Usage:
    # smoke test first (1 category, few steps ~1 min):
    python scripts/gpu/run_all.py --cache feature_cache --out results_gpu --smoke
    # full run, split across machines by category:
    python scripts/gpu/run_all.py --cache feature_cache --out results_gpu \
        --categories bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut
    # (run the remaining 7 on the other machine, then aggregate.py merges them)
"""
import os, sys, json, argparse, random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.models.subspace import (TaskEncoder, SubspacePredictor, subspace_residual,
                                 direct_pca_subspace)

SHOTS = (1, 2, 4, 8)


def l2n(x):
    return x / (x.norm(dim=-1, keepdim=True) + 1e-6)


def load_cache(cache_dir):
    cats = {}
    for f in sorted(os.listdir(cache_dir)):
        if f.endswith(".pt"):
            cats[f[:-3]] = torch.load(os.path.join(cache_dir, f), map_location="cpu", weights_only=False)
    return cats


def img_patches(feats, idx):
    """feats: [N,P,768] -> patches of selected images [len(idx)*P, 768], L2-normed."""
    return l2n(feats[idx].reshape(-1, feats.shape[-1]).float())


def meta_train(cats, target, device, steps=2000, r=32, z_dim=256,
               margin=0.5, lam=1.0, lr=1e-4, seed=0):
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    train_cats = [c for c in cats if c != target]
    D = cats[target]["train_feats"].shape[-1]
    enc = TaskEncoder(feat_dim=D, z_dim=z_dim).to(device)
    sub = SubspacePredictor(z_dim=z_dim, feat_dim=D, rank=r).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(sub.parameters()), lr=lr)
    for step in range(steps):
        t = random.choice(train_cats)
        ft = cats[t]["train_feats"]
        n = ft.shape[0]
        K = random.choice(SHOTS)
        if n < K + 2:
            continue
        perm = torch.randperm(n)
        supp = img_patches(ft, perm[:K]).to(device)
        pos = img_patches(ft, perm[K:K + 2]).to(device)
        t2 = random.choice([c for c in train_cats if c != t])
        ft2 = cats[t2]["train_feats"]
        neg = img_patches(ft2, torch.randperm(ft2.shape[0])[:2]).to(device)

        z = enc(supp)
        mu, U = sub(z)
        pos_r = subspace_residual(pos, mu, U).mean()
        neg_r = subspace_residual(neg, mu, U)
        loss = pos_r + lam * torch.relu(margin - neg_r).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); sub.eval()
    return enc, sub


@torch.no_grad()
def score_image(query_feats, mu, U, patch_hw):
    """query_feats: [P,768] -> (image_score, patch_score_map[ph,pw])."""
    r = subspace_residual(l2n(query_feats.float()), mu, U)
    return r.max().item(), r.reshape(*patch_hw).cpu().numpy()


@torch.no_grad()
def evaluate(cats, target, enc, sub, device, r=32, n_draws=10, seed=0):
    d = cats[target]
    train_pool = d["train_feats"]
    test = d["test_feats"]; ph, pw = d["patch_hw"]
    img_lab = d["test_img_label"].numpy()
    pix_lab = d["test_pix_label"].numpy().reshape(len(test), -1) if len(d["test_pix_label"]) else None
    out = {}
    for K in SHOTS:
        A_img, B_img, A_pix, B_pix = [], [], [], []
        for draw in range(n_draws):
            g = torch.Generator().manual_seed(1000 * seed + 7 * K + draw)
            idx = torch.randperm(train_pool.shape[0], generator=g)[:K]
            supp = img_patches(train_pool, idx).to(device)
            # A: per-task PCA
            muA, UA = direct_pca_subspace(supp, rank=r)
            # B: amortized predictor
            z = enc(supp); muB, UB = sub(z)
            for name, (mu, U, imgs, pixs) in {
                "A": (muA, UA, A_img, A_pix), "B": (muB, UB, B_img, B_pix)}.items():
                iscore, pmaps = [], []
                for j in range(len(test)):
                    s, pm = score_image(test[j].to(device), mu, U, (ph, pw))
                    iscore.append(s); pmaps.append(pm.ravel())
                imgs.append(roc_auc_score(img_lab, iscore))
                if pix_lab is not None and pix_lab.max() > 0:
                    pixs.append(roc_auc_score(pix_lab.ravel(),
                                              np.concatenate(pmaps)))
        out[K] = {
            "A_img_auroc": float(np.mean(A_img)), "A_img_std": float(np.std(A_img)),
            "B_img_auroc": float(np.mean(B_img)), "B_img_std": float(np.std(B_img)),
            "A_pix_auroc": float(np.mean(A_pix)) if A_pix else None,
            "B_pix_auroc": float(np.mean(B_pix)) if B_pix else None,
            "delta_img": float(np.mean(B_img) - np.mean(A_img)),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="feature_cache")
    ap.add_argument("--out", default="results_gpu")
    ap.add_argument("--categories", default="", help="comma list; default = all")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    os.makedirs(args.out, exist_ok=True)
    cats = load_cache(args.cache)
    targets = args.categories.split(",") if args.categories else list(cats.keys())
    if args.smoke:
        targets = targets[:1]; args.steps = 100; args.draws = 2
    for target in targets:
        target = target.strip()
        if target not in cats:
            print("skip (not in cache):", target); continue
        print(f"=== target={target} (meta-train on {len(cats)-1} cats, "
              f"{args.steps} steps) ===")
        enc, sub = meta_train(cats, target, device, steps=args.steps, r=args.rank)
        res = evaluate(cats, target, enc, sub, device, r=args.rank, n_draws=args.draws)
        json.dump({"target": target, "rank": args.rank, "steps": args.steps,
                   "per_K": res}, open(os.path.join(args.out, f"{target}.json"), "w"),
                  indent=2)
        for K, v in res.items():
            print(f"  K={K}: A_img={v['A_img_auroc']:.3f}  B_img={v['B_img_auroc']:.3f}"
                  f"  Δ={v['delta_img']:+.3f}")
    print("Done ->", args.out)


if __name__ == "__main__":
    main()
