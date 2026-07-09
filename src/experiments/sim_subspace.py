"""
Controlled simulation: does an AMORTIZED (meta-learned) subspace estimator beat
per-task PCA in the low-shot regime? (Runs in pure numpy — no torch/GPU needed.)

WHY A SIMULATION. The real MVTec numbers require deep DINOv2 features, which need
a GPU (see scripts/run_all.py). This script instead isolates the *mechanism* the
paper claims, in a feature space we control, so the effect can be measured exactly
and cheaply. It is labelled as a controlled study in the paper, NOT as MVTec.

THE CLAIM. Normal patch features live near a low-dimensional subspace (mu, U).
SubspaceAD estimates (mu, U) by per-task PCA on K support samples (Version A).
When K is tiny (1-2), that PCA is noisy -> the subspace wobbles -> errors. If many
categories SHARE structure (true for backbone features), a prior learned across
categories can stabilise the few-shot estimate (Version B, amortized / meta-learned).

VERSION A (baseline, training-free):  per-task PCA.
VERSION B (ours, amortized):          empirical-Bayes subspace = regularise the
    per-task covariance toward a meta-learned prior (mu0, U0), with strength
    (a, beta) meta-learned on held-out meta-train categories. Same scorer as A.

Honesty guardrails:
  * Both A and B use the identical residual scorer and identical rank r.
  * (a, beta) are chosen on META-TRAIN categories only; test categories are unseen.
  * If B ~= A we report exactly that. The world's "shared-structure" strength is a
    parameter (share) we sweep, so the reader sees WHEN amortization helps.

Outputs: results JSON + figures under outputs/sim_subspace/.
"""
from __future__ import annotations
import os, json, numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "outputs", "sim_subspace")
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)


# ----------------------------- metrics (numpy only) -----------------------------
def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUROC. labels: 1 = anomaly (positive), 0 = normal."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    # average ranks for ties
    s_sorted = scores[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    sum_pos = ranks[labels == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def principal_angle(U_est: np.ndarray, U_true: np.ndarray) -> float:
    """Mean principal angle (deg) between two subspaces (lower = better estimate)."""
    Qe, _ = np.linalg.qr(U_est)
    Qt, _ = np.linalg.qr(U_true)
    s = np.linalg.svd(Qe.T @ Qt, compute_uv=False)
    s = np.clip(s, -1, 1)
    return float(np.degrees(np.arccos(s)).mean())


def wilcoxon_signed_rank(diff: np.ndarray):
    """Paired Wilcoxon signed-rank (normal approximation). Returns (W, z, p)."""
    d = diff[diff != 0]
    n = len(d)
    if n == 0:
        return 0.0, 0.0, 1.0
    r = np.argsort(np.argsort(np.abs(d))) + 1.0
    W = r[d > 0].sum()
    mean_W = n * (n + 1) / 4.0
    var_W = n * (n + 1) * (2 * n + 1) / 24.0
    z = (W - mean_W) / np.sqrt(var_W)
    # two-sided p via erf
    from math import erf, sqrt
    p = 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))
    return float(W), float(z), float(p)


# ----------------------------- synthetic world -----------------------------
def make_world(rng, D=64, r_true=4, n_train=12, n_test=4, share=0.85):
    """Each category = (mu_c, U_c). Categories SHARE a global basis with strength
    `share`; the rest is category-specific. `share`->1: strong shared prior."""
    U_shared, _ = np.linalg.qr(rng.standard_normal((D, r_true)))
    mu_global = rng.standard_normal(D) * 0.5

    def make_cat():
        pert, _ = np.linalg.qr(rng.standard_normal((D, r_true)))
        U = share * U_shared + (1 - share) * pert
        U, _ = np.linalg.qr(U)
        mu = mu_global + (1 - share) * rng.standard_normal(D) * 0.5
        return {"mu": mu, "U": U}

    return {"train": [make_cat() for _ in range(n_train)],
            "test": [make_cat() for _ in range(n_test)],
            "D": D, "r_true": r_true}


def sample_normal(rng, cat, n, coeff_std=1.0, noise=0.12):
    D, U, mu = cat["U"].shape[0], cat["U"], cat["mu"]
    r = U.shape[1]
    coeff = rng.standard_normal((n, r)) * coeff_std
    return mu + coeff @ U.T + rng.standard_normal((n, D)) * noise


def sample_anomaly(rng, cat, n, mag=0.85, noise=0.12):
    """Anomalies = normal + a mostly-OFF-subspace bump. `mag` is small so the task
    is genuinely hard (subtle defects), keeping AUROC realistic (<1.0)."""
    D, U, mu = cat["U"].shape[0], cat["U"], cat["mu"]
    base = sample_normal(rng, cat, n, noise=noise)
    P = U @ U.T
    v = rng.standard_normal((n, D))
    v_off = v - v @ P.T                      # off-subspace part
    v_off /= (np.linalg.norm(v_off, axis=1, keepdims=True) + 1e-9)
    # small in-subspace leak makes some anomalies harder to separate
    v_in = (v @ P.T)
    v_in /= (np.linalg.norm(v_in, axis=1, keepdims=True) + 1e-9)
    v = 0.9 * v_off + 0.1 * v_in
    mags = mag * (0.6 + 0.8 * rng.random((n, 1)))  # varied severity
    return base + mags * v


# ----------------------------- estimators -----------------------------
def fit_prior(rng, world, r):
    """Meta-learned prior: pooled mean + top-r PCA over ALL meta-train normals."""
    X = np.concatenate([sample_normal(rng, c, 200) for c in world["train"]], 0)
    mu0 = X.mean(0)
    Xc = X - mu0
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    U0 = Vt[:r].T
    return mu0, U0


def est_A_pca(S, r):
    """Version A: per-task PCA."""
    mu = S.mean(0)
    Xc = S - mu
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(r, Vt.shape[0])
    U = Vt[:k].T
    if U.shape[1] < r:                       # pad if K < r (the low-shot pathology)
        U = np.pad(U, ((0, 0), (0, r - U.shape[1])))
    return mu, U


def est_B_amortized(S, r, mu0, U0, a, beta):
    """Version B: empirical-Bayes subspace regularised toward the meta prior."""
    mu = (1 - a) * S.mean(0) + a * mu0
    Xc = S - mu
    Cov = Xc.T @ Xc + beta * (U0 @ U0.T)     # data cov + prior toward U0
    w, V = np.linalg.eigh(Cov)
    U = V[:, ::-1][:, :r]                    # top-r eigenvectors
    return mu, U


def residual_scores(Q, mu, U):
    Xc = Q - mu
    proj = (Xc @ U) @ U.T
    return ((Xc - proj) ** 2).sum(1)


# ----------------------------- meta-fit (a, beta) -----------------------------
def meta_fit(rng, world, r, K):
    """Choose (a, beta) on meta-train categories only (never touches test cats)."""
    mu0, U0 = fit_prior(rng, world, r)
    best, best_auc = (0.3, 1.0), -1
    for a in [0.0, 0.2, 0.4, 0.6]:
        for beta in [0.0, 0.5, 2.0, 8.0, 32.0]:
            aucs = []
            for c in world["train"]:
                for _ in range(5):
                    S = sample_normal(rng, c, K)
                    Qn = sample_normal(rng, c, 40)
                    Qa = sample_anomaly(rng, c, 40)
                    mu, U = est_B_amortized(S, r, mu0, U0, a, beta)
                    sc = np.concatenate([residual_scores(Qn, mu, U),
                                         residual_scores(Qa, mu, U)])
                    lab = np.concatenate([np.zeros(40), np.ones(40)])
                    aucs.append(auroc(sc, lab))
            m = np.nanmean(aucs)
            if m > best_auc:
                best_auc, best = m, (a, beta)
    return mu0, U0, best


# ----------------------------- main experiment -----------------------------
def run(Ks=(1, 2, 4, 8), seeds=range(10), share=0.85, r=8, D=64):
    results = {"share": share, "r": r, "D": D, "per_K": {}}
    for K in Ks:
        rowsA, rowsB, angA, angB = [], [], [], []
        for seed in seeds:
            rng = np.random.default_rng(1000 + seed)
            world = make_world(rng, D=D, n_train=12, n_test=4, share=share)
            mu0, U0, (a, beta) = meta_fit(rng, world, r, K)
            for c in world["test"]:
                S = sample_normal(rng, c, K)
                Qn = sample_normal(rng, c, 100)
                Qa = sample_anomaly(rng, c, 100)
                lab = np.concatenate([np.zeros(100), np.ones(100)])
                # A
                muA, UA = est_A_pca(S, r)
                scA = np.concatenate([residual_scores(Qn, muA, UA),
                                      residual_scores(Qa, muA, UA)])
                rowsA.append(auroc(scA, lab)); angA.append(principal_angle(UA, c["U"]))
                # B
                muB, UB = est_B_amortized(S, r, mu0, U0, a, beta)
                scB = np.concatenate([residual_scores(Qn, muB, UB),
                                      residual_scores(Qa, muB, UB)])
                rowsB.append(auroc(scB, lab)); angB.append(principal_angle(UB, c["U"]))
        rowsA, rowsB = np.array(rowsA), np.array(rowsB)
        W, z, p = wilcoxon_signed_rank(rowsB - rowsA)
        results["per_K"][K] = {
            "A_auroc_mean": float(rowsA.mean()), "A_auroc_std": float(rowsA.std()),
            "B_auroc_mean": float(rowsB.mean()), "B_auroc_std": float(rowsB.std()),
            "delta": float(rowsB.mean() - rowsA.mean()),
            "wilcoxon_z": z, "wilcoxon_p": p,
            "A_angle_deg": float(np.mean(angA)), "B_angle_deg": float(np.mean(angB)),
            "meta_a": a, "meta_beta": beta, "n_pairs": len(rowsA),
        }
    return results


def z_collapse_diagnostic(share_levels=(0.0, 0.5, 0.85, 0.99), r=8, D=64):
    """Analogue of the z-collapse check: how much does the estimated subspace vary
    across categories? (If it were constant regardless of task, amortization is
    pointless.) We report the spread of predicted centers across test categories."""
    out = {}
    for share in share_levels:
        rng = np.random.default_rng(7)
        world = make_world(rng, D=D, n_train=12, n_test=8, share=share)
        mu0, U0, (a, beta) = meta_fit(rng, world, r, K=2)
        centers = []
        for c in world["test"]:
            S = sample_normal(rng, c, 2)
            muB, _ = est_B_amortized(S, r, mu0, U0, a, beta)
            centers.append(muB)
        centers = np.array(centers)
        out[share] = float(centers.std(0).mean())
    return out


if __name__ == "__main__":
    print("Running amortized-subspace simulation (numpy, CPU)...")
    main = run(share=0.85)
    main["z_spread_vs_share"] = z_collapse_diagnostic()
    # also a low-share control: when categories DON'T share structure, B should ~= A
    ctrl = run(share=0.2, seeds=range(6))
    main["low_share_control"] = ctrl["per_K"]
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(main, f, indent=2)
    print("Saved", os.path.join(OUT, "results.json"))
    for K, v in main["per_K"].items():
        print(f"K={K}: A={v['A_auroc_mean']:.3f}  B={v['B_auroc_mean']:.3f}  "
              f"delta={v['delta']:+.3f}  p={v['wilcoxon_p']:.1e}  "
              f"angle A={v['A_angle_deg']:.1f} B={v['B_angle_deg']:.1f}")
