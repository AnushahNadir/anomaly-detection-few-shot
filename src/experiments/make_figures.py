"""Generate paper/deck figures from the simulation results (matplotlib, CPU)."""
import os, json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "outputs", "sim_subspace"))
res = json.load(open(os.path.join(OUT, "results.json")))
Ks = sorted(int(k) for k in res["per_K"])
A = [res["per_K"][str(k)]["A_auroc_mean"] for k in Ks]
As = [res["per_K"][str(k)]["A_auroc_std"] for k in Ks]
B = [res["per_K"][str(k)]["B_auroc_mean"] for k in Ks]
Bs = [res["per_K"][str(k)]["B_auroc_std"] for k in Ks]
angA = [res["per_K"][str(k)]["A_angle_deg"] for k in Ks]
angB = [res["per_K"][str(k)]["B_angle_deg"] for k in Ks]

BLUE, ORANGE = "#0f4c81", "#e07a1f"
plt.rcParams.update({"font.size": 12, "axes.grid": True, "grid.alpha": 0.3})

# Fig 1: AUROC vs K
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.errorbar(Ks, A, yerr=As, marker="o", color=ORANGE, capsize=3,
            label="A: per-task PCA (SubspaceAD-style)")
ax.errorbar(Ks, B, yerr=Bs, marker="s", color=BLUE, capsize=3,
            label="B: amortized (ours)")
ax.set_xscale("log", base=2); ax.set_xticks(Ks); ax.set_xticklabels(Ks)
ax.set_xlabel("support shots K"); ax.set_ylabel("image AUROC")
ax.set_title("Low-shot advantage of amortized subspace")
ax.legend(fontsize=9, loc="lower right"); ax.set_ylim(0.5, 1.0)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_auroc_vs_K.png"), dpi=160)

# Fig 2: subspace angle error vs K
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.plot(Ks, angA, marker="o", color=ORANGE, label="A: per-task PCA")
ax.plot(Ks, angB, marker="s", color=BLUE, label="B: amortized (ours)")
ax.set_xscale("log", base=2); ax.set_xticks(Ks); ax.set_xticklabels(Ks)
ax.set_xlabel("support shots K"); ax.set_ylabel("subspace error (deg)")
ax.set_title("Estimated vs true normal subspace")
ax.legend(fontsize=9); fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_angle_vs_K.png"), dpi=160)

# Fig 3: shared-structure control (delta at K=2, high vs low share)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
hi = res["per_K"]["2"]["delta"]
lo = res["low_share_control"]["2"]["delta"]
ax.bar(["shared\nstructure\n(share=0.85)", "no shared\nstructure\n(share=0.2)"],
       [hi, lo], color=[BLUE, "#999999"])
ax.set_ylabel("AUROC gain  B − A  (K=2)")
ax.set_title("Amortization helps only when structure is shared")
for i, v in enumerate([hi, lo]):
    ax.text(i, v + 0.005, f"{v:+.3f}", ha="center", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_share_control.png"), dpi=160)

# Fig 4: illustrative residual histograms at K=2 (regenerate a quick example)
import importlib.util
spec = importlib.util.spec_from_file_location("sim", os.path.join(HERE, "sim_subspace.py"))
sim = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)
rng = np.random.default_rng(0)
world = sim.make_world(rng, share=0.85)
mu0, U0, (a, beta) = sim.meta_fit(rng, world, r=8, K=2)
c = world["test"][0]
S = sim.sample_normal(rng, c, 2)
Qn = sim.sample_normal(rng, c, 300); Qa = sim.sample_anomaly(rng, c, 300)
muB, UB = sim.est_B_amortized(S, 8, mu0, U0, a, beta)
sn = sim.residual_scores(Qn, muB, UB); sa = sim.residual_scores(Qa, muB, UB)
fig, ax = plt.subplots(figsize=(5.2, 3.6))
ax.hist(sn, bins=40, alpha=0.7, color=BLUE, label="normal query")
ax.hist(sa, bins=40, alpha=0.7, color=ORANGE, label="anomalous query")
ax.set_xlabel("subspace residual score"); ax.set_ylabel("count")
ax.set_title("Residual separation (ours, K=2)"); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_residual_hist.png"), dpi=160)

print("Figures written to", OUT)
for f in sorted(os.listdir(OUT)):
    if f.endswith(".png"):
        print("  ", f)
