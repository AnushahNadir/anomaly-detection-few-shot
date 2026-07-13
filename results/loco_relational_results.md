# MVTec-LOCO — few-shot: Compositional Histogram Distance (CHD) vs patch-PCA

**Setup:** DINOv2 ViT-B/14, img 448 (32×32 patch grid), k=64 codebook, 5 seeded support
draws, RTX 3060. Metric = image-AUROC. Baseline **PCA** = per-task PCA + max-patch residual
(the SubspaceAD-style method). **CHD (ours)** = k-means codebook over support patches →
per-image part-histogram → Hellinger distance to the mean support histogram.
Script: `scripts/gpu/relational_loco.py`. Run 2026-07-13.

## K=8 (image-AUROC)
| Category | PCA logical | **CHD logical** | PCA struct | CHD struct |
|---|---|---|---|---|
| breakfast_box | 0.384 | **0.962** | 0.457 | 0.654 |
| juice_bottle | 0.565 | **0.758** | 0.606 | 0.536 |
| pushpins | 0.440 | **0.619** | 0.533 | 0.536 |
| screw_bag | 0.464 | **0.637** | 0.472 | 0.700 |
| splicing_connectors | 0.479 | **0.669** | 0.497 | 0.519 |
| **MEAN** | **0.466** | **0.729** | 0.513 | 0.589 |

## Key facts
- **Logical: 0.466 → 0.729 (+0.263).** Every category wins, K=1 through K=8.
- **K=1 already works:** mean logical AUROC ≈ 0.702 at one shot (gap stable across K).
- **Selective as predicted:** big gain on logical (+0.26), small on structural (+0.08) — CHD
  helps where composition matters, as intended.
- **breakfast_box 0.962** (the "wrong item count" category) — the cleanest case for histograms.
- CHD > 0.5 confirms good/anomaly labels are oriented correctly (rules out a label swap).

## Status / caveats (before any claim)
- This is CHD vs **our own** patch baseline — NOT yet vs published SOTA. Must compare to
  **AnomalyMoE** (few-shot logical SOTA, VAND 2024) and report per-draw std.
- TODO: k / img_size sensitivity; std across draws; then the "leading" push (spatial layout,
  then meta-learn the codebook/assignment).
- No fabricated numbers — all values above are from the run.

---

## Robustness sweep (k × img_size), K=8, 3 draws — 2026-07-13
CHD_logical beats PCA in **all 8 configs** (min 0.662, max 0.730). Best = img=448, k=16.

| config | CHD_log | PCA_log | Δ |
|---|---|---|---|
| img=448, k=16 | **0.730** | 0.472 | +0.258 |
| img=448, k=64 | 0.724 | 0.472 | +0.252 |
| img=448, k=128 | 0.721 | 0.472 | +0.249 |
| img=448, k=32 | 0.712 | 0.472 | +0.240 |
| img=224, k=16 | 0.708 | 0.634 | +0.074 |
| img=224, k=32 | 0.707 | 0.634 | +0.073 |
| img=224, k=64 | 0.687 | 0.634 | +0.053 |
| img=224, k=128 | 0.662 | 0.634 | +0.028 |

**Honesty note (important for the paper claim):** PCA_logical is resolution-sensitive —
0.472 at 448 but **0.634 at 224**. A fair comparison reports EACH method at its own best
config: **CHD 0.730 (img448,k16) vs PCA 0.634 (img224)** = **+0.096**. Still a clear win, but
the honest headline margin is ~+0.10, not +0.26. Report the per-method-best comparison as the
main number; keep the full sweep as an ablation. (Raw data: `results/loco_sweep.json`.)

Robustness takeaways: higher resolution (448 → 1024 patches) helps CHD; small k (16–32) is the
sweet spot at 448 (too many bins dilute the composition signal); CHD wins across the whole grid.

---

## Spatial ablation (SCHD, G=3) — 2026-07-13
Does adding spatial layout (3×3 grid of histograms) help? **No.** img=448, k=16:
| K | CHD_log | SCHD_log | CHD_str | SCHD_str |
|---|---|---|---|---|
| 1 | 0.706 | 0.658 | 0.561 | 0.543 |
| 8 | **0.728** | 0.715 | 0.574 | 0.564 |

Global CHD ≥ spatial CHD everywhere. Interpretation: LOCO logical anomalies are about
*composition* (wrong type/count of parts), not *position* — a rigid G×G grid spends histogram
capacity on spatial bookkeeping that doesn't pay off. **Keep global CHD (G=1) as primary;**
SCHD is a useful negative ablation. (Raw: `results/loco_spatial.json`.)
