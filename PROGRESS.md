# PROGRESS — Amortized-Subspace Pivot (resumption state)

**How to resume:** open a new session and say "continue" — read this file top-to-bottom, then continue from the first unchecked item.

## Deadline
- **Submission: 12 July 2026.** Today's baseline: 9 July. Front-load a submittable core (paper + deck + honest results) by 11 July.

## Decisions locked
- Method: **amortized-subspace Model 3** (z → μ, U; residual scoring). FiLM kept as a documented baseline, not the star.
- Paper thesis: **low-shot (K=1,2) amortization advantage** (meta-learned subspace vs per-task PCA), NOT "beat SOTA". Built-in negative-result escape hatch if B≈A.
- Backbone: swappable. WRN-50 default now; **DINOv2 pending advisor approval**.
- **No fabricated numbers.** Only report numbers we actually produce; full-scale DINOv2 table marked "pending GPU run".
- Paper format default: **IEEEtran two-column conference, non-anonymous, placeholder authors** (venue not yet named).
- Git branch: `pivot/amortized-subspace`.

## Environment facts (sandbox)
- NO torch, NO scipy, NO sklearn, **NO pip/network** (proxy 403). Available: numpy, matplotlib, PIL, cv2, pandas, imageio, yaml.
- => In-session results = real MVTec mask statistics + **controlled synthetic-feature simulation** of the low-shot claim (numpy). Real DINOv2 MVTec numbers = **user's GPU/Colab run**.
- Full 15-category MVTec present at `data/mvtec/mvtec_anomaly_detection/`.
- Real global anomalous-pixel fraction = **4.43%** → r≈2.21% → **pos_weight ≈ 44** (proposal said 39; corrected).

## Compute plan
- Dual-GPU: Colab + user's own GPU. Category-parallel: feature-cache once, split 15 categories / 3 folds across both machines, merge per-category JSON → final table.

## Phase status  (ALL CORE COMPLETE 2026-07-09)
- [x] Phase 0: feasibility probe, git branch, dataset stats, PROGRESS.md
- [x] Phase 1: literature (SubspaceAD CVPR2026 DINOv2+PCA 98.0/97.6; AnomalyDINO; RegAD)
- [x] Phase 2: Obsidian vault — 21 linked notes, plain filenames, no empty files
- [x] Phase 3: subspace code (src/models/subspace.py) + unit tests PASS (0/9/18)
- [x] Phase 4: CPU sim + diagnostics + 4 figures. K=1 A=0.547/B=0.897 p=3.6e-8; neg-control B≈A
- [x] Phase 5: GPU package (scripts/gpu/: cache_features, run_all, aggregate) + RUN_GPU.md + Colab_run.ipynb
- [x] Phase 6: IEEE paper — paper/ (paper.tex IEEEtran + preview.pdf). Table matches results EXACTLY.
- [x] Phase 7: deck — presentation/AMSA_presentation.pptx (10 slides, QA'd)
- [x] Phase 8: advisor asks (vault), daily-log scheduled task (amsa-daily-log 8am), verification PASS

## REMAINING (needs Shah / GPU)
- [ ] Send advisor Ask A (DINOv2) — Open Advisor Questions note
- [ ] Run GPU: pip issue -> use `python -m pip` or Colab_run.ipynb. Smoke test first.
- [ ] Paste results_gpu/FINAL.json table -> fills paper Table 2 placeholder (daily task auto-does this)
- [ ] Fill author names/affiliation + confirm venue in paper.tex

## Key references found
- SubspaceAD (Lendering et al., CVPR 2026), arXiv 2602.23013 — training-free, DINOv2 + PCA subspace, MVTec 1-shot 98.0/97.6, VisA 93.3/98.3. THE competitor.
- ADFM 2026 CVPR workshop (Anomaly Detection with Foundation Models) — possible venue.
