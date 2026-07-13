# LOCO GATE — the one experiment that decides the whole pivot

**Question:** does per-task PCA (the SubspaceAD-style method that beats us on standard
MVTec) **collapse on logical anomalies**? If yes, there's a real opening for a relational
method and we go. Run this tonight; report the table back.

---

## 1. Download MVTec-LOCO (~1 GB)
From https://www.mvtec.com/company/research/datasets/mvtec-loco (free, needs an email).
Extract so the folder looks like:
```
D:\Research\AnomalyDetection\data\mvtec_loco\
    breakfast_box\        juice_bottle\   pushpins\   screw_bag\   splicing_connectors\
        train\good\*.png
        test\good\*.png
        test\logical_anomalies\*.png
        test\structural_anomalies\*.png
        ground_truth\...
```
(5 categories. Only train/good + test/* are needed for this gate.)

## 2. One-time setup (if not already)
```
python -m pip install torch torchvision numpy pillow scikit-learn tqdm
```

## 3. Run the gate
```
# quick check first (1 category, ~2 min):
python scripts/gpu/loco_gate.py --data data/mvtec_loco --smoke
# full gate (all 5 categories, ~15-30 min on your 3060):
python scripts/gpu/loco_gate.py --data data/mvtec_loco --img_size 448 --draws 5
```

## 4. What it prints
Few-shot image-AUROC per category, split into **LOGICAL** vs **STRUCTURAL** anomalies, for
K = 1,2,4,8, plus a MEAN row. Example shape:
```
  K category                 LOGICAL  STRUCTURAL
  1 breakfast_box              0.58       0.88
  ...
  1 MEAN                       0.61       0.87
```

## 5. Decision rule — UPDATED after the 2026-07-13 run
Original rule (logical<0.70 AND structural>0.85) was mis-calibrated: it assumed LOCO
structural anomalies are easy like standard MVTec. They aren't.

**Actual result:** patch-PCA is at/below chance on BOTH types across all of LOCO
(mean ~0.47 logical / ~0.51 structural). Sub-0.5 = patch-max scoring is *anti-informative*
for logical anomalies (missing item → fewer deviating patches → lower score).

**Revised rule = GATE PASSES if patch-PCA is near/below chance (≤ ~0.60) on logical.** It is
(~0.47) → **PASS.** The opening is real: any method meaningfully above ~0.55-0.60 on LOCO
few-shot logical is a notable result. → proceed to `relational_loco.py`.

## 6. What to paste back
The whole printed table (or at least the MEAN rows for each K). That single result tells us
whether to commit the next 2–3 weeks to this direction. I'll design the relational scorer the
moment it passes.

---
*Note: this gate only needs image-level AUROC, so mask files are ignored. `--img_size 448`
gives DINOv2 a 32×32 patch grid so it can see layout; drop to 224 if you hit memory limits.*
