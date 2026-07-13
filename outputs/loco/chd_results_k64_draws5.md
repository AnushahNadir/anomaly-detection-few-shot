# CHD vs PCA-max on MVTec-LOCO
**Date:** 2026-07-13  
**Script:** `scripts/gpu/relational_loco.py --data data/mvtec_loco --img_size 448 --k 64 --draws 5`  
**Backbone:** DINOv2 ViT-B/14 | **Codebook:** k=64 | **Draws:** 5 | **Image size:** 448

## Method
- **PCA-max (baseline):** per-task PCA subspace on support patches; score = max patch residual
- **CHD (ours):** k-means codebook over support patches → normalized part histogram per image → Hellinger distance to mean support histogram

## Results — Image AUROC

### K=1
| Category | PCA_log | CHD_log | Δlog | PCA_str | CHD_str | Δstr |
|---|---|---|---|---|---|---|
| breakfast_box | 0.385 | **0.948** | +0.563 | 0.455 | 0.639 | +0.184 |
| juice_bottle | 0.505 | **0.745** | +0.240 | 0.532 | 0.567 | +0.035 |
| pushpins | 0.439 | **0.584** | +0.145 | 0.531 | 0.541 | +0.010 |
| screw_bag | 0.462 | **0.582** | +0.120 | 0.472 | 0.676 | +0.204 |
| splicing_connectors | 0.508 | **0.650** | +0.142 | 0.552 | 0.505 | -0.047 |
| **MEAN** | 0.460 | **0.702** | **+0.242** | 0.508 | 0.586 | +0.078 |

### K=2
| Category | PCA_log | CHD_log | Δlog | PCA_str | CHD_str | Δstr |
|---|---|---|---|---|---|---|
| breakfast_box | 0.387 | **0.941** | +0.554 | 0.472 | 0.636 | +0.164 |
| juice_bottle | 0.547 | **0.718** | +0.171 | 0.601 | 0.538 | -0.063 |
| pushpins | 0.447 | **0.590** | +0.143 | 0.531 | 0.514 | -0.017 |
| screw_bag | 0.464 | **0.602** | +0.138 | 0.473 | 0.686 | +0.213 |
| splicing_connectors | 0.515 | **0.614** | +0.099 | 0.565 | 0.502 | -0.063 |
| **MEAN** | 0.472 | **0.693** | **+0.221** | 0.528 | 0.575 | +0.047 |

### K=4
| Category | PCA_log | CHD_log | Δlog | PCA_str | CHD_str | Δstr |
|---|---|---|---|---|---|---|
| breakfast_box | 0.386 | **0.942** | +0.556 | 0.462 | 0.636 | +0.174 |
| juice_bottle | 0.577 | **0.738** | +0.161 | 0.642 | 0.556 | -0.086 |
| pushpins | 0.444 | **0.587** | +0.143 | 0.533 | 0.518 | -0.015 |
| screw_bag | 0.463 | **0.654** | +0.191 | 0.473 | 0.718 | +0.245 |
| splicing_connectors | 0.510 | **0.629** | +0.119 | 0.544 | 0.498 | -0.046 |
| **MEAN** | 0.476 | **0.710** | **+0.234** | 0.531 | 0.585 | +0.054 |

### K=8
| Category | PCA_log | CHD_log | Δlog | PCA_str | CHD_str | Δstr |
|---|---|---|---|---|---|---|
| breakfast_box | 0.384 | **0.962** | +0.578 | 0.457 | 0.654 | +0.197 |
| juice_bottle | 0.565 | **0.758** | +0.193 | 0.606 | 0.536 | -0.070 |
| pushpins | 0.440 | **0.619** | +0.179 | 0.533 | 0.536 | +0.003 |
| screw_bag | 0.464 | **0.637** | +0.173 | 0.472 | 0.700 | +0.228 |
| splicing_connectors | 0.479 | **0.669** | +0.190 | 0.497 | 0.519 | +0.022 |
| **MEAN** | 0.466 | **0.729** | **+0.263** | 0.513 | 0.589 | +0.076 |

## Key Findings

- **CHD beats PCA-max by +26 pts on logical anomalies at K=8** (0.729 vs 0.466)
- **Gain is consistent across all K values** — CHD works even at K=1 (0.702 mean logical AUROC)
- **breakfast_box is the standout:** CHD_log = 0.962 at K=8, up from 0.384 for PCA
- **Logical > Structural gain:** CHD gains +26 pts on logical vs +8 pts on structural — specifically targets compositional anomalies
- **splicing_connectors CHD_str slightly below PCA_str** — structural anomalies there require local texture cues histogram distance does not capture
- **Gate verdict: PASSES** — compositional scoring cleanly outperforms patch scoring on logical anomalies

## Interpretation

- breakfast_box: wrong number/type of items in box → histogram captures missing/extra part bins directly
- juice_bottle: wrong label, cap, fill level → partial composition change
- pushpins/screw_bag: wrong count or mix → composition shift
- splicing_connectors: connector orientation/missing pins → mix of compositional + local structure (CHD weakest here)
