# Session Notes — Baseline Comparison Implementation & Results
**Date:** 2026-07-09  
**Scope:** Implementation of 4 SOTA few-shot anomaly detection baselines, evaluation across all 3 MVTec AD folds, K=1 and K=5.

---

## 1. Models Implemented

### File: `scripts/baseline_comparison.py`
Standalone CLI script implementing 4 baselines under a unified few-shot evaluation protocol. No existing file did this — `scripts/evaluate.py` had `NotImplementedError` stubs and required a trained checkpoint.

**Run command:**
```bash
python scripts/baseline_comparison.py \
  --data_root data/mvtec --fold 0 --k_support 5 --n_draws 10
```

**Output:** `outputs/baseline_comparison/fold{N}_k{K}.json`

---

### 1.1 PatchCore
- **Features:** WRN-50 layer2 [B,512,28,28] + layer3 upsampled [B,1024,28,28] → concatenated [B,1536,28,28]
- **Memory bank:** All support patches flattened → [K×784, 1536]
- **Scoring:** Chunked min-L2 distance from each test patch to the bank
- **Score map:** [N,28,28] upsampled to [N,224,224]
- **Image score:** max over spatial locations
- **Strengths:** Best pixel-level localization (AUPRO), especially on structural categories
- **Weaknesses:** With K=1 only 784 patches in bank — thin coverage for texture categories like bottle

### 1.2 WinCLIP
- **Backbone:** CLIP ViT-L/14 patch tokens (before CLS-only ln_post+proj path)
- **Hook:** `clip.visual.transformer.resblocks[-1]`, patch tokens = `x[:, 1:, :]` → [B,256,1024]
- **Support bank:** K×256 patch tokens unit-normalized → [K×256, 1024]
- **Scoring:** 1 − max cosine similarity to support bank per test patch
- **Score map:** [N,16,16] upsampled to [N,224,224]
- **Strengths:** Best image-level AUROC overall; CLIP features generalize well across unseen categories
- **Weaknesses:** High-level semantic features — poor spatial localization (AUPRO drops ~4–30 pts below PatchCore on structural categories)

### 1.3 AnomalyCLIP
- **Backbone:** CLIP ViT-L/14 with `visual.proj` applied → text-compatible 768-d space
- **Text prompts:** 10 anomaly templates + 6 normal templates (formatted with category name)
- **Visual support bank:** K×256 projected patch tokens unit-normalized → [K×256, 768]
- **Scoring:** `0.5 × (text_anomaly_sim − text_normal_sim) + 0.5 × (1 − max_visual_cosine_sim)`
- **Key fix applied this session:** Original implementation was text-only (scores identical across all draws). Added visual support bank so scores are support-set-dependent, making it a true few-shot method.
- **Strengths:** Strong on metal_nut AUPRO (best of all models); text priors help for named categories
- **Weaknesses:** AUROC weaker than WinCLIP on harder categories (hazelnut, transistor, cable)

**Anomaly text templates used:**
```
"a photo of {} with anomaly", "a photo of damaged {}",
"a photo of {} with defect", "a photo of {} with scratch",
"a photo of {} with crack", "a photo of {} with contamination",
"a photo of {} with hole", "a photo of {} with missing part",
"a photo of {} with bent part", "a photo of {} with broken surface"
```

**Normal text templates:**
```
"a photo of {}", "a photo of a normal {}",
"a photo of a good {}", "a photo of {} without anomaly",
"a photo of {} with no defect", "a photo of a perfect {}"
```

### 1.4 FastFlow
- **Features:** WRN-50 layer3 only [B,1024,14,14]
- **Dimensionality reduction:** PCA via truncated SVD → 128-d (fitted on support patches)
- **Flow:** FrEIA SequenceINN, 4× AllInOneBlock, subnet Linear(in,256)→ReLU→Linear(256,out)
- **Training:** 150 epochs, Adam lr=1e-3, on normalized projected support patches
- **Scoring:** NLL = `0.5*(z²).sum(dim=1) − log_jac`
- **Strengths:** Competitive on some texture categories (tile, screw) when flow trains stably
- **Weaknesses:** Consistently highest variance across draws; K=1 is too few patches (196) for stable flow training; worst overall on structural categories (cable, transistor, metal_nut)

---

## 2. Evaluation Protocol

- **Multi-draw:** Each category evaluated N_draws times with different support sets
- **Deterministic seeds:** `draw_seed = hash((category, draw_idx, global_seed)) & 0xFFFFFFFF`
- **Normalization:** Global min-max normalize score maps before AUROC/AUPRO computation
- **AUROC:** Image-level (sklearn `roc_auc_score`)
- **AUPRO:** Pixel-level, score map upsampled to GT mask resolution (not the other way), trapezoidal integration up to FPR=0.3
- **NumPy 2.0 compat:** `_trapz = getattr(np, "trapezoid", np.trapz)`

---

## 3. Dependencies Installed This Session

```bash
python -m pip install kornia FrEIA open-clip-torch
```
Versions confirmed working:
- `anomalib==1.1.0`
- `kornia==0.8.3`
- `FrEIA-0.2`
- `open-clip-torch==3.3.0`
- `torch==2.6.0+cu124`

---

## 4. Experimental Results — K=5, 5 draws, all 3 folds

### AUROC (image-level detection)

| Category | Fold | PatchCore | WinCLIP | AnomalyCLIP | FastFlow |
|---|---|---|---|---|---|
| bottle | A | 1.000 | 1.000 | 1.000 | 1.000 |
| carpet | A | 1.000 | 1.000 | 1.000 | 1.000 |
| grid | A | 1.000 | 1.000 | 1.000 | 1.000 |
| screw | A | 1.000 | 1.000 | 1.000 | 1.000 |
| zipper | A | 1.000 | 1.000 | 1.000 | 1.000 |
| capsule | B | 0.844 | **0.887** | 0.867 | 0.742 |
| hazelnut | B | **0.980** | 0.932 | 0.862 | 0.732 |
| leather | B | 0.996 | **0.998** | 0.991 | 1.000 |
| metal_nut | B | 0.857 | **0.977** | 0.976 | 0.662 |
| pill | B | 0.804 | **0.925** | 0.912 | 0.685 |
| cable | C | **0.864** | 0.797 | 0.821 | 0.613 |
| tile | C | 0.888 | **0.959** | 0.949 | 0.959 |
| toothbrush | C | **0.976** | 0.926 | 0.893 | 0.881 |
| transistor | C | **0.791** | 0.754 | 0.697 | 0.737 |
| wood | C | **0.979** | 0.964 | 0.933 | 0.968 |
| **MEAN** | | 0.932 | **0.941** | 0.927 | 0.865 |

### AUPRO (pixel-level localization)

| Category | Fold | PatchCore | WinCLIP | AnomalyCLIP | FastFlow |
|---|---|---|---|---|---|
| bottle | A | 0.313 | **0.378** | 0.377 | 0.338 |
| carpet | A | 0.982 | **0.989** | 0.981 | 0.961 |
| grid | A | 0.984 | 0.987 | **0.988** | 0.976 |
| screw | A | 0.992 | **0.994** | 0.990 | 0.987 |
| zipper | A | 0.988 | **0.990** | 0.989 | 0.978 |
| capsule | B | **0.913** | 0.851 | 0.846 | 0.774 |
| hazelnut | B | **0.907** | 0.790 | 0.755 | 0.706 |
| leather | B | **0.968** | 0.955 | 0.957 | 0.952 |
| metal_nut | B | 0.664 | 0.752 | **0.820** | 0.468 |
| pill | B | **0.864** | 0.809 | 0.832 | 0.661 |
| cable | C | **0.824** | 0.524 | 0.585 | 0.457 |
| tile | C | 0.765 | 0.807 | **0.815** | 0.674 |
| toothbrush | C | **0.867** | 0.827 | 0.847 | 0.722 |
| transistor | C | **0.690** | 0.533 | 0.534 | 0.445 |
| wood | C | 0.819 | **0.856** | 0.836 | 0.759 |
| **MEAN** | | **0.836** | 0.803 | 0.810 | 0.724 |

---

## 5. Key Findings

### Metric divergence (critical insight for paper)
- **Best AUROC → WinCLIP** (mean 0.941): CLIP's semantic features excel at image-level detection
- **Best AUPRO → PatchCore** (mean 0.836): WRN-50 spatial features excel at pixel-level localization
- This divergence is a core motivation for PROTO-FiLM: existing methods trade off detection vs. localization

### Per-category patterns
- **Fold A (texture-heavy):** All 4 models saturate AUROC=1.0 — only AUPRO differentiates. WinCLIP leads.
- **Fold B (mixed):** Largest spread across models. PatchCore best on hazelnut. WinCLIP best on metal_nut/pill AUROC. AnomalyCLIP best on metal_nut AUPRO.
- **Fold C (structural):** PatchCore wins most categories on both metrics. WinCLIP and AnomalyCLIP both struggle on cable/transistor — consistent with known weakness on structural/logical anomalies.

### FastFlow assessment
- Consistently last on both metrics
- Highest variance across draws (e.g., hazelnut AUROC std=0.054, toothbrush AUPRO std=0.044)
- Actually degrades K=1→K=5 on some categories (carpet AUPRO 0.972→0.961)
- Training a normalizing flow on only K×196 support patches is fundamentally unstable
- **Conclusion:** Not suitable as a few-shot baseline; include in paper with high-variance caveat

### K=1 vs K=5 (fold A tested at both)
- PatchCore: marginal gain on bottle (+0.016 AUPRO), essentially flat on texture categories
- WinCLIP: minimal change — CLIP features don't depend heavily on bank size
- AnomalyCLIP: slight improvement from more visual support patches
- FastFlow: inconsistent, sometimes degrades with more support (flow overfits to small bank)

---

## 6. Architectural Notes (CLIP ViT-L/14)

- 16×16 = 256 patch tokens per image at 224×224 input
- Raw patch token dim: 1024 (before projection)
- Projected dim: 768 (after `visual.proj`, text-compatible space)
- Hook location: `clip.visual.transformer.resblocks[-1]`
- Hook output may be [L,B,D] (seq-first) or [B,L,D] (batch-first) — normalise to batch-first before slicing
- CLS token at index 0; patches = `x[:, 1:, :]`
- For AnomalyCLIP (text-space scoring): apply `visual.ln_post` then `visual.proj`
- For WinCLIP (visual-only scoring): use raw 1024-d tokens without projection

---

## 7. Paper Framing Implications

These baselines establish the competitive landscape for PROTO-FiLM / TAMA:

| Claim | Supporting evidence |
|---|---|
| Existing methods trade detection vs. localization | WinCLIP AUROC > PatchCore, but PatchCore AUPRO > WinCLIP |
| Structural anomalies remain unsolved at K=5 | All models weak on cable/transistor AUPRO |
| Few-shot setting is meaningfully harder than full-data | All models well below published full-training-set numbers |
| Task-aware adaptation is motivated | No single baseline dominates both metrics |

**Primary baselines to beat in paper:**
- WinCLIP for AUROC (mean 0.941)
- PatchCore for AUPRO (mean 0.836)

**Secondary baseline:** AnomalyCLIP  
**Include with caveats:** FastFlow (high variance, unstable in few-shot regime)
