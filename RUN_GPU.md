# RUN_GPU — copy-paste commands for the real MVTec numbers

You run these on a machine with an NVIDIA GPU. When it's time, I'll message you the
exact line to paste; you run it and paste the output back to me. **Run the smoke test
first** — it catches any issue in ~1 minute before the multi-hour run.

All commands are run from the repo root: `D:\Research\AnomalyDetection`.

---

## 0. One-time setup
```bash
pip install -r scripts/gpu/requirements_gpu.txt
```

## 1. Smoke test (~1 min) — DO THIS FIRST
```bash
python scripts/gpu/cache_features.py --smoke
python scripts/gpu/run_all.py --cache feature_cache --out results_gpu --smoke
```
Expected: it prints a device (`cuda`), caches 1 category, meta-trains 100 steps, and
prints `K=1 ... A_img=0.xxx B_img=0.xxx`. If you see numbers and no crash → we're good.
Paste the output back to me.

## 2. Cache features — BOTH backbones (~15–40 min each, once)
We run two backbones on purpose (see the ablation rationale below).
```bash
# primary: DINOv2 (fair vs SOTA)
python scripts/gpu/cache_features.py --backbone dinov2 --data data/mvtec/mvtec_anomaly_detection --out feature_cache_dino --max_train 200
# secondary: WRN-50 (weaker features -> our low-shot advantage shows up larger)
python scripts/gpu/cache_features.py --backbone wrn50  --data data/mvtec/mvtec_anomaly_detection --out feature_cache_wrn  --max_train 200
```

## 3. Run the evaluation — per backbone (split across machines if you like)
```bash
# DINOv2
python scripts/gpu/run_all.py --cache feature_cache_dino --out results_dino
# WRN-50
python scripts/gpu/run_all.py --cache feature_cache_wrn  --out results_wrn
```
To split across two machines, add e.g. `--categories bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut`
on one and the remaining 7 on the other, then merge the JSONs into one folder.

## 4. Final tables (instant)
```bash
python scripts/gpu/aggregate.py --results results_dino --out results_dino/FINAL.json
python scripts/gpu/aggregate.py --results results_wrn  --out results_wrn/FINAL.json
```
Each prints a markdown table (A vs B, per shot, image + pixel AUROC). **Paste both to me** —
DINOv2 fills the paper's main table, WRN-50 fills the backbone-ablation table.

**Why two backbones:** DINOv2 features are so strong that per-task PCA already scores ~98%,
leaving little room for our amortization gain. On weaker WRN-50 features, PCA is noisy at
low shot, so our meta-learned prior helps more visibly. The contrast *is* the argument:
"when features are already excellent, amortization matches PCA; when they're weaker or shots
fewer, it helps a lot." See [[DINOv2 Backbone - pending approval]].

---

## Notes
- `run_all.py` is idempotent per category — if a run dies, re-run only the missing
  categories; `aggregate.py` merges whatever is present.
- Rank sweep (paper ablation): add `--rank 8` / `16` / `32` / `64` and keep the outputs
  in separate `--out` folders.
- To ALSO test the DINOv2 vs current-backbone question, this whole pipeline already uses
  DINOv2 — pending [[DINOv2 Backbone — pending approval]]; if the advisor says no, tell me
  and I'll swap `cache_features.py`'s backbone to WResNet-50 (one function).
- Colab alternative: upload the repo + `data/`, set Runtime→GPU, run the same commands in
  cells. A ready notebook can be generated on request.
