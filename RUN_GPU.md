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

## 2. Cache all 15 categories (~15–40 min, once)
```bash
python scripts/gpu/cache_features.py --data data/mvtec/mvtec_anomaly_detection --out feature_cache --max_train 200
```

## 3. Run the evaluation — split across your two machines
**Machine 1 (or Colab):**
```bash
python scripts/gpu/run_all.py --cache feature_cache --out results_gpu --categories bottle,cable,capsule,carpet,grid,hazelnut,leather,metal_nut
```
**Machine 2 (your own GPU):**
```bash
python scripts/gpu/run_all.py --cache feature_cache --out results_gpu --categories pill,screw,tile,toothbrush,transistor,wood,zipper
```
(If you only have one machine, just run all 15 — drop the `--categories` flag.)
Copy both machines' `results_gpu/*.json` into one folder.

## 4. Final table (instant)
```bash
python scripts/gpu/aggregate.py --results results_gpu --out results_gpu/FINAL.json
```
This prints the markdown table (A vs B, per shot, image + pixel AUROC). **Paste it to me**
and I drop it straight into the paper's results placeholder.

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
