"""
STEP 3 (GPU/local): merge per-category JSONs from run_all.py into the final table.

Usage:
    python scripts/gpu/aggregate.py --results results_gpu --out results_gpu/FINAL.json
Prints a markdown table (image AUROC, A vs B, per shot) ready to paste into the paper.
"""
import os, json, argparse
import numpy as np

SHOTS = [1, 2, 4, 8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results_gpu")
    ap.add_argument("--out", default="results_gpu/FINAL.json")
    args = ap.parse_args()

    files = [f for f in os.listdir(args.results)
             if f.endswith(".json") and f != os.path.basename(args.out)]
    cats = {}
    for f in sorted(files):
        d = json.load(open(os.path.join(args.results, f)))
        cats[d["target"]] = d["per_K"]

    print(f"\nAggregated {len(cats)} categories: {', '.join(sorted(cats))}\n")
    # per-shot means across categories
    summary = {}
    header = "| K | A img-AUROC | B img-AUROC (ours) | Δ | A pix-AUROC | B pix-AUROC |"
    print(header); print("|" + "---|" * 6)
    for K in SHOTS:
        A = [cats[c][str(K)]["A_img_auroc"] for c in cats if str(K) in cats[c]]
        B = [cats[c][str(K)]["B_img_auroc"] for c in cats if str(K) in cats[c]]
        Ap = [cats[c][str(K)]["A_pix_auroc"] for c in cats
              if str(K) in cats[c] and cats[c][str(K)]["A_pix_auroc"] is not None]
        Bp = [cats[c][str(K)]["B_pix_auroc"] for c in cats
              if str(K) in cats[c] and cats[c][str(K)]["B_pix_auroc"] is not None]
        if not A:
            continue
        row = {"A_img": float(np.mean(A)), "B_img": float(np.mean(B)),
               "delta": float(np.mean(B) - np.mean(A)),
               "A_pix": float(np.mean(Ap)) if Ap else None,
               "B_pix": float(np.mean(Bp)) if Bp else None}
        summary[K] = row
        print(f"| {K} | {row['A_img']:.3f} | {row['B_img']:.3f} | "
              f"{row['delta']:+.3f} | "
              f"{row['A_pix']:.3f} | {row['B_pix']:.3f} |" if row['A_pix'] else
              f"| {K} | {row['A_img']:.3f} | {row['B_img']:.3f} | {row['delta']:+.3f} | - | - |")

    json.dump({"per_category": cats, "summary": summary},
              open(args.out, "w"), indent=2)
    print("\nSaved", args.out)


if __name__ == "__main__":
    main()
