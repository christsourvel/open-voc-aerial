"""Run ovd_aerial.ipynb headlessly: collect predictions for the chosen runs, then score them.

Executes the notebook's own code cells in order, like a kernel would, but
- skips the LEGACY IoA evaluations, the old Kaggle comparison and OmDet-Turbo,
- loads only the models the chosen runs need,
- sets PRED_DIR, MAX_IMAGES and RUNS_TO_DO in the prediction cell, and PRECISION.
Prediction files resume where they stopped, so an interrupted run can simply be restarted.

    caffeinate -i .venv/bin/python run_notebook.py --runs yoloworld,yoloe26
    caffeinate -i .venv/bin/python run_notebook.py --runs dino_base --max-images 20 --pred-dir preds_smoke
    .venv/bin/python run_notebook.py --list
"""
import argparse
import json
import os
import sys
import time

# Run name -> variable names that only that model's cells use. Cells of models not needed are skipped.
MODEL_MARKERS = {
    "dino_tiny": ["dino_tiny_model"],
    "owlv2_large": ["owlv2_model"],
    "llmdet_large": ["llmdet_model"],
    "mmgdino_large": ["mmgdino_model"],
    "yoloworld": ["yoloworld_model"],
    "yoloe26": ["yoloe_model"],
    "sam3": ["sam3_model", "Sam3Model"],
}
ALWAYS_SKIP = {"LEGACY:": "legacy IoA evaluation", "kaggle/working": "old Kaggle comparison",
               "OmDet": "OmDet-Turbo (not in the paper)"}
ALL_RUNS = ["dino_base", "dino_tiny", "mmgdino_large", "llmdet_large", "owlv2_large", "yoloworld", "yoloe26",
            "sam3", "dino_separate", "dino_synonyms", "dino_aerial_phrases", "dino_aerial_prefix"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", help="comma-separated run names (default: all except sam3)")
    ap.add_argument("--pred-dir", default="preds")
    ap.add_argument("--max-images", type=int, default=None, help="first N images only (quick tests)")
    ap.add_argument("--stride", type=int, default=None, help="every k-th image (subset across all sources)")
    ap.add_argument("--vocabs", help="comma-separated prompting modes to run (oracle,source,global); default all")
    ap.add_argument("--no-score", action="store_true", help="collect predictions only")
    ap.add_argument("--precision", choices=["fp32", "fp16"], default="fp32",
                    help="transformer models only; fp16 is ~1.5x faster on Apple M5")
    ap.add_argument("--notebook", default="ovd_aerial.ipynb")
    ap.add_argument("--list", action="store_true", help="list run names and exit")
    args = ap.parse_args()
    if args.list:
        print("\n".join(ALL_RUNS))
        return
    runs = args.runs.split(",") if args.runs else [r for r in ALL_RUNS if r != "sam3"]
    unknown = set(runs) - set(ALL_RUNS)
    if unknown:
        ap.error(f"unknown runs {sorted(unknown)}; see --list")

    sys.path.insert(0, os.getcwd())  # like Jupyter: the notebook folder is importable
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import matplotlib
    matplotlib.use("Agg")

    skip = dict(ALWAYS_SKIP)
    for run, markers in MODEL_MARKERS.items():
        if run not in runs:
            skip.update({m: f"{run} not requested" for m in markers})
    if args.no_score:
        skip["def cached_or_eval"] = "--no-score"

    nb = json.load(open(args.notebook))
    ns = {"__name__": "__main__"}
    t_start = time.time()
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        s = "".join(c["source"])
        why = next((v for k, v in skip.items() if k in s), None)
        if why:
            print(f"[cell {i}] skipped: {why}", flush=True)
            continue
        s = "\n".join(l for l in s.splitlines() if not l.lstrip().startswith(("%", "!")))
        if 'PRECISION = "fp32"' in s:
            s = s.replace('PRECISION = "fp32"', f"PRECISION = {args.precision!r}")
        if 'PRED_DIR = "preds"' in s:
            s = s.replace('PRED_DIR = "preds"', f"PRED_DIR = {args.pred_dir!r}")
            s = s.replace("MAX_IMAGES = None", f"MAX_IMAGES = {args.max_images!r}")
            s = s.replace("IMAGE_STRIDE = None", f"IMAGE_STRIDE = {args.stride!r}")
            s = s.replace("RUNS_TO_DO = list(RUNS)", f"RUNS_TO_DO = [r for r in {runs!r} if r in RUNS]")
            if args.vocabs:
                old = "    fn, chunk, vocabs = RUNS[name]\n"
                assert old in s, "prediction loop changed; update run_notebook.py"
                s = s.replace(old, old + f"    vocabs = [v for v in vocabs if v in {args.vocabs.split(',')!r}]\n")
        first = next((l for l in s.splitlines() if l.strip()), "")
        print(f"[cell {i}] {first[:80]}", flush=True)
        t = time.time()
        exec(compile(s, f"<cell {i}>", "exec"), ns)
        print(f"   ...{time.time() - t:.0f}s", flush=True)
    missing = [r for r in runs if r not in ns.get("RUNS", {})]
    if missing:
        print(f"WARNING: not registered (model or prompt table not defined): {missing}", flush=True)
    print(f"DONE in {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
