"""COCO-style evaluation for open-vocabulary detection on LAE-80C.

Two halves:

1. Collecting predictions (runs inside the notebook, needs the models):
       loader = ZipImageLoader(images_zip_path)
       dump_predictions(coco_data, run_fn, loader, "preds/owlv2_oracle.jsonl",
                        cat_id_to_prompt, vocabulary="oracle")
   `run_fn` is any of the notebook's `run_*` functions: it gets
   (image, gt_anns, cat_id_to_prompt) and returns xyxy boxes / scores /
   category_ids. Those functions only read `category_id` from gt_anns to decide
   which classes to prompt, so `vocabulary=` swaps the prompted class list:
       "oracle"  - classes present in the image (the paper's Oracle mode)
       "source"  - the class list of the image's source dataset (DIOR/DOTA/...)
       "global"  - all 80 classes
       callable  - f(img_info, gt_anns) -> list of category ids (e.g. a
                   CLIP- or MLLM-predicted vocabulary)
   Use low score thresholds and a normal NMS IoU (e.g. 0.5) when dumping,
   otherwise AP is truncated.

2. Scoring saved predictions (CPU only, no models needed):
       python ovd_eval.py --gt LAE-80C-benchmark.json \
           --pred owlv2=preds/owlv2_oracle.jsonl --pred dino=preds/dino.jsonl \
           --out eval_coco
   Reports COCO AP/AP50/AP75 with aerial size bins and bootstrap 95%
   confidence intervals, class-agnostic and superclass AP, per-source AP,
   max-F1 at IoU 0.5, TIDE-style error counts, a ground-truth-centric
   confusion table, inference time, and the paper's original IoA@0.7 F1 for
   comparison. Every model is capped at the same number of detections per
   image (MAX_DETS, across all classes) before any metric is computed.
   paired_difference() tests whether two models differ on the same images.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import io
import json
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------
# Dataset metadata
# --------------------------------------------------------------------------

SOURCES = ("DIOR", "DOTA", "FAIR", "PP", "Xview")


def source_of(file_name: str) -> str:
    """LAE-80C file names are prefixed with their source, e.g. 'FAIR-18C_...'."""
    return Path(file_name).name.split("-", 1)[0]


# Coarse groups used for superclass AP. Edit freely; every LAE-80C id is listed once.
SUPERCLASSES = {
    "aircraft": [1, 19, 47, 48, 49],
    "ship": [27, 29, 31, 33, 34, 35, 40, 42, 56, 57, 58, 59, 60],
    "road_vehicle": [15, 25, 26, 28, 36, 37, 38, 39, 41, 50, 51],
    "heavy_equipment": [30, 61, 63, 64, 65, 66, 67, 68, 69],
    "rail_vehicle": [52, 53, 54, 55],  # xView "Passenger/Cargo/Flat Car" are railcars
    "sports_field": [3, 5, 7, 9, 11, 16, 21, 22],
    "transport_infrastructure": [2, 4, 6, 8, 12, 13, 14, 18, 20, 24, 32],
    "building": [70, 71, 72, 73, 74, 75, 76],
    "industrial_structure": [10, 17, 23, 43, 44, 45, 46, 62, 79, 80],
    "container": [77, 78],
}
CAT_TO_SUPER = {c: i + 1 for i, (_, ids) in enumerate(SUPERCLASSES.items()) for c in ids}

# Area ranges (pixels^2). COCO's "small" (<32^2) is split into tiny + small,
# since aerial benchmarks are dominated by objects under 16 px.
AREA_RANGES = [
    ("all", 0, 1e10),
    ("tiny", 0, 16**2),
    ("small", 16**2, 32**2),
    ("medium", 32**2, 96**2),
    ("large", 96**2, 1e10),
]


def load_gt(path_or_dict) -> dict:
    """Load a COCO GT file and make it safe for pycocotools (area/iscrowd present,
    segmentations dropped since only boxes are evaluated)."""
    if isinstance(path_or_dict, dict):
        src = path_or_dict
    else:
        with open(path_or_dict) as f:
            src = json.load(f)
    anns = []
    for a in src["annotations"]:
        x, y, w, h = a["bbox"]
        anns.append({
            "id": a["id"], "image_id": a["image_id"], "category_id": a["category_id"],
            "bbox": [float(x), float(y), float(w), float(h)],
            "area": float(a.get("area") or w * h), "iscrowd": int(a.get("iscrowd", 0)),
        })
    return {"images": src["images"], "annotations": anns, "categories": src["categories"]}


def source_vocabularies(gt: dict) -> dict:
    """source name -> sorted list of category ids annotated in that source."""
    src = {im["id"]: source_of(im["file_name"]) for im in gt["images"]}
    vocab = defaultdict(set)
    for a in gt["annotations"]:
        vocab[src[a["image_id"]]].add(a["category_id"])
    return {k: sorted(v) for k, v in vocab.items()}


# --------------------------------------------------------------------------
# Collecting predictions
# --------------------------------------------------------------------------

class ZipImageLoader:
    """Opens the image zip once and indexes members by basename (the notebook's
    loader rescans the whole archive for every image)."""

    def __init__(self, zip_path):
        self.zf = zipfile.ZipFile(zip_path, "r")
        self.index = {Path(n).name: n for n in self.zf.namelist() if not n.endswith("/")}

    def __call__(self, file_name):
        from PIL import Image
        with self.zf.open(self.index[Path(file_name).name]) as f:
            return Image.open(io.BytesIO(f.read())).convert("RGB")


# Detections kept per image across all classes, for every model and every metric. AP depends on
# this cap (Dave et al., 2021, "Evaluating Large-Vocabulary Object Detectors"). LVIS uses 300, but
# LAE-80C's busiest image (xView) has 668 objects: a cap of 300 would make 4,702 objects (5.4%)
# undetectable. 1000 leaves every object reachable. pycocotools' maxDets caps per image *and per
# class*, so it does not enforce this by itself.
MAX_DETS = 1000
EVAL_VERSION = 3  # bump when evaluate()'s output changes, so cached results are recomputed


def cap_per_image(dets, k=MAX_DETS):
    """Keep the k highest-scoring detections of each image (across classes)."""
    if not k:
        return list(dets)
    by_img = defaultdict(list)
    for d in dets:
        by_img[d["image_id"]].append(d)
    out = []
    for v in by_img.values():
        out.extend(v if len(v) <= k else sorted(v, key=lambda d: -d["score"])[:k])
    return out


def select_images(images, max_images=None, stride=None):
    """Every `stride`-th image, then the first `max_images` of those. Images are ordered by source
    (DIOR, DOTA, FAIR, PP, xView), so a stride gives a subset spread over all sources."""
    images = images[::stride] if stride else images
    return images[:max_images] if max_images else images


def _to_list(x):
    return x.tolist() if hasattr(x, "tolist") else list(x)


def dump_predictions(coco_data, run_model_fn, image_loader, out_path, cat_id_to_prompt,
                     vocabulary="oracle", chunk_size=None, max_images=None, meta=None,
                     max_dets=MAX_DETS, stride=None):
    """Run `run_model_fn` over the benchmark and append one JSON line per image to
    `out_path`. Re-running resumes after the last finished image.

    chunk_size: split the prompted class list into chunks of this size and run one
    forward pass per chunk. Needed for text encoders with a 256-token limit
    (Grounding DINO / LLMDet) when prompting many classes.
    max_dets: keep only the top-scoring detections of each image (across classes).
    stride: run every stride-th image only (see select_images).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        # A run killed mid-write (session timeout, lost connection) can leave a partial last
        # line: keep the complete lines and drop the rest, so the image is simply redone.
        n_good = 0
        with open(out_path, "rb") as f:
            for raw in f:
                try:
                    rec = json.loads(raw)
                except ValueError:
                    break
                done.add(rec["image_id"])
                n_good += len(raw)
        if n_good < out_path.stat().st_size:
            print(f"{out_path.name}: dropping an incomplete last line ({out_path.stat().st_size - n_good} bytes)")
            with open(out_path, "r+b") as f:
                f.truncate(n_good)

    anns_by_image = defaultdict(list)
    for a in coco_data["annotations"]:
        anns_by_image[a["image_id"]].append(a)
    all_cats = sorted(c["id"] for c in coco_data["categories"])
    src_vocab = source_vocabularies(coco_data)

    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps({
        "vocabulary": vocabulary if isinstance(vocabulary, str) else getattr(vocabulary, "__name__", "custom"),
        "chunk_size": chunk_size, "max_dets": max_dets, **(meta or {}),
    }, indent=2))

    images = select_images(coco_data["images"], max_images, stride)
    try:
        from tqdm import tqdm
        images_iter = tqdm(images, desc=out_path.stem, initial=0)
    except ImportError:
        images_iter = images

    with open(out_path, "a") as f:
        for img_info in images_iter:
            if img_info["id"] in done:
                continue
            gt_anns = anns_by_image.get(img_info["id"], [])
            if vocabulary == "oracle":
                cat_ids = sorted({a["category_id"] for a in gt_anns})
            elif vocabulary == "global":
                cat_ids = all_cats
            elif vocabulary == "source":
                cat_ids = src_vocab[source_of(img_info["file_name"])]
            elif callable(vocabulary):
                cat_ids = sorted(set(vocabulary(img_info, gt_anns)))
            else:
                raise ValueError(f"unknown vocabulary: {vocabulary!r}")

            image = image_loader(img_info["file_name"])
            chunks = [cat_ids] if not chunk_size else [
                cat_ids[i:i + chunk_size] for i in range(0, len(cat_ids), chunk_size)]
            dets, elapsed = [], 0.0
            for chunk in chunks:
                if not chunk:
                    continue
                prompt_anns = [{"category_id": c} for c in chunk]
                t0 = time.perf_counter()
                preds = run_model_fn(image, prompt_anns, cat_id_to_prompt)
                elapsed += time.perf_counter() - t0
                if preds is None:
                    continue
                for b, s, c in zip(_to_list(preds["boxes"]), _to_list(preds["scores"]),
                                   _to_list(preds["category_ids"])):
                    x1, y1, x2, y2 = (float(v) for v in b)
                    if x2 > x1 and y2 > y1:
                        dets.append({"category_id": int(c), "bbox": [x1, y1, x2 - x1, y2 - y1],
                                     "score": float(s)})
            if max_dets and len(dets) > max_dets:
                dets = sorted(dets, key=lambda d: -d["score"])[:max_dets]
            f.write(json.dumps({"image_id": img_info["id"], "n_prompts": len(cat_ids),
                                "time_s": elapsed, "detections": dets}) + "\n")
            f.flush()
    return out_path


def load_predictions(path):
    """Returns (flat COCO results list, list of per-image times). Accepts the JSONL
    written by dump_predictions or a plain COCO results JSON list."""
    path = Path(path)
    if path.suffix == ".json":
        with open(path) as f:
            return json.load(f), []
    dets, times = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            times.append(rec.get("time_s", 0.0))
            for d in rec["detections"]:
                dets.append({"image_id": rec["image_id"], **d})
    return dets, times


# --------------------------------------------------------------------------
# COCO AP
# --------------------------------------------------------------------------

def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _coco(gt):
    from pycocotools.coco import COCO
    c = COCO()
    c.dataset = gt
    _quiet(c.createIndex)
    return c


def _remap(gt, dets, mapping, names):
    gt2 = {"images": gt["images"],
           "annotations": [{**a, "category_id": mapping[a["category_id"]]} for a in gt["annotations"]],
           "categories": [{"id": i, "name": n} for i, n in names.items()]}
    dets2 = [{**d, "category_id": mapping[d["category_id"]]} for d in dets if d["category_id"] in mapping]
    return gt2, dets2


def _mean_valid(x):
    x = x[x > -1]
    return float(x.mean()) if x.size else float("nan")


def _run_cocoeval(gt, dets, img_ids=None, cat_ids=None, max_dets=MAX_DETS, size_bins=True):
    """COCOeval (bbox) after evaluate() and accumulate(); None when there are no detections."""
    from pycocotools.cocoeval import COCOeval

    coco_gt = _coco(gt)
    img_set = set(img_ids) if img_ids is not None else None
    dets = [copy.copy(d) for d in dets if img_set is None or d["image_id"] in img_set]
    if not dets:
        return None
    coco_dt = _quiet(coco_gt.loadRes, dets)
    E = COCOeval(coco_gt, coco_dt, "bbox")
    if img_ids is not None:
        E.params.imgIds = sorted(img_ids)
    if cat_ids is not None:
        E.params.catIds = sorted(cat_ids)
    E.params.maxDets = [100, max_dets]
    ranges = AREA_RANGES if size_bins else AREA_RANGES[:1]
    E.params.areaRng = [[lo, hi] for _, lo, hi in ranges]
    E.params.areaRngLbl = [n for n, _, _ in ranges]
    _quiet(E.evaluate)
    _quiet(E.accumulate)
    return E


def coco_ap(gt, dets, img_ids=None, cat_ids=None, max_dets=MAX_DETS, size_bins=True,
            n_boot=0, seed=0):
    """Run COCOeval (bbox). Returns (summary dict, per-category dict).
    max_dets replaces COCO's default of 100, which would cap recall on xView/FAIR1M
    images with hundreds of objects. size_bins=False evaluates only the 'all' area
    range (about 5x faster). n_boot > 0 adds bootstrap samples of AP and AP50 over
    images (summary["bootstrap"]) and their 95% intervals."""
    nan = float("nan")
    E = _run_cocoeval(gt, dets, img_ids, cat_ids, max_dets, size_bins)
    if E is None:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}, {}
    ranges = AREA_RANGES if size_bins else AREA_RANGES[:1]

    P = E.eval["precision"]  # [T, R, K, A, M]
    Rc = E.eval["recall"]    # [T, K, A, M]
    iou = list(np.round(E.params.iouThrs, 2))
    t50, t75 = iou.index(0.5), iou.index(0.75)
    summary = {
        "AP": _mean_valid(P[:, :, :, 0, -1]),
        "AP50": _mean_valid(P[t50, :, :, 0, -1]),
        "AP75": _mean_valid(P[t75, :, :, 0, -1]),
        f"AR{max_dets}": _mean_valid(Rc[:, :, 0, -1]),
        "AR100": _mean_valid(Rc[:, :, 0, 0]),
    }
    for a, (name, _, _) in enumerate(ranges[1:], start=1):
        summary[f"AP50_{name}"] = _mean_valid(P[t50, :, :, a, -1])
    per_cat = {}
    for k, cid in enumerate(E.params.catIds):
        per_cat[cid] = {"AP": _mean_valid(P[:, :, k, 0, -1]), "AP50": _mean_valid(P[t50, :, k, 0, -1])}
    summary = {k: (nan if v != v else round(v, 4)) for k, v in summary.items()}
    if n_boot:
        boot = bootstrap_ap(E, n_boot=n_boot, seed=seed)
        for key in ("AP", "AP50"):
            summary[f"{key}_ci95"] = [round(float(np.percentile(boot[key], q)), 4) for q in (2.5, 97.5)]
        summary["bootstrap"] = {"n": n_boot, "seed": seed,
                                **{key: [round(float(v), 4) for v in boot[key]] for key in ("AP", "AP50")}}
    return summary, per_cat


def _boot_tables(E):
    """Per-category arrays from a finished COCOeval.evaluate(), area 'all', last maxDets.
    Detections are sorted exactly as COCOeval.accumulate sorts them."""
    p = E.params
    I, A = len(p.imgIds), len(p.areaRng)
    max_det = p.maxDets[-1]
    pos = {iid: n for n, iid in enumerate(p.imgIds)}
    tables = []
    for k in range(len(p.catIds)):
        ev = [e for e in E.evalImgs[k * A * I:k * A * I + I] if e is not None]  # area index 0
        npos = np.zeros(I)
        for e in ev:
            npos[pos[e["image_id"]]] = np.count_nonzero(np.asarray(e["gtIgnore"]) == 0)
        if not ev or npos.sum() == 0:
            continue
        scores = np.concatenate([e["dtScores"][:max_det] for e in ev])
        order = np.argsort(-scores, kind="mergesort")
        dtm = np.concatenate([e["dtMatches"][:, :max_det] for e in ev], axis=1)[:, order]
        dtig = np.concatenate([e["dtIgnore"][:, :max_det] for e in ev], axis=1)[:, order].astype(bool)
        img = np.concatenate([np.full(len(e["dtScores"][:max_det]), pos[e["image_id"]]) for e in ev])
        img = img[order].astype(int)
        tp = ((dtm != 0) & ~dtig).astype(np.float64)
        fp = ((dtm == 0) & ~dtig).astype(np.float64)
        tables.append((tp, fp, img, npos))
    return tables


def _ap_weighted_per_class(tables, w, rec_thrs, t50):
    """Per-class COCO AP and AP50 (arrays, NaN where the class has no ground truth) with images
    weighted by w (bootstrap counts). w = all ones reproduces COCOeval.accumulate exactly."""
    ap, ap50 = [], []
    R = len(rec_thrs)
    for tp, fp, img, npos in tables:
        n_gt = float(npos @ w)
        if n_gt == 0:
            ap.append(np.nan)
            ap50.append(np.nan)
            continue
        wd = w[img]
        keep = wd > 0
        prec = np.zeros((tp.shape[0], R))
        if keep.any():
            tps = np.cumsum(tp[:, keep] * wd[keep], axis=1)
            fps = np.cumsum(fp[:, keep] * wd[keep], axis=1)
            rc = tps / n_gt
            pr = tps / (tps + fps + np.spacing(1))
            pr = np.maximum.accumulate(pr[:, ::-1], axis=1)[:, ::-1]
            for t in range(tp.shape[0]):
                idx = np.searchsorted(rc[t], rec_thrs, side="left")
                ok = idx < rc.shape[1]
                prec[t, ok] = pr[t, idx[ok]]
        ap.append(prec.mean())
        ap50.append(prec[t50].mean())
    return np.array(ap), np.array(ap50)


def _ap_weighted(tables, w, rec_thrs, t50):
    """Mean AP and AP50 over the classes present under weights w (COCO's definition)."""
    ap, ap50 = _ap_weighted_per_class(tables, w, rec_thrs, t50)
    mean = lambda x: float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")
    return mean(ap), mean(ap50)


def bootstrap_ap(E, n_boot=1000, seed=0):
    """Resample images with replacement and recompute AP / AP50 from a finished COCOeval.
    The class set is held fixed: a class that no resampled image contains keeps its full-data AP.
    (Dropping it, as plain COCO averaging would, biases the mean: LAE-80C has five classes in five
    or fewer images, so about half a class is missing from each resample.) The same seed and image
    list give the same resamples for every model, so two runs' samples can be compared pairwise
    (paired_difference)."""
    tables = _boot_tables(E)
    p = E.params
    t50 = list(np.round(p.iouThrs, 2)).index(0.5)
    I = len(p.imgIds)
    full_ap, full_ap50 = _ap_weighted_per_class(tables, np.ones(I), p.recThrs, t50)
    rng = np.random.default_rng(seed)
    aps, ap50s = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, I, I), minlength=I).astype(np.float64)
        ap, ap50 = _ap_weighted_per_class(tables, w, p.recThrs, t50)
        aps[b] = np.where(np.isnan(ap), full_ap, ap).mean() if len(ap) else np.nan
        ap50s[b] = np.where(np.isnan(ap50), full_ap50, ap50).mean() if len(ap50) else np.nan
    return {"AP": aps, "AP50": ap50s}


def paired_difference(res_a, res_b, key="AP50"):
    """Difference a - b in a COCO metric with a paired-bootstrap 95% interval and two-sided p.
    Both results must come from evaluate() on the same images with the same n_boot and seed."""
    ba, bb = res_a.get("bootstrap"), res_b.get("bootstrap")
    if not ba or not bb or (ba["n"], ba["seed"]) != (bb["n"], bb["seed"]) or res_a["n_images"] != res_b["n_images"]:
        raise ValueError("both results need bootstrap samples from the same images, n_boot and seed")
    d = np.asarray(ba[key]) - np.asarray(bb[key])
    p = 2 * min(np.mean(d <= 0), np.mean(d >= 0))
    return {"diff": round(res_a["coco"][key] - res_b["coco"][key], 4),
            "ci95": [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)],
            "p": round(float(min(p, 1.0)), 4)}


# --------------------------------------------------------------------------
# Fixed-threshold analysis: matching, errors, confusion
# --------------------------------------------------------------------------

def _iou_matrix(a, b, mode="iou"):
    """a [N,4], b [M,4] in xywh. mode 'iou' or 'ioa' (intersection / area of b)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1 = a[:, 0:1], a[:, 1:2]
    ax2, ay2 = ax1 + a[:, 2:3], ay1 + a[:, 3:4]
    bx1, by1 = b[:, 0], b[:, 1]
    bx2, by2 = bx1 + b[:, 2], by1 + b[:, 3]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    area_b = (b[:, 2] * b[:, 3])[None, :]
    if mode == "ioa":
        return inter / np.clip(area_b, 1e-6, None)
    area_a = a[:, 2:3] * a[:, 3:4]
    return inter / np.clip(area_a + area_b - inter, 1e-6, None)


OUTCOMES = ("correct", "duplicate", "classification", "localization", "both", "background")


def match_detections(gt, dets, iou_fg=0.5, iou_bg=0.1):
    """One greedy pass (by score, per image) over all detections.

    Greedy matching in score order means the outcome of a detection never depends
    on lower-scoring ones, so any score threshold can be applied afterwards.
    Outcomes follow TIDE's definitions:
      correct        same class, IoU>=fg, GT not yet matched
      duplicate      same class, IoU>=fg, GT already matched
      classification other class IoU>=fg
      localization   same class bg<=IoU<fg
      both           other class bg<=IoU<fg
      background     IoU<bg with every GT
    Per GT, also records the highest-scoring detection with IoU>=fg (any class),
    used for the confusion table.
    """
    gt_by_img = defaultdict(list)
    for a in gt["annotations"]:
        gt_by_img[a["image_id"]].append(a)
    dt_by_img = defaultdict(list)
    for d in dets:
        dt_by_img[d["image_id"]].append(d)

    det_score, det_cls, det_out = [], [], []
    gt_cls, gt_best_score, gt_best_cls = [], [], []
    code = {o: i for i, o in enumerate(OUTCOMES)}

    for img_id in set(gt_by_img) | set(dt_by_img):
        g = gt_by_img.get(img_id, [])
        d = sorted(dt_by_img.get(img_id, []), key=lambda x: -x["score"])
        gb = np.array([a["bbox"] for a in g], dtype=float).reshape(-1, 4)
        gc = np.array([a["category_id"] for a in g], dtype=int)
        db = np.array([x["bbox"] for x in d], dtype=float).reshape(-1, 4)
        dc = np.array([x["category_id"] for x in d], dtype=int)
        ds = np.array([x["score"] for x in d], dtype=float)
        iou = _iou_matrix(db, gb)
        matched = np.zeros(len(g), dtype=bool)
        for i in range(len(d)):
            row = iou[i] if len(g) else np.zeros(0)
            same = gc == dc[i]
            fg_same = same & (row >= iou_fg)
            if fg_same.any():
                free = fg_same & ~matched
                if free.any():
                    j = int(np.argmax(np.where(free, row, -1)))
                    matched[j] = True
                    out = "correct"
                else:
                    out = "duplicate"
            elif ((~same) & (row >= iou_fg)).any():
                out = "classification"
            elif (same & (row >= iou_bg)).any():
                out = "localization"
            elif (row >= iou_bg).any():
                out = "both"
            else:
                out = "background"
            det_out.append(code[out])
        det_score.extend(ds.tolist())
        det_cls.extend(dc.tolist())
        # Per-GT best overlapping detection (dets are score-sorted, so first hit is best).
        for j in range(len(g)):
            hits = np.nonzero(iou[:, j] >= iou_fg)[0] if len(d) else []
            gt_cls.append(int(gc[j]))
            if len(hits):
                gt_best_score.append(float(ds[hits[0]]))
                gt_best_cls.append(int(dc[hits[0]]))
            else:
                gt_best_score.append(-1.0)
                gt_best_cls.append(-1)

    return {
        "det_score": np.array(det_score), "det_cls": np.array(det_cls, dtype=int),
        "det_out": np.array(det_out, dtype=int), "gt_cls": np.array(gt_cls, dtype=int),
        "gt_best_score": np.array(gt_best_score), "gt_best_cls": np.array(gt_best_cls, dtype=int),
    }


def threshold_metrics(m, score_thr):
    """Micro/macro P, R, F1 and error counts at one score threshold (IoU 0.5)."""
    keep = m["det_score"] >= score_thr
    out = m["det_out"][keep]
    counts = {o: int((out == i).sum()) for i, o in enumerate(OUTCOMES)}
    tp = counts["correct"]
    fp = int(keep.sum()) - tp
    n_gt = len(m["gt_cls"])
    fn = n_gt - tp
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / n_gt if n_gt else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    # Macro F1 over classes that have GT.
    f1s = []
    dcls = m["det_cls"][keep]
    for c in np.unique(m["gt_cls"]):
        ctp = int(((dcls == c) & (out == 0)).sum())
        cfp = int((dcls == c).sum()) - ctp
        cg = int((m["gt_cls"] == c).sum())
        cp = ctp / (ctp + cfp) if ctp + cfp else 0.0
        cr = ctp / cg
        f1s.append(2 * cp * cr / (cp + cr) if cp + cr else 0.0)
    return {"score_thr": round(float(score_thr), 4), "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "macro_f1": round(float(np.mean(f1s)), 4) if f1s else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "errors": {**counts, "missed_gt": fn}}


def max_f1(m):
    """Best micro F1 over all score thresholds: a fair operating point per model."""
    if len(m["det_score"]) == 0:
        return threshold_metrics(m, 1.0)
    order = np.argsort(-m["det_score"], kind="stable")
    tp = np.cumsum(m["det_out"][order] == 0)
    n = np.arange(1, len(order) + 1)
    p, r = tp / n, tp / max(len(m["gt_cls"]), 1)
    f1 = np.where(p + r > 0, 2 * p * r / np.clip(p + r, 1e-12, None), 0)
    # Only thresholds at the boundary between distinct scores are reachable.
    s = m["det_score"][order]
    valid = np.append(s[1:] != s[:-1], True)
    best = int(np.argmax(np.where(valid, f1, -1)))
    return threshold_metrics(m, s[best])


def confusion(m, score_thr, names):
    """GT-centric confusion: for each GT, the label of the highest-scoring detection
    overlapping it (IoU>=0.5), or 'missed'. Returns (rows, top off-diagonal pairs)."""
    pred = np.where(m["gt_best_score"] >= score_thr, m["gt_best_cls"], -1)
    cnt = Counter(zip(m["gt_cls"].tolist(), pred.tolist()))
    n_per_gt = Counter(m["gt_cls"].tolist())
    rows = [{"gt": names.get(g, g), "pred": names.get(p, "missed") if p != -1 else "missed",
             "count": c, "frac_of_gt": round(c / n_per_gt[g], 4)}
            for (g, p), c in sorted(cnt.items(), key=lambda kv: -kv[1])]
    top = [r for r in rows if r["pred"] not in ("missed", r["gt"])][:20]
    return rows, top


# --------------------------------------------------------------------------
# The paper's original metric, ported from evaluate_detections_ioa
# --------------------------------------------------------------------------

def legacy_ioa_f1(gt, dets, score_thr, ioa_thr=0.7):
    """Faithful port of the notebook's IoA@0.7 matching (intersection / GT area,
    each prediction checks only its best GT, duplicates are dropped rather than
    counted as false positives). Kept only for comparison with the paper."""
    gt_by_img = defaultdict(lambda: defaultdict(list))
    for a in gt["annotations"]:
        if a["bbox"][2] > 0 and a["bbox"][3] > 0:
            gt_by_img[a["image_id"]][a["category_id"]].append(a["bbox"])
    dt_by_img = defaultdict(lambda: defaultdict(list))
    for d in dets:
        if d["score"] >= score_thr and d["bbox"][2] > 0 and d["bbox"][3] > 0:
            dt_by_img[d["image_id"]][d["category_id"]].append((d["bbox"], d["score"]))
    tp = fp = fn = 0
    for img_id, gcats in gt_by_img.items():
        pcats = dt_by_img.get(img_id, {})
        for cid, gboxes in gcats.items():
            preds = sorted(pcats.get(cid, []), key=lambda x: -x[1])
            if not preds:
                fn += len(gboxes)
                continue
            ioa = _iou_matrix(np.array([p[0] for p in preds]), np.array(gboxes), mode="ioa")
            used = set()
            for i in range(len(preds)):
                j = int(np.argsort(-ioa[i], kind="stable")[0])
                if ioa[i, j] < ioa_thr:
                    fp += 1
                elif j not in used:
                    used.add(j)
                    tp += 1
                # else: duplicate, silently dropped (as in the notebook)
            fn += len(gboxes) - len(used)
        for cid, preds in pcats.items():
            if cid not in gcats:
                fp += len(preds)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"score_thr": score_thr, "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def full_image_baseline(gt):
    """No model: one whole-image box per class present in each image (oracle labels).
    Useful as a sanity floor; it scores well under the IoA metric."""
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
    seen = {(a["image_id"], a["category_id"]) for a in gt["annotations"]}
    return [{"image_id": i, "category_id": c, "bbox": [0.0, 0.0, float(sizes[i][0]), float(sizes[i][1])],
             "score": 1.0} for i, c in sorted(seen)]


# --------------------------------------------------------------------------
# Full report
# --------------------------------------------------------------------------

def evaluate(gt, dets, times=None, score_thr=0.3, max_dets=MAX_DETS,
             per_source=True, agnostic=True, superclass=True, n_boot=1000, seed=0):
    names = {c["id"]: c["name"] for c in gt["categories"]}
    img_src = {im["id"]: source_of(im["file_name"]) for im in gt["images"]}
    cat_src = {}
    for a in gt["annotations"]:
        cat_src.setdefault(a["category_id"], img_src[a["image_id"]])
    n_gt = Counter(a["category_id"] for a in gt["annotations"])

    dets = cap_per_image(dets, max_dets)  # same cap for every model and metric
    res = {"eval_version": EVAL_VERSION, "max_dets": max_dets,
           "n_images": len(gt["images"]), "n_dets": len(dets)}
    if times:
        res["mean_time_s"] = round(float(np.mean(times)), 4)
        res["fps"] = round(1.0 / float(np.mean(times)), 2) if np.mean(times) > 0 else None

    res["coco"], per_cat = coco_ap(gt, dets, max_dets=max_dets, n_boot=n_boot, seed=seed)
    if "bootstrap" in res["coco"]:
        res["bootstrap"] = res["coco"].pop("bootstrap")
    res["per_class"] = [{"id": int(c), "name": names[c], "source": cat_src.get(c), "n_gt": n_gt[c],
                         "AP": round(v["AP"], 4), "AP50": round(v["AP50"], 4)}
                        for c, v in sorted(per_cat.items())]
    if agnostic:
        g2, d2 = _remap(gt, dets, {c: 1 for c in names}, {1: "object"})
        res["coco_class_agnostic"], _ = coco_ap(g2, d2, max_dets=max_dets, size_bins=False)
    if superclass:
        g2, d2 = _remap(gt, dets, CAT_TO_SUPER, {i + 1: n for i, n in enumerate(SUPERCLASSES)})
        res["coco_superclass"], _ = coco_ap(g2, d2, max_dets=max_dets, size_bins=False)
    if per_source:
        vocab = source_vocabularies(gt)
        res["per_source"] = {}
        for s in SOURCES:
            ids = [i for i, v in img_src.items() if v == s]
            if ids:
                summ, _ = coco_ap(gt, dets, img_ids=ids, cat_ids=vocab[s], max_dets=max_dets,
                                  size_bins=False)
                res["per_source"][s] = {"n_images": len(ids), "n_classes": len(vocab[s]), **summ}

    m = match_detections(gt, dets)
    res["at_max_f1"] = max_f1(m)
    res["at_score_thr"] = threshold_metrics(m, score_thr)
    res["confusion_rows"], res["top_confusions"] = confusion(m, res["at_max_f1"]["score_thr"], names)
    res["legacy_ioa_f1"] = legacy_ioa_f1(gt, dets, score_thr)
    return res


def _json_default(o):
    """Let json.dumps handle numpy scalars/arrays (pycocotools returns numpy ids and floats)."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def write_report(results: dict, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, r in results.items():
        (out / f"{name}.json").write_text(json.dumps(r, indent=2, default=_json_default))
        with open(out / f"{name}_per_class.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id", "name", "source", "n_gt", "AP", "AP50"])
            w.writeheader()
            w.writerows(r["per_class"])
        with open(out / f"{name}_confusion.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["gt", "pred", "count", "frac_of_gt"])
            w.writeheader()
            w.writerows(r["confusion_rows"])

    def g(d, *ks):
        for k in ks:
            d = d.get(k, {}) if isinstance(d, dict) else {}
        return d if d != {} else ""

    def ci(r, key):
        v = g(r, "coco", f"{key}_ci95")
        return f"{v[0]}\u2013{v[1]}" if v else ""

    lines = ["| run | AP | AP 95% CI | AP50 | AP50 95% CI | AP75 | AP50 tiny | AP50 small | agnostic AP50 "
             "| superclass AP50 | max-F1 | @thr | legacy IoA F1 | FPS |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in results.items():
        lines.append("| " + " | ".join(str(x) for x in [
            name, g(r, "coco", "AP"), ci(r, "AP"), g(r, "coco", "AP50"), ci(r, "AP50"), g(r, "coco", "AP75"),
            g(r, "coco", "AP50_tiny"), g(r, "coco", "AP50_small"),
            g(r, "coco_class_agnostic", "AP50"), g(r, "coco_superclass", "AP50"),
            g(r, "at_max_f1", "f1"), g(r, "at_max_f1", "score_thr"),
            g(r, "legacy_ioa_f1", "f1"), r.get("fps", "")]) + " |")
    lines += ["", "Per-source AP50 (each source evaluated on its own images and class list):", "",
              "| run | " + " | ".join(SOURCES) + " |", "|---|" + "---|" * len(SOURCES)]
    for name, r in results.items():
        lines.append("| " + name + " | " + " | ".join(
            str(g(r, "per_source", s, "AP50")) for s in SOURCES) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    return out / "summary.md"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, help="LAE-80C-benchmark.json")
    ap.add_argument("--pred", action="append", default=[],
                    help="name=path to a .jsonl from dump_predictions or a COCO results .json (repeatable)")
    ap.add_argument("--out", default="eval_coco")
    ap.add_argument("--score-thr", type=float, default=0.3,
                    help="threshold for the fixed-threshold and legacy metrics (max-F1 is reported too)")
    ap.add_argument("--max-dets", type=int, default=MAX_DETS,
                    help="detections kept per image across classes (default %(default)s)")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for CIs (0 = off)")
    ap.add_argument("--sanity", action="store_true", help="also score the no-model full-image baseline")
    ap.add_argument("--fast", action="store_true", help="skip per-source, agnostic and superclass AP")
    args = ap.parse_args(argv)

    gt = load_gt(args.gt)
    runs = {}
    for spec in args.pred:
        name, _, path = spec.partition("=") if "=" in spec else (Path(spec).stem, "", spec)
        runs[name] = load_predictions(path)
    if args.sanity:
        runs["full_image_baseline"] = (full_image_baseline(gt), [])
    if not runs:
        ap.error("nothing to evaluate: pass --pred and/or --sanity")

    results = {}
    for name, (dets, times) in runs.items():
        print(f"evaluating {name} ({len(dets)} detections)...", flush=True)
        results[name] = evaluate(gt, dets, times, score_thr=args.score_thr, max_dets=args.max_dets,
                                 per_source=not args.fast, agnostic=not args.fast, superclass=not args.fast,
                                 n_boot=args.n_boot)
    summary = write_report(results, args.out)
    print(summary.read_text())


if __name__ == "__main__":
    main()
