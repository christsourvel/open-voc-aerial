"""Tests for ovd_eval.py on synthetic data (no dataset or models needed).

    .venv/bin/python -m pytest tests -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ovd_eval as oe  # noqa: E402


def synthetic(n_img=40, n_cat=4, seed=0):
    """Ground truth plus noisy detections: jittered true boxes, wrong classes, false positives."""
    rng = np.random.default_rng(seed)
    images = [{"id": i + 1, "file_name": f"{i + 1:04d}.jpg", "width": 800, "height": 800} for i in range(n_img)]
    cats = [{"id": c + 1, "name": f"c{c + 1}"} for c in range(n_cat)]
    anns, dets = [], []
    for im in images:
        for _ in range(rng.integers(1, 8)):
            w, h = rng.uniform(8, 120, 2)
            x, y = rng.uniform(0, 800 - 120, 2)
            c = int(rng.integers(1, n_cat + 1))
            anns.append({"id": len(anns) + 1, "image_id": im["id"], "category_id": c,
                         "bbox": [x, y, w, h], "area": w * h, "iscrowd": 0})
            if rng.random() < 0.8:  # detected, with jitter and sometimes the wrong class
                j = rng.normal(0, 0.15 * min(w, h), 4)
                cc = c if rng.random() < 0.8 else int(rng.integers(1, n_cat + 1))
                dets.append({"image_id": im["id"], "category_id": cc, "score": float(rng.random()),
                             "bbox": [x + j[0], y + j[1], max(2, w + j[2]), max(2, h + j[3])]})
        for _ in range(rng.integers(0, 4)):  # background false positives
            dets.append({"image_id": im["id"], "category_id": int(rng.integers(1, n_cat + 1)),
                         "score": float(rng.random()) * 0.7,
                         "bbox": list(rng.uniform(0, 600, 2)) + list(rng.uniform(10, 100, 2))})
    return {"images": images, "annotations": anns, "categories": cats}, dets


def test_weighted_ap_reproduces_cocoeval():
    gt, dets = synthetic()
    E = oe._run_cocoeval(gt, dets, size_bins=False)
    P = E.eval["precision"][:, :, :, 0, -1]
    t50 = list(np.round(E.params.iouThrs, 2)).index(0.5)
    ap, ap50 = oe._ap_weighted(oe._boot_tables(E), np.ones(len(gt["images"])), E.params.recThrs, t50)
    assert ap == pytest.approx(oe._mean_valid(P), abs=1e-12)
    assert ap50 == pytest.approx(oe._mean_valid(P[t50]), abs=1e-12)


def test_bootstrap_weights_equal_duplicated_images():
    """A resample with counts w must score exactly like a dataset with each image repeated w times."""
    gt, dets = synthetic(seed=1)
    E = oe._run_cocoeval(gt, dets, size_bins=False)
    t50 = list(np.round(E.params.iouThrs, 2)).index(0.5)
    rng = np.random.default_rng(3)
    I = len(gt["images"])
    w = np.bincount(rng.integers(0, I, I), minlength=I).astype(float)
    ap_w, ap50_w = oe._ap_weighted(oe._boot_tables(E), w, E.params.recThrs, t50)

    images, anns, dets2 = [], [], []
    for im, count in zip(E.params.imgIds, w.astype(int)):
        for r in range(count):
            new_id = len(images) + 1
            images.append({"id": new_id, "file_name": f"{new_id}.jpg", "width": 800, "height": 800})
            anns += [{**a, "id": len(anns) + n + 1, "image_id": new_id}
                     for n, a in enumerate(a for a in gt["annotations"] if a["image_id"] == im)]
            dets2 += [{**d, "image_id": new_id} for d in dets if d["image_id"] == im]
    E2 = oe._run_cocoeval({**gt, "images": images, "annotations": anns}, dets2, size_bins=False)
    P2 = E2.eval["precision"][:, :, :, 0, -1]
    assert ap_w == pytest.approx(oe._mean_valid(P2), abs=1e-9)
    assert ap50_w == pytest.approx(oe._mean_valid(P2[t50]), abs=1e-9)


def test_perfect_predictions_and_ci():
    gt, _ = synthetic(seed=2)
    perfect = [{"image_id": a["image_id"], "category_id": a["category_id"], "bbox": a["bbox"], "score": 1.0}
               for a in gt["annotations"]]
    summary, _ = oe.coco_ap(gt, perfect, size_bins=False, n_boot=50)
    assert summary["AP"] == pytest.approx(1.0) and summary["AP50_ci95"] == [1.0, 1.0]


def test_cap_per_image_keeps_top_scores():
    dets = [{"image_id": 1, "category_id": 1, "bbox": [0, 0, 1, 1], "score": s / 10} for s in range(10)]
    dets += [{"image_id": 2, "category_id": 1, "bbox": [0, 0, 1, 1], "score": 0.5}]
    kept = oe.cap_per_image(dets, 3)
    assert sorted(d["score"] for d in kept if d["image_id"] == 1) == [0.7, 0.8, 0.9]
    assert sum(d["image_id"] == 2 for d in kept) == 1


def test_evaluate_ci_and_paired_difference():
    gt, dets = synthetic(seed=4)
    a = oe.evaluate(gt, dets, per_source=False, agnostic=False, superclass=False, n_boot=200)
    lo, hi = a["coco"]["AP50_ci95"]
    assert lo <= a["coco"]["AP50"] <= hi
    same = oe.paired_difference(a, a)
    assert same["diff"] == 0 and same["p"] == 1.0
    worse = oe.evaluate(gt, [d for i, d in enumerate(dets) if i % 3], per_source=False, agnostic=False,
                        superclass=False, n_boot=200)
    d = oe.paired_difference(a, worse)
    assert d["diff"] > 0 and d["ci95"][0] > 0 and d["p"] < 0.05


def test_bootstrap_not_biased_by_rare_classes():
    """A class in a single image with AP 0 is missing from ~37% of resamples. Dropping it there would push
    the bootstrap distribution above the point estimate; holding the class set fixed must not."""
    gt, dets = synthetic(n_img=60, seed=5)
    rare = {"id": 99, "name": "rare"}
    gt["categories"].append(rare)
    gt["annotations"].append({"id": 10**6, "image_id": 1, "category_id": 99, "bbox": [10, 10, 30, 30],
                              "area": 900, "iscrowd": 0})  # never detected -> AP 0
    summary, _ = oe.coco_ap(gt, dets, size_bins=False, n_boot=400)
    boot = np.array(summary["bootstrap"]["AP50"])
    assert abs(np.median(boot) - summary["AP50"]) < 0.01
