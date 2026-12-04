# Do Open-Vocabulary Detectors Transfer to Aerial Imagery? A Comparative Evaluation

Evaluation framework for open vocabulary object detection models on aerial imagery.

## Overview

This project evaluates multiple state-of-the-art open vocabulary detection (OVD) models on aerial and remote sensing datasets. It includes model comparisons, performance metrics, and visualization of detection results.

## Paper

A preprint of the associated paper is included in this repository.

## Running the evaluation

Requires Python 3.15 with `torch`, `transformers>=4.55`, `ultralytics`, `pycocotools` (see the notebook's first cell). Runs on Apple Silicon (MPS), CUDA or CPU.

1. **Collect predictions.** `ovd_aerial.ipynb` saves raw detections for each model and prompting mode (oracle, per-source, global) to `preds/*.jsonl`. To run it headless, for example overnight:

   ```
   caffeinate -i .venv/bin/python run_notebook.py --runs yoloworld,yoloe26
   .venv/bin/python run_notebook.py --list   # available runs
   ```

   Interrupted runs resume where they stopped. SAM 3 needs a Hugging Face login with access to `facebook/sam3`.

   On Kaggle (2× T4), import `kaggle_driver.ipynb`: it clones this branch and runs one model list per GPU, then saves `preds/` as the notebook's output. To resume, attach that output to the next session.

2. **Score them.** The notebook's last cell (or `python ovd_eval.py --gt LAE-80C-benchmark.json --pred name=preds/x.jsonl --out eval_coco --sanity`) reports:
   - COCO AP, AP50 and AP75 with bootstrap 95% confidence intervals, and AP by object size;
   - class-agnostic, superclass and per-source AP;
   - max-F1, TIDE-style error counts and a confusion table;
   - the v1 paper's IoA@0.7 F1, for comparison.

   Every model keeps at most 1,000 detections per image. `ovd_eval.paired_difference()` tests whether two runs differ.

3. **Tests:** `.venv/bin/python -m pytest tests -q`
