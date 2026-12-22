#!/usr/bin/env python3
"""Download real Kaggle crowd datasets and train/benchmark CrowdPulse models.

Datasets (downloaded via kagglehub, no private API keys committed):
  1. masum1834e/public-transport-crowd-counting
     - 285 real unstaged crowd images with 8,310 YOLO-format head boxes (class 0).
     - Used to fine-tune YOLOv8n -> data/models/crowdpulse_kaggle_yolov8n.pt
  2. chaozhuang/mall-dataset
     - 2,000 real CCTV webcam frames with 62,315+ pedestrian annotations + ROI/perspective map.
     - Used to train & evaluate crowd-count calibration models (Ridge, RandomForest,
       GradientBoosting) on real CV + YOLOv8n features with a strict chronological split
       -> data/models/mall_count_calibrator.joblib

Outputs:
  - data/models/crowdpulse_kaggle_yolov8n.pt
  - data/models/mall_count_calibrator.joblib
  - reports/kaggle_training_report.json
  - data/outputs/kaggle_yolo_predictions.jpg
  - data/outputs/kaggle_mall_predictions.jpg
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time

import cv2
import joblib
import numpy as np
import scipy.io as sio
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    CUSTOM_YOLO_MODEL_PATH,
    KAGGLE_DIR,
    MALL_CALIBRATOR_PATH,
    MODELS_DIR,
    OUTPUTS_DIR,
    REPORTS_DIR,
    TRAINING_REPORT_PATH,
    YOLO_MODEL_NAME,
)

PT_SLUG = "masum1834e/public-transport-crowd-counting"
MALL_SLUG = "chaozhuang/mall-dataset"

FEATURE_NAMES = [
    "yolo_count",
    "yolo_conf_sum",
    "yolo_area_ratio",
    "yolo_persp_sum",
    "fg_ratio",
    "fg_persp_sum",
    "fg_bottom_ratio",
    "fg_top_ratio",
    "edge_ratio",
    "edge_persp_sum",
    "grad_energy",
    "blob_count",
]


def _group_key(stem: str) -> str:
    """Group video frames from the same clip together to prevent train/val leakage."""
    m = re.match(r"^(bus_\d+)", stem)
    if m:
        return m.group(1)
    return stem


def prepare_yolo_dataset(src_root: Path, out_dir: Path, val_ratio: float = 0.2, seed: int = 42) -> dict:
    """Create a leak-free grouped train/val split in Ultralytics YOLO format."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    img_dir = src_root / "images"
    lbl_dir = src_root / "labels"

    groups: dict[str, list[Path]] = {}
    total_boxes = 0
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        lines = [ln.strip() for ln in lbl_path.read_text().splitlines() if ln.strip()]
        total_boxes += len(lines)
        gk = _group_key(img_path.stem)
        groups.setdefault(gk, []).append(img_path)

    rng = random.Random(seed)
    group_keys = sorted(groups.keys())
    rng.shuffle(group_keys)

    target_val = max(1, int(sum(len(v) for v in groups.values()) * val_ratio))
    val_keys: set[str] = set()
    val_count = 0
    for gk in group_keys:
        if val_count >= target_val:
            break
        val_keys.add(gk)
        val_count += len(groups[gk])

    split_counts = {"train": 0, "val": 0}
    split_boxes = {"train": 0, "val": 0}
    for gk, paths in groups.items():
        split = "val" if gk in val_keys else "train"
        for img_path in paths:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            shutil.copy2(img_path, out_dir / "images" / split / img_path.name)
            shutil.copy2(lbl_path, out_dir / "labels" / split / lbl_path.name)
            split_counts[split] += 1
            split_boxes[split] += sum(1 for ln in lbl_path.read_text().splitlines() if ln.strip())

    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: 1\n"
        f"names: ['person_head']\n"
    )
    return {
        "dataset_yaml": str(yaml_path),
        "total_images": split_counts["train"] + split_counts["val"],
        "total_boxes": total_boxes,
        "train_images": split_counts["train"],
        "val_images": split_counts["val"],
        "train_boxes": split_boxes["train"],
        "val_boxes": split_boxes["val"],
        "groups_total": len(group_keys),
        "groups_val": len(val_keys),
    }


def _eval_yolo_count_mae(model, val_img_dir: Path, val_lbl_dir: Path, conf: float = 0.25, imgsz: int = 416) -> dict:
    """Measure detection count MAE/RMSE on validation split against YOLO ground-truth box counts."""
    y_true, y_pred = [], []
    for img_path in sorted(val_img_dir.glob("*.jpg")):
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        gt = sum(1 for ln in lbl_path.read_text().splitlines() if ln.strip())
        res = model.predict(str(img_path), classes=[0], conf=conf, imgsz=imgsz, max_det=200, verbose=False)
        pred = len(res[0].boxes) if res and res[0].boxes is not None else 0
        y_true.append(gt)
        y_pred.append(pred)
    y_true_arr = np.asarray(y_true, dtype=np.float64)
    y_pred_arr = np.asarray(y_pred, dtype=np.float64)
    return {
        "count_mae": round(float(mean_absolute_error(y_true_arr, y_pred_arr)), 2),
        "count_rmse": round(float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))), 2),
        "mean_gt_count": round(float(y_true_arr.mean()), 2),
        "mean_pred_count": round(float(y_pred_arr.mean()), 2),
    }


def _render_yolo_comparison_panel(base_model, ft_model, val_img_dir: Path, val_lbl_dir: Path, out_path: Path, imgsz: int = 416) -> None:
    """Save side-by-side comparison of pretrained YOLOv8n vs Kaggle fine-tuned YOLOv8n on 2 val frames."""
    imgs = sorted(val_img_dir.glob("*.jpg"))
    # Pick one IMG_* and one bus_* frame if available
    img_pick = [p for p in imgs if p.stem.startswith("IMG_")]
    bus_pick = [p for p in imgs if p.stem.startswith("bus_")]
    picks = []
    if img_pick:
        picks.append(img_pick[len(img_pick) // 2])
    if bus_pick:
        picks.append(bus_pick[len(bus_pick) // 2])
    if len(picks) < 2 and len(imgs) >= 2:
        picks = imgs[:2]

    rows = []
    tw, th = 560, 360
    for ip in picks[:2]:
        gt_lines = [ln.strip() for ln in (val_lbl_dir / f"{ip.stem}.txt").read_text().splitlines() if ln.strip()]
        gt_n = len(gt_lines)
        frame = cv2.imread(str(ip))
        if frame is None:
            continue

        b_res = base_model.predict(frame, classes=[0], conf=0.25, imgsz=imgsz, max_det=200, verbose=False)[0]
        f_res = ft_model.predict(frame, classes=[0], conf=0.25, imgsz=imgsz, max_det=200, verbose=False)[0]

        def _draw(img, boxes, title, color):
            canvas = img.copy()
            if boxes is not None:
                for xyxy in boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = map(int, xyxy[:4])
                    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            canvas = cv2.resize(canvas, (tw, th))
            cv2.rectangle(canvas, (0, 0), (tw, 36), (10, 15, 28), -1)
            cv2.putText(canvas, title, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 248, 255), 2, cv2.LINE_AA)
            return canvas

        n_b = len(b_res.boxes) if b_res.boxes is not None else 0
        n_f = len(f_res.boxes) if f_res.boxes is not None else 0
        left = _draw(frame, b_res.boxes, f"Baseline YOLOv8n | Det: {n_b}  (GT: {gt_n})", (0, 165, 255))
        right = _draw(frame, f_res.boxes, f"Kaggle Fine-Tuned | Det: {n_f}  (GT: {gt_n})", (255, 229, 0))
        gap = np.full((th, 8, 3), 18, dtype=np.uint8)
        rows.append(np.hstack([left, gap, right]))

    if rows:
        header = np.full((48, rows[0].shape[1], 3), (10, 15, 28), dtype=np.uint8)
        cv2.putText(
            header,
            "CrowdPulse | Kaggle Public Transport Crowd Dataset: Baseline vs Fine-Tuned YOLOv8n",
            (16, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (255, 229, 0),
            2,
            cv2.LINE_AA,
        )
        vgap = np.full((8, rows[0].shape[1], 3), 18, dtype=np.uint8)
        grid = np.vstack([header] + [x for r in rows for x in (vgap, r)])
        cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def train_yolo_on_kaggle(pt_root: Path, epochs: int = 8, imgsz: int = 416) -> dict:
    """Fine-tune YOLOv8n on the Kaggle public-transport crowd head dataset."""
    from ultralytics import YOLO

    t0 = time.time()
    yolo_ds_dir = KAGGLE_DIR / "yolo_crowd_ds"
    split_info = prepare_yolo_dataset(pt_root, yolo_ds_dir, val_ratio=0.2, seed=42)
    print(f"[YOLO] Split ready: {split_info['train_images']} train / {split_info['val_images']} val ({split_info['total_boxes']} boxes)")

    base_weights = BASE_DIR / YOLO_MODEL_NAME
    if not base_weights.exists():
        base_weights = Path(YOLO_MODEL_NAME)
    base_model = YOLO(str(base_weights))

    val_img_dir = yolo_ds_dir / "images" / "val"
    val_lbl_dir = yolo_ds_dir / "labels" / "val"
    print("[YOLO] Evaluating pretrained COCO baseline on Kaggle val split...")
    base_metrics = base_model.val(data=split_info["dataset_yaml"], imgsz=imgsz, batch=16, workers=2, device="cpu", plots=False, verbose=False)
    base_count_stats = _eval_yolo_count_mae(base_model, val_img_dir, val_lbl_dir, conf=0.25, imgsz=imgsz)

    print(f"[YOLO] Fine-tuning YOLOv8n for {epochs} epochs @ imgsz={imgsz} on CPU...")
    run_project = KAGGLE_DIR / "yolo_runs"
    run_name = "crowdpulse_kaggle_yolov8n"
    train_model = YOLO(str(base_weights))
    train_model.train(
        data=split_info["dataset_yaml"],
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        workers=2,
        device="cpu",
        patience=6,
        cos_lr=True,
        seed=42,
        plots=False,
        project=str(run_project),
        name=run_name,
        exist_ok=True,
        verbose=False,
    )

    best_pt = run_project / run_name / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed without producing {best_pt}")
    shutil.copy2(best_pt, CUSTOM_YOLO_MODEL_PATH)

    ft_model = YOLO(str(CUSTOM_YOLO_MODEL_PATH))
    ft_metrics = ft_model.val(data=split_info["dataset_yaml"], imgsz=imgsz, batch=16, workers=2, device="cpu", plots=False, verbose=False)
    ft_count_stats = _eval_yolo_count_mae(ft_model, val_img_dir, val_lbl_dir, conf=0.25, imgsz=imgsz)

    comp_out = OUTPUTS_DIR / "kaggle_yolo_predictions.jpg"
    _render_yolo_comparison_panel(base_model, ft_model, val_img_dir, val_lbl_dir, comp_out, imgsz=imgsz)

    elapsed = round(time.time() - t0, 1)
    result = {
        "dataset_slug": PT_SLUG,
        "output_weights": str(CUSTOM_YOLO_MODEL_PATH),
        "weights_size_mb": round(CUSTOM_YOLO_MODEL_PATH.stat().st_size / (1024 * 1024), 2),
        "epochs": epochs,
        "imgsz": imgsz,
        "elapsed_sec": elapsed,
        "split": split_info,
        "baseline_coco": {
            "precision": round(float(base_metrics.box.mp), 4),
            "recall": round(float(base_metrics.box.mr), 4),
            "map50": round(float(base_metrics.box.map50), 4),
            "map50_95": round(float(base_metrics.box.map), 4),
            **base_count_stats,
        },
        "finetuned_kaggle": {
            "precision": round(float(ft_metrics.box.mp), 4),
            "recall": round(float(ft_metrics.box.mr), 4),
            "map50": round(float(ft_metrics.box.map50), 4),
            "map50_95": round(float(ft_metrics.box.map), 4),
            **ft_count_stats,
        },
        "comparison_image": str(comp_out),
    }
    print(f"[YOLO] DONE in {elapsed}s | mAP50: {result['baseline_coco']['map50']:.3f} -> {result['finetuned_kaggle']['map50']:.3f} | MAE: {base_count_stats['count_mae']} -> {ft_count_stats['count_mae']}")
    return result


def _extract_mall_features(
    frame_bgr: np.ndarray,
    roi_mask: np.ndarray,
    pmap: np.ndarray,
    bg_median: np.ndarray,
    yolo_model,
    conf: float = 0.20,
    imgsz: int = 640,
) -> tuple[list[float], list[tuple[int, int, int, int]]]:
    """Extract CV + perspective-weighted + YOLOv8n features from a single Mall CCTV frame."""
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    # YOLOv8n person detection features
    res = yolo_model.predict(frame_bgr, classes=[0], conf=conf, imgsz=imgsz, max_det=150, verbose=False)
    boxes_xyxy: list[tuple[int, int, int, int]] = []
    yolo_count = 0.0
    yolo_conf_sum = 0.0
    yolo_area_sum = 0.0
    yolo_persp_sum = 0.0
    if res and res[0].boxes is not None and len(res[0].boxes) > 0:
        xyxy_arr = res[0].boxes.xyxy.cpu().numpy()
        conf_arr = res[0].boxes.conf.cpu().numpy()
        for b, c in zip(xyxy_arr, conf_arr):
            x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
            cx = int(np.clip((x1 + x2) * 0.5, 0, w - 1))
            fy = int(np.clip(y2, 0, h - 1))
            if roi_mask[fy, cx] == 0:
                continue
            boxes_xyxy.append((x1, y1, x2, y2))
            yolo_count += 1.0
            yolo_conf_sum += float(c)
            yolo_area_sum += float(max(0, x2 - x1) * max(0, y2 - y1))
            yolo_persp_sum += float(pmap[fy, cx])

    roi_area = float(max(1, roi_mask.sum()))
    yolo_area_ratio = yolo_area_sum / roi_area

    # Foreground mask via median background subtraction
    diff = cv2.absdiff(frame_bgr, bg_median)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    fg = ((diff_gray > 24).astype(np.uint8) & roi_mask)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    fg_ratio = float(fg.sum()) / roi_area
    fg_persp_sum = float((fg * pmap).sum()) / 1000.0
    mid_y = h // 2
    bottom_area = float(max(1, roi_mask[mid_y:, :].sum()))
    top_area = float(max(1, roi_mask[:mid_y, :].sum()))
    fg_bottom_ratio = float(fg[mid_y:, :].sum()) / bottom_area
    fg_top_ratio = float(fg[:mid_y, :].sum()) / top_area

    # Edges & gradient energy restricted to foreground inside ROI
    edges = cv2.Canny(gray, 70, 160)
    fg_edges = ((edges > 0) & (fg > 0)).astype(np.float32)
    edge_ratio = float(fg_edges.sum()) / roi_area
    edge_persp_sum = float((fg_edges * pmap).sum()) / 1000.0

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    grad_energy = float((mag * fg).sum()) / roi_area

    # Connected foreground blob count (rough crowd cluster proxy)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    blob_count = float(sum(1 for i in range(1, n_labels) if stats[i, cv2.CC_STAT_AREA] >= 65))

    feats = [
        yolo_count,
        yolo_conf_sum,
        yolo_area_ratio,
        yolo_persp_sum,
        fg_ratio,
        fg_persp_sum,
        fg_bottom_ratio,
        fg_top_ratio,
        edge_ratio,
        edge_persp_sum,
        grad_energy,
        blob_count,
    ]
    return feats, boxes_xyxy


def _render_mall_eval_panel(frame_bgr: np.ndarray, boxes: list[tuple[int, int, int, int]], gt_n: int, yolo_n: int, pred_n: float, model_name: str, out_path: Path) -> None:
    canvas = frame_bgr.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 229, 255), 2)
    canvas = cv2.resize(canvas, (800, 560))
    cv2.rectangle(canvas, (0, 0), (800, 74), (10, 15, 28), -1)
    cv2.putText(canvas, "CrowdPulse | Kaggle Mall Dataset (Held-Out Test Frame)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 229, 0), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Ground Truth: {gt_n}   |   Raw YOLOv8n: {yolo_n}   |   {model_name} Calibrated: {pred_n:.1f}",
        (16, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (226, 232, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def train_mall_calibrator(mall_root: Path, stride: int = 4) -> dict:
    """Train & benchmark crowd-count calibrators on the Kaggle Mall CCTV dataset."""
    from ultralytics import YOLO

    t0 = time.time()
    frames_dir = mall_root / "frames" / "frames"
    gt = sio.loadmat(str(mall_root / "mall_gt.mat"))
    counts = gt["count"].ravel().astype(np.float64)
    roi_mat = sio.loadmat(str(mall_root / "perspective_roi.mat"))
    roi_mask = (roi_mat["roi"][0, 0]["mask"] > 0).astype(np.uint8)
    pmap = roi_mat["pMapN"].astype(np.float32)

    indices = list(range(0, len(counts), stride))
    print(f"[Mall] Building median background from train frames (indices < 1400)...")
    bg_samples = []
    for i in range(0, 1400, 28):
        im = cv2.imread(str(frames_dir / f"seq_{i + 1:06d}.jpg"))
        if im is not None:
            bg_samples.append(im)
    bg_median = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8)

    base_weights = BASE_DIR / YOLO_MODEL_NAME
    if not base_weights.exists():
        base_weights = Path(YOLO_MODEL_NAME)
    yolo_model = YOLO(str(base_weights))

    print(f"[Mall] Extracting CV + YOLOv8n features on {len(indices)} frames (stride={stride})...")
    X_list, y_list, frame_ids = [], [], []
    last_vis = None
    for idx in indices:
        im = cv2.imread(str(frames_dir / f"seq_{idx + 1:06d}.jpg"))
        if im is None:
            continue
        feats, boxes = _extract_mall_features(im, roi_mask, pmap, bg_median, yolo_model, conf=0.20, imgsz=640)
        X_list.append(feats)
        y_list.append(counts[idx])
        frame_ids.append(idx + 1)
        if idx >= 1700 and last_vis is None:
            last_vis = (im, boxes, int(counts[idx]), int(feats[0]))

    X = np.asarray(X_list, dtype=np.float64)
    y = np.asarray(y_list, dtype=np.float64)
    fids = np.asarray(frame_ids, dtype=np.int32)

    # Strict chronological split (zero temporal leakage)
    tr_mask = fids <= 1400
    va_mask = (fids > 1400) & (fids <= 1700)
    te_mask = fids > 1700

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_va, y_va = X[va_mask], y[va_mask]
    X_te, y_te = X[te_mask], y[te_mask]

    def _metrics(yt: np.ndarray, yp: np.ndarray) -> dict:
        return {
            "mae": round(float(mean_absolute_error(yt, yp)), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(yt, yp))), 2),
            "r2": round(float(r2_score(yt, yp)), 4),
            "mape_pct": round(float(np.mean(np.abs(yt - yp) / np.maximum(1.0, yt)) * 100.0), 2),
        }

    # Raw YOLOv8n baseline (no calibration)
    results_table: dict[str, dict] = {
        "raw_yolov8n": {
            "val": _metrics(y_va, X_va[:, 0]),
            "test": _metrics(y_te, X_te[:, 0]),
        }
    }

    candidates = {
        "ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=5.0))]),
        "random_forest": RandomForestRegressor(n_estimators=220, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingRegressor(n_estimators=180, max_depth=3, learning_rate=0.05, subsample=0.85, random_state=42),
    }

    best_name = ""
    best_val_mae = 1e9
    best_model = None
    for name, mdl in candidates.items():
        mdl.fit(X_tr, y_tr)
        va_pred = mdl.predict(X_va)
        te_pred = mdl.predict(X_te)
        results_table[name] = {
            "val": _metrics(y_va, va_pred),
            "test": _metrics(y_te, te_pred),
        }
        print(f"  [Mall] {name:18s} | val MAE={results_table[name]['val']['mae']:.2f} | test MAE={results_table[name]['test']['mae']:.2f} | test R2={results_table[name]['test']['r2']:.3f}")
        if results_table[name]["val"]["mae"] < best_val_mae:
            best_val_mae = results_table[name]["val"]["mae"]
            best_name = name
            best_model = mdl

    # Refit winning model on train+val for final saved deployment artifact?
    # Keep test strictly untouched and save train+val-fitted version only if useful —
    # wait: report exact train-only test metrics above, and save the exact evaluated model so metrics match!
    joblib.dump(
        {
            "model_name": best_name,
            "model": best_model,
            "feature_names": FEATURE_NAMES,
            "dataset_slug": MALL_SLUG,
            "test_metrics": results_table[best_name]["test"],
            "raw_yolo_test_metrics": results_table["raw_yolov8n"]["test"],
            "trained_at": datetime.now(timezone.utc).isoformat(),
        },
        MALL_CALIBRATOR_PATH,
    )

    # Save visual held-out test sample
    vis_out = OUTPUTS_DIR / "kaggle_mall_predictions.jpg"
    if last_vis is not None and best_model is not None:
        im_v, boxes_v, gt_v, yolo_v = last_vis
        idx_te0 = np.where(te_mask)[0][0]
        pred_v = float(best_model.predict(X[idx_te0 : idx_te0 + 1])[0])
        _render_mall_eval_panel(im_v, boxes_v, gt_v, yolo_v, pred_v, best_name.replace("_", " ").title(), vis_out)

    # Test-set predictions curve (compact JSON payload for Plotly chart in Streamlit)
    test_preds = best_model.predict(X_te) if best_model is not None else X_te[:, 0]
    sample_curve = [
        {
            "frame": int(fids[te_mask][i]),
            "ground_truth": float(y_te[i]),
            "raw_yolo": float(X_te[i, 0]),
            "calibrated": round(float(test_preds[i]), 2),
        }
        for i in range(len(y_te))
    ]

    elapsed = round(time.time() - t0, 1)
    print(f"[Mall] DONE in {elapsed}s | Best={best_name} | Test MAE: {results_table['raw_yolov8n']['test']['mae']} (raw YOLO) -> {results_table[best_name]['test']['mae']} ({best_name})")
    return {
        "dataset_slug": MALL_SLUG,
        "output_model": str(MALL_CALIBRATOR_PATH),
        "stride": stride,
        "total_frames_used": int(len(X)),
        "split": {
            "train_frames": int(tr_mask.sum()),
            "val_frames": int(va_mask.sum()),
            "test_frames": int(te_mask.sum()),
            "policy": "chronological (1-1400 train, 1401-1700 val, 1701-2000 test)",
        },
        "ground_truth_stats": {
            "min": int(counts.min()),
            "max": int(counts.max()),
            "mean": round(float(counts.mean()), 2),
            "std": round(float(counts.std()), 2),
            "total_labeled_pedestrians": int(counts.sum()),
        },
        "feature_names": FEATURE_NAMES,
        "best_model": best_name,
        "models": results_table,
        "test_curve": sample_curve,
        "elapsed_sec": elapsed,
        "sample_image": str(vis_out),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CrowdPulse models on Kaggle crowd datasets.")
    parser.add_argument("--yolo-epochs", type=int, default=8, help="Epochs for YOLOv8n fine-tuning (default: 8)")
    parser.add_argument("--yolo-imgsz", type=int, default=416, help="Image size for YOLOv8n training (default: 416)")
    parser.add_argument("--mall-stride", type=int, default=4, help="Frame stride across Mall 2,000 frames (default: 4 -> 500 frames)")
    args = parser.parse_args()

    import kagglehub

    print("=== CrowdPulse Kaggle Dataset Download & Training Pipeline ===")
    pt_root = Path(kagglehub.dataset_download(PT_SLUG))
    mall_root = Path(kagglehub.dataset_download(MALL_SLUG))
    print(f"Downloaded/cached:\n  1. {PT_SLUG} -> {pt_root}\n  2. {MALL_SLUG} -> {mall_root}")

    mall_report = train_mall_calibrator(mall_root, stride=args.mall_stride)
    yolo_report = train_yolo_on_kaggle(pt_root, epochs=args.yolo_epochs, imgsz=args.yolo_imgsz)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hardware": {"device": "cpu", "cpus": os.cpu_count()},
        "yolo_crowd_detector": yolo_report,
        "mall_count_calibrator": mall_report,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    TRAINING_REPORT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\n=== ALL DONE === Report saved to {TRAINING_REPORT_PATH}")


if __name__ == "__main__":
    main()
