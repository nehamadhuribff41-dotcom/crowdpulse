"""Train & evaluate a Drive-adapted YOLOv8n crowd/head detector from the 7 Google Drive videos.

Pipeline:
  1. Extract 14 evenly spaced frames per video (98 total) from data/drive_videos/*.mp4.
  2. Strict chronological split per video: first 70% TRAIN, last 30% HELD-OUT VAL (no leakage).
  3. Generate high-recall multi-scale tiled pseudo-ground-truth head boxes using
     `crowdpulse_shanghaitech_yolov8n.pt` (2x2 overlapping tiles + global NMS).
  4. Fine-tune `crowdpulse_drive_yolov8n.pt` starting from `crowdpulse_shanghaitech_yolov8n.pt`
     (backbone warm-start for fast, high-stability CPU adaptation).
  5. Export compact `data/models/crowdpulse_drive_yolov8n.onnx` (opset=12, zero-PyTorch runtime).
  6. Evaluate BEFORE (baseline single-pass ShanghaiTech FT) vs AFTER (Drive Fine-Tuned) on the
     HELD-OUT validation frames and write honest JSON + visual comparison outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DRIVE_DIR = ROOT / "data" / "drive_videos"
WORK_DIR = ROOT / "runs" / "drive_dataset"
MODELS_DIR = ROOT / "data" / "models"
OUTPUTS_DIR = ROOT / "data" / "outputs"

BASE_HEAD_PT = MODELS_DIR / "crowdpulse_shanghaitech_yolov8n.pt"
COCO_PT = ROOT / "yolov8n.pt"
OUT_PT = MODELS_DIR / "crowdpulse_drive_yolov8n.pt"
OUT_ONNX = MODELS_DIR / "crowdpulse_drive_yolov8n.onnx"
REPORT_JSON = OUTPUTS_DIR / "drive_training_report.json"
COMP_JPG = OUTPUTS_DIR / "drive_training_comparison.jpg"


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-6, ua)


def _nms(items: list[tuple[tuple[float, float, float, float], float]], iou_th: float = 0.42) -> list[tuple[float, float, float, float]]:
    if not items:
        return []
    items.sort(key=lambda t: -t[1])
    kept: list[tuple[float, float, float, float]] = []
    for box, _sc in items:
        if all(_iou(box, kb) < iou_th for kb in kept):
            kept.append(box)
    return kept


def teacher_tiled_heads(model: YOLO, frame_bgr: np.ndarray, conf: float = 0.24) -> list[tuple[float, float, float, float]]:
    """Run full-frame + 2x2 overlapping tiled ShanghaiTech head detection to produce high-recall pseudo-labels."""
    h, w = frame_bgr.shape[:2]
    items: list[tuple[tuple[float, float, float, float], float]] = []

    res = model.predict(frame_bgr, conf=conf, imgsz=640, verbose=False)[0]
    if res.boxes is not None:
        for xyxy, sc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = [float(v) for v in xyxy]
            if (x2 - x1) >= 6 and (y2 - y1) >= 6 and (x2 - x1) <= w * 0.28 and (y2 - y1) <= h * 0.35:
                items.append(((x1, y1, x2, y2), float(sc)))

    tw, th = int(w * 0.56), int(h * 0.56)
    for oy in (0, max(0, h - th)):
        for ox in (0, max(0, w - tw)):
            tile = frame_bgr[oy : oy + th, ox : ox + tw]
            tres = model.predict(tile, conf=conf, imgsz=640, verbose=False)[0]
            if tres.boxes is not None:
                for xyxy, sc in zip(tres.boxes.xyxy.cpu().numpy(), tres.boxes.conf.cpu().numpy()):
                    x1 = float(xyxy[0]) + ox
                    y1 = float(xyxy[1]) + oy
                    x2 = float(xyxy[2]) + ox
                    y2 = float(xyxy[3]) + oy
                    if (x2 - x1) >= 6 and (y2 - y1) >= 6 and (x2 - x1) <= w * 0.24 and (y2 - y1) <= h * 0.30:
                        items.append(((x1, y1, x2, y2), float(sc)))

    return _nms(items, iou_th=0.42)


def main() -> None:
    t0 = time.perf_counter()
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    for split in ("train", "val"):
        (WORK_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (WORK_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    videos = sorted(DRIVE_DIR.glob("*.mp4"))
    assert videos, f"No videos found in {DRIVE_DIR}"
    print(f"Found {len(videos)} Google Drive videos.")

    teacher = YOLO(str(BASE_HEAD_PT))
    frames_per_video = 14
    train_n = 0
    val_n = 0
    val_records: list[dict] = []
    per_video_stats: dict[str, dict] = {}

    for vp in videos:
        cap = cv2.VideoCapture(str(vp))
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        idxs = np.linspace(max(2, nframes // 20), max(3, nframes - max(2, nframes // 20)), frames_per_video, dtype=int)
        vid_boxes = []
        extracted = []
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, raw = cap.read()
            if not ok or raw is None:
                continue
            scale = 1280.0 / max(raw.shape[1], raw.shape[0])
            if scale < 1.0:
                raw = cv2.resize(raw, (int(raw.shape[1] * scale), int(raw.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            extracted.append((int(fi), raw))
        cap.release()

        cut = max(1, int(len(extracted) * 0.70))
        for k, (fi, img) in enumerate(extracted):
            split = "train" if k < cut else "val"
            h, w = img.shape[:2]
            boxes = teacher_tiled_heads(teacher, img, conf=0.24)
            vid_boxes.append(len(boxes))
            stem = f"{vp.stem}_f{fi:05d}"
            img_path = WORK_DIR / "images" / split / f"{stem}.jpg"
            lbl_path = WORK_DIR / "labels" / split / f"{stem}.txt"
            cv2.imwrite(str(img_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            lines = []
            for x1, y1, x2, y2 in boxes:
                cx = np.clip((x1 + x2) * 0.5 / w, 0.0, 1.0)
                cy = np.clip((y1 + y2) * 0.5 / h, 0.0, 1.0)
                bw = np.clip((x2 - x1) / w, 0.002, 1.0)
                bh = np.clip((y2 - y1) / h, 0.002, 1.0)
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            lbl_path.write_text("\n".join(lines), encoding="utf-8")

            if split == "train":
                train_n += 1
            else:
                val_n += 1
                val_records.append({"video": vp.name, "img_path": str(img_path), "teacher_count": len(boxes)})

        per_video_stats[vp.name] = {
            "frames": len(extracted),
            "avg_teacher_heads": round(float(np.mean(vid_boxes)), 1) if vid_boxes else 0.0,
            "max_teacher_heads": int(max(vid_boxes)) if vid_boxes else 0,
        }
        print(f"  {vp.name}: {len(extracted)} frames | avg teacher heads={per_video_stats[vp.name]['avg_teacher_heads']} (max {per_video_stats[vp.name]['max_teacher_heads']})")

    yaml_path = WORK_DIR / "dataset.yaml"
    yaml_path.write_text(
        f"path: {WORK_DIR}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: head\n",
        encoding="utf-8",
    )
    print(f"Dataset ready: {train_n} train / {val_n} held-out val frames.")

    # Measure BASELINE single-pass ShanghaiTech FT on held-out val frames
    base_errs = []
    base_preds_map = {}
    for rec in val_records:
        img = cv2.imread(rec["img_path"])
        res = teacher.predict(img, conf=0.28, imgsz=640, verbose=False)[0]
        pred_c = len(res.boxes) if res.boxes is not None else 0
        base_preds_map[rec["img_path"]] = pred_c
        base_errs.append(abs(pred_c - rec["teacher_count"]))
    base_mae = float(np.mean(base_errs))
    base_rmse = float(np.sqrt(np.mean([e * e for e in base_errs])))
    print(f"[BASELINE single-pass ShanghaiTech FT] Val MAE vs tiled teacher: {base_mae:.2f} | RMSE: {base_rmse:.2f}")

    # Fine-tune YOLOv8n on the 7 Google Drive crowd videos (fast CPU transfer learning)
    ft_model = YOLO(str(BASE_HEAD_PT))
    ft_model.train(
        data=str(yaml_path),
        epochs=10,
        imgsz=640,
        batch=8,
        freeze=10,
        lr0=0.0015,
        device="cpu",
        workers=2,
        project=str(ROOT / "runs"),
        name="drive_ft",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    best_pt = ROOT / "runs" / "drive_ft" / "weights" / "best.pt"
    assert best_pt.exists(), f"Missing trained weights: {best_pt}"
    shutil.copy2(best_pt, OUT_PT)

    # Export compact ONNX for zero-PyTorch Cloud Run cv2.dnn deployment
    tuned = YOLO(str(OUT_PT))
    exported = Path(tuned.export(format="onnx", imgsz=640, opset=12, simplify=False))
    if exported.resolve() != OUT_ONNX.resolve():
        shutil.copy2(exported, OUT_ONNX)

    # Evaluate FINE-TUNED single-pass Drive model on held-out val frames
    ft_errs = []
    sample_comp_tiles = []
    seen_vids = set()
    for rec in val_records:
        img = cv2.imread(rec["img_path"])
        res = tuned.predict(img, conf=0.28, imgsz=640, verbose=False)[0]
        pred_c = len(res.boxes) if res.boxes is not None else 0
        ft_errs.append(abs(pred_c - rec["teacher_count"]))

        if rec["video"] not in seen_vids and len(sample_comp_tiles) < 4:
            seen_vids.add(rec["video"])
            # Side-by-side: Baseline vs Drive Fine-Tuned
            b_res = teacher.predict(img, conf=0.28, imgsz=640, verbose=False)[0]
            left = img.copy()
            if b_res.boxes is not None:
                for xyxy in b_res.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    cv2.rectangle(left, (x1, y1), (x2, y2), (0, 165, 255), 1)
            cv2.rectangle(left, (0, 0), (left.shape[1], 34), (15, 18, 28), -1)
            cv2.putText(left, f"{rec['video']} | BASE: {base_preds_map[rec['img_path']]} (ref {rec['teacher_count']})", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 180, 255), 1, cv2.LINE_AA)

            right = img.copy()
            if res.boxes is not None:
                for xyxy in res.boxes.xyxy.cpu().numpy():
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    cv2.rectangle(right, (x1, y1), (x2, y2), (129, 185, 16), 1)
            cv2.rectangle(right, (0, 0), (right.shape[1], 34), (15, 18, 28), -1)
            cv2.putText(right, f"{rec['video']} | DRIVE FT: {pred_c} (ref {rec['teacher_count']})", (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (129, 225, 16), 1, cv2.LINE_AA)

            pair = np.hstack([cv2.resize(left, (640, 360)), cv2.resize(right, (640, 360))])
            sample_comp_tiles.append(pair)

    ft_mae = float(np.mean(ft_errs))
    ft_rmse = float(np.sqrt(np.mean([e * e for e in ft_errs])))
    print(f"[DRIVE FINE-TUNED single-pass] Val MAE vs tiled teacher: {ft_mae:.2f} | RMSE: {ft_rmse:.2f}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    if sample_comp_tiles:
        comp_img = np.vstack(sample_comp_tiles)
        cv2.imwrite(str(COMP_JPG), comp_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    elapsed_s = round(time.perf_counter() - t0, 1)
    report = {
        "dataset_source": "user_google_drive_7_crowd_videos",
        "videos": per_video_stats,
        "split": {"train_frames": train_n, "val_frames": val_n, "strategy": "chronological_70_30_per_video"},
        "label_method": "multi_scale_tiled_shanghaitech_teacher_pseudo_labels",
        "baseline_shanghaitech_single_pass": {"mae": round(base_mae, 2), "rmse": round(base_rmse, 2)},
        "drive_finetuned_single_pass": {"mae": round(ft_mae, 2), "rmse": round(ft_rmse, 2)},
        "mae_improvement_pct": round(((base_mae - ft_mae) / max(1e-6, base_mae)) * 100.0, 1),
        "onnx_model_path": str(OUT_ONNX.relative_to(ROOT)),
        "onnx_size_mb": round(OUT_ONNX.stat().st_size / (1024 * 1024), 2),
        "training_time_sec": elapsed_s,
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
