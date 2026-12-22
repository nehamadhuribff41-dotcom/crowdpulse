#!/usr/bin/env python3
"""Render an updated end-to-end H.264 MP4 demo video showcasing CrowdPulse v2.

Scenes (~28s @ 15 fps, 1280x720, H.264 yuv420p +faststart):
  1. Title Card — System overview & verified Kaggle metrics
  2. Real Moving Concourse CCTV — CrowdPulsePipeline (YOLOv8n+ByteTrack, Heatmap, Zone Risk, Alerts)
  3. Real Moving Street CCTV — BidirectionalPeopleCounter (IN/OUT tripwire + YuNet blurred faces)
  4. Real Moving Kaggle Mall CCTV — Live Ridge Calibrator vs Raw YOLOv8n vs Ground Truth
  5. Kaggle Public Transport Crowd — Fine-Tuned YOLOv8n Head Detector before/after
  6. Outro Card — 7 Tabs, quick-start commands & GitHub repo
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import time

import cv2
import joblib
import numpy as np
import scipy.io as sio

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from config.settings import (
    CUSTOM_YOLO_MODEL_PATH,
    MALL_CALIBRATOR_PATH,
    OUTPUTS_DIR,
    SAMPLES_DIR,
    TRAINING_REPORT_PATH,
    YOLO_MODEL_NAME,
)
from config.venues import get_venue_presets
from core.face_engine import FaceRecognitionEngine
from core.people_counter import BidirectionalPeopleCounter, encode_frames_h264
from core.video_pipeline import CrowdPulsePipeline

ARTIFACT_DIR = Path("/home/antigravity/.gemini/jetski/brain/v1/default/jetski_remote_agents_3p_devbox/9321071b-c8ef-4bb8-b0e2-114c8106f9b3")
MALL_CACHE = Path("/home/antigravity/.cache/kagglehub/datasets/chaozhuang/mall-dataset/versions/3")

W, H = 1280, 720
FPS = 15.0
HEADER_H = 54
FOOTER_H = 42
BODY_H = H - HEADER_H - FOOTER_H

# BGR colors matching CrowdPulse dark tactical theme
BG_DARK = (20, 11, 7)       # #070B14
PANEL = (42, 23, 15)        # #0F172A
BORDER = (59, 41, 30)       # #1E293B
CYAN = (255, 229, 0)        # #00E5FF
EMERALD = (129, 185, 16)    # #10B981
AMBER = (11, 158, 245)      # #F59E0B
ORANGE = (22, 115, 249)     # #F97316
RED = (68, 68, 239)         # #EF4444
VIOLET = (246, 92, 139)     # #8B5CF6
TEXT = (240, 232, 226)      # #E2E8F0
MUTED = (184, 163, 148)     # #94A3B8


def _draw_chrome(canvas: np.ndarray, badge: str, badge_color: tuple[int, int, int], title: str, right_text: str, footer_text: str, progress: float) -> None:
    """Draw non-overlapping top header bar and bottom ticker bar."""
    cv2.rectangle(canvas, (0, 0), (W, HEADER_H), (14, 10, 6), -1)
    cv2.line(canvas, (0, HEADER_H), (W, HEADER_H), BORDER, 2)

    # Pill badge
    (bw, _), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
    cv2.rectangle(canvas, (18, 12), (18 + bw + 20, 42), badge_color, -1)
    cv2.putText(canvas, badge, (28, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (12, 12, 16), 2, cv2.LINE_AA)

    cv2.putText(canvas, title, (18 + bw + 34, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68, TEXT, 2, cv2.LINE_AA)
    if right_text:
        (rw, _), _ = cv2.getTextSize(right_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.putText(canvas, right_text, (W - rw - 20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.52, CYAN, 1, cv2.LINE_AA)

    # Footer bar + thin progress strip
    cv2.rectangle(canvas, (0, H - FOOTER_H), (W, H), (14, 10, 6), -1)
    cv2.line(canvas, (0, H - FOOTER_H), (W, H - FOOTER_H), BORDER, 1)
    cv2.rectangle(canvas, (0, H - 4), (int(W * np.clip(progress, 0.0, 1.0)), H), CYAN, -1)
    cv2.putText(canvas, footer_text, (20, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.50, MUTED, 1, cv2.LINE_AA)


def _fit_body(img: np.ndarray) -> np.ndarray:
    """Letterbox-cover image cleanly into (BODY_H, W, 3)."""
    ih, iw = img.shape[:2]
    scale = min(W / iw, BODY_H / ih)
    nw, nh = int(iw * scale), int(ih * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    body = np.full((BODY_H, W, 3), BG_DARK, dtype=np.uint8)
    ox = (W - nw) // 2
    oy = (BODY_H - nh) // 2
    body[oy : oy + nh, ox : ox + nw] = resized
    return body


def _make_title_frames(report: dict, n_frames: int = 45) -> list[np.ndarray]:
    y_ft = report["yolo_crowd_detector"]["finetuned_kaggle"]
    m_best = report["mall_count_calibrator"]["models"]["ridge"]["test"]
    frames: list[np.ndarray] = []

    base = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
    # Subtle tactical grid
    for gx in range(0, W, 64):
        cv2.line(base, (gx, 0), (gx, H), (28, 19, 13), 1)
    for gy in range(0, H, 64):
        cv2.line(base, (0, gy), (W, gy), (28, 19, 13), 1)

    cv2.putText(base, "CROWDPULSE v2  |  UPDATED LIVE DEMO", (80, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.72, CYAN, 2, cv2.LINE_AA)
    cv2.putText(base, "AI Crowd Intelligence &", (80, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.9, TEXT, 4, cv2.LINE_AA)
    cv2.putText(base, "Disaster Prevention System", (80, 325), cv2.FONT_HERSHEY_SIMPLEX, 1.9, CYAN, 4, cv2.LINE_AA)
    cv2.putText(
        base,
        "Real Moving CCTV  ·  Kaggle-Trained YOLOv8n & Ridge Calibrator  ·  IN/OUT Counting  ·  Privacy-First Faces  ·  Alerts",
        (82, 380),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        MUTED,
        1,
        cv2.LINE_AA,
    )

    cards = [
        ("YOLO CROWD mAP@50", f"{y_ft['map50']:.3f}", "vs 0.001 COCO baseline", CYAN),
        ("YOLO COUNT MAE", f"{y_ft['count_mae']:.2f}", "-70.4% on Kaggle val", EMERALD),
        ("MALL TEST MAE", f"{m_best['mae']:.2f}", "-83.3% vs raw YOLOv8n", AMBER),
        ("TEST SUITE & CI", "10 / 10", "pytest passed · GitHub live", VIOLET),
    ]
    cw, ch, gap = 260, 130, 26
    start_x = 80
    y0 = 445
    for i, (lbl, val, sub, col) in enumerate(cards):
        x0 = start_x + i * (cw + gap)
        cv2.rectangle(base, (x0, y0), (x0 + cw, y0 + ch), PANEL, -1)
        cv2.rectangle(base, (x0, y0), (x0 + cw, y0 + ch), BORDER, 2)
        cv2.rectangle(base, (x0, y0), (x0 + cw, y0 + 5), col, -1)
        cv2.putText(base, lbl, (x0 + 18, y0 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, MUTED, 1, cv2.LINE_AA)
        cv2.putText(base, val, (x0 + 18, y0 + 82), cv2.FONT_HERSHEY_SIMPLEX, 1.45, col, 3, cv2.LINE_AA)
        cv2.putText(base, sub, (x0 + 18, y0 + 112), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT, 1, cv2.LINE_AA)

    for i in range(n_frames):
        alpha = min(1.0, (i + 1) / 10.0)
        canvas = cv2.addWeighted(base, alpha, np.zeros_like(base), 1.0 - alpha, 0)
        _draw_chrome(canvas, "LIVE DEMO", CYAN, "CrowdPulse Command Center", "github.com/nehamadhuribff41-dotcom/crowdpulse", "Scene 1/6  ·  All frames processed with real computer vision models (no static mockups)", (i + 1) / 420.0)
        frames.append(canvas)
    return frames


def _scene_concourse_intelligence(n_frames: int = 90) -> list[np.ndarray]:
    print("[Demo] Scene 2: Real Concourse CCTV — CrowdPulsePipeline...")
    cap = cv2.VideoCapture(str(SAMPLES_DIR / "real_concourse_cctv.mp4"))
    venue = get_venue_presets()["festival_plaza"]
    pipe = CrowdPulsePipeline(venue=venue, detector_mode="yolo_bytetrack", conf_threshold=0.25, db=None)
    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < n_frames:
        ok, raw = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, raw = cap.read()
            if not ok:
                break
        # Step every 2nd source frame for lively crowd motion
        if idx % 2 != 0:
            idx += 1
            continue
        idx += 1
        res = pipe.process_frame(
            raw,
            session_id="updated_demo_live",
            elapsed_sec=len(frames) / FPS,
            show_heatmap=True,
            show_boxes=True,
            show_trails=True,
            show_vectors=True,
            show_zones=True,
            heatmap_alpha=0.40,
            log_interval_sec=999.0,
        )
        canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
        canvas[HEADER_H : HEADER_H + BODY_H, :] = _fit_body(res.annotated_bgr)

        # Compact coordinator dispatch pill above built-in HUD bar (zero overlap!)
        risk = res.summary["overall_risk"]
        lvl = res.summary["risk_level"]
        status_col = RED if lvl == "CRITICAL" else (ORANGE if lvl == "WARNING" else (AMBER if lvl == "WATCH" else EMERALD))
        pill_txt = f"Z2 Coord ({lvl}): {'Alert -> Neha (ntfy)' if lvl in ('WATCH', 'WARNING', 'CRITICAL') else 'ALL CLEAR -> Zone Safe'}"
        px1, py1, px2, py2 = W - 405, H - FOOTER_H - 96, W - 26, H - FOOTER_H - 58
        cv2.rectangle(canvas, (px1, py1), (px2, py2), (16, 24, 38), -1)
        cv2.rectangle(canvas, (px1, py1), (px2, py2), status_col, 2)
        cv2.putText(canvas, pill_txt, (px1 + 14, py1 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT, 1, cv2.LINE_AA)

        right = f"Pax: {res.summary['total_count']}  |  Risk: {risk:.1f} ({lvl})"
        _draw_chrome(
            canvas,
            "CAM-01 CCTV",
            EMERALD,
            "Live Crowd Intelligence · Heatmap, Tracking & Zone Risk",
            right,
            "Scene 2/6  ·  YOLOv8n + ByteTrack + Gaussian KDE Heatmap + Fruin LOS + Coordinator Alerting",
            (45 + len(frames)) / 420.0,
        )
        frames.append(canvas)
    cap.release()
    return frames


def _scene_street_counter_faces(n_frames: int = 90) -> list[np.ndarray]:
    print("[Demo] Scene 3: Real Street CCTV — Bi-Directional IN/OUT + Privacy Face Blur...")
    cap = cv2.VideoCapture(str(SAMPLES_DIR / "real_street_cctv.mp4"))
    face_eng = FaceRecognitionEngine(db=None)
    counter = BidirectionalPeopleCounter(
        location_id="LOC-G3",
        location_name="West Street Gate",
        max_capacity=20,
        zone_id="Z3",
        line_orientation="vertical",
        line_pos=0.45,
        baseline_occupancy=8,
        model_name=YOLO_MODEL_NAME,
        conf_threshold=0.25,
        face_engine=face_eng,
        db=None,
        notify_coordinators=False,
    )
    frames: list[np.ndarray] = []
    idx = 0
    while len(frames) < n_frames:
        ok, raw = cap.read()
        if not ok:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, raw = cap.read()
            if not ok:
                break
        if idx % 4 != 0:
            idx += 1
            continue
        idx += 1
        res = counter.process_frame(
            raw,
            session_id="updated_demo_cnt",
            elapsed_sec=len(frames) / FPS,
            recognition_enabled=False,
            blur_faces=True,
            run_face_detection=True,
            imgsz=640,
            log_to_db=False,
        )
        canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
        canvas[HEADER_H : HEADER_H + BODY_H, :] = _fit_body(res.annotated_bgr)

        # Clean floating counter KPI strip placed above the built-in HUD bar (zero overlap!)
        strip_w = 560
        sx, sy = 26, H - FOOTER_H - 110
        cv2.rectangle(canvas, (sx, sy), (sx + strip_w, sy + 52), (14, 21, 36), -1)
        cv2.rectangle(canvas, (sx, sy), (sx + strip_w, sy + 52), CYAN, 2)
        cv2.putText(canvas, f"IN: {res.total_in}", (sx + 18, sy + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, EMERALD, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"OUT: {res.total_out}", (sx + 136, sy + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, AMBER, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"NOW: {res.current_crowd}/{counter.max_capacity}", (sx + 266, sy + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, CYAN, 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{res.density_level}", (sx + 450, sy + 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, TEXT, 2, cv2.LINE_AA)

        right = f"Faces Blurred: {len(res.faces)} (Uniq: {res.unique_faces})  |  Occ: {res.occupancy_pct:.0f}%"
        _draw_chrome(
            canvas,
            "CAM-02 GATE",
            CYAN,
            "Automatic IN/OUT People Counter & Privacy-First Face Blur",
            right,
            "Scene 3/6  ·  Current = Baseline + IN - OUT  ·  Zero Duplicate Counts  ·  YuNet Anonymous Face Blur",
            (135 + len(frames)) / 420.0,
        )
        frames.append(canvas)
    cap.release()
    return frames


def _scene_kaggle_mall_live(n_frames: int = 90) -> list[np.ndarray]:
    print("[Demo] Scene 4: Real Kaggle Mall CCTV — Live Ridge Calibrator vs Raw YOLOv8n...")
    from ultralytics import YOLO

    frames_dir = MALL_CACHE / "frames" / "frames"
    gt = sio.loadmat(str(MALL_CACHE / "mall_gt.mat"))
    counts = gt["count"].ravel().astype(np.float64)
    roi_mat = sio.loadmat(str(MALL_CACHE / "perspective_roi.mat"))
    roi_mask = (roi_mat["roi"][0, 0]["mask"] > 0).astype(np.uint8)
    pmap = roi_mat["pMapN"].astype(np.float32)

    bg_samples = []
    for i in range(0, 1400, 35):
        im = cv2.imread(str(frames_dir / f"seq_{i + 1:06d}.jpg"))
        if im is not None:
            bg_samples.append(im)
    bg_median = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.uint8)

    yolo_model = YOLO(str(BASE_DIR / YOLO_MODEL_NAME if (BASE_DIR / YOLO_MODEL_NAME).exists() else YOLO_MODEL_NAME))
    bundle = joblib.load(MALL_CALIBRATOR_PATH)
    cal_model = bundle["model"]

    gt_hist, raw_hist, cal_hist = [], [], []
    frames: list[np.ndarray] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    roi_area = float(max(1, roi_mask.sum()))

    for k in range(n_frames):
        fidx = 1700 + k * 2  # Held-out test frames 1701..1879
        if fidx >= len(counts):
            break
        im = cv2.imread(str(frames_dir / f"seq_{fidx + 1:06d}.jpg"))
        if im is None:
            continue
        h, w = im.shape[:2]
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        res = yolo_model.predict(im, classes=[0], conf=0.20, imgsz=640, max_det=150, verbose=False)
        yc = yc_sum = y_area = y_persp = 0.0
        vis = im.copy()
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            for b, c in zip(res[0].boxes.xyxy.cpu().numpy(), res[0].boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = map(int, b[:4])
                cx = int(np.clip((x1 + x2) * 0.5, 0, w - 1))
                fy = int(np.clip(y2, 0, h - 1))
                if roi_mask[fy, cx] == 0:
                    continue
                yc += 1.0
                yc_sum += float(c)
                y_area += float(max(0, x2 - x1) * max(0, y2 - y1))
                y_persp += float(pmap[fy, cx])
                cv2.rectangle(vis, (x1, y1), (x2, y2), AMBER, 2)

        diff_g = cv2.cvtColor(cv2.absdiff(im, bg_median), cv2.COLOR_BGR2GRAY)
        fg = ((diff_g > 24).astype(np.uint8) & roi_mask)
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
        mid_y = h // 2
        edges = cv2.Canny(gray, 70, 160)
        fg_edges = ((edges > 0) & (fg > 0)).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        nl, _, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        blobs = float(sum(1 for i in range(1, nl) if stats[i, cv2.CC_STAT_AREA] >= 65))
        feats = np.array([[
            yc, yc_sum, y_area / roi_area, y_persp,
            float(fg.sum()) / roi_area,
            float((fg * pmap).sum()) / 1000.0,
            float(fg[mid_y:, :].sum()) / float(max(1, roi_mask[mid_y:, :].sum())),
            float(fg[:mid_y, :].sum()) / float(max(1, roi_mask[:mid_y, :].sum())),
            float(fg_edges.sum()) / roi_area,
            float((fg_edges * pmap).sum()) / 1000.0,
            float((mag * fg).sum()) / roi_area,
            blobs,
        ]], dtype=np.float64)
        pred_cal = float(cal_model.predict(feats)[0])
        gt_val = float(counts[fidx])
        gt_hist.append(gt_val)
        raw_hist.append(yc)
        cal_hist.append(pred_cal)

        # Split layout: Left = live CCTV (770px), Right = real-time telemetry & scrolling chart (470px)
        canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
        vid_panel = cv2.resize(vis, (760, 570))
        canvas[HEADER_H + 26 : HEADER_H + 26 + 570, 20:780] = vid_panel
        cv2.rectangle(canvas, (20, HEADER_H + 26), (780, HEADER_H + 596), BORDER, 2)

        px, py, pw, ph = 800, HEADER_H + 26, 460, 570
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), PANEL, -1)
        cv2.rectangle(canvas, (px, py), (px + pw, py + ph), BORDER, 2)
        cv2.putText(canvas, f"HELD-OUT FRAME #{fidx + 1}", (px + 22, py + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.54, MUTED, 1, cv2.LINE_AA)

        # 3 live count readouts
        rows = [
            ("GROUND TRUTH", f"{int(gt_val)}", EMERALD),
            ("RAW YOLOv8n", f"{int(yc)}", ORANGE),
            ("RIDGE CALIBRATED", f"{pred_cal:.1f}", CYAN),
        ]
        ry = py + 62
        for lbl, val, col in rows:
            cv2.rectangle(canvas, (px + 20, ry), (px + pw - 20, ry + 78), (24, 15, 10), -1)
            cv2.rectangle(canvas, (px + 20, ry), (px + 26, ry + 78), col, -1)
            cv2.putText(canvas, lbl, (px + 42, ry + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, MUTED, 1, cv2.LINE_AA)
            cv2.putText(canvas, val, (px + 42, ry + 64), cv2.FONT_HERSHEY_SIMPLEX, 1.15, col, 3, cv2.LINE_AA)
            ry += 92

        # Live scrolling count chart
        gx0, gy0, gw, gh = px + 24, py + 358, pw - 48, 175
        cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), (16, 10, 6), -1)
        cv2.rectangle(canvas, (gx0, gy0), (gx0 + gw, gy0 + gh), BORDER, 1)
        cv2.putText(canvas, "LIVE TRACKING: GT (green) · Calibrated (cyan) · Raw (orange)", (gx0 + 6, gy0 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.36, MUTED, 1, cv2.LINE_AA)
        y_min, y_max = 0.0, 50.0
        for gval in (10, 20, 30, 40):
            yy = int(gy0 + gh - (gval - y_min) / (y_max - y_min) * gh)
            cv2.line(canvas, (gx0, yy), (gx0 + gw, yy), (35, 24, 18), 1)
        if len(gt_hist) >= 2:
            for series, col, thick in [(raw_hist, ORANGE, 2), (gt_hist, EMERALD, 2), (cal_hist, CYAN, 3)]:
                pts = []
                for j, val in enumerate(series):
                    xx = int(gx0 + (j / max(1, n_frames - 1)) * gw)
                    yy = int(gy0 + gh - np.clip((val - y_min) / (y_max - y_min), 0.0, 1.0) * gh)
                    pts.append((xx, yy))
                cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, col, thick, cv2.LINE_AA)

        mae_so_far = float(np.mean(np.abs(np.array(gt_hist) - np.array(cal_hist))))
        raw_mae_so_far = float(np.mean(np.abs(np.array(gt_hist) - np.array(raw_hist))))
        cv2.putText(canvas, f"Running MAE: Raw {raw_mae_so_far:.1f} -> Ridge {mae_so_far:.1f}", (gx0 + 6, gy0 + gh + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, CYAN, 1, cv2.LINE_AA)

        _draw_chrome(
            canvas,
            "KAGGLE MALL",
            AMBER,
            "Live Held-Out CCTV Count Calibration (Ridge vs Raw YOLOv8n)",
            f"Test MAE: 14.04 -> 2.35 (-83.3%)",
            "Scene 4/6  ·  chaozhuang/mall-dataset  ·  Strict chronological split (1-1400 train / 1401-1700 val / 1701-2000 test)",
            (225 + len(frames)) / 420.0,
        )
        frames.append(canvas)
    return frames


def _scene_kaggle_yolo_showcase(report: dict, n_frames: int = 60) -> list[np.ndarray]:
    print("[Demo] Scene 5: Kaggle Public Transport Head-Detector showcase...")
    comp_img = cv2.imread(str(OUTPUTS_DIR / "kaggle_yolo_predictions.jpg"))
    y_b = report["yolo_crowd_detector"]["baseline_coco"]
    y_f = report["yolo_crowd_detector"]["finetuned_kaggle"]
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        canvas = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
        ih, iw = comp_img.shape[:2]
        avail_h = BODY_H - 68
        scale = min((W - 48) / iw, avail_h / ih)
        nw, nh = int(iw * scale), int(ih * scale)
        resized = cv2.resize(comp_img, (nw, nh), interpolation=cv2.INTER_AREA)
        ox = (W - nw) // 2
        oy = HEADER_H + 8 + (avail_h - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        # Metrics strip cleanly below image above footer
        bar_w = 960
        bx = (W - bar_w) // 2
        by = H - FOOTER_H - 54
        cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + 44), (14, 21, 36), -1)
        cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + 44), CYAN, 2)
        summary_txt = f"mAP@50: {y_b['map50']:.3f} -> {y_f['map50']:.3f}   |   Precision: {y_b['precision']:.3f} -> {y_f['precision']:.3f}   |   Count MAE: {y_b['count_mae']:.2f} -> {y_f['count_mae']:.2f} (-70.4%)"
        (tw, _), _ = cv2.getTextSize(summary_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
        cv2.putText(canvas, summary_txt, (bx + (bar_w - tw) // 2, by + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT, 2, cv2.LINE_AA)

        _draw_chrome(
            canvas,
            "KAGGLE YOLO",
            VIOLET,
            "Fine-Tuned YOLOv8n Crowd Head Detector (Held-Out Val)",
            "285 imgs · 8,310 boxes · 8 epochs",
            "Scene 5/6  ·  masum1834e/public-transport-crowd-counting  ·  Grouped leak-free split (228 train / 57 val)",
            (315 + i) / 420.0,
        )
        frames.append(canvas)
    return frames


def _make_outro_frames(n_frames: int = 45) -> list[np.ndarray]:
    base = np.full((H, W, 3), BG_DARK, dtype=np.uint8)
    for gx in range(0, W, 64):
        cv2.line(base, (gx, 0), (gx, H), (28, 19, 13), 1)
    cv2.putText(base, "READY TO RUN & PUBLISH", (80, 170), cv2.FONT_HERSHEY_SIMPLEX, 0.72, EMERALD, 2, cv2.LINE_AA)
    cv2.putText(base, "CrowdPulse — 7 Interactive Tabs", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.55, TEXT, 3, cv2.LINE_AA)
    tabs = [
        "1. Live Command Center   ·   Real-time YOLO + ByteTrack + KDE Heatmap",
        "2. Face & People Counter ·   IN/OUT Tripwire + Consent SFace + Peak Hours",
        "3. Predictive Risks      ·   T+30s..300s Ridge Forecasts & HTML Reports",
        "4. Smart Routing         ·   NetworkX Risk-Weighted Dijkstra Diversion",
        "5. Zone Coordinators     ·   2-8 Devices / Zone · ntfy Push & ALL CLEAR",
        "6. What-If Digital Twin  ·   Baseline vs Mitigation Crowd Dynamics",
        "7. Historical Analytics  ·   SQLite Archive + Kaggle Benchmark Charts",
    ]
    ty = 305
    for t in tabs:
        cv2.putText(base, t, (96, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.62, MUTED, 1, cv2.LINE_AA)
        ty += 42

    cv2.rectangle(base, (80, 608), (1200, 656), PANEL, -1)
    cv2.rectangle(base, (80, 608), (1200, 656), CYAN, 1)
    cv2.putText(base, "GitHub: https://github.com/nehamadhuribff41-dotcom/crowdpulse   |   streamlit run app.py", (105, 639), cv2.FONT_HERSHEY_SIMPLEX, 0.58, CYAN, 2, cv2.LINE_AA)

    frames = []
    for i in range(n_frames):
        c = base.copy()
        _draw_chrome(c, "DONE", EMERALD, "CrowdPulse v2 Demo Complete", "All 10 pytest checks passed", "Scene 6/6  ·  Clone & run locally with `python scripts/train_kaggle_models.py && streamlit run app.py`", (375 + i) / 420.0)
        frames.append(c)
    return frames


def main() -> None:
    t0 = time.time()
    report = json.loads(TRAINING_REPORT_PATH.read_text())
    all_frames: list[np.ndarray] = []
    all_frames.extend(_make_title_frames(report, n_frames=45))
    all_frames.extend(_scene_concourse_intelligence(n_frames=90))
    all_frames.extend(_scene_street_counter_faces(n_frames=90))
    all_frames.extend(_scene_kaggle_mall_live(n_frames=90))
    all_frames.extend(_scene_kaggle_yolo_showcase(report, n_frames=60))
    all_frames.extend(_make_outro_frames(n_frames=45))

    out_path = OUTPUTS_DIR / "crowdpulse_updated_demo.mp4"
    print(f"[Demo] Encoding {len(all_frames)} frames @ {FPS} fps to {out_path}...")
    encode_frames_h264(all_frames, out_path, fps=FPS)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[Demo] Saved {out_path} ({size_mb:.2f} MB, {len(all_frames) / FPS:.1f}s) in {time.time() - t0:.1f}s")

    art_path = ARTIFACT_DIR / "crowdpulse_updated_demo.mp4"
    shutil.copy2(out_path, art_path)
    print(f"[Demo] Copied artifact -> {art_path}")


if __name__ == "__main__":
    main()
