"""Citizen's Eye & Mobile Field Crowd Analyzer.

Key capabilities:
  - Strictly ANONYMOUS neural human detection (`cv2.dnn` YOLOv8n ONNX + automatic
    2x2 tiled rescue for small/distant people + automatic ShanghaiTech head rescue
    for overhead/packed videos where full bodies are hidden — zero PyTorch required,
    zero TV/monitor/laptop false positives!).
  - Automatic blur & low-resolution detection: upscales (INTER_CUBIC, up to 1280px),
    applies gentle CLAHE contrast recovery and unsharp sharpening BEFORE analysis.
  - Full-Frame Free-Area Risk Model: computes the TRUE union pixel area occupied by
    humans vs. total FREE area across the ENTIRE camera frame (never shrinking to the
    crowd border!). Free space % directly drives crowd density & Stampede Risk %.
  - Zero personal info, zero facial embeddings, zero identities stored.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Any, Optional
import uuid

import cv2
import numpy as np

from config.settings import MODELS_DIR, UPLOADS_DIR
from core.database import CrowdDatabase
from core.emergency_assistant import compute_safety_score

YOLO_ONNX_PATH = MODELS_DIR / "yolov8n.onnx"
DRIVE_ONNX_PATH = MODELS_DIR / "crowdpulse_drive_yolov8n.onnx"
STFT_ONNX_PATH = MODELS_DIR / "crowdpulse_shanghaitech_yolov8n.onnx"

# COCO class IDs for non-human screens/electronics (offset +4 in YOLOv8 output tensor)
_COCO_SYSTEM_CLASSES = (62, 63, 66, 67)  # tv/monitor, laptop, keyboard, cell phone

RISK_FLAGS = {
    "NONE": "Normal Crowd",
    "OVERCROWDED": "Overcrowded Area",
    "BLOCKED_EXIT": "Blocked / Congested Exit",
    "MEDICAL_HELP": "Medical Help Needed",
}

MAX_MOBILE_SIDE = 1280
BLUR_VARIANCE_THRESHOLD = 120.0
LOW_RES_SIDE_THRESHOLD = 720


@dataclass
class MobileAnalysisResult:
    annotated_bgr: np.ndarray
    original_bgr: np.ndarray
    people_count: int
    peak_count: int
    avg_count: float
    frames_analyzed: int
    est_area_m2: float
    density_ppm2: float
    risk_score: float
    safety_score: float
    safety_level: str
    safety_color: str
    detector_backend: str
    latency_ms: float
    boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    stampede_risk_pct: float = 0.0
    crowd_feel: str = "Open"
    plain_risk_label: str = "Safe"
    plain_advice: str = "Plenty of free space to move safely."
    clustering_pressure: float = 0.0
    excluded_systems: int = 0
    occupied_area_pct: float = 0.0
    free_area_pct: float = 100.0
    was_enhanced: bool = False
    blur_score_before: float = 0.0
    blur_score_after: float = 0.0
    enhanced_note: str = ""
    head_rescue_used: bool = False
    camera_angle_deg: float = 30.0
    camera_view_type: str = "Elevated"
    horizon_y_frac: float = 0.0
    raw_free_area_pct: float = 100.0
    tiled_used: bool = False
    tta_used: bool = False


def _resize_mobile(img: np.ndarray, max_side: int = MAX_MOBILE_SIDE) -> np.ndarray:
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def compute_blur_score(img_bgr: np.ndarray) -> float:
    """Return Laplacian variance sharpness score (higher = sharper, <120 = blurry)."""
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def enhance_if_blurry(
    img_bgr: np.ndarray,
    blur_threshold: float = BLUR_VARIANCE_THRESHOLD,
    min_side_target: int = LOW_RES_SIDE_THRESHOLD,
    max_side: int = MAX_MOBILE_SIDE,
) -> tuple[np.ndarray, bool, float, float, str]:
    """Automatically upscale & sharpen blurry or low-resolution images/frames before detection.

    Returns (processed_bgr, was_enhanced, blur_before, blur_after, note).
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr, False, 0.0, 0.0, ""

    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    blur_before = compute_blur_score(img_bgr)
    is_blurry = blur_before < blur_threshold
    is_low_res = longest < min_side_target

    if not is_blurry and not is_low_res:
        work = _resize_mobile(img_bgr, max_side=max_side)
        return work, False, round(blur_before, 1), round(blur_before, 1), ""

    # Step 1: Upscale cleanly with INTER_CUBIC (cap at max_side)
    target_longest = min(max_side, max(int(round(longest * (1.6 if is_blurry else 1.5))), 960))
    scale = target_longest / float(max(1, longest))
    if scale > 1.05:
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        work = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
    else:
        work = _resize_mobile(img_bgr, max_side=max_side)

    # Step 2: Gentle CLAHE local contrast boost on luminance channel (preserves natural skin/clothing colors)
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_boost = clahe.apply(l_ch)
    work = cv2.cvtColor(cv2.merge((l_boost, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    # Step 3: Unsharp mask sharpening (stronger only when visibly blurry)
    strength = 0.55 if is_blurry else 0.25
    blurred = cv2.GaussianBlur(work, (0, 0), sigmaX=1.25)
    work = cv2.addWeighted(work, 1.0 + strength, blurred, -strength, 0)

    blur_after = compute_blur_score(work)
    reasons = []
    if is_blurry:
        reasons.append("blurry")
    if is_low_res:
        reasons.append("low-res")
    note = (
        f"Auto-enhanced {' & '.join(reasons)} input "
        f"({w}×{h} → {work.shape[1]}×{work.shape[0]}, sharpness {blur_before:.0f} → {blur_after:.0f})"
    )
    return work, True, round(blur_before, 1), round(blur_after, 1), note


def compute_full_frame_area_metrics(
    boxes: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
) -> tuple[float, float, np.ndarray]:
    """Compute TRUE union occupied % and free % across the ENTIRE frame (never crowd border!).

    Returns (occupied_area_pct, free_area_pct, occupied_mask_uint8).
    """
    h, w = max(1, int(frame_h)), max(1, int(frame_w))
    # Work at 1/2 scale mask for speed while staying pixel-accurate
    mh, mw = max(1, h // 2), max(1, w // 2)
    mask = np.zeros((mh, mw), dtype=np.uint8)
    sx, sy = mw / float(w), mh / float(h)

    # Tiny compact boxes (med_bh < 0.065 and aspect < 1.35) represent HEADS in overhead/aerial views;
    # expand each to its approximate standing shoulder/torso footprint so jammed concerts don't read 90% free!
    expand_pad = 0.0
    if len(boxes) >= 12:
        bhs = np.array([(b[3] - b[1]) / float(h) for b in boxes], dtype=np.float32)
        asps = np.array([(b[3] - b[1]) / max(1.0, float(b[2] - b[0])) for b in boxes], dtype=np.float32)
        if float(np.median(bhs)) < 0.065 and float(np.median(asps)) < 1.38:
            expand_pad = 0.95  # ~2.9x head width/height total standing footprint union

    for x1, y1, x2, y2 in boxes:
        bw, bh = max(1.0, float(x2 - x1)), max(1.0, float(y2 - y1))
        if expand_pad > 0.0 and (bh / float(h)) < 0.095:
            ex_x, ex_y = bw * expand_pad, bh * expand_pad
            ax1, ay1, ax2, ay2 = x1 - ex_x, y1 - ex_y, x2 + ex_x, y2 + ex_y
        else:
            ax1, ay1, ax2, ay2 = x1, y1, x2, y2
        mx1 = int(np.clip(round(ax1 * sx), 0, mw - 1))
        my1 = int(np.clip(round(ay1 * sy), 0, mh - 1))
        mx2 = int(np.clip(round(ax2 * sx), 0, mw))
        my2 = int(np.clip(round(ay2 * sy), 0, mh))
        if mx2 > mx1 and my2 > my1:
            mask[my1:my2, mx1:mx2] = 1
    occupied_frac = float(np.mean(mask))
    occupied_pct = float(np.clip(occupied_frac * 100.0, 0.0, 100.0))
    free_pct = float(np.clip(100.0 - occupied_pct, 0.0, 100.0))
    return round(occupied_pct, 1), round(free_pct, 1), mask


def estimate_camera_angle(
    frame_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
) -> dict[str, Any]:
    """Estimate camera pitch angle (0=eye-level, 90=overhead) and walkable horizon from box perspective & edges."""
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return {"angle_deg": 30.0, "view_type": "Elevated", "horizon_y_frac": 0.12, "perspective_strength": 0.5, "confidence": 0.2}

    persp_strength = 0.45
    angle_deg = 32.0
    horizon_frac = 0.12
    confidence = 0.35

    if len(boxes) >= 3:
        y2s = np.array([b[3] / float(h) for b in boxes], dtype=np.float32)
        bhs = np.array([(b[3] - b[1]) / float(h) for b in boxes], dtype=np.float32)
        bws = np.array([max(1.0, float(b[2] - b[0])) for b in boxes], dtype=np.float32)
        aspects = np.array([(b[3] - b[1]) / bw for b, bw in zip(boxes, bws)], dtype=np.float32)
        med_aspect = float(np.median(aspects))
        med_bh = float(np.median(bhs))

        y_span = float(np.max(y2s) - np.min(y2s))
        if y_span >= 0.18 and len(boxes) >= 4:
            # Linear slope of box height vs bottom Y position measures perspective foreshortening
            slope, intercept = np.polyfit(y2s, bhs, 1)
            slope_pos = max(0.0, float(slope))
            # Steep slope -> eye-level/low angle; flat slope -> high-angle/overhead
            persp_from_slope = float(np.clip(slope_pos / 0.48, 0.0, 1.0))
            persp_from_aspect = float(np.clip((med_aspect - 1.05) / 1.55, 0.0, 1.0))
            persp_strength = 0.62 * persp_from_slope + 0.38 * persp_from_aspect
            # Estimate horizon line where extrapolated person height approaches zero
            if slope_pos > 0.08:
                h_est = float(-intercept / slope)
                horizon_frac = float(np.clip(h_est, 0.0, 0.38))
            else:
                horizon_frac = 0.0 if med_aspect < 1.35 else 0.08
            confidence = float(np.clip(0.55 + min(len(boxes), 25) * 0.015, 0.55, 0.92))
        else:
            # Fallback to box aspect ratio + relative size
            persp_strength = float(np.clip((med_aspect - 1.05) / 1.55, 0.0, 1.0))
            horizon_frac = 0.0 if (med_aspect < 1.32 or med_bh < 0.08) else float(np.clip(np.min([b[1] for b in boxes]) / float(h) * 0.7, 0.0, 0.30))
            confidence = 0.48

        angle_deg = float(np.clip(84.0 - persp_strength * 74.0, 6.0, 86.0))
        # Tiny compact boxes almost always come from high CCTV / drone overhead cameras
        if med_aspect < 1.25 and med_bh < 0.12:
            angle_deg = max(angle_deg, 62.0)
            horizon_frac = min(horizon_frac, 0.05)
    else:
        # No/few humans: estimate dominant angle from Canny + Hough edge orientation
        try:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 60, 160)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=48, minLineLength=max(24, min(w, h) // 10), maxLineGap=10)
            if lines is not None and len(lines) >= 6:
                ang_list = []
                for ln in lines[:120]:
                    x1, y1, x2, y2 = ln[0]
                    ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
                    if ang > 90.0:
                        ang = 180.0 - ang
                    ang_list.append(ang)
                diag_frac = float(np.mean([(18.0 <= a <= 72.0) for a in ang_list]))
                vert_frac = float(np.mean([(a > 72.0) for a in ang_list]))
                persp_strength = float(np.clip(0.25 + diag_frac * 0.65 + vert_frac * 0.25, 0.15, 0.90))
                angle_deg = float(np.clip(78.0 - persp_strength * 62.0, 12.0, 78.0))
                horizon_frac = 0.16 if angle_deg < 35.0 else (0.06 if angle_deg < 55.0 else 0.0)
                confidence = 0.38
        except Exception:
            pass

    if angle_deg >= 62.0:
        view_type = "Overhead"
    elif angle_deg >= 40.0:
        view_type = "High-Angle"
    elif angle_deg >= 20.0:
        view_type = "Elevated"
    else:
        view_type = "Eye-Level"

    return {
        "angle_deg": round(angle_deg, 1),
        "view_type": view_type,
        "horizon_y_frac": round(horizon_frac, 3),
        "perspective_strength": round(persp_strength, 3),
        "confidence": round(confidence, 2),
    }


def compute_perspective_free_area(
    boxes: list[tuple[int, int, int, int]],
    frame_w: int,
    frame_h: int,
    angle_info: dict[str, Any],
) -> tuple[float, float, float, float]:
    """Compute perspective-adjusted walkable occupied/free % alongside raw full-frame %.

    Masks out non-walkable sky/ceiling above the estimated horizon line and weights
    walkable rows inversely by depth so close-up foreground people don't distort density.
    Returns (walkable_occ_pct, walkable_free_pct, raw_occ_pct, raw_free_pct).
    """
    raw_occ, raw_free, mask = compute_full_frame_area_metrics(boxes, frame_w, frame_h)
    mh, mw = mask.shape[:2]
    h_frac = float(np.clip(angle_info.get("horizon_y_frac", 0.0), 0.0, 0.42))
    persp = float(np.clip(angle_info.get("perspective_strength", 0.0), 0.0, 1.0))

    if mh <= 2 or (h_frac < 0.03 and persp < 0.20):
        return raw_occ, raw_free, raw_occ, raw_free

    hy = int(np.clip(round(mh * h_frac), 0, mh - 2))
    floor_mask = mask[hy:, :]
    fh = floor_mask.shape[0]
    # Depth weighting: near bottom (foreground) occupies larger pixels for same ground footprint
    # so weight bottom rows gently lower than farther walkable rows (bounded 0.55..1.45)
    y_norm = np.linspace(0.0, 1.0, fh, dtype=np.float32)  # 0 = far horizon, 1 = close foreground
    exponent = 0.25 + 0.55 * persp
    row_w = (1.0 / ((y_norm + 0.42) ** exponent)).astype(np.float32)
    row_w = row_w / max(1e-6, float(np.mean(row_w)))

    weighted_occ = float(np.sum(floor_mask.mean(axis=1) * row_w))
    weighted_tot = float(np.sum(row_w))
    walk_occ = float(np.clip((weighted_occ / max(1e-6, weighted_tot)) * 100.0, 0.0, 100.0))
    walk_free = float(np.clip(100.0 - walk_occ, 0.0, 100.0))
    return round(walk_occ, 1), round(walk_free, 1), raw_occ, raw_free


def _build_full_frame_heatmap(
    frame_bgr: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    occupied_area_pct: float,
    free_area_pct: float,
    alpha: float = 0.28,
) -> np.ndarray:
    """Render FULL-FRAME free-space vs crowd-density overlay (green = free open space, yellow/orange/red = packed)."""
    h, w = frame_bgr.shape[:2]
    if not boxes:
        # Subtle green wash indicating entire visible area is free
        green = np.full_like(frame_bgr, (60, 145, 25), dtype=np.uint8)
        return cv2.addWeighted(frame_bgr, 0.92, green, 0.08, 0)

    heat = np.zeros((h, w), dtype=np.float32)
    sigma = max(26.0, min(w, h) * 0.085)
    for x1, y1, x2, y2 in boxes:
        cx = int(np.clip((x1 + x2) * 0.5, 0, w - 1))
        cy = int(np.clip(y1 + (y2 - y1) * 0.55, 0, h - 1))
        r = int(sigma * 2.2)
        ox1, oy1 = max(0, cx - r), max(0, cy - r)
        ox2, oy2 = min(w, cx + r), min(h, cy + r)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        yy, xx = np.mgrid[oy1:oy2, ox1:ox2]
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))).astype(np.float32)
        heat[oy1:oy2, ox1:ox2] += g

    # Normalize against a fixed crowd-pressure scale (not always forcing red on 2 people!)
    # so open scenes stay cool green/yellow and only truly dense pockets turn orange/red.
    scale_denom = max(3.6, 5.2 if free_area_pct > 70.0 else 3.2)
    norm = np.clip(heat / scale_denom, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)

    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        if t < 0.35:
            k = t / 0.35
            lut[i, 0] = (int(129 * (1 - k) + 21 * k), int(185 * (1 - k) + 204 * k), int(16 * (1 - k) + 250 * k))
        elif t < 0.70:
            k = (t - 0.35) / 0.35
            lut[i, 0] = (int(21 * (1 - k) + 22 * k), int(204 * (1 - k) + 115 * k), int(250 * (1 - k) + 249 * k))
        else:
            k = (t - 0.70) / 0.30
            lut[i, 0] = (int(22 * (1 - k) + 68 * k), int(115 * (1 - k) + 68 * k), int(249 * (1 - k) + 239 * k))
    colored = cv2.applyColorMap(u8, lut)

    # Full-frame tint: very light emerald on free areas, stronger G->Y->O->R on occupied pockets
    eff_alpha = np.where(norm > 0.08, alpha * (0.55 + 0.45 * norm), 0.07)[..., None].astype(np.float32)
    blended = frame_bgr.astype(np.float32) * (1.0 - eff_alpha) + colored.astype(np.float32) * eff_alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    aa = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(aa + ab - inter)


def _nms_merge(
    items: list[tuple[tuple[int, int, int, int], float]],
    iou_th: float = 0.45,
) -> list[tuple[int, int, int, int]]:
    """Global NMS merge for multi-scale / tiled detections."""
    if not items:
        return []
    boxes_xywh = [[x1, y1, max(1, x2 - x1), max(1, y2 - y1)] for (x1, y1, x2, y2), _ in items]
    confs = [float(sc) for _, sc in items]
    idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs, 0.05, iou_th)
    if len(idxs) == 0:
        return []
    kept: list[tuple[int, int, int, int]] = []
    for i in np.array(idxs).flatten():
        x, y, bw, bh = boxes_xywh[i]
        cand = (x, y, x + bw, y + bh)
        # Also suppress near-duplicate boxes heavily contained (>80%) inside a larger box of higher score
        c_area = max(1, bw * bh)
        dup = False
        for k in kept:
            ix1, iy1 = max(cand[0], k[0]), max(cand[1], k[1])
            ix2, iy2 = min(cand[2], k[2]), min(cand[3], k[3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            k_area = max(1, (k[2] - k[0]) * (k[3] - k[1]))
            if inter / float(min(c_area, k_area)) > 0.80:
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


def _compute_clustering_pressure(boxes: list[tuple[int, int, int, int]], w: int, h: int) -> float:
    """Measure tight shoulder-to-shoulder clustering pressure in [0..1] across the whole frame."""
    if len(boxes) < 6:
        return 0.0
    centers = np.array([[(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5] for b in boxes], dtype=np.float32)
    diag = math.hypot(max(1, w), max(1, h))
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.linalg.norm(diff, axis=2) / diag
    np.fill_diagonal(dist, 999.0)
    nn = np.min(dist, axis=1)
    # Tight proximity threshold scaled to full frame diagonal (6.5%)
    return float(np.clip(float(np.mean(nn < 0.065)), 0.0, 1.0))


def _plain_guidance(stampede_pct: float, free_area_pct: float, count: int) -> tuple[str, str, str]:
    """Return (crowd_feel, plain_risk_label, plain_advice) in simple everyday English."""
    if count == 0:
        return "Empty / Clear", "Safe", "No crowd spotted in this view — full open space visible."
    if stampede_pct >= 75.0 or free_area_pct <= 45.0:
        return (
            "Packed",
            "Danger",
            f"Very little free space left ({free_area_pct:.0f}% free). High risk of pushing or crushing — do NOT push forward. Move sideways toward an open edge or nearest exit right away.",
        )
    if stampede_pct >= 50.0 or free_area_pct <= 60.0:
        return (
            "Tight",
            "High Risk",
            f"Crowd is tightening ({free_area_pct:.0f}% free space). Keep arms near your chest, avoid narrow stairs or barricades, and move toward an open area or exit.",
        )
    if stampede_pct >= 28.0 or free_area_pct <= 76.0:
        return (
            "Busy",
            "Moderate",
            f"Moderately busy with {free_area_pct:.0f}% free space still open. Stay aware near bottlenecks and keep track of open paths around you.",
        )
    return (
        "Open",
        "Safe",
        f"Plenty of free space ({free_area_pct:.0f}% open area). Comfortable to move around freely and safely.",
    )


def estimate_zone_from_gps(event: dict[str, Any], venue: Any, lat: float, lon: float) -> Any:
    """Map real GPS (lat, lon) inside a registered event geofence to its corresponding VenuePreset zone."""
    radius = max(25.0, float(event.get("radius_m", 300.0)))
    clat = float(event["center_lat"])
    clon = float(event["center_lon"])
    dy_m = (lat - clat) * 111_320.0
    dx_m = (lon - clon) * 111_320.0 * max(0.2, math.cos(math.radians(clat)))
    nx = float(np.clip(0.5 + (dx_m / (2.0 * radius)), 0.0, 0.9999))
    ny = float(np.clip(0.5 - (dy_m / (2.0 * radius)), 0.0, 0.9999))
    for z in venue.zones:
        if z.contains_norm(nx, ny):
            return z
    return venue.zones[0]


def _compass_direction(src_xy: tuple[float, float], dst_xy: tuple[float, float]) -> str:
    dx = dst_xy[0] - src_xy[0]
    dy = dst_xy[1] - src_xy[1]
    if abs(dx) < 0.06 and abs(dy) < 0.06:
        return "Here"
    ns = "North" if dy < -0.08 else ("South" if dy > 0.08 else "")
    ew = "West" if dx < -0.08 else ("East" if dx > 0.08 else "")
    return (ns + "-" + ew).strip("-") or "Straight Ahead"


def compute_safer_exits_for_zone(
    venue: Any,
    zone_id: str,
    zone_reports: Optional[dict[str, Any]] = None,
    closed_zones: Optional[set[str]] = None,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Return top_k safest exits ranked by SmartCrowdRouter with simple walking directions."""
    from core.routing import SmartCrowdRouter

    zmap = venue.zone_map()
    src_z = zmap.get(zone_id)
    if src_z is None:
        return []
    reports = zone_reports or {}
    router = SmartCrowdRouter(venue)
    raw_routes = router.find_alternative_routes(zone_id, reports, closed_zones=closed_zones, k=top_k)
    exits: list[dict[str, Any]] = []
    seen_targets: set[str] = set()
    for rr in raw_routes:
        tgt_id = str(rr.get("target_exit", ""))
        if not tgt_id or tgt_id in seen_targets:
            continue
        seen_targets.add(tgt_id)
        tgt_z = zmap.get(tgt_id)
        rep = reports.get(tgt_id)
        status = "Clear"
        color = "#10B981"
        if rep is not None:
            if rep.risk_level == "CRITICAL":
                status, color = "Very Crowded", "#EF4444"
            elif rep.risk_level == "WARNING":
                status, color = "Crowded", "#F97316"
            elif rep.risk_level == "WATCH":
                status, color = "Busy", "#F59E0B"
        direction = _compass_direction(src_z.center_norm(), tgt_z.center_norm()) if tgt_z else "Exit"
        path_names = [zmap[p].name if p in zmap else p for p in rr.get("path", [])]
        exits.append(
            {
                "exit_id": tgt_id,
                "exit_name": tgt_z.name if tgt_z else tgt_id,
                "direction": direction,
                "distance_m": round(float(rr.get("distance_m", 0.0)), 0),
                "path_ids": rr.get("path", []),
                "path_names": " → ".join(path_names),
                "status": status,
                "color": color,
            }
        )
    if not exits:
        closed = closed_zones or set()
        for z in venue.zones:
            if z.is_exit and z.zone_id not in closed:
                exits.append(
                    {
                        "exit_id": z.zone_id,
                        "exit_name": z.name,
                        "direction": _compass_direction(src_z.center_norm(), z.center_norm()),
                        "distance_m": 25.0,
                        "path_ids": [zone_id, z.zone_id],
                        "path_names": f"{src_z.name} → {z.name}",
                        "status": "Available",
                        "color": "#10B981",
                    }
                )
        exits = exits[:top_k]
    return exits


class MobileCrowdAnalyzer:
    """High-accuracy anonymous human detector with auto blur enhancement & full-frame free-area risk.

    Detection pipeline (works cleanly on BOTH Cloud Run & local with zero PyTorch!):
      1. Auto-enhance blurry/low-res frames (`INTER_CUBIC` upscale + CLAHE + unsharp mask).
      2. Full-frame `yolov8n.onnx` (`COCO class 0: person`, `conf=0.18`) + non-human screen
         exclusion (`tv/monitor`, `laptop`, `keyboard`, `cell phone`).
      3. Automatic 2x2 overlapping tiled rescue with `yolov8n.onnx` whenever full-frame
         finds `<= 5` people (recovers tiny/distant pedestrians in wide or aerial videos!).
      4. Automatic `crowdpulse_shanghaitech_yolov8n.onnx` head rescue whenever COCO finds
         `<= 2` people in a non-blank scene (recovers overhead/packed crowd videos where full
         bodies are hidden!) — or whenever `dense_head_assist=True`.
    """

    def __init__(
        self,
        yolo_onnx_path: Path = YOLO_ONNX_PATH,
        stft_onnx_path: Path = STFT_ONNX_PATH,
    ):
        self._yolo_onnx_path = Path(yolo_onnx_path)
        self._stft_onnx_path = Path(stft_onnx_path)
        self._coco_net = None
        self._stft_net = None
        self._dnn_checked = False
        self._yolo = None
        self._yolo_checked = False
        self._hog = None
        if hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector"):
            try:
                hog = cv2.HOGDescriptor()
                hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                self._hog = hog
            except Exception:
                self._hog = None

    def _ensure_onnx_nets(self) -> tuple[Any, Any]:
        if self._dnn_checked:
            return self._coco_net, self._stft_net
        self._dnn_checked = True
        if self._yolo_onnx_path.exists():
            try:
                self._coco_net = cv2.dnn.readNetFromONNX(str(self._yolo_onnx_path))
            except Exception:
                self._coco_net = None
        head_cand = self._stft_onnx_path if self._stft_onnx_path.exists() else DRIVE_ONNX_PATH
        if head_cand.exists():
            try:
                self._stft_net = cv2.dnn.readNetFromONNX(str(head_cand))
            except Exception:
                self._stft_net = None
        return self._coco_net, self._stft_net

    def _try_load_yolo(self):
        if self._yolo_checked:
            return self._yolo
        self._yolo_checked = True
        try:
            from ultralytics import YOLO
            from config.settings import YOLO_MODEL_NAME

            self._yolo = YOLO(YOLO_MODEL_NAME)
        except Exception:
            self._yolo = None
        return self._yolo

    @staticmethod
    def _letterbox(img_bgr: np.ndarray, imgsz: int = 640) -> tuple[np.ndarray, float, int, int, int, int]:
        h, w = img_bgr.shape[:2]
        scale = min(imgsz / float(w), imgsz / float(h))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x = (imgsz - nw) // 2
        pad_y = (imgsz - nh) // 2
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, (imgsz, imgsz), swapRB=True, crop=False)
        return blob, scale, pad_x, pad_y, w, h

    @staticmethod
    def _decode_scored(
        preds: np.ndarray,
        scores: np.ndarray,
        conf_th: float,
        scale: float,
        pad_x: int,
        pad_y: int,
        w: int,
        h: int,
        min_w: int = 8,
        min_h: int = 10,
        ox: int = 0,
        oy: int = 0,
    ) -> list[tuple[tuple[int, int, int, int], float]]:
        mask = scores >= conf_th
        if not np.any(mask):
            return []
        out: list[tuple[tuple[int, int, int, int], float]] = []
        for p, sc in zip(preds[mask], scores[mask]):
            cx, cy, bw, bh = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            x1 = int(np.clip((cx - bw * 0.5 - pad_x) / scale, 0, w - 1)) + ox
            y1 = int(np.clip((cy - bh * 0.5 - pad_y) / scale, 0, h - 1)) + oy
            x2 = int(np.clip((cx + bw * 0.5 - pad_x) / scale, 0, w - 1)) + ox
            y2 = int(np.clip((cy + bh * 0.5 - pad_y) / scale, 0, h - 1)) + oy
            if (x2 - x1) >= min_w and (y2 - y1) >= min_h:
                out.append(((x1, y1, x2, y2), float(sc)))
        return out

    def _run_coco_tiled(
        self,
        coco_net: Any,
        frame_bgr: np.ndarray,
        person_conf: float = 0.21,
    ) -> list[tuple[tuple[int, int, int, int], float]]:
        """Adaptive 2x2 (or 3x2 on wide scenes) overlapping tiled inference for distant/overhead humans."""
        h, w = frame_bgr.shape[:2]
        aspect = w / max(1.0, float(h))
        if aspect >= 1.55 and w >= 720:
            tw = int(w * 0.44)
            th = int(h * 0.58)
            xs = [0, max(0, (w - tw) // 2), max(0, w - tw)]
            ys = [0, max(0, h - th)]
        else:
            tw = int(w * 0.58)
            th = int(h * 0.58)
            xs = [0, max(0, w - tw)]
            ys = [0, max(0, h - th)]
        collected: list[tuple[tuple[int, int, int, int], float]] = []
        for oy in ys:
            for ox in xs:
                tile = frame_bgr[oy : oy + th, ox : ox + tw]
                blob, scale, px, py, tile_w, tile_h = self._letterbox(tile, imgsz=640)
                coco_net.setInput(blob)
                preds = coco_net.forward()[0].T
                collected.extend(
                    self._decode_scored(preds, preds[:, 4], person_conf, scale, px, py, tile_w, tile_h, min_w=9, min_h=11, ox=ox, oy=oy)
                )
        return collected

    def _detect_onnx_hybrid(
        self,
        frame_bgr: np.ndarray,
        person_conf: float = 0.16,
        head_conf: float = 0.46,
        dense_head_assist: bool = False,
        allow_tiled_rescue: bool = True,
        allow_flip_tta: bool = False,
    ) -> tuple[list[tuple[int, int, int, int]], int, str, bool, dict[str, Any], bool, bool]:
        """Run YOLOv8n ONNX person + screen suppression + adaptive tiling + flip TTA + angle-aware head rescue."""
        coco_net, stft_net = self._ensure_onnx_nets()
        if coco_net is None:
            ang = estimate_camera_angle(frame_bgr, [])
            return [], 0, "", False, ang, False, False

        h, w = frame_bgr.shape[:2]
        blob, scale, px, py, _, _ = self._letterbox(frame_bgr, imgsz=640)
        coco_net.setInput(blob)
        preds = coco_net.forward()[0].T  # (8400, 84)

        # Class 0 = REAL PERSON only
        scored_persons = self._decode_scored(preds, preds[:, 4], person_conf, scale, px, py, w, h, min_w=8, min_h=10)
        # Non-human screens/electronics: tv/monitor(62), laptop(63), keyboard(66), cell phone(67)
        sys_cols = [c + 4 for c in _COCO_SYSTEM_CLASSES]
        sys_scores = preds[:, sys_cols].max(axis=1)
        system_boxes = _nms_merge(
            self._decode_scored(preds, sys_scores, 0.22, scale, px, py, w, h, min_w=14, min_h=12),
            iou_th=0.45,
        )

        # Initial angle hint from full-frame detections (used to choose adaptive tiling & head rescue)
        init_boxes = _nms_merge(scored_persons, iou_th=0.45)
        init_angle = estimate_camera_angle(frame_bgr, init_boxes)
        avg_bh_init = float(np.mean([(b[3] - b[1]) / max(1.0, float(h)) for b in init_boxes])) if init_boxes else 0.25

        # Optional horizontal-flip TTA on blurry/low-res enhanced frames to recover profile/occluded people
        tta_used = False
        if allow_flip_tta and len(init_boxes) <= 30:
            flip_bgr = cv2.flip(frame_bgr, 1)
            fblob, fscale, fpx, fpy, _, _ = self._letterbox(flip_bgr, imgsz=640)
            coco_net.setInput(fblob)
            fpreds = coco_net.forward()[0].T
            f_decoded = self._decode_scored(fpreds, fpreds[:, 4], max(0.20, person_conf + 0.04), fscale, fpx, fpy, w, h, min_w=8, min_h=10)
            for (fx1, fy1, fx2, fy2), sc in f_decoded:
                scored_persons.append(((max(0, w - 1 - fx2), fy1, min(w - 1, w - 1 - fx1), fy2), sc * 0.96))
            if f_decoded:
                tta_used = True

        # Adaptive tiled rescue (2x2 or 3x2 on wide scenes) for small/distant/overhead crowds
        tiled_used = False
        need_tiles = (
            len(init_boxes) <= 14
            or avg_bh_init < 0.14
            or init_angle["view_type"] in {"High-Angle", "Overhead"}
        )
        if allow_tiled_rescue and need_tiles and max(h, w) >= 480:
            tiled_items = self._run_coco_tiled(coco_net, frame_bgr, person_conf=0.22)
            if tiled_items:
                scored_persons.extend(tiled_items)
                tiled_used = True

        # Suppress any stray person box fully inside a detected screen/monitor
        # OR giant dark wall/barrel border false positives when multiple humans are present
        frame_area = max(1.0, float(w * h))
        filtered_persons: list[tuple[tuple[int, int, int, int], float]] = []
        raw_person_n = len(_nms_merge(scored_persons, iou_th=0.44))
        for (px1, py1, px2, py2), sc in scored_persons:
            bw, bh = max(1, px2 - px1), max(1, py2 - py1)
            box_area = float(bw * bh)
            # Giant edge-touching silhouette outlier in a multi-person crowd scene (e.g., wall/barrel/fixture)
            if raw_person_n >= 4 and (box_area / frame_area) >= 0.22:
                continue
            if raw_person_n >= 3 and bw >= int(w * 0.28) and bh >= int(h * 0.62) and (px1 <= 4 or px2 >= w - 5):
                continue
            pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
            in_sys = any(sx1 <= pcx <= sx2 and sy1 <= pcy <= sy2 and box_area <= 0.85 * max(1, (sx2 - sx1) * (sy2 - sy1)) for sx1, sy1, sx2, sy2 in system_boxes)
            if not in_sys:
                filtered_persons.append(((px1, py1, px2, py2), sc))
        person_boxes = _nms_merge(filtered_persons, iou_th=0.44)

        # Refine camera angle from merged detections
        angle_info = estimate_camera_angle(frame_bgr, person_boxes)

        # Angle-aware head rescue: trigger for overhead/high-angle shots with < 35 COCO people
        # OR any non-blank frame where COCO finds <= 3 people (or opt-in dense_head_assist)
        mean_luma = float(np.mean(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)))
        auto_rescue = (
            mean_luma > 18.0
            and stft_net is not None
            and (
                len(person_boxes) <= 3
                or (angle_info["view_type"] in {"High-Angle", "Overhead"} and len(person_boxes) < 35)
            )
        )
        use_heads = (dense_head_assist or auto_rescue) and (stft_net is not None)
        extra_heads: list[tuple[int, int, int, int]] = []
        head_rescue_used = False

        if use_heads:
            eff_hconf = 0.30 if (auto_rescue and angle_info["view_type"] == "Overhead") else (0.36 if auto_rescue and not dense_head_assist else head_conf)
            stft_net.setInput(blob)
            h_preds = stft_net.forward()[0].T  # (8400, 5)
            scored_heads = self._decode_scored(h_preds, h_preds[:, 4], eff_hconf, scale, px, py, w, h, min_w=7, min_h=7)

            # 2x2 overlapping tiled head rescue for dense aerial/parade/concert crowds where full-frame misses tiny heads
            if angle_info["view_type"] in {"High-Angle", "Overhead"} and max(h, w) >= 640 and (len(scored_heads) >= 8 or len(person_boxes) <= 3):
                htw, hth = int(w * 0.56), int(h * 0.56)
                for oy in (0, max(0, h - hth)):
                    for ox in (0, max(0, w - htw)):
                        htile = frame_bgr[oy : oy + hth, ox : ox + htw]
                        hb, hs, hpx, hpy, hw, hh = self._letterbox(htile, imgsz=640)
                        stft_net.setInput(hb)
                        hp = stft_net.forward()[0].T
                        scored_heads.extend(
                            self._decode_scored(hp, hp[:, 4], max(0.28, eff_hconf), hs, hpx, hpy, hw, hh, min_w=6, min_h=6, ox=ox, oy=oy)
                        )

            raw_heads = _nms_merge(scored_heads, iou_th=0.42)
            for hx1, hy1, hx2, hy2 in raw_heads:
                hcx, hcy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
                if any(sx1 <= hcx <= sx2 and sy1 <= hcy <= sy2 for sx1, sy1, sx2, sy2 in system_boxes):
                    continue
                if any(px1 <= hcx <= px2 and py1 <= hcy <= py2 for px1, py1, px2, py2 in person_boxes):
                    continue
                bw, bh = hx2 - hx1, hy2 - hy1
                if bw > w * 0.30 or bh > h * 0.30:
                    continue
                extra_heads.append((hx1, hy1, hx2, hy2))
            if extra_heads and auto_rescue:
                head_rescue_used = True

        all_people = person_boxes + extra_heads
        if extra_heads:
            angle_info = estimate_camera_angle(frame_bgr, all_people)

        tags = ["yolov8n_onnx"]
        if tiled_used:
            tags.append("tiled")
        if tta_used:
            tags.append("tta")
        if head_rescue_used:
            tags.append("head_rescue")
        elif dense_head_assist and extra_heads:
            tags.append("heads")
        tags.append("anon")
        backend = "_".join(tags)
        return all_people, len(system_boxes), backend, head_rescue_used, angle_info, tiled_used, tta_used

    def _detect_people_anon(
        self,
        frame_bgr: np.ndarray,
        dense_head_assist: bool = False,
        allow_tiled_rescue: bool = True,
        allow_flip_tta: bool = False,
    ) -> tuple[list[tuple[int, int, int, int]], int, str, bool, dict[str, Any], bool, bool]:
        """Return (human_boxes, excluded_systems_count, backend_name, head_rescue_used, angle_info, tiled_used, tta_used)."""
        coco_net, _ = self._ensure_onnx_nets()
        if coco_net is not None:
            try:
                return self._detect_onnx_hybrid(
                    frame_bgr,
                    dense_head_assist=dense_head_assist,
                    allow_tiled_rescue=allow_tiled_rescue,
                    allow_flip_tta=allow_flip_tta,
                )
            except Exception:
                pass

        yolo = self._try_load_yolo()
        if yolo is not None:
            try:
                res = yolo.predict(frame_bgr, classes=[0], conf=0.16, imgsz=640, verbose=False)[0]
                boxes = []
                if res.boxes is not None:
                    for b in res.boxes.xyxy.cpu().numpy():
                        boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                return boxes, 0, "yolov8n_person_anon", False, estimate_camera_angle(frame_bgr, boxes), False, False
            except Exception:
                pass

        h, w = frame_bgr.shape[:2]
        if self._hog is not None:
            try:
                rects, weights = self._hog.detectMultiScale(frame_bgr, winStride=(8, 8), padding=(8, 8), scale=1.06)
                scored = []
                for (x, y, bw, bh), wt in zip(rects, weights if len(weights) else []):
                    sc = float(wt[0]) if hasattr(wt, "__len__") else float(wt)
                    if sc >= 0.40:
                        scored.append(((int(x), int(y), int(min(w - 1, x + bw)), int(min(h - 1, y + bh))), sc))
                boxes = _nms_merge(scored, iou_th=0.45)
                return boxes, 0, "opencv_hog_anon", False, estimate_camera_angle(frame_bgr, boxes), False, False
            except Exception:
                pass

        return [], 0, "no_human_model_available", False, estimate_camera_angle(frame_bgr, []), False, False

    def _annotate(
        self,
        frame_bgr: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        stampede_pct: float,
        plain_label: str,
        safety_color_hex: str,
        occupied_pct: float,
        free_pct: float,
        angle_info: Optional[dict[str, Any]] = None,
    ) -> np.ndarray:
        out = _build_full_frame_heatmap(frame_bgr, boxes, occupied_pct, free_pct, alpha=0.28)
        h, w = out.shape[:2]
        hx = safety_color_hex.lstrip("#")
        col_bgr = (int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16))

        # Draw subtle horizon line when camera pitch creates non-walkable sky/ceiling zone
        ang = angle_info or {}
        h_frac = float(ang.get("horizon_y_frac", 0.0))
        if h_frac >= 0.08:
            hy = int(np.clip(round(h * h_frac), 38, h - 10))
            for x in range(0, w, 18):
                cv2.line(out, (x, hy), (min(w - 1, x + 9), hy), (255, 229, 0), 1, cv2.LINE_AA)
            cv2.putText(out, f"Walkable floor below ({ang.get('view_type', 'Elevated')} ~{ang.get('angle_deg', 30):.0f} deg)", (8, max(50, hy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 229, 0), 1, cv2.LINE_AA)

        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), (129, 185, 16), 2)

        bar_h = 34
        cv2.rectangle(out, (0, 0), (w, bar_h), (11, 18, 33), -1)
        cv2.line(out, (0, bar_h), (w, bar_h), col_bgr, 2)
        view_lbl = f"{ang.get('view_type', 'Elevated')} {ang.get('angle_deg', 30):.0f}d" if ang else "Full Frame"
        hud = f"{len(boxes)} People | {view_lbl} | Free Space: {free_pct:.0f}% | {plain_label} ({stampede_pct:.0f}%)"
        cv2.putText(out, hud, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (244, 248, 255), 1, cv2.LINE_AA)
        return out

    def _score_from_full_frame(
        self,
        boxes: list[tuple[int, int, int, int]],
        w: int,
        h: int,
        est_area_m2: float,
        risk_flag: str,
        angle_info: Optional[dict[str, Any]] = None,
    ) -> tuple[float, float, float, str, str, float, str, str, str, float, float, float, float]:
        """Compute perspective-corrected walkable free space, crowd density & Stampede Risk %."""
        count = len(boxes)
        ang = angle_info or {"angle_deg": 35.0, "view_type": "Elevated", "horizon_y_frac": 0.0, "perspective_strength": 0.3}
        occ_pct, free_pct, raw_occ_pct, raw_free_pct = compute_perspective_free_area(boxes, w, h, ang)
        cluster_p = _compute_clustering_pressure(boxes, w, h)

        if count > 0:
            avg_box_h_frac = float(np.mean([(b[3] - b[1]) / max(1.0, float(h)) for b in boxes]))
        else:
            avg_box_h_frac = 0.25

        # Infer rough floor area when caller uses default 25 m², incorporating camera pitch angle
        if est_area_m2 == 25.0 and count > 0:
            angle_scale = 1.0 + 0.45 * max(0.0, (float(ang.get("angle_deg", 35.0)) - 25.0) / 60.0)
            inferred_area = float(np.clip((0.18 / max(0.03, avg_box_h_frac)) ** 1.35 * 22.0 * angle_scale, 12.0, 260.0))
        else:
            inferred_area = max(4.0, float(est_area_m2))
        density = float(count) / inferred_area

        if count == 0:
            stampede_pct = 0.0
        else:
            # 1. Perspective-adjusted walkable occupied %
            coverage_risk = float(np.clip((occ_pct / 58.0) * 100.0, 0.0, 95.0))
            # 2. Crowd-to-free-space compression ratio on the walkable floor plane
            compression_ratio = occ_pct / max(15.0, free_pct)
            compression_risk = float(np.clip(compression_ratio * 60.0, 0.0, 88.0))
            # 3. Local clustering bonus dampened by available walkable free space
            free_damp = float(np.clip((100.0 - free_pct) / 45.0, 0.08, 1.0))
            cluster_risk = cluster_p * 100.0 * free_damp
            # 4. Head-count safety boost for dense high-angle/overhead crowds
            overhead_bonus = 0.0
            if count >= 35 and avg_box_h_frac < 0.12:
                overhead_bonus = float(np.clip((count - 30) * 0.45, 0.0, 28.0))

            stampede_pct = float(
                np.clip(
                    0.58 * coverage_risk + 0.24 * compression_risk + 0.18 * cluster_risk + overhead_bonus,
                    0.0,
                    99.0,
                )
            )

        if risk_flag == "BLOCKED_EXIT":
            stampede_pct = max(stampede_pct, 76.0)
        elif risk_flag == "MEDICAL_HELP":
            stampede_pct = max(stampede_pct, 80.0)
        elif risk_flag == "OVERCROWDED":
            stampede_pct = max(stampede_pct, 68.0)

        risk = round(stampede_pct, 1)
        s_score, s_lbl, _ = compute_safety_score(risk)
        crowd_feel, plain_label, plain_advice = _plain_guidance(stampede_pct, free_pct, count)
        if plain_label == "Danger":
            s_col = "#EF4444"
        elif plain_label == "High Risk":
            s_col = "#F97316"
        elif plain_label == "Moderate":
            s_col = "#F59E0B"
        else:
            s_col = "#10B981"

        return (
            round(density, 2),
            risk,
            s_score,
            s_lbl,
            s_col,
            round(stampede_pct, 1),
            crowd_feel,
            plain_label,
            plain_advice,
            occ_pct,
            free_pct,
            round(cluster_p, 2),
            raw_free_pct,
        )

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        est_area_m2: float = 25.0,
        area_label: str = "Crowd View",
        risk_flag: str = "NONE",
        dense_head_assist: bool = False,
    ) -> MobileAnalysisResult:
        t0 = time.perf_counter()
        work, was_enh, blur_b, blur_a, enh_note = enhance_if_blurry(image_bgr)
        h, w = work.shape[:2]
        boxes, excluded_sys, backend, head_rescue, angle_info, tiled_used, tta_used = self._detect_people_anon(
            work,
            dense_head_assist=dense_head_assist,
            allow_tiled_rescue=True,
            allow_flip_tta=was_enh,
        )
        density, risk, s_score, s_lbl, s_col, stampede_pct, feel, plain_lbl, plain_adv, occ_pct, free_pct, cluster_p, raw_free_pct = (
            self._score_from_full_frame(boxes, w, h, est_area_m2, risk_flag, angle_info=angle_info)
        )
        ann = self._annotate(work, boxes, stampede_pct, plain_lbl, s_col, occ_pct, free_pct, angle_info=angle_info)
        ms = (time.perf_counter() - t0) * 1000.0
        return MobileAnalysisResult(
            annotated_bgr=ann,
            original_bgr=work,
            people_count=len(boxes),
            peak_count=len(boxes),
            avg_count=float(len(boxes)),
            frames_analyzed=1,
            est_area_m2=round(float(est_area_m2), 1),
            density_ppm2=density,
            risk_score=risk,
            safety_score=s_score,
            safety_level=s_lbl,
            safety_color=s_col,
            detector_backend=backend,
            latency_ms=round(ms, 1),
            boxes=boxes,
            stampede_risk_pct=stampede_pct,
            crowd_feel=feel,
            plain_risk_label=plain_lbl,
            plain_advice=plain_adv,
            clustering_pressure=cluster_p,
            excluded_systems=excluded_sys,
            occupied_area_pct=occ_pct,
            free_area_pct=free_pct,
            was_enhanced=was_enh,
            blur_score_before=blur_b,
            blur_score_after=blur_a,
            enhanced_note=enh_note,
            head_rescue_used=head_rescue,
            camera_angle_deg=float(angle_info["angle_deg"]),
            camera_view_type=str(angle_info["view_type"]),
            horizon_y_frac=float(angle_info["horizon_y_frac"]),
            raw_free_area_pct=raw_free_pct,
            tiled_used=tiled_used,
            tta_used=tta_used,
        )

    def analyze_video_file(
        self,
        video_path: Path,
        est_area_m2: float = 25.0,
        area_label: str = "Crowd View",
        risk_flag: str = "NONE",
        max_samples: int = 14,
        dense_head_assist: bool = False,
    ) -> MobileAnalysisResult:
        """Read video sequentially, estimate angle + auto-enhance, and pick sharpest representative peak crowd frame."""
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video clip. Try MP4/MOV/AVI format.")

        total_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        stride = max(1, total_est // (max_samples * 2)) if total_est > max_samples * 2 else 1
        candidates: list[np.ndarray] = []
        raw_idx = 0
        while cap.isOpened() and len(candidates) < max_samples * 2 and raw_idx < 1400:
            ok, raw = cap.read()
            if not ok:
                break
            if raw_idx % stride == 0 and float(np.mean(raw)) >= 14.0:
                candidates.append(raw)
            raw_idx += 1
        cap.release()

        if not candidates:
            raise ValueError("No readable video frames found in uploaded clip.")

        if len(candidates) > max_samples:
            idxs = np.linspace(0, len(candidates) - 1, max_samples, dtype=int)
            sampled = [candidates[i] for i in idxs]
        else:
            sampled = candidates

        best_frame = None
        best_boxes: list[tuple[int, int, int, int]] = []
        best_enh = (False, 0.0, 0.0, "")
        best_rescue = False
        best_angle: dict[str, Any] = {"angle_deg": 35.0, "view_type": "Elevated", "horizon_y_frac": 0.0, "perspective_strength": 0.3}
        best_tiled = False
        best_tta = False
        best_score = -1.0
        counts: list[int] = []
        backend = "yolov8n_onnx_anon"
        total_excl = 0

        for raw in sampled:
            work, was_enh, blur_b, blur_a, enh_note = enhance_if_blurry(raw)
            boxes, excl, cur_backend, head_rescue, angle_info, tiled_used, tta_used = self._detect_people_anon(
                work,
                dense_head_assist=dense_head_assist,
                allow_tiled_rescue=True,
                allow_flip_tta=False,
            )
            total_excl = max(total_excl, excl)
            counts.append(len(boxes))
            # Prefer highest crowd count; tie-break by image sharpness
            cand_score = len(boxes) * 1000.0 + min(blur_a, 500.0)
            if best_frame is None or cand_score > best_score:
                best_score = cand_score
                best_frame = work
                best_boxes = boxes
                best_enh = (was_enh, blur_b, blur_a, enh_note)
                best_rescue = head_rescue
                best_angle = angle_info
                best_tiled = tiled_used
                best_tta = tta_used
                backend = cur_backend

        h, w = best_frame.shape[:2]
        peak_c = max(counts)
        if len(counts) >= 5:
            sorted_c = sorted(counts)
            avg_c = float(np.mean(sorted_c[1:-1]))
        else:
            avg_c = float(np.mean(counts))

        density, risk, s_score, s_lbl, s_col, stampede_pct, feel, plain_lbl, plain_adv, occ_pct, free_pct, cluster_p, raw_free_pct = (
            self._score_from_full_frame(best_boxes, w, h, est_area_m2, risk_flag, angle_info=best_angle)
        )
        ann = self._annotate(best_frame, best_boxes, stampede_pct, plain_lbl, s_col, occ_pct, free_pct, angle_info=best_angle)
        ms = (time.perf_counter() - t0) * 1000.0
        return MobileAnalysisResult(
            annotated_bgr=ann,
            original_bgr=best_frame,
            people_count=peak_c,
            peak_count=peak_c,
            avg_count=round(avg_c, 1),
            frames_analyzed=len(sampled),
            est_area_m2=round(float(est_area_m2), 1),
            density_ppm2=density,
            risk_score=risk,
            safety_score=s_score,
            safety_level=s_lbl,
            safety_color=s_col,
            detector_backend=backend,
            latency_ms=round(ms, 1),
            boxes=best_boxes,
            stampede_risk_pct=stampede_pct,
            crowd_feel=feel,
            plain_risk_label=plain_lbl,
            plain_advice=plain_adv,
            clustering_pressure=cluster_p,
            excluded_systems=total_excl,
            occupied_area_pct=occ_pct,
            free_area_pct=free_pct,
            was_enhanced=best_enh[0],
            blur_score_before=best_enh[1],
            blur_score_after=best_enh[2],
            enhanced_note=best_enh[3],
            head_rescue_used=best_rescue,
            camera_angle_deg=float(best_angle["angle_deg"]),
            camera_view_type=str(best_angle["view_type"]),
            horizon_y_frac=float(best_angle["horizon_y_frac"]),
            raw_free_area_pct=raw_free_pct,
            tiled_used=best_tiled,
            tta_used=best_tta,
        )


def save_mobile_thumbnail(image_bgr: np.ndarray, prefix: str = "mob") -> str:
    """Store a compact local JPEG thumbnail inside gitignored data/uploads/."""
    fname = f"{prefix}_{uuid.uuid4().hex[:8]}.jpg"
    target = UPLOADS_DIR / fname
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    thumb = _resize_mobile(image_bgr, max_side=640)
    cv2.imwrite(str(target), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return str(target)


def submit_blind_spot_report(
    db: CrowdDatabase,
    coord_mgr: Any,
    analysis: MobileAnalysisResult,
    cam_id: str,
    zone_id: str,
    zone_name: str,
    area_label: str,
    reporter_name: str,
    reporter_role: str,
    media_type: str,
    risk_flag: str = "NONE",
    note: str = "",
    session_id: str = "mobile_field",
    save_thumb: bool = True,
) -> dict[str, Any]:
    """Persist report to SQLite and automatically escalate HIGH/CRITICAL or hazard reports to zone coordinators."""
    thumb_path = save_mobile_thumbnail(analysis.annotated_bgr, prefix=cam_id.replace(" ", "_")) if save_thumb else ""
    now_iso = datetime.now(timezone.utc).isoformat()
    needs_alert = bool(analysis.risk_score >= 60.0 or risk_flag in {"OVERCROWDED", "BLOCKED_EXIT", "MEDICAL_HELP"})
    dispatches = 0

    if needs_alert and coord_mgr is not None:
        sev = "CRITICAL" if (analysis.risk_score >= 80.0 or risk_flag == "MEDICAL_HELP") else "WARNING"
        flag_lbl = RISK_FLAGS.get(risk_flag, risk_flag)
        try:
            evs = coord_mgr.dispatch_zone_signal(
                session_id=session_id,
                zone_id=zone_id,
                zone_name=f"{zone_name} [Mobile: {area_label}]",
                prev_state="MOBILE_REPORT",
                new_state=f"{sev} ({flag_lbl})",
                severity=sev,
                risk_score=analysis.risk_score,
                density_ppm2=analysis.density_ppm2,
                behavior_tag=f"MOBILE_{reporter_role}",
                action_text=(
                    f"{reporter_role.title()} '{reporter_name}' reported {analysis.peak_count} pax "
                    f"({analysis.free_area_pct:.0f}% free space, Stampede Risk {analysis.stampede_risk_pct:.0f}%) at '{area_label}'. "
                    f"Note: {note or flag_lbl}. Inspect area immediately."
                ),
            )
            dispatches = len(evs)
        except Exception:
            dispatches = 0

    report_id = db.log_blind_spot_report(
        {
            "cam_id": cam_id,
            "zone_id": zone_id,
            "area_label": area_label,
            "reporter_name": reporter_name.strip() or "Anonymous Citizen",
            "reporter_role": reporter_role.upper(),
            "media_type": media_type,
            "people_count": int(analysis.people_count),
            "peak_count": int(analysis.peak_count),
            "frames_analyzed": int(analysis.frames_analyzed),
            "est_area_m2": float(analysis.est_area_m2),
            "density_ppm2": float(analysis.density_ppm2),
            "safety_score": float(analysis.safety_score),
            "safety_level": analysis.safety_level,
            "risk_flag": risk_flag,
            "note": note.strip(),
            "detector_backend": analysis.detector_backend,
            "image_path": thumb_path,
            "dispatch_sent": dispatches,
            "ts_iso": now_iso,
        }
    )
    return {
        "report_id": report_id,
        "dispatches_sent": dispatches,
        "alert_triggered": needs_alert,
        "thumb_path": thumb_path,
        "ts_iso": now_iso,
    }
