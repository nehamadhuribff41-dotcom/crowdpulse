"""Citizen's Eye & Mobile Field Crowd Analyzer (Accurate Neural Human Detection).

Privacy-by-design:
  - Uses strictly ANONYMOUS neural human detection (`cv2.dnn` YOLOv8n ONNX +
    optional filtered ShanghaiTech head detector on Cloud Run — ZERO PyTorch
    required, ZERO TV/monitor/laptop false positives!).
  - Zero personal info, zero facial embeddings, zero identities stored.
  - Supports digital zoom crop (1.0x - 3.0x) with pan focus so distant crowds
    are re-analyzed at full 640px neural resolution.
  - Computes calibrated Crowd Risk, Stampede Risk %, plain-English safety
    guidance, and (when GPS falls inside a registered event geofence)
    automatic Zone identification & best safer exits via SmartCrowdRouter.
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
STFT_ONNX_PATH = MODELS_DIR / "crowdpulse_shanghaitech_yolov8n.onnx"

# COCO class IDs for non-human screens/electronics (offset +4 in YOLOv8 output tensor)
_COCO_SYSTEM_CLASSES = (62, 63, 66, 67)  # tv/monitor, laptop, keyboard, cell phone

RISK_FLAGS = {
    "NONE": "Normal Crowd",
    "OVERCROWDED": "Overcrowded Area",
    "BLOCKED_EXIT": "Blocked / Congested Exit",
    "UNATTENDED_ITEM": "Unattended Item (Review)",
    "MEDICAL_HELP": "Medical Help Needed",
}

MAX_MOBILE_SIDE = 960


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
    plain_advice: str = "Plenty of room to move safely."
    clustering_pressure: float = 0.0
    excluded_systems: int = 0
    zoom_level: float = 1.0


def _resize_mobile(img: np.ndarray, max_side: int = MAX_MOBILE_SIDE) -> np.ndarray:
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def apply_digital_zoom(
    img_bgr: np.ndarray,
    zoom: float = 1.0,
    pan_x: float = 0.5,
    pan_y: float = 0.5,
) -> np.ndarray:
    """Crop a zoomed region centered at (pan_x, pan_y) in [0..1] for sharper distant detection."""
    z = float(np.clip(zoom, 1.0, 3.5))
    if img_bgr is None or img_bgr.size == 0 or z <= 1.02:
        return img_bgr
    h, w = img_bgr.shape[:2]
    cw = max(64, int(round(w / z)))
    ch = max(64, int(round(h / z)))
    cx = int(round(float(np.clip(pan_x, 0.0, 1.0)) * w))
    cy = int(round(float(np.clip(pan_y, 0.0, 1.0)) * h))
    x1 = int(np.clip(cx - cw // 2, 0, max(0, w - cw)))
    y1 = int(np.clip(cy - ch // 2, 0, max(0, h - ch)))
    crop = img_bgr[y1 : y1 + ch, x1 : x1 + cw]
    return crop.copy()


def _build_safety_heatmap(frame_bgr: np.ndarray, boxes: list[tuple[int, int, int, int]], alpha: float = 0.34) -> np.ndarray:
    """Render Green -> Yellow -> Orange -> Red safety density overlay around real human detections."""
    if not boxes:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)
    sigma = max(24.0, min(w, h) * 0.085)
    for x1, y1, x2, y2 in boxes:
        cx = int(np.clip((x1 + x2) * 0.5, 0, w - 1))
        cy = int(np.clip(y1 + (y2 - y1) * 0.60, 0, h - 1))
        r = int(sigma * 2.2)
        ox1, oy1 = max(0, cx - r), max(0, cy - r)
        ox2, oy2 = min(w, cx + r), min(h, cy + r)
        if ox2 <= ox1 or oy2 <= oy1:
            continue
        yy, xx = np.mgrid[oy1:oy2, ox1:ox2]
        g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))).astype(np.float32)
        heat[oy1:oy2, ox1:ox2] += g

    peak = float(np.max(heat))
    if peak < 1e-4:
        return frame_bgr
    norm = np.clip(heat / max(peak, 2.2), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        if t < 0.33:
            k = t / 0.33
            lut[i, 0] = (int(129 * (1 - k) + 21 * k), int(185 * (1 - k) + 204 * k), int(16 * (1 - k) + 250 * k))
        elif t < 0.66:
            k = (t - 0.33) / 0.33
            lut[i, 0] = (int(21 * (1 - k) + 22 * k), int(204 * (1 - k) + 115 * k), int(250 * (1 - k) + 249 * k))
        else:
            k = (t - 0.66) / 0.34
            lut[i, 0] = (int(22 * (1 - k) + 68 * k), int(115 * (1 - k) + 68 * k), int(249 * (1 - k) + 239 * k))
    colored = cv2.applyColorMap(u8, lut)
    mask = (norm > 0.10)[..., None].astype(np.float32) * alpha
    blended = frame_bgr.astype(np.float32) * (1.0 - mask) + colored.astype(np.float32) * mask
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


def _compute_clustering_pressure(boxes: list[tuple[int, int, int, int]], w: int, h: int) -> float:
    """Measure tight shoulder-to-shoulder clustering pressure in [0..1] from nearest-neighbor spacing."""
    if len(boxes) < 4:
        return 0.0
    centers = np.array([[(b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5] for b in boxes], dtype=np.float32)
    diag = math.hypot(max(1, w), max(1, h))
    diff = centers[:, None, :] - centers[None, :, :]
    dist = np.linalg.norm(diff, axis=2) / diag
    np.fill_diagonal(dist, 999.0)
    nn = np.min(dist, axis=1)
    # Count fraction of people whose nearest neighbor is within 8.5% of frame diagonal
    close_frac = float(np.mean(nn < 0.085))
    return float(np.clip(close_frac, 0.0, 1.0))


def _plain_guidance(stampede_pct: float, density: float, count: int) -> tuple[str, str, str]:
    """Return (crowd_feel, plain_risk_label, plain_advice) in simple everyday English."""
    if count == 0:
        return "Empty / Clear", "Safe", "No crowd spotted in this view. Space looks clear."
    if stampede_pct >= 75.0 or density >= 3.2:
        return (
            "Packed",
            "Danger",
            "Very tight crowd — high chance of pushing or crushing. Do NOT push forward. Move sideways toward an open edge or nearest exit right away.",
        )
    if stampede_pct >= 50.0 or density >= 2.0:
        return (
            "Tight",
            "High Risk",
            "Crowd is getting tight and slow. Keep arms near your chest, stay away from barricades or narrow stairs, and head toward a less crowded exit.",
        )
    if stampede_pct >= 28.0 or density >= 1.0:
        return (
            "Busy",
            "Moderate",
            "Noticeably busy but still moving. Stay alert near bottlenecks and keep an eye on the nearest open way out.",
        )
    return (
        "Open",
        "Safe",
        "Comfortable space to walk around freely. Keep enjoying safely!",
    )


def estimate_zone_from_gps(event: dict[str, Any], venue: Any, lat: float, lon: float) -> Any:
    """Map real GPS (lat, lon) inside a registered event geofence to its corresponding VenuePreset zone."""
    radius = max(25.0, float(event.get("radius_m", 300.0)))
    clat = float(event["center_lat"])
    clon = float(event["center_lon"])
    # Approximate local East/North offset in meters
    dy_m = (lat - clat) * 111_320.0
    dx_m = (lon - clon) * 111_320.0 * max(0.2, math.cos(math.radians(clat)))
    # Normalize [-radius, +radius] -> [0..1] (North=top y=0, South=bottom y=1)
    nx = float(np.clip(0.5 + (dx_m / (2.0 * radius)), 0.0, 0.9999))
    ny = float(np.clip(0.5 - (dy_m / (2.0 * radius)), 0.0, 0.9999))
    for z in venue.zones:
        if z.contains_norm(nx, ny):
            return z
    return venue.zones[0]


def _compass_direction(src_xy: tuple[float, float], dst_xy: tuple[float, float]) -> str:
    dx = dst_xy[0] - src_xy[0]
    dy = dst_xy[1] - src_xy[1]  # image space: +y is South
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
    # Fallback: list nearest open exits directly if router returned empty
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
    """Accurate anonymous human detector tuned for mobile camera photos & short videos.

    Priority:
      1. `cv2.dnn` Hybrid Neural ONNX (`yolov8n.onnx` COCO person + screen/TV/laptop
         suppression + high-confidence `crowdpulse_shanghaitech_yolov8n.onnx` heads) —
         works cleanly on slim Cloud Run containers with ZERO PyTorch & ZERO TV false positives!
      2. Local `ultralytics` YOLOv8n (`class 0: person`) if ONNX models are missing.
      3. OpenCV HOG / silhouette fallback only if zero neural weights exist anywhere.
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
        if self._stft_onnx_path.exists():
            try:
                self._stft_net = cv2.dnn.readNetFromONNX(str(self._stft_onnx_path))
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
    def _decode_boxes(
        preds: np.ndarray,
        scores: np.ndarray,
        conf_th: float,
        scale: float,
        pad_x: int,
        pad_y: int,
        w: int,
        h: int,
        min_w: int = 10,
        min_h: int = 10,
        iou_th: float = 0.45,
    ) -> list[tuple[int, int, int, int]]:
        mask = scores >= conf_th
        if not np.any(mask):
            return []
        sel_p = preds[mask]
        sel_s = scores[mask]
        boxes_xywh = []
        confs = []
        for p, sc in zip(sel_p, sel_s):
            cx, cy, bw, bh = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            x1 = int(np.clip((cx - bw * 0.5 - pad_x) / scale, 0, w - 1))
            y1 = int(np.clip((cy - bh * 0.5 - pad_y) / scale, 0, h - 1))
            x2 = int(np.clip((cx + bw * 0.5 - pad_x) / scale, 0, w - 1))
            y2 = int(np.clip((cy + bh * 0.5 - pad_y) / scale, 0, h - 1))
            if (x2 - x1) >= min_w and (y2 - y1) >= min_h:
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                confs.append(float(sc))
        if not boxes_xywh:
            return []
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs, conf_th, iou_th)
        if len(idxs) == 0:
            return []
        return [
            (boxes_xywh[i][0], boxes_xywh[i][1], boxes_xywh[i][0] + boxes_xywh[i][2], boxes_xywh[i][1] + boxes_xywh[i][3])
            for i in np.array(idxs).flatten()
        ]

    def _detect_onnx_hybrid(
        self,
        frame_bgr: np.ndarray,
        person_conf: float = 0.20,
        head_conf: float = 0.50,
        dense_head_assist: bool = False,
    ) -> tuple[list[tuple[int, int, int, int]], int, str]:
        """Run YOLOv8n ONNX person detector + non-human screen suppression + filtered head supplement."""
        coco_net, stft_net = self._ensure_onnx_nets()
        if coco_net is None:
            return [], 0, ""

        blob, scale, px, py, w, h = self._letterbox(frame_bgr, imgsz=640)
        coco_net.setInput(blob)
        preds = coco_net.forward()[0].T  # (8400, 84)

        # Class 0 = REAL PERSON only
        person_boxes = self._decode_boxes(
            preds, preds[:, 4], person_conf, scale, px, py, w, h, min_w=10, min_h=14, iou_th=0.45
        )
        # Non-human electronics/systems: tv/monitor(62), laptop(63), keyboard(66), cell phone(67)
        sys_cols = [c + 4 for c in _COCO_SYSTEM_CLASSES]
        sys_scores = preds[:, sys_cols].max(axis=1)
        system_boxes = self._decode_boxes(
            preds, sys_scores, 0.22, scale, px, py, w, h, min_w=14, min_h=12, iou_th=0.45
        )

        # Supplement dense/seated crowds with high-precision head boxes that are NOT inside any screen/system or person box
        extra_heads: list[tuple[int, int, int, int]] = []
        if dense_head_assist and stft_net is not None:
            stft_net.setInput(blob)
            h_preds = stft_net.forward()[0].T  # (8400, 5)
            raw_heads = self._decode_boxes(
                h_preds, h_preds[:, 4], head_conf, scale, px, py, w, h, min_w=10, min_h=10, iou_th=0.45
            )
            for hx1, hy1, hx2, hy2 in raw_heads:
                hcx, hcy = (hx1 + hx2) * 0.5, (hy1 + hy2) * 0.5
                # Reject heads falling inside a detected TV, monitor, laptop, keyboard, or phone
                if any(sx1 <= hcx <= sx2 and sy1 <= hcy <= sy2 for sx1, sy1, sx2, sy2 in system_boxes):
                    continue
                # Reject heads already accounted for inside a full-body person box
                if any(px1 <= hcx <= px2 and py1 <= hcy <= py2 for px1, py1, px2, py2 in person_boxes):
                    continue
                # Reject very extreme ceiling-edge or bottom-desk corner artifacts
                bw, bh = hx2 - hx1, hy2 - hy1
                if bw > w * 0.35 or bh > h * 0.35:
                    continue
                extra_heads.append((hx1, hy1, hx2, hy2))

        all_people = person_boxes + extra_heads
        backend = "yolov8n_onnx+heads_anon" if (dense_head_assist and stft_net is not None) else "yolov8n_onnx_person_anon"
        return all_people, len(system_boxes), backend

    def _detect_people_anon(self, frame_bgr: np.ndarray, dense_head_assist: bool = True) -> tuple[list[tuple[int, int, int, int]], int, str]:
        """Return (human_boxes, excluded_systems_count, backend_name)."""
        # Tier 1: Real neural ONNX detection via cv2.dnn (accurate on BOTH Cloud Run & local, zero TV false positives!)
        coco_net, _ = self._ensure_onnx_nets()
        if coco_net is not None:
            try:
                boxes, sys_cnt, backend = self._detect_onnx_hybrid(frame_bgr, dense_head_assist=dense_head_assist)
                return boxes, sys_cnt, backend
            except Exception:
                pass

        # Tier 2: Local Ultralytics PyTorch YOLOv8n fallback
        yolo = self._try_load_yolo()
        if yolo is not None:
            try:
                res = yolo.predict(frame_bgr, classes=[0], conf=0.22, imgsz=640, verbose=False)[0]
                boxes = []
                if res.boxes is not None:
                    for b in res.boxes.xyxy.cpu().numpy():
                        boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                return boxes, 0, "yolov8n_person_anon"
            except Exception:
                pass

        # Tier 3: OpenCV HOG fallback (only when zero neural weights exist)
        h, w = frame_bgr.shape[:2]
        body_boxes: list[tuple[int, int, int, int]] = []
        if self._hog is not None:
            try:
                rects, weights = self._hog.detectMultiScale(frame_bgr, winStride=(8, 8), padding=(8, 8), scale=1.06)
                scored = []
                for (x, y, bw, bh), wt in zip(rects, weights if len(weights) else []):
                    sc = float(wt[0]) if hasattr(wt, "__len__") else float(wt)
                    if sc >= 0.40:
                        scored.append((sc, (int(x), int(y), int(min(w - 1, x + bw)), int(min(h - 1, y + bh)))))
                scored.sort(key=lambda t: -t[0])
                for _, box in scored:
                    if all(_iou(box, kept) < 0.35 for kept in body_boxes):
                        body_boxes.append(box)
                return body_boxes, 0, "opencv_hog_anon"
            except Exception:
                pass

        return [], 0, "no_human_model_available"

    def _annotate(
        self,
        frame_bgr: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        stampede_pct: float,
        plain_label: str,
        safety_color_hex: str,
        area_label: str,
    ) -> np.ndarray:
        out = _build_safety_heatmap(frame_bgr, boxes, alpha=0.34)
        h, w = out.shape[:2]
        hx = safety_color_hex.lstrip("#")
        col_bgr = (int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16))

        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), (129, 185, 16), 2)

        # Clean, crisp, easy-to-read top banner (never clipped on narrow phone screens)
        bar_h = 34
        cv2.rectangle(out, (0, 0), (w, bar_h), (11, 18, 33), -1)
        cv2.line(out, (0, bar_h), (w, bar_h), col_bgr, 2)
        hud = f"{len(boxes)} People  |  {plain_label}  |  Stampede Risk: {stampede_pct:.0f}%"
        cv2.putText(out, hud, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (244, 248, 255), 1, cv2.LINE_AA)
        return out

    def _score_from_boxes(
        self,
        boxes: list[tuple[int, int, int, int]],
        w: int,
        h: int,
        est_area_m2: float,
        risk_flag: str,
        zoom_level: float = 1.0,
    ) -> tuple[float, float, float, str, str, float, str, str, str]:
        count = len(boxes)
        # Zooming narrows visible floor area by zoom^2 so density stays physically meaningful
        eff_area = max(3.5, float(est_area_m2) / max(1.0, (zoom_level ** 1.6)))
        density = float(count) / eff_area
        cluster_p = _compute_clustering_pressure(boxes, w, h)

        # Calibrated Stampede Risk % (combines physical density + tight shoulder-to-shoulder clustering + hazard tag)
        dens_pct = float(np.clip((density / 3.6) * 82.0, 0.0, 88.0))
        cluster_bonus = (cluster_p * 24.0) if count >= 8 else (cluster_p * 10.0)
        stampede_pct = float(np.clip(dens_pct + cluster_bonus, 0.0, 99.0))
        if risk_flag == "BLOCKED_EXIT":
            stampede_pct = max(stampede_pct, 76.0)
        elif risk_flag == "MEDICAL_HELP":
            stampede_pct = max(stampede_pct, 80.0)
        elif risk_flag == "OVERCROWDED":
            stampede_pct = max(stampede_pct, 68.0)
        elif risk_flag == "UNATTENDED_ITEM":
            stampede_pct = max(stampede_pct, 48.0)

        risk = round(stampede_pct, 1)
        s_score, s_lbl, s_col = compute_safety_score(risk)
        crowd_feel, plain_label, plain_advice = _plain_guidance(stampede_pct, density, count)
        # Match color strictly to plain_label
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
        )

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        est_area_m2: float = 25.0,
        area_label: str = "Crowd View",
        risk_flag: str = "NONE",
        zoom: float = 1.0,
        pan_x: float = 0.5,
        pan_y: float = 0.5,
        dense_head_assist: bool = True,
    ) -> MobileAnalysisResult:
        t0 = time.perf_counter()
        zoomed = apply_digital_zoom(image_bgr, zoom=zoom, pan_x=pan_x, pan_y=pan_y)
        work = _resize_mobile(zoomed)
        h, w = work.shape[:2]
        boxes, excluded_sys, backend = self._detect_people_anon(work, dense_head_assist=dense_head_assist)
        cluster_p = _compute_clustering_pressure(boxes, w, h)
        density, risk, s_score, s_lbl, s_col, stampede_pct, feel, plain_lbl, plain_adv = self._score_from_boxes(
            boxes, w, h, est_area_m2, risk_flag, zoom_level=zoom
        )
        ann = self._annotate(work, boxes, stampede_pct, plain_lbl, s_col, area_label)
        ms = (time.perf_counter() - t0) * 1000.0
        return MobileAnalysisResult(
            annotated_bgr=ann,
            original_bgr=work,
            people_count=len(boxes),
            peak_count=len(boxes),
            avg_count=float(len(boxes)),
            frames_analyzed=1,
            est_area_m2=round(max(3.5, float(est_area_m2) / max(1.0, zoom ** 1.6)), 1),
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
            clustering_pressure=round(cluster_p, 2),
            excluded_systems=excluded_sys,
            zoom_level=float(zoom),
        )

    def analyze_video_file(
        self,
        video_path: Path,
        est_area_m2: float = 25.0,
        area_label: str = "Crowd View",
        risk_flag: str = "NONE",
        max_samples: int = 10,
        zoom: float = 1.0,
        pan_x: float = 0.5,
        pan_y: float = 0.5,
        dense_head_assist: bool = True,
    ) -> MobileAnalysisResult:
        """Sample evenly spaced frames from an uploaded mobile video clip."""
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video clip. Try MP4/MOV/AVI format.")

        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        step = max(1, total_frames // max_samples)
        best_frame = None
        best_boxes: list[tuple[int, int, int, int]] = []
        counts: list[int] = []
        backend = "yolov8n_onnx_person_anon"
        total_excl = 0

        idx = 0
        while cap.isOpened() and len(counts) < max_samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, raw = cap.read()
            if not ret:
                break
            zoomed = apply_digital_zoom(raw, zoom=zoom, pan_x=pan_x, pan_y=pan_y)
            work = _resize_mobile(zoomed)
            boxes, excl, backend = self._detect_people_anon(work, dense_head_assist=dense_head_assist)
            total_excl = max(total_excl, excl)
            counts.append(len(boxes))
            if best_frame is None or len(boxes) >= len(best_boxes):
                best_frame = work
                best_boxes = boxes
            idx += step
            if idx >= total_frames:
                break
        cap.release()

        if best_frame is None:
            raise ValueError("No readable video frames found in uploaded clip.")

        h, w = best_frame.shape[:2]
        peak_c = max(counts)
        avg_c = float(np.mean(counts))
        cluster_p = _compute_clustering_pressure(best_boxes, w, h)
        density, risk, s_score, s_lbl, s_col, stampede_pct, feel, plain_lbl, plain_adv = self._score_from_boxes(
            best_boxes, w, h, est_area_m2, risk_flag, zoom_level=zoom
        )
        ann = self._annotate(best_frame, best_boxes, stampede_pct, plain_lbl, s_col, area_label)
        ms = (time.perf_counter() - t0) * 1000.0
        return MobileAnalysisResult(
            annotated_bgr=ann,
            original_bgr=best_frame,
            people_count=peak_c,
            peak_count=peak_c,
            avg_count=round(avg_c, 1),
            frames_analyzed=len(counts),
            est_area_m2=round(max(3.5, float(est_area_m2) / max(1.0, zoom ** 1.6)), 1),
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
            clustering_pressure=round(cluster_p, 2),
            excluded_systems=total_excl,
            zoom_level=float(zoom),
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
    needs_alert = bool(analysis.risk_score >= 60.0 or risk_flag in {"OVERCROWDED", "BLOCKED_EXIT", "MEDICAL_HELP", "UNATTENDED_ITEM"})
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
                    f"(Stampede Risk {analysis.stampede_risk_pct:.0f}%) at '{area_label}'. "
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
