"""Mobile Field Camera & Citizen/Coordinator Blind-Spot Crowd Analyzer.

Processes photos, live HTTPS browser camera snapshots (`st.camera_input`), and short
uploaded videos from citizens or zone coordinators covering areas NOT covered by
fixed CCTV.

Privacy-by-design:
  - Uses strictly ANONYMOUS person detection (YOLOv8n when available locally,
    OpenCV HOG multi-scale pedestrian detector + optional YuNet anonymous head
    count fallback on slim Cloud Run containers).
  - Zero facial embeddings or personal identities are computed or persisted.
  - High-risk / critical findings or flagged hazards (Blocked Exit, Medical Help,
    Unattended Item) can automatically alert that zone's assigned coordinators.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Any, Optional
import uuid

import cv2
import numpy as np

from config.settings import UPLOADS_DIR, YUNET_MODEL_PATH
from core.database import CrowdDatabase
from core.emergency_assistant import compute_safety_score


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


def _resize_mobile(img: np.ndarray, max_side: int = MAX_MOBILE_SIDE) -> np.ndarray:
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img
    scale = max_side / float(longest)
    return cv2.resize(img, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)


def _build_safety_heatmap(frame_bgr: np.ndarray, boxes: list[tuple[int, int, int, int]], alpha: float = 0.36) -> np.ndarray:
    """Render Green -> Yellow -> Orange -> Red safety density overlay around anonymous detections."""
    if not boxes:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    heat = np.zeros((h, w), dtype=np.float32)
    sigma = max(24.0, min(w, h) * 0.085)
    for x1, y1, x2, y2 in boxes:
        cx = int(np.clip((x1 + x2) * 0.5, 0, w - 1))
        cy = int(np.clip(y1 + (y2 - y1) * 0.65, 0, h - 1))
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
    # Build custom G -> Y -> O -> R colormap LUT
    lut = np.zeros((256, 1, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        if t < 0.33:
            k = t / 0.33
            # Green (#10B981) -> Yellow (#FACC15) in BGR
            lut[i, 0] = (int(129 * (1 - k) + 21 * k), int(185 * (1 - k) + 204 * k), int(16 * (1 - k) + 250 * k))
        elif t < 0.66:
            k = (t - 0.33) / 0.33
            # Yellow -> Orange (#F97316) in BGR
            lut[i, 0] = (int(21 * (1 - k) + 22 * k), int(204 * (1 - k) + 115 * k), int(250 * (1 - k) + 249 * k))
        else:
            k = (t - 0.66) / 0.34
            # Orange -> Red (#EF4444) in BGR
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


class MobileCrowdAnalyzer:
    """Fast anonymous person detector tuned for mobile camera photos & short video clips."""

    def __init__(self, yunet_path: Path = YUNET_MODEL_PATH):
        self._hog = None
        if hasattr(cv2, "HOGDescriptor") and hasattr(cv2, "HOGDescriptor_getDefaultPeopleDetector"):
            try:
                hog = cv2.HOGDescriptor()
                hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
                self._hog = hog
            except Exception:
                self._hog = None
        self._yunet_path = Path(yunet_path)
        self._yunet = None
        self._yunet_size = (0, 0)
        self._yolo = None
        self._yolo_checked = False

        if self._yunet_path.exists():
            try:
                self._yunet = cv2.FaceDetectorYN.create(str(self._yunet_path), "", (640, 480), 0.50, 0.35, 5000)
                self._yunet_size = (640, 480)
            except Exception:
                self._yunet = None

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

    def _detect_silhouettes_cv(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Fast OpenCV 5-compatible upright silhouette/crowd-blob detector (for rear-facing/overhead shots)."""
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        # Adaptive dark/bright foreground blobs relative to local floor background
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        bg = cv2.GaussianBlur(blur, (51, 51), 0)
        diff = cv2.absdiff(blur, bg)
        _, mask = cv2.threshold(diff, 28, 255, cv2.THRESH_BINARY)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 15))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(350.0, (w * h) * 0.0012)
        max_area = (w * h) * 0.18
        boxes: list[tuple[int, int, int, int]] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            ar = bh / max(1.0, float(bw))
            # Filter to roughly human/upright or overhead cluster aspect ratios
            if ar < 0.45 or ar > 4.2:
                continue
            boxes.append((int(x), int(y), int(min(w - 1, x + bw)), int(min(h - 1, y + bh))))
        boxes.sort(key=lambda b: -((b[2] - b[0]) * (b[3] - b[1])))
        return boxes[:60]

    def _detect_people_anon(self, frame_bgr: np.ndarray) -> tuple[list[tuple[int, int, int, int]], str]:
        """Return anonymous person/head bounding boxes (never stores identity)."""
        yolo = self._try_load_yolo()
        if yolo is not None:
            try:
                res = yolo.predict(frame_bgr, classes=[0], conf=0.25, imgsz=640, verbose=False)[0]
                boxes = []
                if res.boxes is not None:
                    for b in res.boxes.xyxy.cpu().numpy():
                        boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))
                return boxes, "yolov8n_anonymous"
            except Exception:
                pass

        h, w = frame_bgr.shape[:2]
        body_boxes: list[tuple[int, int, int, int]] = []
        backend_parts: list[str] = []

        # Tier 2a: OpenCV HOG when available (OpenCV 4.x)
        if self._hog is not None:
            try:
                rects, weights = self._hog.detectMultiScale(
                    frame_bgr,
                    winStride=(8, 8),
                    padding=(8, 8),
                    scale=1.06,
                )
                scored = []
                for (x, y, bw, bh), wt in zip(rects, weights if len(weights) else []):
                    sc = float(wt[0]) if hasattr(wt, "__len__") else float(wt)
                    if sc < 0.35:
                        continue
                    scored.append((sc, (int(x), int(y), int(min(w - 1, x + bw)), int(min(h - 1, y + bh)))))
                scored.sort(key=lambda t: -t[0])
                for _, box in scored:
                    if all(_iou(box, kept) < 0.35 for kept in body_boxes):
                        body_boxes.append(box)
                if body_boxes:
                    backend_parts.append("opencv_hog")
            except Exception:
                pass

        # Tier 2b: OpenCV 5-compatible adaptive silhouette/blob detector when HOG unavailable
        if not body_boxes and self._hog is None:
            body_boxes = self._detect_silhouettes_cv(frame_bgr)
            backend_parts.append("opencv_silhouette")

        # Tier 2c: YuNet anonymous head/face count ONLY (never computes embeddings or identities)
        head_boxes: list[tuple[int, int, int, int]] = []
        if self._yunet is not None:
            try:
                if self._yunet_size != (w, h):
                    self._yunet.setInputSize((w, h))
                    self._yunet_size = (w, h)
                _, faces = self._yunet.detect(frame_bgr)
                if faces is not None:
                    for f in faces:
                        fx, fy, fw, fh = int(max(0, f[0])), int(max(0, f[1])), int(f[2]), int(f[3])
                        fb = (fx, fy, min(w - 1, fx + fw), min(h - 1, fy + fh))
                        cx, cy = (fb[0] + fb[2]) * 0.5, (fb[1] + fb[3]) * 0.5
                        if not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in body_boxes):
                            head_boxes.append(fb)
                    if head_boxes:
                        backend_parts.append("yunet_anon")
            except Exception:
                pass

        combined = body_boxes + head_boxes
        backend = "+".join(backend_parts) if backend_parts else "opencv_silhouette_anon"
        return combined, f"{backend}_anon" if not backend.endswith("_anon") else backend

    def _annotate(
        self,
        frame_bgr: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
        safety_score: float,
        safety_lbl: str,
        safety_color_hex: str,
        density: float,
        area_label: str,
    ) -> np.ndarray:
        out = _build_safety_heatmap(frame_bgr, boxes, alpha=0.38)
        h, w = out.shape[:2]
        hx = safety_color_hex.lstrip("#")
        col_bgr = (int(hx[4:6], 16), int(hx[2:4], 16), int(hx[0:2], 16))

        for i, (x1, y1, x2, y2) in enumerate(boxes, start=1):
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 229, 0), 2)
            lbl = f"ANON #{i}"
            cv2.putText(out, lbl, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 229, 0), 1, cv2.LINE_AA)

        # Crisp top overlay bar
        cv2.rectangle(out, (0, 0), (w, 34), (11, 18, 33), -1)
        cv2.line(out, (0, 34), (w, 34), col_bgr, 2)
        hud = f"{area_label[:26]} | Count: {len(boxes)} | Density: {density:.2f}/m2 | Safety: {safety_score:.0f}/100 ({safety_lbl})"
        cv2.putText(out, hud, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 252), 1, cv2.LINE_AA)
        return out

    def _score_from_count(self, count: int, est_area_m2: float, risk_flag: str) -> tuple[float, float, str, str]:
        area = max(4.0, float(est_area_m2))
        density = float(count) / area
        # Map Fruin density scale (0 -> 4.0+ p/m²) + optional human-reported hazard flag
        risk = float(np.clip((density / 4.0) * 100.0, 0.0, 100.0))
        if risk_flag == "BLOCKED_EXIT":
            risk = max(risk, 75.0)
        elif risk_flag == "MEDICAL_HELP":
            risk = max(risk, 82.0)
        elif risk_flag == "OVERCROWDED":
            risk = max(risk, 68.0)
        elif risk_flag == "UNATTENDED_ITEM":
            risk = max(risk, 55.0)
        s_score, s_lbl, s_col = compute_safety_score(risk)
        return round(density, 2), round(risk, 1), s_score, f"{s_lbl}|{s_col}"

    def analyze_image(
        self,
        image_bgr: np.ndarray,
        est_area_m2: float = 25.0,
        area_label: str = "Mobile Blind Spot",
        risk_flag: str = "NONE",
    ) -> MobileAnalysisResult:
        t0 = time.perf_counter()
        work = _resize_mobile(image_bgr)
        boxes, backend = self._detect_people_anon(work)
        cnt = len(boxes)
        density, risk, s_score, packed = self._score_from_count(cnt, est_area_m2, risk_flag)
        s_lbl, s_col = packed.split("|")
        ann = self._annotate(work, boxes, s_score, s_lbl, s_col, density, area_label)
        ms = (time.perf_counter() - t0) * 1000.0
        return MobileAnalysisResult(
            annotated_bgr=ann,
            original_bgr=work,
            people_count=cnt,
            peak_count=cnt,
            avg_count=float(cnt),
            frames_analyzed=1,
            est_area_m2=float(est_area_m2),
            density_ppm2=density,
            risk_score=risk,
            safety_score=s_score,
            safety_level=s_lbl,
            safety_color=s_col,
            detector_backend=backend,
            latency_ms=round(ms, 1),
            boxes=boxes,
        )

    def analyze_video_file(
        self,
        video_path: Path,
        est_area_m2: float = 25.0,
        area_label: str = "Mobile Blind Spot",
        risk_flag: str = "NONE",
        max_samples: int = 12,
    ) -> MobileAnalysisResult:
        """Sample up to max_samples evenly spaced frames from an uploaded mobile video clip."""
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError("Could not open uploaded video clip. Try MP4/MOV/AVI format.")

        total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        step = max(1, total_frames // max_samples)
        best_frame = None
        best_boxes: list[tuple[int, int, int, int]] = []
        counts: list[int] = []
        backend = "opencv_hog_anon"

        idx = 0
        while cap.isOpened() and len(counts) < max_samples:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, raw = cap.read()
            if not ret:
                break
            work = _resize_mobile(raw)
            boxes, backend = self._detect_people_anon(work)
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

        peak_c = max(counts)
        avg_c = float(np.mean(counts))
        density, risk, s_score, packed = self._score_from_count(peak_c, est_area_m2, risk_flag)
        s_lbl, s_col = packed.split("|")
        ann = self._annotate(best_frame, best_boxes, s_score, s_lbl, s_col, density, area_label)
        ms = (time.perf_counter() - t0) * 1000.0
        return MobileAnalysisResult(
            annotated_bgr=ann,
            original_bgr=best_frame,
            people_count=peak_c,
            peak_count=peak_c,
            avg_count=round(avg_c, 1),
            frames_analyzed=len(counts),
            est_area_m2=float(est_area_m2),
            density_ppm2=density,
            risk_score=risk,
            safety_score=s_score,
            safety_level=s_lbl,
            safety_color=s_col,
            detector_backend=backend,
            latency_ms=round(ms, 1),
            boxes=best_boxes,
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
                    f"({analysis.density_ppm2:.2f} p/m²) at blind spot '{area_label}'. "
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
            "reporter_name": reporter_name.strip() or "Anonymous Reporter",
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
