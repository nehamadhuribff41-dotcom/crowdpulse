"""AI-Powered Abandoned / Unattended Object Detection Module for CrowdPulse.

Detects potentially unattended bags, backpacks, suitcases, handbags, and boxes
using either:
  1. YOLO object classes (backpack=24, umbrella=25, handbag=26, suitcase=28) when loaded, or
  2. OpenCV foreground/background-subtraction stationary object tracking (always available, CPU-fast).

Strict human-in-the-loop safety design:
  - NEVER labels an object as "dangerous", "weapon", or "explosive".
  - Classifies unattended stationary items as:
    "POTENTIALLY_UNATTENDED — HUMAN VERIFICATION REQUIRED".
  - Tracks proximity to nearest detected person, stationary dwell time, camera ID, and category.
  - Supports security personnel review statuses: PENDING_REVIEW, VERIFIED, RESOLVED, FALSE_POSITIVE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import math
from typing import Any, Optional

import cv2
import numpy as np

from core.database import CrowdDatabase

# COCO object classes relevant for unattended-item screening
COCO_BAG_CLASSES = {
    24: "Backpack",
    25: "Umbrella",
    26: "Handbag",
    28: "Suitcase",
}

REVIEW_STATUSES = ("PENDING_REVIEW", "VERIFIED", "RESOLVED", "FALSE_POSITIVE")


@dataclass
class TrackedObjectState:
    object_id: int
    category: str
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    centroid: tuple[float, float]
    first_seen_sec: float
    last_seen_sec: float
    stationary_sec: float = 0.0
    unattended_sec: float = 0.0
    nearest_person_px: float = 9999.0
    is_unattended_alert: bool = False
    alert_logged: bool = False
    missed_frames: int = 0
    confidence: float = 0.80


@dataclass
class ObjectScanResult:
    annotated_bgr: np.ndarray
    tracked_objects: list[TrackedObjectState] = field(default_factory=list)
    new_alerts: list[dict[str, Any]] = field(default_factory=list)
    active_unattended_count: int = 0
    data_mode: str = "LIVE_DATA"
    backend_used: str = "opencv_stationary_bg"


class AbandonedObjectDetector:
    """Tracks stationary objects, checks proximity to people, and raises human-review alerts."""

    def __init__(
        self,
        db: Optional[CrowdDatabase] = None,
        dwell_threshold_sec: float = 12.0,
        owner_radius_px: float = 95.0,
        move_tolerance_px: float = 14.0,
        match_distance_px: float = 55.0,
        max_missed_frames: int = 12,
        yolo_model: Any = None,
    ):
        self.db = db
        self.dwell_threshold_sec = float(dwell_threshold_sec)
        self.owner_radius_px = float(owner_radius_px)
        self.move_tolerance_px = float(move_tolerance_px)
        self.match_distance_px = float(match_distance_px)
        self.max_missed_frames = int(max_missed_frames)
        self.yolo_model = yolo_model
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=True)
        self._next_id = 1
        self._tracks: dict[int, TrackedObjectState] = {}

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
        self._bg_sub = cv2.createBackgroundSubtractorMOG2(history=120, varThreshold=32, detectShadows=True)

    def _detect_candidate_objects(
        self,
        frame_bgr: np.ndarray,
        person_boxes: list[tuple[int, int, int, int]],
    ) -> tuple[list[tuple[tuple[int, int, int, int], str, float]], str]:
        """Detect bag/stationary object bounding boxes via YOLO (if loaded) or MOG2 contour fallback."""
        if self.yolo_model is not None:
            try:
                preds = self.yolo_model.predict(
                    frame_bgr,
                    classes=list(COCO_BAG_CLASSES.keys()),
                    conf=0.28,
                    verbose=False,
                )
                out: list[tuple[tuple[int, int, int, int], str, float]] = []
                for p in preds:
                    if p.boxes is None:
                        continue
                    for box in p.boxes:
                        cls_id = int(box.cls[0])
                        cat = COCO_BAG_CLASSES.get(cls_id, "Bag / Item")
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        out.append(((x1, y1, x2, y2), cat, conf))
                return out, "yolo_coco_bags"
            except Exception:
                pass

        # CPU-efficient OpenCV MOG2 stationary-item fallback (excludes detected person regions)
        fg = self._bg_sub.apply(frame_bgr, learningRate=0.008)
        fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

        # Mask out detected person bounding boxes so moving pedestrians aren't flagged as luggage
        for px1, py1, px2, py2 in person_boxes:
            cv2.rectangle(fg, (max(0, px1), max(0, py1)), (min(fg.shape[1] - 1, px2), min(fg.shape[0] - 1, py2)), 0, -1)

        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands: list[tuple[tuple[int, int, int, int], str, float]] = []
        fh, fw = frame_bgr.shape[:2]
        min_area = max(320.0, (fw * fh) * 0.0008)
        max_area = (fw * fh) * 0.08
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area or area > max_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            ar = w / max(1.0, float(h))
            if ar < 0.30 or ar > 3.2:
                continue
            cat = "Suitcase / Box" if area > 1800 else ("Backpack / Bag" if ar < 1.3 else "Handbag / Item")
            conf = float(min(0.92, 0.55 + (area / 8000.0) * 0.35))
            cands.append(((x, y, x + w, y + h), cat, conf))
        return cands, "opencv_stationary_bg"

    @staticmethod
    def _centroid(box: tuple[int, int, int, int]) -> tuple[float, float]:
        return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)

    @staticmethod
    def _nearest_person_dist(obj_c: tuple[float, float], person_boxes: list[tuple[int, int, int, int]]) -> float:
        if not person_boxes:
            return 9999.0
        ox, oy = obj_c
        best = 9999.0
        for px1, py1, px2, py2 in person_boxes:
            pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
            d = math.hypot(ox - pcx, oy - pcy)
            if d < best:
                best = d
        return best

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        elapsed_sec: float,
        person_boxes: Optional[list[tuple[int, int, int, int]]] = None,
        explicit_objects: Optional[list[tuple[tuple[int, int, int, int], str, float]]] = None,
        camera_id: str = "CAM-01",
        zone_id: str = "Z5",
        data_mode: str = "LIVE_DATA",
        log_to_db: bool = True,
    ) -> ObjectScanResult:
        """Update object tracks, compute unattended dwell time, draw overlays, and log alerts."""
        p_boxes = person_boxes or []
        if explicit_objects is not None:
            detections = explicit_objects
            backend = "simulated_cctv_objects" if data_mode == "DEMO_MODE" else "explicit_detections"
        else:
            detections, backend = self._detect_candidate_objects(frame_bgr, p_boxes)

        matched_ids: set[int] = set()
        for box, cat, conf in detections:
            c = self._centroid(box)
            best_tid = None
            best_dist = self.match_distance_px
            for tid, tr in self._tracks.items():
                if tid in matched_ids:
                    continue
                d = math.hypot(c[0] - tr.centroid[0], c[1] - tr.centroid[1])
                if d < best_dist:
                    best_dist = d
                    best_tid = tid

            near_p = self._nearest_person_dist(c, p_boxes)
            if best_tid is None:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = TrackedObjectState(
                    object_id=tid,
                    category=cat,
                    bbox=box,
                    centroid=c,
                    first_seen_sec=elapsed_sec,
                    last_seen_sec=elapsed_sec,
                    nearest_person_px=near_p,
                    confidence=conf,
                )
                matched_ids.add(tid)
            else:
                tr = self._tracks[best_tid]
                dt = max(0.0, elapsed_sec - tr.last_seen_sec)
                moved = math.hypot(c[0] - tr.centroid[0], c[1] - tr.centroid[1])
                tr.bbox = box
                tr.centroid = c
                tr.last_seen_sec = elapsed_sec
                tr.missed_frames = 0
                tr.nearest_person_px = near_p
                tr.confidence = max(tr.confidence * 0.7 + conf * 0.3, conf)
                if moved <= self.move_tolerance_px:
                    tr.stationary_sec += dt
                else:
                    tr.stationary_sec = 0.0
                    tr.unattended_sec = 0.0
                    tr.is_unattended_alert = False
                if near_p > self.owner_radius_px:
                    tr.unattended_sec += dt
                else:
                    # Someone is right next to the item -> reset unattended timer
                    tr.unattended_sec = max(0.0, tr.unattended_sec - dt * 2.0)
                    tr.is_unattended_alert = False
                matched_ids.add(best_tid)

        # Age out vanished objects
        stale = []
        for tid, tr in self._tracks.items():
            if tid not in matched_ids:
                tr.missed_frames += 1
                if tr.missed_frames > self.max_missed_frames:
                    stale.append(tid)
        for tid in stale:
            del self._tracks[tid]

        out = frame_bgr.copy()
        new_alerts: list[dict[str, Any]] = []
        active_cnt = 0

        # Draw subtle person boxes for proximity context
        for px1, py1, px2, py2 in p_boxes:
            cv2.rectangle(out, (px1, py1), (px2, py2), (96, 165, 250), 1)

        for tr in self._tracks.values():
            x1, y1, x2, y2 = tr.bbox
            if tr.unattended_sec >= self.dwell_threshold_sec and tr.stationary_sec >= self.dwell_threshold_sec * 0.8:
                tr.is_unattended_alert = True
                active_cnt += 1
                box_col = (0, 140, 255)  # Orange-amber (human review, NOT labeled "dangerous")
                lbl = f"UNATTENDED? {tr.category} #{tr.object_id} ({tr.unattended_sec:.0f}s)"
                if not tr.alert_logged:
                    tr.alert_logged = True
                    rec = {
                        "camera_id": camera_id,
                        "zone_id": zone_id,
                        "object_category": tr.category,
                        "track_id": f"OBJ-{tr.object_id:03d}",
                        "stationary_sec": round(tr.stationary_sec, 1),
                        "unattended_sec": round(tr.unattended_sec, 1),
                        "nearest_person_px": round(tr.nearest_person_px, 1),
                        "confidence": round(tr.confidence, 3),
                        "status": "PENDING_REVIEW",
                        "review_note": "Potentially unattended item — human verification required",
                        "data_mode": data_mode,
                        "detected_at": datetime.now(timezone.utc).isoformat(),
                    }
                    if log_to_db and self.db is not None:
                        aid = self.db.log_abandoned_object_alert(rec)
                        rec["alert_id"] = aid
                    new_alerts.append(rec)
            elif tr.unattended_sec >= self.dwell_threshold_sec * 0.45:
                box_col = (36, 214, 250)  # Yellow watch
                lbl = f"WATCH {tr.category} #{tr.object_id} ({tr.unattended_sec:.0f}s)"
            else:
                box_col = (129, 185, 16)  # Green attended / brief
                lbl = f"{tr.category} #{tr.object_id} ({tr.nearest_person_px:.0f}px)"

            cv2.rectangle(out, (x1, y1), (x2, y2), box_col, 2)
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, _), _ = cv2.getTextSize(lbl, font, 0.44, 1)
            py = max(18, y1 - 8)
            cv2.rectangle(out, (x1, py - 15), (min(out.shape[1] - 1, x1 + tw + 8), py + 4), (12, 17, 28), -1)
            cv2.putText(out, lbl, (x1 + 4, py), font, 0.44, box_col, 1, cv2.LINE_AA)

        return ObjectScanResult(
            annotated_bgr=out,
            tracked_objects=list(self._tracks.values()),
            new_alerts=new_alerts,
            active_unattended_count=active_cnt,
            data_mode=data_mode,
            backend_used=backend,
        )


def run_abandoned_bag_simulation(
    db: Optional[CrowdDatabase] = None,
    camera_id: str = "CAM-GATE-N",
    zone_id: str = "Z1",
    dwell_threshold_sec: float = 10.0,
    owner_radius_px: float = 95.0,
    log_to_db: bool = True,
) -> tuple[list[ObjectScanResult], list[dict[str, Any]]]:
    """Deterministic SIMULATED CCTV walkthrough: passenger sets backpack down, walks away, alert fires."""
    det = AbandonedObjectDetector(
        db=db,
        dwell_threshold_sec=dwell_threshold_sec,
        owner_radius_px=owner_radius_px,
    )
    w, h = 640, 360
    results: list[ObjectScanResult] = []
    all_alerts: list[dict[str, Any]] = []
    bag_box = (290, 210, 336, 252)

    for step in range(18):
        t_sec = step * 1.5  # 0s .. 25.5s
        frame = np.full((h, w, 3), (22, 28, 40), dtype=np.uint8)
        for gx in range(0, w, 64):
            cv2.line(frame, (gx, 0), (gx, h), (32, 40, 56), 1)
        for gy in range(0, h, 64):
            cv2.line(frame, (0, gy), (w, gy), (32, 40, 56), 1)
        cv2.putText(frame, f"SIMULATED CCTV • {camera_id} ({zone_id}) • T+{t_sec:.1f}s", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 158, 11), 1, cv2.LINE_AA)

        # Draw backpack fixture
        cv2.rectangle(frame, (bag_box[0], bag_box[1]), (bag_box[2], bag_box[3]), (65, 82, 128), -1)
        cv2.rectangle(frame, (bag_box[0] + 10, bag_box[1] + 6), (bag_box[2] - 10, bag_box[1] + 16), (95, 118, 175), -1)

        # Passenger stands near bag until step 3 (4.5s), then walks steadily rightward away from bag
        if step <= 3:
            px = 260 + step * 6
        else:
            px = min(w - 50, 280 + (step - 3) * 28)
        person_box = (px - 18, 145, px + 18, 260)
        cv2.rectangle(frame, (person_box[0], person_box[1]), (person_box[2], person_box[3]), (110, 145, 195), -1)
        cv2.circle(frame, (px, 132), 13, (175, 195, 225), -1)

        # Distant passerby stays on far left (>180 px away)
        bystander_box = (60, 155, 92, 255)
        cv2.rectangle(frame, (bystander_box[0], bystander_box[1]), (bystander_box[2], bystander_box[3]), (90, 110, 135), -1)
        cv2.circle(frame, (76, 142), 11, (150, 165, 185), -1)

        res = det.process_frame(
            frame,
            elapsed_sec=t_sec,
            person_boxes=[person_box, bystander_box],
            explicit_objects=[(bag_box, "Backpack", 0.91)],
            camera_id=camera_id,
            zone_id=zone_id,
            data_mode="DEMO_MODE",
            log_to_db=log_to_db,
        )
        results.append(res)
        all_alerts.extend(res.new_alerts)
    return results, all_alerts
