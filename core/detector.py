"""AI-based crowd detection & multi-object tracking.

Supports three interchangeable modes:
1. 'yolo_bytetrack': YOLOv8 person detection + ByteTrack MOT via ultralytics.
2. 'opencv_mog2': Fast background-subtraction + centroid/IOU tracker (CPU fallback / fixed CCTV).
3. 'blob_overhead': Adaptive color/dark-blob detector tuned for overhead synthetic/aerial CCTV feeds.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, Optional

import cv2
import numpy as np

from config.settings import YOLO_MODEL_NAME


@dataclass
class TrackedPerson:
    track_id: int
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    foot_xy: tuple[float, float]  # bottom-center anchor in pixels
    center_xy: tuple[float, float]
    vx: float = 0.0  # px/sec
    vy: float = 0.0  # px/sec
    speed_mps: float = 0.0
    heading_rad: float = 0.0
    history: list[tuple[float, float]] = field(default_factory=list)


class CentroidTracker:
    """Lightweight Euclidean nearest-neighbor multi-object tracker (for fallback modes)."""

    def __init__(self, max_disappeared: int = 12, max_distance: float = 55.0, history_len: int = 20):
        self.next_id = 1
        self.objects: dict[int, tuple[float, float]] = {}
        self.bboxes: dict[int, tuple[int, int, int, int]] = {}
        self.disappeared: dict[int, int] = {}
        self.trails: dict[int, Deque[tuple[float, float, float]]] = {}  # (x, y, t)
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance
        self.history_len = history_len

    def reset(self) -> None:
        self.next_id = 1
        self.objects.clear()
        self.bboxes.clear()
        self.disappeared.clear()
        self.trails.clear()

    def update(
        self,
        detections: list[tuple[int, int, int, int, float]],
        timestamp: float,
        px_per_meter: float = 18.0,
    ) -> list[TrackedPerson]:
        if len(detections) == 0:
            for tid in list(self.disappeared.keys()):
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self._deregister(tid)
            return []

        input_centroids = np.array(
            [((b[0] + b[2]) * 0.5, float(b[3])) for b in detections], dtype=np.float32
        )

        matched_tracks: list[tuple[int, tuple[int, int, int, int, float]]] = []
        if len(self.objects) == 0:
            for i, det in enumerate(detections):
                tid = self._register(tuple(input_centroids[i]), det[:4], timestamp)
                matched_tracks.append((tid, det))
        else:
            object_ids = list(self.objects.keys())
            object_centroids = np.array([self.objects[tid] for tid in object_ids], dtype=np.float32)

            # Pairwise Euclidean distance matrix
            diff = object_centroids[:, None, :] - input_centroids[None, :, :]
            D = np.linalg.norm(diff, axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows: set[int] = set()
            used_cols: set[int] = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue
                tid = object_ids[row]
                det = detections[col]
                self.objects[tid] = (float(input_centroids[col, 0]), float(input_centroids[col, 1]))
                self.bboxes[tid] = det[:4]
                self.disappeared[tid] = 0
                self.trails[tid].append((self.objects[tid][0], self.objects[tid][1], timestamp))
                used_rows.add(row)
                used_cols.add(col)
                matched_tracks.append((tid, det))

            unused_rows = set(range(D.shape[0])) - used_rows
            unused_cols = set(range(D.shape[1])) - used_cols

            for row in unused_rows:
                tid = object_ids[row]
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self._deregister(tid)

            for col in unused_cols:
                det = detections[col]
                tid = self._register(tuple(input_centroids[col]), det[:4], timestamp)
                matched_tracks.append((tid, det))

        results: list[TrackedPerson] = []
        for tid, det in matched_tracks:
            x1, y1, x2, y2, conf = det
            trail = list(self.trails[tid])
            vx = vy = 0.0
            if len(trail) >= 2:
                x0, y0, t0 = trail[max(0, len(trail) - 5)]
                x_cur, y_cur, t_cur = trail[-1]
                dt = max(1e-3, t_cur - t0)
                vx = (x_cur - x0) / dt
                vy = (y_cur - y0) / dt
            speed_px = math.hypot(vx, vy)
            results.append(
                TrackedPerson(
                    track_id=tid,
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=float(conf),
                    foot_xy=((x1 + x2) * 0.5, float(y2)),
                    center_xy=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                    vx=vx,
                    vy=vy,
                    speed_mps=min(6.0, speed_px / max(1.0, px_per_meter)),
                    heading_rad=math.atan2(vy, vx) if speed_px > 2.0 else 0.0,
                    history=[(p[0], p[1]) for p in trail],
                )
            )
        return results

    def _register(self, centroid: tuple[float, float], bbox: tuple[int, int, int, int], timestamp: float) -> int:
        tid = self.next_id
        self.next_id += 1
        self.objects[tid] = (float(centroid[0]), float(centroid[1]))
        self.bboxes[tid] = bbox
        self.disappeared[tid] = 0
        q: Deque[tuple[float, float, float]] = deque(maxlen=self.history_len)
        q.append((float(centroid[0]), float(centroid[1]), timestamp))
        self.trails[tid] = q
        return tid

    def _deregister(self, tid: int) -> None:
        self.objects.pop(tid, None)
        self.bboxes.pop(tid, None)
        self.disappeared.pop(tid, None)
        self.trails.pop(tid, None)


class CrowdDetector:
    """Unified YOLOv8+ByteTrack, OpenCV MOG2, and Overhead Blob crowd detector/tracker."""

    def __init__(
        self,
        mode: str = "yolo_bytetrack",
        model_name: str = YOLO_MODEL_NAME,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.45,
        imgsz: int = 640,
        px_per_meter: float = 18.0,
    ):
        self.mode = mode
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.px_per_meter = px_per_meter
        self._model = None
        self._model_error: Optional[str] = None
        self._trails: dict[int, Deque[tuple[float, float, float]]] = {}
        self._mog2 = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)
        self._centroid_tracker = CentroidTracker(max_disappeared=10, max_distance=50.0)
        self._last_backend_used = mode

    @property
    def backend_used(self) -> str:
        return self._last_backend_used

    @property
    def model_error(self) -> Optional[str]:
        return self._model_error

    def reset_tracker(self) -> None:
        self._trails.clear()
        self._centroid_tracker.reset()
        self._mog2 = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)

    def _ensure_yolo(self) -> bool:
        if self._model is not None:
            return True
        if self._model_error is not None:
            return False
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)
            return True
        except Exception as exc:
            self._model_error = str(exc)
            return False

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        ground_truth_agents: Optional[list[dict]] = None,
    ) -> list[TrackedPerson]:
        """Run detection + tracking and return TrackedPerson objects."""
        if ground_truth_agents is not None:
            self._last_backend_used = "simulation_telemetry"
            return self._from_ground_truth(ground_truth_agents, timestamp)

        if self.mode == "yolo_bytetrack" and self._ensure_yolo():
            try:
                self._last_backend_used = "yolo_bytetrack"
                return self._run_yolo_bytetrack(frame_bgr, timestamp)
            except Exception as exc:
                self._model_error = str(exc)
                # Fall back seamlessly to OpenCV MOG2
                self._last_backend_used = "opencv_mog2_fallback"
                return self._run_opencv_mog2(frame_bgr, timestamp)

        if self.mode == "blob_overhead":
            self._last_backend_used = "blob_overhead"
            return self._run_overhead_blob(frame_bgr, timestamp)

        self._last_backend_used = "opencv_mog2"
        return self._run_opencv_mog2(frame_bgr, timestamp)

    def _run_yolo_bytetrack(self, frame_bgr: np.ndarray, timestamp: float) -> list[TrackedPerson]:
        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],  # person class only
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            max_det=300,
            verbose=False,
        )
        tracked: list[TrackedPerson] = []
        if not results:
            return tracked

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return tracked

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.int().cpu().numpy() if boxes.id is not None else np.arange(1, len(xyxy) + 1)

        active_ids: set[int] = set()
        for box, conf, tid in zip(xyxy, confs, ids):
            tid_int = int(tid)
            active_ids.add(tid_int)
            x1, y1, x2, y2 = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            fx, fy = (x1 + x2) * 0.5, float(y2)
            q = self._trails.setdefault(tid_int, deque(maxlen=20))
            q.append((fx, fy, timestamp))
            vx = vy = 0.0
            if len(q) >= 2:
                x0, y0, t0 = q[max(0, len(q) - 5)]
                dt = max(1e-3, timestamp - t0)
                vx = (fx - x0) / dt
                vy = (fy - y0) / dt
            speed_px = math.hypot(vx, vy)
            tracked.append(
                TrackedPerson(
                    track_id=tid_int,
                    bbox=(x1, y1, x2, y2),
                    confidence=float(conf),
                    foot_xy=(fx, fy),
                    center_xy=((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                    vx=vx,
                    vy=vy,
                    speed_mps=min(6.0, speed_px / max(1.0, self.px_per_meter)),
                    heading_rad=math.atan2(vy, vx) if speed_px > 2.0 else 0.0,
                    history=[(p[0], p[1]) for p in q],
                )
            )

        # Prune stale trails
        if len(self._trails) > 800:
            stale = [k for k, v in self._trails.items() if k not in active_ids and (timestamp - v[-1][2]) > 5.0]
            for k in stale:
                self._trails.pop(k, None)

        return tracked

    def _run_opencv_mog2(self, frame_bgr: np.ndarray, timestamp: float) -> list[TrackedPerson]:
        fg = self._mog2.apply(frame_bgr)
        # Drop shadows (value 127) and keep strong foreground (255)
        _, mask = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[tuple[int, int, int, int, float]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 65 <= area <= 12000:
                x, y, w, h = cv2.boundingRect(cnt)
                detections.append((x, y, x + w, y + h, 0.72))

        return self._centroid_tracker.update(detections, timestamp, self.px_per_meter)

    def _run_overhead_blob(self, frame_bgr: np.ndarray, timestamp: float) -> list[TrackedPerson]:
        """Detect bright/colored person markers in overhead synthetic/drone CCTV scenes."""
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # High saturation or bright pedestrian markers stand out from dark concrete floor
        sat_mask = hsv[:, :, 1] > 55
        val_mask = hsv[:, :, 2] > 95
        mask = ((sat_mask & val_mask).astype(np.uint8)) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[tuple[int, int, int, int, float]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if 28 <= area <= 900:
                x, y, w, h = cv2.boundingRect(cnt)
                detections.append((x, y, x + w, y + h, 0.88))
        return self._centroid_tracker.update(detections, timestamp, self.px_per_meter)

    def _from_ground_truth(self, agents: list[dict], timestamp: float) -> list[TrackedPerson]:
        tracked: list[TrackedPerson] = []
        for ag in agents:
            tid = int(ag["id"])
            x, y = float(ag["x"]), float(ag["y"])
            r = int(ag.get("radius", 6))
            vx, vy = float(ag.get("vx", 0.0)), float(ag.get("vy", 0.0))
            speed_px = math.hypot(vx, vy)
            q = self._trails.setdefault(tid, deque(maxlen=16))
            q.append((x, y, timestamp))
            tracked.append(
                TrackedPerson(
                    track_id=tid,
                    bbox=(int(x - r), int(y - r * 1.4), int(x + r), int(y + r)),
                    confidence=0.98,
                    foot_xy=(x, y),
                    center_xy=(x, y),
                    vx=vx,
                    vy=vy,
                    speed_mps=float(ag.get("speed_mps", speed_px / max(1.0, self.px_per_meter))),
                    heading_rad=math.atan2(vy, vx) if speed_px > 1.0 else 0.0,
                    history=[(p[0], p[1]) for p in q],
                )
            )
        return tracked
