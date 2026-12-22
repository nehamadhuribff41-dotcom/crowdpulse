"""Automatic Bi-Directional IN/OUT People Counting Engine (YOLOv8 + ByteTrack + Tripwire)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from config.settings import FRAME_HEIGHT, FRAME_WIDTH, YOLO_MODEL_NAME
from core.coordinators import CoordinatorManager
from core.database import CrowdDatabase
from core.face_engine import DetectedFace, FaceRecognitionEngine


def classify_density_level(occupancy_pct: float, warn_pct: float = 40.0, high_pct: float = 70.0, crit_pct: float = 90.0) -> tuple[str, str]:
    """Return (level_label, hex_color) as LOW | MEDIUM | HIGH | CRITICAL."""
    if occupancy_pct >= crit_pct:
        return "CRITICAL", "#EF4444"
    if occupancy_pct >= high_pct:
        return "HIGH", "#F97316"
    if occupancy_pct >= warn_pct:
        return "MEDIUM", "#F59E0B"
    return "LOW", "#10B981"


@dataclass
class CrossingEvent:
    track_id: int
    direction: str  # "IN" or "OUT"
    timestamp_sec: float
    person_label: str = "Anonymous"


@dataclass
class CounterFrameResult:
    annotated_bgr: np.ndarray
    active_people: int
    total_in: int
    total_out: int
    current_crowd: int
    max_capacity: int
    occupancy_pct: float
    density_level: str
    density_color: str
    new_crossings: list[CrossingEvent] = field(default_factory=list)
    faces: list[DetectedFace] = field(default_factory=list)
    unique_faces: int = 0
    unique_recognized: int = 0
    capacity_alert_triggered: Optional[str] = None


class BidirectionalPeopleCounter:
    """Counts unique people entering (IN) and leaving (OUT) across a virtual tripwire with zero duplicates."""

    def __init__(
        self,
        location_id: str,
        location_name: str,
        max_capacity: int = 50,
        zone_id: str = "Z1",
        line_orientation: str = "horizontal",
        line_pos: float = 0.52,
        invert_direction: bool = False,
        baseline_occupancy: int = 0,
        deadband_px: float = 10.0,
        model_name: str = YOLO_MODEL_NAME,
        conf_threshold: float = 0.25,
        db: Optional[CrowdDatabase] = None,
        face_engine: Optional[FaceRecognitionEngine] = None,
        coordinator_mgr: Optional[CoordinatorManager] = None,
        notify_coordinators: bool = True,
        warn_pct: float = 40.0,
        high_pct: float = 70.0,
        crit_pct: float = 90.0,
    ):
        self.location_id = location_id
        self.location_name = location_name
        self.max_capacity = max(1, int(max_capacity))
        self.zone_id = zone_id
        self.line_orientation = line_orientation
        self.line_pos = float(np.clip(line_pos, 0.15, 0.85))
        self.invert_direction = bool(invert_direction)
        self.baseline_occupancy = max(0, int(baseline_occupancy))
        self.deadband_px = float(deadband_px)
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.db = db
        self.face_engine = face_engine
        self.coordinator_mgr = coordinator_mgr
        self.notify_coordinators = notify_coordinators
        self.warn_pct = warn_pct
        self.high_pct = high_pct
        self.crit_pct = crit_pct

        self._model = None
        self._model_unavailable = False
        self._mog2 = None
        self._centroid_tracker = None
        self._last_side: dict[int, int] = {}  # track_id -> -1 | +1 (ignoring deadband 0)
        self._counted_in_ids: set[int] = set()
        self._counted_out_ids: set[int] = set()
        self._trails: dict[int, deque] = {}
        self._last_density_level: str = "LOW"
        self._line_flash_col: Optional[tuple[int, int, int]] = None
        self._line_flash_frames: int = 0

        self.total_in = 0
        self.total_out = 0
        self.crossings_log: list[CrossingEvent] = []

    @property
    def current_crowd(self) -> int:
        return max(0, self.baseline_occupancy + self.total_in - self.total_out)

    def _ensure_model(self):
        if self._model_unavailable:
            return None
        if self._model is None:
            try:
                from ultralytics import YOLO

                self._model = YOLO(self.model_name)
            except Exception:
                self._model_unavailable = True
                return None
        return self._model

    def reset(self) -> None:
        self._last_side.clear()
        self._counted_in_ids.clear()
        self._counted_out_ids.clear()
        self._trails.clear()
        self._last_density_level = "LOW"
        self.total_in = 0
        self.total_out = 0
        self.crossings_log.clear()
        if self.face_engine is not None:
            self.face_engine.reset_session()

    def _signed_side(self, cx: float, cy: float, w: int, h: int) -> int:
        if self.line_orientation == "vertical":
            line_x = self.line_pos * w
            diff = cx - line_x
        else:
            line_y = self.line_pos * h
            diff = cy - line_y
        if abs(diff) <= self.deadband_px:
            return 0
        return 1 if diff > 0 else -1

    def update_tracks(
        self,
        tracks: list[tuple[int, tuple[int, int, int, int], float]],
        frame_w: int,
        frame_h: int,
        session_id: str,
        elapsed_sec: float,
        face_label_map: Optional[dict[int, str]] = None,
        log_to_db: bool = True,
    ) -> list[CrossingEvent]:
        """Pure crossing update logic (also directly unit-testable without running YOLO)."""
        new_events: list[CrossingEvent] = []
        for tid, (x1, y1, x2, y2), _ in tracks:
            cx = (x1 + x2) * 0.5
            cy = float(y2) if self.line_orientation == "horizontal" else (y1 + y2) * 0.5
            q = self._trails.setdefault(tid, deque(maxlen=18))
            q.append((cx, cy))

            side = self._signed_side(cx, cy, frame_w, frame_h)
            if side == 0:
                continue  # Inside hysteresis dead-band

            prev = self._last_side.get(tid)
            if prev is None:
                self._last_side[tid] = side
                continue

            if prev != side:
                # Default: moving -1 -> +1 (top→bottom or left→right) = IN; +1 -> -1 = OUT
                going_in = (prev == -1 and side == 1)
                if self.invert_direction:
                    going_in = not going_in

                direction = "IN" if going_in else "OUT"
                already = (tid in self._counted_in_ids) if direction == "IN" else (tid in self._counted_out_ids)
                if not already:
                    if direction == "IN":
                        self._counted_in_ids.add(tid)
                        self.total_in += 1
                        self._line_flash_col = (129, 185, 16)  # emerald
                    else:
                        self._counted_out_ids.add(tid)
                        self.total_out += 1
                        self._line_flash_col = (68, 68, 239)   # red
                    self._line_flash_frames = 8

                    label = (face_label_map or {}).get(tid, "Anonymous")
                    ev = CrossingEvent(track_id=tid, direction=direction, timestamp_sec=elapsed_sec, person_label=label)
                    new_events.append(ev)
                    self.crossings_log.append(ev)

                    if log_to_db and self.db is not None:
                        self.db.log_crossing_event(
                            session_id=session_id,
                            location_id=self.location_id,
                            gate_name=self.location_name,
                            track_id=tid,
                            direction=direction,
                            person_label=label,
                        )
                self._last_side[tid] = side

        if log_to_db and self.db is not None:
            self.db.update_location_counts(self.location_id, self.total_in, self.total_out, camera_status="ONLINE")
        return new_events

    def _check_capacity_alert(self, session_id: str, occupancy_pct: float, density_level: str) -> Optional[str]:
        """Fire deduplicated capacity breach / recovery alert and notify zone coordinators."""
        order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
        prev = self._last_density_level
        self._last_density_level = density_level

        if order[density_level] == order[prev]:
            return None

        # Only trigger persisted alert on escalation to HIGH/CRITICAL or recovery after HIGH/CRITICAL
        is_breach = density_level in {"HIGH", "CRITICAL"} and order[density_level] > order[prev]
        is_clear = density_level in {"LOW", "MEDIUM"} and prev in {"HIGH", "CRITICAL"}
        if not (is_breach or is_clear):
            return None

        if is_breach:
            msg = (
                f"[{self.location_name}] Capacity {density_level}: {self.current_crowd}/{self.max_capacity} "
                f"({occupancy_pct:.0f}% full | IN: {self.total_in}, OUT: {self.total_out})."
            )
        else:
            msg = (
                f"[{self.location_name}] Capacity RECOVERED to {density_level}: "
                f"{self.current_crowd}/{self.max_capacity} ({occupancy_pct:.0f}% full)."
            )

        sent_count = 0
        if self.notify_coordinators and self.coordinator_mgr is not None:
            if is_breach:
                sev = "CRITICAL" if density_level == "CRITICAL" else "WARNING"
                dispatched = self.coordinator_mgr.dispatch_zone_signal(
                    session_id=session_id,
                    zone_id=self.zone_id,
                    zone_name=self.location_name,
                    prev_state=prev,
                    new_state=density_level,
                    severity=sev,
                    risk_score=min(99.0, occupancy_pct),
                    density_ppm2=round(occupancy_pct / 22.0, 2),
                    behavior_tag="CAPACITY_BREACH",
                    action_text=f"Throttle gate entry at {self.location_name} and redirect crowd to alternate exits.",
                )
                sent_count = len(dispatched)
            elif is_clear:
                dispatched = self.coordinator_mgr.send_all_clear(
                    session_id=session_id,
                    zone_id=self.zone_id,
                    zone_name=self.location_name,
                    risk_score=round(occupancy_pct, 1),
                    density_ppm2=round(occupancy_pct / 22.0, 2),
                    prev_state=prev,
                )
                sent_count = len(dispatched)

        if self.db is not None:
            self.db.log_capacity_alert(
                location_id=self.location_id,
                location_name=self.location_name,
                density_level=density_level,
                current_crowd=self.current_crowd,
                max_capacity=self.max_capacity,
                occupancy_pct=occupancy_pct,
                message=msg,
                sent_to_coordinators=sent_count,
            )
        return msg

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        session_id: str,
        elapsed_sec: float,
        recognition_enabled: bool = False,
        blur_faces: bool = False,
        run_face_detection: bool = True,
        imgsz: int = 640,
        log_to_db: bool = True,
    ) -> CounterFrameResult:
        if frame_bgr.shape[1] != FRAME_WIDTH or frame_bgr.shape[0] != FRAME_HEIGHT:
            frame = cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        else:
            frame = frame_bgr.copy()
        h, w = frame.shape[:2]

        # 1. YOLOv8n + ByteTrack person tracking (graceful OpenCV MOG2 fallback when ultralytics/PyTorch is absent)
        tracks: list[tuple[int, tuple[int, int, int, int], float]] = []
        model = self._ensure_model()
        if model is not None:
            res = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=self.conf_threshold,
                iou=0.50,
                imgsz=imgsz,
                max_det=200,
                verbose=False,
            )[0]
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                ids = res.boxes.id.int().cpu().numpy() if res.boxes.id is not None else np.arange(1, len(xyxy) + 1)
                for b, c, tid in zip(xyxy, confs, ids):
                    tracks.append((int(tid), (int(b[0]), int(b[1]), int(b[2]), int(b[3])), float(c)))
        else:
            from core.detector import CentroidTracker

            if self._mog2 is None:
                self._mog2 = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=32, detectShadows=True)
            if self._centroid_tracker is None:
                self._centroid_tracker = CentroidTracker(max_disappeared=10, max_distance=55.0)
            fg = self._mog2.apply(frame)
            _, fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
            contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            dets: list[tuple[int, int, int, int, float]] = []
            for cnt in contours:
                if cv2.contourArea(cnt) < 420:
                    continue
                bx, by, bw, bh = cv2.boundingRect(cnt)
                dets.append((bx, by, bx + bw, by + bh, 0.70))
            for tp in self._centroid_tracker.update(dets, timestamp=elapsed_sec):
                tracks.append((tp.track_id, tp.bbox, tp.confidence))

        # 2. Optional simultaneous multi-face detection & consent-based recognition
        faces: list[DetectedFace] = []
        face_label_map: dict[int, str] = {}
        if run_face_detection and self.face_engine is not None and self.face_engine.models_ready:
            faces = self.face_engine.process_frame(
                frame,
                session_id=session_id,
                location_id=self.location_id,
                elapsed_sec=elapsed_sec,
                recognition_enabled=recognition_enabled,
                blur_faces=blur_faces,
                log_to_db=log_to_db,
            )
            # Associate recognized faces with enclosing person track boxes
            for fc in faces:
                if fc.is_recognized:
                    fx = fc.bbox[0] + fc.bbox[2] * 0.5
                    fy = fc.bbox[1] + fc.bbox[3] * 0.5
                    for tid, (x1, y1, x2, y2), _ in tracks:
                        if x1 <= fx <= x2 and y1 <= fy <= y2:
                            face_label_map[tid] = fc.full_name
                            break

        # 3. Update bi-directional IN/OUT tripwire counters
        new_crossings = self.update_tracks(tracks, w, h, session_id, elapsed_sec, face_label_map, log_to_db=log_to_db)

        occ_pct = round((self.current_crowd / float(self.max_capacity)) * 100.0, 1)
        density_lvl, density_col = classify_density_level(occ_pct, self.warn_pct, self.high_pct, self.crit_pct)
        cap_alert = self._check_capacity_alert(session_id, occ_pct, density_lvl) if log_to_db else None

        # 4. Annotate frame cleanly
        out = frame
        if faces:
            out = FaceRecognitionEngine.draw_faces(out, faces, blur_faces=blur_faces, recognition_enabled=recognition_enabled)

        # Draw tripwire line with flash feedback
        line_col = (255, 229, 0)
        if self._line_flash_frames > 0 and self._line_flash_col is not None:
            line_col = self._line_flash_col
            self._line_flash_frames -= 1

        if self.line_orientation == "vertical":
            lx = int(self.line_pos * w)
            cv2.line(out, (lx, 0), (lx, h), line_col, 3)
            in_lbl, out_lbl = ("OUT ◂", "▸ IN") if not self.invert_direction else ("IN ◂", "▸ OUT")
            cv2.putText(out, in_lbl, (max(8, lx - 68), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, out_lbl, (min(w - 72, lx + 10), 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (129, 185, 16), 2, cv2.LINE_AA)
        else:
            ly = int(self.line_pos * h)
            cv2.line(out, (0, ly), (w, ly), line_col, 3)
            top_lbl = "OUT ^" if not self.invert_direction else "IN v"
            bot_lbl = "IN v" if not self.invert_direction else "OUT ^"
            cv2.putText(out, top_lbl, (14, max(22, ly - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (68, 68, 239) if not self.invert_direction else (129, 185, 16), 2, cv2.LINE_AA)
            cv2.putText(out, bot_lbl, (14, min(h - 36, ly + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (129, 185, 16) if not self.invert_direction else (68, 68, 239), 2, cv2.LINE_AA)

        # Draw person boxes, ByteTrack IDs & trails
        for tid, (x1, y1, x2, y2), _ in tracks:
            col = (129, 185, 16) if tid in self._counted_in_ids else ((68, 68, 239) if tid in self._counted_out_ids else (255, 229, 0))
            pts = list(self._trails.get(tid, ()))
            if len(pts) >= 2:
                arr = np.array(pts[-12:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [arr], False, col, 2, cv2.LINE_AA)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
            tag = face_label_map.get(tid, f"#{tid}")
            cv2.putText(out, tag, (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

        # Bottom telemetry bar
        bar = out.copy()
        cv2.rectangle(bar, (0, h - 32), (w, h), (8, 12, 22), -1)
        out = cv2.addWeighted(bar, 0.84, out, 0.16, 0)
        mode_tag = "CONSENT-REC" if recognition_enabled else ("PRIVACY-BLUR" if blur_faces else "PRIVACY-COUNT")
        hud = (
            f"GATE: {self.location_name.upper()} [{mode_tag}] | "
            f"IN: {self.total_in} | OUT: {self.total_out} | "
            f"CURRENT: {self.current_crowd}/{self.max_capacity} ({occ_pct:.0f}% {density_lvl}) | "
            f"FACES: {len(faces)}"
        )
        hud_bgr = (68, 68, 239) if density_lvl == "CRITICAL" else ((22, 115, 249) if density_lvl == "HIGH" else ((11, 158, 245) if density_lvl == "MEDIUM" else (129, 185, 16)))
        cv2.putText(out, hud, (12, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.47, hud_bgr, 1, cv2.LINE_AA)

        return CounterFrameResult(
            annotated_bgr=out,
            active_people=len(tracks),
            total_in=self.total_in,
            total_out=self.total_out,
            current_crowd=self.current_crowd,
            max_capacity=self.max_capacity,
            occupancy_pct=occ_pct,
            density_level=density_lvl,
            density_color=density_col,
            new_crossings=new_crossings,
            faces=faces,
            unique_faces=self.face_engine.unique_faces_count if self.face_engine else 0,
            unique_recognized=len(self.face_engine.unique_recognized_ids) if self.face_engine else 0,
            capacity_alert_triggered=cap_alert,
        )


def encode_frames_h264(frames_bgr: list[np.ndarray], output_path, fps: float = 12.5) -> None:
    """Encode BGR frames to MP4 (H.264 via PyAV when installed, OpenCV mp4v fallback otherwise)."""
    if not frames_bgr:
        return
    h, w = frames_bgr[0].shape[:2]
    try:
        import av

        container = av.open(str(output_path), mode="w")
        stream = container.add_stream("libx264", rate=int(round(max(5, fps))))
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "23", "preset": "fast", "movflags": "+faststart"}
        for fr in frames_bgr:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
    except ImportError:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, max(5.0, float(fps)), (w, h))
        for fr in frames_bgr:
            writer.write(fr)
        writer.release()
