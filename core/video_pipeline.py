"""Unified CrowdPulse frame-processing pipeline & tactical HUD annotator."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from config.settings import (
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_WARNING_THRESHOLD,
    DEFAULT_WATCH_THRESHOLD,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    YOLO_MODEL_NAME,
)
from config.venues import VenuePreset
from core.alerts import AlertEvent, AlertManager
from core.coordinators import CoordinatorManager, DispatchEvent
from core.database import CrowdDatabase
from core.density import DensityAnalyzer, ZoneDensity, draw_zone_overlays
from core.detector import CrowdDetector, TrackedPerson
from core.emergency_detector import EmergencyIncident, SmartEmergencyDetector
from core.movement import MovementAnalyzer, ZoneMovement
from core.risk_engine import RiskEngine, ZoneRiskReport
from core.routing import SmartCrowdRouter


@dataclass
class FrameAnalysisResult:
    annotated_bgr: np.ndarray
    density_grid: np.ndarray
    people: list[TrackedPerson]
    zone_densities: dict[str, ZoneDensity]
    zone_movements: dict[str, ZoneMovement]
    zone_reports: dict[str, ZoneRiskReport]
    summary: dict
    recommendations: list[dict]
    new_alerts: list[AlertEvent]
    backend_used: str
    elapsed_sec: float
    coordinator_dispatches: list[DispatchEvent] = None  # type: ignore[assignment]
    hotspots: list[dict] = None  # type: ignore[assignment]
    new_incidents: list[EmergencyIncident] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.coordinator_dispatches is None:
            self.coordinator_dispatches = []
        if self.hotspots is None:
            self.hotspots = []
        if self.new_incidents is None:
            self.new_incidents = []


class CrowdPulsePipeline:
    """Orchestrates detection -> density -> movement -> risk -> routing -> alerting -> overlay."""

    def __init__(
        self,
        venue: VenuePreset,
        detector_mode: str = "yolo_bytetrack",
        conf_threshold: float = 0.30,
        watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        db: Optional[CrowdDatabase] = None,
        webhook_url: str = "",
        yolo_model_name: str = YOLO_MODEL_NAME,
    ):
        self.venue = venue
        self.detector = CrowdDetector(mode=detector_mode, model_name=yolo_model_name, conf_threshold=conf_threshold)
        self.density = DensityAnalyzer()
        self.movement = MovementAnalyzer()
        self.risk = RiskEngine()
        self.router = SmartCrowdRouter(venue)
        self.alerts = AlertManager(
            db=db,
            watch_threshold=watch_threshold,
            warning_threshold=warning_threshold,
            critical_threshold=critical_threshold,
            webhook_url=webhook_url,
        )
        self.emergency_detector = SmartEmergencyDetector(db=db)
        self.coordinators = CoordinatorManager(db=db) if db is not None else None
        self.db = db
        self._last_db_log_ts = -999.0

    def update_venue(self, venue: VenuePreset) -> None:
        self.venue = venue
        self.router = SmartCrowdRouter(venue)
        self.reset()

    def reset(self) -> None:
        self.detector.reset_tracker()
        self.movement.reset()
        self.risk.reset()
        self.alerts.reset()
        self.emergency_detector.reset()
        if self.coordinators is not None:
            self.coordinators.reset_state_tracker()
        self._last_db_log_ts = -999.0

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        session_id: str,
        elapsed_sec: float,
        show_heatmap: bool = True,
        show_boxes: bool = True,
        show_trails: bool = True,
        show_vectors: bool = True,
        show_zones: bool = True,
        heatmap_alpha: float = 0.42,
        ground_truth_agents: Optional[list[dict]] = None,
        closed_zones: Optional[set[str]] = None,
        log_interval_sec: float = 1.5,
        heatmap_style: str = "safety",
        show_hotspots: bool = True,
        data_mode: str = "DEMO_MODE",
    ) -> FrameAnalysisResult:
        # Resize to consistent processing frame
        if frame_bgr.shape[1] != FRAME_WIDTH or frame_bgr.shape[0] != FRAME_HEIGHT:
            frame = cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        else:
            frame = frame_bgr.copy()

        h, w = frame.shape[:2]

        # 1. Detect & Track people
        people = self.detector.detect_and_track(
            frame,
            timestamp=elapsed_sec,
            ground_truth_agents=ground_truth_agents,
        )

        # 2. Density estimation, KDE heatmap & hotspot detection
        density_grid = self.density.compute_heatmap_grid(people, w, h)
        buckets, zone_densities = self.density.assign_zones(people, self.venue, w, h)
        hotspots = self.density.detect_hotspots(density_grid, buckets, self.venue, w, h)

        # 3. Movement pattern & ML anomaly detection
        zone_rects_norm = {z.zone_id: (z.x1, z.y1, z.x2, z.y2) for z in self.venue.zones}
        zone_movements = self.movement.analyze_zones(frame, buckets, zone_densities, zone_rects_norm, elapsed_sec)

        # 4. Predictive risk scoring & short-horizon forecasting
        zone_reports: dict[str, ZoneRiskReport] = {}
        for zid in zone_densities:
            zone_reports[zid] = self.risk.assess_zone(
                zone_densities[zid],
                zone_movements[zid],
                timestamp=elapsed_sec,
                watch_threshold=self.alerts.watch_threshold,
                warning_threshold=self.alerts.warning_threshold,
                critical_threshold=self.alerts.critical_threshold,
            )
        summary = self.risk.venue_summary(
            zone_reports,
            watch_threshold=self.alerts.watch_threshold,
            warning_threshold=self.alerts.warning_threshold,
            critical_threshold=self.alerts.critical_threshold,
        )

        # 5. Smart crowd management routing & playbook recommendations
        recommendations, rec_by_zone = self.router.generate_recommendations(zone_reports, closed_zones=closed_zones)
        routes_by_zone = {
            zid: " -> ".join(self.router.find_safest_exit_route(zid, zone_reports, closed_zones)["path"])
            for zid in zone_reports
        }

        # 6. Early warning alerts + Smart Emergency Incident Detection + coordinator dispatch
        exit_briefs_by_zone = {
            zid: self.router.format_simple_exit_brief(zid, zone_reports, closed_zones=closed_zones)
            for zid in zone_reports
        }
        new_alerts = self.alerts.evaluate(session_id, zone_reports, rec_by_zone, elapsed_sec)
        new_incidents = self.emergency_detector.evaluate(
            session_id=session_id,
            venue=self.venue,
            zone_reports=zone_reports,
            recommendations_by_zone=rec_by_zone,
            routes_by_zone=routes_by_zone,
            closed_zones=closed_zones,
            elapsed_sec=elapsed_sec,
            data_mode=data_mode,
        )
        coord_dispatches: list[DispatchEvent] = []
        if self.coordinators is not None:
            coord_dispatches = self.coordinators.evaluate_transitions(
                session_id=session_id,
                reports=zone_reports,
                recommendations_by_zone=rec_by_zone,
                elapsed_sec=elapsed_sec,
                exit_briefs_by_zone=exit_briefs_by_zone,
            )

        # 7. Persist telemetry periodically to SQLite
        if self.db is not None and (elapsed_sec - self._last_db_log_ts >= log_interval_sec or elapsed_sec == 0.0):
            self.db.log_snapshot(session_id, elapsed_sec, summary, zone_reports)
            self._last_db_log_ts = elapsed_sec

        # 8. Render tactical overlays onto video frame
        out = frame
        if show_heatmap:
            out = self.density.render_heatmap_overlay(out, density_grid, alpha=heatmap_alpha, style=heatmap_style)
        if show_trails or show_boxes or show_vectors:
            out = self._draw_people_overlays(out, people, show_boxes, show_trails, show_vectors)
        if show_zones:
            out = draw_zone_overlays(
                out,
                self.venue,
                zone_risks={k: v.risk_score for k, v in zone_reports.items()},
                zone_counts={k: v.count for k, v in zone_reports.items()},
                zone_densities={k: v.density_ppm2 for k, v in zone_reports.items()},
                zone_labels={k: v.risk_level for k, v in zone_reports.items()},
            )
        if show_hotspots and hotspots:
            from core.density import draw_hotspot_markers

            out = draw_hotspot_markers(out, hotspots)

        out = self._draw_top_hud(out, summary, self.detector.backend_used, elapsed_sec)

        return FrameAnalysisResult(
            annotated_bgr=out,
            density_grid=density_grid,
            people=people,
            zone_densities=zone_densities,
            zone_movements=zone_movements,
            zone_reports=zone_reports,
            summary=summary,
            recommendations=recommendations,
            new_alerts=new_alerts,
            backend_used=self.detector.backend_used,
            elapsed_sec=elapsed_sec,
            coordinator_dispatches=coord_dispatches,
            hotspots=hotspots,
            new_incidents=new_incidents,
        )

    @staticmethod
    def _draw_people_overlays(
        frame: np.ndarray,
        people: list[TrackedPerson],
        show_boxes: bool,
        show_trails: bool,
        show_vectors: bool,
    ) -> np.ndarray:
        out = frame.copy()
        for p in people:
            # Color velocity arrows / boxes by speed state (cyan normal, amber fast, red sprint/panic)
            if p.speed_mps >= 2.2:
                col = (68, 68, 239)
            elif p.speed_mps >= 1.4:
                col = (11, 158, 245)
            else:
                col = (255, 229, 0)

            if show_trails and len(p.history) >= 2:
                pts = np.array(p.history[-10:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(out, [pts], False, col, 1, cv2.LINE_AA)

            if show_boxes:
                x1, y1, x2, y2 = p.bbox
                cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
                if len(people) <= 90:
                    cv2.putText(out, f"#{p.track_id}", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)

            if show_vectors and p.speed_mps >= 0.35:
                fx, fy = int(p.foot_xy[0]), int(p.foot_xy[1])
                scale = 0.28
                tx = int(np.clip(fx + p.vx * scale, 0, out.shape[1] - 1))
                ty = int(np.clip(fy + p.vy * scale, 0, out.shape[0] - 1))
                if math.hypot(tx - fx, ty - fy) >= 4:
                    cv2.arrowedLine(out, (fx, fy), (tx, ty), (255, 255, 255), 1, tipLength=0.35)
        return out

    @staticmethod
    def _draw_top_hud(frame: np.ndarray, summary: dict, backend: str, elapsed_sec: float) -> np.ndarray:
        out = frame.copy()
        w = out.shape[1]
        overlay = out.copy()
        cv2.rectangle(overlay, (0, out.shape[0] - 28), (w, out.shape[0]), (8, 12, 22), -1)
        out = cv2.addWeighted(overlay, 0.78, out, 0.22, 0)

        risk = summary["overall_risk"]
        if risk >= 80:
            col = (68, 68, 239)
        elif risk >= 60:
            col = (22, 115, 249)
        elif risk >= 35:
            col = (11, 158, 245)
        else:
            col = (129, 185, 16)

        eta = summary.get("eta_critical_sec")
        eta_str = f" | ETA CRIT: {eta}s" if (eta is not None and eta > 0) else (" | THRESHOLD BREACHED" if eta == 0 else "")
        hud = (
            f"CROWDPULSE [{backend.upper()}] | T+{elapsed_sec:05.1f}s | "
            f"COUNT: {summary['total_count']} | PEAK: {summary['peak_density']:.2f} p/m2 | "
            f"RISK: {risk:.0f}/100 ({summary['risk_level']}){eta_str}"
        )
        cv2.putText(out, hud, (12, out.shape[0] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.43, col, 1, cv2.LINE_AA)
        return out
