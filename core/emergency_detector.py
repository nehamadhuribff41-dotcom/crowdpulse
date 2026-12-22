"""Smart Emergency Detection Engine.

Automatically detects 5 distinct crowd-safety emergency incident types:
  1. SUDDEN_DENSITY_SURGE      — abrupt jump in crowd density / count
  2. UNUSUAL_MOVEMENT          — chaotic headings, counter-flow clash, or ML anomaly
  3. STAMPEDE_RISK             — critical density combined with pressure/panic/entropy
  4. BLOCKED_OR_OVERCROWDED_EXIT — emergency exit closed or dangerously congested
  5. DANGEROUS_CONGESTION_ZONE — sustained Fruin LOS E/F high-density zone

Persists incidents to SQLite `emergency_incidents` with before/during density
snapshots, severity, recommended response, and status lifecycle.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Deque, Optional

from config.venues import VenuePreset
from core.database import CrowdDatabase
from core.risk_engine import ZoneRiskReport


@dataclass
class EmergencyThresholds:
    surge_delta_ppm2: float = 0.75        # Sudden jump in p/m² over recent window
    surge_pct: float = 40.0               # Or relative jump >= 40%
    movement_anomaly_score: float = 0.68  # IsolationForest / movement anomaly cutoff
    counterflow_score: float = 0.58       # Opposing crowd stream cutoff
    stampede_density_ppm2: float = 2.8    # Compound crush/stampede density cutoff
    stampede_risk_score: float = 76.0     # Risk cutoff for stampede warning
    exit_congestion_ppm2: float = 1.9     # Overcrowded exit density cutoff
    congestion_density_ppm2: float = 2.2  # Sustained dangerous congestion cutoff
    cooldown_sec: float = 20.0


@dataclass
class EmergencyIncident:
    incident_id: Optional[int]
    session_id: str
    incident_type: str
    zone_id: str
    zone_name: str
    severity: str          # LOW | MEDIUM | HIGH | CRITICAL
    density_before: float
    density_during: float
    count_before: int
    count_during: int
    risk_score: float
    recommended_response: str
    evacuation_route: str
    status: str            # ACTIVE | ACKNOWLEDGED | RESOLVED
    data_mode: str         # LIVE_DATA | DEMO_MODE
    detected_at: str


class SmartEmergencyDetector:
    """Evaluates live zone telemetry & detects typed emergency incidents."""

    def __init__(
        self,
        db: Optional[CrowdDatabase] = None,
        thresholds: Optional[EmergencyThresholds] = None,
        history_len: int = 24,
    ):
        self.db = db
        self.thresholds = thresholds or EmergencyThresholds()
        self._density_hist: dict[str, Deque[tuple[float, float, int]]] = {}
        self._last_fired: dict[tuple[str, str], float] = {}

    def reset(self) -> None:
        self._density_hist.clear()
        self._last_fired.clear()

    def evaluate(
        self,
        session_id: str,
        venue: VenuePreset,
        zone_reports: dict[str, ZoneRiskReport],
        recommendations_by_zone: dict[str, str],
        routes_by_zone: Optional[dict[str, str]] = None,
        closed_zones: Optional[set[str]] = None,
        elapsed_sec: float = 0.0,
        data_mode: str = "DEMO_MODE",
    ) -> list[EmergencyIncident]:
        zone_map = venue.zone_map()
        closed = closed_zones or set()
        routes = routes_by_zone or {}
        th = self.thresholds
        new_incidents: list[EmergencyIncident] = []
        ts_iso = datetime.now(timezone.utc).isoformat()

        for zid, rep in zone_reports.items():
            zdef = zone_map.get(zid)
            hist = self._density_hist.setdefault(zid, deque(maxlen=24))
            d_before, c_before = (hist[0][1], hist[0][2]) if hist else (rep.density_ppm2, rep.count)
            hist.append((elapsed_sec, rep.density_ppm2, rep.count))

            route_str = routes.get(zid, "-")
            base_rec = recommendations_by_zone.get(zid, "Deploy response marshals and monitor zone flow.")
            candidates: list[tuple[str, str, str]] = []  # (type, severity, response)

            # 1. Sudden density surge
            delta_d = rep.density_ppm2 - d_before
            pct_jump = (delta_d / max(0.25, d_before)) * 100.0
            if len(hist) >= 3 and delta_d >= th.surge_delta_ppm2 and pct_jump >= th.surge_pct:
                sev = "CRITICAL" if rep.density_ppm2 >= 3.2 else "HIGH"
                candidates.append(
                    (
                        "SUDDEN_DENSITY_SURGE",
                        sev,
                        f"Sudden surge +{delta_d:.2f} p/m² (+{pct_jump:.0f}%). Throttle upstream entry and divert via {route_str}.",
                    )
                )

            # 2. Potential stampede-risk condition
            if (
                rep.density_ppm2 >= th.stampede_density_ppm2
                and (rep.behavior_tag == "PANIC" or rep.risk_score >= th.stampede_risk_score or rep.crowd_pressure >= 3.0)
            ):
                candidates.append(
                    (
                        "STAMPEDE_RISK",
                        "CRITICAL",
                        f"STAMPEDE RISK in {rep.zone_name}: HALT all inflow immediately, open emergency gates, and evacuate via {route_str}.",
                    )
                )

            # 3. Blocked or overcrowded emergency exit
            if zdef is not None and zdef.is_exit:
                if zid in closed:
                    candidates.append(
                        (
                            "BLOCKED_OR_OVERCROWDED_EXIT",
                            "CRITICAL",
                            f"Exit {rep.zone_name} is BLOCKED/CLOSED. Redirect all evacuees to alternate exits immediately.",
                        )
                    )
                elif rep.density_ppm2 >= th.exit_congestion_ppm2 or rep.stagnation_score >= 0.65:
                    sev = "CRITICAL" if rep.density_ppm2 >= 2.8 else "HIGH"
                    candidates.append(
                        (
                            "BLOCKED_OR_OVERCROWDED_EXIT",
                            sev,
                            f"Exit {rep.zone_name} is overcrowded ({rep.density_ppm2:.2f} p/m²). Dispatch exit stewards and activate alternate route {route_str}.",
                        )
                    )

            # 4. Unusual crowd movement (panic, counter-flow clash, or ML anomaly)
            if (
                rep.behavior_tag in {"PANIC", "COUNTER-FLOW", "TURBULENCE"}
                or rep.anomaly_score >= th.movement_anomaly_score
                or rep.counter_flow_score >= th.counterflow_score
            ):
                sev = "CRITICAL" if rep.behavior_tag == "PANIC" else ("HIGH" if rep.counter_flow_score >= th.counterflow_score else "MEDIUM")
                candidates.append(
                    (
                        "UNUSUAL_MOVEMENT",
                        sev,
                        f"Abnormal movement ({rep.behavior_tag}, anomaly {rep.anomaly_score:.2f}, counter-flow {rep.counter_flow_score:.2f}). Install lane dividers / guide flow.",
                    )
                )

            # 5. Dangerous congestion zone (sustained LOS E/F)
            if rep.density_ppm2 >= th.congestion_density_ppm2 and rep.los_grade in {"E", "F"}:
                sev = "CRITICAL" if rep.los_grade == "F" or rep.density_ppm2 >= 3.6 else "HIGH"
                candidates.append(
                    (
                        "DANGEROUS_CONGESTION_ZONE",
                        sev,
                        f"Dangerous congestion (LOS {rep.los_grade}, {rep.density_ppm2:.2f} p/m²). {base_rec}",
                    )
                )

            for inc_type, sev, rec_text in candidates:
                key = (zid, inc_type)
                last_t = self._last_fired.get(key, -9999.0)
                if (elapsed_sec - last_t) < th.cooldown_sec:
                    continue
                self._last_fired[key] = elapsed_sec

                inc_id: Optional[int] = None
                if self.db is not None:
                    inc_id = self.db.log_emergency_incident(
                        session_id=session_id,
                        incident_type=inc_type,
                        zone_id=zid,
                        zone_name=rep.zone_name,
                        severity=sev,
                        density_before=round(float(d_before), 2),
                        density_during=round(float(rep.density_ppm2), 2),
                        count_before=int(c_before),
                        count_during=int(rep.count),
                        risk_score=round(float(rep.risk_score), 1),
                        recommended_response=rec_text,
                        evacuation_route=route_str,
                        status="ACTIVE",
                        data_mode=data_mode,
                        detected_at=ts_iso,
                    )
                new_incidents.append(
                    EmergencyIncident(
                        incident_id=inc_id,
                        session_id=session_id,
                        incident_type=inc_type,
                        zone_id=zid,
                        zone_name=rep.zone_name,
                        severity=sev,
                        density_before=round(float(d_before), 2),
                        density_during=round(float(rep.density_ppm2), 2),
                        count_before=int(c_before),
                        count_during=int(rep.count),
                        risk_score=round(float(rep.risk_score), 1),
                        recommended_response=rec_text,
                        evacuation_route=route_str,
                        status="ACTIVE",
                        data_mode=data_mode,
                        detected_at=ts_iso,
                    )
                )

        return new_incidents
