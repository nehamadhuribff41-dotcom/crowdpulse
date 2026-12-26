"""Predictive crowd-safety risk assessment & short-horizon forecasting engine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np
from sklearn.linear_model import Ridge

from config.settings import (
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_WARNING_THRESHOLD,
    DEFAULT_WATCH_THRESHOLD,
    RISK_WEIGHTS,
    get_risk_level,
)
from core.density import ZoneDensity
from core.movement import ZoneMovement


@dataclass
class ZoneForecast:
    horizon_sec: int
    predicted_count: float
    predicted_density: float
    predicted_risk: float
    lower_risk: float
    upper_risk: float


@dataclass
class ZoneRiskReport:
    zone_id: str
    zone_name: str
    risk_score: float
    risk_level: str
    risk_color: str
    density_ppm2: float
    count: int
    los_grade: str
    los_label: str
    crowd_pressure: float
    mean_speed_mps: float
    direction_entropy: float
    counter_flow_score: float
    stagnation_score: float
    net_inflow_rate: float
    anomaly_score: float
    behavior_tag: str
    trend_per_min: float
    eta_critical_sec: Optional[int]
    components: dict[str, float] = field(default_factory=dict)
    forecasts: list[ZoneForecast] = field(default_factory=list)


class RiskEngine:
    """Computes composite zone risk scores (0-100) and forecasts T+30s..T+300s."""

    FORECAST_HORIZONS = (30, 60, 120, 300)

    def __init__(self, weights: Optional[dict[str, float]] = None, history_len: int = 90):
        self.weights = weights or dict(RISK_WEIGHTS)
        # Per-zone history of (timestamp, risk_score, density_ppm2, count)
        self._history: dict[str, Deque[tuple[float, float, float, float]]] = {}
        self._history_len = history_len

    def reset(self) -> None:
        self._history.clear()

    def assess_zone(
        self,
        zd: ZoneDensity,
        zm: ZoneMovement,
        timestamp: float,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    ) -> ZoneRiskReport:
        # Normalized risk factors [0..100]
        c_density = float(np.clip((zd.density_ppm2 / 3.6) * 100.0, 0.0, 100.0))
        c_pressure = float(np.clip((zm.crowd_pressure / 4.2) * 100.0, 0.0, 100.0))
        c_inflow = float(np.clip((max(0.0, zm.net_inflow_rate) / 2.2) * 100.0, 0.0, 100.0))
        c_chaos = float(np.clip(max(zm.direction_entropy, zm.counter_flow_score) * 100.0, 0.0, 100.0))
        c_stag = float(np.clip(zm.stagnation_score * 100.0, 0.0, 100.0))
        c_anom = float(np.clip(zm.anomaly_score * 100.0, 0.0, 100.0))

        # Gate motion/entropy noise in sparse Free-Flow zones (<1.2 p/m²) so a few walkers
        # never trigger false WATCH/WARNING alarms above denser zones.
        density_gate = 1.0 if zm.behavior_tag == "PANIC" else float(np.clip(zd.density_ppm2 / 1.2, 0.20, 1.0))
        c_pressure_eff = c_pressure * density_gate
        c_chaos_eff = c_chaos * density_gate
        c_inflow_eff = c_inflow * max(0.35, density_gate)
        c_anom_eff = c_anom * max(0.30, density_gate)

        w = self.weights
        raw_score = (
            w["density"] * c_density
            + w["pressure"] * c_pressure_eff
            + w["inflow"] * c_inflow_eff
            + w["chaos"] * c_chaos_eff
            + w["stagnation"] * c_stag
            + w["anomaly"] * c_anom_eff
        )

        # Synergy boost when BOTH high density and danger indicator occur together
        if zd.density_ppm2 >= 2.4 and (zm.stagnation_score >= 0.45 or zm.counter_flow_score >= 0.45):
            raw_score += 12.0
        if zm.behavior_tag == "PANIC":
            raw_score += 12.0

        # Physical crowd-safety floors aligned with Fruin LOS bands:
        #   LOS D (1.5–2.0) -> at least WATCH, LOS E (2.0–4.0) -> WARNING, LOS F (>=4.0) -> CRITICAL
        if zd.density_ppm2 >= 3.8:
            crush_floor = max(critical_threshold, 82.0 + min(16.0, (zd.density_ppm2 - 3.8) * 6.0 + zm.stagnation_score * 8.0))
            raw_score = max(raw_score, crush_floor)
        elif zd.density_ppm2 >= 2.6:
            raw_score = max(raw_score, warning_threshold + 6.0 + (zd.density_ppm2 - 2.6) * 10.0)
        elif zd.density_ppm2 >= 1.5:
            raw_score = max(raw_score, watch_threshold + 4.0 + (zd.density_ppm2 - 1.5) * 14.0)

        # Smooth slightly with recent value to prevent jitter
        hist = self._history.setdefault(zd.zone_id, deque(maxlen=self._history_len))
        if hist:
            prev_risk = hist[-1][1]
            risk_score = 0.65 * raw_score + 0.35 * prev_risk
        else:
            risk_score = raw_score
        risk_score = round(float(np.clip(risk_score, 0.0, 100.0)), 1)

        hist.append((timestamp, risk_score, zd.density_ppm2, float(zd.count)))

        # Fit Ridge trend + momentum forecast
        trend_per_sec, density_slope, count_slope, resid_std = self._fit_trend(hist)
        trend_per_min = round(trend_per_sec * 60.0, 1)

        forecasts: list[ZoneForecast] = []
        for h_sec in self.FORECAST_HORIZONS:
            # Damping prevents linear extrapolation to absurd values over 5 minutes
            damping = 1.0 / (1.0 + h_sec / 180.0)
            eff_h = h_sec * damping
            p_risk = float(np.clip(risk_score + trend_per_sec * eff_h, 0.0, 100.0))
            p_dens = float(np.clip(zd.density_ppm2 + density_slope * eff_h, 0.0, 7.5))
            p_cnt = float(max(0.0, zd.count + count_slope * eff_h))
            spread = min(18.0, (2.2 + resid_std) * np.sqrt(h_sec / 30.0))
            forecasts.append(
                ZoneForecast(
                    horizon_sec=h_sec,
                    predicted_count=round(p_cnt, 1),
                    predicted_density=round(p_dens, 2),
                    predicted_risk=round(p_risk, 1),
                    lower_risk=round(max(0.0, p_risk - spread), 1),
                    upper_risk=round(min(100.0, p_risk + spread), 1),
                )
            )

        eta_crit: Optional[int] = None
        if risk_score >= critical_threshold:
            eta_crit = 0
        elif trend_per_sec > 0.04:
            eta = int((critical_threshold - risk_score) / trend_per_sec)
            if 1 <= eta <= 900:
                eta_crit = eta

        level, color = get_risk_level(
            risk_score,
            watch_threshold=watch_threshold,
            warning_threshold=warning_threshold,
            critical_threshold=critical_threshold,
        )
        return ZoneRiskReport(
            zone_id=zd.zone_id,
            zone_name=zd.zone_name,
            risk_score=risk_score,
            risk_level=level,
            risk_color=color,
            density_ppm2=zd.density_ppm2,
            count=zd.count,
            los_grade=zd.los_grade,
            los_label=zd.los_label,
            crowd_pressure=zm.crowd_pressure,
            mean_speed_mps=zm.mean_speed_mps,
            direction_entropy=zm.direction_entropy,
            counter_flow_score=zm.counter_flow_score,
            stagnation_score=zm.stagnation_score,
            net_inflow_rate=zm.net_inflow_rate,
            anomaly_score=zm.anomaly_score,
            behavior_tag=zm.behavior_tag,
            trend_per_min=trend_per_min,
            eta_critical_sec=eta_crit,
            components={
                "Density": round(c_density, 1),
                "Pressure": round(c_pressure, 1),
                "Inflow Surge": round(c_inflow, 1),
                "Chaos / Counter-Flow": round(c_chaos, 1),
                "Stagnation": round(c_stag, 1),
                "ML Anomaly": round(c_anom, 1),
            },
            forecasts=forecasts,
        )

    @staticmethod
    def _fit_trend(
        hist: Deque[tuple[float, float, float, float]],
    ) -> tuple[float, float, float, float]:
        if len(hist) < 4:
            return 0.0, 0.0, 0.0, 3.0

        arr = np.array(hist, dtype=np.float64)
        t = arr[:, 0] - arr[0, 0]
        if t[-1] < 0.5:
            return 0.0, 0.0, 0.0, 3.0

        X = t.reshape(-1, 1)
        # Exponentially favor recent frames
        weights = np.exp(np.linspace(-1.4, 0.0, len(t)))

        m_risk = Ridge(alpha=1.5).fit(X, arr[:, 1], sample_weight=weights)
        m_dens = Ridge(alpha=1.5).fit(X, arr[:, 2], sample_weight=weights)
        m_cnt = Ridge(alpha=1.5).fit(X, arr[:, 3], sample_weight=weights)

        preds = m_risk.predict(X)
        resid_std = float(np.std(arr[:, 1] - preds))
        return (
            float(np.clip(m_risk.coef_[0], -0.8, 0.8)),
            float(np.clip(m_dens.coef_[0], -0.15, 0.15)),
            float(np.clip(m_cnt.coef_[0], -2.0, 2.0)),
            resid_std,
        )

    @staticmethod
    def venue_summary(
        reports: dict[str, ZoneRiskReport],
        watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
    ) -> dict:
        if not reports:
            return {
                "overall_risk": 0.0,
                "max_risk": 0.0,
                "max_zone": "-",
                "risk_level": "SAFE",
                "risk_color": "#10B981",
                "total_count": 0,
                "avg_density": 0.0,
                "peak_density": 0.0,
                "avg_speed": 0.0,
                "active_anomalies": 0,
                "eta_critical_sec": None,
            }
        vals = list(reports.values())
        peak_zone = max(vals, key=lambda r: r.risk_score)
        avg_risk = float(np.mean([r.risk_score for r in vals]))
        # Venue risk heavily weights hotspot risk (65% peak + 35% average)
        overall = round(0.65 * peak_zone.risk_score + 0.35 * avg_risk, 1)
        level, color = get_risk_level(
            overall,
            watch_threshold=watch_threshold,
            warning_threshold=warning_threshold,
            critical_threshold=critical_threshold,
        )
        etas = [r.eta_critical_sec for r in vals if r.eta_critical_sec is not None]
        return {
            "overall_risk": overall,
            "max_risk": peak_zone.risk_score,
            "max_zone": f"{peak_zone.zone_id} ({peak_zone.zone_name})",
            "risk_level": level,
            "risk_color": color,
            "total_count": sum(r.count for r in vals),
            "avg_density": round(float(np.mean([r.density_ppm2 for r in vals])), 2),
            "peak_density": round(max(r.density_ppm2 for r in vals), 2),
            "avg_speed": round(float(np.mean([r.mean_speed_mps for r in vals])), 2),
            "active_anomalies": sum(1 for r in vals if r.behavior_tag != "NORMAL"),
            "eta_critical_sec": min(etas) if etas else None,
        }
