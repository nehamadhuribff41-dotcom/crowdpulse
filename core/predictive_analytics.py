"""Long-horizon Predictive Crowd Analytics engine (+5, +10, +15, +30 min).

Fuses real SQLite historical hourly/session telemetry with current live
people-counting and zone-density trends to predict upcoming overcrowding,
estimate confidence intervals, identify peak crowd hours, and clearly
separate historical/actual counts from forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

from config.settings import get_los_info, get_risk_level
from core.database import CrowdDatabase
from core.risk_engine import ZoneRiskReport


HORIZONS_MIN = (5, 10, 15, 30)


@dataclass
class HorizonPrediction:
    horizon_min: int
    target_time_label: str
    predicted_crowd: float
    predicted_density_ppm2: float
    predicted_risk: float
    predicted_level: str
    predicted_color: str
    lower_crowd: float
    upper_crowd: float
    lower_density: float
    upper_density: float
    confidence_pct: float
    will_overcrowd: bool
    basis: str  # "actual+trend" | "actual+historical_seasonality"


@dataclass
class PeakHourInfo:
    hour_label: str
    avg_entries: float
    is_projected_peak: bool = False


@dataclass
class PredictiveAnalyticsReport:
    generated_at_iso: str
    data_mode: str  # "LIVE_DATA" | "DEMO_MODE"
    current_crowd: int
    current_density_ppm2: float
    max_capacity: int
    current_trend_per_min: float
    historical_samples: int
    horizons: list[HorizonPrediction] = field(default_factory=list)
    peak_hours: list[PeakHourInfo] = field(default_factory=list)
    overcrowding_warnings: list[str] = field(default_factory=list)
    zone_predictions_15m: dict[str, dict] = field(default_factory=dict)


class PredictiveCrowdAnalytics:
    """Predicts future crowd counts & densities at +5, +10, +15, and +30 minutes."""

    def __init__(self, db: Optional[CrowdDatabase] = None):
        self.db = db

    def forecast(
        self,
        zone_reports: dict[str, ZoneRiskReport],
        timeline_rows: list[dict],
        max_capacity: int = 225,
        current_gate_crowd: Optional[int] = None,
        data_mode: str = "DEMO_MODE",
        overcrowd_density_thresh: float = 2.0,
        overcrowd_cap_pct: float = 80.0,
    ) -> PredictiveAnalyticsReport:
        now = datetime.now(timezone.utc)
        vals = list(zone_reports.values())
        total_zone_count = sum(r.count for r in vals)
        current_crowd = int(current_gate_crowd) if (current_gate_crowd is not None and current_gate_crowd > 0) else total_zone_count
        if current_crowd == 0 and total_zone_count > 0:
            current_crowd = total_zone_count
        current_density = float(max((r.density_ppm2 for r in vals), default=0.0))
        safe_cap = max(1, int(max_capacity))

        # 1. Estimate live momentum from actual recent timeline snapshots
        crowd_slope_per_min = 0.0
        density_slope_per_min = 0.0
        trend_r2 = 0.35
        n_live = len(timeline_rows)
        if n_live >= 4:
            df_t = pd.DataFrame(timeline_rows[-40:])
            t_sec = df_t["elapsed_sec"].astype(float).to_numpy()
            if (t_sec[-1] - t_sec[0]) >= 0.5:
                t_min = (t_sec - t_sec[0]) / 60.0
                # Exponentially weight more recent frames
                w = np.exp(np.linspace(-1.2, 0.0, len(t_min)))
                c_arr = df_t["total_count"].astype(float).to_numpy()
                d_arr = df_t["peak_density"].astype(float).to_numpy()

                crowd_slope_per_min, c_resid = self._weighted_slope(t_min, c_arr, w)
                density_slope_per_min, _ = self._weighted_slope(t_min, d_arr, w)

                # Damp extreme instantaneous slopes from short demo windows
                crowd_slope_per_min = float(np.clip(crowd_slope_per_min, -12.0, 12.0))
                density_slope_per_min = float(np.clip(density_slope_per_min, -0.35, 0.35))
                denom = float(np.std(c_arr)) + 1.0
                trend_r2 = float(np.clip(1.0 - (c_resid / (denom * 2.5)), 0.2, 0.92))

        # 2. Extract real SQLite historical hour-of-day seasonality & peak hours
        hourly_weights: dict[int, float] = {}
        peak_hours: list[PeakHourInfo] = []
        hist_samples = 0
        if self.db is not None:
            try:
                hdf = self.db.get_hourly_crossing_stats(location_id=None, days_back=14)
                if not hdf.empty and "entries" in hdf.columns:
                    hist_samples = int(hdf["entries"].sum())
                    avg_ent = float(max(1.0, hdf["entries"].mean()))
                    for _, row in hdf.iterrows():
                        lbl = str(row.get("hour_label", "00:00"))
                        hr = int(lbl.split(":")[0]) if ":" in lbl else 0
                        hourly_weights[hr] = float(row["entries"]) / avg_ent
                    top_rows = hdf.sort_values("entries", ascending=False).head(5)
                    for i, (_, row) in enumerate(top_rows.iterrows()):
                        peak_hours.append(
                            PeakHourInfo(
                                hour_label=str(row["hour_label"]),
                                avg_entries=round(float(row["entries"]) / 14.0, 1),
                                is_projected_peak=(i == 0),
                            )
                        )
            except Exception:
                pass

        # 3. Compute +5, +10, +15, +30 minute predictions
        now_hr = now.hour
        now_season = hourly_weights.get(now_hr, 1.0)
        horizons: list[HorizonPrediction] = []
        warnings: list[str] = []

        for h_min in HORIZONS_MIN:
            target_dt = now + timedelta(minutes=h_min)
            target_label = target_dt.strftime("%H:%M UTC")
            # Smoothly damp linear extrapolation over longer horizons so predictions stay realistic
            eff_min = h_min / (1.0 + h_min / 16.0)
            mom_crowd = current_crowd + crowd_slope_per_min * eff_min
            mom_dens = current_density + density_slope_per_min * eff_min

            # Historical seasonal drift ratio between target hour and current hour
            if hourly_weights:
                fut_season = hourly_weights.get(target_dt.hour, now_season)
                season_ratio = float(np.clip(fut_season / max(0.35, now_season), 0.65, 1.55))
                season_crowd = current_crowd * season_ratio
                season_dens = current_density * season_ratio
                # Weight live momentum higher at +5/+10m, historical seasonality higher at +15/+30m
                w_mom = float(np.clip(1.0 - (h_min / 38.0), 0.28, 0.85))
                p_crowd = w_mom * mom_crowd + (1.0 - w_mom) * season_crowd
                p_dens = w_mom * mom_dens + (1.0 - w_mom) * season_dens
                basis = "actual+historical_seasonality"
            else:
                p_crowd = mom_crowd
                p_dens = mom_dens
                basis = "actual+trend"

            p_crowd = float(np.clip(p_crowd, 0.0, safe_cap * 1.45))
            p_dens = float(np.clip(p_dens, 0.0, 6.8))

            # Confidence decays honestly with horizon and grows with live + historical data volume
            data_bonus = min(14.0, (n_live / 30.0) * 8.0 + (min(hist_samples, 400) / 400.0) * 6.0)
            conf = float(np.clip(76.0 + data_bonus * 0.5 + (trend_r2 - 0.5) * 18.0 - h_min * 0.92, 42.0, 94.0))

            rel_spread = float(np.clip(0.08 + (h_min / 30.0) * 0.22 * (1.15 - conf / 120.0), 0.06, 0.34))
            low_c = max(0.0, p_crowd * (1.0 - rel_spread))
            high_c = p_crowd * (1.0 + rel_spread)
            low_d = max(0.0, p_dens * (1.0 - rel_spread))
            high_d = min(7.5, p_dens * (1.0 + rel_spread))

            occ_pct = (p_crowd / float(safe_cap)) * 100.0
            # Map predicted density + occupancy onto 0..100 risk band
            p_risk = float(np.clip(max((p_dens / 4.2) * 100.0, occ_pct * 0.95), 0.0, 100.0))
            p_level, p_color = get_risk_level(p_risk)
            will_overcrowd = bool(p_dens >= overcrowd_density_thresh or occ_pct >= overcrowd_cap_pct)

            if will_overcrowd:
                warnings.append(
                    f"Overcrowding forecast at +{h_min} min ({target_label}): "
                    f"est. {p_crowd:.0f} people ({occ_pct:.0f}% cap), peak density {p_dens:.2f} p/m² "
                    f"({p_level}, {conf:.0f}% conf.)."
                )

            horizons.append(
                HorizonPrediction(
                    horizon_min=h_min,
                    target_time_label=target_label,
                    predicted_crowd=round(p_crowd, 1),
                    predicted_density_ppm2=round(p_dens, 2),
                    predicted_risk=round(p_risk, 1),
                    predicted_level=p_level,
                    predicted_color=p_color,
                    lower_crowd=round(low_c, 1),
                    upper_crowd=round(high_c, 1),
                    lower_density=round(low_d, 2),
                    upper_density=round(high_d, 2),
                    confidence_pct=round(conf, 1),
                    will_overcrowd=will_overcrowd,
                    basis=basis,
                )
            )

        # 4. Per-zone +15 min risk/density preview
        zone_preds: dict[str, dict] = {}
        for zid, rep in zone_reports.items():
            eff_15 = 15.0 / (1.0 + 15.0 / 16.0)
            p_risk_15 = float(np.clip(rep.risk_score + (rep.trend_per_min * 0.18) * eff_15, 0.0, 100.0))
            ratio = (p_risk_15 + 10.0) / max(10.0, rep.risk_score + 10.0)
            p_dens_15 = float(np.clip(rep.density_ppm2 * ratio, 0.0, 6.8))
            p_cnt_15 = float(max(0.0, rep.count * ratio))
            los_g, _, los_c = get_los_info(p_dens_15)
            zone_preds[zid] = {
                "zone_name": rep.zone_name,
                "current_density": rep.density_ppm2,
                "pred_density_15m": round(p_dens_15, 2),
                "pred_count_15m": round(p_cnt_15, 1),
                "pred_risk_15m": round(p_risk_15, 1),
                "pred_los_15m": los_g,
                "color": los_c,
            }

        return PredictiveAnalyticsReport(
            generated_at_iso=now.isoformat(),
            data_mode=data_mode,
            current_crowd=current_crowd,
            current_density_ppm2=round(current_density, 2),
            max_capacity=safe_cap,
            current_trend_per_min=round(crowd_slope_per_min, 2),
            historical_samples=hist_samples,
            horizons=horizons,
            peak_hours=peak_hours,
            overcrowding_warnings=warnings,
            zone_predictions_15m=zone_preds,
        )

    @staticmethod
    def _weighted_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        w_sum = float(np.sum(w))
        if w_sum <= 0:
            return 0.0, float(np.std(y))
        xm = float(np.sum(w * x) / w_sum)
        ym = float(np.sum(w * y) / w_sum)
        var_x = float(np.sum(w * (x - xm) ** 2))
        if var_x < 1e-6:
            return 0.0, float(np.std(y))
        slope = float(np.sum(w * (x - xm) * (y - ym)) / var_x)
        intercept = ym - slope * xm
        resid = float(np.sqrt(np.sum(w * (y - (intercept + slope * x)) ** 2) / w_sum))
        return slope, resid
