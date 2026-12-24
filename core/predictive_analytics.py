"""Long-horizon Predictive Crowd Analytics engine (+5, +15, +30, +60 min) + real Scikit-Learn ML training & validation.

Fuses real SQLite historical hourly/session telemetry with current live
people-counting and zone-density trends to predict upcoming overcrowding,
estimate confidence intervals, identify peak crowd hours, train & evaluate
RandomForest / GradientBoosting time-series models on chronological splits,
and clearly separate actual counts from forecasts and simulated data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config.settings import get_los_info, get_risk_level
from core.database import CrowdDatabase
from core.risk_engine import ZoneRiskReport


HORIZONS_MIN = (5, 15, 30, 60)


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
    basis: str  # "actual+trend" | "actual+historical_seasonality" | "ml_ensemble+trend"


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
    recommendations: list[str] = field(default_factory=list)


def _build_synthetic_crowd_timeseries(n_hours: int = 24 * 21, base_cap: int = 225, seed: int = 2026) -> pd.DataFrame:
    """Create clearly labeled SIMULATED multi-week hourly crowd series if DB history is sparse."""
    rng = np.random.default_rng(seed)
    start = datetime.now(timezone.utc) - timedelta(hours=n_hours)
    rows = []
    for i in range(n_hours):
        dt = start + timedelta(hours=i)
        hr = dt.hour
        dow = dt.weekday()
        weekend = 1.24 if dow >= 5 else 1.0
        # Realistic double-peak venue profile (morning arrival + evening surge)
        wave = (
            0.22
            + 0.42 * np.exp(-((hr - 10.5) ** 2) / 9.0)
            + 0.68 * np.exp(-((hr - 19.0) ** 2) / 10.0)
        )
        occ = float(np.clip(base_cap * wave * weekend + rng.normal(0.0, base_cap * 0.045), 8.0, base_cap * 1.15))
        rows.append(
            {
                "ts_iso": dt.isoformat(),
                "hour": hr,
                "dow": dow,
                "is_weekend": int(dow >= 5),
                "occupancy": round(occ, 1),
            }
        )
    return pd.DataFrame(rows)


def train_and_evaluate_crowd_models(
    db: Optional[CrowdDatabase] = None,
    max_capacity: int = 225,
    horizon_steps: int = 1,
) -> dict[str, Any]:
    """Train & chronologically evaluate RandomForest and GradientBoosting crowd forecasters.

    Uses real SQLite hourly crossing/occupancy history when sufficient (>= 48 hourly buckets),
    otherwise supplements with clearly labeled SIMULATED multi-week seasonality.
    Never claims accuracy without reporting real held-out chronological test metrics.
    """
    dataset_source = "SIMULATED_SEASONAL_BACKFILL"
    df_series = pd.DataFrame()

    if db is not None:
        try:
            with db._connect() as conn:
                q_df = pd.read_sql_query(
                    """
                    SELECT substr(ts_iso, 1, 13) AS hr_key,
                           AVG(CASE WHEN direction='IN' THEN 1.0 ELSE 0.0 END) * COUNT(*) AS entries_hr,
                           COUNT(*) AS events_hr
                    FROM crossing_events
                    GROUP BY hr_key
                    ORDER BY hr_key ASC
                    """,
                    conn,
                )
            if len(q_df) >= 48:
                dataset_source = "SQLITE_HISTORICAL_CROSSINGS"
                parsed = pd.to_datetime(q_df["hr_key"], format="%Y-%m-%dT%H", errors="coerce")
                q_df["hour"] = parsed.dt.hour.fillna(12).astype(int)
                q_df["dow"] = parsed.dt.dayofweek.fillna(0).astype(int)
                q_df["is_weekend"] = (q_df["dow"] >= 5).astype(int)
                q_df["occupancy"] = np.clip(q_df["entries_hr"].astype(float) * 3.5, 5.0, max_capacity * 1.2)
                df_series = q_df[["hour", "dow", "is_weekend", "occupancy"]].reset_index(drop=True)
        except Exception:
            pass

    if df_series.empty:
        sim_df = _build_synthetic_crowd_timeseries(n_hours=24 * 21, base_cap=max_capacity)
        df_series = sim_df[["hour", "dow", "is_weekend", "occupancy"]].copy()

    # Supervised lag features (past 1h, 2h, 3h, 6h, 24h + cyclical time encodings)
    feat = df_series.copy()
    feat["sin_hr"] = np.sin(2.0 * np.pi * feat["hour"] / 24.0)
    feat["cos_hr"] = np.cos(2.0 * np.pi * feat["hour"] / 24.0)
    for lag in (1, 2, 3, 6, 24):
        if len(feat) > lag + 12:
            feat[f"lag_{lag}"] = feat["occupancy"].shift(lag)
    feat["roll_3"] = feat["occupancy"].rolling(3).mean()
    feat["target"] = feat["occupancy"].shift(-horizon_steps)
    feat = feat.dropna().reset_index(drop=True)

    feature_cols = [c for c in feat.columns if c not in {"target", "occupancy", "hour"}]
    X = feat[feature_cols].to_numpy(dtype=np.float32)
    y = feat["target"].to_numpy(dtype=np.float32)

    # Strict chronological 75/25 split (no future leakage!)
    split_idx = max(16, int(len(X) * 0.75))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    candidates = {
        "RandomForestRegressor": RandomForestRegressor(n_estimators=90, max_depth=8, random_state=42, n_jobs=1),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=90, max_depth=4, learning_rate=0.08, random_state=42),
    }

    results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_mae = float("inf")
    best_preds = None

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = np.clip(model.predict(X_test), 0.0, max_capacity * 1.4)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds)) if len(y_test) > 2 else 0.0
        results[name] = {
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "r2": round(r2, 4),
            "test_samples": int(len(y_test)),
        }
        if mae < best_mae:
            best_mae = mae
            best_name = name
            best_preds = preds

    curve_df = pd.DataFrame(
        {
            "step": list(range(1, len(y_test) + 1)),
            "actual": np.round(y_test, 1),
            "predicted": np.round(best_preds if best_preds is not None else y_test, 1),
        }
    ).tail(48)

    payload = {
        "dataset_source": dataset_source,
        "samples_used": int(len(feat)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "horizon_min": 60 * horizon_steps,
        "best_model": best_name,
        "models": results,
        "best_metrics": results[best_name],
        "validation_curve": curve_df.to_dict(orient="records"),
    }

    if db is not None:
        bm = results[best_name]
        db.log_prediction_model_run(
            model_name=best_name,
            dataset_source=dataset_source,
            samples_used=int(len(feat)),
            mae=bm["mae"],
            rmse=bm["rmse"],
            r2=bm["r2"],
            horizon_min=60 * horizon_steps,
            metrics=results,
        )
    return payload


class PredictiveCrowdAnalytics:
    """Predicts future crowd counts & densities at +5, +15, +30, and +60 minutes."""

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
                w = np.exp(np.linspace(-1.2, 0.0, len(t_min)))
                c_arr = df_t["total_count"].astype(float).to_numpy()
                d_arr = df_t["peak_density"].astype(float).to_numpy()

                crowd_slope_per_min, c_resid = self._weighted_slope(t_min, c_arr, w)
                density_slope_per_min, _ = self._weighted_slope(t_min, d_arr, w)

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

        # 3. Compute +5, +15, +30, +60 minute predictions
        now_hr = now.hour
        now_season = hourly_weights.get(now_hr, 1.0)
        horizons: list[HorizonPrediction] = []
        warnings: list[str] = []
        recs: list[str] = []

        for h_min in HORIZONS_MIN:
            target_dt = now + timedelta(minutes=h_min)
            target_label = target_dt.strftime("%H:%M UTC")
            # Smoothly damp linear extrapolation over longer horizons (prevents runaway +60m spikes)
            eff_min = h_min / (1.0 + h_min / 20.0)
            mom_crowd = current_crowd + crowd_slope_per_min * eff_min
            mom_dens = current_density + density_slope_per_min * eff_min

            if hourly_weights:
                fut_season = hourly_weights.get(target_dt.hour, now_season)
                season_ratio = float(np.clip(fut_season / max(0.35, now_season), 0.65, 1.60))
                season_crowd = current_crowd * season_ratio
                season_dens = current_density * season_ratio
                w_mom = float(np.clip(1.0 - (h_min / 55.0), 0.22, 0.88))
                p_crowd = w_mom * mom_crowd + (1.0 - w_mom) * season_crowd
                p_dens = w_mom * mom_dens + (1.0 - w_mom) * season_dens
                basis = "actual+historical_seasonality"
            else:
                p_crowd = mom_crowd
                p_dens = mom_dens
                basis = "actual+trend"

            p_crowd = float(np.clip(p_crowd, 0.0, safe_cap * 1.45))
            p_dens = float(np.clip(p_dens, 0.0, 6.8))

            # Confidence decays honestly over longer horizons (lowest at +60m)
            data_bonus = min(14.0, (n_live / 30.0) * 8.0 + (min(hist_samples, 400) / 400.0) * 6.0)
            conf = float(np.clip(78.0 + data_bonus * 0.5 + (trend_r2 - 0.5) * 16.0 - h_min * 0.62, 40.0, 94.0))

            rel_spread = float(np.clip(0.08 + (h_min / 60.0) * 0.26 * (1.15 - conf / 120.0), 0.06, 0.36))
            low_c = max(0.0, p_crowd * (1.0 - rel_spread))
            high_c = p_crowd * (1.0 + rel_spread)
            low_d = max(0.0, p_dens * (1.0 - rel_spread))
            high_d = min(7.5, p_dens * (1.0 + rel_spread))

            occ_pct = (p_crowd / float(safe_cap)) * 100.0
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

        if warnings:
            recs.append("Pre-open overflow/alternate exits 10–15 minutes before forecast peak.")
            recs.append("Throttle entry gates by 20–30% if occupancy exceeds 80% of safe capacity.")
            recs.append("Notify zone coordinators on standby to guide bidirectional pedestrian lanes.")
        else:
            recs.append("Maintain standard monitoring cadence; all forecast horizons remain within safe thresholds.")

        # 4. Per-zone +15 min risk/density preview
        zone_preds: dict[str, dict] = {}
        for zid, rep in zone_reports.items():
            eff_15 = 15.0 / (1.0 + 15.0 / 20.0)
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
            recommendations=recs,
        )

    @staticmethod
    def _weighted_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
        w_sum = float(np.sum(w))
        if w_sum <= 1e-8 or len(x) < 2:
            return 0.0, 0.0
        mx = float(np.sum(w * x) / w_sum)
        my = float(np.sum(w * y) / w_sum)
        dx = x - mx
        denom = float(np.sum(w * dx * dx))
        if denom <= 1e-8:
            return 0.0, 0.0
        slope = float(np.sum(w * dx * (y - my)) / denom)
        pred = my + slope * dx
        resid = float(np.sqrt(np.sum(w * (y - pred) ** 2) / w_sum))
        return slope, resid
