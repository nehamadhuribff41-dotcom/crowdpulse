"""Movement pattern analysis, crowd pressure, optical flow, and anomaly detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional

import cv2
import numpy as np
from sklearn.ensemble import IsolationForest

from core.density import ZoneDensity
from core.detector import TrackedPerson


@dataclass
class ZoneMovement:
    zone_id: str
    mean_speed_mps: float
    speed_variance: float
    dominant_heading_deg: float
    direction_entropy: float  # 0 (uniform) to 1 (chaotic/turbulent)
    crowd_pressure: float     # Helbing-style: density * velocity variance
    counter_flow_score: float # 0..1 opposing stream clash indicator
    stagnation_score: float   # 0..1 high density + near-zero speed
    flow_magnitude: float     # optical flow proxy
    net_inflow_rate: float    # people/sec change
    anomaly_score: float      # 0..1 IsolationForest anomaly score
    is_anomaly: bool
    behavior_tag: str         # NORMAL | SURGE | COUNTER-FLOW | BOTTLENECK | PANIC | TURBULENCE


class MovementAnalyzer:
    """Analyzes track velocities, optical flow, turbulence, and ML anomalies per zone."""

    def __init__(self, history_window: int = 160):
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_counts: dict[str, Deque[tuple[float, int]]] = {}
        self._feature_buffer: Deque[list[float]] = deque(maxlen=history_window)
        self._iso_model: Optional[IsolationForest] = None
        self._last_fit_count = 0

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_counts.clear()
        self._feature_buffer.clear()
        self._iso_model = None
        self._last_fit_count = 0

    def compute_optical_flow_mag(self, frame_bgr: np.ndarray, scale: float = 0.25) -> np.ndarray:
        """Compute downscaled Farneback dense optical flow magnitude map."""
        small = cv2.resize(frame_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            return np.zeros_like(gray, dtype=np.float32)

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None, 0.5, 2, 11, 2, 5, 1.1, 0
        )
        self._prev_gray = gray
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        return mag.astype(np.float32)

    def analyze_zones(
        self,
        frame_bgr: np.ndarray,
        zone_buckets: dict[str, list[TrackedPerson]],
        zone_densities: dict[str, ZoneDensity],
        zone_rects_norm: dict[str, tuple[float, float, float, float]],
        timestamp: float,
    ) -> dict[str, ZoneMovement]:
        flow_mag = self.compute_optical_flow_mag(frame_bgr)
        fh, fw = flow_mag.shape[:2]

        raw_features: dict[str, list[float]] = {}
        results: dict[str, ZoneMovement] = {}

        for zid, people in zone_buckets.items():
            zd = zone_densities[zid]
            # Track net inflow rate over recent window
            cq = self._prev_counts.setdefault(zid, deque(maxlen=15))
            cq.append((timestamp, zd.count))
            net_inflow = 0.0
            if len(cq) >= 2:
                t0, c0 = cq[0]
                dt = max(0.25, timestamp - t0)
                net_inflow = (zd.count - c0) / dt

            # Optical flow average inside zone
            x1n, y1n, x2n, y2n = zone_rects_norm[zid]
            ox1, oy1 = int(x1n * fw), int(y1n * fh)
            ox2, oy2 = max(ox1 + 1, int(x2n * fw)), max(oy1 + 1, int(y2n * fh))
            zone_flow = float(np.mean(flow_mag[oy1:oy2, ox1:ox2]))

            if people:
                speeds = np.array([p.speed_mps for p in people], dtype=np.float32)
                mean_speed = float(np.mean(speeds))
                vxs = np.array([p.vx for p in people], dtype=np.float32)
                vys = np.array([p.vy for p in people], dtype=np.float32)
                speed_var = float(np.var(speeds))
                # Normalize directional variance from pixel velocities
                vx_m = vxs / 18.0
                vy_m = vys / 18.0
                vel_var = float(np.var(vx_m) + np.var(vy_m))

                moving = speeds > 0.25
                if np.any(moving):
                    angles = np.array([p.heading_rad for p, m in zip(people, moving) if m], dtype=np.float32)
                    # Circular mean heading
                    sin_sum = float(np.sum(np.sin(angles)))
                    cos_sum = float(np.sum(np.cos(angles)))
                    dom_heading = math.degrees(math.atan2(sin_sum, cos_sum))
                    # 8-bin Shannon entropy normalized to [0, 1]
                    hist, _ = np.histogram(angles, bins=8, range=(-math.pi, math.pi))
                    probs = hist[hist > 0] / float(np.sum(hist))
                    entropy = float(-np.sum(probs * np.log2(probs)) / math.log2(8))
                    # Counter-flow: opposing pairs share high energy when resultant length R is low
                    r_len = math.hypot(sin_sum, cos_sum) / max(1, len(angles))
                    counter_flow = float(np.clip((1.0 - r_len) * min(1.0, mean_speed / 1.1), 0.0, 1.0))
                else:
                    dom_heading = 0.0
                    entropy = 0.0
                    counter_flow = 0.0
            else:
                mean_speed = 0.0
                speed_var = 0.0
                vel_var = 0.0
                dom_heading = 0.0
                entropy = 0.0
                counter_flow = 0.0

            # Helbing crowd pressure proxy P = density * velocity variance
            crowd_pressure = float(min(12.0, zd.density_ppm2 * (vel_var + 0.15 * zone_flow)))
            # Stagnation: high density combined with very low movement speed
            if zd.density_ppm2 >= 1.2:
                stagnation = float(
                    np.clip((zd.density_ppm2 / 3.8) * (1.0 - min(1.0, mean_speed / 0.85)), 0.0, 1.0)
                )
            else:
                stagnation = 0.0

            feat = [zd.density_ppm2, mean_speed, crowd_pressure, entropy, counter_flow, net_inflow]
            raw_features[zid] = feat
            self._feature_buffer.append(feat)

            results[zid] = ZoneMovement(
                zone_id=zid,
                mean_speed_mps=round(mean_speed, 2),
                speed_variance=round(speed_var, 2),
                dominant_heading_deg=round(dom_heading, 1),
                direction_entropy=round(entropy, 2),
                crowd_pressure=round(crowd_pressure, 2),
                counter_flow_score=round(counter_flow, 2),
                stagnation_score=round(stagnation, 2),
                flow_magnitude=round(zone_flow, 2),
                net_inflow_rate=round(net_inflow, 2),
                anomaly_score=0.0,
                is_anomaly=False,
                behavior_tag="NORMAL",
            )

        # Periodically fit lightweight IsolationForest for unsupervised anomaly detection
        if len(self._feature_buffer) >= 36 and (
            self._iso_model is None or len(self._feature_buffer) - self._last_fit_count >= 30
        ):
            X = np.array(self._feature_buffer, dtype=np.float32)
            self._iso_model = IsolationForest(
                n_estimators=60,
                contamination=0.10,
                random_state=42,
            )
            self._iso_model.fit(X)
            self._last_fit_count = len(self._feature_buffer)

        for zid, zm in results.items():
            if self._iso_model is not None:
                x = np.array([raw_features[zid]], dtype=np.float32)
                raw_score = float(self._iso_model.decision_function(x)[0])
                # Map decision_function (~ -0.25..0.25) to [0, 1] anomaly probability
                a_score = float(np.clip(0.5 - raw_score * 2.2, 0.0, 1.0))
                zm.anomaly_score = round(a_score, 2)
                zm.is_anomaly = bool(a_score >= 0.68)
            else:
                # Heuristic bootstrap before enough baseline samples arrive
                a_score = float(
                    np.clip(
                        0.35 * zm.counter_flow_score
                        + 0.35 * min(1.0, zm.crowd_pressure / 4.0)
                        + 0.30 * zm.stagnation_score,
                        0.0,
                        1.0,
                    )
                )
                zm.anomaly_score = round(a_score, 2)
                zm.is_anomaly = a_score >= 0.72

            zm.behavior_tag = self._classify_behavior(zone_densities[zid], zm)

        return results

    @staticmethod
    def _classify_behavior(zd: ZoneDensity, zm: ZoneMovement) -> str:
        if zm.mean_speed_mps >= 2.2 and (zm.direction_entropy >= 0.65 or zm.crowd_pressure >= 3.2):
            return "PANIC"
        if zm.stagnation_score >= 0.62 and zd.density_ppm2 >= 2.2:
            return "BOTTLENECK"
        if zm.counter_flow_score >= 0.56 and zd.density_ppm2 >= 1.1:
            return "COUNTER-FLOW"
        if zm.net_inflow_rate >= 1.2 and zd.density_ppm2 >= 1.4:
            return "SURGE"
        if zm.direction_entropy >= 0.78 and zm.crowd_pressure >= 1.8:
            return "TURBULENCE"
        return "NORMAL"
