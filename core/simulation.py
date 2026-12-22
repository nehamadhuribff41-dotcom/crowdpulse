"""Vectorized Helbing-inspired crowd simulator for Live CCTV Demo & What-If Digital Twin."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from config.settings import FRAME_HEIGHT, FRAME_WIDTH
from config.venues import VenuePreset


@dataclass
class SimulationParams:
    scenario: str = "festival_surge"  # festival_surge | railway_rush | counterflow_clash | stadium_evac | normal_flow
    n_agents: int = 135
    surge_multiplier: float = 1.0
    panic_mode: bool = False
    closed_exit_ids: tuple[str, ...] = ()
    diversion_pct: float = 0.0  # 0..0.7 divert flow away from primary bottleneck
    open_emergency_exit: bool = False
    bottleneck_severity: float = 0.5  # 0..1
    seed: int = 42


class CrowdSimulator:
    """Real-time vectorized agent-based crowd dynamics & CCTV frame renderer."""

    def __init__(
        self,
        venue: VenuePreset,
        params: Optional[SimulationParams] = None,
        width: int = FRAME_WIDTH,
        height: int = FRAME_HEIGHT,
    ):
        self.venue = venue
        self.params = params or SimulationParams()
        self.width = width
        self.height = height
        self.rng = np.random.default_rng(self.params.seed)
        self.time_sec = 0.0
        self.frame_idx = 0

        self.positions = np.zeros((0, 2), dtype=np.float32)
        self.velocities = np.zeros((0, 2), dtype=np.float32)
        self.targets = np.zeros((0, 2), dtype=np.float32)
        self.agent_ids = np.zeros(0, dtype=np.int32)
        self.groups = np.zeros(0, dtype=np.int32)  # 0=main, 1=counter/alt
        self.colors = np.zeros((0, 3), dtype=np.uint8)
        self.speeds_pref = np.zeros(0, dtype=np.float32)

        self._bg_cache = self._build_background()
        self._spawn_agents()

    def _build_background(self) -> np.ndarray:
        """Render a realistic stylized CCTV floor plan canvas for the venue."""
        bg = np.full((self.height, self.width, 3), (20, 25, 34), dtype=np.uint8)

        # Subtle concrete tile grid
        step = 48
        for x in range(0, self.width, step):
            cv2.line(bg, (x, 0), (x, self.height), (29, 36, 48), 1)
        for y in range(0, self.height, step):
            cv2.line(bg, (0, y), (self.width, y), (29, 36, 48), 1)

        # Draw venue zone floor pads & subtle labels
        for z in self.venue.zones:
            x1, y1, x2, y2 = z.to_pixel_rect(self.width, self.height)
            pad_col = (24, 34, 46)
            if z.is_exit:
                pad_col = (20, 40, 36)
            elif z.is_entry:
                pad_col = (26, 33, 52)
            cv2.rectangle(bg, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), pad_col, -1)
            if z.is_exit:
                cv2.putText(bg, "EXIT", (x2 - 48, y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (52, 211, 153), 1, cv2.LINE_AA)
            if z.is_entry:
                cv2.putText(bg, "ENTRY", (x1 + 10, y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (96, 165, 250), 1, cv2.LINE_AA)

        # Draw structural barricade pillars depending on bottleneck severity
        mid_x1 = int(self.width * 0.33)
        mid_x2 = int(self.width * 0.67)
        mid_y = int(self.height * 0.50)
        bar_len = int(28 + 38 * self.params.bottleneck_severity)
        cv2.rectangle(bg, (mid_x1 - 5, mid_y - bar_len // 2), (mid_x1 + 5, mid_y + bar_len // 2), (62, 74, 92), -1)
        cv2.rectangle(bg, (mid_x2 - 5, mid_y - bar_len // 2), (mid_x2 + 5, mid_y + bar_len // 2), (62, 74, 92), -1)

        # Slight ambient spotlight vignette at central hotspot zone
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        cx, cy = self.width * 0.5, self.height * 0.32
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        glow = np.clip(1.0 - dist / (self.width * 0.55), 0.0, 1.0) * 18.0
        bg = np.clip(bg.astype(np.float32) + glow[..., None], 0, 255).astype(np.uint8)
        return bg

    def _spawn_agents(self) -> None:
        n = max(15, min(320, int(self.params.n_agents * self.params.surge_multiplier)))
        self.agent_ids = np.arange(1, n + 1, dtype=np.int32)
        self.positions = np.column_stack(
            [
                self.rng.uniform(28, self.width - 28, n),
                self.rng.uniform(28, self.height - 28, n),
            ]
        ).astype(np.float32)
        self.velocities = self.rng.normal(0.0, 4.0, (n, 2)).astype(np.float32)
        self.groups = np.zeros(n, dtype=np.int32)
        self.speeds_pref = self.rng.uniform(24.0, 42.0, n).astype(np.float32)
        if self.params.panic_mode:
            self.speeds_pref *= 1.65

        palette = np.array(
            [
                [235, 195, 70],   # warm amber jacket (BGR)
                [225, 150, 75],   # sky blue-orange
                [135, 225, 110],  # sage green
                [200, 130, 235],  # lavender
                [115, 200, 245],  # golden tan
                [225, 225, 235],  # off-white
            ],
            dtype=np.uint8,
        )
        self.colors = palette[self.rng.integers(0, len(palette), n)]

        if self.params.scenario == "counterflow_clash":
            self.groups[: n // 2] = 0
            self.groups[n // 2 :] = 1
            self.positions[: n // 2, 0] = self.rng.uniform(25, self.width * 0.36, n // 2)
            self.positions[n // 2 :, 0] = self.rng.uniform(self.width * 0.64, self.width - 25, n - n // 2)
            self.positions[:, 1] = self.rng.uniform(self.height * 0.16, self.height * 0.84, n)
            self.colors[: n // 2] = np.array([255, 210, 60], dtype=np.uint8)
            self.colors[n // 2 :] = np.array([90, 115, 255], dtype=np.uint8)

        self.targets = np.array([self._pick_target(i) for i in range(n)], dtype=np.float32)

    def _zone_center_px(self, zone_id: str) -> tuple[float, float]:
        z = self.venue.zone_map().get(zone_id) or self.venue.zones[0]
        cx, cy = z.center_norm()
        return (
            float(np.clip(cx * self.width + self.rng.uniform(-65, 65), 24, self.width - 24)),
            float(np.clip(cy * self.height + self.rng.uniform(-45, 45), 24, self.height - 24)),
        )

    def _pick_target(self, idx: int) -> tuple[float, float]:
        closed = set(self.params.closed_exit_ids)
        # Diversion shifts a fraction of agents away from the hotspot (Z2)
        if self.rng.random() < self.params.diversion_pct:
            safe_candidates = [z.zone_id for z in self.venue.zones if z.zone_id in {"Z4", "Z6", "Z3"} and z.zone_id not in closed]
            if self.params.open_emergency_exit and "Z6" not in closed:
                safe_candidates.append("Z6")
            if safe_candidates:
                return self._zone_center_px(str(self.rng.choice(safe_candidates)))

        sc = self.params.scenario
        if sc == "festival_surge":
            # Heavy pull toward Z2 (Stage Front) unless diverted
            if self.rng.random() < 0.56:
                return (
                    float(self.width * 0.50 + self.rng.uniform(-85, 85)),
                    float(self.height * 0.24 + self.rng.uniform(-55, 55)),
                )
            alt = [z.zone_id for z in self.venue.zones if z.zone_id not in closed]
            return self._zone_center_px(str(self.rng.choice(alt or ["Z5"])))

        if sc == "railway_rush":
            # Agents converge on Z2 (Footbridge Entry) -> Z3 (Platform 1-2 Stairs)
            if self.rng.random() < 0.52 and "Z2" not in closed:
                return self._zone_center_px("Z2")
            exits = [z.zone_id for z in self.venue.zones if z.is_exit and z.zone_id not in closed]
            return self._zone_center_px(str(self.rng.choice(exits or ["Z5"])))

        if sc == "counterflow_clash":
            if self.groups[idx] == 0:
                return (float(self.width - 35), float(self.height * 0.50 + self.rng.uniform(-95, 95)))
            return (35.0, float(self.height * 0.50 + self.rng.uniform(-95, 95)))

        if sc == "stadium_evac":
            exits = [z.zone_id for z in self.venue.zones if z.is_exit and z.zone_id not in closed]
            if self.params.open_emergency_exit:
                exits.extend(["Z6", "Z4"])
            return self._zone_center_px(str(self.rng.choice(exits or ["Z4"])))

        # Normal balanced flow
        candidates = [z.zone_id for z in self.venue.zones if z.zone_id not in closed]
        return self._zone_center_px(str(self.rng.choice(candidates or ["Z5"])))

    def step(self, dt: float = 0.20) -> tuple[np.ndarray, list[dict]]:
        """Advance social-force simulation by dt seconds and return (frame_bgr, agents)."""
        n = len(self.positions)
        if n == 0:
            return self._bg_cache.copy(), []

        self.time_sec += dt
        self.frame_idx += 1

        # 1. Goal-seeking driving force
        to_goal = self.targets - self.positions
        dist_goal = np.linalg.norm(to_goal, axis=1, keepdims=True) + 1e-4
        desired_dir = to_goal / dist_goal
        desired_vel = desired_dir * self.speeds_pref[:, None]

        # Re-target agents who arrived
        arrived = dist_goal[:, 0] < 24.0
        for i in np.where(arrived)[0]:
            if self.params.scenario == "counterflow_clash":
                # Wrap across for sustained counter-flow
                self.positions[i, 0] = 26.0 if self.groups[i] == 0 else self.width - 26.0
                self.positions[i, 1] = float(self.rng.uniform(self.height * 0.16, self.height * 0.84))
            elif self.params.scenario == "stadium_evac":
                # Respawn at North Tunnel / Inner Concourse to maintain egress pressure
                self.positions[i, 0] = float(self.rng.uniform(self.width * 0.36, self.width * 0.64))
                self.positions[i, 1] = float(self.rng.uniform(self.height * 0.12, self.height * 0.72))
            self.targets[i] = self._pick_target(int(i))

        # 2. Vectorized pairwise social repulsion (keeps crowds realistic & creates crush pressure)
        diff = self.positions[:, None, :] - self.positions[None, :, :]  # (N, N, 2)
        dist = np.linalg.norm(diff, axis=2) + 1e-4
        np.fill_diagonal(dist, 9999.0)
        personal_r = 22.0
        rep_mag = np.where(dist < personal_r * 1.9, 62.0 * np.exp((personal_r - dist) / 11.0), 0.0)
        rep_mag = np.clip(rep_mag, 0.0, 90.0)
        unit = diff / dist[:, :, None]
        rep_force = np.sum(unit * rep_mag[:, :, None], axis=1)

        # 3. Dynamic surge / panic turbulence jitter
        turbulence = 18.0 if not self.params.panic_mode else 46.0
        noise = self.rng.normal(0.0, turbulence, (n, 2)).astype(np.float32)

        # Surge oscillation keeps festival/railway scenes dynamically escalating & recovering
        if self.params.scenario in {"festival_surge", "railway_rush"} and self.params.diversion_pct < 0.25:
            wave = 0.5 + 0.5 * math.sin(self.time_sec * 0.16 - 0.8)
            hotspot = np.array([self.width * 0.50, self.height * 0.25], dtype=np.float32)
            pull = hotspot - self.positions
            pull_d = np.linalg.norm(pull, axis=1, keepdims=True) + 1e-4
            pull_force = (pull / pull_d) * (24.0 * wave)
        else:
            pull_force = 0.0

        # 4. Integrate velocity & position
        acc = (desired_vel - self.velocities) * 2.2 + rep_force + noise + pull_force
        self.velocities += acc * dt
        max_spd = 78.0 if self.params.panic_mode else 52.0
        spd = np.linalg.norm(self.velocities, axis=1, keepdims=True) + 1e-4
        scale = np.minimum(1.0, max_spd / spd)
        self.velocities *= scale

        self.positions += self.velocities * dt
        self.positions[:, 0] = np.clip(self.positions[:, 0], 14, self.width - 14)
        self.positions[:, 1] = np.clip(self.positions[:, 1], 14, self.height - 14)

        frame = self._render_frame()
        agents = [
            {
                "id": int(self.agent_ids[i]),
                "x": float(self.positions[i, 0]),
                "y": float(self.positions[i, 1]),
                "vx": float(self.velocities[i, 0]),
                "vy": float(self.velocities[i, 1]),
                "speed_mps": float(np.linalg.norm(self.velocities[i]) / 18.0),
                "radius": 6,
            }
            for i in range(n)
        ]
        return frame, agents

    def _render_frame(self) -> np.ndarray:
        frame = self._bg_cache.copy()
        # Highlight closed exits in red hatch
        for zid in self.params.closed_exit_ids:
            z = self.venue.zone_map().get(zid)
            if z:
                x1, y1, x2, y2 = z.to_pixel_rect(self.width, self.height)
                cv2.rectangle(frame, (x1 + 6, y1 + 6), (x2 - 6, y2 - 6), (40, 40, 140), 2)
                cv2.putText(frame, "GATE CLOSED", (x1 + 18, y2 - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (68, 68, 239), 2, cv2.LINE_AA)

        # Render overhead pedestrian silhouettes (shoulders + head) for authentic CCTV look
        for i in range(len(self.positions)):
            x = int(self.positions[i, 0])
            y = int(self.positions[i, 1])
            col = tuple(int(c) for c in self.colors[i])
            # Soft shadow
            cv2.circle(frame, (x + 2, y + 3), 7, (10, 12, 16), -1)
            # Shoulders / torso
            cv2.ellipse(frame, (x, y), (7, 5), 0, 0, 360, col, -1)
            # Head
            cv2.circle(frame, (x, y - 1), 3, (230, 224, 214), -1)

        # Subtle CCTV scanline & timestamp bar
        cv2.putText(
            frame,
            f"CAM-01 LIVE SIM | {self.params.scenario.upper()} | T+{self.time_sec:05.1f}s | AGENTS: {len(self.positions)}",
            (12, self.height - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (148, 163, 184),
            1,
            cv2.LINE_AA,
        )
        return frame


def run_whatif_comparison(
    venue: VenuePreset,
    baseline_params: SimulationParams,
    mitigation_params: SimulationParams,
    steps: int = 75,
    dt: float = 0.25,
) -> dict:
    """Run headless baseline vs mitigation What-If simulations and return comparative KPIs."""

    def _run_once(p: SimulationParams) -> dict:
        sim = CrowdSimulator(venue=venue, params=p, width=FRAME_WIDTH, height=FRAME_HEIGHT)
        times = []
        peak_risks = []
        avg_densities = []
        peak_densities = []
        max_zone_names = []
        final_agents = []
        zone_series: dict[str, list[float]] = {z.zone_id: [] for z in venue.zones}

        time_to_crit = None
        for step_i in range(steps):
            _, agents = sim.step(dt=dt)
            zone_counts: dict[str, int] = {z.zone_id: 0 for z in venue.zones}
            zone_speeds: dict[str, list[float]] = {z.zone_id: [] for z in venue.zones}

            for ag in agents:
                nx = ag["x"] / FRAME_WIDTH
                ny = ag["y"] / FRAME_HEIGHT
                for z in venue.zones:
                    if z.contains_norm(nx, ny):
                        zone_counts[z.zone_id] += 1
                        zone_speeds[z.zone_id].append(ag["speed_mps"])
                        break

            z_risks = {}
            z_dens = {}
            for z in venue.zones:
                cnt = zone_counts[z.zone_id]
                # Realistic physical packing scale (capped at 6.0 p/m^2 physical crush limit)
                raw_dens = (cnt * z.perspective_factor) / max(1.0, z.area_m2 * 0.98)
                dens = float(np.clip(raw_dens, 0.0, 6.0))
                spds = zone_speeds[z.zone_id]
                mean_spd = float(np.mean(spds)) if spds else 0.0
                vel_var = float(np.var(spds)) if len(spds) > 1 else 0.0
                pressure = dens * (0.24 + vel_var * 0.55)
                stag = (dens / 4.2) * (1.0 - min(1.0, mean_spd / 0.9)) if dens > 1.2 else 0.0
                risk = float(np.clip(dens * 13.8 + pressure * 5.8 + stag * 14.0 + (10.0 if p.panic_mode else 0.0), 0.0, 99.0))
                z_risks[z.zone_id] = round(risk, 1)
                z_dens[z.zone_id] = round(dens, 2)
                zone_series[z.zone_id].append(round(risk, 1))

            hotspot_id = max(z_risks, key=z_risks.get)
            p_risk = z_risks[hotspot_id]
            p_dens = max(z_dens.values())
            a_dens = float(np.mean(list(z_dens.values())))

            t_val = round((step_i + 1) * dt * 4.0, 1)  # scaled virtual event seconds
            times.append(t_val)
            peak_risks.append(p_risk)
            avg_densities.append(round(a_dens, 2))
            peak_densities.append(round(p_dens, 2))
            max_zone_names.append(hotspot_id)
            if time_to_crit is None and p_risk >= 80.0:
                time_to_crit = t_val
            if step_i == steps - 1:
                final_agents = agents

        est_evac_sec = round(max(45.0, (len(final_agents) * 1.45) / max(0.45, (1.0 - 0.35 * len(p.closed_exit_ids) + (0.28 if p.open_emergency_exit else 0.0)))), 1)
        return {
            "times": times,
            "peak_risks": peak_risks,
            "avg_densities": avg_densities,
            "peak_densities": peak_densities,
            "zone_series": zone_series,
            "peak_risk": round(max(peak_risks), 1),
            "final_risk": round(peak_risks[-1], 1),
            "peak_density": round(max(peak_densities), 2),
            "time_to_critical_sec": time_to_crit,
            "est_evac_sec": est_evac_sec,
            "final_agents": final_agents,
        }

    base = _run_once(baseline_params)
    mit = _run_once(mitigation_params)
    return {
        "baseline": base,
        "mitigation": mit,
        "risk_reduction": round(base["peak_risk"] - mit["peak_risk"], 1),
        "density_reduction": round(base["peak_density"] - mit["peak_density"], 2),
        "evac_time_saved": round(base["est_evac_sec"] - mit["est_evac_sec"], 1),
    }
