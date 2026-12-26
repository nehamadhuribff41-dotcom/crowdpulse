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

        # Subtle balanced ambient venue lighting across all zones (no Z2-only spotlight bias)
        yy, xx = np.mgrid[0 : self.height, 0 : self.width]
        cx, cy = self.width * 0.5, self.height * 0.5
        dist = np.sqrt(((xx - cx) / max(1.0, self.width * 0.6)) ** 2 + ((yy - cy) / max(1.0, self.height * 0.6)) ** 2)
        glow = np.clip(1.0 - dist, 0.0, 1.0) * 12.0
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

    def _active_focus_zones(self) -> list[str]:
        """Return rotating pair of active surge zones across ALL non-closed venue zones."""
        closed = set(self.params.closed_exit_ids)
        open_zones = [z.zone_id for z in self.venue.zones if z.zone_id not in closed]
        if not open_zones:
            return [self.venue.zones[0].zone_id]
        # Shift primary & secondary wave zones continuously over time so EVERY zone gets active crowd waves
        phase = int(self.time_sec // 12.0) % len(open_zones)
        primary = open_zones[phase]
        secondary = open_zones[(phase + max(1, len(open_zones) // 2)) % len(open_zones)]
        return [primary, secondary] if secondary != primary else [primary]

    def _zone_center_px(self, zone_id: str) -> tuple[float, float]:
        z = self.venue.zone_map().get(zone_id) or self.venue.zones[0]
        cx, cy = z.center_norm()
        return (
            float(np.clip(cx * self.width + self.rng.uniform(-65, 65), 24, self.width - 24)),
            float(np.clip(cy * self.height + self.rng.uniform(-45, 45), 24, self.height - 24)),
        )

    def _pick_target(self, idx: int) -> tuple[float, float]:
        closed = set(self.params.closed_exit_ids)
        open_zones = [z.zone_id for z in self.venue.zones if z.zone_id not in closed]
        focus = self._active_focus_zones()

        # Diversion spreads crowd from active hotspots into open lower-density zones
        if self.rng.random() < self.params.diversion_pct:
            alt_exits = [z.zone_id for z in self.venue.zones if z.zone_id not in closed and z.zone_id not in focus]
            if self.params.open_emergency_exit:
                alt_exits.extend([z.zone_id for z in self.venue.zones if z.is_exit and z.zone_id not in closed])
            if alt_exits:
                return self._zone_center_px(str(self.rng.choice(alt_exits)))

        sc = self.params.scenario
        if sc == "festival_surge":
            # Balanced multi-zone activity: ~34% toward rotating focus pair, ~66% spread across all zones
            if self.rng.random() < 0.34:
                return self._zone_center_px(str(self.rng.choice(focus)))
            return self._zone_center_px(str(self.rng.choice(open_zones or ["Z5"])))

        if sc == "railway_rush":
            # Rush pulses flow across entry gates, bridges, concourse AND platform exits (all zones active)
            entries_and_hubs = [
                z.zone_id for z in self.venue.zones
                if (z.is_entry or z.is_exit or z.zone_id in focus) and z.zone_id not in closed
            ]
            if self.rng.random() < 0.42 and entries_and_hubs:
                return self._zone_center_px(str(self.rng.choice(entries_and_hubs)))
            return self._zone_center_px(str(self.rng.choice(open_zones or ["Z5"])))

        if sc == "counterflow_clash":
            if self.groups[idx] == 0:
                return (float(self.width - 35), float(self.height * 0.50 + self.rng.uniform(-95, 95)))
            return (35.0, float(self.height * 0.50 + self.rng.uniform(-95, 95)))

        if sc == "stadium_evac":
            exits = [z.zone_id for z in self.venue.zones if z.is_exit and z.zone_id not in closed]
            if self.params.open_emergency_exit:
                exits.extend([z.zone_id for z in self.venue.zones if z.is_exit and z.zone_id not in closed])
            return self._zone_center_px(str(self.rng.choice(exits or open_zones or ["Z4"])))

        # Normal balanced flow across every zone
        return self._zone_center_px(str(self.rng.choice(open_zones or ["Z5"])))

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
                # Respawn broadly across interior zones so every egress route stays loaded
                self.positions[i, 0] = float(self.rng.uniform(self.width * 0.18, self.width * 0.82))
                self.positions[i, 1] = float(self.rng.uniform(self.height * 0.12, self.height * 0.85))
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

        # Rotating multi-zone surge wave pulls agents gently toward the active focus zone
        # (cycles through ALL zones Z1..Z6 so monitoring & alerts never stay locked on Z2 only)
        if self.params.scenario in {"festival_surge", "railway_rush"} and self.params.diversion_pct < 0.25:
            wave = 0.5 + 0.5 * math.sin(self.time_sec * 0.22 - 0.5)
            zmap = self.venue.zone_map()
            focus_ids = self._active_focus_zones()
            fz = zmap.get(focus_ids[0]) or self.venue.zones[0]
            fx, fy = fz.center_norm()
            hotspot = np.array([self.width * fx, self.height * fy], dtype=np.float32)
            pull = hotspot - self.positions
            pull_d = np.linalg.norm(pull, axis=1, keepdims=True) + 1e-4
            # Only attract nearest 60% radius so outer zones remain genuinely active too
            local_mask = (pull_d < (self.width * 0.48)).astype(np.float32)
            pull_force = (pull / pull_d) * (18.0 * wave) * local_mask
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


def simulate_large_scale_venue(
    crowd_size: int = 2500,
    entrances: int = 4,
    exits: int = 4,
    corridor_width_m: float = 4.5,
    restricted_pct: float = 10.0,
    venue_area_m2: float = 1600.0,
    scenario: str = "emergency_evacuation",  # normal | congestion | bottleneck | emergency_evacuation
    diversion_pct: float = 35.0,
    open_emergency_exits: int = 1,
    throttle_pct: float = 20.0,
    blocked_exits: int = 0,
    seed: int = 42,
) -> dict:
    """Macro-scale continuum & Fruin-capacity crowd simulator (100 to 10,000 people).

    Uses established pedestrian flow dynamics (SFPE/Fruin effective exit flow rate)
    to compare normal vs emergency conditions, heatmaps, bottlenecks, and 4 evacuation strategies.
    Clearly tagged as SIMULATED digital-twin output.
    """
    n_pax = int(max(100, min(10_000, crowd_size)))
    eff_area = max(120.0, float(venue_area_m2) * (1.0 - max(0.0, min(50.0, restricted_pct)) / 100.0))
    usable_exits = max(1, int(exits) - max(0, min(int(exits) - 1, int(blocked_exits))))
    rng = np.random.default_rng(seed)

    # Effective discharge capacity (people/min) per corridor meter (Fruin ~72 p/(m*min) free, drops under congestion)
    def _eval_strategy(
        name: str,
        open_ex: int,
        em_ex: int,
        div_frac: float,
        thr_frac: float,
        panic_pen: float,
    ) -> dict:
        total_ex = max(1, open_ex + em_ex)
        # Flow per exit width (~2.4m standard gate) adjusted by corridor pinch & panic arch-effect
        eff_exit_width_m = total_ex * min(corridor_width_m * 0.72, 3.2)
        raw_cap_per_min = eff_exit_width_m * 62.0 * (1.0 + 0.18 * div_frac) / panic_pen
        # Effective population needing clearance (throttling slows fresh inflow during congestion)
        eff_demand = n_pax * (1.0 - 0.12 * thr_frac)
        evac_min = eff_demand / max(15.0, raw_cap_per_min)
        avg_density = eff_demand / eff_area
        # Peak bottleneck density scales higher when few exits / narrow corridors / high panic
        conc_factor = 1.15 + (0.65 / max(1, total_ex)) + (1.4 / max(1.5, corridor_width_m)) + (0.45 * (panic_pen - 1.0))
        conc_factor *= (1.0 - 0.22 * div_frac) * (1.0 - 0.15 * thr_frac)
        peak_density = float(np.clip(avg_density * conc_factor, 0.2, 6.8))
        route_util_pct = float(np.clip((eff_demand / max(1.0, raw_cap_per_min * 6.0)) * 100.0, 5.0, 180.0))
        safety_score = float(np.clip(100.0 - (peak_density / 4.8) * 75.0 - max(0.0, evac_min - 4.0) * 3.5, 5.0, 98.0))
        return {
            "Strategy": name,
            "Open Exits": total_ex,
            "Route Cap (pax/min)": round(raw_cap_per_min, 0),
            "Est. Evac Time (min)": round(evac_min, 2),
            "Peak Density (p/m²)": round(peak_density, 2),
            "Route Utilization (%)": round(route_util_pct, 1),
            "Safety Score (0-100)": round(safety_score, 1),
        }

    panic_factor = {
        "normal": 1.0,
        "congestion": 1.16,
        "bottleneck": 1.32,
        "emergency_evacuation": 1.28,
    }.get(scenario, 1.15)

    strategies = [
        _eval_strategy("Baseline (No Action)", usable_exits, 0, 0.0, 0.0, panic_factor),
        _eval_strategy(f"Route Diversion ({int(diversion_pct)}%)", usable_exits, 0, diversion_pct / 100.0, 0.0, panic_factor * 0.92),
        _eval_strategy(f"Open +{int(open_emergency_exits)} Emergency Exit(s)", usable_exits, int(open_emergency_exits), 0.15, 0.0, panic_factor * 0.90),
        _eval_strategy("Full Combined Response", usable_exits, int(open_emergency_exits), diversion_pct / 100.0, throttle_pct / 100.0, max(1.0, panic_factor * 0.80)),
    ]

    # Build 20x32 normal vs emergency spatial heatmaps showing corridors, restricted area, and exit hotspots
    gh, gw = 20, 32
    yy, xx = np.mgrid[0:gh, 0:gw]
    base_avg = n_pax / eff_area
    normal_hm = np.full((gh, gw), base_avg * 0.55, dtype=np.float32) + rng.normal(0.0, base_avg * 0.05, (gh, gw)).astype(np.float32)
    emerg_hm = normal_hm.copy()

    # Add central concourse load
    normal_hm += base_avg * 0.45 * np.exp(-(((xx - gw * 0.5) / 8.0) ** 2 + ((yy - gh * 0.5) / 5.0) ** 2))
    # Emergency queues concentrate heavily around exits & narrow central choke
    emerg_hm += base_avg * 1.15 * np.exp(-(((xx - gw * 0.5) / 6.0) ** 2 + ((yy - gh * 0.45) / 4.0) ** 2))
    for e_i in range(usable_exits):
        ex_x = (e_i + 0.5) * (gw / usable_exits)
        ex_y = gh - 2.0
        amp = base_avg * (1.2 + 0.5 * (panic_factor - 1.0))
        emerg_hm += amp * np.exp(-(((xx - ex_x) / 3.4) ** 2 + ((yy - ex_y) / 2.6) ** 2))

    # Zero out restricted region (top-right slice scaled by restricted_pct)
    if restricted_pct > 0:
        res_cols = max(1, int(gw * (restricted_pct / 100.0) * 1.2))
        normal_hm[: int(gh * 0.4), gw - res_cols :] = 0.0
        emerg_hm[: int(gh * 0.4), gw - res_cols :] = 0.0

    normal_hm = np.clip(normal_hm, 0.0, 6.8)
    emerg_hm = np.clip(emerg_hm, 0.0, 6.8)

    # Identify predicted congestion bottlenecks from emergency grid
    bottlenecks = []
    if float(np.max(emerg_hm)) >= 2.0:
        flat_idx = np.argsort(-emerg_hm.ravel())[:120]
        picked: list[tuple[int, int]] = []
        for fi in flat_idx:
            ry, rx = int(fi // gw), int(fi % gw)
            if any(abs(ry - py) <= 3 and abs(rx - px) <= 4 for py, px in picked):
                continue
            picked.append((ry, rx))
            d_val = float(emerg_hm[ry, rx])
            loc = "Exit Queue Zone" if ry >= gh - 5 else ("Central Corridor Choke" if 0.3 * gw <= rx <= 0.7 * gw else "Concourse Side Lane")
            bottlenecks.append(
                {
                    "Hotspot": f"B{len(bottlenecks) + 1}",
                    "Location": loc,
                    "Grid (X, Y)": f"({rx}, {ry})",
                    "Pred. Density (p/m²)": round(d_val, 2),
                    "Risk Level": "CRITICAL" if d_val >= 3.8 else ("HIGH RISK" if d_val >= 2.5 else "MODERATE"),
                }
            )
            if len(bottlenecks) >= 4:
                break

    # Evacuation curve over time (remaining people inside under Baseline vs Combined)
    t_steps = np.linspace(0.0, max(1.0, strategies[0]["Est. Evac Time (min)"] * 1.05), 25)
    cap_base = max(10.0, strategies[0]["Route Cap (pax/min)"])
    cap_comb = max(10.0, strategies[3]["Route Cap (pax/min)"])
    rem_base = np.maximum(0.0, n_pax - cap_base * t_steps)
    rem_comb = np.maximum(0.0, n_pax * (1.0 - 0.12 * (throttle_pct / 100.0)) - cap_comb * t_steps)

    return {
        "data_mode": "SIMULATED",
        "crowd_size": n_pax,
        "effective_area_m2": round(eff_area, 1),
        "usable_exits": usable_exits,
        "blocked_exits": int(blocked_exits),
        "entrances": int(entrances),
        "corridor_width_m": float(corridor_width_m),
        "restricted_pct": float(restricted_pct),
        "scenario": scenario,
        "strategies": strategies,
        "normal_heatmap": normal_hm,
        "emergency_heatmap": emerg_hm,
        "bottlenecks": bottlenecks,
        "curve_min": np.round(t_steps, 2).tolist(),
        "remaining_baseline": np.round(rem_base, 0).tolist(),
        "remaining_combined": np.round(rem_comb, 0).tolist(),
    }

