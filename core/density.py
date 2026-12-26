"""Perspective-aware crowd density estimation, zone occupancy, and KDE heatmaps."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from config.settings import get_los_info
from config.venues import VenuePreset, ZoneDef
from core.detector import TrackedPerson


@dataclass
class ZoneDensity:
    zone_id: str
    zone_name: str
    count: int
    effective_count: float
    area_m2: float
    density_ppm2: float
    occupancy_ratio: float
    los_grade: str
    los_label: str
    los_color: str
    is_exit: bool
    is_entry: bool


class DensityAnalyzer:
    """Computes smooth Gaussian KDE density fields and zone-wise Fruin LOS metrics."""

    def __init__(self, grid_w: int = 120, grid_h: int = 68, sigma: float = 4.2):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.sigma = sigma

    def compute_heatmap_grid(
        self,
        people: list[TrackedPerson],
        frame_w: int,
        frame_h: int,
    ) -> np.ndarray:
        """Return normalized float32 density grid (grid_h, grid_w) in range [0, 1]."""
        grid = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        if not people or frame_w <= 0 or frame_h <= 0:
            return grid

        sx = self.grid_w / float(frame_w)
        sy = self.grid_h / float(frame_h)
        for p in people:
            gx = int(np.clip(p.foot_xy[0] * sx, 0, self.grid_w - 1))
            gy = int(np.clip(p.foot_xy[1] * sy, 0, self.grid_h - 1))
            grid[gy, gx] += 1.0

        ksize = max(3, int(self.sigma * 4) | 1)
        blurred = cv2.GaussianBlur(grid, (ksize, ksize), sigmaX=self.sigma, sigmaY=self.sigma)
        # Scale by an absolute safety reference so light crowds stay cool (green/blue)
        ref_peak = 0.085
        norm = np.clip(blurred / ref_peak, 0.0, 1.0)
        return norm.astype(np.float32)

    @staticmethod
    def _safety_lut_bgr() -> np.ndarray:
        """256-entry BGR LUT mapping density [0..1] -> Green -> Yellow -> Orange -> Red."""
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        stops = [
            (0, (129, 185, 16)),     # Green  (#10B981)
            (85, (36, 214, 250)),    # Yellow (#FACC15)
            (170, (22, 115, 249)),   # Orange (#F97316)
            (255, (68, 68, 239)),    # Red    (#EF4444)
        ]
        for i in range(len(stops) - 1):
            x0, c0 = stops[i]
            x1, c1 = stops[i + 1]
            for x in range(x0, x1 + 1):
                t = (x - x0) / max(1, x1 - x0)
                lut[x, 0] = [int(c0[k] * (1.0 - t) + c1[k] * t) for k in range(3)]
        return lut

    def render_heatmap_overlay(
        self,
        frame_bgr: np.ndarray,
        density_grid: np.ndarray,
        alpha: float = 0.42,
        colormap: int = cv2.COLORMAP_TURBO,
        style: str = "safety",
    ) -> np.ndarray:
        """Blend a smooth crowd-density heatmap onto frame_bgr ('safety' Green-Yellow-Orange-Red or 'turbo')."""
        h, w = frame_bgr.shape[:2]
        resized = cv2.resize(density_grid, (w, h), interpolation=cv2.INTER_LINEAR)
        heat_u8 = np.clip(resized * 255.0, 0, 255).astype(np.uint8)
        if style == "safety":
            if not hasattr(self, "_lut_cache"):
                self._lut_cache = self._safety_lut_bgr()
            colored = cv2.LUT(cv2.cvtColor(heat_u8, cv2.COLOR_GRAY2BGR), self._lut_cache)
        else:
            colored = cv2.applyColorMap(heat_u8, colormap)

        # Mask out near-zero density so underlying scene stays crisp
        weight_mask = np.clip((resized - 0.06) / 0.35, 0.0, 1.0)[..., None] * alpha
        blended = frame_bgr.astype(np.float32) * (1.0 - weight_mask) + colored.astype(np.float32) * weight_mask
        return np.clip(blended, 0, 255).astype(np.uint8)

    def detect_hotspots(
        self,
        density_grid: np.ndarray,
        zone_buckets: dict[str, list[TrackedPerson]],
        venue: VenuePreset,
        frame_w: int,
        frame_h: int,
        threshold: float = 0.45,
        max_hotspots: int = 5,
    ) -> list[dict]:
        """Identify ranked spatial congestion hotspots inside the crowd density grid."""
        if density_grid.size == 0 or float(density_grid.max()) < threshold:
            return []
        mask = (density_grid >= threshold).astype(np.uint8)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        hotspots: list[dict] = []
        gh, gw = density_grid.shape[:2]
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 4:
                continue
            comp_vals = density_grid[labels == i]
            peak = float(comp_vals.max())
            cx_g, cy_g = float(centroids[i][0]), float(centroids[i][1])
            nx = float(np.clip(cx_g / max(1, gw), 0.0, 0.9999))
            ny = float(np.clip(cy_g / max(1, gh), 0.0, 0.9999))
            matched_zone = next((z for z in venue.zones if z.contains_norm(nx, ny)), venue.zones[0] if venue.zones else None)
            zid = matched_zone.zone_id if matched_zone else "-"
            zname = matched_zone.name if matched_zone else "Unknown"
            est_people = len(zone_buckets.get(zid, []))
            if peak >= 0.80:
                sev, col_hex, bgr = "CRITICAL", "#EF4444", (68, 68, 239)
            elif peak >= 0.62:
                sev, col_hex, bgr = "HIGH", "#F97316", (22, 115, 249)
            else:
                sev, col_hex, bgr = "ELEVATED", "#FACC15", (36, 214, 250)
            hotspots.append(
                {
                    "zone_id": zid,
                    "zone_name": zname,
                    "x_norm": round(nx, 3),
                    "y_norm": round(ny, 3),
                    "px_x": int(nx * frame_w),
                    "px_y": int(ny * frame_h),
                    "peak_heat": round(peak, 2),
                    "area_cells": area,
                    "est_people": est_people,
                    "severity": sev,
                    "color": col_hex,
                    "bgr": bgr,
                }
            )
        hotspots.sort(key=lambda h: (-h["peak_heat"], -h["area_cells"]))
        return hotspots[:max_hotspots]

    def assign_zones(
        self,
        people: list[TrackedPerson],
        venue: VenuePreset,
        frame_w: int,
        frame_h: int,
    ) -> tuple[dict[str, list[TrackedPerson]], dict[str, ZoneDensity]]:
        """Bucket tracked people into venue zones and compute perspective-adjusted density."""
        buckets: dict[str, list[TrackedPerson]] = {z.zone_id: [] for z in venue.zones}
        for p in people:
            nx = float(np.clip(p.foot_xy[0] / max(1, frame_w), 0.0, 0.9999))
            ny = float(np.clip(p.foot_xy[1] / max(1, frame_h), 0.0, 0.9999))
            assigned = False
            for z in venue.zones:
                if z.contains_norm(nx, ny):
                    buckets[z.zone_id].append(p)
                    assigned = True
                    break
            if not assigned and venue.zones:
                buckets[venue.zones[-1].zone_id].append(p)

        metrics: dict[str, ZoneDensity] = {}
        for z in venue.zones:
            members = buckets[z.zone_id]
            raw_count = len(members)
            eff_count = raw_count * z.perspective_factor
            # Scale slightly for camera-view calibration so 20-50 tracked heads map cleanly onto LOS A-F
            density_ppm2 = eff_count / max(1.0, z.area_m2 / 2.2)
            occupancy = raw_count / max(1, z.safe_capacity)
            grade, label, color = get_los_info(density_ppm2)
            metrics[z.zone_id] = ZoneDensity(
                zone_id=z.zone_id,
                zone_name=z.name,
                count=raw_count,
                effective_count=eff_count,
                area_m2=z.area_m2,
                density_ppm2=round(density_ppm2, 2),
                occupancy_ratio=round(occupancy, 2),
                los_grade=grade,
                los_label=label,
                los_color=color,
                is_exit=z.is_exit,
                is_entry=z.is_entry,
            )
        return buckets, metrics


def draw_zone_overlays(
    frame_bgr: np.ndarray,
    venue: VenuePreset,
    zone_risks: dict[str, float],
    zone_counts: dict[str, int],
    zone_densities: dict[str, float],
    zone_labels: dict[str, str],
) -> np.ndarray:
    """Draw translucent zone borders and compact tactical badges onto the video frame."""
    h, w = frame_bgr.shape[:2]
    out = frame_bgr.copy()
    label_bgr = {
        "CRITICAL": (68, 68, 239),   # Red
        "WARNING": (22, 115, 249),   # Orange
        "WATCH": (11, 158, 245),     # Amber
        "SAFE": (129, 185, 16),      # Emerald
    }
    for z in venue.zones:
        x1, y1, x2, y2 = z.to_pixel_rect(w, h)
        risk = zone_risks.get(z.zone_id, 0.0)
        lbl = zone_labels.get(z.zone_id)
        if not lbl:
            lbl = "CRITICAL" if risk >= 80 else ("WARNING" if risk >= 60 else ("WATCH" if risk >= 35 else "SAFE"))
        bgr = label_bgr.get(lbl, (129, 185, 16))

        cv2.rectangle(out, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), bgr, 2 if lbl in {"SAFE", "WATCH"} else 3)

        # Compact HUD pill at top-left of zone
        badge_w = min(220, (x2 - x1) - 10)
        cv2.rectangle(out, (x1 + 6, y1 + 6), (x1 + 6 + badge_w, y1 + 48), (10, 14, 24), -1)
        cv2.rectangle(out, (x1 + 6, y1 + 6), (x1 + 6 + badge_w, y1 + 48), bgr, 1)

        title = f"{z.zone_id}: {z.name[:16]}"
        stats = f"{zone_counts.get(z.zone_id, 0)} pax | {zone_densities.get(z.zone_id, 0.0):.1f}/m2 | R:{risk:.0f}"
        cv2.putText(out, title, (x1 + 12, y1 + 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 242, 250), 1, cv2.LINE_AA)
        cv2.putText(out, stats, (x1 + 12, y1 + 41), cv2.FONT_HERSHEY_SIMPLEX, 0.40, bgr, 1, cv2.LINE_AA)

        # Live risk status pill at top-right of EVERY active zone
        tag_w = max(56, len(lbl) * 9 + 14)
        tx1 = max(x1 + badge_w + 10, x2 - tag_w - 6)
        if tx1 + tag_w <= x2 - 2:
            cv2.rectangle(out, (tx1, y1 + 6), (tx1 + tag_w, y1 + 28), (10, 14, 24), -1)
            cv2.rectangle(out, (tx1, y1 + 6), (tx1 + tag_w, y1 + 28), bgr, 1)
            cv2.putText(out, lbl, (tx1 + 7, y1 + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.39, bgr, 1, cv2.LINE_AA)
    return out


def draw_hotspot_markers(frame_bgr: np.ndarray, hotspots: list[dict]) -> np.ndarray:
    """Draw ranked congestion hotspot reticles onto frame_bgr."""
    if not hotspots:
        return frame_bgr
    out = frame_bgr.copy()
    for i, hs in enumerate(hotspots, start=1):
        cx, cy = int(hs["px_x"]), int(hs["px_y"])
        col = hs.get("bgr", (68, 68, 239))
        cv2.circle(out, (cx, cy), 18, col, 2, cv2.LINE_AA)
        cv2.circle(out, (cx, cy), 6, col, -1, cv2.LINE_AA)
        cv2.line(out, (cx - 24, cy), (cx - 10, cy), col, 1, cv2.LINE_AA)
        cv2.line(out, (cx + 10, cy), (cx + 24, cy), col, 1, cv2.LINE_AA)
        tag = f"HS#{i} {hs['zone_id']} {hs['severity']}"
        cv2.rectangle(out, (cx + 12, max(4, cy - 22)), (cx + 12 + len(tag) * 7 + 8, max(20, cy - 4)), (10, 14, 24), -1)
        cv2.putText(out, tag, (cx + 16, max(16, cy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
    return out
