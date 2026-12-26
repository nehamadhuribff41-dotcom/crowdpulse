"""Fast in-memory Crowd + Heatmap Simulation Video generator for the AI Chat Assistant.

Works identically both locally (H.264 MP4 via PyAV when installed) and on Cloud Run
(pure cv2 + Pillow animated WebP / interactive HTML5 Canvas video player with Play/Pause,
scrubber, speed toggle, and live telemetry HUD — zero extra native binaries required).
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from config.venues import VenuePreset
from core.density import DensityAnalyzer, draw_hotspot_markers, draw_zone_overlays
from core.detector import TrackedPerson
from core.movement import MovementAnalyzer
from core.risk_engine import RiskEngine
from core.routing import SmartCrowdRouter
from core.simulation import CrowdSimulator, SimulationParams

SCENARIO_LABELS: dict[str, str] = {
    "festival_surge": "Festival Stage Surge",
    "railway_rush": "Railway Footbridge Rush",
    "counterflow_clash": "Counter-Flow Clash",
    "stadium_evac": "Stadium Exit Evacuation",
    "normal_flow": "Normal Balanced Flow",
}


@dataclass
class SimVideoResult:
    scenario: str
    scenario_label: str
    n_agents: int
    panic_mode: bool
    closed_zones: tuple[str, ...]
    frames_count: int
    duration_sec: float
    fps: float
    width: int
    height: int
    peak_count: int
    peak_risk: float
    min_safety_score: float
    peak_zone_id: str
    peak_zone_name: str
    best_exit_name: str
    best_exit_path: str
    backup_exit_name: str
    walk_time_label: str
    summary_markdown: str
    timeline_stats: list[dict[str, Any]] = field(default_factory=list)
    mp4_bytes: Optional[bytes] = None
    webp_bytes: Optional[bytes] = None
    jpeg_frames_b64: list[str] = field(default_factory=list)


def _agents_to_people(agents: list[dict[str, Any]]) -> list[TrackedPerson]:
    people: list[TrackedPerson] = []
    for ag in agents:
        x = float(ag["x"])
        y = float(ag["y"])
        vx = float(ag.get("vx", 0.0))
        vy = float(ag.get("vy", 0.0))
        spd = float(np.hypot(vx, vy))
        hdg = float(np.arctan2(vy, vx)) if spd > 1e-3 else 0.0
        tid = int(ag.get("id", len(people) + 1))
        people.append(
            TrackedPerson(
                track_id=tid,
                bbox=(int(x - 6), int(y - 10), int(x + 6), int(y + 6)),
                confidence=0.99,
                foot_xy=(x, y),
                center_xy=(x, y),
                vx=vx,
                vy=vy,
                speed_mps=spd,
                heading_rad=hdg,
            )
        )
    return people


def _draw_exit_arrow(
    frame_bgr: np.ndarray,
    venue: VenuePreset,
    path: list[str],
    color_bgr: tuple[int, int, int] = (255, 229, 0),
    thickness: int = 3,
) -> np.ndarray:
    if len(path) < 2:
        return frame_bgr
    zmap = venue.zone_map()
    h, w = frame_bgr.shape[:2]
    for a, b in zip(path[:-1], path[1:]):
        za, zb = zmap.get(a), zmap.get(b)
        if not za or not zb:
            continue
        ax, ay = za.center_norm()
        bx, by = zb.center_norm()
        p1 = (int(ax * w), int(ay * h))
        p2 = (int(bx * w), int(by * h))
        cv2.arrowedLine(frame_bgr, p1, p2, color_bgr, thickness, cv2.LINE_AA, tipLength=0.18)
    return frame_bgr


def _draw_sim_hud(
    frame_bgr: np.ndarray,
    label: str,
    sim_t: float,
    total_count: int,
    safety_score: float,
    peak_zid: str,
    peak_risk: float,
    best_exit_name: str,
) -> np.ndarray:
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    bar_h = 34
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (10, 15, 28), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)
    cv2.putText(
        out,
        f"SIM HEATMAP | {label} | T+{sim_t:.1f}s",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 229, 0),
        1,
        cv2.LINE_AA,
    )
    sc_col = (129, 185, 16) if safety_score >= 70 else ((20, 158, 245) if safety_score >= 45 else (68, 68, 239))
    cv2.putText(
        out,
        f"Crowd {total_count} | Safety {safety_score:.0f}/100 | Peak {peak_zid} ({peak_risk:.0f})",
        (w - 315, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        sc_col,
        1,
        cv2.LINE_AA,
    )
    # Bottom exit strip
    bot = out.copy()
    cv2.rectangle(bot, (0, h - 26), (w, h), (10, 15, 28), -1)
    cv2.addWeighted(bot, 0.76, out, 0.24, 0, out)
    cv2.putText(
        out,
        f"BEST SAFE EXIT: {best_exit_name}   (Green = Open Space  |  Yellow = Busy  |  Orange = Crowded  |  Red = Danger)",
        (10, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (226, 232, 240),
        1,
        cv2.LINE_AA,
    )
    return out


def _encode_mp4_bytes(rgb_frames: list[np.ndarray], fps: float) -> Optional[bytes]:
    """Encode browser-playable H.264 MP4 in memory if PyAV is installed."""
    try:
        import av  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        buf = io.BytesIO()
        container = av.open(buf, mode="w", format="mp4")
        stream = container.add_stream("libx264", rate=int(round(fps)))
        h, w = rgb_frames[0].shape[:2]
        # H.264 requires even dimensions
        ew, eh = w - (w % 2), h - (h % 2)
        stream.width = ew
        stream.height = eh
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "28", "preset": "ultrafast", "movflags": "+faststart"}
        for fr in rgb_frames:
            if fr.shape[1] != ew or fr.shape[0] != eh:
                fr = cv2.resize(fr, (ew, eh))
            vf = av.VideoFrame.from_ndarray(fr, format="rgb24")
            for pkt in stream.encode(vf):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
        return buf.getvalue()
    except Exception:
        return None


def _encode_webp_bytes(rgb_frames: list[np.ndarray], fps: float) -> Optional[bytes]:
    """Encode compact animated WebP via Pillow (available both locally & on Cloud Run)."""
    try:
        imgs = [Image.fromarray(fr) for fr in rgb_frames]
        buf = io.BytesIO()
        imgs[0].save(
            buf,
            format="WEBP",
            save_all=True,
            append_images=imgs[1:],
            duration=max(40, int(round(1000.0 / max(1.0, fps)))),
            loop=0,
            quality=68,
            method=2,
        )
        return buf.getvalue()
    except Exception:
        return None


def generate_heatmap_simulation_video(
    venue: VenuePreset,
    scenario: str = "festival_surge",
    n_agents: int = 145,
    panic_mode: bool = False,
    closed_zones: Optional[set[str]] = None,
    sim_steps: int = 56,
    frame_stride: int = 2,
    fps: float = 7.0,
    width: int = 720,
    height: int = 406,
    seed: int = 42,
    include_b64_frames: bool = True,
) -> SimVideoResult:
    """Run a real CrowdSimulator + KDE Heatmap + Risk + Best-Exit video simulation in memory."""
    scen_key = scenario if scenario in SCENARIO_LABELS else "festival_surge"
    closed_set = {z for z in (closed_zones or set()) if z in venue.zone_map()}
    agents_clamped = max(40, min(240, int(n_agents)))

    sim = CrowdSimulator(
        venue=venue,
        params=SimulationParams(
            scenario=scen_key,
            n_agents=agents_clamped,
            panic_mode=bool(panic_mode),
            bottleneck_severity=0.72,
            closed_exit_ids=tuple(sorted(closed_set)),
            seed=seed,
        ),
        width=width,
        height=height,
    )
    density = DensityAnalyzer()
    movement = MovementAnalyzer()
    risk_eng = RiskEngine()
    router = SmartCrowdRouter(venue)
    zone_rects_norm = {z.zone_id: (z.x1, z.y1, z.x2, z.y2) for z in venue.zones}

    rgb_frames: list[np.ndarray] = []
    b64_frames: list[str] = []
    timeline_stats: list[dict[str, Any]] = []

    peak_count = 0
    peak_risk = 0.0
    min_safety = 100.0
    peak_zone_id = venue.zones[0].zone_id if venue.zones else "Z1"
    peak_zone_name = venue.zones[0].name if venue.zones else "Zone 1"
    last_best_exit = "Open Gate"
    last_best_path = ""
    last_backup_exit = "-"
    last_walk_lbl = "-"

    for step_i in range(max(12, int(sim_steps))):
        frame_bgr, agents = sim.step(dt=0.35)
        if step_i % max(1, int(frame_stride)) != 0 and step_i != sim_steps - 1:
            continue

        people = _agents_to_people(agents)
        grid = density.compute_heatmap_grid(people, width, height)
        buckets, zd = density.assign_zones(people, venue, width, height)
        hotspots = density.detect_hotspots(grid, buckets, venue, width, height)
        zm = movement.analyze_zones(frame_bgr, buckets, zd, zone_rects_norm, sim.time_sec)
        reports = {zid: risk_eng.assess_zone(zd[zid], zm[zid], timestamp=sim.time_sec) for zid in zd}
        summary = risk_eng.venue_summary(reports)

        cur_peak_rep = max(reports.values(), key=lambda r: r.risk_score)
        cur_risk = float(summary["overall_risk"])
        cur_safety = max(0.0, min(100.0, 100.0 - cur_risk))
        cur_count = int(summary["total_count"])

        alt_routes = router.find_alternative_routes(
            cur_peak_rep.zone_id, reports, closed_zones=closed_set, k=2
        )
        best_r = alt_routes[0] if alt_routes else None
        bkp_r = alt_routes[1] if len(alt_routes) >= 2 else None
        best_exit_name = best_r["target_exit_name"] if best_r else "Check nearest exit"
        best_path_ids = best_r["path"] if best_r else []
        bkp_path_ids = bkp_r["path"] if bkp_r else []

        if cur_count >= peak_count:
            peak_count = cur_count
        if cur_peak_rep.risk_score >= peak_risk:
            peak_risk = float(cur_peak_rep.risk_score)
            peak_zone_id = cur_peak_rep.zone_id
            peak_zone_name = cur_peak_rep.zone_name
        if cur_safety <= min_safety:
            min_safety = cur_safety
        last_best_exit = best_exit_name
        last_best_path = " → ".join(best_path_ids) if best_path_ids else "-"
        last_backup_exit = bkp_r["target_exit_name"] if bkp_r else "-"
        last_walk_lbl = best_r["walk_time_label"] if best_r else "-"

        # Compose crisp heatmap overlay + people dots + zones + hotspots + safe exit route arrow
        out = density.render_heatmap_overlay(frame_bgr, grid, alpha=0.52, style="safety")
        for p in people:
            px, py = int(p.foot_xy[0]), int(p.foot_xy[1])
            dot_col = (68, 68, 239) if p.speed_mps >= 2.2 else ((255, 229, 0) if p.speed_mps >= 1.2 else (255, 255, 255))
            cv2.circle(out, (px, py), 3, dot_col, -1, cv2.LINE_AA)

        out = draw_zone_overlays(
            out,
            venue,
            zone_risks={k: v.risk_score for k, v in reports.items()},
            zone_counts={k: v.count for k, v in reports.items()},
            zone_densities={k: v.density_ppm2 for k, v in reports.items()},
            zone_labels={k: v.risk_level for k, v in reports.items()},
        )
        if hotspots:
            out = draw_hotspot_markers(out, hotspots[:2])
        if bkp_path_ids:
            out = _draw_exit_arrow(out, venue, bkp_path_ids, color_bgr=(11, 158, 245), thickness=2)
        if best_path_ids:
            out = _draw_exit_arrow(out, venue, best_path_ids, color_bgr=(255, 229, 0), thickness=4)

        out = _draw_sim_hud(
            out,
            label=SCENARIO_LABELS[scen_key] + (" [PANIC]" if panic_mode else ""),
            sim_t=sim.time_sec,
            total_count=cur_count,
            safety_score=cur_safety,
            peak_zid=cur_peak_rep.zone_id,
            peak_risk=cur_peak_rep.risk_score,
            best_exit_name=best_exit_name,
        )

        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        rgb_frames.append(rgb)
        if include_b64_frames:
            ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok:
                b64_frames.append(base64.b64encode(enc.tobytes()).decode("ascii"))
        timeline_stats.append(
            {
                "t": round(sim.time_sec, 1),
                "crowd": cur_count,
                "safety": round(cur_safety, 0),
                "peak_zone": cur_peak_rep.zone_id,
                "peak_risk": round(cur_peak_rep.risk_score, 0),
                "exit": best_exit_name,
            }
        )

    mp4_bytes = _encode_mp4_bytes(rgb_frames, fps=fps)
    webp_bytes = _encode_webp_bytes(rgb_frames, fps=fps) if mp4_bytes is None else None
    duration = round(len(rgb_frames) / max(1.0, fps), 1)
    scen_label = SCENARIO_LABELS[scen_key]
    closed_note = f" (closed: `{', '.join(sorted(closed_set))}`)" if closed_set else ""
    panic_note = " with **panic rush enabled**" if panic_mode else ""

    summary_md = (
        f"**[SIMULATED / DEMO MODE]** Here's the live heatmap simulation video for **{scen_label}** "
        f"({agents_clamped} people{panic_note}{closed_note}):\n\n"
        f"- **Most Crowded Zone:** **{peak_zone_name} ({peak_zone_id})** — peaked at **{peak_risk:.0f}/100** risk\n"
        f"- **Lowest Safety Score:** **{min_safety:.0f}/100** | Peak People: **{peak_count}**\n"
        f"- **Best Safe Exit:** **{last_best_exit}** (`{last_best_path}`) · **{last_walk_lbl} walk**\n"
        f"- **Backup Exit:** **{last_backup_exit}**"
    )

    return SimVideoResult(
        scenario=scen_key,
        scenario_label=scen_label,
        n_agents=agents_clamped,
        panic_mode=bool(panic_mode),
        closed_zones=tuple(sorted(closed_set)),
        frames_count=len(rgb_frames),
        duration_sec=duration,
        fps=fps,
        width=width,
        height=height,
        peak_count=peak_count,
        peak_risk=round(peak_risk, 1),
        min_safety_score=round(min_safety, 1),
        peak_zone_id=peak_zone_id,
        peak_zone_name=peak_zone_name,
        best_exit_name=last_best_exit,
        best_exit_path=last_best_path,
        backup_exit_name=last_backup_exit,
        walk_time_label=last_walk_lbl,
        summary_markdown=summary_md,
        timeline_stats=timeline_stats,
        mp4_bytes=mp4_bytes,
        webp_bytes=webp_bytes,
        jpeg_frames_b64=b64_frames,
    )


def build_heatmap_player_html(sim_res: SimVideoResult, player_id: str = "cp_sim") -> str:
    """Self-contained HTML5 player with Play/Pause, Scrubber, Speed toggle, & Live HUD (works everywhere!)."""
    import json

    frames_json = json.dumps(sim_res.jpeg_frames_b64)
    stats_json = json.dumps(sim_res.timeline_stats)
    interval_ms = max(60, int(round(1000.0 / max(1.0, sim_res.fps))))
    n_fr = len(sim_res.jpeg_frames_b64)
    safe_id = "".join(c for c in player_id if c.isalnum() or c == "_") or "cp_sim"

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<style>
  body {{ margin:0; padding:0; background:transparent; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; color:#E2E8F0; }}
  .wrap {{ background:#0B1221; border:1px solid #1E293B; border-radius:12px; overflow:hidden; }}
  .stage {{ position:relative; width:100%; background:#070B14; }}
  .stage img {{ width:100%; display:block; border-bottom:1px solid #1E293B; }}
  .controls {{ display:flex; align-items:center; gap:8px; padding:8px 12px; background:#0F172A; }}
  button {{ background:#00E5FF; color:#070B14; border:none; border-radius:6px; padding:5px 12px; font-weight:800; font-size:12px; cursor:pointer; }}
  button.sec {{ background:#1E293B; color:#E2E8F0; font-weight:600; }}
  input[type=range] {{ flex:1; accent-color:#00E5FF; cursor:pointer; }}
  .stat {{ font-size:11px; color:#94A3B8; white-space:nowrap; font-family:ui-monospace,monospace; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="stage">
    <img id="{safe_id}_img" src="data:image/jpeg;base64,{sim_res.jpeg_frames_b64[0] if n_fr else ''}" />
  </div>
  <div class="controls">
    <button id="{safe_id}_play">⏸ Pause</button>
    <input id="{safe_id}_scrub" type="range" min="0" max="{max(0, n_fr - 1)}" value="0" />
    <button id="{safe_id}_spd" class="sec">1×</button>
    <span id="{safe_id}_meta" class="stat">T+0.0s · 0/{n_fr}</span>
  </div>
</div>
<script>
(function() {{
  const frames = {frames_json};
  const stats = {stats_json};
  const baseMs = {interval_ms};
  let idx = 0, playing = true, speed = 1, timer = null;
  const img = document.getElementById("{safe_id}_img");
  const playBtn = document.getElementById("{safe_id}_play");
  const scrub = document.getElementById("{safe_id}_scrub");
  const spdBtn = document.getElementById("{safe_id}_spd");
  const meta = document.getElementById("{safe_id}_meta");

  function show(i) {{
    if (!frames.length) return;
    idx = Math.max(0, Math.min(frames.length - 1, i));
    img.src = "data:image/jpeg;base64," + frames[idx];
    scrub.value = idx;
    const s = stats[idx] || {{}};
    meta.textContent = "T+" + (s.t ?? 0) + "s · Safety " + (s.safety ?? "-") + " · Peak " + (s.peak_zone ?? "-");
  }}
  function schedule() {{
    if (timer) clearInterval(timer);
    if (!playing) return;
    timer = setInterval(() => show((idx + 1) % frames.length), Math.max(40, baseMs / speed));
  }}
  playBtn.onclick = () => {{
    playing = !playing;
    playBtn.textContent = playing ? "⏸ Pause" : "▶ Play";
    schedule();
  }};
  scrub.oninput = () => show(parseInt(scrub.value, 10) || 0);
  spdBtn.onclick = () => {{
    speed = speed === 1 ? 2 : (speed === 2 ? 0.5 : 1);
    spdBtn.textContent = speed + "×";
    schedule();
  }};
  show(0);
  schedule();
}})();
</script>
</body>
</html>"""
