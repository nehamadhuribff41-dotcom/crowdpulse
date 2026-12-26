"""Grounded Conversational AI Emergency Assistant for CrowdPulse.

Answers operational questions strictly from live CrowdPulse telemetry, SQLite
records, predictive forecasts, evacuation routing, and camera health events.
Also parses natural-language heatmap simulation video requests so coordinators
can say "run a surge heatmap simulation with 200 people and Z3 blocked" right
inside the chatbox.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Optional

import pandas as pd

from core.predictive_analytics import PredictiveAnalyticsReport


@dataclass
class AssistantReply:
    question: str
    answer_markdown: str
    data_provenance: str  # "LIVE DATA" | "SIMULATED / DEMO MODE" | "OFFLINE"
    sources_used: list[str]
    severity: str = "INFO"  # "INFO" | "WARNING" | "CRITICAL"
    sim_video_request: Optional[dict[str, Any]] = None


def compute_safety_score(overall_risk: float) -> tuple[float, str, str]:
    """Convert risk (0-100) into dynamic Crowd Safety Score (0-100; 100=Safe, 0=Critical).

    Bands:
      - 80..100 : Green  (Safe)
      - 60..79  : Yellow (Moderate)
      - 35..59  : Orange (High Risk)
      - 0..34   : Red    (Critical)
    """
    score = round(max(0.0, min(100.0, 100.0 - float(overall_risk))), 1)
    if score >= 80.0:
        return score, "Safe", "#10B981"
    if score >= 60.0:
        return score, "Moderate", "#FACC15"
    if score >= 35.0:
        return score, "High Risk", "#F97316"
    return score, "Critical", "#EF4444"


def parse_simulation_request(
    question: str,
    available_zones: Optional[set[str]] = None,
    default_closed: Optional[set[str]] = None,
) -> Optional[dict[str, Any]]:
    """Detect natural-language simulation/heatmap video commands and extract parameters."""
    q = question.strip().lower()
    sim_triggers = (
        "simulat", "heatmap video", "heat map video", "play video", "demo video",
        "show heatmap", "show heat map", "run video", "run a surge", "run evacuation",
        "run counter", "run railway", "run panic", "run normal", "run blocked",
        "visualiz", "play surge", "play evac",
    )
    if not any(t in q for t in sim_triggers):
        return None

    # Scenario detection
    if any(k in q for k in ("evac", "emergency exit", "clear venue", "stadium")):
        scenario = "stadium_evac"
    elif any(k in q for k in ("counter", "clash", "opposing", "two-way", "two way")):
        scenario = "counterflow_clash"
    elif any(k in q for k in ("railway", "train", "station", "footbridge", "bridge", "platform")):
        scenario = "railway_rush"
    elif any(k in q for k in ("normal", "calm", "balanced", "low crowd", "safe flow")):
        scenario = "normal_flow"
    else:
        scenario = "festival_surge"

    panic_mode = any(k in q for k in ("panic", "stampede", "sprint", "rush", "chaos"))

    # Crowd size extraction (e.g., "200 people", "180 pax", "with 120")
    n_agents = 150
    m_cnt = re.search(r"\b(\d{2,4})\s*(?:people|persons|pax|agents|crowd)?\b", q)
    if m_cnt:
        cand = int(m_cnt.group(1))
        if 40 <= cand <= 1000:
            n_agents = min(240, max(40, cand))

    # Blocked/closed zones mentioned in prompt (e.g., "Z3 blocked", "close Z6")
    closed = set(default_closed or set())
    if any(k in q for k in ("block", "close", "shut", "unavailable")):
        for zid in re.findall(r"\bz\s*(\d{1,2})\b", q):
            z_tok = f"Z{zid}"
            if available_zones is None or z_tok in available_zones:
                closed.add(z_tok)
        # If user asks for "blocked exit simulation" without naming a zone, close Z3 if present
        if not closed and available_zones and "Z3" in available_zones:
            closed.add("Z3")

    return {
        "scenario": scenario,
        "n_agents": n_agents,
        "panic_mode": panic_mode,
        "closed_zones": sorted(closed),
    }


def _plain_crowd(density_ppm2: float) -> str:
    if density_ppm2 >= 3.5:
        return "Very Packed"
    if density_ppm2 >= 2.0:
        return "Packed"
    if density_ppm2 >= 1.2:
        return "Busy"
    if density_ppm2 >= 0.6:
        return "Light Crowd"
    return "Open Space"


class AIEmergencyAssistant:
    """Conversational zero-hallucination chat engine backed by live telemetry & heatmap video sim."""

    def answer(
        self,
        question: str,
        zone_reports: dict[str, Any],
        pred_report: Optional[PredictiveAnalyticsReport] = None,
        exit_statuses: Optional[list[dict[str, Any]]] = None,
        evac_plan: Optional[list[dict[str, Any]]] = None,
        locations_df: Optional[pd.DataFrame] = None,
        active_incidents_df: Optional[pd.DataFrame] = None,
        camera_health_df: Optional[pd.DataFrame] = None,
        overall_risk: float = 0.0,
        data_mode: str = "DEMO_MODE",
        closed_zones: Optional[set[str]] = None,
    ) -> AssistantReply:
        q_raw = question.strip()
        q = q_raw.lower()
        prov = "LIVE DATA" if data_mode == "LIVE_DATA" else ("OFFLINE" if data_mode == "OFFLINE" else "SIMULATED / DEMO MODE")
        prov_badge = f"**[{prov}]**"
        closed = closed_zones or set()

        z_vals = list(zone_reports.values()) if zone_reports else []
        z_ids = set(zone_reports.keys()) if zone_reports else set()
        safety_score, safety_lbl, _ = compute_safety_score(overall_risk)
        sources: list[str] = ["zone_reports"]

        # 0. Check for Heatmap Simulation Video request FIRST
        sim_req = parse_simulation_request(q_raw, available_zones=z_ids or None, default_closed=closed)
        if sim_req is not None:
            sources.append("crowd_simulator_heatmap")
            return AssistantReply(
                question=q_raw,
                answer_markdown=(
                    f"{prov_badge} Running your **{sim_req['scenario'].replace('_', ' ').title()}** heatmap simulation video "
                    f"({sim_req['n_agents']} people{' · panic mode' if sim_req['panic_mode'] else ''}"
                    f"{' · blocked: ' + ', '.join(sim_req['closed_zones']) if sim_req['closed_zones'] else ''})..."
                ),
                data_provenance=prov,
                sources_used=sources,
                severity="INFO",
                sim_video_request=sim_req,
            )

        # Pre-compute stats strictly from real inputs
        highest_z = max(z_vals, key=lambda r: r.density_ppm2) if z_vals else None
        highest_risk_z = max(z_vals, key=lambda r: r.risk_score) if z_vals else None
        total_zone_crowd = int(sum(r.count for r in z_vals)) if z_vals else 0

        gate_in = gate_out = gate_cap = 0
        if locations_df is not None and not locations_df.empty:
            sources.append("locations_capacity")
            gate_in = int(locations_df["total_in"].sum()) if "total_in" in locations_df.columns else 0
            gate_out = int(locations_df["total_out"].sum()) if "total_out" in locations_df.columns else 0
            gate_cap = int(locations_df["max_capacity"].sum()) if "max_capacity" in locations_df.columns else 0

        open_exits = [e for e in (exit_statuses or []) if e.get("status") not in {"BLOCKED", "CLOSED"}]
        best_exit = min(open_exits, key=lambda e: (e.get("density_ppm2", 999.0), e.get("risk_score", 999.0))) if open_exits else None

        active_em_n = len(active_incidents_df) if (active_incidents_df is not None and not active_incidents_df.empty) else 0
        cam_off_n = 0
        if camera_health_df is not None and not camera_health_df.empty:
            cam_off_n = int(((camera_health_df["status"] == "OFFLINE") & (camera_health_df["resolved"] == 0)).sum())

        # Friendly greetings / help
        if q in {"hi", "hello", "hey", "help", "what can you do", "what can you do?"} or q.startswith(("hi ", "hello ", "hey ")):
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} Hi! I'm **CrowdPulse AI**. Ask me anything in plain language — for example:\n\n"
                    f"- **Live Status:** *\"How crowded is Z2?\"* or *\"How many people are inside?\"*\n"
                    f"- **Safer Exits:** *\"Which exit is safest right now?\"* or *\"What should we do?\"*\n"
                    f"- **Forecasts:** *\"What happens in 15 minutes?\"*\n"
                    f"- **Heatmap Simulation Videos:** *\"Run a surge heatmap video with 200 people\"* or *\"Simulate evacuation with Z3 blocked\"*"
                ),
                prov,
                sources,
            )

        # Specific single-zone question (e.g., "how is Z2?", "status of z4")
        m_zone = re.search(r"\bz\s*(\d{1,2})\b", q)
        if m_zone and not any(k in q for k in ("highest", "exit", "evac", "predict", "forecast", "incident")):
            ztok = f"Z{m_zone.group(1)}"
            rep = zone_reports.get(ztok)
            if rep is not None:
                route_row = next((p for p in (evac_plan or []) if p.get("zone_id") == ztok), None)
                exit_tip = (
                    f"\n- **Best Exit:** **{route_row.get('Best Exit', route_row.get('primary_exit', '-'))}** "
                    f"(`{route_row.get('Best Path', route_row.get('primary_route', '-'))}`) · {route_row.get('Walk Time', '')}"
                    if route_row
                    else ""
                )
                return AssistantReply(
                    q_raw,
                    (
                        f"{prov_badge} Here's the live snapshot for **{rep.zone_name} ({rep.zone_id})**:\n\n"
                        f"- **Status:** **{rep.risk_level}** (Risk **{rep.risk_score:.0f}/100**)\n"
                        f"- **Crowd:** **{rep.count} people** — **{_plain_crowd(rep.density_ppm2)}** ({rep.density_ppm2:.2f}/m²)\n"
                        f"- **Movement:** `{rep.behavior_tag.title()}` · Trend: **{'Rising' if rep.trend_per_min > 3 else ('Falling' if rep.trend_per_min < -3 else 'Steady')}**{exit_tip}"
                    ),
                    prov,
                    sources,
                    severity="CRITICAL" if rep.risk_score >= 80 else ("WARNING" if rep.risk_score >= 60 else "INFO"),
                )

        # Highest density / hotspot
        if any(k in q for k in ("highest", "crowded", "densest", "hotspot", "most crowded", "worst zone")):
            if highest_z is None:
                return AssistantReply(q_raw, f"{prov_badge} No active zone telemetry is loaded yet.", prov, sources)
            sev = "CRITICAL" if highest_z.density_ppm2 >= 3.5 else ("WARNING" if highest_z.density_ppm2 >= 2.0 else "INFO")
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} The most crowded spot right now is **{highest_z.zone_name} ({highest_z.zone_id})** — "
                    f"**{_plain_crowd(highest_z.density_ppm2)}** at **{highest_z.density_ppm2:.2f} people/m²** ({highest_z.count} people).\n\n"
                    f"- Zone risk: **{highest_z.risk_score:.0f}/100 ({highest_z.risk_level})** | Movement: `{highest_z.behavior_tag.title()}`\n"
                    f"- Venue safety score: **{safety_score:.0f}/100 ({safety_lbl})**\n"
                    f"- *Tip: Type* `run surge heatmap video` *to watch how this spreads and which exit stays safest.*"
                ),
                prov,
                sources,
                severity=sev,
            )

        # Occupancy / entries / exits
        if any(k in q for k in ("how many", "inside", "current crowd", "occupancy", "population", "entries", "exits")):
            net_gate = gate_in - gate_out
            util_txt = f" ({(total_zone_crowd / max(1, gate_cap)) * 100:.0f}% of {gate_cap} capacity)" if gate_cap > 0 else ""
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} **Current Occupancy:** **{total_zone_crowd} people**{util_txt} are inside monitored zones right now.\n\n"
                    f"- **Entries (IN):** {gate_in} | **Exits (OUT):** {gate_out} | **Net change:** {net_gate:+d}\n"
                    f"- **Overall Safety Score:** **{safety_score:.0f}/100 ({safety_lbl})**"
                ),
                prov,
                sources,
            )

        # Lowest congestion / safest exit
        if any(k in q for k in ("exit", "lowest congestion", "safest exit", "which gate", "best route", "shortest")):
            sources.append("routing_exit_statuses")
            if best_exit is None:
                return AssistantReply(
                    q_raw,
                    f"{prov_badge} **Warning:** No open emergency exits are currently available (closed: `{', '.join(sorted(closed)) or 'all'}`). Reopen at least one exit immediately.",
                    prov,
                    sources,
                    severity="CRITICAL",
                )
            alt_lines = "\n".join(
                f"- `{e['exit_id']}` **{e['exit_name']}**: **{e['status']}** — {e.get('crowding_label', _plain_crowd(e['density_ppm2']))} ({e['occupancy_pct']:.0f}% full)"
                for e in (exit_statuses or [])
            )
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} The exit with the **lowest congestion** right now is **{best_exit['exit_name']} ({best_exit['exit_id']})** "
                    f"— **{best_exit['status']}** ({best_exit['density_ppm2']:.2f}/m², {best_exit['occupancy_pct']:.0f}% full).\n\n"
                    f"**All Exits:**\n{alt_lines}"
                ),
                prov,
                sources,
            )

        # Approaching capacity
        if any(k in q for k in ("approaching capacity", "overcrowd", "near capacity", "warning zone", "threshold")):
            approaching = [r for r in z_vals if r.density_ppm2 >= 1.8 or r.risk_score >= 55.0]
            if not approaching:
                return AssistantReply(
                    q_raw,
                    f"{prov_badge} Good news — no zone is approaching overcrowding right now (Safety Score: **{safety_score:.0f}/100 — {safety_lbl}**).",
                    prov,
                    sources,
                )
            approaching.sort(key=lambda r: -r.risk_score)
            lines = "\n".join(
                f"- **{r.zone_name} ({r.zone_id})**: **{_plain_crowd(r.density_ppm2)}** ({r.count} people) · Risk **{r.risk_score:.0f}/100** ({r.risk_level})"
                for r in approaching
            )
            return AssistantReply(
                q_raw,
                f"{prov_badge} **{len(approaching)} zone(s)** need attention right now:\n\n{lines}",
                prov,
                sources,
                severity="WARNING" if max(r.risk_score for r in approaching) < 80 else "CRITICAL",
            )

        # Predictions / forecasts
        if any(k in q for k in ("predict", "forecast", "15 min", "30 min", "60 min", "5 min", "future", "next")):
            sources.append("predictive_analytics")
            if pred_report is None or not pred_report.horizons:
                return AssistantReply(q_raw, f"{prov_badge} No predictive forecast is available yet.", prov, sources)
            target_h = 15
            for cand in (5, 30, 60, 15):
                if f"{cand}" in q:
                    target_h = cand
                    break
            hp = next((h for h in pred_report.horizons if h.horizon_min == target_h), pred_report.horizons[0])
            all_lines = "\n".join(
                f"- **+{h.horizon_min} min ({h.target_time_label}):** ~{h.predicted_crowd:.0f} people · "
                f"**{h.predicted_level}** ({h.confidence_pct:.0f}% sure)"
                for h in pred_report.horizons
            )
            sev = "CRITICAL" if hp.predicted_risk >= 80 else ("WARNING" if hp.will_overcrowd else "INFO")
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} **Forecast (+{hp.horizon_min} min, {hp.target_time_label}):** "
                    f"expect around **{hp.predicted_crowd:.0f} people** (**{hp.predicted_level}**, {hp.confidence_pct:.0f}% sure).\n\n"
                    f"**All Upcoming Windows (current count: {pred_report.current_crowd}):**\n{all_lines}"
                ),
                prov,
                sources,
                severity=sev,
            )

        # Incidents / alerts / cameras
        if any(k in q for k in ("incident", "alert", "camera", "offline", "disconnect")):
            sources.extend(["emergency_incidents", "camera_health_events"])
            lines = [
                f"- **Active Emergency Incidents:** {active_em_n}",
                f"- **Offline Cameras:** {cam_off_n}",
            ]
            if active_incidents_df is not None and not active_incidents_df.empty:
                top_inc = active_incidents_df.head(3)
                lines.append("\n**Latest Active Incidents:**")
                for _, r in top_inc.iterrows():
                    lines.append(f"- `{str(r['incident_type']).replace('_', ' ')}` at **{r['zone_name']} ({r['zone_id']})** — **{r['severity']}**")
            sev = "CRITICAL" if (active_em_n > 0 or cam_off_n > 0) else "INFO"
            return AssistantReply(
                q_raw,
                f"{prov_badge} **Active Alerts & Camera Status:**\n\n" + "\n".join(lines),
                prov,
                sources,
                severity=sev,
            )

        # Evacuation strategy
        if any(k in q for k in ("evac", "strategy", "recommend", "action", "what should", "response")):
            sources.extend(["routing_evac_plan", "zone_reports"])
            focus = highest_risk_z or highest_z
            if evac_plan:
                top_plan = sorted(evac_plan, key=lambda r: -float(r.get("risk_score", 0.0)))[:3]
                plan_lines = "\n".join(
                    f"- **{p.get('zone_name', p.get('zone_id', ''))} ({p.get('zone_id', '')})**: "
                    f"Exit **{p.get('primary_exit', p.get('Best Exit', 'Open Gate'))}** via `{p.get('primary_route', p.get('Best Path', '-'))}` "
                    f"({p.get('Walk Time', '~' + str(p.get('est_evac_sec', '-')) + 's')}, Status: **{p.get('status', 'SAFE')}**)"
                    for p in top_plan
                )
            else:
                plan_lines = f"- Redirect crowd from **{focus.zone_id if focus else 'busy zone'}** toward **{best_exit['exit_id'] if best_exit else 'open bypass'}**."
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} **Recommended Evacuation & Response Strategy** "
                    f"(Safety Score: **{safety_score:.0f}/100 — {safety_lbl}**):\n\n"
                    f"1. **Throttle inflow** to highest-risk zone **{focus.zone_name if focus else 'N/A'}** "
                    f"({focus.risk_score:.0f}/100).\n"
                    f"2. **Deploy personnel** along alternate open exit **{best_exit['exit_name'] if best_exit else 'Nearest Open Gate'}**.\n"
                    f"3. **Check offline cameras ({cam_off_n})** before opening overflow lanes.\n\n"
                    f"**Best Exit Routes:**\n{plan_lines}\n\n"
                    f"*Tip: Ask* `run evacuation heatmap video` *to watch the live exit flow animation.*"
                ),
                prov,
                sources,
                severity="CRITICAL" if safety_score < 35 else ("WARNING" if safety_score < 60 else "INFO"),
            )

        # Clean summary fallback
        return AssistantReply(
            q_raw,
            (
                f"{prov_badge} **Live Crowd Summary**\n\n"
                f"- **Safety Score:** **{safety_score:.0f}/100 ({safety_lbl})**\n"
                f"- **People Inside:** **{total_zone_crowd}** (IN: {gate_in} / OUT: {gate_out})\n"
                f"- **Most Crowded Zone:** **{highest_z.zone_name} ({highest_z.zone_id})** — **{_plain_crowd(highest_z.density_ppm2)}**\n"
                f"- **Best Open Exit:** **{best_exit['exit_name']} ({best_exit['exit_id']})**\n"
                f"- **Active Alerts / Offline Cams:** **{active_em_n} / {cam_off_n}**\n\n"
                f"*Try asking:* `run festival surge heatmap video` *or* `simulate evacuation with Z3 blocked`."
            ),
            prov,
            sources,
            severity="WARNING" if active_em_n > 0 or safety_score < 60 else "INFO",
        )
