"""Grounded AI Emergency Assistant for CrowdPulse.

Answers operational questions strictly from live CrowdPulse telemetry, SQLite
records, predictive forecasts, evacuation routing, abandoned-object alerts,
and camera health events. Never hallucinates numbers and always labels data
provenance as [LIVE DATA], [SIMULATED / DEMO MODE], or [OFFLINE].
"""

from __future__ import annotations

from dataclasses import dataclass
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


def compute_safety_score(overall_risk: float) -> tuple[float, str, str]:
    """Convert risk (0-100) into dynamic Crowd Safety Score (0-100; 100=Safe, 0=Critical).

    Bands requested:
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


class AIEmergencyAssistant:
    """Zero-hallucination query engine backed directly by CrowdPulse live state & SQLite."""

    def answer(
        self,
        question: str,
        zone_reports: dict[str, Any],
        pred_report: Optional[PredictiveAnalyticsReport] = None,
        exit_statuses: Optional[list[dict[str, Any]]] = None,
        evac_plan: Optional[list[dict[str, Any]]] = None,
        locations_df: Optional[pd.DataFrame] = None,
        active_incidents_df: Optional[pd.DataFrame] = None,
        abandoned_df: Optional[pd.DataFrame] = None,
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
        safety_score, safety_lbl, _ = compute_safety_score(overall_risk)
        sources: list[str] = ["zone_reports"]

        # Pre-compute commonly needed stats strictly from real inputs
        highest_z = max(z_vals, key=lambda r: r.density_ppm2) if z_vals else None
        highest_risk_z = max(z_vals, key=lambda r: r.risk_score) if z_vals else None
        total_zone_crowd = int(sum(r.count for r in z_vals)) if z_vals else 0

        gate_in = gate_out = gate_cap = 0
        if locations_df is not None and not locations_df.empty:
            sources.append("locations_capacity")
            gate_in = int(locations_df["total_in"].sum()) if "total_in" in locations_df.columns else 0
            gate_out = int(locations_df["total_out"].sum()) if "total_out" in locations_df.columns else 0
            gate_cap = int(locations_df["max_capacity"].sum()) if "max_capacity" in locations_df.columns else 0

        open_exits = [e for e in (exit_statuses or []) if e.get("status") != "BLOCKED"]
        best_exit = min(open_exits, key=lambda e: e.get("density_ppm2", 999.0)) if open_exits else None

        active_em_n = len(active_incidents_df) if (active_incidents_df is not None and not active_incidents_df.empty) else 0
        pend_obj_n = 0
        if abandoned_df is not None and not abandoned_df.empty:
            pend_obj_n = int((abandoned_df["status"] == "PENDING_REVIEW").sum())
        cam_off_n = 0
        if camera_health_df is not None and not camera_health_df.empty:
            cam_off_n = int(((camera_health_df["status"] == "OFFLINE") & (camera_health_df["resolved"] == 0)).sum())

        # Route intent cleanly
        if any(k in q for k in ("highest", "crowded", "densest", "hotspot", "most crowded", "worst zone")):
            if highest_z is None:
                return AssistantReply(q_raw, f"{prov_badge} No active zone telemetry is loaded yet.", prov, sources)
            sev = "CRITICAL" if highest_z.density_ppm2 >= 3.5 else ("WARNING" if highest_z.density_ppm2 >= 2.0 else "INFO")
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} The highest crowd density is currently in **{highest_z.zone_name} ({highest_z.zone_id})** "
                    f"at **{highest_z.density_ppm2:.2f} people/m²** ({highest_z.count} people, LOS **{highest_z.los_grade} — {highest_z.los_label}**).\n\n"
                    f"- Zone risk score: **{highest_z.risk_score:.0f}/100 ({highest_z.risk_level})**\n"
                    f"- Detected behavior: `{highest_z.behavior_tag}` | Speed: **{highest_z.mean_speed_mps:.2f} m/s**\n"
                    f"- Overall venue safety score: **{safety_score:.0f}/100 ({safety_lbl})**"
                ),
                prov,
                sources,
                severity=sev,
            )

        if any(k in q for k in ("how many", "inside", "current crowd", "occupancy", "population", "entries", "exits")):
            net_gate = gate_in - gate_out
            util_txt = f" ({(total_zone_crowd / max(1, gate_cap)) * 100:.0f}% of {gate_cap} gate capacity)" if gate_cap > 0 else ""
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} Current occupancy across monitored zones is **{total_zone_crowd} people**{util_txt}.\n\n"
                    f"- **Gate Entry–Exit Ledger:** Total Entries (IN) = **{gate_in}**, Total Exits (OUT) = **{gate_out}**, "
                    f"Net Gate Delta = **{net_gate:+d}** (`Current Occupancy = Total Entries - Total Exits`).\n"
                    f"- **Dynamic Safety Score:** **{safety_score:.0f}/100 ({safety_lbl})**"
                ),
                prov,
                sources,
            )

        if any(k in q for k in ("exit", "lowest congestion", "safest exit", "which gate", "best route")):
            sources.append("routing_exit_statuses")
            if best_exit is None:
                return AssistantReply(
                    q_raw,
                    f"{prov_badge} **Warning:** No open emergency exits are currently available (blocked: `{', '.join(sorted(closed)) or 'all'}`). Unblock at least one exit immediately.",
                    prov,
                    sources,
                    severity="CRITICAL",
                )
            alt_lines = "\n".join(
                f"- `{e['exit_id']}` ({e['exit_name']}): **{e['status']}** — {e['density_ppm2']:.2f} p/m² ({e['occupancy_pct']:.0f}% cap)"
                for e in (exit_statuses or [])
            )
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} The exit with the **lowest congestion** is **{best_exit['exit_name']} ({best_exit['exit_id']})** "
                    f"at **{best_exit['density_ppm2']:.2f} p/m²** ({best_exit['occupancy_pct']:.0f}% capacity, status **{best_exit['status']}**).\n\n"
                    f"**All Exits:**\n{alt_lines}"
                ),
                prov,
                sources,
            )

        if any(k in q for k in ("approaching capacity", "overcrowd", "near capacity", "warning zone", "threshold")):
            approaching = [r for r in z_vals if r.density_ppm2 >= 1.8 or r.risk_score >= 55.0]
            if not approaching:
                return AssistantReply(
                    q_raw,
                    f"{prov_badge} No monitored zone is currently approaching critical capacity thresholds (Safety Score: **{safety_score:.0f}/100 — {safety_lbl}**).",
                    prov,
                    sources,
                )
            approaching.sort(key=lambda r: -r.risk_score)
            lines = "\n".join(
                f"- **{r.zone_name} ({r.zone_id})**: {r.density_ppm2:.2f} p/m² | {r.count} pax | Risk **{r.risk_score:.0f}/100** ({r.risk_level})"
                for r in approaching
            )
            return AssistantReply(
                q_raw,
                f"{prov_badge} **{len(approaching)} zone(s)** are approaching or exceeding safe capacity:\n\n{lines}",
                prov,
                sources,
                severity="WARNING" if max(r.risk_score for r in approaching) < 80 else "CRITICAL",
            )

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
                f"- **+{h.horizon_min} min ({h.target_time_label}):** {h.predicted_crowd:.0f} pax | {h.predicted_density_ppm2:.2f} p/m² | "
                f"Risk **{h.predicted_risk:.0f}/100 ({h.predicted_level})** | {h.confidence_pct:.0f}% conf. (`{h.basis}`)"
                for h in pred_report.horizons
            )
            sev = "CRITICAL" if hp.predicted_risk >= 80 else ("WARNING" if hp.will_overcrowd else "INFO")
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} **Forecast (+{hp.horizon_min} min, {hp.target_time_label}):** "
                    f"estimated **{hp.predicted_crowd:.0f} people**, peak density **{hp.predicted_density_ppm2:.2f} p/m²** "
                    f"(**{hp.predicted_level}**, confidence **{hp.confidence_pct:.0f}%**).\n\n"
                    f"**All Horizons (distinct from actual count of {pred_report.current_crowd}):**\n{all_lines}"
                ),
                prov,
                sources,
                severity=sev,
            )

        if any(k in q for k in ("incident", "alert", "unattended", "abandoned", "bag", "camera", "offline", "disconnect")):
            sources.extend(["emergency_incidents", "abandoned_object_alerts", "camera_health_events"])
            lines = [
                f"- **Active Emergency Incidents:** {active_em_n}",
                f"- **Pending Unattended Object Reviews:** {pend_obj_n} *(human verification required; never auto-labeled dangerous)*",
                f"- **Unresolved Offline Cameras:** {cam_off_n}",
            ]
            if active_incidents_df is not None and not active_incidents_df.empty:
                top_inc = active_incidents_df.head(3)
                lines.append("\n**Latest Active Emergency Incidents:**")
                for _, r in top_inc.iterrows():
                    lines.append(f"- `{r['incident_type']}` at **{r['zone_name']} ({r['zone_id']})** — Severity **{r['severity']}** (Risk {float(r['risk_score']):.0f})")
            sev = "CRITICAL" if (active_em_n > 0 or cam_off_n > 0) else ("WARNING" if pend_obj_n > 0 else "INFO")
            return AssistantReply(
                q_raw,
                f"{prov_badge} **Active Safety & Incident Summary:**\n\n" + "\n".join(lines),
                prov,
                sources,
                severity=sev,
            )

        if any(k in q for k in ("evac", "strategy", "recommend", "action", "what should", "response")):
            sources.extend(["routing_evac_plan", "zone_reports"])
            focus = highest_risk_z or highest_z
            if evac_plan:
                top_plan = sorted(evac_plan, key=lambda r: -float(r.get("risk_score", 0.0)))[:3]
                plan_lines = "\n".join(
                    f"- **{p.get('zone_name', p.get('zone_id', ''))} ({p.get('zone_id', '')})**: "
                    f"Exit **{p.get('primary_exit', 'N/A')}** via `{p.get('primary_route', '-')}` "
                    f"(Est. ~{p.get('est_evac_sec', '?') if p.get('est_evac_sec') is not None else '—'}s, Status: **{p.get('status', 'SAFE')}**)"
                    for p in top_plan
                )
            else:
                plan_lines = f"- Redirect crowd from **{focus.zone_id}** toward **{best_exit['exit_id'] if best_exit else 'open bypass'}**."
            return AssistantReply(
                q_raw,
                (
                    f"{prov_badge} **Recommended Evacuation & Response Strategy** "
                    f"(Venue Safety Score: **{safety_score:.0f}/100 — {safety_lbl}**):\n\n"
                    f"1. **Throttle inflow** to highest-risk zone **{focus.zone_name if focus else 'N/A'}** "
                    f"({focus.risk_score:.0f}/100).\n"
                    f"2. **Deploy personnel** along alternate open exit **{best_exit['exit_name'] if best_exit else 'N/A'}**.\n"
                    f"3. **Monitor unattended items ({pend_obj_n}) & offline cameras ({cam_off_n})** prior to opening overflow lanes.\n\n"
                    f"**Priority Zone Routes:**\n{plan_lines}"
                ),
                prov,
                sources,
                severity="CRITICAL" if safety_score < 35 else ("WARNING" if safety_score < 60 else "INFO"),
            )

        # Comprehensive executive briefing fallback (zero hallucination)
        return AssistantReply(
            q_raw,
            (
                f"{prov_badge} **CrowdPulse Live Status Summary**\n\n"
                f"- **Dynamic Safety Score:** **{safety_score:.0f}/100 ({safety_lbl})**\n"
                f"- **Current Occupancy:** **{total_zone_crowd} people** | Gate IN/OUT: **{gate_in} / {gate_out}**\n"
                f"- **Highest Density Zone:** **{highest_z.zone_name} ({highest_z.zone_id})** at **{highest_z.density_ppm2:.2f} p/m²**\n"
                f"- **Lowest Congestion Exit:** **{best_exit['exit_name']} ({best_exit['exit_id']})** at **{best_exit['density_ppm2']:.2f} p/m²**\n"
                f"- **Active Incidents / Pending Items / Offline Cams:** **{active_em_n} / {pend_obj_n} / {cam_off_n}**\n\n"
                f"*Ask about highest density, occupancy, safest exit, capacity warnings, +15/+30/+60m forecast, incidents, or evacuation strategy.*"
            ),
            prov,
            sources,
            severity="WARNING" if active_em_n > 0 or safety_score < 60 else "INFO",
        )
