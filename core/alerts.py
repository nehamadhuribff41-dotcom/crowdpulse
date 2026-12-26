"""Stateful early-warning alert engine with hysteresis, cooldown, webhooks, and report export."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Optional
import urllib.request

from config.settings import (
    ALERT_COOLDOWN_SECONDS,
    ALERT_WEBHOOK_URL,
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_WARNING_THRESHOLD,
    DEFAULT_WATCH_THRESHOLD,
    HYSTERESIS_MARGIN,
)
from core.database import CrowdDatabase
from core.risk_engine import ZoneRiskReport


@dataclass
class AlertEvent:
    zone_id: str
    zone_name: str
    severity: str
    risk_score: float
    density_ppm2: float
    behavior_tag: str
    message: str
    recommendation: str
    ts_iso: str
    alert_id: Optional[int] = None


class AlertManager:
    """Evaluates zone risk reports and emits deduplicated early-warning alerts."""

    def __init__(
        self,
        db: Optional[CrowdDatabase] = None,
        watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
        warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
        critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
        cooldown_sec: float = ALERT_COOLDOWN_SECONDS,
        webhook_url: str = ALERT_WEBHOOK_URL,
    ):
        self.db = db
        self.watch_threshold = watch_threshold
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.cooldown_sec = cooldown_sec
        self.webhook_url = webhook_url
        self._last_severity: dict[str, str] = {}
        self._last_alert_ts: dict[str, float] = {}
        self.recent_events: list[AlertEvent] = []

    def reset(self) -> None:
        self._last_severity.clear()
        self._last_alert_ts.clear()
        self.recent_events.clear()

    def evaluate(
        self,
        session_id: str,
        reports: dict[str, ZoneRiskReport],
        recommendations_by_zone: dict[str, str],
        elapsed_sec: float,
    ) -> list[AlertEvent]:
        new_events: list[AlertEvent] = []
        severity_rank = {"NONE": 0, "INFO": 1, "WARNING": 2, "CRITICAL": 3}

        for zid, rep in reports.items():
            prev = self._last_severity.get(zid, "NONE")
            score = rep.risk_score

            # Determine new severity with hysteresis on de-escalation
            if score >= self.critical_threshold:
                sev = "CRITICAL"
            elif score >= self.warning_threshold:
                sev = "CRITICAL" if (prev == "CRITICAL" and score >= self.critical_threshold - HYSTERESIS_MARGIN) else "WARNING"
            elif score >= self.watch_threshold or rep.behavior_tag in {"PANIC", "COUNTER-FLOW"}:
                sev = "WARNING" if (prev == "WARNING" and score >= self.warning_threshold - HYSTERESIS_MARGIN) else "INFO"
            else:
                sev = "NONE"

            last_t = self._last_alert_ts.get(zid, -999.0)
            escalated = severity_rank[sev] > severity_rank[prev]
            cooldown_elapsed = (elapsed_sec - last_t) >= self.cooldown_sec

            if sev in {"WARNING", "CRITICAL"} and (escalated or cooldown_elapsed):
                crowd_word = (
                    "very packed" if rep.density_ppm2 >= 3.0
                    else ("packed" if rep.density_ppm2 >= 2.0 else "getting busy")
                )
                eta_note = (
                    f" Could turn critical in ~{rep.eta_critical_sec}s."
                    if (sev == "WARNING" and rep.eta_critical_sec and rep.eta_critical_sec > 0)
                    else ""
                )
                msg = (
                    f"{'URGENT' if sev == 'CRITICAL' else 'WARNING'}: {rep.zone_name} ({zid}) is {crowd_word} "
                    f"({rep.count} people, risk {rep.risk_score:.0f}/100).{eta_note}"
                )
                rec = recommendations_by_zone.get(zid, "Slow entry and guide people toward the safest open exit.")
                ts_iso = datetime.now(timezone.utc).isoformat()
                aid = None
                if self.db is not None:
                    aid = self.db.log_alert(
                        session_id=session_id,
                        zone_id=zid,
                        zone_name=rep.zone_name,
                        severity=sev,
                        risk_score=rep.risk_score,
                        density_ppm2=rep.density_ppm2,
                        behavior_tag=rep.behavior_tag,
                        message=msg,
                        recommendation=rec,
                        ts_iso=ts_iso,
                    )
                ev = AlertEvent(
                    zone_id=zid,
                    zone_name=rep.zone_name,
                    severity=sev,
                    risk_score=rep.risk_score,
                    density_ppm2=rep.density_ppm2,
                    behavior_tag=rep.behavior_tag,
                    message=msg,
                    recommendation=rec,
                    ts_iso=ts_iso,
                    alert_id=aid,
                )
                new_events.append(ev)
                self.recent_events.insert(0, ev)
                self.recent_events = self.recent_events[:60]
                self._last_alert_ts[zid] = elapsed_sec
                if self.webhook_url:
                    self._dispatch_webhook(ev)

            self._last_severity[zid] = sev

        return new_events

    def _dispatch_webhook(self, event: AlertEvent) -> None:
        """Best-effort non-blocking webhook POST for external SOC integrations."""
        try:
            payload = json.dumps(
                {
                    "system": "CrowdPulse",
                    "severity": event.severity,
                    "zone_id": event.zone_id,
                    "zone_name": event.zone_name,
                    "risk_score": event.risk_score,
                    "density_ppm2": event.density_ppm2,
                    "behavior": event.behavior_tag,
                    "message": event.message,
                    "recommendation": event.recommendation,
                    "timestamp": event.ts_iso,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                self.webhook_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=2.5):
                pass
        except Exception:
            # Never break live monitoring if an optional webhook is unreachable
            pass


def _plain_crowd_word(density_ppm2: float) -> str:
    if density_ppm2 >= 3.5:
        return "Very Packed"
    if density_ppm2 >= 2.0:
        return "Packed"
    if density_ppm2 >= 1.2:
        return "Busy"
    if density_ppm2 >= 0.6:
        return "Light Crowd"
    return "Open Space"


def build_incident_report_html(
    session_name: str,
    venue_name: str,
    summary: dict,
    zone_reports: dict[str, ZoneRiskReport],
    recommendations: list[dict],
    alerts: list[AlertEvent],
) -> str:
    """Generate a simple, easy-to-read HTML safety report for coordinators."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    zone_rows = "".join(
        f"""
        <tr>
            <td><strong>{r.zone_id}</strong> — {r.zone_name}</td>
            <td style="color:{r.risk_color};font-weight:700;">{r.risk_level} ({r.risk_score:.0f}/100)</td>
            <td>{r.count} people</td>
            <td>{_plain_crowd_word(r.density_ppm2)} ({r.density_ppm2:.1f}/m²)</td>
            <td>{r.behavior_tag.title()}</td>
        </tr>"""
        for r in sorted(zone_reports.values(), key=lambda x: -x.risk_score)
    )
    rec_items = "".join(
        f"<li><strong>[{r['priority']}] {r['title']}:</strong> {r['action']}</li>"
        for r in recommendations
    )
    alert_items = "".join(
        f"<li><strong>[{a.severity}] {a.zone_name}:</strong> {a.message} <em>({a.recommendation})</em></li>"
        for a in alerts[:15]
    ) or "<li>No important warnings recorded in this session.</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CrowdPulse Incident &amp; Safety Report — {session_name}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:32px; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:12px; padding:22px; margin-bottom:20px; }}
  h1 {{ margin:0 0 6px; color:#00e5ff; }}
  h2 {{ margin:0 0 12px; font-size:18px; color:#f8fafc; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(4, 1fr); gap:14px; margin-top:16px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:14px; }}
  .kpi .lbl {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .kpi .val {{ font-size:24px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:14px; }}
  th, td {{ border-bottom:1px solid #1e293b; padding:10px 8px; text-align:left; }}
  th {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  ul {{ line-height:1.7; }}
</style>
</head>
<body>
  <div class="card">
    <h1>CrowdPulse Incident &amp; Safety Report</h1>
    <div style="color:#94a3b8;">Venue: {venue_name} &bull; Session: {session_name} &bull; {ts}</div>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Overall Status</div><div class="val" style="color:{summary.get('risk_color', '#10b981')};">{summary.get('risk_level', 'SAFE')} ({summary.get('overall_risk', 0):.0f})</div></div>
      <div class="kpi"><div class="lbl">People Present</div><div class="val">{summary.get('total_count', 0)}</div></div>
      <div class="kpi"><div class="lbl">Most Crowded</div><div class="val">{_plain_crowd_word(float(summary.get('peak_density', 0)))}</div></div>
      <div class="kpi"><div class="lbl">Important Alerts</div><div class="val">{len(alerts)}</div></div>
    </div>
  </div>
  <div class="card">
    <h2>What To Do Right Now</h2>
    <ul>{rec_items}</ul>
  </div>
  <div class="card">
    <h2>Zone-by-Zone Status</h2>
    <table>
      <thead><tr><th>Zone</th><th>Status</th><th>People</th><th>Crowding</th><th>Movement</th></tr></thead>
      <tbody>{zone_rows}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Important Alerts</h2>
    <ul>{alert_items}</ul>
  </div>
</body>
</html>"""
