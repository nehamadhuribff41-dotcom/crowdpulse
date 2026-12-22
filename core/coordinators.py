"""Zone Coordinator Device Registry, Connectivity, & Condition-Change Alert Dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
import random
import time
from typing import Any, Optional
import urllib.error
import urllib.request
import uuid

from core.database import CrowdDatabase
from core.risk_engine import ZoneRiskReport

SEVERITY_RANK = {
    "ALL": 0,
    "SAFE": 0,
    "INFO": 0,
    "WATCH": 1,
    "WARNING": 2,
    "CRITICAL": 3,
}

# Device channel metadata shown in UI
CHANNELS = {
    "in_app_pager": "In-App Pager (Live Demo / Local)",
    "ntfy": "ntfy Push (Mobile App URL)",
    "webhook": "HTTP Webhook (Custom Device / App)",
    "sms_gateway": "SMS Gateway (Env Webhook)",
    "telegram": "Telegram Bot (Env Token + Chat ID)",
}

SIGNAL_PATTERNS = {
    "CRITICAL": "SIREN_PULSE",
    "WARNING": "DOUBLE_VIBRATE",
    "WATCH": "SINGLE_BEEP",
    "SAFE": "ALL_CLEAR",
}


@dataclass
class DispatchEvent:
    dispatch_id: Optional[int]
    zone_id: str
    zone_name: str
    coordinator_id: str
    coordinator_name: str
    device_label: str
    channel: str
    prev_state: str
    new_state: str
    severity: str
    signal_pattern: str
    risk_score: float
    density_ppm2: float
    behavior_tag: str
    message: str
    action_text: str
    delivery_status: str
    http_status: Optional[int]
    latency_ms: float
    sent_at: str


def generate_pairing_code(zone_id: str) -> str:
    return f"CP-{zone_id.upper()}-{random.randint(1000, 9999)}"


class CoordinatorManager:
    """Tracks zone condition transitions and pushes targeted signals to zone coordinators (2–8/zone)."""

    def __init__(self, db: CrowdDatabase, cooldown_sec: float = 6.0):
        self.db = db
        self.cooldown_sec = cooldown_sec
        # Track last known condition per zone: zone_id -> (risk_level, behavior_tag)
        self._last_zone_state: dict[str, tuple[str, str]] = {}
        self._last_dispatch_ts: dict[str, float] = {}
        # Track when a zone entered WARNING/CRITICAL so ALL_CLEAR fires reliably even after step-down (e.g. CRITICAL -> WATCH -> SAFE)
        self._warned_since: dict[str, tuple[str, float]] = {}
        self.recent_dispatches: list[DispatchEvent] = []

    def reset_state_tracker(self) -> None:
        self._last_zone_state.clear()
        self._last_dispatch_ts.clear()
        self._warned_since.clear()
        self.recent_dispatches.clear()

    def register_device(
        self,
        name: str,
        role: str,
        zone_id: str,
        device_label: str,
        channel: str = "in_app_pager",
        endpoint: str = "",
        min_severity: str = "WATCH",
    ) -> dict[str, Any]:
        cid = f"coord_{uuid.uuid4().hex[:7]}"
        pairing_code = generate_pairing_code(zone_id)
        status = "CONNECTED" if channel == "in_app_pager" else "STANDBY"
        now_iso = datetime.now(timezone.utc).isoformat()
        rec = {
            "coordinator_id": cid,
            "name": name.strip(),
            "role": role.strip(),
            "zone_id": zone_id,
            "device_label": device_label.strip(),
            "channel": channel,
            "endpoint": endpoint.strip(),
            "pairing_code": pairing_code,
            "min_severity": min_severity,
            "enabled": 1,
            "status": status,
            "last_ping_at": now_iso if channel == "in_app_pager" else None,
            "created_at": now_iso,
        }
        self.db.upsert_coordinator(rec)
        return rec

    def ping_device(self, coordinator_id: str) -> dict[str, Any]:
        """Run a live connection handshake/test alert to verify the coordinator's device."""
        coord = self.db.get_coordinator(coordinator_id)
        if not coord:
            return {"ok": False, "status": "NOT_FOUND", "latency_ms": 0.0, "detail": "Device not found"}

        payload = {
            "system": "CrowdPulse",
            "type": "CONNECTION_PING",
            "zone_id": coord["zone_id"],
            "coordinator": coord["name"],
            "device": coord["device_label"],
            "pairing_code": coord["pairing_code"],
            "signal_pattern": "HANDSHAKE_ACK",
            "message": f"CrowdPulse device check OK for {coord['name']} ({coord['zone_id']}).",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        delivery, http_code, latency_ms, detail = self._send_over_channel(
            channel=coord["channel"],
            endpoint=coord["endpoint"],
            title=f"CrowdPulse Pairing OK · {coord['zone_id']}",
            body=payload["message"],
            severity="WATCH",
            payload=payload,
        )
        ok = delivery in {"DELIVERED", "SIMULATED"}
        new_status = "CONNECTED" if ok else ("NOT_CONFIGURED" if delivery == "NOT_CONFIGURED" else "UNREACHABLE")
        now_iso = datetime.now(timezone.utc).isoformat()
        self.db.update_coordinator_status(coordinator_id, new_status, last_ping_at=now_iso)
        return {
            "ok": ok,
            "status": new_status,
            "delivery": delivery,
            "http_status": http_code,
            "latency_ms": latency_ms,
            "detail": detail,
        }

    def evaluate_transitions(
        self,
        session_id: str,
        reports: dict[str, ZoneRiskReport],
        recommendations_by_zone: dict[str, str],
        elapsed_sec: float,
    ) -> list[DispatchEvent]:
        """Detect zone condition changes and send targeted alerts (plus ALL_CLEAR after warnings)."""
        events: list[DispatchEvent] = []
        for zid, rep in reports.items():
            cur_state = (rep.risk_level, rep.behavior_tag)
            prev_state = self._last_zone_state.get(zid)
            # First observation establishes baseline without spamming all devices
            if prev_state is None:
                self._last_zone_state[zid] = cur_state
                if cur_state[0] in {"WARNING", "CRITICAL"}:
                    self._warned_since[zid] = (cur_state[0], elapsed_sec)
                continue

            # Track active warning/critical window
            if cur_state[0] in {"WARNING", "CRITICAL"} and zid not in self._warned_since:
                self._warned_since[zid] = (cur_state[0], elapsed_sec)
            elif cur_state[0] == "CRITICAL" and zid in self._warned_since:
                # Upgrade peak warned state while keeping original start timestamp
                self._warned_since[zid] = ("CRITICAL", self._warned_since[zid][1])

            level_changed = prev_state[0] != cur_state[0]
            behavior_changed = prev_state[1] != cur_state[1] and cur_state[1] in {
                "PANIC", "COUNTER-FLOW", "BOTTLENECK", "SURGE"
            }

            if not (level_changed or behavior_changed):
                continue

            is_clearing_after_warning = cur_state[0] == "SAFE" and zid in self._warned_since
            last_t = self._last_dispatch_ts.get(zid, -999.0)
            escalated = SEVERITY_RANK.get(cur_state[0], 0) > SEVERITY_RANK.get(prev_state[0], 0)
            if not escalated and not is_clearing_after_warning and (elapsed_sec - last_t) < self.cooldown_sec:
                continue

            prev_label = f"{prev_state[0]}" + (f"/{prev_state[1]}" if prev_state[1] != "NORMAL" else "")
            new_label = f"{cur_state[0]}" + (f"/{cur_state[1]}" if cur_state[1] != "NORMAL" else "")
            action_text = recommendations_by_zone.get(zid, "Inspect zone immediately and coordinate crowd flow.")
            alert_duration_sec: Optional[float] = None

            if is_clearing_after_warning:
                peak_lvl, start_t = self._warned_since.pop(zid)
                alert_duration_sec = max(0.0, elapsed_sec - start_t)
                prev_label = peak_lvl if prev_state[0] == "WATCH" else prev_label
                action_text = "Zone is now clear and safe. You may stand down warning posture and resume normal flow."

            dispatched = self.dispatch_zone_signal(
                session_id=session_id,
                zone_id=zid,
                zone_name=rep.zone_name,
                prev_state=prev_label,
                new_state=new_label,
                severity=rep.risk_level,
                risk_score=rep.risk_score,
                density_ppm2=rep.density_ppm2,
                behavior_tag=rep.behavior_tag,
                action_text=action_text,
                is_all_clear=is_clearing_after_warning,
                alert_duration_sec=alert_duration_sec,
            )
            events.extend(dispatched)
            self._last_zone_state[zid] = cur_state
            self._last_dispatch_ts[zid] = elapsed_sec

        return events

    def send_all_clear(
        self,
        session_id: str,
        zone_id: str,
        zone_name: str,
        risk_score: float,
        density_ppm2: float,
        prev_state: str = "WARNING",
        note: str = "Zone verified clear. Stand down warning posture and resume normal flow.",
    ) -> list[DispatchEvent]:
        """Broadcast a manual ALL_CLEAR / stand-down message to all enabled coordinators in zone_id."""
        dur: Optional[float] = None
        if zone_id in self._warned_since:
            peak_lvl, start_t = self._warned_since.pop(zone_id)
            prev_state = peak_lvl
            dur = max(0.0, self._last_dispatch_ts.get(zone_id, start_t) - start_t)
        self._last_zone_state[zone_id] = ("SAFE", "NORMAL")
        return self.dispatch_zone_signal(
            session_id=session_id,
            zone_id=zone_id,
            zone_name=zone_name,
            prev_state=prev_state,
            new_state="SAFE",
            severity="SAFE",
            risk_score=risk_score,
            density_ppm2=density_ppm2,
            behavior_tag="NORMAL",
            action_text=note,
            force_all=True,
            is_all_clear=True,
            alert_duration_sec=dur,
        )

    def dispatch_zone_signal(
        self,
        session_id: str,
        zone_id: str,
        zone_name: str,
        prev_state: str,
        new_state: str,
        severity: str,
        risk_score: float,
        density_ppm2: float,
        behavior_tag: str,
        action_text: str,
        force_all: bool = False,
        is_all_clear: bool = False,
        alert_duration_sec: Optional[float] = None,
    ) -> list[DispatchEvent]:
        """Push an alert or ALL_CLEAR signal to every eligible enabled coordinator assigned to zone_id."""
        coords = self.db.list_coordinators(zone_id=zone_id, only_enabled=True)
        if coords.empty:
            return []

        pattern = SIGNAL_PATTERNS.get(severity, "SINGLE_BEEP")
        is_recovery = is_all_clear or (
            SEVERITY_RANK.get(severity, 0) == 0
            and ("CRITICAL" in prev_state or "WARNING" in prev_state or "WATCH" in prev_state)
        )
        msg = (
            f"[{zone_id} {zone_name}] Condition changed: {prev_state} → {new_state} | "
            f"Risk {risk_score:.0f}/100 | Density {density_ppm2:.2f} p/m² | Signal: {pattern}"
        )
        if is_recovery:
            pattern = "ALL_CLEAR"
            dur_str = f" (cleared after {alert_duration_sec:.0f}s)" if alert_duration_sec is not None else ""
            msg = (
                f"[{zone_id} {zone_name}] ALL CLEAR{dur_str}: {prev_state} → {new_state} | "
                f"Risk {risk_score:.0f}/100 | Density {density_ppm2:.2f} p/m². Zone is safe."
            )

        out: list[DispatchEvent] = []
        now_iso = datetime.now(timezone.utc).isoformat()
        ev_rank = SEVERITY_RANK.get(severity, 0)

        for _, row in coords.iterrows():
            min_sev = row["min_severity"] or "WATCH"
            # Always deliver ALL_CLEAR stand-down messages so warned coordinators know the zone is safe
            if not force_all and not is_recovery and ev_rank < SEVERITY_RANK.get(min_sev, 1):
                continue

            payload = {
                "system": "CrowdPulse",
                "type": "ZONE_ALL_CLEAR" if is_recovery else "ZONE_CONDITION_CHANGE",
                "zone_id": zone_id,
                "zone_name": zone_name,
                "coordinator_id": row["coordinator_id"],
                "coordinator_name": row["name"],
                "device_label": row["device_label"],
                "prev_state": prev_state,
                "new_state": new_state,
                "severity": severity,
                "signal_pattern": pattern,
                "risk_score": round(float(risk_score), 1),
                "density_ppm2": round(float(density_ppm2), 2),
                "behavior_tag": behavior_tag,
                "message": msg,
                "action": action_text,
                "timestamp": now_iso,
            }
            notif_title = (
                f"CrowdPulse ALL CLEAR · {zone_id}"
                if is_recovery
                else f"CrowdPulse {severity} · {zone_id} ({pattern})"
            )
            delivery, http_code, latency_ms, _ = self._send_over_channel(
                channel=row["channel"],
                endpoint=row["endpoint"] or "",
                title=notif_title,
                body=f"{msg}\nAction: {action_text}",
                severity=severity,
                payload=payload,
            )

            did = self.db.log_device_dispatch(
                session_id=session_id,
                zone_id=zone_id,
                zone_name=zone_name,
                coordinator_id=row["coordinator_id"],
                coordinator_name=row["name"],
                device_label=row["device_label"],
                channel=row["channel"],
                prev_state=prev_state,
                new_state=new_state,
                severity=severity,
                signal_pattern=pattern,
                risk_score=risk_score,
                density_ppm2=density_ppm2,
                behavior_tag=behavior_tag,
                message=msg,
                action_text=action_text,
                delivery_status=delivery,
                http_status=http_code,
                latency_ms=latency_ms,
                sent_at=now_iso,
            )
            ev = DispatchEvent(
                dispatch_id=did,
                zone_id=zone_id,
                zone_name=zone_name,
                coordinator_id=row["coordinator_id"],
                coordinator_name=row["name"],
                device_label=row["device_label"],
                channel=row["channel"],
                prev_state=prev_state,
                new_state=new_state,
                severity=severity,
                signal_pattern=pattern,
                risk_score=risk_score,
                density_ppm2=density_ppm2,
                behavior_tag=behavior_tag,
                message=msg,
                action_text=action_text,
                delivery_status=delivery,
                http_status=http_code,
                latency_ms=latency_ms,
                sent_at=now_iso,
            )
            out.append(ev)
            self.recent_dispatches.insert(0, ev)
        self.recent_dispatches = self.recent_dispatches[:120]
        return out

    @staticmethod
    def _send_over_channel(
        channel: str,
        endpoint: str,
        title: str,
        body: str,
        severity: str,
        payload: dict[str, Any],
    ) -> tuple[str, Optional[int], float, str]:
        """Deliver signal via selected channel and return (status, http_code, latency_ms, detail)."""
        t0 = time.perf_counter()

        if channel == "in_app_pager":
            latency = round((time.perf_counter() - t0) * 1000.0 + 4.5, 1)
            return "SIMULATED", 200, latency, "Delivered to live in-app coordinator pager board."

        if channel == "ntfy":
            url = endpoint.strip()
            if not url:
                return "NOT_CONFIGURED", None, 0.0, "Missing ntfy topic URL (e.g. https://ntfy.sh/crowdpulse-z2)."
            if not url.startswith("http"):
                url = f"https://ntfy.sh/{url.lstrip('/')}"
            prio = "5" if severity == "CRITICAL" else ("4" if severity == "WARNING" else ("3" if severity == "WATCH" else "2"))
            tags = "rotating_light" if severity == "CRITICAL" else ("warning" if severity == "WARNING" else "white_check_mark")
            try:
                req = urllib.request.Request(
                    url,
                    data=body.encode("utf-8"),
                    headers={"Title": title, "Priority": prio, "Tags": tags},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return "DELIVERED", int(resp.status), ms, f"ntfy push accepted (HTTP {resp.status})."
            except urllib.error.HTTPError as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return "FAILED", int(exc.code), ms, f"ntfy HTTP error {exc.code}"
            except Exception as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return "FAILED", None, ms, f"Connection error: {exc}"

        if channel == "webhook":
            url = endpoint.strip()
            if not url or not url.startswith(("http://", "https://")):
                return "NOT_CONFIGURED", None, 0.0, "Provide a valid http:// or https:// webhook URL."
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return "DELIVERED", int(resp.status), ms, f"Webhook delivered (HTTP {resp.status})."
            except urllib.error.HTTPError as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return "FAILED", int(exc.code), ms, f"Webhook HTTP error {exc.code}"
            except Exception as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return "FAILED", None, ms, f"Connection error: {exc}"

        if channel == "sms_gateway":
            gw_url = os.getenv("CROWDPULSE_SMS_WEBHOOK_URL", "").strip()
            if not gw_url:
                return "NOT_CONFIGURED", None, 0.0, "Set CROWDPULSE_SMS_WEBHOOK_URL in .env to enable live SMS dispatch."
            try:
                sms_payload = {"to": endpoint, "message": f"{title}: {body}"}
                req = urllib.request.Request(
                    gw_url,
                    data=json.dumps(sms_payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return "DELIVERED", int(resp.status), ms, f"SMS gateway accepted (HTTP {resp.status})."
            except Exception as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return "FAILED", None, ms, f"SMS gateway error: {exc}"

        if channel == "telegram":
            token = os.getenv("CROWDPULSE_TELEGRAM_BOT_TOKEN", "").strip()
            chat_id = endpoint.strip()
            if not token or not chat_id:
                return "NOT_CONFIGURED", None, 0.0, "Set CROWDPULSE_TELEGRAM_BOT_TOKEN in .env and enter chat_id as endpoint."
            try:
                tg_url = f"https://api.telegram.org/bot{token}/sendMessage"
                req = urllib.request.Request(
                    tg_url,
                    data=json.dumps({"chat_id": chat_id, "text": f"{title}\n{body}"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return "DELIVERED", int(resp.status), ms, "Telegram message delivered."
            except Exception as exc:
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return "FAILED", None, ms, f"Telegram error: {exc}"

        return "FAILED", None, 0.0, f"Unknown channel: {channel}"
