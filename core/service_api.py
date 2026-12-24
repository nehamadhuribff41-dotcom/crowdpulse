"""Lightweight REST & WebSocket telemetry service helper for CrowdPulse.

Works standalone with zero extra dependencies beyond Python stdlib / vendored uvicorn + websockets.
Provides structured JSON snapshots consumed by dashboards, monitoring tools, or external apps.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any

from core.database import CrowdDatabase
from core.emergency_assistant import compute_safety_score


def build_status_payload(db: CrowdDatabase, data_mode: str = "DEMO_MODE") -> dict[str, Any]:
    """Return a clean, traceable JSON snapshot of CrowdPulse operational state."""
    locs = db.list_locations()
    total_in = int(locs["total_in"].sum()) if (not locs.empty and "total_in" in locs.columns) else 0
    total_out = int(locs["total_out"].sum()) if (not locs.empty and "total_out" in locs.columns) else 0
    max_cap = int(locs["max_capacity"].sum()) if (not locs.empty and "max_capacity" in locs.columns) else 225
    occ = max(0, total_in - total_out)
    util_pct = round((occ / max(1, max_cap)) * 100.0, 1)

    em_df = db.get_emergency_incidents(status="ACTIVE", limit=20)
    ab_df = db.get_abandoned_object_alerts(status="PENDING_REVIEW", limit=20)
    cam_df = db.get_camera_health_events(only_unresolved=True, limit=20)

    sessions = db.list_sessions(limit=1)
    peak_risk = float(sessions.iloc[0]["peak_risk"]) if (not sessions.empty and sessions.iloc[0]["peak_risk"] is not None) else 0.0
    safety_score, safety_label, safety_color = compute_safety_score(peak_risk)

    return {
        "service": "CrowdPulse",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_mode": data_mode,
        "occupancy": {
            "total_entries": total_in,
            "total_exits": total_out,
            "current_occupancy": occ,
            "max_capacity": max_cap,
            "utilization_pct": util_pct,
        },
        "safety": {
            "score": safety_score,
            "label": safety_label,
            "color": safety_color,
        },
        "alerts": {
            "active_emergency_incidents": int(len(em_df)),
            "pending_unattended_objects": int(len(ab_df)),
            "unresolved_offline_cameras": int(len(cam_df)),
        },
        "cameras": {
            "configured": int(len(locs)),
            "offline_alerts": int(len(cam_df)),
        },
    }


def serialize_status_json(db: CrowdDatabase, data_mode: str = "DEMO_MODE") -> str:
    return json.dumps(build_status_payload(db, data_mode=data_mode), indent=2)
