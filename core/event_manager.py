"""Event Creation, Interactive Zone/Exit Mapping, Camera Feeds, ntfy Alerting & Coordinator Access UI."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from typing import Any, Optional
import uuid

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config.venues import CorridorEdge, VenuePreset, ZoneDef
from core.auth import CoordinatorAuthManager, build_invite_link, normalize_identifier, normalize_ntfy_topic
from core.coordinators import CoordinatorManager
from core.database import CrowdDatabase
from core.ui_helpers import kpi_card

EVENT_TYPES = [
    "Festival",
    "Temple / Religious",
    "Concert",
    "Public Gathering",
    "Railway / Transit",
    "Sports Event",
    "Exhibition",
    "Other",
]

CITY_PRESETS: dict[str, tuple[float, float]] = {
    "Custom GPS": (17.3850, 78.4867),
    "Hyderabad": (17.3850, 78.4867),
    "Tirupati": (13.6288, 79.4192),
    "Varanasi": (25.3176, 82.9739),
    "Mumbai": (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946),
    "New Delhi": (28.6139, 77.2090),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Prayagraj": (25.4358, 81.8463),
}

_ZONE_PALETTE = [
    "#00E5FF", "#10B981", "#F59E0B", "#8B5CF6",
    "#3B82F6", "#EC4899", "#14B8A6", "#F97316",
    "#22D3EE", "#A855F7", "#84CC16", "#EF4444",
]

_EDGE_POS_MAP = {
    "North": (0.50, 0.04),
    "South": (0.50, 0.96),
    "West": (0.04, 0.50),
    "East": (0.96, 0.50),
    "North-West": (0.12, 0.06),
    "North-East": (0.88, 0.06),
    "South-West": (0.12, 0.94),
    "South-East": (0.88, 0.94),
}


def _auto_grid_dims(num_zones: int) -> tuple[int, int]:
    n = max(1, int(num_zones))
    cols = max(1, int(math.ceil(math.sqrt(n * 1.35))))
    rows = max(1, int(math.ceil(n / cols)))
    return rows, cols


def generate_default_zones(num_zones: int, total_area_m2: float = 180.0, num_exits: int = 2) -> list[dict[str, Any]]:
    """Generate clean, non-overlapping divided zone rectangles for an event map."""
    rows, cols = _auto_grid_dims(num_zones)
    zones: list[dict[str, Any]] = []
    area_each = round(max(12.0, total_area_m2 / max(1, num_zones)), 1)
    for idx in range(num_zones):
        r = idx // cols
        c = idx % cols
        # Stretch last row to fill full width if fewer items than cols
        row_items = min(cols, num_zones - r * cols)
        x1 = round(c / row_items, 3)
        x2 = round((c + 1) / row_items, 3)
        y1 = round(r / rows, 3)
        y2 = round((r + 1) / rows, 3)
        zid = f"Z{idx + 1}"
        safe_cap = max(15, int(round(area_each * 1.5)))
        zones.append(
            {
                "zone_id": zid,
                "name": f"Sector {idx + 1}",
                "range_label": f"{int(x1 * 100)}–{int(x2 * 100)}% W × {int(y1 * 100)}–{int(y2 * 100)}% H",
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "area_m2": area_each,
                "safe_capacity": safe_cap,
                "max_capacity": int(round(safe_cap * 1.65)),
                "is_entry": (idx == 0),
                "is_exit": (idx >= max(0, num_zones - min(num_exits, num_zones))),
            }
        )
    return zones


def generate_default_exits(num_exits: int) -> list[dict[str, Any]]:
    edges = list(_EDGE_POS_MAP.keys())
    exits: list[dict[str, Any]] = []
    for i in range(max(1, int(num_exits))):
        edge = edges[i % len(edges)]
        ex, ey = _EDGE_POS_MAP[edge]
        exits.append(
            {
                "exit_id": f"E{i + 1}",
                "name": f"Exit {i + 1} ({edge})",
                "edge": edge,
                "x": ex,
                "y": ey,
            }
        )
    return exits


def _safe_json_list(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            val = json.loads(raw)
            return val if isinstance(val, list) else []
        except Exception:
            return []
    return []


def _find_nearest_zone_id(zones: list[dict[str, Any]], x: float, y: float) -> Optional[str]:
    for z in zones:
        if float(z["x1"]) <= x <= float(z["x2"]) and float(z["y1"]) <= y <= float(z["y2"]):
            return str(z["zone_id"])
    if not zones:
        return None
    best = min(
        zones,
        key=lambda z: ((float(z["x1"]) + float(z["x2"])) * 0.5 - x) ** 2 + ((float(z["y1"]) + float(z["y2"])) * 0.5 - y) ** 2,
    )
    return str(best["zone_id"])


def build_venue_from_event(event_row: dict[str, Any]) -> VenuePreset:
    """Convert a registered SQLite event row into a live CrowdPulse VenuePreset."""
    zones_raw = _safe_json_list(event_row.get("zones_json"))
    exits_raw = _safe_json_list(event_row.get("exits_json"))
    if not zones_raw:
        zones_raw = generate_default_zones(int(event_row.get("num_zones", 6) or 6), num_exits=int(event_row.get("num_exits", 2) or 2))

    exit_zone_ids = {
        zid
        for ex in exits_raw
        if (zid := _find_nearest_zone_id(zones_raw, float(ex.get("x", 0.5)), float(ex.get("y", 0.95))))
    }
    zone_defs: list[ZoneDef] = []
    for i, z in enumerate(zones_raw):
        zid = str(z.get("zone_id", f"Z{i + 1}"))
        area = max(6.0, float(z.get("area_m2", 25.0)))
        safe_c = max(10, int(z.get("safe_capacity", int(area * 1.5))))
        max_c = max(safe_c + 5, int(z.get("max_capacity", int(safe_c * 1.65))))
        is_exit = bool(z.get("is_exit", False)) or (zid in exit_zone_ids)
        col_hex = _ZONE_PALETTE[i % len(_ZONE_PALETTE)].lstrip("#")
        rgb = (int(col_hex[0:2], 16), int(col_hex[2:4], 16), int(col_hex[4:6], 16))
        zone_defs.append(
            ZoneDef(
                zone_id=zid,
                name=str(z.get("name", f"Zone {zid}")),
                x1=float(z.get("x1", 0.0)),
                y1=float(z.get("y1", 0.0)),
                x2=float(z.get("x2", 1.0)),
                y2=float(z.get("y2", 1.0)),
                area_m2=area,
                safe_capacity=safe_c,
                max_capacity=max_c,
                is_entry=bool(z.get("is_entry", i == 0)),
                is_exit=is_exit,
                perspective_factor=1.15 if float(z.get("y2", 1.0)) <= 0.55 else 0.90,
                color_rgb=rgb,
            )
        )

    # Guarantee at least one exit for routing
    if zone_defs and not any(z.is_exit for z in zone_defs):
        zone_defs[-1].is_exit = True

    # Connect spatially adjacent zones into a clean corridor graph
    corridors: list[CorridorEdge] = []
    for i in range(len(zone_defs)):
        a = zone_defs[i]
        ax, ay = a.center_norm()
        for j in range(i + 1, len(zone_defs)):
            b = zone_defs[j]
            # Check rectangle adjacency or small overlap
            touch_x = abs(a.x2 - b.x1) < 0.08 or abs(b.x2 - a.x1) < 0.08
            overlap_y = min(a.y2, b.y2) - max(a.y1, b.y1) > 0.05
            touch_y = abs(a.y2 - b.y1) < 0.08 or abs(b.y2 - a.y1) < 0.08
            overlap_x = min(a.x2, b.x2) - max(a.x1, b.x1) > 0.05
            if (touch_x and overlap_y) or (touch_y and overlap_x):
                bx, by = b.center_norm()
                dist_m = round(max(12.0, math.hypot(ax - bx, ay - by) * 65.0), 1)
                corridors.append(
                    CorridorEdge(
                        source=a.zone_id,
                        target=b.zone_id,
                        distance_m=dist_m,
                        width_m=6.0,
                        capacity_per_min=145,
                        is_emergency=(a.is_exit or b.is_exit),
                    )
                )
    if not corridors and len(zone_defs) >= 2:
        for i in range(len(zone_defs) - 1):
            corridors.append(CorridorEdge(zone_defs[i].zone_id, zone_defs[i + 1].zone_id, 22.0, 6.0, 140))

    return VenuePreset(
        venue_id=f"ev_{event_row['event_id']}",
        name=str(event_row.get("event_name", "Registered Event")),
        venue_type=str(event_row.get("event_type", "Festival")),
        description=f"{event_row.get('location_label', '')} • {event_row.get('notes', '')}".strip(" •"),
        zones=zone_defs,
        corridors=corridors,
    )


def plot_event_zone_map(
    zones: list[dict[str, Any]],
    exits: list[dict[str, Any]],
    title: str = "Venue Zone Division & Exit Layout Map",
) -> go.Figure:
    """Interactive Plotly map preview showing divided zones, capacities, ranges, and placed exits."""
    fig = go.Figure()
    for i, z in enumerate(zones):
        x1, y1, x2, y2 = float(z["x1"]), float(z["y1"]), float(z["x2"]), float(z["y2"])
        # Flip Y so North (y=0) appears at top
        py1, py2 = 1.0 - y2, 1.0 - y1
        col = _ZONE_PALETTE[i % len(_ZONE_PALETTE)]
        fig.add_shape(
            type="rect",
            x0=x1, y0=py1, x1=x2, y1=py2,
            fillcolor=col, opacity=0.22,
            line=dict(color=col, width=2.2),
        )
        role_tags = []
        if z.get("is_entry"):
            role_tags.append("ENTRY")
        if z.get("is_exit"):
            role_tags.append("EXIT")
        tag_str = f" [{'/'.join(role_tags)}]" if role_tags else ""
        fig.add_annotation(
            x=(x1 + x2) * 0.5,
            y=(py1 + py2) * 0.5,
            text=(
                f"<b>{z['zone_id']} — {z['name']}{tag_str}</b><br>"
                f"<span style='font-size:10px;color:#CBD5E1'>{z.get('range_label', '')}<br>"
                f"{float(z.get('area_m2', 25)):.0f} m² · Safe {z.get('safe_capacity', 30)} pax</span>"
            ),
            showarrow=False,
            font=dict(size=11, color="#F8FAFC"),
            bgcolor="rgba(7,11,20,0.68)",
            borderpad=5,
        )

    if exits:
        fig.add_trace(
            go.Scatter(
                x=[float(e["x"]) for e in exits],
                y=[1.0 - float(e["y"]) for e in exits],
                mode="markers+text",
                marker=dict(symbol="diamond", size=16, color="#10B981", line=dict(color="#F8FAFC", width=2)),
                text=[f"🚪 {e['exit_id']}" for e in exits],
                textposition="top center",
                textfont=dict(size=11, color="#10B981"),
                hovertext=[f"{e['name']} ({e.get('edge', 'Custom')})" for e in exits],
                hoverinfo="text",
                name="Exits",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#F8FAFC")),
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(11,18,33,0.92)",
        margin=dict(l=22, r=22, t=44, b=26),
        xaxis=dict(range=[-0.04, 1.04], showgrid=False, zeroline=False, showticklabels=False, title="West  ←─────────  Venue Width  ─────────→  East"),
        yaxis=dict(range=[-0.04, 1.04], showgrid=False, zeroline=False, showticklabels=False, title="South  ←──  North"),
        showlegend=False,
    )
    return fig


def render_gps_geofence_map(lat: float, lon: float, radius_m: float, event_name: str) -> None:
    """Render a zero-API-key Leaflet/OpenStreetMap geofence preview map."""
    safe_name = event_name.replace("'", "").replace('"', "").replace("<", "").replace(">", "")[:60]
    html = f"""
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <div id="cp-map" style="height:260px;width:100%;border-radius:12px;border:1px solid #334155;background:#0F172A;"></div>
    <script>
      try {{
        var map = L.map('cp-map').setView([{lat:.6f}, {lon:.6f}], 16);
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
          maxZoom: 19,
          attribution: '&copy; OpenStreetMap'
        }}).addTo(map);
        L.marker([{lat:.6f}, {lon:.6f}]).addTo(map).bindPopup('<b>{safe_name}</b><br>Radius: {radius_m:.0f} m').openPopup();
        L.circle([{lat:.6f}, {lon:.6f}], {{
          color: '#00E5FF',
          fillColor: '#00E5FF',
          fillOpacity: 0.16,
          radius: {radius_m:.1f}
        }}).addTo(map);
      }} catch (e) {{
        document.getElementById('cp-map').innerHTML =
          '<div style="color:#94A3B8;padding:24px;font-family:sans-serif;">GPS Center: {lat:.5f}, {lon:.5f} · Geofence Radius: {radius_m:.0f} m</div>';
      }}
    </script>
    """
    components.html(html, height=272)


def render_coordinator_login_panel(
    db: CrowdDatabase,
    auth: CoordinatorAuthManager,
    prefill_invite: str = "",
) -> bool:
    """Render Coordinator Login with Email & Password, OTP (ntfy / Demo), and Join-by-Invite."""
    st.markdown(
        """
        <div style="background:linear-gradient(135deg,rgba(0,229,255,0.12),rgba(59,130,246,0.10));
                    border:1px solid rgba(0,229,255,0.35);border-radius:16px;padding:18px 22px;margin-bottom:14px;">
          <div style="font-size:1.35rem;font-weight:800;color:#F8FAFC;">🔐 Coordinator Login &amp; Event Access</div>
          <div style="font-size:0.9rem;color:#CBD5E1;margin-top:4px;">
            Sign in with <strong>Email &amp; Password</strong> (recommended when SMS/email OTP isn't connected),
            use <strong>OTP Login</strong> (live via <strong>ntfy</strong> mobile push or on-screen Demo OTP),
            or join an event using an <strong>Invite Code / Link</strong>.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_pw, tab_otp, tab_join = st.tabs(
        ["📧 Email & Password", "📲 OTP Login (ntfy / Demo)", "🔗 Join with Invite Code / Link"]
    )

    # ================= OPTION 1: EMAIL & PASSWORD =================
    with tab_pw:
        pw_mode = st.radio(
            "Account Option",
            ["Sign In", "Create Account"],
            horizontal=True,
            label_visibility="collapsed",
            key="auth_pw_mode",
        )
        pc1, pc2 = st.columns([1.2, 1.0])
        with pc1:
            pw_email = st.text_input(
                "Email Address",
                placeholder="e.g. coordinator@event.org",
                key="auth_pw_email",
            )
            if pw_mode == "Create Account":
                pw_name = st.text_input(
                    "Your Full Name",
                    placeholder="e.g. Neha Sharma",
                    key="auth_pw_name",
                )
                pw_ntfy = st.text_input(
                    "ntfy Topic (optional, for live event alerts)",
                    placeholder="e.g. crowdpulse-neha",
                    key="auth_pw_ntfy",
                )
            else:
                pw_name = ""
                pw_ntfy = ""
        with pc2:
            pw_pass = st.text_input(
                "Password",
                type="password",
                placeholder="Minimum 6 characters",
                key="auth_pw_pass",
            )
            if pw_mode == "Create Account":
                pw_confirm = st.text_input(
                    "Confirm Password",
                    type="password",
                    placeholder="Re-enter password",
                    key="auth_pw_confirm",
                )
                if st.button("🚀 Create Account & Open Coordinator Menu", type="primary", width="stretch", key="auth_pw_signup_btn"):
                    if pw_pass != pw_confirm:
                        st.error("Passwords do not match.")
                    else:
                        rr = auth.register_with_password(
                            email=pw_email,
                            password=pw_pass,
                            display_name=pw_name,
                            ntfy_topic=pw_ntfy,
                        )
                        if not rr["ok"]:
                            st.error(rr["error"])
                        else:
                            st.session_state["coord_auth"] = rr["account"]
                            st.session_state["show_login"] = False
                            if rr.get("joined_event_id"):
                                st.session_state["active_event_id"] = rr["joined_event_id"]
                            st.query_params.pop("invite", None)
                            st.query_params.pop("view", None)
                            st.success(f"Account created! Welcome, **{rr['account']['display_name']}**.")
                            st.rerun()
                            return True
            else:
                if st.button("🔓 Sign In & Open Coordinator Menu", type="primary", width="stretch", key="auth_pw_login_btn"):
                    lr = auth.login_with_password(email=pw_email, password=pw_pass)
                    if not lr["ok"]:
                        st.error(lr["error"])
                    else:
                        st.session_state["coord_auth"] = lr["account"]
                        st.session_state["show_login"] = False
                        if lr.get("joined_event_id"):
                            st.session_state["active_event_id"] = lr["joined_event_id"]
                        st.query_params.pop("invite", None)
                        st.query_params.pop("view", None)
                        st.success(f"Welcome back, **{lr['account']['display_name']}**!")
                        st.rerun()
                        return True
                st.caption("Passwords are stored as salted **PBKDF2-SHA256** hashes (never plaintext).")

    # ================= OPTION 2: OTP LOGIN (NTFY PUSH OR DEMO FALLBACK) =================
    with tab_otp:
        st.caption(
            "ℹ️ **Where does the OTP go?** SMS and email OTP gateways are not configured on this server yet. "
            "Enter an **ntfy** mobile topic to receive a **real live push OTP** in the free ntfy app — otherwise an on-screen **Demo OTP** is shown. "
            "If OTP doesn't reach you, switch to the **📧 Email & Password** tab."
        )
        lc1, lc2 = st.columns([1.2, 1.0])
        with lc1:
            ident = st.text_input(
                "Phone Number or Email",
                placeholder="e.g. +91 9876543210 or lead@event.org",
                key="auth_login_ident",
            )
            disp_name = st.text_input(
                "Your Name (optional for returning users)",
                placeholder="e.g. Neha Sharma",
                key="auth_login_name",
            )
            ntfy_in = st.text_input(
                "ntfy Topic for Live OTP Push (optional)",
                placeholder="e.g. crowdpulse-neha-otp (leave blank for Demo OTP)",
                key="auth_login_ntfy",
                help="Subscribe to this topic in the free ntfy mobile app to receive your real 6-digit OTP push notification.",
            )
            if st.button("📨 Send 6-Digit OTP", type="primary", width="stretch", key="auth_send_otp_btn"):
                res = auth.request_otp(ident, ntfy_topic=ntfy_in, purpose="login")
                if not res["ok"]:
                    st.error(res["error"])
                else:
                    st.session_state["auth_otp_meta"] = res
                    st.toast("OTP generated!")
        with lc2:
            meta = st.session_state.get("auth_otp_meta")
            if meta:
                if meta.get("channel") == "ntfy":
                    st.success(f"📡 {meta['detail']}")
                else:
                    st.info(f"ℹ️ {meta['detail']}")
                    if meta.get("demo_otp"):
                        st.markdown(
                            f"<div style='background:#0F172A;border:2px dashed #00E5FF;border-radius:12px;"
                            f"padding:14px;text-align:center;margin-bottom:10px;'>"
                            f"<div style='font-size:0.75rem;color:#94A3B8;text-transform:uppercase;'>Demo OTP (valid {meta['expires_minutes']} min)</div>"
                            f"<div style='font-size:2rem;font-weight:900;letter-spacing:0.25em;color:#00E5FF;'>{meta['demo_otp']}</div>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
            otp_val = st.text_input("Enter 6-Digit OTP", max_chars=6, placeholder="123456", key="auth_verify_otp")
            if st.button("✅ Verify OTP & Open Coordinator Menu", type="primary", width="stretch", key="auth_verify_btn"):
                vr = auth.verify_otp_and_login(
                    identifier=ident or (meta["identifier"] if meta else ""),
                    otp_input=otp_val,
                    display_name=disp_name,
                    ntfy_topic=ntfy_in,
                )
                if not vr["ok"]:
                    st.error(vr["error"])
                else:
                    st.session_state["coord_auth"] = vr["account"]
                    st.session_state["show_login"] = False
                    st.session_state.pop("auth_otp_meta", None)
                    if vr.get("joined_event_id"):
                        st.session_state["active_event_id"] = vr["joined_event_id"]
                    st.query_params.pop("invite", None)
                    st.query_params.pop("view", None)
                    st.success(f"Welcome, **{vr['account']['display_name']}**!")
                    st.rerun()
                    return True

    # ================= OPTION 3: JOIN WITH INVITE CODE / LINK =================
    with tab_join:
        inv_code_in = st.text_input(
            "Event Invite Code",
            value=prefill_invite.strip().upper(),
            placeholder="CP-XXXXXX",
            key="auth_join_code",
        ).strip().upper()
        if inv_code_in:
            chk = auth.validate_invite_code(inv_code_in)
            if chk["ok"]:
                ev = db.get_registered_event(str(chk["invite"]["event_id"]))
                ev_title = ev["event_name"] if ev else chk["invite"]["event_id"]
                st.success(f"✅ Valid invite for **{ev_title}** (Role: `{chk['invite']['role']}`).")
            else:
                st.error(chk["error"])

        join_method = st.radio(
            "Verification Method",
            ["Email & Password", "6-Digit OTP (ntfy / Demo)"],
            horizontal=True,
            key="auth_join_method",
        )
        jc1, jc2 = st.columns(2)
        j_ident = jc1.text_input("Your Email or Phone", placeholder="arjun@event.org", key="auth_join_ident")
        j_name = jc2.text_input("Your Full Name", placeholder="e.g. Arjun Rao", key="auth_join_name")

        if join_method == "Email & Password":
            j_pw = st.text_input("Create Password (or enter existing)", type="password", key="auth_join_pw")
            j_ntfy_pw = st.text_input("Your ntfy Topic (optional, for alerts)", placeholder="e.g. crowdpulse-arjun", key="auth_join_ntfy_pw")
            if st.button("🚀 Join Event with Email & Password", type="primary", key="auth_join_pw_btn"):
                chk = auth.validate_invite_code(inv_code_in)
                if not chk["ok"]:
                    st.error(chk["error"])
                else:
                    existing_j = db.get_coordinator_account_by_identifier(normalize_identifier(j_ident))
                    if existing_j and str(existing_j.get("password_hash", "")).strip():
                        vr = auth.login_with_password(j_ident, j_pw, invite_code=inv_code_in)
                    else:
                        vr = auth.register_with_password(
                            email=j_ident,
                            password=j_pw,
                            display_name=j_name,
                            ntfy_topic=j_ntfy_pw,
                            invite_code=inv_code_in,
                        )
                    if not vr["ok"]:
                        st.error(vr["error"])
                    else:
                        st.session_state["coord_auth"] = vr["account"]
                        st.session_state["show_login"] = False
                        if vr.get("joined_event_id"):
                            st.session_state["active_event_id"] = vr["joined_event_id"]
                        st.query_params.pop("invite", None)
                        st.query_params.pop("view", None)
                        st.rerun()
                        return True
        else:
            j_ntfy = st.text_input("Your ntfy Topic (optional, for live OTP & alerts)", placeholder="e.g. crowdpulse-arjun", key="auth_join_ntfy")
            if st.button("📨 Send Join OTP", type="primary", key="auth_join_send"):
                chk = auth.validate_invite_code(inv_code_in)
                if not chk["ok"]:
                    st.error(chk["error"])
                else:
                    res = auth.request_otp(j_ident, ntfy_topic=j_ntfy, purpose="event invite join")
                    if not res["ok"]:
                        st.error(res["error"])
                    else:
                        st.session_state["auth_join_otp_meta"] = res

            jmeta = st.session_state.get("auth_join_otp_meta")
            if jmeta:
                if jmeta.get("demo_otp"):
                    st.info(f"Demo OTP for `{jmeta['identifier']}`: **`{jmeta['demo_otp']}`** *(add ntfy topic for live phone push)*")
                else:
                    st.success(jmeta["detail"])
            j_otp = st.text_input("Enter 6-Digit Join OTP", max_chars=6, key="auth_join_otp")
            if st.button("🚀 Join Event & Login", type="primary", key="auth_join_verify"):
                vr = auth.verify_otp_and_login(
                    identifier=j_ident or (jmeta["identifier"] if jmeta else ""),
                    otp_input=j_otp,
                    display_name=j_name,
                    ntfy_topic=j_ntfy,
                    invite_code=inv_code_in,
                )
                if not vr["ok"]:
                    st.error(vr["error"])
                else:
                    st.session_state["coord_auth"] = vr["account"]
                    st.session_state["show_login"] = False
                    st.session_state.pop("auth_join_otp_meta", None)
                    if vr.get("joined_event_id"):
                        st.session_state["active_event_id"] = vr["joined_event_id"]
                    st.query_params.pop("invite", None)
                    st.query_params.pop("view", None)
                    st.rerun()
                    return True
    return False


def render_event_manager_tab(
    db: CrowdDatabase,
    auth: CoordinatorAuthManager,
    coord_mgr: CoordinatorManager,
    current_user: dict[str, Any],
) -> None:
    """Render full Coordinator Event Creation, Interactive Zone/Exit Map, Camera Feeds, ntfy & Invites Hub."""
    st.subheader("🗓️ Event Control Center & Coordinator Access")
    st.caption(
        "Create an event, divide zones & place exits on the interactive map, then attach **camera feeds**, "
        "connect your **ntfy alert code**, and **invite other coordinators** via link or code."
    )

    events_df = db.list_registered_events(only_active=False)
    active_ev_id = st.session_state.get("active_event_id", "")

    ev_tab_create, ev_tab_manage = st.tabs(["➕ Register New Event", "🎛️ Manage Events, Cameras, ntfy & Invites"])

    # ================= TAB A: CREATE NEW EVENT =================
    with ev_tab_create:
        c1, c2, c3 = st.columns([1.4, 1.0, 1.0])
        ev_name = c1.text_input("Event Name *", placeholder="e.g. Ganesh Chaturthi Main Procession", key="em_name")
        ev_type = c2.selectbox("Event Type", EVENT_TYPES, index=0, key="em_type")
        ev_loc = c3.text_input("Location / Venue Address *", placeholder="e.g. Tank Bund Plaza, Hyderabad", key="em_loc")

        g1, g2, g3, g4 = st.columns([1.1, 0.9, 0.9, 0.9])
        city_pick = g1.selectbox("Quick GPS City Preset", list(CITY_PRESETS.keys()), index=1, key="em_city")
        def_lat, def_lon = CITY_PRESETS[city_pick]
        ev_lat = g2.number_input("Center Latitude", value=float(def_lat), format="%.6f", key=f"em_lat_{city_pick}")
        ev_lon = g3.number_input("Center Longitude", value=float(def_lon), format="%.6f", key=f"em_lon_{city_pick}")
        ev_rad = g4.number_input("GPS Geofence Radius (m)", min_value=50, max_value=5000, value=350, step=25, key="em_rad")

        p1, p2, p3, p4 = st.columns(4)
        ev_zones_n = int(p1.number_input("No. of Zones", min_value=2, max_value=12, value=6, step=1, key="em_nz"))
        ev_exits_n = int(p2.number_input("No. of Exits", min_value=1, max_value=8, value=3, step=1, key="em_ne"))
        ev_coords_n = int(p3.number_input("People Coordinating", min_value=1, max_value=50, value=6, step=1, key="em_nc"))
        ev_area = float(p4.number_input("Total Monitored Area (m²)", min_value=40.0, max_value=50000.0, value=240.0, step=20.0, key="em_area"))

        ev_ntfy_init = st.text_input(
            "Event ntfy Alert Topic / Code (optional — can also add right after registering)",
            placeholder="e.g. crowdpulse-ganesh-2026",
            key="em_ntfy_init",
        )
        ev_notes = st.text_area("Event Notes / Safety Instructions", placeholder="Peak hours, VIP gates, emergency assembly point...", height=70, key="em_notes")

        # Keep draft zones/exits synchronized with slider counts
        if st.session_state.get("em_draft_cfg") != (ev_zones_n, ev_exits_n, ev_area):
            st.session_state["em_draft_zones"] = generate_default_zones(ev_zones_n, total_area_m2=ev_area, num_exits=ev_exits_n)
            st.session_state["em_draft_exits"] = generate_default_exits(ev_exits_n)
            st.session_state["em_draft_cfg"] = (ev_zones_n, ev_exits_n, ev_area)

        st.markdown("#### 🗺️ Interactive Zone Division & Exit Placement Map")
        st.caption("Customize zone names, section ranges, bounds (`0.0–1.0`), area, capacities, and exit positions — the map updates live.")

        draft_zones: list[dict[str, Any]] = st.session_state["em_draft_zones"]
        draft_exits: list[dict[str, Any]] = st.session_state["em_draft_exits"]

        m_left, m_right = st.columns([1.25, 1.0])
        with m_left:
            # Editable Zone Grid Table
            z_df = pd.DataFrame(draft_zones)
            edited_z = st.data_editor(
                z_df,
                column_config={
                    "zone_id": st.column_config.TextColumn("Zone", disabled=True, width="small"),
                    "name": st.column_config.TextColumn("Zone Name", width="medium"),
                    "range_label": st.column_config.TextColumn("Range / Section", width="medium"),
                    "x1": st.column_config.NumberColumn("X1", min_value=0.0, max_value=0.95, step=0.05, format="%.2f"),
                    "y1": st.column_config.NumberColumn("Y1", min_value=0.0, max_value=0.95, step=0.05, format="%.2f"),
                    "x2": st.column_config.NumberColumn("X2", min_value=0.05, max_value=1.0, step=0.05, format="%.2f"),
                    "y2": st.column_config.NumberColumn("Y2", min_value=0.05, max_value=1.0, step=0.05, format="%.2f"),
                    "area_m2": st.column_config.NumberColumn("Area m²", min_value=6.0, max_value=10000.0, step=2.0),
                    "safe_capacity": st.column_config.NumberColumn("Safe Cap", min_value=5, max_value=5000, step=5),
                    "max_capacity": st.column_config.NumberColumn("Max Cap", min_value=10, max_value=10000, step=5),
                    "is_entry": st.column_config.CheckboxColumn("Entry"),
                    "is_exit": st.column_config.CheckboxColumn("Exit"),
                },
                hide_index=True,
                width="stretch",
                key="em_zone_editor",
            )
            st.session_state["em_draft_zones"] = edited_z.to_dict("records")

            # Editable Exit Placement Table
            ex_df = pd.DataFrame(draft_exits)
            edited_ex = st.data_editor(
                ex_df,
                column_config={
                    "exit_id": st.column_config.TextColumn("ID", disabled=True, width="small"),
                    "name": st.column_config.TextColumn("Exit Name", width="medium"),
                    "edge": st.column_config.SelectboxColumn("Side / Edge", options=list(_EDGE_POS_MAP.keys())),
                    "x": st.column_config.NumberColumn("Map X", min_value=0.02, max_value=0.98, step=0.04, format="%.2f"),
                    "y": st.column_config.NumberColumn("Map Y", min_value=0.02, max_value=0.98, step=0.04, format="%.2f"),
                },
                hide_index=True,
                width="stretch",
                key="em_exit_editor",
            )
            st.session_state["em_draft_exits"] = edited_ex.to_dict("records")

        with m_right:
            st.plotly_chart(
                plot_event_zone_map(
                    st.session_state["em_draft_zones"],
                    st.session_state["em_draft_exits"],
                    title=ev_name.strip() or "New Event Layout Preview",
                ),
                width="stretch",
                key="em_preview_zone_map",
            )
            render_gps_geofence_map(ev_lat, ev_lon, float(ev_rad), ev_name.strip() or "Event Location")

        if st.button("✅ Register Event & Configure Cameras / ntfy", type="primary", width="stretch", key="em_create_btn"):
            if not ev_name.strip() or not ev_loc.strip():
                st.error("Please enter both **Event Name** and **Location**.")
            else:
                new_eid = f"EV-{uuid.uuid4().hex[:6].upper()}"
                clean_ntfy = normalize_ntfy_topic(ev_ntfy_init)
                zones_clean = st.session_state["em_draft_zones"]
                exits_clean = st.session_state["em_draft_exits"]
                rec = {
                    "event_id": new_eid,
                    "event_name": ev_name.strip(),
                    "event_type": ev_type,
                    "location_label": ev_loc.strip(),
                    "venue_id": f"ev_{new_eid}",
                    "center_lat": float(ev_lat),
                    "center_lon": float(ev_lon),
                    "radius_m": float(ev_rad),
                    "num_zones": len(zones_clean),
                    "num_exits": len(exits_clean),
                    "num_coordinators": int(ev_coords_n),
                    "zones_json": zones_clean,
                    "exits_json": exits_clean,
                    "camera_feeds_json": [],
                    "ntfy_topic": clean_ntfy,
                    "owner_account_id": str(current_user.get("account_id", "")),
                    "notes": ev_notes.strip(),
                    "status": "ACTIVE",
                    "active": 1,
                }
                db.upsert_registered_event(rec)
                # Wire event ntfy topic into coordinator alert engine right away if provided
                if clean_ntfy:
                    coord_mgr.register_device(
                        name=f"{ev_name.strip()[:20]} Alert Hub",
                        role="Event Lead",
                        zone_id=str(zones_clean[0]["zone_id"]),
                        device_label=f"ntfy:{clean_ntfy}",
                        channel="ntfy",
                        endpoint=f"https://ntfy.sh/{clean_ntfy}",
                        min_severity="WATCH",
                    )
                st.session_state["active_event_id"] = new_eid
                st.session_state["em_selected_event"] = new_eid
                st.success(
                    f"🎉 Event **{ev_name.strip()}** (`{new_eid}`) registered & activated! "
                    "Switch to **Manage Events, Cameras, ntfy & Invites** tab to add camera feeds, connect ntfy alerts, and invite coordinators."
                )
                st.rerun()

    # ================= TAB B: MANAGE EVENTS, CAMERAS, NTFY & INVITES =================
    with ev_tab_manage:
        if events_df.empty:
            st.info("No events registered yet. Use **➕ Register New Event** to create your first event.")
            return

        ev_ids = events_df["event_id"].tolist()
        default_sel = st.session_state.get("em_selected_event") or active_ev_id or ev_ids[0]
        if default_sel not in ev_ids:
            default_sel = ev_ids[0]

        sel_eid = st.selectbox(
            "Select Event to Control",
            ev_ids,
            index=ev_ids.index(default_sel),
            format_func=lambda eid: (
                f"{'🟢 [LIVE] ' if eid == active_ev_id else ''}"
                f"{events_df.loc[events_df['event_id'] == eid, 'event_name'].iloc[0]} ({eid})"
            ),
            key="em_manage_sel",
        )
        ev = db.get_registered_event(sel_eid)
        if not ev:
            return
        zones_list = _safe_json_list(ev.get("zones_json")) or generate_default_zones(int(ev.get("num_zones", 6) or 6))
        exits_list = _safe_json_list(ev.get("exits_json")) or generate_default_exits(int(ev.get("num_exits", 2) or 2))
        cams_list = _safe_json_list(ev.get("camera_feeds_json"))

        # Top KPI summary
        ek1, ek2, ek3, ek4 = st.columns(4)
        ek1.markdown(kpi_card("Event Type", str(ev.get("event_type", "Festival")), str(ev.get("location_label", ""))[:26], "#00E5FF"), unsafe_allow_html=True)
        ek2.markdown(kpi_card("Zones / Exits", f"{len(zones_list)} / {len(exits_list)}", f"{int(ev.get('num_coordinators', 4))} coordinators", "#10B981"), unsafe_allow_html=True)
        ek3.markdown(kpi_card("Camera Feeds", f"{len(cams_list)}", "Linked to event zones", "#3B82F6"), unsafe_allow_html=True)
        ek4.markdown(
            kpi_card(
                "ntfy Alert Topic",
                str(ev.get("ntfy_topic", "") or "Not Set")[:16],
                "Live push connected" if ev.get("ntfy_topic") else "Add code below",
                "#10B981" if ev.get("ntfy_topic") else "#F59E0B",
            ),
            unsafe_allow_html=True,
        )

        act1, act2, act3 = st.columns([1.4, 1.0, 1.0])
        if act1.button("▶️ Load Event into Live Command Center", type="primary", width="stretch", key=f"em_act_{sel_eid}"):
            st.session_state["active_event_id"] = sel_eid
            st.session_state["sim_obj"] = None
            st.session_state["pipeline"] = None
            st.session_state["last_result"] = None
            st.session_state["timeline"] = []
            st.session_state["zone_timeline"] = {}
            st.toast(f"Activated {ev['event_name']} in Live Command Center!")
            st.rerun()
        if act2.button("🔄 Use Built-in Venue Preset", width="stretch", disabled=(not active_ev_id), key=f"em_clr_{sel_eid}"):
            st.session_state["active_event_id"] = ""
            st.session_state["sim_obj"] = None
            st.session_state["pipeline"] = None
            st.session_state["last_result"] = None
            st.rerun()
        if act3.button("🗑️ Delete Event", width="stretch", key=f"em_del_{sel_eid}"):
            db.delete_registered_event(sel_eid)
            if active_ev_id == sel_eid:
                st.session_state["active_event_id"] = ""
            st.rerun()

        st.plotly_chart(plot_event_zone_map(zones_list, exits_list, title=f"{ev['event_name']} — Active Zone & Exit Map"), width="stretch", key=f"em_map_{sel_eid}")

        st.markdown("---")
        # POST-REGISTRATION PANEL 1: ntfy Code + Test Alert
        n_col1, n_col2 = st.columns([1.4, 1.0])
        with n_col1:
            st.markdown("#### 🔔 ntfy Alert Code / Topic")
            new_ntfy = st.text_input(
                "ntfy Topic (subscribe to this name in the free ntfy mobile app)",
                value=str(ev.get("ntfy_topic", "")),
                placeholder="e.g. crowdpulse-temple-east-2026",
                key=f"em_ntfy_val_{sel_eid}",
            )
            nb1, nb2 = st.columns(2)
            if nb1.button("💾 Save ntfy Topic", type="primary", width="stretch", key=f"em_ntfy_save_{sel_eid}"):
                clean_t = normalize_ntfy_topic(new_ntfy)
                db.update_registered_event_fields(sel_eid, ntfy_topic=clean_t)
                if clean_t:
                    # Ensure an enabled coordinator device exists for every zone so zone breaches route directly to ntfy
                    existing_coords = db.list_coordinators()
                    existing_ep = set(existing_coords["endpoint"].astype(str).tolist()) if (not existing_coords.empty and "endpoint" in existing_coords.columns) else set()
                    full_ep = f"https://ntfy.sh/{clean_t}"
                    for z in zones_list:
                        zid = str(z["zone_id"])
                        already_for_z = (
                            not existing_coords.empty
                            and any(
                                str(r["zone_id"]) == zid and str(r["endpoint"]) == full_ep
                                for _, r in existing_coords.iterrows()
                            )
                        )
                        if not already_for_z:
                            coord_mgr.register_device(
                                name=f"{ev['event_name'][:18]} ({zid})",
                                role="Event Alert Hub",
                                zone_id=zid,
                                device_label=f"ntfy:{clean_t}",
                                channel="ntfy",
                                endpoint=full_ep,
                                min_severity="WATCH",
                            )
                st.success(f"Saved ntfy topic **`{clean_t}`** and linked alerts for all {len(zones_list)} zones!")
                st.rerun()
            if nb2.button("🔔 Send Test Alert to ntfy", width="stretch", key=f"em_ntfy_test_{sel_eid}"):
                clean_t = normalize_ntfy_topic(new_ntfy or str(ev.get("ntfy_topic", "")))
                if not clean_t:
                    st.error("Enter an ntfy topic first.")
                else:
                    status, code, ms, detail = CoordinatorManager._send_over_channel(
                        channel="ntfy",
                        endpoint=f"https://ntfy.sh/{clean_t}",
                        title=f"CrowdPulse Event Alert · {ev['event_name']}",
                        body=(
                            f"Test alert from CrowdPulse ({ev['event_id']}).\n"
                            f"Type: {ev.get('event_type', 'Event')} | Location: {ev.get('location_label', '')}\n"
                            f"Zones: {len(zones_list)} | Exits: {len(exits_list)} — live alerts are wired to ntfy!"
                        ),
                        severity="WARNING",
                        payload={"event_id": sel_eid, "type": "TEST"},
                    )
                    if status == "DELIVERED":
                        st.success(f"✅ Sent to `https://ntfy.sh/{clean_t}` (HTTP {code}, {ms:.0f} ms)!")
                    else:
                        st.warning(f"ntfy returned `{status}`: {detail}")

        with n_col2:
            st.markdown("#### 📷 Add Camera Feed to Event")
            with st.form(f"em_cam_form_{sel_eid}", clear_on_submit=True):
                cam_name = st.text_input("Camera Label", placeholder="e.g. Gate 1 Overhead RTSP")
                cam_zone = st.selectbox("Assign to Zone", [str(z["zone_id"]) for z in zones_list], key=f"em_cz_{sel_eid}")
                cam_url = st.text_input("Stream URL / Webcam Index / Clip", placeholder="rtsp://... or 0 or real_concourse_cctv.mp4")
                cam_cap = st.number_input("Zone Camera Capacity", min_value=10, max_value=5000, value=60, step=10)
                if st.form_submit_button("➕ Add Camera Feed", type="primary", width="stretch"):
                    if not cam_name.strip():
                        st.error("Enter a camera label.")
                    else:
                        cam_id = f"CAM-{uuid.uuid4().hex[:5].upper()}"
                        cams_list.append(
                            {
                                "cam_id": cam_id,
                                "name": cam_name.strip(),
                                "zone_id": cam_zone,
                                "stream_url": cam_url.strip() or "0",
                                "capacity": int(cam_cap),
                                "added_at": datetime.now(timezone.utc).isoformat(),
                            }
                        )
                        db.update_registered_event_fields(sel_eid, camera_feeds_json=cams_list)
                        db.upsert_location(
                            {
                                "location_id": cam_id,
                                "name": f"{ev['event_name'][:14]} · {cam_name.strip()}",
                                "zone_id": cam_zone,
                                "max_capacity": int(cam_cap),
                                "baseline_occupancy": 0,
                                "video_source": cam_url.strip() or "0",
                                "camera_status": "ONLINE",
                            }
                        )
                        st.success(f"Added camera **`{cam_id}`** ({cam_name.strip()}) on zone **`{cam_zone}`**!")
                        st.rerun()

        if cams_list:
            st.markdown("**Linked Camera Feeds**")
            st.dataframe(pd.DataFrame(cams_list), width="stretch", hide_index=True)

        st.markdown("---")
        # POST-REGISTRATION PANEL 2: Coordinator Invite Code & Shareable Link
        st.markdown("#### 🔗 Invite Other Coordinators (Code or Shareable Link)")
        ic1, ic2, ic3, ic4 = st.columns([1.0, 0.9, 0.9, 1.2])
        inv_role = ic1.selectbox("Invited Role", ["COORDINATOR", "OWNER"], key=f"em_inv_role_{sel_eid}")
        inv_max = int(ic2.number_input("Max Uses", 1, 100, 10, key=f"em_inv_max_{sel_eid}"))
        inv_hrs = int(ic3.number_input("Valid Hours", 1, 720, 72, key=f"em_inv_hrs_{sel_eid}"))
        if ic4.button("🎟️ Generate Invite Code & Link", type="primary", width="stretch", key=f"em_inv_gen_{sel_eid}"):
            inv = auth.create_invite(
                event_id=sel_eid,
                created_by=str(current_user.get("identifier", "owner")),
                role=inv_role,
                max_uses=inv_max,
                valid_hours=inv_hrs,
            )
            st.session_state["em_last_invite"] = inv

        last_inv = st.session_state.get("em_last_invite")
        if last_inv and last_inv.get("event_id") == sel_eid:
            st.success(f"Invite ready! Share this **code** or **link** with your team:")
            il1, il2 = st.columns([1.0, 2.0])
            il1.code(last_inv["invite_code"], language=None)
            il2.code(last_inv["invite_link"], language=None)

        invs_df = db.list_event_invites(event_id=sel_eid)
        if not invs_df.empty:
            invs_show = invs_df[["invite_code", "role", "uses", "max_uses", "active", "expires_at"]].copy()
            invs_show["link"] = invs_show["invite_code"].apply(build_invite_link)
            st.dataframe(invs_show, width="stretch", hide_index=True)
            rv1, rv2 = st.columns([2, 1])
            rv_pick = rv1.selectbox("Revoke Invite Code", invs_df["invite_code"].tolist(), key=f"em_rv_{sel_eid}")
            if rv2.button("🚫 Revoke", width="stretch", key=f"em_rv_btn_{sel_eid}"):
                db.revoke_event_invite(rv_pick)
                st.rerun()

        joined_df = db.list_coordinator_accounts(event_id=sel_eid)
        if not joined_df.empty:
            st.markdown("**Active Coordinator Accounts Joined to This Event**")
            st.dataframe(
                joined_df[["display_name", "identifier", "role", "ntfy_topic", "last_login_at"]],
                width="stretch",
                hide_index=True,
            )
