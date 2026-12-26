"""Citizen's Eye — Zero-Info, Mobile-First Crowd Safety & Safer-Exit Guide.

Design principles:
  - ZERO personal info required for citizens (no name, phone, role, camera form,
    zone picker, or technical jargon).
  - Opens directly to a sleek Camera / Photo / Video interface (auto-enhances blurry
    or low-resolution frames and shows full-frame Free Space % vs Stampede Risk %).
  - Reads the citizen's browser GPS automatically (`navigator.geolocation`) and
    checks registered event geofences in SQLite:
      * Registered event  -> Shows Event Name, Auto-Detected Zone, Crowd Density,
                             Simple Risk Level, Stampede Risk %, and Best Safer Exits.
      * Unregistered spot -> Clearly notes location is unregistered and shows
                             Crowd Risk Level, Stampede Risk %, People Count & Safety Advice
                             (never invents fake zones or fake exits!).
  - Keeps Organizer / Coordinator tools (Event GPS Registration, Mobile Camera Registry,
    and Blind-Spot Reports Feed) cleanly separated inside "Coordinator Mode".
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Optional
import uuid

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from config.settings import SAMPLES_DIR, UPLOADS_DIR
from config.venues import get_venue_presets
from core.database import CrowdDatabase
from core.mobile_field import (
    MobileAnalysisResult,
    MobileCrowdAnalyzer,
    compute_safer_exits_for_zone,
    estimate_zone_from_gps,
    submit_blind_spot_report,
)
from core.ui_helpers import kpi_card


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _decode_bgr(uploaded) -> np.ndarray | None:
    if uploaded is None:
        return None
    raw = uploaded.getvalue()
    if not raw:
        return None
    buf = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def _read_gps_from_query() -> tuple[Optional[float], Optional[float]]:
    try:
        lat_s = st.query_params.get("lat")
        lon_s = st.query_params.get("lon")
        if lat_s is not None and lon_s is not None:
            lat, lon = float(lat_s), float(lon_s)
            if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
                return lat, lon
    except Exception:
        pass
    return None, None


def _render_gps_button_widget(current_view: str = "citizen") -> None:
    """Compact touch-friendly browser GPS button that passes lat/lon back via URL query params."""
    # Note: Streamlit components iframe uses window.parent (top) navigation with HTTPS geolocation permission.
    components.html(
        f"""
        <!doctype html>
        <html>
        <body style="margin:0;padding:0;background:transparent;font-family:Inter,system-ui,sans-serif;">
          <div style="display:flex;gap:8px;align-items:center;">
            <button id="cp-gps-btn"
              style="flex:1;min-height:44px;border-radius:12px;border:1px solid rgba(0,229,255,0.55);
                     background:linear-gradient(135deg,rgba(0,229,255,0.18),rgba(59,130,246,0.16));
                     color:#F8FAFC;font-weight:700;font-size:14px;cursor:pointer;
                     display:flex;align-items:center;justify-content:center;gap:8px;">
              📍 Detect My Location (GPS)
            </button>
          </div>
          <div id="cp-gps-msg" style="font-size:11px;color:#94A3B8;margin-top:4px;text-align:center;"></div>
          <script>
            const btn = document.getElementById('cp-gps-btn');
            const msg = document.getElementById('cp-gps-msg');
            btn.addEventListener('click', () => {{
              if (!navigator.geolocation) {{
                msg.textContent = 'GPS not supported in this browser.';
                return;
              }}
              btn.textContent = '⏳ Getting GPS location...';
              btn.disabled = true;
              navigator.geolocation.getCurrentPosition(
                (pos) => {{
                  const lat = pos.coords.latitude.toFixed(6);
                  const lon = pos.coords.longitude.toFixed(6);
                  msg.textContent = 'Got GPS: ' + lat + ', ' + lon + ' — updating...';
                  try {{
                    const url = new URL(window.parent.location.href);
                    url.searchParams.set('view', '{current_view}');
                    url.searchParams.set('lat', lat);
                    url.searchParams.set('lon', lon);
                    window.parent.location.href = url.toString();
                  }} catch (e) {{
                    msg.textContent = 'GPS ready: ' + lat + ', ' + lon + ' (allow redirect to apply).';
                    btn.textContent = '📍 ' + lat + ', ' + lon;
                    btn.disabled = false;
                  }}
                }},
                (err) => {{
                  msg.textContent = 'Location access denied or unavailable (' + err.message + '). You can still check crowd risk!';
                  btn.textContent = '📍 Try GPS Again';
                  btn.disabled = false;
                }},
                {{ enableHighAccuracy: true, timeout: 10000, maximumAge: 30000 }}
              );
            }});
          </script>
        </body>
        </html>
        """,
        height=68,
    )


def _render_citizen_results(
    analysis: MobileAnalysisResult,
    matched_event: Optional[dict[str, Any]],
    matched_zone: Any,
    safer_exits: list[dict[str, Any]],
    gps_coords: tuple[Optional[float], Optional[float]],
) -> None:
    """Render ultra-clear, plain-English crowd risk, stampede %, and safer exits for everyday citizens."""
    col = analysis.safety_color
    emoji = "🟢" if analysis.plain_risk_label == "Safe" else ("🟡" if analysis.plain_risk_label == "Moderate" else ("🟠" if analysis.plain_risk_label == "High Risk" else "🔴"))
    stampede_int = int(round(analysis.stampede_risk_pct))

    # 1. Hero Risk Verdict Banner (readable at a glance in an emergency)
    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,{col}26,{col}12);border:2px solid {col};
                    border-radius:16px;padding:16px 18px;margin:8px 0 12px 0;">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
            <div style="font-size:1.35rem;font-weight:800;color:#F8FAFC;">
              {emoji} {_esc(analysis.plain_risk_label.upper())}
            </div>
            <div style="font-size:0.95rem;font-weight:700;color:{col};
                        background:rgba(7,11,20,0.65);border:1px solid {col}88;
                        border-radius:999px;padding:4px 12px;">
              Stampede Risk: {stampede_int}%
            </div>
          </div>
          <div style="background:rgba(15,23,42,0.85);border-radius:999px;height:12px;margin:12px 0 10px 0;overflow:hidden;">
            <div style="width:{max(4, min(100, stampede_int))}%;height:100%;background:{col};border-radius:999px;"></div>
          </div>
          <div style="font-size:0.95rem;color:#F1F5F9;line-height:1.45;">
            {_esc(analysis.plain_advice)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Clean 4-stat plain-English summary (highlights FULL-FRAME Free Space %!)
    free_int = int(round(analysis.free_area_pct))
    occ_int = int(round(analysis.occupied_area_pct))
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi_card("People Seen", f"{analysis.peak_count}", "Humans only", "#00E5FF"), unsafe_allow_html=True)
    m2.markdown(kpi_card("Free Space", f"{free_int}%", f"{occ_int}% occupied", "#10B981" if free_int >= 72 else ("#F59E0B" if free_int >= 55 else "#EF4444")), unsafe_allow_html=True)
    m3.markdown(kpi_card("Crowd Feel", analysis.crowd_feel, "Full area view", col), unsafe_allow_html=True)
    m4.markdown(kpi_card("Stampede Risk", f"{stampede_int}%", analysis.plain_risk_label, col), unsafe_allow_html=True)

    # Stacked Free Space vs Crowd Occupied bar across the full frame
    st.markdown(
        f"""
        <div style="background:#0F172A;border:1px solid #1E293B;border-radius:12px;padding:10px 14px;margin-top:8px;">
          <div style="display:flex;justify-content:space-between;font-size:0.80rem;color:#CBD5E1;margin-bottom:5px;">
            <span>👥 Crowd Occupied: <strong style="color:{col};">{occ_int}%</strong></span>
            <span>🟢 Free Open Space: <strong style="color:#10B981;">{free_int}%</strong></span>
          </div>
          <div style="display:flex;height:11px;border-radius:999px;overflow:hidden;background:#1E293B;">
            <div style="width:{max(2 if analysis.peak_count > 0 else 0, min(100, occ_int))}%;background:{col};"></div>
            <div style="flex:1;background:rgba(16,185,129,0.55);"></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if analysis.was_enhanced:
        st.caption(f"✨ **Auto-enhanced blurry/low-res frame** for better accuracy ({_esc(analysis.enhanced_note)})")
    st.caption(
        f"📐 **Camera Angle:** `{analysis.camera_view_type}` (~{analysis.camera_angle_deg:.0f}°) "
        f"• **Walkable Free Space:** `{analysis.free_area_pct:.0f}%`"
        + (f" *(raw frame: {analysis.raw_free_area_pct:.0f}%, horizon trimmed at {int(analysis.horizon_y_frac * 100)}%)*" if analysis.horizon_y_frac >= 0.05 else "")
    )

    # 3. Event / Zone & Safer Exits — ONLY when inside a GPS-matched registered event!
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    if matched_event is not None and matched_zone is not None:
        st.markdown(
            f"""
            <div style="background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.45);
                        border-radius:12px;padding:10px 14px;margin-bottom:10px;font-size:0.88rem;color:#E2E8F0;">
              📍 <strong>{_esc(matched_event['event_name'])}</strong> &nbsp;·&nbsp;
              Auto-Detected Zone: <strong>{_esc(matched_zone.name)} ({_esc(matched_zone.zone_id)})</strong>
              <span style="color:#94A3B8;font-size:0.78rem;"> (~{float(matched_event.get('distance_m', 0)):.0f} m from center)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if safer_exits:
            st.markdown("#### 🚪 Best Safer Exits Near You")
            for idx, ex in enumerate(safer_exits, start=1):
                badge = "BEST EXIT" if idx == 1 else f"OPTION {idx}"
                ec = ex["color"]
                st.markdown(
                    f"""
                    <div style="background:#0F172A;border:1px solid {ec}66;border-left:5px solid {ec};
                                border-radius:12px;padding:11px 14px;margin-bottom:8px;">
                      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                        <strong style="color:#F8FAFC;font-size:1rem;">{_esc(ex['exit_name'])}</strong>
                        <span style="font-size:0.72rem;font-weight:700;color:{ec};background:{ec}22;
                                     border:1px solid {ec}66;border-radius:999px;padding:2px 9px;">{badge} · {_esc(ex['status'])}</span>
                      </div>
                      <div style="font-size:0.85rem;color:#CBD5E1;margin-top:4px;">
                        🧭 Walk <strong>{_esc(ex['direction'])}</strong> (~{int(ex['distance_m'])} m)
                      </div>
                      <div style="font-size:0.78rem;color:#94A3B8;margin-top:2px;">
                        Path: {_esc(ex['path_names'])}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    else:
        gps_note = (
            f"GPS ({gps_coords[0]:.4f}, {gps_coords[1]:.4f}) is not inside a registered event."
            if gps_coords[0] is not None and gps_coords[1] is not None
            else "Location not shared yet — showing crowd risk & stampede % only."
        )
        st.markdown(
            f"""
            <div style="background:rgba(59,130,246,0.10);border:1px solid rgba(59,130,246,0.40);
                        border-radius:12px;padding:10px 14px;margin-bottom:10px;font-size:0.86rem;color:#CBD5E1;">
              ℹ️ <strong>Unregistered Location:</strong> {_esc(gps_note)}<br>
              Zone maps and exit directions are shown automatically for registered events. For now, use the
              <strong>Free Space ({free_int}%)</strong> &amp; <strong>Stampede Risk ({stampede_int}%)</strong> above and stay near open spaces or visible exit signs.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4. Annotated Photo (perspective-aware free-space heatmap + crisp human boxes)
    st.image(
        cv2.cvtColor(analysis.annotated_bgr, cv2.COLOR_BGR2RGB),
        caption=(
            f"Detected {analysis.peak_count} people • {analysis.camera_view_type} (~{analysis.camera_angle_deg:.0f}°) • Free Space: {free_int}%"
            + (" • Auto-enhanced sharpness" if analysis.was_enhanced else "")
            + (f" • Ignored {analysis.excluded_systems} screen(s)" if analysis.excluded_systems > 0 else "")
        ),
        width="stretch",
    )

    with st.expander("Technical details", expanded=False):
        st.write(
            f"- **Detector engine:** `{analysis.detector_backend}`\n"
            f"- **Analysis speed:** `{analysis.latency_ms:.0f} ms` ({analysis.frames_analyzed} frame(s))\n"
            f"- **Camera angle:** `{analysis.camera_view_type}` (~`{analysis.camera_angle_deg:.1f}°`, horizon `{analysis.horizon_y_frac:.2f}`)\n"
            f"- **Walkable free space:** `{analysis.occupied_area_pct:.1f}%` occupied / `{analysis.free_area_pct:.1f}%` free (raw frame free: `{analysis.raw_free_area_pct:.1f}%`)\n"
            f"- **Inferred density:** `{analysis.density_ppm2:.2f} p/m²` | **Clustering:** `{int(round(analysis.clustering_pressure * 100))}%`\n"
            f"- **Sharpness (Laplacian):** `{analysis.blur_score_before:.0f}` → `{analysis.blur_score_after:.0f}` (`enhanced={analysis.was_enhanced}`)\n"
            f"- **Adaptive tiling:** `{analysis.tiled_used}` | **Flip TTA:** `{analysis.tta_used}` | **Head rescue:** `{analysis.head_rescue_used}` | **Screens filtered:** `{analysis.excluded_systems}`\n"
            f"- **Privacy:** 100% anonymous — no name, no phone, no facial data stored."
        )


def render_mobile_field_tab(
    db: CrowdDatabase,
    coord_mgr: Any,
    venue: Any,
    analyzer: MobileCrowdAnalyzer,
    session_id: str = "citizen_eye",
    live_zone_reports: Optional[dict[str, Any]] = None,
    closed_zones: Optional[set[str]] = None,
    standalone_citizen: bool = False,
) -> None:
    """Render the Citizen's Eye (zero-info, GPS-aware, camera-angle-aware) UI + clean Coordinator Mode."""
    from core.event_manager import build_venue_from_event

    presets = get_venue_presets()
    gps_lat, gps_lon = _read_gps_from_query()
    matched_event = db.match_event_by_gps(gps_lat, gps_lon) if (gps_lat is not None and gps_lon is not None) else None

    active_venue = venue
    matched_zone = None
    if matched_event is not None:
        ev_vid = str(matched_event.get("venue_id", ""))
        if ev_vid in presets:
            active_venue = presets[ev_vid]
        elif matched_event.get("zones_json"):
            active_venue = build_venue_from_event(matched_event)
        matched_zone = estimate_zone_from_gps(matched_event, active_venue, gps_lat, gps_lon)  # type: ignore[arg-type]

    # Touch-friendly CSS tweaks scoped cleanly for Citizen's Eye
    st.markdown(
        """
        <style>
          .ce-hero {
            background: linear-gradient(135deg, rgba(0,229,255,0.13), rgba(16,185,129,0.10));
            border: 1px solid rgba(0,229,255,0.38);
            border-radius: 16px;
            padding: 12px 16px;
            margin-bottom: 10px;
          }
          .stButton > button { min-height: 46px; border-radius: 12px; font-weight: 700; }
        </style>
        <div class="ce-hero">
          <div style="font-size:1.25rem;font-weight:800;color:#F8FAFC;">
            👁️ Citizen's Eye <span style="font-size:0.75rem;color:#10B981;font-weight:700;margin-left:6px;">● NO SIGN-IN · ANONYMOUS</span>
          </div>
          <div style="font-size:0.86rem;color:#CBD5E1;margin-top:2px;">
            Point your camera or upload a photo to instantly check crowd risk, stampede chance &amp; safer exits.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if standalone_citizen:
        tab_eye = st.container()
        tab_coord_mode = None
    else:
        tab_eye, tab_coord_mode = st.tabs(["👁️ Citizen's Eye", "🛠️ Coordinator Mode"])

    # ======================== TAB 1: CITIZEN'S EYE (ZERO PERSONAL INFO) ========================
    with tab_eye:
        # Auto-GPS bar (no manual dropdowns or forms!)
        g_col1, g_col2 = st.columns([1.2, 1.3])
        with g_col1:
            _render_gps_button_widget(current_view="citizen" if standalone_citizen else "citizen")
        with g_col2:
            if matched_event is not None and matched_zone is not None:
                st.success(f"📍 **{_esc(matched_event['event_name'])}** — Zone: **{_esc(matched_zone.name)} ({_esc(matched_zone.zone_id)})**")
            elif gps_lat is not None and gps_lon is not None:
                st.info(f"📍 GPS detected (`{gps_lat:.4f}, {gps_lon:.4f}`) — **Unregistered Location** (showing risk & stampede % only)")
            else:
                st.caption("📍 Tap **Detect My Location (GPS)** for auto zone & exit guidance — or skip to check crowd risk right away.")

        # Home page live crowd feed (real Google Drive footage with AI boxes, angle & free-space heatmap)
        _drive_live_mp4 = SAMPLES_DIR / "drive_live_feed.mp4"
        if standalone_citizen and _drive_live_mp4.exists():
            with st.expander("📡 Live Crowd Feed (Google Drive CCTV Reel — AI Active)", expanded=True):
                st.video(str(_drive_live_mp4), format="video/mp4", autoplay=True, muted=True, loop=True)
                st.caption("Real crowd footage from your Google Drive dataset (*Street Parade · Concert · Auditorium · Indoor Market*) with live human detection, camera-angle estimation, free-space heatmap & Stampede Risk %.")

        # Clean capture interface
        cap_mode = st.radio(
            "Camera / Upload",
            ["📷 Open Camera", "🖼️ Upload Photo", "🎥 Upload Video", "🧪 Try Sample"],
            horizontal=True,
            label_visibility="collapsed",
            key="ce_cap_mode",
        )

        cam_photo = None
        up_photo = None
        up_video = None
        sample_bgr = None

        if cap_mode == "📷 Open Camera":
            st.caption("Tap **Take Photo** — flip to your **rear camera** on mobile to point at the crowd.")
            cam_photo = st.camera_input("Citizen's Eye Camera", label_visibility="collapsed", key="ce_camera")
        elif cap_mode == "🖼️ Upload Photo":
            up_photo = st.file_uploader("Choose a crowd photo", type=["jpg", "jpeg", "png", "webp"], key="ce_up_photo")
        elif cap_mode == "🎥 Upload Video":
            up_video = st.file_uploader("Choose a short crowd video", type=["mp4", "mov", "avi", "mkv", "webm"], key="ce_up_video")
        else:
            _drive_img = Path("data/outputs/drive_sample_frame.jpg")
            _concourse_mp4 = SAMPLES_DIR / "real_concourse_cctv.mp4"
            _sample_opts = []
            if _drive_img.exists():
                _sample_opts.append("Drive Feed — Street Parade")
            if _concourse_mp4.exists():
                _sample_opts.append("Concourse CCTV")
            if _sample_opts:
                _pick_s = st.radio("Sample Frame", _sample_opts, horizontal=True, label_visibility="collapsed", key="ce_sample_pick")
                if _pick_s == "Drive Feed — Street Parade":
                    sample_bgr = cv2.imread(str(_drive_img))
                    st.caption("Loaded real Street Parade frame from your Google Drive live feed.")
                else:
                    cap = cv2.VideoCapture(str(_concourse_mp4))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
                    ok, sf = cap.read()
                    cap.release()
                    if ok:
                        sample_bgr = sf
                        st.caption("Sample real concourse crowd frame loaded.")

        # Clean accuracy option (Zoom removed — full-frame analysis with automatic blur enhancement is far more accurate!)
        dense_heads = st.checkbox(
            "Dense / Overhead Crowd Mode",
            value=False,
            key="ce_dense_heads",
            help="Adds head detection for packed or overhead crowds. (Blurry/low-res photos and videos are automatically enhanced, and screens/TVs are filtered out automatically.)",
        )

        analyze_clicked = st.button("🔍 Check Crowd Safety Now", type="primary", width="stretch", key="ce_analyze_btn")

        if analyze_clicked:
            result: Optional[MobileAnalysisResult] = None
            try:
                if cap_mode == "📷 Open Camera":
                    if cam_photo is None:
                        st.warning("Tap **Take Photo** first.")
                    else:
                        img = _decode_bgr(cam_photo)
                        if img is not None:
                            with st.spinner("Enhancing clarity & analyzing full-area crowd risk..."):
                                result = analyzer.analyze_image(img, est_area_m2=25.0, area_label="Citizen's Eye", dense_head_assist=dense_heads)
                elif cap_mode == "🖼️ Upload Photo":
                    if up_photo is None:
                        st.warning("Please upload a photo first.")
                    else:
                        img = _decode_bgr(up_photo)
                        if img is not None:
                            with st.spinner("Enhancing clarity & analyzing full-area crowd risk..."):
                                result = analyzer.analyze_image(img, est_area_m2=25.0, area_label="Citizen's Eye", dense_head_assist=dense_heads)
                elif cap_mode == "🎥 Upload Video":
                    if up_video is None:
                        st.warning("Please upload a short video first.")
                    else:
                        tmp_v = UPLOADS_DIR / f"ce_{uuid.uuid4().hex[:6]}_{up_video.name}"
                        tmp_v.write_bytes(up_video.getvalue())
                        with st.spinner("Scanning video frames & computing free-area risk..."):
                            result = analyzer.analyze_video_file(tmp_v, est_area_m2=25.0, area_label="Citizen's Eye", max_samples=12, dense_head_assist=dense_heads)
                        tmp_v.unlink(missing_ok=True)
                elif sample_bgr is not None:
                    with st.spinner("Checking sample crowd frame..."):
                        result = analyzer.analyze_image(sample_bgr, est_area_m2=25.0, area_label="Citizen's Eye", dense_head_assist=dense_heads)
            except Exception as exc:
                st.error(f"Could not analyze media: {exc}")

            if result is not None:
                st.session_state["ce_last_result"] = result

        last_res: Optional[MobileAnalysisResult] = st.session_state.get("ce_last_result")
        if last_res is not None:
            exits_list = (
                compute_safer_exits_for_zone(
                    active_venue,
                    matched_zone.zone_id,
                    zone_reports=live_zone_reports if (matched_event and matched_event["venue_id"] == venue.venue_id) else None,
                    closed_zones=closed_zones,
                    top_k=3,
                )
                if (matched_event is not None and matched_zone is not None)
                else []
            )
            _render_citizen_results(
                analysis=last_res,
                matched_event=matched_event,
                matched_zone=matched_zone,
                safer_exits=exits_list,
                gps_coords=(gps_lat, gps_lon),
            )
        else:
            st.info("No sign-in or details needed — just take a photo or upload an image above and tap **Check Crowd Safety Now**.")

    # ======================== TAB 2: COORDINATOR MODE (ORGANIZERS ONLY) ========================
    if tab_coord_mode is None:
        return
    with tab_coord_mode:
        st.caption("Organizer tools — citizens do **not** need this section.")
        sub_ev, sub_cam, sub_feed, sub_link = st.tabs(["📍 Event GPS Geofences", "📷 Field Cameras", "📡 Field Reports", "📲 Share Link"])

        with sub_ev:
            st.markdown("##### Register an Event GPS Area (Enables Auto Zone & Safer Exits for Citizens)")
            with st.form("reg_event_gps_form", clear_on_submit=True):
                ec1, ec2 = st.columns(2)
                ev_name = ec1.text_input("Event Name *", placeholder="e.g., Hyderabad Tech Fest 2026")
                ev_vid = ec2.selectbox("Venue Layout / Zone Map", list(presets.keys()), format_func=lambda k: presets[k].name)
                ec3, ec4, ec5 = st.columns(3)
                ev_lat = ec3.text_input("Center Latitude *", value=f"{gps_lat:.6f}" if gps_lat is not None else "", placeholder="17.385044")
                ev_lon = ec4.text_input("Center Longitude *", value=f"{gps_lon:.6f}" if gps_lon is not None else "", placeholder="78.486671")
                ev_rad = ec5.number_input("Geofence Radius (m)", min_value=50.0, max_value=5000.0, value=300.0, step=50.0)
                ev_notes = st.text_input("Notes (optional)", placeholder="Main gates open 9 AM–10 PM")
                if st.form_submit_button("Save Event GPS Geofence", type="primary"):
                    if not ev_name.strip() or not ev_lat.strip() or not ev_lon.strip():
                        st.error("Event Name, Latitude, and Longitude are required.")
                    else:
                        try:
                            eid = f"EVT-{uuid.uuid4().hex[:6].upper()}"
                            db.upsert_registered_event(
                                {
                                    "event_id": eid,
                                    "event_name": ev_name.strip(),
                                    "venue_id": ev_vid,
                                    "center_lat": float(ev_lat),
                                    "center_lon": float(ev_lon),
                                    "radius_m": float(ev_rad),
                                    "notes": ev_notes.strip(),
                                }
                            )
                            st.success(f"Registered **{ev_name.strip()}** (`{eid}`). Citizens within **{ev_rad:.0f} m** now get auto zones & safer exits!")
                            st.rerun()
                        except ValueError:
                            st.error("Latitude and Longitude must be valid decimal numbers.")

            evs_df = db.list_registered_events(only_active=True)
            if evs_df.empty:
                st.info("No events registered yet. Citizens see Crowd Risk % & Stampede Risk % for any unregistered location.")
            else:
                st.dataframe(evs_df[["event_id", "event_name", "venue_id", "center_lat", "center_lon", "radius_m"]], width="stretch", hide_index=True)
                dc1, dc2 = st.columns([2, 1])
                del_eid = dc1.selectbox("Remove Event", evs_df["event_id"].tolist(), key="ce_del_eid")
                if dc2.button("🗑️ Remove Event", width="stretch", key="ce_del_ev_btn"):
                    db.delete_registered_event(del_eid)
                    st.rerun()

        with sub_cam:
            st.markdown("##### Register a Coordinator Mobile Camera (Optional Blind-Spot Feed)")
            zone_ids = [z.zone_id for z in venue.zones]
            zone_map = {z.zone_id: z.name for z in venue.zones}
            with st.form("mob_reg_cam_form", clear_on_submit=True):
                fc1, fc2 = st.columns(2)
                r_label = fc1.text_input("Camera / Blind-Spot Label *", placeholder="e.g., West Gate Alley Cam")
                r_zone = fc2.selectbox("Assigned Zone *", zone_ids, format_func=lambda z: f"{z} — {zone_map[z][:16]}")
                fc3, fc4 = st.columns(2)
                r_name = fc3.text_input("Coordinator Name", value="Field Team")
                r_area = fc4.number_input("Coverage Area (m²)", min_value=5.0, max_value=300.0, value=30.0, step=5.0)
                r_stream = st.text_input("Optional Live RTSP / HTTP Stream URL", placeholder="http://phone-ip:8080/video")
                if st.form_submit_button("Register Camera", type="primary"):
                    if not r_label.strip():
                        st.error("Please enter a location label.")
                    else:
                        new_cid = f"MOB-{r_zone}-{uuid.uuid4().hex[:4].upper()}"
                        db.upsert_mobile_camera(
                            {
                                "cam_id": new_cid,
                                "label": r_label.strip(),
                                "zone_id": r_zone,
                                "reporter_name": r_name.strip() or "Field Team",
                                "reporter_role": "COORDINATOR",
                                "est_area_m2": float(r_area),
                                "stream_url": r_stream.strip(),
                            }
                        )
                        st.success(f"Registered **{r_label.strip()} ({new_cid})**.")
                        st.rerun()

            cams_now = db.list_mobile_cameras(only_active=True)
            if not cams_now.empty:
                st.dataframe(cams_now[["cam_id", "label", "zone_id", "reporter_name", "est_area_m2", "stream_url"]], width="stretch", hide_index=True)
                rc1, rc2 = st.columns([2, 1])
                del_cid = rc1.selectbox("Remove Camera", cams_now["cam_id"].tolist(), key="mob_del_cid")
                if rc2.button("🗑️ Remove Camera", width="stretch", key="mob_del_btn"):
                    db.delete_mobile_camera(del_cid)
                    st.rerun()

            # Allow coordinators to send the last analyzed frame directly as a zone alert
            last_res_coord: Optional[MobileAnalysisResult] = st.session_state.get("ce_last_result")
            if last_res_coord is not None:
                st.markdown("---")
                st.markdown("**Escalate Latest Snapshot to Zone Coordinators**")
                esc_z = st.selectbox("Target Zone", zone_ids, format_func=lambda z: f"{z} — {zone_map[z]}", key="ce_esc_z")
                if st.button("📡 Send Latest Check as Alert", width="stretch", key="ce_esc_btn"):
                    sub = submit_blind_spot_report(
                        db=db,
                        coord_mgr=coord_mgr,
                        analysis=last_res_coord,
                        cam_id=f"COORD-{esc_z}",
                        zone_id=esc_z,
                        zone_name=zone_map[esc_z],
                        area_label=f"Field Check ({esc_z})",
                        reporter_name="Coordinator",
                        reporter_role="COORDINATOR",
                        media_type="CAMERA_SNAPSHOT",
                        session_id=session_id,
                    )
                    st.success(f"Report #{sub['report_id']} sent ({sub['dispatches_sent']} coordinator alert(s) dispatched).")

        with sub_feed:
            feed_df = db.list_blind_spot_reports(limit=30)
            if feed_df.empty:
                st.info("No coordinator field reports logged yet.")
            else:
                st.dataframe(
                    feed_df[["report_id", "zone_id", "area_label", "peak_count", "density_ppm2", "safety_score", "safety_level", "detector_backend", "ts_iso"]],
                    width="stretch",
                    hide_index=True,
                )

        with sub_link:
            st.markdown("##### Direct Citizen's Eye Link (HTTPS — Required for Phone Camera & GPS)")
            st.code("https://crowdpulse-ai.cloud.run/?view=citizen", language=None)
            st.caption("Share this single link on posters, QR codes, or WhatsApp. It opens straight to **Citizen's Eye** with zero login or forms (`/?view=mobile` also routes here).")
