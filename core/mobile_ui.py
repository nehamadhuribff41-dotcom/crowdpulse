"""Mobile-First Citizen & Coordinator Field Camera UI for CrowdPulse.

Lets citizens or zone coordinators open the web app on their phone, register
a mobile camera covering an unmonitored blind-spot area, capture live HTTPS
camera snapshots (rear or front camera via browser permissions), upload photos
or short videos, run anonymous AI crowd counting & safety heatmap scoring,
and push high-risk alerts straight to Zone Coordinators and Tab 1.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any
import uuid

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config.settings import SAMPLES_DIR, UPLOADS_DIR
from core.database import CrowdDatabase
from core.mobile_field import (
    RISK_FLAGS,
    MobileAnalysisResult,
    MobileCrowdAnalyzer,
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


def render_mobile_field_tab(
    db: CrowdDatabase,
    coord_mgr: Any,
    venue: Any,
    analyzer: MobileCrowdAnalyzer,
    session_id: str = "mobile_field",
) -> None:
    """Render the responsive Mobile Field Camera & Citizen Blind-Spot Coverage tab."""
    st.subheader("📱 Mobile Field Camera & Citizen Crowd Reporter")
    st.markdown(
        "<div style='background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.45);"
        "border-radius:10px;padding:9px 13px;margin-bottom:12px;font-size:0.84rem;color:#E2E8F0;'>"
        "<strong>Cover Blind Spots Without Fixed CCTV:</strong> Open this page on any phone via HTTPS, "
        "switch to your <strong>rear camera</strong> (or upload a photo/video), and CrowdPulse will count "
        "the crowd <strong>anonymously</strong> (no facial identity stored) and alert the zone's coordinators if crowded."
        "</div>",
        unsafe_allow_html=True,
    )

    mob_cams_df = db.list_mobile_cameras(only_active=True)
    reports_df = db.list_blind_spot_reports(limit=40)
    high_risk_reports = int((reports_df["safety_score"] < 60).sum()) if (not reports_df.empty and "safety_score" in reports_df.columns) else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_card("Mobile Cameras", f"{len(mob_cams_df)}", "Active blind-spot feeds", "#00E5FF"), unsafe_allow_html=True)
    k2.markdown(kpi_card("Field Reports", f"{len(reports_df)}", "Photos, snaps & videos", "#38BDF8"), unsafe_allow_html=True)
    k3.markdown(kpi_card("High-Risk Alerts", f"{high_risk_reports}", "Escalated to coordinators", "#EF4444" if high_risk_reports > 0 else "#10B981"), unsafe_allow_html=True)
    k4.markdown(kpi_card("Privacy Mode", "ANON ONLY", "Zero facial IDs stored", "#10B981"), unsafe_allow_html=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    tab_cap, tab_cams, tab_feed, tab_guide = st.tabs(
        [
            "📷 Open Camera / Upload",
            "📍 Mobile Camera Registry",
            "📡 Blind-Spot Live Feed",
            "📲 Phone Link & Continuous Stream",
        ]
    )

    zone_ids = [z.zone_id for z in venue.zones]
    zone_map = {z.zone_id: z.name for z in venue.zones}

    # -------------------- SUB-TAB 1: OPEN CAMERA / UPLOAD --------------------
    with tab_cap:
        c_left, c_right = st.columns([1.05, 1.35])
        with c_left:
            role_label = st.radio(
                "Reporting As",
                ["Citizen Reporter", "Zone Coordinator"],
                horizontal=True,
                key="mob_role_radio",
            )
            reporter_role = "COORDINATOR" if "Coordinator" in role_label else "CITIZEN"
            reporter_name = st.text_input(
                "Your Name or Handle (optional)",
                value="Field Volunteer" if reporter_role == "CITIZEN" else "Zone Coordinator",
                key="mob_reporter_name",
            )

            cam_choices: dict[str, dict[str, Any]] = {}
            for _, row in mob_cams_df.iterrows():
                cam_choices[f"{row['label']} ({row['zone_id']}) — {row['cam_id']}"] = dict(row)
            cam_choices["➕ Ad-hoc / New Unmonitored Area"] = {}

            sel_cam_key = st.selectbox("Select Blind-Spot Camera / Area", list(cam_choices.keys()), key="mob_cam_pick")
            picked = cam_choices[sel_cam_key]

            if picked:
                cam_id = str(picked["cam_id"])
                zone_id = str(picked["zone_id"]) if str(picked["zone_id"]) in zone_ids else zone_ids[0]
                area_label = str(picked["label"])
                est_area = float(picked.get("est_area_m2") or 25.0)
                st.caption(f"Mapped to **{zone_map.get(zone_id, zone_id)} ({zone_id})** • Coverage ~**{est_area:.0f} m²**")
            else:
                cam_id = f"MOB-{uuid.uuid4().hex[:5].upper()}"
                ac1, ac2 = st.columns([1.3, 1.0])
                area_label = ac1.text_input("Blind-Spot Location Name", value="North Alley Queue", key="mob_adhoc_lbl")
                zone_id = ac2.selectbox("Nearest Zone", zone_ids, format_func=lambda z: f"{z} — {zone_map[z][:14]}", key="mob_adhoc_zone")
                est_area = float(st.slider("Est. Visible Floor Area (m²)", 8, 150, 25, 1, key="mob_adhoc_area"))

            risk_flag = st.selectbox(
                "Crowd / Hazard Tag",
                list(RISK_FLAGS.keys()),
                format_func=lambda k: RISK_FLAGS[k],
                key="mob_risk_flag",
            )
            note = st.text_input("Optional Short Note", placeholder="e.g., Queue spilling past barricade near gate", key="mob_note")

            st.markdown("**Choose Capture Method**")
            cap_mode = st.radio(
                "Input Type",
                ["📷 Open Mobile Camera", "🖼️ Upload Photo", "🎥 Upload Video", "🧪 Try Sample Crowd Frame"],
                label_visibility="collapsed",
                key="mob_input_mode",
            )

            cam_photo = None
            up_photo = None
            up_video = None
            sample_bgr = None

            if cap_mode == "📷 Open Mobile Camera":
                st.caption("Tap **Take Photo** below. On Android/iOS, use the camera-flip button to switch to your **rear camera** to point at the crowd.")
                cam_photo = st.camera_input("Open Mobile Camera (Rear/Front)", key="mob_camera_input")
            elif cap_mode == "🖼️ Upload Photo":
                up_photo = st.file_uploader("Upload Photo from Phone Gallery", type=["jpg", "jpeg", "png", "webp"], key="mob_up_photo")
            elif cap_mode == "🎥 Upload Video":
                up_video = st.file_uploader("Upload Short Crowd Video (.mp4, .mov, .avi, .mkv, .webm)", type=["mp4", "mov", "avi", "mkv", "webm"], key="mob_up_video")
            else:
                sample_vid = SAMPLES_DIR / "real_concourse_cctv.mp4"
                if sample_vid.exists():
                    cap = cv2.VideoCapture(str(sample_vid))
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
                    ok, sf = cap.read()
                    cap.release()
                    if ok:
                        sample_bgr = sf
                        st.caption("Using bundled real concourse CCTV sample frame for instant testing.")
                if sample_bgr is None:
                    st.warning("No sample video available.")

            auto_submit = st.checkbox("Auto-send report to Command Center & alert zone coordinators if High/Critical", value=True, key="mob_auto_send")
            run_mob = st.button("🚀 Analyze Crowd Now", type="primary", width="stretch", key="mob_analyze_btn")

        if run_mob:
            analysis: MobileAnalysisResult | None = None
            media_type = "CAMERA_SNAPSHOT"
            try:
                if cap_mode == "📷 Open Mobile Camera":
                    if cam_photo is None:
                        st.warning("Tap **Take Photo** in the camera box first.")
                    else:
                        img = _decode_bgr(cam_photo)
                        if img is not None:
                            with st.spinner("Counting crowd anonymously & generating safety heatmap..."):
                                analysis = analyzer.analyze_image(img, est_area_m2=est_area, area_label=area_label, risk_flag=risk_flag)
                            media_type = "CAMERA_SNAPSHOT"
                elif cap_mode == "🖼️ Upload Photo":
                    if up_photo is None:
                        st.warning("Please upload a photo first.")
                    else:
                        img = _decode_bgr(up_photo)
                        if img is not None:
                            with st.spinner("Analyzing uploaded photo anonymously..."):
                                analysis = analyzer.analyze_image(img, est_area_m2=est_area, area_label=area_label, risk_flag=risk_flag)
                            media_type = "PHOTO_UPLOAD"
                elif cap_mode == "🎥 Upload Video":
                    if up_video is None:
                        st.warning("Please upload a video clip first.")
                    else:
                        tmp_v = UPLOADS_DIR / f"mobvid_{uuid.uuid4().hex[:6]}_{up_video.name}"
                        tmp_v.write_bytes(up_video.getvalue())
                        with st.spinner("Sampling video frames & detecting peak crowd density..."):
                            analysis = analyzer.analyze_video_file(tmp_v, est_area_m2=est_area, area_label=area_label, risk_flag=risk_flag, max_samples=12)
                        media_type = "VIDEO_UPLOAD"
                        tmp_v.unlink(missing_ok=True)
                else:
                    if sample_bgr is not None:
                        with st.spinner("Analyzing sample crowd frame anonymously..."):
                            analysis = analyzer.analyze_image(sample_bgr, est_area_m2=est_area, area_label=area_label, risk_flag=risk_flag)
                        media_type = "DEMO_SAMPLE"
            except Exception as exc:
                st.error(f"Could not analyze media: {exc}")

            if analysis is not None:
                st.session_state["mob_last_analysis"] = analysis
                st.session_state["mob_last_meta"] = {
                    "cam_id": cam_id,
                    "zone_id": zone_id,
                    "area_label": area_label,
                    "reporter_name": reporter_name,
                    "reporter_role": reporter_role,
                    "media_type": media_type,
                    "risk_flag": risk_flag,
                    "note": note,
                    "submitted": False,
                }
                if auto_submit:
                    if not picked:
                        db.upsert_mobile_camera(
                            {
                                "cam_id": cam_id,
                                "label": area_label,
                                "zone_id": zone_id,
                                "area_description": note or "Added via Mobile Field Reporter",
                                "reporter_name": reporter_name,
                                "reporter_role": reporter_role,
                                "est_area_m2": est_area,
                            }
                        )
                    sub = submit_blind_spot_report(
                        db=db,
                        coord_mgr=coord_mgr,
                        analysis=analysis,
                        cam_id=cam_id,
                        zone_id=zone_id,
                        zone_name=zone_map.get(zone_id, zone_id),
                        area_label=area_label,
                        reporter_name=reporter_name,
                        reporter_role=reporter_role,
                        media_type=media_type,
                        risk_flag=risk_flag,
                        note=note,
                        session_id=session_id,
                    )
                    st.session_state["mob_last_meta"]["submitted"] = True
                    st.session_state["mob_last_meta"]["report_id"] = sub["report_id"]
                    st.session_state["mob_last_meta"]["dispatches"] = sub["dispatches_sent"]
                    st.session_state["mob_last_meta"]["alert_triggered"] = sub["alert_triggered"]
                    st.rerun()

        with c_right:
            last_an: MobileAnalysisResult | None = st.session_state.get("mob_last_analysis")
            meta = st.session_state.get("mob_last_meta", {})
            if last_an is not None:
                st.image(
                    cv2.cvtColor(last_an.annotated_bgr, cv2.COLOR_BGR2RGB),
                    caption=(
                        f"{meta.get('area_label', 'Blind Spot')} ({meta.get('zone_id', '')}) • "
                        f"Backend: {last_an.detector_backend} • ⚡ {last_an.latency_ms:.0f} ms • "
                        f"{last_an.frames_analyzed} frame(s)"
                    ),
                    width="stretch",
                )
                rk1, rk2, rk3 = st.columns(3)
                rk1.markdown(kpi_card("People Count", f"{last_an.peak_count}", f"Avg {last_an.avg_count:.1f} · Anonymous", "#00E5FF"), unsafe_allow_html=True)
                rk2.markdown(kpi_card("Est. Density", f"{last_an.density_ppm2:.2f} /m²", f"Area {last_an.est_area_m2:.0f} m²", last_an.safety_color), unsafe_allow_html=True)
                rk3.markdown(kpi_card("Safety Score", f"{last_an.safety_score:.0f}/100", last_an.safety_level, last_an.safety_color), unsafe_allow_html=True)

                if meta.get("submitted"):
                    if meta.get("alert_triggered"):
                        st.warning(
                            f"🚨 Report **#{meta.get('report_id')}** logged to Command Center! "
                            f"Dispatched **{meta.get('dispatches', 0)} coordinator alert(s)** for **{meta.get('zone_id')}**."
                        )
                    else:
                        st.success(f"✅ Report **#{meta.get('report_id')}** logged to Command Center (`{meta.get('media_type')}`). Area is currently Safe/Moderate.")
                else:
                    if st.button("📡 Submit Report to Command Center", type="primary", width="stretch", key="mob_manual_submit"):
                        sub = submit_blind_spot_report(
                            db=db,
                            coord_mgr=coord_mgr,
                            analysis=last_an,
                            cam_id=meta["cam_id"],
                            zone_id=meta["zone_id"],
                            zone_name=zone_map.get(meta["zone_id"], meta["zone_id"]),
                            area_label=meta["area_label"],
                            reporter_name=meta["reporter_name"],
                            reporter_role=meta["reporter_role"],
                            media_type=meta["media_type"],
                            risk_flag=meta["risk_flag"],
                            note=meta["note"],
                            session_id=session_id,
                        )
                        st.session_state["mob_last_meta"]["submitted"] = True
                        st.session_state["mob_last_meta"]["report_id"] = sub["report_id"]
                        st.session_state["mob_last_meta"]["dispatches"] = sub["dispatches_sent"]
                        st.session_state["mob_last_meta"]["alert_triggered"] = sub["alert_triggered"]
                        st.rerun()
            else:
                st.info("Point your mobile camera at an unmonitored crowd, upload a photo/video, or pick **Try Sample Crowd Frame**, then tap **Analyze Crowd Now**.")

    # -------------------- SUB-TAB 2: MOBILE CAMERA REGISTRY --------------------
    with tab_cams:
        st.markdown("##### Register a Coordinator or Citizen Mobile Camera (Blind-Spot Coverage)")
        with st.form("mob_reg_cam_form", clear_on_submit=True):
            fc1, fc2, fc3 = st.columns(3)
            r_label = fc1.text_input("Camera / Location Label *", placeholder="e.g., West Gate Alley Cam")
            r_zone = fc2.selectbox("Assigned Zone *", zone_ids, format_func=lambda z: f"{z} — {zone_map[z][:16]}")
            r_role = fc3.selectbox("Owner Role", ["COORDINATOR", "CITIZEN"])
            fc4, fc5, fc6 = st.columns(3)
            r_name = fc4.text_input("Coordinator / Citizen Name", value="Field Team")
            r_area = fc5.number_input("Coverage Area (m²)", min_value=5.0, max_value=300.0, value=30.0, step=5.0)
            r_stream = fc6.text_input("Optional Live RTSP / HTTP Stream URL", placeholder="http://phone-ip:8080/video")
            fc7, fc8 = st.columns(2)
            r_lat = fc7.text_input("GPS Latitude (optional)", placeholder="17.3850")
            r_lon = fc8.text_input("GPS Longitude (optional)", placeholder="78.4867")
            r_desc = st.text_input("Blind-Spot Note", placeholder="Covers exit stairs behind main barricades")
            if st.form_submit_button("Register Mobile Camera", type="primary"):
                if not r_label.strip():
                    st.error("Please enter a location label.")
                else:
                    lat_v = float(r_lat) if r_lat.strip() else None
                    lon_v = float(r_lon) if r_lon.strip() else None
                    new_cid = f"MOB-{r_zone}-{uuid.uuid4().hex[:4].upper()}"
                    db.upsert_mobile_camera(
                        {
                            "cam_id": new_cid,
                            "label": r_label.strip(),
                            "zone_id": r_zone,
                            "area_description": r_desc.strip(),
                            "reporter_name": r_name.strip() or "Field Team",
                            "reporter_role": r_role,
                            "est_area_m2": float(r_area),
                            "lat": lat_v,
                            "lon": lon_v,
                            "stream_url": r_stream.strip(),
                        }
                    )
                    st.success(f"Registered mobile camera **{r_label.strip()} ({new_cid})** in **{r_zone}**.")
                    st.rerun()

        st.markdown("---")
        cams_now = db.list_mobile_cameras(only_active=True)
        if cams_now.empty:
            st.info("No mobile blind-spot cameras registered yet. Add one above or submit directly from **Open Camera / Upload**.")
        else:
            st.dataframe(
                cams_now[["cam_id", "label", "zone_id", "reporter_name", "reporter_role", "est_area_m2", "stream_url", "last_report_at"]],
                width="stretch",
                hide_index=True,
            )
            dc1, dc2 = st.columns([2.0, 1.0])
            del_cid = dc1.selectbox("Remove Mobile Camera", cams_now["cam_id"].tolist(), key="mob_del_cid")
            if dc2.button("🗑️ Remove Camera", width="stretch", key="mob_del_btn"):
                db.delete_mobile_camera(del_cid)
                st.rerun()

    # -------------------- SUB-TAB 3: BLIND-SPOT LIVE FEED --------------------
    with tab_feed:
        st.markdown("##### Recent Citizen & Coordinator Blind-Spot Reports")
        zf = st.selectbox("Filter by Zone", ["ALL"] + zone_ids, key="mob_feed_zone")
        feed_df = db.list_blind_spot_reports(zone_id=zf, limit=30)
        if feed_df.empty:
            st.info("No field reports submitted yet.")
        else:
            for _, row in feed_df.head(12).iterrows():
                sc = float(row["safety_score"])
                col = "#10B981" if sc >= 80 else ("#FACC15" if sc >= 60 else ("#F97316" if sc >= 35 else "#EF4444"))
                with st.container(border=True):
                    ic, tc = st.columns([1.0, 2.2])
                    tp = Path(str(row.get("image_path") or ""))
                    with ic:
                        if tp.exists():
                            st.image(str(tp), width="stretch")
                        else:
                            st.markdown("<div style='height:90px;background:#1E293B;border-radius:8px;display:flex;align-items:center;justify-content:center;color:#94A3B8;'>📷</div>", unsafe_allow_html=True)
                    with tc:
                        st.markdown(
                            f"<div style='display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:4px;'>"
                            f"<span class='cp-badge' style='background:{col}22;color:{col};border:1px solid {col}66;'>{_esc(row['safety_level'])} ({sc:.0f})</span>"
                            f"<span class='cp-badge' style='background:#38BDF822;color:#38BDF8;border:1px solid #38BDF855;'>{_esc(row['reporter_role'])}</span>"
                            f"<span class='cp-badge' style='background:#64748B22;color:#CBD5E1;border:1px solid #64748B55;'>{_esc(row['zone_id'])}</span>"
                            f"</div>"
                            f"<div style='font-weight:800;color:#F8FAFC;font-size:0.98rem;'>{_esc(row['area_label'])} — {int(row['peak_count'])} people ({float(row['density_ppm2']):.2f} /m²)</div>"
                            f"<div style='font-size:0.78rem;color:#CBD5E1;margin-top:3px;'>"
                            f"By <strong>{_esc(row['reporter_name'])}</strong> &bull; {_esc(row['media_type'])} &bull; Flag: <code>{_esc(row['risk_flag'])}</code> &bull; "
                            f"Engine: <code>{_esc(row['detector_backend'])}</code> &bull; Alerts sent: <strong>{int(row['dispatch_sent'])}</strong><br>"
                            f"Note: {_esc(row['note'] or '—')} &bull; <code>{_esc(str(row['ts_iso'])[:19].replace('T', ' '))} UTC</code>"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
            st.download_button(
                "⬇️ Export Blind-Spot Field Reports (CSV)",
                data=feed_df.to_csv(index=False).encode("utf-8"),
                file_name="crowdpulse_mobile_blind_spot_reports.csv",
                mime="text/csv",
                key="mob_csv_dl",
            )

    # -------------------- SUB-TAB 4: PHONE LINK & CONTINUOUS STREAM GUIDE --------------------
    with tab_guide:
        st.markdown("##### Share Direct Mobile Link with Citizens & Coordinators")
        st.code("https://crowdpulse-ai.cloud.run/?view=mobile", language=None)
        st.caption("Alternative Cloud Run URL: `https://crowdpulse-ywdontpgdq-de.a.run.app/?view=mobile` (both use HTTPS, required by iOS Safari & Android Chrome for camera access).")
        st.markdown(
            """
            <div class="cp-panel">
              <div style="font-weight:800;color:#00E5FF;margin-bottom:6px;">Option A — Instant Browser Camera (No App Install!)</div>
              <div style="font-size:0.86rem;color:#CBD5E1;line-height:1.6;">
                1. Open the HTTPS link above on any Android or iOS phone.<br>
                2. Open the <strong>Mobile Field Camera</strong> tab → tap <strong>Open Mobile Camera</strong>.<br>
                3. Allow camera permission, flip to the <strong>rear camera</strong>, capture the unmonitored crowd, and tap <strong>Analyze Crowd Now</strong>.<br>
                4. CrowdPulse runs anonymous counting + safety heatmap instantly and notifies that zone's coordinators if risk is High/Critical.
              </div>
            </div>
            <div class="cp-panel">
              <div style="font-weight:800;color:#10B981;margin-bottom:6px;">Option B — Continuous Live Video Stream from a Coordinator's Phone</div>
              <div style="font-size:0.86rem;color:#CBD5E1;line-height:1.6;">
                Browser snapshots work great for instant field check-ins. If you want a coordinator's phone to act as a <strong>24/7 continuous live CCTV camera</strong>:<br>
                1. Install <strong>IP Webcam</strong> (Android) or <strong>Larix Broadcaster</strong> / RTSP camera app (iOS/Android).<br>
                2. Start broadcasting to get a reachable <code>http://...</code> MJPEG or <code>rtsp://...</code> URL.<br>
                3. Save that URL in <strong>Mobile Camera Registry</strong> above and paste it into the sidebar under <strong>Live Camera / RTSP</strong> to run continuous tracking.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
