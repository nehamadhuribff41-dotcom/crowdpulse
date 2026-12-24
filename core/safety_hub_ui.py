"""Streamlit UI module for Safety Hub: AI Emergency Assistant, Abandoned Object Detection, Camera Health & Unified Incidents."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from core.abandoned_object import AbandonedObjectDetector, run_abandoned_bag_simulation
from core.database import CrowdDatabase
from core.emergency_assistant import AIEmergencyAssistant, compute_safety_score
from core.routing import SmartCrowdRouter
from core.service_api import build_status_payload, serialize_status_json
from core.ui_helpers import kpi_card


_PRESET_QUESTIONS = [
    "Which zone has the highest crowd density?",
    "How many people are currently inside?",
    "Which exit has the lowest congestion?",
    "Is any area approaching its capacity?",
    "What are the predicted crowd conditions in 15 minutes?",
    "What are the predicted crowd conditions in 60 minutes?",
    "Are there any active emergency incidents?",
    "What evacuation strategy is recommended?",
]


def _render_assistant(
    db: CrowdDatabase,
    venue: Any,
    last_res: Any,
    pred_report: Any,
    data_mode: str,
    closed_zones: set[str],
) -> None:
    st.markdown("#### AI Emergency Assistant")
    st.caption(
        "Answers operational questions strictly from live CrowdPulse telemetry, SQLite logs, and forecasts. "
        "Every reply explicitly tags its data source as **[LIVE DATA]**, **[SIMULATED / DEMO MODE]**, or **[OFFLINE]**."
    )

    locs_df = db.list_locations()
    em_df = db.get_emergency_incidents(status="ACTIVE", limit=30)
    ab_df = db.get_abandoned_object_alerts(limit=40)
    cam_df = db.get_camera_health_events(only_unresolved=True, limit=30)

    router = SmartCrowdRouter(venue)
    exit_statuses = router.get_exit_statuses(last_res.zone_reports, closed_zones=closed_zones)
    evac_plan = router.zone_evacuation_plan(last_res.zone_reports, closed_zones=closed_zones)
    overall_risk = float(last_res.summary["overall_risk"])
    s_score, s_lbl, s_col = compute_safety_score(overall_risk)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi_card("Safety Score", f"{s_score:.0f}/100", f"{s_lbl} (risk {overall_risk:.0f})", s_col), unsafe_allow_html=True)
    k2.markdown(kpi_card("Active Emergencies", f"{len(em_df)}", "Emergency detector", "#EF4444" if not em_df.empty else "#10B981"), unsafe_allow_html=True)
    pend_ab = int((ab_df["status"] == "PENDING_REVIEW").sum()) if not ab_df.empty else 0
    k3.markdown(kpi_card("Unattended Items", f"{pend_ab}", "Awaiting human review", "#F97316" if pend_ab > 0 else "#10B981"), unsafe_allow_html=True)
    off_cams = int((cam_df["status"] == "OFFLINE").sum()) if not cam_df.empty else 0
    k4.markdown(kpi_card("Offline Cameras", f"{off_cams}", "Unresolved disconnect alerts", "#EF4444" if off_cams > 0 else "#10B981"), unsafe_allow_html=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    assistant = AIEmergencyAssistant()

    # Quick-select preset question buttons
    qc1, qc2 = st.columns(2)
    selected_prompt: str | None = None
    for i, pq in enumerate(_PRESET_QUESTIONS):
        target_col = qc1 if i % 2 == 0 else qc2
        if target_col.button(f"💬 {pq}", key=f"asst_pq_{i}", width="stretch"):
            selected_prompt = pq

    custom_q = st.text_input(
        "Ask a question about live crowd conditions, exits, forecasts, or incidents:",
        placeholder="e.g., What are the predicted crowd conditions in 30 minutes?",
        key="asst_custom_q",
    )
    ask_btn = st.button("Ask AI Assistant", type="primary", disabled=not custom_q.strip(), key="asst_ask_btn")
    if ask_btn and custom_q.strip():
        selected_prompt = custom_q.strip()

    if "asst_history" not in st.session_state:
        st.session_state["asst_history"] = []

    if selected_prompt:
        reply = assistant.answer(
            question=selected_prompt,
            zone_reports=last_res.zone_reports,
            pred_report=pred_report,
            exit_statuses=exit_statuses,
            evac_plan=evac_plan,
            locations_df=locs_df,
            active_incidents_df=em_df,
            abandoned_df=ab_df,
            camera_health_df=cam_df,
            overall_risk=overall_risk,
            data_mode=data_mode,
            closed_zones=closed_zones,
        )
        st.session_state["asst_history"].insert(0, reply)
        st.session_state["asst_history"] = st.session_state["asst_history"][:6]

    if not st.session_state["asst_history"]:
        default_reply = assistant.answer(
            question="Give me a live operational summary",
            zone_reports=last_res.zone_reports,
            pred_report=pred_report,
            exit_statuses=exit_statuses,
            evac_plan=evac_plan,
            locations_df=locs_df,
            active_incidents_df=em_df,
            abandoned_df=ab_df,
            camera_health_df=cam_df,
            overall_risk=overall_risk,
            data_mode=data_mode,
            closed_zones=closed_zones,
        )
        st.session_state["asst_history"].append(default_reply)

    st.markdown("---")
    for rep in st.session_state["asst_history"]:
        accent = "#EF4444" if rep.severity == "CRITICAL" else ("#F97316" if rep.severity == "WARNING" else "#00E5FF")
        with st.container(border=True):
            st.markdown(f"<span style='font-size:0.78rem;color:{accent};font-weight:700;'>Q: {rep.question}</span>", unsafe_allow_html=True)
            st.markdown(rep.answer_markdown)
            st.caption(f"Sources: `{', '.join(rep.sources_used)}` • Provenance: `{rep.data_provenance}`")


def _render_abandoned_objects(db: CrowdDatabase, venue: Any) -> None:
    st.markdown("#### Abandoned / Unattended Object Detection")
    st.caption(
        "Detects stationary bags, backpacks, suitcases, or items left beyond a configurable dwell threshold away from people. "
        "**Human-in-the-loop safety rule:** objects are never auto-labeled as dangerous — security staff verify every alert."
    )

    c1, c2 = st.columns([1.05, 1.55])
    with c1:
        zone_opts = [z.zone_id for z in venue.zones]
        cam_id = st.selectbox("Camera ID", ["CAM-GATE-N", "CAM-STAGE-Z2", "CAM-PLAZA-Z5", "CAM-EXIT-E"], key="ab_cam")
        zone_id = st.selectbox("Zone ID", zone_opts, index=0, key="ab_zone")
        dwell_s = st.slider("Unattended Dwell Threshold (s)", 5, 60, 10, 1, key="ab_dwell")
        owner_r = st.slider("Owner Proximity Radius (px)", 40, 160, 95, 5, key="ab_radius")

        sim_btn = st.button("▶ Run Simulated CCTV Unattended-Bag Demo", type="primary", width="stretch", key="ab_sim_btn")
        up_img = st.file_uploader("Or Scan Uploaded CCTV Frame (.jpg/.png)", type=["jpg", "jpeg", "png"], key="ab_up")
        scan_btn = st.button("Scan Uploaded Frame", width="stretch", disabled=(up_img is None), key="ab_scan_btn")

    if sim_btn:
        results, new_alerts = run_abandoned_bag_simulation(
            db=db,
            camera_id=cam_id,
            zone_id=zone_id,
            dwell_threshold_sec=float(dwell_s),
            owner_radius_px=float(owner_r),
            log_to_db=True,
        )
        st.session_state["ab_last_result"] = results[-1]
        st.session_state["ab_last_note"] = f"SIMULATED CCTV walkthrough (18 frames, 25.5s) • New alerts logged: {len(new_alerts)}"
        st.rerun()

    if scan_btn and up_img is not None:
        buf = np.frombuffer(up_img.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is not None:
            det = AbandonedObjectDetector(db=db, dwell_threshold_sec=float(dwell_s), owner_radius_px=float(owner_r))
            # Prime background model and evaluate uploaded image honestly as single-frame LIVE scan
            det.process_frame(frame, elapsed_sec=0.0, camera_id=cam_id, zone_id=zone_id, data_mode="LIVE_DATA", log_to_db=False)
            res = det.process_frame(frame, elapsed_sec=float(dwell_s) + 1.0, camera_id=cam_id, zone_id=zone_id, data_mode="LIVE_DATA", log_to_db=False)
            st.session_state["ab_last_result"] = res
            st.session_state["ab_last_note"] = f"LIVE uploaded frame scan ({res.backend_used}) — note: multi-frame video is required to measure real stationary dwell time."

    with c2:
        ab_res = st.session_state.get("ab_last_result")
        if ab_res is not None:
            rgb = cv2.cvtColor(ab_res.annotated_bgr, cv2.COLOR_BGR2RGB)
            st.image(rgb, caption=st.session_state.get("ab_last_note", ""), width="stretch")
        else:
            st.info("Click **Run Simulated CCTV Unattended-Bag Demo** to watch a passenger leave a backpack, walk away, and trigger a human-review alert logged to SQLite.")

    st.markdown("---")
    st.markdown("##### Security Verification Queue & Incident History")
    st_filter = st.selectbox("Filter by Review Status", ["ALL", "PENDING_REVIEW", "VERIFIED", "RESOLVED", "FALSE_POSITIVE"], key="ab_status_f")
    ab_df = db.get_abandoned_object_alerts(status=st_filter, limit=40)
    if ab_df.empty:
        st.info("No unattended object alerts recorded yet.")
        return

    st.dataframe(
        ab_df[["alert_id", "detected_at", "camera_id", "zone_id", "object_category", "unattended_sec", "nearest_person_px", "status", "data_mode", "review_note"]],
        width="stretch",
        hide_index=True,
    )
    rc1, rc2, rc3, rc4 = st.columns([0.9, 1.1, 1.4, 1.0])
    pick_id = rc1.selectbox("Alert ID", ab_df["alert_id"].tolist(), key="ab_pick_id")
    new_st = rc2.selectbox("Set Status", ["VERIFIED", "RESOLVED", "FALSE_POSITIVE", "PENDING_REVIEW"], key="ab_new_st")
    note = rc3.text_input("Operator Verification Note", placeholder="e.g., Owner returned / cleared by guard", key="ab_note")
    if rc4.button("Update Alert", type="primary", width="stretch", key="ab_upd_btn"):
        db.update_abandoned_object_status(int(pick_id), new_st, review_note=note or f"Marked {new_st} by security staff")
        st.toast(f"Alert #{pick_id} updated to {new_st}.")
        st.rerun()


def _render_camera_health(db: CrowdDatabase, venue: Any) -> None:
    st.markdown("#### Camera Health & Disconnection Alert Monitor")
    st.caption("Tracks camera ONLINE/OFFLINE transitions, logs timestamped disconnect incidents, and surfaces unresolved outages inside the Command Center & AI Assistant.")

    locs = db.list_locations()
    cam_list = locs["location_id"].tolist() if (not locs.empty and "location_id" in locs.columns) else ["CAM-G1", "CAM-G2", "CAM-G3", "CAM-G4"]
    zone_map = dict(zip(locs["location_id"], locs["zone_id"])) if (not locs.empty and "zone_id" in locs.columns) else {}

    cc1, cc2, cc3 = st.columns([1.4, 1.0, 1.0])
    sel_cam = cc1.selectbox("Camera / Gate Feed", cam_list, key="ch_cam_sel")
    if cc2.button("⚠ Log Disconnect (Simulated)", width="stretch", key="ch_disc_btn"):
        db.log_camera_health_event(
            camera_id=sel_cam,
            status="OFFLINE",
            message=f"Simulated signal loss on {sel_cam} — verify RTSP link / PoE power.",
            location_id=sel_cam,
            zone_id=str(zone_map.get(sel_cam, venue.zones[0].zone_id)),
            severity="HIGH",
            data_mode="SIMULATED",
        )
        st.toast(f"Offline alert logged for {sel_cam}.")
        st.rerun()
    if cc3.button("✅ Mark Camera Online", type="primary", width="stretch", key="ch_on_btn"):
        db.log_camera_health_event(
            camera_id=sel_cam,
            status="ONLINE",
            message=f"Feed restored on {sel_cam}; automated heartbeat healthy.",
            location_id=sel_cam,
            zone_id=str(zone_map.get(sel_cam, venue.zones[0].zone_id)),
            severity="INFO",
            data_mode="SIMULATED",
        )
        st.toast(f"{sel_cam} marked ONLINE.")
        st.rerun()

    ev_df = db.get_camera_health_events(only_unresolved=False, limit=40)
    if ev_df.empty:
        st.success("All monitored cameras healthy — zero disconnection events recorded.")
        return

    st.dataframe(
        ev_df[["event_id", "ts_iso", "camera_id", "zone_id", "status", "severity", "acknowledged", "resolved", "data_mode", "message"]],
        width="stretch",
        hide_index=True,
    )
    unresolved = ev_df[ev_df["resolved"] == 0]
    if not unresolved.empty:
        u1, u2 = st.columns([1.2, 1.0])
        eid = u1.selectbox("Unresolved Event ID", unresolved["event_id"].tolist(), key="ch_ack_id")
        if u2.button("Acknowledge & Resolve Outage", width="stretch", key="ch_ack_btn"):
            db.acknowledge_camera_event(int(eid), resolved=True)
            st.rerun()


def _render_unified_incidents_and_api(db: CrowdDatabase, data_mode: str) -> None:
    st.markdown("#### Unified Incident Timeline & Telemetry API")
    st.caption("Consolidates Emergency Incidents, Unattended Object Alerts, and Camera Health Events into one exportable audit timeline.")

    uni_df = db.get_unified_incident_records(limit=120)
    if uni_df.empty:
        st.info("No incident events logged across subsystems yet.")
    else:
        f1, f2 = st.columns(2)
        cat_f = f1.selectbox("Category Filter", ["ALL", "EMERGENCY", "UNATTENDED_OBJECT", "CAMERA_HEALTH"], key="uni_cat")
        sev_f = f2.selectbox("Severity Filter", ["ALL", "CRITICAL", "HIGH", "WARNING", "INFO"], key="uni_sev")
        disp = uni_df.copy()
        if cat_f != "ALL":
            disp = disp[disp["category"] == cat_f]
        if sev_f != "ALL":
            disp = disp[disp["severity"] == sev_f]
        st.dataframe(disp, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Export Unified Incident Log (CSV)",
            data=disp.to_csv(index=False).encode("utf-8"),
            file_name="crowdpulse_unified_incidents.csv",
            mime="text/csv",
            key="uni_csv_dl",
        )

    st.markdown("---")
    with st.expander("🔌 Live Telemetry JSON API Snapshot (for External Integrations)", expanded=False):
        payload = build_status_payload(db, data_mode=data_mode)
        st.json(payload)
        st.download_button(
            "⬇️ Download Status Snapshot (JSON)",
            data=serialize_status_json(db, data_mode=data_mode).encode("utf-8"),
            file_name="crowdpulse_status.json",
            mime="application/json",
            key="api_json_dl",
        )


def render_safety_hub_tab(
    db: CrowdDatabase,
    venue: Any,
    last_res: Any,
    pred_report: Any,
    data_mode: str,
    closed_zones: set[str],
) -> None:
    """Render the unified AI Assistant, Abandoned Object Detection, Camera Health & Incidents tab."""
    st.subheader("AI Emergency Assistant, Unattended Objects & Camera Health")
    st_asst, st_obj, st_cam, st_uni = st.tabs(
        [
            "🤖 AI Emergency Assistant",
            "🎒 Abandoned Object Detection",
            "📷 Camera Health Monitor",
            "📋 Unified Incidents & API",
        ]
    )
    with st_asst:
        _render_assistant(db, venue, last_res, pred_report, data_mode, closed_zones)
    with st_obj:
        _render_abandoned_objects(db, venue)
    with st_cam:
        _render_camera_health(db, venue)
    with st_uni:
        _render_unified_incidents_and_api(db, data_mode)
