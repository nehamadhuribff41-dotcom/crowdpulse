"""Streamlit UI module for Safety Hub: AI Emergency Assistant, Camera Health & Unified Incidents."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from core.database import CrowdDatabase
from core.emergency_assistant import AIEmergencyAssistant, compute_safety_score
from core.routing import SmartCrowdRouter
from core.service_api import build_status_payload, serialize_status_json
from core.ui_helpers import kpi_card


from core.sim_video import SimVideoResult, build_heatmap_player_html, generate_heatmap_simulation_video
import streamlit.components.v1 as components


_SIM_CHIPS = [
    ("🔥 Surge Heatmap", "Run a festival surge heatmap simulation video with 180 people"),
    ("🚪 Evacuation Heatmap", "Run an evacuation heatmap simulation video"),
    ("⚔️ Counter-Flow", "Simulate counter-flow clash heatmap video"),
    ("🛑 Blocked Exit (Z3)", "Simulate evacuation heatmap video with Z3 blocked"),
]

_ASK_CHIPS = [
    ("📍 Most Crowded", "Which zone has the highest crowd density?"),
    ("🧭 Safest Exit", "Which exit has the lowest congestion?"),
    ("📈 Next 15 Min", "What are the predicted crowd conditions in 15 minutes?"),
    ("🚨 Alerts & Cams", "Are there any active emergency incidents?"),
]


def _render_sim_player(sim_res: SimVideoResult, msg_idx: int) -> None:
    """Render an interactive heatmap simulation video player + download button right inside a chat bubble."""
    player_html = build_heatmap_player_html(sim_res, player_id=f"asst_sim_{msg_idx}")
    # Prefer st.iframe when available (zero deprecation warning), else components.html
    if hasattr(st, "iframe"):
        st.iframe(player_html, height=445)
    else:
        components.html(player_html, height=445)

    dl_c1, dl_c2 = st.columns([1.4, 2.0])
    if sim_res.mp4_bytes:
        dl_c1.download_button(
            "⬇️ Download Video (.mp4)",
            data=sim_res.mp4_bytes,
            file_name=f"crowdpulse_{sim_res.scenario}_heatmap.mp4",
            mime="video/mp4",
            key=f"asst_dl_mp4_{msg_idx}",
            width="stretch",
        )
    elif sim_res.webp_bytes:
        dl_c1.download_button(
            "⬇️ Download Animation (.webp)",
            data=sim_res.webp_bytes,
            file_name=f"crowdpulse_{sim_res.scenario}_heatmap.webp",
            mime="image/webp",
            key=f"asst_dl_webp_{msg_idx}",
            width="stretch",
        )
    dl_c2.caption(
        f"🎥 {sim_res.frames_count} frames · {sim_res.duration_sec}s · Peak {sim_res.peak_zone_id} ({sim_res.peak_risk:.0f}/100)"
    )


def _render_assistant(
    db: CrowdDatabase,
    venue: Any,
    last_res: Any,
    pred_report: Any,
    data_mode: str,
    closed_zones: set[str],
) -> None:
    hdr_l, hdr_r = st.columns([3.4, 0.9])
    hdr_l.markdown("#### 💬 AI Safety Chat & Heatmap Simulator")
    hdr_l.caption(
        "Chat naturally about live crowd risk, best exits, and forecasts — or ask me to **run a heatmap simulation video** (e.g., *\"simulate panic with 200 people and Z3 blocked\"*)."
    )
    if hdr_r.button("🗑️ Clear Chat", width="stretch", key="asst_clear_chat"):
        st.session_state["asst_chat_msgs"] = []
        st.rerun()

    locs_df = db.list_locations()
    em_df = db.get_emergency_incidents(status="ACTIVE", limit=30)
    cam_df = db.get_camera_health_events(only_unresolved=True, limit=30)

    router = SmartCrowdRouter(venue)
    exit_statuses = router.get_exit_statuses(last_res.zone_reports, closed_zones=closed_zones)
    evac_plan = router.zone_evacuation_plan(last_res.zone_reports, closed_zones=closed_zones)
    overall_risk = float(last_res.summary["overall_risk"])
    s_score, s_lbl, s_col = compute_safety_score(overall_risk)

    k1, k2, k3 = st.columns(3)
    k1.markdown(kpi_card("Safety Score", f"{s_score:.0f}/100", f"{s_lbl}", s_col), unsafe_allow_html=True)
    k2.markdown(kpi_card("Active Alerts", f"{len(em_df)}", "Emergency incidents", "#EF4444" if not em_df.empty else "#10B981"), unsafe_allow_html=True)
    off_cams = int((cam_df["status"] == "OFFLINE").sum()) if not cam_df.empty else 0
    k3.markdown(kpi_card("Offline Cameras", f"{off_cams}", "Need check", "#EF4444" if off_cams > 0 else "#10B981"), unsafe_allow_html=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # One-tap quick action chips (Heatmap Simulation Videos + Live Q&A)
    pending_prompt: str | None = None
    st.caption("**Quick Heatmap Simulation Videos:**")
    sc_cols = st.columns(len(_SIM_CHIPS))
    for i, (lbl, prompt) in enumerate(_SIM_CHIPS):
        if sc_cols[i].button(lbl, key=f"asst_sim_chip_{i}", width="stretch", type="primary" if i == 0 else "secondary"):
            pending_prompt = prompt

    st.caption("**Quick Questions:**")
    aq_cols = st.columns(len(_ASK_CHIPS))
    for i, (lbl, prompt) in enumerate(_ASK_CHIPS):
        if aq_cols[i].button(lbl, key=f"asst_ask_chip_{i}", width="stretch"):
            pending_prompt = prompt

    # Initialize chat history with a friendly welcome + live summary
    assistant = AIEmergencyAssistant()
    if "asst_chat_msgs" not in st.session_state or not st.session_state["asst_chat_msgs"]:
        intro = assistant.answer(
            question="Give me a live operational summary",
            zone_reports=last_res.zone_reports,
            pred_report=pred_report,
            exit_statuses=exit_statuses,
            evac_plan=evac_plan,
            locations_df=locs_df,
            active_incidents_df=em_df,
            camera_health_df=cam_df,
            overall_risk=overall_risk,
            data_mode=data_mode,
            closed_zones=closed_zones,
        )
        st.session_state["asst_chat_msgs"] = [
            {
                "role": "assistant",
                "content": intro.answer_markdown,
                "sources": intro.sources_used,
                "provenance": intro.data_provenance,
                "sim_video": None,
            }
        ]

    # Chatbox input bar (works both with Enter and Send icon)
    typed_prompt = st.chat_input(
        "Ask CrowdPulse AI or type 'run surge heatmap video with 200 people'...",
        key="asst_chat_input",
    )
    user_prompt = typed_prompt.strip() if (typed_prompt and typed_prompt.strip()) else pending_prompt

    # Render conversation history in a clean scrollable chat window
    chat_box = st.container(height=540, border=True)
    with chat_box:
        for idx, msg in enumerate(st.session_state["asst_chat_msgs"]):
            avatar = "🧑‍💼" if msg["role"] == "user" else "🤖"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg.get("sim_video") is not None:
                    _render_sim_player(msg["sim_video"], msg_idx=idx)
                if msg["role"] == "assistant" and msg.get("provenance"):
                    st.caption(f"Source: `{', '.join(msg.get('sources', []))}` • `{msg['provenance']}`")

        # Handle new user turn immediately inside the chat window
        if user_prompt:
            st.session_state["asst_chat_msgs"].append({"role": "user", "content": user_prompt})
            with st.chat_message("user", avatar="🧑‍💼"):
                st.markdown(user_prompt)

            with st.chat_message("assistant", avatar="🤖"):
                reply = assistant.answer(
                    question=user_prompt,
                    zone_reports=last_res.zone_reports,
                    pred_report=pred_report,
                    exit_statuses=exit_statuses,
                    evac_plan=evac_plan,
                    locations_df=locs_df,
                    active_incidents_df=em_df,
                    camera_health_df=cam_df,
                    overall_risk=overall_risk,
                    data_mode=data_mode,
                    closed_zones=closed_zones,
                )
                sim_res_obj: SimVideoResult | None = None
                if reply.sim_video_request is not None:
                    sreq = reply.sim_video_request
                    with st.spinner("Generating live heatmap simulation video..."):
                        sim_res_obj = generate_heatmap_simulation_video(
                            venue=venue,
                            scenario=str(sreq["scenario"]),
                            n_agents=int(sreq["n_agents"]),
                            panic_mode=bool(sreq["panic_mode"]),
                            closed_zones=set(sreq.get("closed_zones", [])),
                            sim_steps=50,
                            frame_stride=2,
                            fps=7.0,
                            width=680,
                            height=384,
                        )
                    final_md = sim_res_obj.summary_markdown
                    st.markdown(final_md)
                    _render_sim_player(sim_res_obj, msg_idx=len(st.session_state["asst_chat_msgs"]))
                else:
                    final_md = reply.answer_markdown
                    st.markdown(final_md)
                st.caption(f"Source: `{', '.join(reply.sources_used)}` • `{reply.data_provenance}`")

            # Keep last 16 messages (and cap stored heavy video frames to last 2 videos for Cloud Run RAM safety!)
            st.session_state["asst_chat_msgs"].append(
                {
                    "role": "assistant",
                    "content": final_md,
                    "sources": reply.sources_used,
                    "provenance": reply.data_provenance,
                    "sim_video": sim_res_obj,
                }
            )
            vid_count = 0
            for m in reversed(st.session_state["asst_chat_msgs"]):
                if m.get("sim_video") is not None:
                    vid_count += 1
                    if vid_count > 2:
                        m["sim_video"] = None
            st.session_state["asst_chat_msgs"] = st.session_state["asst_chat_msgs"][-16:]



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
    st.caption("Consolidates Emergency Incidents and Camera Health Events into one exportable audit timeline.")

    uni_df = db.get_unified_incident_records(limit=120)
    if uni_df.empty:
        st.info("No incident events logged across subsystems yet.")
    else:
        f1, f2 = st.columns(2)
        cat_f = f1.selectbox("Category Filter", ["ALL", "EMERGENCY", "CAMERA_HEALTH"], key="uni_cat")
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
    """Render the unified AI Assistant, Camera Health & Incidents tab."""
    st.subheader("AI Emergency Assistant & Camera Health")
    st_asst, st_cam, st_uni = st.tabs(
        [
            "🤖 AI Emergency Assistant",
            "📷 Camera Health Monitor",
            "📋 Unified Incidents & API",
        ]
    )
    with st_asst:
        _render_assistant(db, venue, last_res, pred_report, data_mode, closed_zones)
    with st_cam:
        _render_camera_health(db, venue)
    with st_uni:
        _render_unified_incidents_and_api(db, data_mode)
