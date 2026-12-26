"""CrowdPulse — AI-Powered Predictive Crowd Intelligence & Disaster Prevention System."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import uuid

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    ALERT_WEBHOOK_URL,
    CUSTOM_YOLO_MODEL_PATH,
    DEFAULT_CRITICAL_THRESHOLD,
    DEFAULT_RTSP_URL,
    DEFAULT_WARNING_THRESHOLD,
    DEFAULT_WATCH_THRESHOLD,
    EXTERNAL_REPORT_PATH,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    OUTPUTS_DIR,
    SAMPLES_DIR,
    SHANGHAITECH_YOLO_MODEL_PATH,
    TRAINING_REPORT_PATH,
    UPLOADS_DIR,
    YOLO_MODEL_NAME,
)
from config.venues import get_venue_presets, make_custom_grid_venue
from core.alerts import build_incident_report_html
from core.coordinators import CHANNELS, CoordinatorManager
from core.database import CrowdDatabase
from core.emergency_assistant import compute_safety_score
from core.emergency_detector import EmergencyThresholds
from core.face_engine import DEFAULT_COSINE_THRESHOLD, FaceRecognitionEngine
from core.identity_manager import IdentityManager
from core.identity_ui import render_identity_management_tab
from core.mobile_field import MobileCrowdAnalyzer
from core.mobile_ui import render_mobile_field_tab
from core.people_counter import BidirectionalPeopleCounter, classify_density_level, encode_frames_h264
from core.predictive_analytics import PredictiveCrowdAnalytics, train_and_evaluate_crowd_models
from core.report_generator import generate_incident_pdf, generate_session_pdf
from core.routing import SmartCrowdRouter
from core.safety_hub_ui import render_safety_hub_tab
from core.simulation import CrowdSimulator, SimulationParams, run_whatif_comparison, simulate_large_scale_venue
from core.ui_helpers import (
    inject_css,
    kpi_card,
    plot_forecast_fan,
    plot_historical_zones,
    plot_inout_analytics,
    plot_kaggle_calibration_curve,
    plot_kaggle_model_comparison,
    plot_live_timeline,
    plot_location_occupancy_bars,
    plot_macro_density_heatmap,
    plot_macro_evac_curve,
    plot_ml_actual_vs_predicted,
    plot_peak_hours_bars,
    plot_predictive_horizons,
    plot_risk_components_radar,
    plot_spatial_heatmap,
    plot_venue_routing_graph,
    plot_whatif_comparison,
    plot_zone_risk_bars,
    render_hero,
)
from core.video_pipeline import CrowdPulsePipeline, FrameAnalysisResult

st.set_page_config(
    page_title="CrowdPulse | Predictive Crowd Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()


# ---------------------------------------------------------------------------
# Cached shared resources
# ---------------------------------------------------------------------------
@st.cache_resource
def get_db() -> CrowdDatabase:
    db = CrowdDatabase()
    db.seed_historical_data_if_empty()
    db.seed_coordinators_if_empty()
    db.seed_locations_and_traffic_if_empty()
    return db


@st.cache_resource
def get_face_engine(_db: CrowdDatabase) -> FaceRecognitionEngine:
    return FaceRecognitionEngine(db=_db)


import gc


@st.cache_resource
def get_identity_manager(_db: CrowdDatabase) -> IdentityManager:
    mgr = IdentityManager(db=_db, auto_download_models=True)
    mgr.seed_fictional_identities_if_empty()
    gc.collect()
    return mgr


@st.cache_resource
def get_mobile_analyzer() -> MobileCrowdAnalyzer:
    return MobileCrowdAnalyzer()


db = get_db()
mobile_analyzer = get_mobile_analyzer()
presets = get_venue_presets()

# Ultra-light fast-path for mobile phones (?view=mobile): skips heavy SFace DNN + simulation startup
_mob_param = str(st.query_params.get("view", "")).lower()
if _mob_param == "mobile":
    st.markdown(
        "<div style='font-size:1.15rem;font-weight:800;color:#F8FAFC;margin-bottom:6px;'>"
        "🛡️ Crowd<span style='color:#00E5FF;'>Pulse</span> Mobile Field</div>",
        unsafe_allow_html=True,
    )
    if st.button("🖥️ Switch to Full Command Center", key="mob_exit_full"):
        st.query_params.clear()
        st.rerun()
    render_mobile_field_tab(
        db=db,
        coord_mgr=CoordinatorManager(db=db),
        venue=presets.get("festival_plaza", next(iter(presets.values()))),
        analyzer=mobile_analyzer,
        session_id="mobile_field",
    )
    st.stop()

face_engine = get_face_engine(db)
id_mgr = get_identity_manager(db)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "session_id": f"sess_{uuid.uuid4().hex[:8]}",
        "session_started": False,
        "venue_id": "festival_plaza",
        "source_mode": "Live Simulated CCTV",
        "sim_scenario": "festival_surge",
        "sim_obj": None,
        "sim_key": None,
        "pipeline": None,
        "pipeline_key": None,
        "last_result": None,
        "timeline": [],
        "closed_zones": set(),
        "whatif_comp": None,
        "is_running_live": False,
        "annotated_export_path": None,
        "uploaded_video_path": None,
        "live_frame_idx": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


# ---------------------------------------------------------------------------
# Sidebar Configuration Console
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='font-size:1.15rem;font-weight:800;color:#F8FAFC;margin-bottom:2px;'>"
        "🛡️ Crowd<span style='color:#00E5FF;'>Pulse</span> Controls</div>"
        "<div style='font-size:0.74rem;color:#94A3B8;margin-bottom:14px;'>"
        "AI Command &amp; Disaster Prevention</div>",
        unsafe_allow_html=True,
    )

    venue_options = list(presets.keys()) + ["custom_2x3"]
    venue_labels = {k: v.name for k, v in presets.items()}
    venue_labels["custom_2x3"] = "Custom Grid (2×3 Configurable)"

    selected_venue_id = st.selectbox(
        "Venue Layout",
        venue_options,
        format_func=lambda k: venue_labels[k],
        index=venue_options.index(st.session_state["venue_id"]) if st.session_state["venue_id"] in venue_options else 0,
    )
    if selected_venue_id == "custom_2x3":
        venue = make_custom_grid_venue("Custom Monitoring Arena", rows=2, cols=3, zone_area_m2=24.0)
    else:
        venue = presets[selected_venue_id]

    source_mode = st.radio(
        "Video Feed Source",
        ["Live Simulated CCTV", "Pre-Recorded Video", "Live Camera / RTSP"],
        index=["Live Simulated CCTV", "Pre-Recorded Video", "Live Camera / RTSP"].index(st.session_state["source_mode"]),
    )
    st.session_state["source_mode"] = source_mode

    detector_label_map = {
        "Simulation Telemetry (Fastest)": "sim_gt",
        "YOLOv8n + ByteTrack (Real CCTV)": "yolo_bytetrack",
        "Overhead Blob + Centroid": "blob_overhead",
        "OpenCV MOG2 + Centroid": "opencv_mog2",
    }
    default_det_idx = 0 if source_mode == "Live Simulated CCTV" else (1 if source_mode == "Live Camera / RTSP" else 2)
    det_label = st.selectbox("Detection & Tracking Engine", list(detector_label_map.keys()), index=default_det_idx)
    detector_mode = detector_label_map[det_label]
    yolo_weights_map = {f"Pretrained COCO ({YOLO_MODEL_NAME})": YOLO_MODEL_NAME}
    if CUSTOM_YOLO_MODEL_PATH.exists():
        yolo_weights_map["Kaggle Crowd/Head (Fine-Tuned)"] = str(CUSTOM_YOLO_MODEL_PATH)
    if SHANGHAITECH_YOLO_MODEL_PATH.exists():
        yolo_weights_map["ShanghaiTech Crowd/Head (Fine-Tuned)"] = str(SHANGHAITECH_YOLO_MODEL_PATH)
    yolo_weights_label = st.selectbox(
        "YOLO Model Weights",
        list(yolo_weights_map.keys()),
        index=0,
        disabled=(detector_mode != "yolo_bytetrack"),
        help="Switch between pretrained COCO full-body person detection and the Kaggle fine-tuned crowd head detector.",
    )
    selected_yolo_model = yolo_weights_map[yolo_weights_label]
    conf_thresh = st.slider("YOLO Confidence Threshold", 0.15, 0.75, 0.30, 0.05)

    st.markdown("---")
    st.markdown("**Feed Parameters**")
    sim_scenario = "festival_surge"
    sim_agents = 140
    sim_panic = False
    selected_video_path: Path | None = None
    rtsp_url = DEFAULT_RTSP_URL

    if source_mode == "Live Simulated CCTV":
        sim_scenario = st.selectbox(
            "Live Scenario",
            ["festival_surge", "railway_rush", "counterflow_clash", "stadium_evac", "normal_flow"],
            format_func=lambda s: {
                "festival_surge": "Festival Stage Surge",
                "railway_rush": "Railway Footbridge Rush",
                "counterflow_clash": "Counter-Flow Clash",
                "stadium_evac": "Stadium Exit Evacuation",
                "normal_flow": "Normal Balanced Flow",
            }[s],
        )
        sim_agents = st.slider("Live Crowd Size (Agents)", 40, 240, 145, 5)
        sim_panic = st.checkbox("Trigger Panic / Sprint Mode", value=False)
    elif source_mode == "Pre-Recorded Video":
        sample_files = sorted(SAMPLES_DIR.glob("*.mp4"))
        uploaded = st.file_uploader("Upload Video (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"])
        if uploaded is not None:
            up_path = UPLOADS_DIR / uploaded.name
            with open(up_path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.session_state["uploaded_video_path"] = str(up_path)
            selected_video_path = up_path
            st.success(f"Loaded upload: {uploaded.name}")
        elif sample_files:
            chosen_sample = st.selectbox(
                "Or Choose Bundled Sample Video",
                sample_files,
                format_func=lambda p: p.stem.replace("_", " ").title(),
            )
            selected_video_path = chosen_sample
        else:
            st.warning("No sample videos found yet. Run `python scripts/generate_samples.py`.")
    else:
        rtsp_url = st.text_input("Camera Index or RTSP / HTTP URL", value=DEFAULT_RTSP_URL or "0", help="Enter 0 for webcam or rtsp://user:pass@host/stream")

    st.markdown("---")
    st.markdown("**Visual Overlays**")
    oc1, oc2 = st.columns(2)
    show_heatmap = oc1.checkbox("Heatmap", value=True)
    show_zones = oc2.checkbox("Zones", value=True)
    show_boxes = oc1.checkbox("Boxes/IDs", value=True)
    show_vectors = oc2.checkbox("Vectors", value=True)
    show_trails = oc1.checkbox("Motion Trails", value=True)
    show_hotspots = oc2.checkbox("Hotspots", value=True)
    heatmap_style = st.selectbox(
        "Heatmap Color Scale",
        ["safety", "turbo"],
        format_func=lambda s: "Safety (Green → Yellow → Orange → Red)" if s == "safety" else "Turbo Spectrum",
    )
    heatmap_alpha = st.slider("Heatmap Opacity", 0.15, 0.75, 0.42, 0.05)

    st.markdown("---")
    st.markdown("**Alert Thresholds**")
    watch_th = st.slider("Watch", 20, 55, int(DEFAULT_WATCH_THRESHOLD), 2)
    warn_th = st.slider("Warning", 45, 78, int(DEFAULT_WARNING_THRESHOLD), 2)
    crit_th = st.slider("Critical", 65, 95, int(DEFAULT_CRITICAL_THRESHOLD), 2)
    webhook_url = st.text_input("Optional Alert Webhook URL", value=ALERT_WEBHOOK_URL, placeholder="https://hooks.slack.com/...")

    if st.button("Reset Session & Trackers", width="stretch"):
        st.session_state["session_id"] = f"sess_{uuid.uuid4().hex[:8]}"
        st.session_state["session_started"] = False
        st.session_state["sim_obj"] = None
        st.session_state["pipeline"] = None
        st.session_state["timeline"] = []
        st.session_state["last_result"] = None
        st.session_state["live_frame_idx"] = 0
        st.rerun()


# ---------------------------------------------------------------------------
# Initialize / sync pipeline & simulator
# ---------------------------------------------------------------------------
actual_detector_mode = "yolo_bytetrack" if detector_mode == "sim_gt" else detector_mode
p_key = (selected_venue_id, actual_detector_mode, selected_yolo_model, round(conf_thresh, 2), watch_th, warn_th, crit_th)
if st.session_state["pipeline"] is None or st.session_state["pipeline_key"] != p_key:
    st.session_state["pipeline"] = CrowdPulsePipeline(
        venue=venue,
        detector_mode=actual_detector_mode,
        conf_threshold=conf_thresh,
        watch_threshold=float(watch_th),
        warning_threshold=float(warn_th),
        critical_threshold=float(crit_th),
        db=db,
        webhook_url=webhook_url.strip(),
        yolo_model_name=selected_yolo_model,
    )
    st.session_state["pipeline_key"] = p_key
    st.session_state["venue_id"] = selected_venue_id

pipeline: CrowdPulsePipeline = st.session_state["pipeline"]

s_key = (selected_venue_id, sim_scenario, sim_agents, sim_panic)
if st.session_state["sim_obj"] is None or st.session_state["sim_key"] != s_key:
    st.session_state["sim_obj"] = CrowdSimulator(
        venue=venue,
        params=SimulationParams(
            scenario=sim_scenario,
            n_agents=sim_agents,
            panic_mode=sim_panic,
            bottleneck_severity=0.72,
            closed_exit_ids=tuple(st.session_state["closed_zones"]),
            seed=42,
        ),
    )
    st.session_state["sim_key"] = s_key

sim: CrowdSimulator = st.session_state["sim_obj"]


def _ensure_session_row(source_ref: str) -> str:
    sid = st.session_state["session_id"]
    if not st.session_state["session_started"]:
        db.create_session(
            session_id=sid,
            name=f"{venue.name} ({source_mode})",
            source_type=source_mode.lower().replace(" ", "_"),
            venue_id=venue.venue_id,
            source_ref=source_ref,
            detector_backend=detector_mode,
        )
        st.session_state["session_started"] = True
    return sid


def _record_timeline(res: FrameAnalysisResult) -> None:
    st.session_state["last_result"] = res
    st.session_state["timeline"].append(
        {
            "elapsed_sec": round(res.elapsed_sec, 1),
            "overall_risk": res.summary["overall_risk"],
            "total_count": res.summary["total_count"],
            "peak_density": res.summary["peak_density"],
            "avg_speed": res.summary["avg_speed"],
        }
    )
    if len(st.session_state["timeline"]) > 180:
        st.session_state["timeline"] = st.session_state["timeline"][-180:]


current_data_mode = "DEMO_MODE" if source_mode == "Live Simulated CCTV" else "LIVE_DATA"


def _step_simulation(steps: int = 1) -> FrameAnalysisResult:
    sid = _ensure_session_row(f"live_sim:{sim_scenario}")
    last = None
    for _ in range(steps):
        frame, agents = sim.step(dt=0.22)
        gt = agents if detector_mode == "sim_gt" else None
        last = pipeline.process_frame(
            frame,
            session_id=sid,
            elapsed_sec=sim.time_sec,
            show_heatmap=show_heatmap,
            show_boxes=show_boxes,
            show_trails=show_trails,
            show_vectors=show_vectors,
            show_zones=show_zones,
            heatmap_alpha=heatmap_alpha,
            ground_truth_agents=gt,
            closed_zones=st.session_state["closed_zones"],
            heatmap_style=heatmap_style,
            show_hotspots=show_hotspots,
            data_mode=current_data_mode,
        )
        _record_timeline(last)
    return last


# Warm-start so dashboard is never blank on first load
if st.session_state["last_result"] is None:
    _step_simulation(steps=6)

last_res: FrameAnalysisResult = st.session_state["last_result"]
_locs_top = db.list_locations()
_total_in_top = int(_locs_top["total_in"].sum()) if (not _locs_top.empty and "total_in" in _locs_top.columns) else 0
_total_out_top = int(_locs_top["total_out"].sum()) if (not _locs_top.empty and "total_out" in _locs_top.columns) else 0
_total_cap_top = int(_locs_top["max_capacity"].sum()) if (not _locs_top.empty and "max_capacity" in _locs_top.columns) else 225
_cams_online_top = int((_locs_top["camera_status"] == "ONLINE").sum()) if (not _locs_top.empty and "camera_status" in _locs_top.columns) else 0
_cams_ready_top = int((_locs_top["camera_status"].isin(["ONLINE", "READY"])).sum()) if (not _locs_top.empty and "camera_status" in _locs_top.columns) else 0
_cams_total_top = len(_locs_top)

_pred_engine = PredictiveCrowdAnalytics(db=db)
pred_report = _pred_engine.forecast(
    zone_reports=last_res.zone_reports,
    timeline_rows=st.session_state["timeline"],
    max_capacity=max(_total_cap_top, sum(z.safe_capacity for z in venue.zones)),
    current_gate_crowd=None,
    data_mode=current_data_mode,
)
_active_incidents_df = db.get_emergency_incidents(status="ACTIVE", limit=60)

render_hero(
    venue.name,
    last_res.summary["risk_level"],
    last_res.summary["risk_color"],
    last_res.backend_used,
)


# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_live, tab_mobile, tab_counter, tab_identity, tab_safety, tab_pred, tab_route, tab_coord, tab_sim, tab_hist = st.tabs(
    [
        "📡 Live Command Center",
        "📸 Mobile Field Camera",
        "👥 Face & People Counter",
        "🆔 Face Recognition & Identity Management",
        "🤖 Safety, Objects & AI Assistant",
        "📈 Predictive Risks & Alerts",
        "🧭 Smart Routing & Actions",
        "📱 Zone Coordinators",
        "🧪 What-If Digital Twin",
        "🗂️ Historical Analytics",
    ]
)

# Pre-load cross-module alerts once per rerun for unified Command Center visibility
_ab_pending_df = db.get_abandoned_object_alerts(status="PENDING_REVIEW", limit=40)
_cam_offline_df = db.get_camera_health_events(only_unresolved=True, limit=40)
_mob_cams_top = db.list_mobile_cameras(only_active=True)
_mob_reps_top = db.list_blind_spot_reports(limit=10)
_safety_score_top, _safety_lbl_top, _safety_col_top = compute_safety_score(last_res.summary["overall_risk"])

# =========================== TAB 1: LIVE COMMAND CENTER ===========================
with tab_live:
    # Compact Mobile Blind-Spot Coverage indicator when citizens/coordinators submit field reports
    if not _mob_cams_top.empty or not _mob_reps_top.empty:
        _latest_rep_txt = ""
        if not _mob_reps_top.empty:
            _lr = _mob_reps_top.iloc[0]
            _latest_rep_txt = f" • Latest: **{_lr['area_label']} ({_lr['zone_id']})** — {int(_lr['peak_count'])} pax ({float(_lr['density_ppm2']):.2f}/m², {_lr['safety_level']})"
        st.info(f"📱 **Mobile Blind-Spot Coverage Active:** **{len(_mob_cams_top)}** registered mobile camera(s), **{len(_mob_reps_top)}** recent field report(s){_latest_rep_txt}. Open **📸 Mobile Field Camera** to add cameras or review feeds.")
    # Explicit data-source provenance & anonymous tracking pill
    mode_badge_col = "#F59E0B" if current_data_mode == "DEMO_MODE" else "#10B981"
    mode_badge_lbl = (
        "SIMULATED / DEMO MODE — Physics Simulation (switch Video Feed Source to Pre-Recorded Video or Live Camera / RTSP for real feeds)"
        if current_data_mode == "DEMO_MODE"
        else f"LIVE DATA — Processing Real Video / Camera Feed ({source_mode})"
    )
    st.markdown(
        f"<div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;"
        f"background:{mode_badge_col}18;border:1px solid {mode_badge_col}66;border-radius:8px;"
        f"padding:6px 12px;margin-bottom:8px;font-size:0.78rem;color:{mode_badge_col};font-weight:700;'>"
        f"<span>{'🧪 ' if current_data_mode == 'DEMO_MODE' else '📡 '}{mode_badge_lbl}</span>"
        f"<span style='color:#38BDF8;'>🛡️ ANONYMOUS TRACKING (No Facial Identity Stored in Live Crowd Pipeline)</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Compact Centralized Command Filters (Venue shown in sidebar; Camera, Zone, Time Period inline)
    with st.expander("🎛️ Command Center Filters (Camera, Zone, Time Period)", expanded=False):
        fl1, fl2, fl3 = st.columns(3)
        _cam_filter_opts = ["ALL"] + (_locs_top["location_id"].tolist() if (not _locs_top.empty and "location_id" in _locs_top.columns) else ["LOC-G1"])
        _sel_cam_filter = fl1.selectbox("Camera Filter", _cam_filter_opts, key="cc_cam_filter")
        _sel_zone_filter = fl2.selectbox("Zone Filter", ["ALL"] + [z.zone_id for z in venue.zones], key="cc_zone_filter")
        _sel_time_filter = fl3.selectbox("Time Period", ["Live Session", "Last 1 Hour", "Last 24 Hours", "Last 7 Days"], key="cc_time_filter")
        if _sel_zone_filter != "ALL" and _sel_zone_filter in last_res.zone_reports:
            zr = last_res.zone_reports[_sel_zone_filter]
            st.caption(f"Filtered Zone **{zr.zone_name} ({zr.zone_id})**: {zr.count} pax • {zr.density_ppm2:.2f} p/m² • Risk {zr.risk_score:.0f}/100 ({zr.risk_level}) • Camera: `{_sel_cam_filter}` • Window: `{_sel_time_filter}`")

    # Expanded Admin Command-Center KPI matrix (3 rows x 4 cards)
    eta = last_res.summary.get("eta_critical_sec")
    eta_text = "BREACHED" if eta == 0 else (f"~{eta}s" if eta else ">15m")
    eta_color = "#EF4444" if eta == 0 else ("#F59E0B" if (eta and eta < 120) else "#10B981")
    peak_z_rep = max(last_res.zone_reports.values(), key=lambda r: r.density_ppm2)
    high_risk_zones = [r.zone_id for r in last_res.zone_reports.values() if r.risk_score >= 60]
    p15 = next((h for h in pred_report.horizons if h.horizon_min == 15), None)
    active_em_count = len(_active_incidents_df)
    _off_cam_n = int((_cam_offline_df["status"] == "OFFLINE").sum()) if not _cam_offline_df.empty else 0
    _evac_status = "EVACUATE" if _safety_score_top < 35 else ("STANDBY" if _safety_score_top < 60 else "NORMAL")
    _evac_col = "#EF4444" if _evac_status == "EVACUATE" else ("#F97316" if _evac_status == "STANDBY" else "#10B981")
    _cap_util_pct = (last_res.summary["total_count"] / max(1, _total_cap_top)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        kpi_card("Safety Score (0-100)", f"{_safety_score_top:.0f}", f"{_safety_lbl_top} · Risk {last_res.summary['overall_risk']:.0f}", _safety_col_top),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card("Total Crowd", f"{last_res.summary['total_count']} pax", f"{_cap_util_pct:.0f}% of {_total_cap_top} cap", "#00E5FF"),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card("Gate Entries / Exits", f"{_total_in_top} / {_total_out_top}", f"Net gate flow: {_total_in_top - _total_out_top:+d}", "#3B82F6"),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card(
            "Peak Density",
            f"{last_res.summary['peak_density']:.2f} /m²",
            f"{peak_z_rep.zone_id} · LOS {peak_z_rep.los_grade}",
            "#EF4444" if last_res.summary["peak_density"] >= 4.0 else ("#F97316" if last_res.summary["peak_density"] >= 2.0 else ("#FACC15" if last_res.summary["peak_density"] >= 1.0 else "#10B981")),
        ),
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        kpi_card(
            "Predicted (+15m)",
            f"{p15.predicted_density_ppm2:.2f} /m²" if p15 else "-",
            f"{p15.predicted_crowd:.0f} pax · {p15.confidence_pct:.0f}% conf." if p15 else "No forecast",
            p15.predicted_color if p15 else "#94A3B8",
        ),
        unsafe_allow_html=True,
    )
    m2.markdown(
        kpi_card(
            "Emergency Alerts",
            f"{active_em_count}",
            f"High-Risk: {', '.join(high_risk_zones) if high_risk_zones else 'None'}",
            "#EF4444" if active_em_count > 0 else "#10B981",
        ),
        unsafe_allow_html=True,
    )
    m3.markdown(
        kpi_card(
            "Unattended Objects",
            f"{len(_ab_pending_df)}",
            "Human review required" if not _ab_pending_df.empty else "Clear — none pending",
            "#F97316" if not _ab_pending_df.empty else "#10B981",
        ),
        unsafe_allow_html=True,
    )
    m4.markdown(
        kpi_card(
            "Cameras / Evac",
            f"{max(0, _cams_ready_top - _off_cam_n)}/{_cams_total_top} UP",
            f"Evac: {_evac_status} · ETA {eta_text}",
            _evac_col if _off_cam_n == 0 else "#EF4444",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # Control bar for current source mode
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.25, 1.15, 1.15, 2.45])
    video_slot = st.empty()

    if source_mode == "Live Simulated CCTV":
        btn_live = ctrl_col1.button("▶ Run Live Burst", type="primary", width="stretch", help="Streams 20 live simulated CCTV frames through the AI pipeline.")
        btn_step = ctrl_col2.button("⏭ Step Frame", width="stretch")
        live_delay = ctrl_col3.select_slider("Frame Delay", options=[0.0, 0.04, 0.08, 0.15], value=0.04, format_func=lambda x: f"{int(x*1000)}ms")
        ctrl_col4.caption("Live physics simulation renders multi-zone crowd behavior in real time and runs density, pressure, anomaly, and predictive risk engines.")

        if btn_step:
            _step_simulation(steps=1)
            st.rerun()

        if btn_live:
            prog = st.progress(0.0, text="Streaming live frames...")
            main_v, main_h = st.columns([1.65, 1.0])
            live_img_ph = main_v.empty()
            live_heat_ph = main_h.empty()
            for i in range(20):
                last_res = _step_simulation(steps=1)
                rgb = cv2.cvtColor(last_res.annotated_bgr, cv2.COLOR_BGR2RGB)
                live_img_ph.image(rgb, caption=f"Live CCTV Feed • T+{last_res.elapsed_sec:.1f}s • Risk {last_res.summary['overall_risk']:.0f}/100", width="stretch")
                live_heat_ph.plotly_chart(plot_spatial_heatmap(last_res.density_grid, venue), width="stretch", key=f"hm_live_{i}")
                prog.progress((i + 1) / 20.0, text=f"Streaming frame {i+1}/20 | Risk: {last_res.summary['overall_risk']:.0f}/100 | Count: {last_res.summary['total_count']}")
                if live_delay > 0:
                    time.sleep(live_delay)
            prog.empty()
            st.rerun()

    elif source_mode == "Pre-Recorded Video":
        btn_analyze = ctrl_col1.button("▶ Analyze Video", type="primary", width="stretch", disabled=(selected_video_path is None))
        frame_skip = ctrl_col2.selectbox("Frame Skip", [1, 2, 3, 5], index=1)
        max_frames = ctrl_col3.selectbox("Max Frames", [45, 75, 120, 200], index=1)
        export_mp4 = ctrl_col4.checkbox("Export Annotated MP4 Video", value=True)

        if btn_analyze and selected_video_path is not None:
            sid = _ensure_session_row(selected_video_path.name)
            pipeline.reset()
            st.session_state["timeline"] = []
            cap = cv2.VideoCapture(str(selected_video_path))
            if not cap.isOpened():
                st.error(f"Could not open video file: {selected_video_path}")
            else:
                src_fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
                out_path = OUTPUTS_DIR / f"annotated_{selected_video_path.stem}_{int(time.time())}.mp4"
                writer = None
                if export_mp4:
                    writer = cv2.VideoWriter(
                        str(out_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        max(5.0, src_fps / frame_skip),
                        (FRAME_WIDTH, FRAME_HEIGHT),
                    )
                main_v, main_h = st.columns([1.65, 1.0])
                v_ph = main_v.empty()
                h_ph = main_h.empty()
                prog = st.progress(0.0, text="Processing pre-recorded video...")
                processed = 0
                raw_idx = 0
                while cap.isOpened() and processed < max_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    raw_idx += 1
                    if raw_idx % frame_skip != 0:
                        continue
                    t_sec = raw_idx / max(1.0, src_fps)
                    last_res = pipeline.process_frame(
                        frame,
                        session_id=sid,
                        elapsed_sec=t_sec,
                        show_heatmap=show_heatmap,
                        show_boxes=show_boxes,
                        show_trails=show_trails,
                        show_vectors=show_vectors,
                        show_zones=show_zones,
                        heatmap_alpha=heatmap_alpha,
                        closed_zones=st.session_state["closed_zones"],
                        log_interval_sec=0.8,
                        heatmap_style=heatmap_style,
                        show_hotspots=show_hotspots,
                        data_mode="LIVE_DATA",
                    )
                    _record_timeline(last_res)
                    if writer is not None:
                        writer.write(last_res.annotated_bgr)
                    v_ph.image(
                        cv2.cvtColor(last_res.annotated_bgr, cv2.COLOR_BGR2RGB),
                        caption=f"Video: {selected_video_path.name} • Frame {raw_idx} • Backend: {last_res.backend_used}",
                        width="stretch",
                    )
                    if processed % 4 == 0:
                        h_ph.plotly_chart(plot_spatial_heatmap(last_res.density_grid, venue), width="stretch", key=f"hm_vid_{processed}")
                    processed += 1
                    prog.progress(processed / float(max_frames), text=f"Processed {processed}/{max_frames} frames • Peak Risk {last_res.summary['overall_risk']:.0f}")

                cap.release()
                if writer is not None:
                    writer.release()
                    st.session_state["annotated_export_path"] = str(out_path)
                prog.empty()
                st.success(f"Completed analyzing {processed} frames from **{selected_video_path.name}** ({last_res.backend_used}).")
                st.rerun()

        if st.session_state.get("annotated_export_path") and Path(st.session_state["annotated_export_path"]).exists():
            exp_path = Path(st.session_state["annotated_export_path"])
            with open(exp_path, "rb") as f:
                st.download_button(
                    f"⬇️ Download Annotated Video ({exp_path.name})",
                    data=f.read(),
                    file_name=exp_path.name,
                    mime="video/mp4",
                )

    else:  # Live Camera / RTSP
        btn_stream = ctrl_col1.button("▶ Capture Live Stream (25 frames)", type="primary", width="stretch")
        ctrl_col2.caption(f"Target: `{rtsp_url or '0'}`")
        if btn_stream:
            src = int(rtsp_url) if rtsp_url.strip().isdigit() else rtsp_url.strip()
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                st.error(
                    "Unable to open camera or RTSP stream from this environment. "
                    "Use **Live Simulated CCTV** or **Pre-Recorded Video**, or provide a reachable public RTSP/HTTP stream URL."
                )
            else:
                sid = _ensure_session_row(f"stream:{rtsp_url}")
                v_ph = st.empty()
                t0 = time.time()
                for _ in range(25):
                    ret, frame = cap.read()
                    if not ret:
                        break
                    last_res = pipeline.process_frame(
                        frame,
                        session_id=sid,
                        elapsed_sec=time.time() - t0,
                        show_heatmap=show_heatmap,
                        show_boxes=show_boxes,
                        show_trails=show_trails,
                        show_vectors=show_vectors,
                        show_zones=show_zones,
                        heatmap_alpha=heatmap_alpha,
                        closed_zones=st.session_state["closed_zones"],
                        heatmap_style=heatmap_style,
                        show_hotspots=show_hotspots,
                        data_mode="LIVE_DATA",
                    )
                    _record_timeline(last_res)
                    v_ph.image(cv2.cvtColor(last_res.annotated_bgr, cv2.COLOR_BGR2RGB), width="stretch")
                cap.release()
                st.rerun()

    # Main visual feed + live spatial heatmap
    col_feed, col_heat = st.columns([1.65, 1.0])
    with col_feed:
        st.image(
            cv2.cvtColor(last_res.annotated_bgr, cv2.COLOR_BGR2RGB),
            caption=f"CrowdPulse Tactical Feed • Backend: {last_res.backend_used} • T+{last_res.elapsed_sec:.1f}s • Risk: {last_res.summary['overall_risk']:.1f}/100 ({last_res.summary['risk_level']})",
            width="stretch",
        )
    with col_heat:
        st.plotly_chart(plot_spatial_heatmap(last_res.density_grid, venue), width="stretch")

    # Bottom analytics row: Zone Risk Bars + Real-Time Timeline
    c_bar, c_tl = st.columns([1.0, 1.35])
    with c_bar:
        st.plotly_chart(plot_zone_risk_bars(last_res.zone_reports), width="stretch")
    with c_tl:
        tl_df = pd.DataFrame(st.session_state["timeline"])
        st.plotly_chart(plot_live_timeline(tl_df), width="stretch")

    # Zone Status Table
    zone_rows = [
        {
            "Zone": f"{r.zone_id} — {r.zone_name}",
            "Count": r.count,
            "Density (p/m²)": r.density_ppm2,
            "LOS": f"{r.los_grade} ({r.los_label})",
            "Avg Speed (m/s)": r.mean_speed_mps,
            "Pressure": r.crowd_pressure,
            "Chaos Entropy": r.direction_entropy,
            "Anomaly Score": r.anomaly_score,
            "Behavior": r.behavior_tag,
            "Risk (0-100)": r.risk_score,
            "Level": r.risk_level,
            "Trend (/min)": f"{r.trend_per_min:+.1f}",
        }
        for r in sorted(last_res.zone_reports.values(), key=lambda x: -x.risk_score)
    ]
    st.dataframe(pd.DataFrame(zone_rows), width="stretch", hide_index=True)

    # Ranked congestion hotspots detected from live density grid
    if last_res.hotspots:
        st.markdown("#### 🔥 Active Congestion Hotspots")
        hs_rows = [
            {
                "Hotspot": f"HS#{i}",
                "Zone": f"{h['zone_id']} — {h['zone_name']}",
                "Severity": h["severity"],
                "Peak Heat (0–1)": h["peak_heat"],
                "Est. People in Zone": h["est_people"],
                "Location (norm)": f"({h['x_norm']:.2f}, {h['y_norm']:.2f})",
            }
            for i, h in enumerate(last_res.hotspots, start=1)
        ]
        st.dataframe(pd.DataFrame(hs_rows), width="stretch", hide_index=True)


# =========================== TAB 2: PREDICTIVE RISKS & ALERTS ===========================
with tab_pred:
    st.subheader("Predictive Crowd Analytics (+5 to +30 min), Emergency Detection & Reports")

    # Data mode badge (honest distinction between DEMO MODE and LIVE DATA)
    pm_col = "#F59E0B" if pred_report.data_mode == "DEMO_MODE" else "#10B981"
    st.markdown(
        f"<div style='font-size:0.78rem;color:{pm_col};background:{pm_col}18;border:1px solid {pm_col}55;"
        f"border-radius:6px;padding:5px 10px;display:inline-block;margin-bottom:8px;font-weight:700;'>"
        f"{'DEMO MODE · ' if pred_report.data_mode == 'DEMO_MODE' else 'LIVE DATA · '}"
        f"Historical basis: {pred_report.historical_samples} SQLite crossings | "
        f"Trend: {pred_report.current_trend_per_min:+.1f} pax/min | "
        f"Solid = Actual · Dashed = Forecast</div>",
        unsafe_allow_html=True,
    )

    if pred_report.overcrowding_warnings:
        for w_msg in pred_report.overcrowding_warnings[:2]:
            st.warning(f"⚠️ **Predictive Overcrowding Alert:** {w_msg}")

    # 4 horizon KPI cards (+5, +10, +15, +30 min)
    hc_cols = st.columns(4)
    for col_box, hp in zip(hc_cols, pred_report.horizons):
        tag = "⚠ HIGH" if hp.will_overcrowd else f"{hp.predicted_level}"
        col_box.markdown(
            kpi_card(
                f"+{hp.horizon_min}m ({hp.target_time_label})",
                f"{hp.predicted_crowd:.0f} pax",
                f"{hp.predicted_density_ppm2:.2f}/m² · {hp.confidence_pct:.0f}% · {tag}",
                hp.predicted_color,
            ),
            unsafe_allow_html=True,
        )

    lp1, lp2 = st.columns([1.65, 1.0])
    with lp1:
        st.plotly_chart(plot_predictive_horizons(pred_report), width="stretch")
    with lp2:
        st.markdown("**Peak Crowd Hours (Historical SQLite)**")
        if pred_report.peak_hours:
            pk_rows = [
                {
                    "Hour (UTC)": p.hour_label,
                    "Avg Entries / Day": p.avg_entries,
                    "Peak Flag": "PEAK" if p.is_projected_peak else "HIGH",
                }
                for p in pred_report.peak_hours
            ]
            st.dataframe(pd.DataFrame(pk_rows), width="stretch", hide_index=True)
        else:
            st.info("No historical crossing data logged yet.")
        st.markdown("**Horizon Forecast Details**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Horizon": f"+{hp.horizon_min}m",
                        "Est. Range": f"{hp.lower_crowd:.0f}–{hp.upper_crowd:.0f}",
                        "Density": f"{hp.predicted_density_ppm2:.2f}/m²",
                        "Conf.": f"{hp.confidence_pct:.0f}%",
                    }
                    for hp in pred_report.horizons
                ]
            ),
            width="stretch",
            hide_index=True,
        )

    st.markdown("---")
    st.markdown("### Short-Horizon Zone Forecast (T+30s to T+300s)")
    zone_ids = sorted(last_res.zone_reports.keys())
    default_hot = max(last_res.zone_reports.values(), key=lambda r: r.risk_score).zone_id
    sel_zid = st.selectbox(
        "Inspect Zone Forecast & Factor Breakdown",
        zone_ids,
        index=zone_ids.index(default_hot),
        format_func=lambda z: f"{z} — {last_res.zone_reports[z].zone_name} (Risk {last_res.zone_reports[z].risk_score:.0f})",
    )
    sel_rep = last_res.zone_reports[sel_zid]

    fc1, fc2 = st.columns([1.45, 1.0])
    with fc1:
        st.plotly_chart(plot_forecast_fan(sel_rep), width="stretch")
    with fc2:
        st.plotly_chart(plot_risk_components_radar(sel_rep), width="stretch")

    # Forecast table
    f_rows = [
        {
            "Horizon": f"T+{f.horizon_sec}s",
            "Predicted Count": f.predicted_count,
            "Predicted Density (p/m²)": f.predicted_density,
            "Predicted Risk": f.predicted_risk,
            "Confidence Band": f"{f.lower_risk:.0f} – {f.upper_risk:.0f}",
        }
        for f in sel_rep.forecasts
    ]
    st.dataframe(pd.DataFrame(f_rows), width="stretch", hide_index=True)

    st.markdown("---")
    # Smart Emergency Detection & Configurable Thresholds
    st.markdown("### 🚨 Smart Emergency Detection & AI Incident Reports (PDF)")
    with st.expander("⚙️ Configure Emergency Detection Thresholds", expanded=False):
        tc1, tc2, tc3, tc4 = st.columns(4)
        th_surge = tc1.slider("Sudden Surge Δ (p/m²)", 0.3, 2.0, float(pipeline.emergency_detector.thresholds.surge_delta_ppm2), 0.05)
        th_stamp = tc2.slider("Stampede Density (p/m²)", 1.8, 4.5, float(pipeline.emergency_detector.thresholds.stampede_density_ppm2), 0.1)
        th_exit = tc3.slider("Exit Congestion (p/m²)", 1.0, 3.5, float(pipeline.emergency_detector.thresholds.exit_congestion_ppm2), 0.1)
        th_anom = tc4.slider("Movement Anomaly Cutoff", 0.40, 0.90, float(pipeline.emergency_detector.thresholds.movement_anomaly_score), 0.02)
        pipeline.emergency_detector.thresholds = EmergencyThresholds(
            surge_delta_ppm2=th_surge,
            stampede_density_ppm2=th_stamp,
            exit_congestion_ppm2=th_exit,
            movement_anomaly_score=th_anom,
        )

    incidents_df = db.get_emergency_incidents(limit=40)
    eh1, eh2, eh3, eh4 = st.columns([1.85, 1.0, 1.35, 1.0])
    eh1.markdown(f"**Detected Incidents ({len(incidents_df)} logged, {len(_active_incidents_df)} active)**")
    if eh2.button("✅ ACK Incidents", width="stretch", disabled=_active_incidents_df.empty):
        db.acknowledge_all_incidents()
        st.rerun()

    exec_pdf_bytes = generate_session_pdf(
        session_name=st.session_state["session_id"],
        venue_name=venue.name,
        summary=last_res.summary,
        zone_reports=last_res.zone_reports,
        recommendations=last_res.recommendations,
        alerts=pipeline.alerts.recent_events,
        incidents=incidents_df.to_dict("records") if not incidents_df.empty else [],
        pred_report=pred_report,
        data_mode=current_data_mode,
    )
    eh3.download_button(
        "📕 Exec Report (PDF)",
        data=exec_pdf_bytes,
        file_name=f"crowdpulse_executive_{st.session_state['session_id']}.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )

    html_report = build_incident_report_html(
        session_name=st.session_state["session_id"],
        venue_name=venue.name,
        summary=last_res.summary,
        zone_reports=last_res.zone_reports,
        recommendations=last_res.recommendations,
        alerts=pipeline.alerts.recent_events,
    )
    eh4.download_button(
        "📄 Report (HTML)",
        data=html_report,
        file_name=f"crowdpulse_report_{st.session_state['session_id']}.html",
        mime="text/html",
        width="stretch",
    )

    if incidents_df.empty:
        st.info("No emergency incidents detected yet. Run a Live Burst or process a crowded video to trigger automatic detection.")
    else:
        for _, ir in incidents_df.head(8).iterrows():
            sev = str(ir["severity"])
            col = "#EF4444" if sev == "CRITICAL" else ("#F97316" if sev == "HIGH" else "#F59E0B")
            status_val = str(ir["status"])
            inc_id = int(ir["incident_id"])
            ic_main, ic_btn1, ic_btn2 = st.columns([3.8, 0.85, 0.85])
            ic_main.markdown(
                f"""
                <div class="cp-rec-card" style="--accent:{col}; padding:10px 14px; margin-bottom:6px;">
                  <div class="cp-rec-head">
                    <div>
                      <span class="cp-badge" style="background:{col}22;color:{col};border:1px solid {col}66;">{sev}</span>
                      &nbsp;<strong>{str(ir['incident_type']).replace('_', ' ')}</strong>
                      <span style="color:#94A3B8;font-size:0.78rem;">&bull; {ir['zone_id']} {ir['zone_name']} &bull; {str(ir['detected_at'])[:19]}Z &bull; {ir['data_mode']}</span>
                    </div>
                    <span style="font-size:0.72rem;color:{'#10B981' if status_val == 'RESOLVED' else '#FBBF24'};font-family:'JetBrains Mono',monospace;">{status_val}</span>
                  </div>
                  <div style="font-size:0.84rem;color:#E2E8F0;">Density: <strong>{float(ir['density_before']):.2f} → {float(ir['density_during']):.2f} p/m²</strong> ({int(ir['count_before'])} → {int(ir['count_during'])} pax) &bull; Route: <code>{ir['evacuation_route']}</code></div>
                  <div style="font-size:0.78rem;color:#94A3B8;margin-top:3px;">{ir['recommended_response']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if status_val != "RESOLVED":
                if ic_btn1.button("Resolve", key=f"res_inc_{inc_id}", width="stretch"):
                    db.update_incident_status(inc_id, "RESOLVED")
                    st.rerun()
            else:
                ic_btn1.caption("✅ Resolved")
            inc_pdf = generate_incident_pdf(dict(ir), venue_name=venue.name)
            ic_btn2.download_button(
                "⬇ PDF",
                data=inc_pdf,
                file_name=f"crowdpulse_incident_{inc_id}.pdf",
                mime="application/pdf",
                key=f"pdf_inc_{inc_id}",
                width="stretch",
            )

    st.markdown("---")
    st.markdown("### 🤖 ML Crowd Prediction Training & Validation (Scikit-Learn)")
    st.caption(
        "Trains **RandomForestRegressor** and **GradientBoostingRegressor** on a strict chronological 75/25 split "
        "(using real SQLite crossing history when ≥48 hourly buckets exist, otherwise clearly labeled **SIMULATED** seasonal backfill)."
    )
    ml_c1, ml_c2 = st.columns([1.2, 2.8])
    if ml_c1.button("▶ Train & Evaluate ML Models", type="primary", width="stretch", key="ml_train_btn"):
        with st.spinner("Training RandomForest & GradientBoosting on chronological split..."):
            ml_res = train_and_evaluate_crowd_models(db=db, max_capacity=max(_total_cap_top, 225), horizon_steps=1)
            st.session_state["ml_pred_eval"] = ml_res
            st.toast(f"Best model: {ml_res['best_model']} (MAE {ml_res['best_metrics']['mae']:.2f})")
    ml_eval = st.session_state.get("ml_pred_eval")
    if ml_eval:
        bm = ml_eval["best_metrics"]
        ml_c2.success(
            f"Best: **{ml_eval['best_model']}** • Source: `{ml_eval['dataset_source']}` • "
            f"Test MAE: **{bm['mae']:.2f}** | RMSE: **{bm['rmse']:.2f}** | R²: **{bm['r2']:.3f}** "
            f"({ml_eval['test_samples']} held-out hours)"
        )
        mc1, mc2 = st.columns([1.0, 1.8])
        with mc1:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Model": mname, **mvals}
                        for mname, mvals in ml_eval["models"].items()
                    ]
                ),
                width="stretch",
                hide_index=True,
            )
        with mc2:
            st.plotly_chart(plot_ml_actual_vs_predicted(ml_eval["validation_curve"], ml_eval["best_model"]), width="stretch")
    else:
        ml_runs = db.get_prediction_model_runs(limit=3)
        if not ml_runs.empty:
            ml_c2.info(f"Last trained: **{ml_runs.iloc[0]['model_name']}** ({ml_runs.iloc[0]['dataset_source']}) — Test MAE {ml_runs.iloc[0]['mae']:.2f}, R² {ml_runs.iloc[0]['r2']:.3f}")
        else:
            ml_c2.info("Click **Train & Evaluate ML Models** to run chronological validation and plot Actual vs. Predicted.")

    st.markdown("---")
    ah1, ah2 = st.columns([3.0, 1.2])
    ah1.markdown("### Early Warning Alert Log")
    if ah2.button("✅ Acknowledge All Alerts", width="stretch"):
        db.acknowledge_all_alerts()
        st.toast("All active alerts acknowledged.")
        st.rerun()

    alerts_df = db.get_alerts(limit=40)
    if alerts_df.empty:
        st.info("No warnings triggered yet. Run a Live Burst or raise crowd density to test automated escalation.")
    else:
        for _, row in alerts_df.head(10).iterrows():
            sev = row["severity"]
            col = "#EF4444" if sev == "CRITICAL" else "#F97316"
            ack_tag = "ACKNOWLEDGED" if row["acknowledged"] else "ACTIVE"
            st.markdown(
                f"""
                <div class="cp-rec-card" style="--accent:{col};">
                  <div class="cp-rec-head">
                    <div><span class="cp-badge" style="background:{col}22;color:{col};border:1px solid {col}55;">{sev}</span>
                    &nbsp;<strong>{row['zone_name']} ({row['zone_id']})</strong>
                    <span style="color:#94A3B8;font-size:0.8rem;">&bull; {row['behavior_tag']} &bull; Risk {row['risk_score']:.0f}</span></div>
                    <span style="font-size:0.72rem;color:{'#10B981' if row['acknowledged'] else '#FBBF24'};font-family:'JetBrains Mono',monospace;">{ack_tag}</span>
                  </div>
                  <div style="font-size:0.88rem;color:#E2E8F0;">{row['message']}</div>
                  <div style="font-size:0.8rem;color:#94A3B8;margin-top:4px;">Action: {row['recommendation']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================== TAB 3: SMART ROUTING & ACTIONS ===========================
with tab_route:
    st.subheader("Intelligent Evacuation Assistant & Authority Action Playbook")
    router = SmartCrowdRouter(venue)

    # Live Emergency Exit Status Strip
    exit_statuses = router.get_exit_statuses(last_res.zone_reports, closed_zones=st.session_state["closed_zones"])
    if exit_statuses:
        st.markdown("**Emergency Exit Status**")
        ex_cols = st.columns(len(exit_statuses))
        for ec, es in zip(ex_cols, exit_statuses):
            ec.markdown(
                kpi_card(
                    f"EXIT {es['exit_id']}",
                    es["status"],
                    f"{es['exit_name']} · {es['density_ppm2']:.2f} /m² ({es['occupancy_pct']:.0f}%)",
                    es["color"],
                ),
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    rc1, rc2 = st.columns([1.0, 1.55])
    with rc1:
        origin_z = st.selectbox(
            "Source Zone (Evacuate / Divert From)",
            [z.zone_id for z in venue.zones],
            index=min(1, len(venue.zones) - 1),
            format_func=lambda z: f"{z} — {venue.zone_map()[z].name}",
        )
        closed_selection = st.multiselect(
            "Simulate Blocked / Closed Zones or Gates",
            [z.zone_id for z in venue.zones],
            default=[z for z in st.session_state["closed_zones"] if z in venue.zone_map()],
            format_func=lambda z: f"{z} — {venue.zone_map()[z].name}",
        )
        new_closed = set(closed_selection)
        if new_closed != st.session_state["closed_zones"]:
            st.session_state["closed_zones"] = new_closed
            st.rerun()

        route_res = router.find_safest_exit_route(
            origin_z, last_res.zone_reports, closed_zones=st.session_state["closed_zones"]
        )
        alt_routes = router.find_alternative_routes(
            origin_z, last_res.zone_reports, closed_zones=st.session_state["closed_zones"], k=3
        )
        if alt_routes:
            for ar in alt_routes:
                is_prim = ar["rank_label"].startswith("PRIMARY")
                ac = "#00E5FF" if is_prim else "#F59E0B"
                st.markdown(
                    f"""
                    <div class="cp-panel" style="margin-bottom:8px; border-left:3px solid {ac};">
                      <div style="font-size:0.70rem;text-transform:uppercase;color:{ac};font-weight:700;">{ar['rank_label']}</div>
                      <div style="font-size:1.0rem;font-weight:800;color:#F8FAFC;margin-top:3px;">{' → '.join(ar['path'])}</div>
                      <div style="font-size:0.80rem;color:#CBD5E1;margin-top:2px;">{' → '.join(ar['path_names'])}</div>
                      <div style="font-size:0.75rem;color:#94A3B8;margin-top:5px;">
                        Exit: <strong>{ar['target_exit_name']}</strong> &bull; {ar['distance_m']}m &bull;
                        Est. <strong>~{ar['est_evac_sec']}s</strong> &bull; Density {ar['target_density']:.2f}/m² &bull; Cost {ar['cost']}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.error("No reachable open exit from this zone. Unblock at least one emergency exit above.")

    with rc2:
        st.plotly_chart(
            plot_venue_routing_graph(
                venue,
                last_res.zone_reports,
                highlight_path=route_res["path"],
                closed_zones=st.session_state["closed_zones"],
            ),
            width="stretch",
        )

    st.markdown("### Zone-Wise Evacuation Plan")
    evac_plan = router.zone_evacuation_plan(last_res.zone_reports, closed_zones=st.session_state["closed_zones"])
    st.dataframe(pd.DataFrame(evac_plan), width="stretch", hide_index=True)

    st.markdown("### Prioritized Tactical Recommendations")
    recs, _ = router.generate_recommendations(last_res.zone_reports, closed_zones=st.session_state["closed_zones"])
    for rec in recs:
        col = rec["color"]
        st.markdown(
            f"""
            <div class="cp-rec-card" style="--accent:{col};">
              <div class="cp-rec-head">
                <div>
                  <span class="cp-badge" style="background:{col}22;color:{col};border:1px solid {col}66;">{rec['priority']}</span>
                  &nbsp;<strong>{rec['title']}</strong>
                </div>
                <span style="font-size:0.76rem;color:#00E5FF;font-family:'JetBrains Mono',monospace;">Route: {rec['route']}</span>
              </div>
              <div style="font-size:0.88rem;color:#E2E8F0;">{rec['action']}</div>
              <div style="font-size:0.78rem;color:#10B981;margin-top:5px;">Projected Impact: {rec['impact']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================== TAB 4: WHAT-IF DIGITAL TWIN ===========================
with tab_sim:
    st.subheader("What-If Crowd Disaster Digital Twin Simulator")
    st.caption("Stress-test crowd surges, blocked gates, and panic events — then compare side-by-side against your mitigation strategy.")

    wc1, wc2 = st.columns(2)
    with wc1:
        st.markdown("#### Baseline Scenario (Risk Condition)")
        b_scenario = st.selectbox(
            "Event Scenario",
            ["festival_surge", "railway_rush", "counterflow_clash", "stadium_evac"],
            format_func=lambda s: s.replace("_", " ").title(),
            key="wi_b_sc",
        )
        b_agents = st.slider("Base Crowd Size", 60, 260, 155, 5, key="wi_b_n")
        b_surge = st.slider("Surge Multiplier", 0.7, 1.8, 1.25, 0.05, key="wi_b_surge")
        b_panic = st.checkbox("Panic / Sudden Rush Triggered", value=False, key="wi_b_panic")
        b_closed = st.multiselect("Blocked / Closed Exits", [z.zone_id for z in venue.zones if z.is_exit], key="wi_b_closed")
        b_bottle = st.slider("Bottleneck Severity", 0.1, 1.0, 0.75, 0.05, key="wi_b_bot")

    with wc2:
        st.markdown("#### Mitigation Plan (Intervention)")
        m_divert = st.slider("Divert Flow to Bypass Exits (%)", 0, 70, 45, 5, key="wi_m_div")
        m_emerg = st.checkbox("Open Emergency Overflow Exit", value=True, key="wi_m_emerg")
        m_throttle = st.slider("Gate Entry Throttling (%)", 0, 45, 20, 5, key="wi_m_thr")
        m_reopen = st.checkbox("Re-open Blocked Exits Immediately", value=True, key="wi_m_reopen")
        m_bottle = st.slider("Barricade / Lane Widening (Residual Bottleneck)", 0.0, 1.0, 0.25, 0.05, key="wi_m_bot")

    if st.button("🚀 Run Side-by-Side What-If Simulation", type="primary"):
        with st.spinner("Running agent-based Helbing crowd dynamics simulations..."):
            base_p = SimulationParams(
                scenario=b_scenario,
                n_agents=b_agents,
                surge_multiplier=b_surge,
                panic_mode=b_panic,
                closed_exit_ids=tuple(b_closed),
                diversion_pct=0.0,
                open_emergency_exit=False,
                bottleneck_severity=b_bottle,
                seed=77,
            )
            mit_p = SimulationParams(
                scenario=b_scenario,
                n_agents=b_agents,
                surge_multiplier=max(0.6, b_surge * (1.0 - m_throttle / 100.0)),
                panic_mode=b_panic,
                closed_exit_ids=() if m_reopen else tuple(b_closed),
                diversion_pct=m_divert / 100.0,
                open_emergency_exit=m_emerg,
                bottleneck_severity=m_bottle,
                seed=77,
            )
            comp = run_whatif_comparison(venue, base_p, mit_p, steps=65, dt=0.25)
            st.session_state["whatif_comp"] = comp
            db.log_simulation_run(
                name=f"{b_scenario.replace('_', ' ').title()} ({m_divert}% Divert)",
                venue_id=venue.venue_id,
                params={"baseline": base_p.__dict__, "mitigation": mit_p.__dict__},
                peak_risk=comp["mitigation"]["peak_risk"],
                peak_density=comp["mitigation"]["peak_density"],
                time_to_critical_sec=comp["mitigation"]["time_to_critical_sec"],
                avg_evac_sec=comp["mitigation"]["est_evac_sec"],
                summary={
                    "risk_reduction": comp["risk_reduction"],
                    "density_reduction": comp["density_reduction"],
                    "evac_time_saved": comp["evac_time_saved"],
                },
            )

    comp = st.session_state.get("whatif_comp")
    if comp:
        dk1, dk2, dk3, dk4 = st.columns(4)
        dk1.markdown(
            kpi_card(
                "Peak Risk Reduction",
                f"{comp['risk_reduction']:+.1f} pts",
                f"{comp['baseline']['peak_risk']:.1f} → {comp['mitigation']['peak_risk']:.1f}",
                "#10B981" if comp["risk_reduction"] >= 0 else "#EF4444",
            ),
            unsafe_allow_html=True,
        )
        dk2.markdown(
            kpi_card(
                "Peak Density Delta",
                f"{comp['density_reduction']:+.2f} /m²",
                f"{comp['baseline']['peak_density']:.2f} → {comp['mitigation']['peak_density']:.2f} p/m²",
                "#00E5FF",
            ),
            unsafe_allow_html=True,
        )
        dk3.markdown(
            kpi_card(
                "Evacuation Time Saved",
                f"{comp['evac_time_saved']:+.1f}s",
                f"{comp['baseline']['est_evac_sec']:.0f}s → {comp['mitigation']['est_evac_sec']:.0f}s",
                "#8B5CF6",
            ),
            unsafe_allow_html=True,
        )
        btc = comp["baseline"]["time_to_critical_sec"]
        mtc = comp["mitigation"]["time_to_critical_sec"]
        dk4.markdown(
            kpi_card(
                "Critical Breach Status",
                "AVOIDED" if (mtc is None) else f"T+{mtc:.0f}s",
                f"Baseline breach: {'None' if btc is None else f'T+{btc:.0f}s'}",
                "#10B981" if mtc is None else "#EF4444",
            ),
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        st.plotly_chart(plot_whatif_comparison(comp), width="stretch")

        sc1, sc2 = st.columns(2)
        for col_ui, label, agents, color in [
            (sc1, "Final Crowd Distribution — Baseline", comp["baseline"]["final_agents"], "#EF4444"),
            (sc2, "Final Crowd Distribution — Mitigated", comp["mitigation"]["final_agents"], "#10B981"),
        ]:
            fig_sc = go.Figure(
                go.Scatter(
                    x=[a["x"] for a in agents],
                    y=[FRAME_HEIGHT - a["y"] for a in agents],
                    mode="markers",
                    marker=dict(size=7, color=color, opacity=0.78),
                    hoverinfo="skip",
                )
            )
            fig_sc.update_layout(
                title=dict(text=label, font=dict(size=12, color="#E2E8F0")),
                height=240,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(11,18,33,0.78)",
                margin=dict(l=20, r=20, t=36, b=20),
                xaxis=dict(range=[0, FRAME_WIDTH], visible=False),
                yaxis=dict(range=[0, FRAME_HEIGHT], visible=False),
            )
            col_ui.plotly_chart(fig_sc, width="stretch")
    else:
        st.info("Click **Run Side-by-Side What-If Simulation** above to evaluate congestion mitigation strategies.")

    st.markdown("---")
    st.markdown("### 🏟️ Large-Scale Virtual Venue Digital Twin (100 – 10,000 People — SIMULATED)")
    st.caption(
        "Configure entrances, exits, corridor widths, and restricted areas to simulate **normal, congestion, bottleneck, and emergency evacuation** "
        "scenarios up to **10,000 people** using Fruin pedestrian flow dynamics."
    )
    lc1, lc2, lc3, lc4 = st.columns(4)
    ms_crowd = lc1.slider("Simulated Crowd Size", 100, 10000, 2500, 100, key="ms_crowd")
    ms_entrances = lc2.number_input("Entrances", 1, 12, 4, key="ms_ent")
    ms_exits = lc3.number_input("Total Exits", 1, 12, 4, key="ms_ex")
    ms_blocked = lc4.number_input("Blocked Exits", 0, max(0, int(ms_exits) - 1), 0, key="ms_blk")
    lc5, lc6, lc7, lc8 = st.columns(4)
    ms_area = lc5.slider("Venue Area (m²)", 400, 8000, 1800, 100, key="ms_area")
    ms_corr = lc6.slider("Corridor Width (m)", 1.8, 10.0, 4.5, 0.2, key="ms_corr")
    ms_restr = lc7.slider("Restricted Area (%)", 0, 45, 10, 5, key="ms_restr")
    ms_scen = lc8.selectbox("Scenario", ["normal", "congestion", "bottleneck", "emergency_evacuation"], index=3, format_func=lambda s: s.replace("_", " ").title(), key="ms_scen")

    if st.button("▶ Run Large-Scale Digital Twin (100–10,000)", type="primary", key="ms_run_btn"):
        st.session_state["macro_sim_res"] = simulate_large_scale_venue(
            crowd_size=int(ms_crowd),
            entrances=int(ms_entrances),
            exits=int(ms_exits),
            corridor_width_m=float(ms_corr),
            restricted_pct=float(ms_restr),
            venue_area_m2=float(ms_area),
            scenario=ms_scen,
            blocked_exits=int(ms_blocked),
        )

    macro_res = st.session_state.get("macro_sim_res")
    if macro_res:
        mh1, mh2 = st.columns(2)
        mh1.plotly_chart(plot_macro_density_heatmap(macro_res["normal_heatmap"], f"Normal Conditions Heatmap ({macro_res['crowd_size']:,} pax)"), width="stretch")
        mh2.plotly_chart(plot_macro_density_heatmap(macro_res["emergency_heatmap"], f"Emergency Conditions Heatmap ({macro_res['scenario'].replace('_', ' ').title()})"), width="stretch")

        st.markdown("**Evacuation Strategy Comparison (Route Capacity, Time & Safety Score)**")
        st.dataframe(pd.DataFrame(macro_res["strategies"]), width="stretch", hide_index=True)

        ec1, ec2 = st.columns([1.45, 1.0])
        ec1.plotly_chart(plot_macro_evac_curve(macro_res), width="stretch")
        with ec2:
            st.markdown("**Predicted Congestion Bottlenecks**")
            if macro_res["bottlenecks"]:
                st.dataframe(pd.DataFrame(macro_res["bottlenecks"]), width="stretch", hide_index=True)
            else:
                st.success("No severe congestion hotspots (>2.0 p/m²) predicted for this configuration.")


# =========================== TAB 5: HISTORICAL ANALYTICS ===========================
with tab_hist:
    st.subheader("SQLite Session Archive & Historical Crowd Analytics")
    sessions_df = db.list_sessions(limit=30)
    if sessions_df.empty:
        st.info("No recorded sessions yet.")
    else:
        st.dataframe(
            sessions_df[["session_id", "name", "source_type", "venue_id", "detector_backend", "snapshots", "peak_risk", "peak_count", "alert_count", "started_at"]],
            width="stretch",
            hide_index=True,
        )
        _s_ids = sessions_df["session_id"].tolist()
        _rich = sessions_df.index[sessions_df["snapshots"] >= 5].tolist()
        _default_sidx = int(_rich[0]) if _rich else 0
        chosen_sid = st.selectbox(
            "Inspect Session Telemetry",
            _s_ids,
            index=_default_sidx,
            format_func=lambda s: f"{s} — {sessions_df.loc[sessions_df['session_id'] == s, 'name'].iloc[0]}",
        )
        t_df = db.get_session_telemetry(chosen_sid)
        z_df = db.get_session_zone_metrics(chosen_sid)
        a_df = db.get_alerts(session_id=chosen_sid, limit=100)

        hc1, hc2 = st.columns([1.3, 1.0])
        with hc1:
            st.plotly_chart(plot_historical_zones(z_df), width="stretch")
        with hc2:
            st.plotly_chart(plot_live_timeline(t_df), width="stretch")

        if not t_df.empty:
            st.download_button(
                "⬇️ Export Session Telemetry (CSV)",
                data=z_df.to_csv(index=False).encode("utf-8"),
                file_name=f"crowdpulse_{chosen_sid}_zones.csv",
                mime="text/csv",
            )
        if not a_df.empty:
            st.markdown("#### Alerts Recorded in Session")
            st.dataframe(a_df[["ts_iso", "zone_id", "severity", "risk_score", "density_ppm2", "behavior_tag", "message"]], width="stretch", hide_index=True)

    sims_df = db.get_simulation_runs(limit=15)
    if not sims_df.empty:
        st.markdown("#### Saved What-If Simulation Runs")
        st.dataframe(sims_df[["run_id", "ts_iso", "name", "venue_id", "peak_risk", "peak_density", "time_to_critical_sec", "avg_evac_sec"]], width="stretch", hide_index=True)

    st.markdown("---")
    st.markdown("### 🧠 Kaggle Trained Models & Benchmark Report")
    if TRAINING_REPORT_PATH.exists():
        krep = json.loads(TRAINING_REPORT_PATH.read_text())
        yrep = krep.get("yolo_crowd_detector", {})
        mrep = krep.get("mall_count_calibrator", {})
        y_base = yrep.get("baseline_coco", {})
        y_ft = yrep.get("finetuned_kaggle", {})
        best_m_name = mrep.get("best_model", "")
        best_m_label = best_m_name.replace("_", " ").title()
        m_raw_t = mrep.get("models", {}).get("raw_yolov8n", {}).get("test", {})
        m_best_t = mrep.get("models", {}).get(best_m_name, {}).get("test", {})

        st.caption(
            f"Trained on real public Kaggle datasets: **`{yrep.get('dataset_slug', '')}`** (YOLOv8n crowd/head detector) "
            f"and **`{mrep.get('dataset_slug', '')}`** (CCTV crowd-count calibrator, chronological split)."
        )
        kc1, kc2, kc3, kc4 = st.columns(4)
        with kc1:
            st.markdown(
                kpi_card(
                    "YOLOv8n Crowd mAP@50",
                    f"{y_ft.get('map50', 0):.3f}",
                    f"vs {y_base.get('map50', 0):.3f} COCO baseline",
                    "#00E5FF",
                ),
                unsafe_allow_html=True,
            )
        with kc2:
            st.markdown(
                kpi_card(
                    "YOLO Val Count MAE",
                    f"{y_ft.get('count_mae', 0):.2f}",
                    f"vs {y_base.get('count_mae', 0):.2f} baseline ({yrep.get('split', {}).get('val_images', 0)} imgs)",
                    "#10B981",
                ),
                unsafe_allow_html=True,
            )
        with kc3:
            st.markdown(
                kpi_card(
                    f"Mall Test MAE ({best_m_label})",
                    f"{m_best_t.get('mae', 0):.2f}",
                    f"vs {m_raw_t.get('mae', 0):.2f} raw YOLOv8n",
                    "#3B82F6",
                ),
                unsafe_allow_html=True,
            )
        with kc4:
            st.markdown(
                kpi_card(
                    "Mall Test R² Score",
                    f"{m_best_t.get('r2', 0):.3f}",
                    f"MAPE: {m_best_t.get('mape_pct', 0):.1f}% on held-out frames",
                    "#8B5CF6",
                ),
                unsafe_allow_html=True,
            )

        kp1, kp2 = st.columns(2)
        with kp1:
            st.plotly_chart(plot_kaggle_model_comparison(mrep), width="stretch")
        with kp2:
            st.plotly_chart(plot_kaggle_calibration_curve(mrep.get("test_curve", []), best_label=best_m_label), width="stretch")

        y_raw_p = Path(yrep.get("comparison_image", ""))
        m_raw_p = Path(mrep.get("sample_image", ""))
        y_img = y_raw_p if y_raw_p.exists() else (OUTPUTS_DIR / y_raw_p.name if y_raw_p.name else Path(""))
        m_img = m_raw_p if m_raw_p.exists() else (OUTPUTS_DIR / m_raw_p.name if m_raw_p.name else Path(""))
        if (y_img.is_file()) or (m_img.is_file()):
            ic1, ic2 = st.columns(2)
            if y_img.is_file():
                ic1.image(str(y_img), caption="Kaggle Public Transport Crowd Dataset: Pretrained COCO vs Fine-Tuned YOLOv8n", width="stretch")
            if m_img.is_file():
                ic2.image(str(m_img), caption="Kaggle Mall Dataset: Held-Out Test Frame Calibration Result", width="stretch")
    else:
        st.info("No Kaggle training report found yet. Run `python scripts/train_kaggle_models.py` to download the Kaggle datasets and train both models.")

    if EXTERNAL_REPORT_PATH.exists():
        st.markdown("---")
        st.markdown("### 🌐 External Dataset Benchmarks (ShanghaiTech, PNNL ParkingLOT & PETS2009)")
        erep = json.loads(EXTERNAL_REPORT_PATH.read_text(encoding="utf-8"))
        st_b = erep["shanghaitech_yolo_part_b"]
        st_cal = erep["shanghaitech_count_calibrator"]
        ek1, ek2, ek3, ek4 = st.columns(4)
        ek1.markdown(kpi_card("COCO Baseline MAE", f"{st_b['baseline_coco']['mae']:.1f}", f"R² {st_b['baseline_coco']['r2']:.2f} (Part B)", "#EF4444"), unsafe_allow_html=True)
        ek2.markdown(kpi_card("Kaggle Head MAE", f"{st_b['kaggle_head_yolov8n']['mae']:.1f}", f"R² {st_b['kaggle_head_yolov8n']['r2']:.2f} (Part B)", "#F59E0B"), unsafe_allow_html=True)
        ek3.markdown(kpi_card("ShanghaiTech FT MAE", f"{st_b['shanghaitech_finetuned_yolov8n']['mae']:.1f}", f"R² {st_b['shanghaitech_finetuned_yolov8n']['r2']:.2f} (3.7× better)", "#10B981"), unsafe_allow_html=True)
        ek4.markdown(kpi_card("RF Calibrator MAE", f"{st_cal['models']['random_forest']['part_b_cctv']['mae']:.1f}", f"R² {st_cal['models']['random_forest']['part_b_cctv']['r2']:.2f} (Part B)", "#00E5FF"), unsafe_allow_html=True)

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        ec1, ec2 = st.columns(2)
        st_img = OUTPUTS_DIR / "shanghaitech_eval_predictions.jpg"
        pl_img = OUTPUTS_DIR / "parkinglot_bytetrack_demo.jpg"
        if st_img.is_file():
            ec1.image(str(st_img), caption="ShanghaiTech Part B Test Set: GT vs COCO vs Fine-Tuned YOLOv8n", width="stretch")
        if pl_img.is_file():
            ec2.image(str(pl_img), caption="PNNL ParkingLOT 1 (1080p): Real YOLOv8n + ByteTrack Tracking", width="stretch")

        with st.expander("📋 Dataset Source Status & Video Benchmark Metrics", expanded=False):
            st.dataframe(
                pd.DataFrame([{"Source": k, "Status": v} for k, v in erep.get("sources_status", {}).items()]),
                width="stretch",
                hide_index=True,
            )
            pl_rows = [
                {"Video": k, **v}
                for k, v in erep.get("video_benchmarks", {}).get("parkinglot_bytetrack", {}).items()
            ]
            if pl_rows:
                st.dataframe(pd.DataFrame(pl_rows), width="stretch", hide_index=True)


# =========================== TAB 6: ZONE COORDINATORS & DEVICES ===========================
with tab_coord:
    st.subheader("Zone Coordinator Devices & Condition-Change Alert Dispatch")
    st.caption(
        "Register and connect 2–8 coordinator devices per zone (In-App Pager, ntfy mobile push, HTTP webhook, SMS gateway, or Telegram). "
        "Whenever a zone's condition changes, CrowdPulse automatically pushes a targeted signal only to that zone's assigned coordinators."
    )

    coord_mgr = pipeline.coordinators or CoordinatorManager(db=db)
    coords_df = db.list_coordinators()
    dispatches_df = db.get_device_dispatches(limit=120)

    total_devs = len(coords_df)
    connected_devs = int((coords_df["status"] == "CONNECTED").sum()) if not coords_df.empty else 0
    zone_ids_all = [z.zone_id for z in venue.zones]
    zones_covered = sum(1 for zid in zone_ids_all if not coords_df.empty and int(((coords_df["zone_id"] == zid) & (coords_df["enabled"] == 1)).sum()) >= 2)
    total_signals = len(dispatches_df)
    pending_acks = int((dispatches_df["acknowledged"] == 0).sum()) if not dispatches_df.empty else 0

    ck1, ck2, ck3, ck4, ck5 = st.columns(5)
    ck1.markdown(kpi_card("Registered Devices", f"{total_devs}", f"Target: 2–8 per zone", "#00E5FF"), unsafe_allow_html=True)
    ck2.markdown(kpi_card("Connected Online", f"{connected_devs}", f"{total_devs - connected_devs} standby / offline", "#10B981" if connected_devs else "#F59E0B"), unsafe_allow_html=True)
    ck3.markdown(kpi_card("Zones Covered (≥2)", f"{zones_covered} / {len(zone_ids_all)}", "Ready for auto-dispatch", "#10B981" if zones_covered == len(zone_ids_all) else "#F59E0B"), unsafe_allow_html=True)
    ck4.markdown(kpi_card("Signals Sent", f"{total_signals}", "Condition-change log", "#8B5CF6"), unsafe_allow_html=True)
    ck5.markdown(kpi_card("Pending ACKs", f"{pending_acks}", "Awaiting coordinator reply", "#EF4444" if pending_acks > 0 else "#10B981"), unsafe_allow_html=True)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Zone Coverage Overview Grid
    zc_cols = st.columns(len(venue.zones))
    for i, z in enumerate(venue.zones):
        z_devs = coords_df[coords_df["zone_id"] == z.zone_id] if not coords_df.empty else pd.DataFrame()
        z_en = int((z_devs["enabled"] == 1).sum()) if not z_devs.empty else 0
        z_conn = int(((z_devs["enabled"] == 1) & (z_devs["status"] == "CONNECTED")).sum()) if not z_devs.empty else 0
        z_rep = last_res.zone_reports.get(z.zone_id)
        z_lvl = z_rep.risk_level if z_rep else "SAFE"
        z_col = z_rep.risk_color if z_rep else "#10B981"
        badge_ok = "#10B981" if 2 <= z_en <= 8 else "#F59E0B"
        zc_cols[i].markdown(
            f"""
            <div class="cp-panel" style="border-top:3px solid {z_col}; padding:10px 12px; margin-bottom:6px;">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <strong style="color:#F8FAFC;font-size:0.86rem;">{z.zone_id}</strong>
                <span class="cp-badge" style="background:{z_col}22;color:{z_col};border:1px solid {z_col}55;">{z_lvl}</span>
              </div>
              <div style="font-size:0.74rem;color:#94A3B8;margin-top:3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{z.name}</div>
              <div style="font-size:0.78rem;color:{badge_ok};font-weight:700;margin-top:6px;font-family:'JetBrains Mono',monospace;">{z_en}/8 devs · {z_conn} online</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Two-column layout: Add/Connect Device Form + Trigger Test Condition Change
    form_col, sim_col = st.columns([1.35, 1.0])
    with form_col:
        st.markdown("#### ➕ Input & Connect Coordinator Device")
        with st.form("add_coordinator_form", clear_on_submit=True):
            fc1, fc2 = st.columns(2)
            c_name = fc1.text_input("Coordinator Name", placeholder="e.g. Rajesh Kumar")
            c_role = fc2.selectbox("Role", ["Zone Lead", "Gate Marshal", "Crowd Marshal", "Evac Guide", "Security", "Medical Lead"])
            fc3, fc4 = st.columns(2)
            c_zone = fc3.selectbox("Assigned Zone", zone_ids_all, format_func=lambda zid: f"{zid} — {venue.zone_map()[zid].name}")
            c_device = fc4.text_input("Device Label / ID", placeholder="e.g. Pixel 8 · Gate North")
            fc5, fc6 = st.columns(2)
            c_channel = fc5.selectbox("Connection Channel", list(CHANNELS.keys()), format_func=lambda k: CHANNELS[k])
            c_min_sev = fc6.selectbox("Alert Sensitivity (Min Severity)", ["WATCH", "WARNING", "CRITICAL", "ALL"])
            c_endpoint = st.text_input(
                "Device Endpoint / Topic / Phone / Chat ID",
                placeholder="Blank for In-App Pager • https://ntfy.sh/crowdpulse-z2 • https://webhook.url • +91XXXXXXXXXX",
                help="Tip: Use ntfy.sh/<your-private-topic> to receive real instant push alerts on your Android/iOS phone with zero API keys!",
            )
            sub_col1, sub_col2 = st.columns([1.2, 1.2])
            submitted = sub_col1.form_submit_button("🔗 Add & Connect Device", type="primary", width="stretch")
            auto_ping = sub_col2.checkbox("Send test ping on connect", value=True)

            if submitted:
                if not c_name.strip() or not c_device.strip():
                    st.error("Please enter both Coordinator Name and Device Label.")
                else:
                    existing_cnt = len(db.list_coordinators(zone_id=c_zone))
                    if existing_cnt >= 8:
                        st.warning(f"Zone {c_zone} already has 8 devices assigned (recommended cap 2–8). Remove one first or reassign.")
                    else:
                        new_rec = coord_mgr.register_device(
                            name=c_name,
                            role=c_role,
                            zone_id=c_zone,
                            device_label=c_device,
                            channel=c_channel,
                            endpoint=c_endpoint,
                            min_severity=c_min_sev,
                        )
                        if auto_ping and c_channel != "in_app_pager":
                            p_res = coord_mgr.ping_device(new_rec["coordinator_id"])
                            if p_res["ok"]:
                                st.success(f"Connected **{c_name}** ({new_rec['pairing_code']}) to **{c_zone}** — {p_res['detail']} ({p_res['latency_ms']} ms)")
                            else:
                                st.warning(f"Saved **{c_name}** ({new_rec['pairing_code']}) for **{c_zone}**, status `{p_res['status']}`: {p_res['detail']}")
                        else:
                            st.success(f"Connected **{c_name}** ({new_rec['pairing_code']}) to **{c_zone}** via `{c_channel}`.")
                        st.rerun()

    with sim_col:
        st.markdown("#### ⚡ Trigger Zone Condition-Change Test")
        st.caption("Simulate a condition shift in a specific zone to verify only its assigned coordinators receive the alert signal.")
        t_zone = st.selectbox("Target Zone", zone_ids_all, format_func=lambda zid: f"{zid} — {venue.zone_map()[zid].name}", key="coord_test_zone")
        t_trans = st.selectbox(
            "Condition Transition",
            [
                ("SAFE", "WARNING", "SURGE", 68.0, 2.75),
                ("WARNING", "CRITICAL", "BOTTLENECK", 89.0, 4.35),
                ("WATCH", "WARNING", "COUNTER-FLOW", 74.0, 2.95),
                ("SAFE", "WATCH", "NORMAL", 44.0, 1.65),
                ("CRITICAL", "SAFE", "NORMAL", 21.0, 0.72),
            ],
            format_func=lambda x: f"{x[0]} → {x[1]} ({x[2]}) · Risk {x[3]:.0f}",
        )
        t_force = st.checkbox("Notify all enabled zone devices (ignore min severity)", value=False)
        btn_sig_col, btn_clr_col = st.columns(2)
        if btn_sig_col.button("📣 Send Alert Signal", type="primary", width="stretch"):
            prev_s, new_s, btag, r_val, d_val = t_trans
            z_name = venue.zone_map()[t_zone].name
            sent = coord_mgr.dispatch_zone_signal(
                session_id=st.session_state["session_id"],
                zone_id=t_zone,
                zone_name=z_name,
                prev_state=prev_s,
                new_state=new_s,
                severity=new_s,
                risk_score=r_val,
                density_ppm2=d_val,
                behavior_tag=btag,
                action_text=f"Respond to {t_zone} ({z_name}) {new_s} condition; follow CrowdPulse diversion route.",
                force_all=t_force,
            )
            if sent:
                st.success(f"Dispatched **{sent[0].signal_pattern}** signal to **{len(sent)}** coordinator device(s) in **{t_zone}**!")
                st.rerun()
            else:
                st.warning(f"No enabled coordinators in {t_zone} matched severity `{new_s}`. Add a device or lower its sensitivity.")
        if btn_clr_col.button("✅ Send Zone Clear", width="stretch", help="Broadcast an ALL_CLEAR stand-down message to all enabled coordinators in the selected zone."):
            z_name = venue.zone_map()[t_zone].name
            z_rep = last_res.zone_reports.get(t_zone)
            prev_lbl = z_rep.risk_level if (z_rep and z_rep.risk_level != "SAFE") else "WARNING"
            sent = coord_mgr.send_all_clear(
                session_id=st.session_state["session_id"],
                zone_id=t_zone,
                zone_name=z_name,
                risk_score=min(28.0, z_rep.risk_score if z_rep else 20.0),
                density_ppm2=min(1.0, z_rep.density_ppm2 if z_rep else 0.72),
                prev_state=prev_lbl,
            )
            if sent:
                st.success(f"Sent **ALL_CLEAR** stand-down message to **{len(sent)}** coordinator device(s) in **{t_zone}**!")
                st.rerun()
            else:
                st.warning(f"No enabled coordinators found in {t_zone}.")

    st.markdown("---")

    # Live Coordinator Device Pager Board (Filterable by Zone)
    st.markdown("#### 📟 Connected Zone Coordinator Devices")
    filter_z = st.selectbox("Filter Devices by Zone", ["ALL"] + zone_ids_all, format_func=lambda z: "All Zones (Z1–Z6)" if z == "ALL" else f"{z} — {venue.zone_map()[z].name}")
    shown_coords = coords_df if filter_z == "ALL" else coords_df[coords_df["zone_id"] == filter_z]

    if shown_coords.empty:
        st.info("No coordinator devices registered for this zone yet. Use the form above to connect 2–8 coordinators.")
    else:
        for zid, grp in shown_coords.groupby("zone_id"):
            z_label = venue.zone_map()[zid].name if zid in venue.zone_map() else zid
            with st.expander(f"{zid} — {z_label}  ({len(grp)} coordinator device{'s' if len(grp) != 1 else ''})", expanded=(filter_z != "ALL" or zid == "Z2")):
                for _, dev in grp.iterrows():
                    st_val = dev["status"]
                    st_col = "#10B981" if st_val == "CONNECTED" else ("#F59E0B" if st_val in {"STANDBY", "NOT_CONFIGURED"} else "#EF4444")
                    en_flag = bool(dev["enabled"])
                    last_disp = dispatches_df[dispatches_df["coordinator_id"] == dev["coordinator_id"]] if not dispatches_df.empty else pd.DataFrame()
                    last_sig_html = "<span style='color:#64748B;'>No alerts received yet</span>"
                    if not last_disp.empty:
                        ld = last_disp.iloc[0]
                        scol = "#EF4444" if ld["severity"] == "CRITICAL" else ("#F97316" if ld["severity"] == "WARNING" else ("#FBBF24" if ld["severity"] == "WATCH" else "#10B981"))
                        ack_lbl = "ACK'd" if ld["acknowledged"] else "PENDING ACK"
                        last_sig_html = (
                            f"<span class='cp-badge' style='background:{scol}22;color:{scol};border:1px solid {scol}55;'>{ld['signal_pattern']}</span> "
                            f"{ld['prev_state']} → {ld['new_state']} &bull; <em>{ack_lbl}</em>"
                        )

                    dc1, dc2, dc3, dc4 = st.columns([3.2, 0.75, 0.75, 0.65])
                    dc1.markdown(
                        f"""
                        <div class="cp-rec-card" style="--accent:{st_col}; opacity:{'1' if en_flag else '0.5'}; margin-bottom:6px; padding:10px 13px;">
                          <div class="cp-rec-head">
                            <div>
                              <strong style="color:#F8FAFC;">{dev['name']}</strong>
                              <span style="color:#94A3B8;font-size:0.78rem;"> &bull; {dev['role']} &bull; {dev['device_label']}</span>
                            </div>
                            <span class="cp-badge" style="background:{st_col}22;color:{st_col};border:1px solid {st_col}55;">{st_val if en_flag else 'MUTED'}</span>
                          </div>
                          <div style="font-size:0.77rem;color:#94A3B8;">
                            Code: <code>{dev['pairing_code']}</code> &bull; Channel: <code>{dev['channel']}</code>
                            &bull; Min Severity: <strong>{dev['min_severity']}</strong>
                            {f"&bull; Endpoint: <code>{dev['endpoint']}</code>" if dev['endpoint'] else ""}
                          </div>
                          <div style="font-size:0.78rem;color:#CBD5E1;margin-top:4px;">Last Signal: {last_sig_html}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    if dc2.button("Ping", key=f"ping_{dev['coordinator_id']}", width="stretch"):
                        p = coord_mgr.ping_device(dev["coordinator_id"])
                        st.toast(f"{dev['name']}: {p['status']} ({p['latency_ms']} ms)")
                        st.rerun()
                    if dc3.button("Mute" if en_flag else "Enable", key=f"toggle_{dev['coordinator_id']}", width="stretch"):
                        db.set_coordinator_enabled(dev["coordinator_id"], not en_flag)
                        st.rerun()
                    if dc4.button("🗑️", key=f"del_{dev['coordinator_id']}", width="stretch", help="Disconnect & remove device"):
                        db.delete_coordinator(dev["coordinator_id"])
                        st.rerun()

    st.markdown("---")

    # Dispatch History & ACK Controls
    dh1, dh2, dh3 = st.columns([2.2, 1.0, 1.1])
    dh1.markdown("#### 📨 Condition-Change Dispatch Log")
    if dh2.button("✅ ACK All Signals", width="stretch", disabled=(pending_acks == 0)):
        db.acknowledge_all_dispatches()
        st.toast("All pending coordinator signals acknowledged.")
        st.rerun()
    if not dispatches_df.empty:
        dh3.download_button(
            "⬇️ Export Dispatch CSV",
            data=dispatches_df.to_csv(index=False).encode("utf-8"),
            file_name="crowdpulse_coordinator_dispatches.csv",
            mime="text/csv",
            width="stretch",
        )

    if dispatches_df.empty:
        st.info("No coordinator alerts dispatched yet. Run a **Live Burst** in Tab 1 or click **Send Zone Alert Signal** above to test instant targeted delivery!")
    else:
        st.dataframe(
            dispatches_df[
                [
                    "sent_at", "zone_id", "coordinator_name", "device_label",
                    "channel", "prev_state", "new_state", "signal_pattern",
                    "risk_score", "delivery_status", "latency_ms", "acknowledged",
                ]
            ].head(30),
            width="stretch",
            hide_index=True,
        )
        # Quick individual ACK buttons for latest 4 pending dispatches
        pending_rows = dispatches_df[dispatches_df["acknowledged"] == 0].head(4)
        if not pending_rows.empty:
            st.caption("Simulate coordinator acknowledging alert on their device:")
            ack_cols = st.columns(len(pending_rows))
            for idx_c, (_, pr) in enumerate(pending_rows.iterrows()):
                if ack_cols[idx_c].button(
                    f"ACK {pr['zone_id']} · {pr['coordinator_name'].split()[0]} (#{pr['dispatch_id']})",
                    key=f"ack_btn_{pr['dispatch_id']}",
                    width="stretch",
                ):
                    db.acknowledge_dispatch(int(pr["dispatch_id"]))
                    st.rerun()


# =========================== TAB 7: FACE RECOGNITION & IN/OUT PEOPLE COUNTER ===========================
with tab_counter:
    st.subheader("AI Face Recognition & Automatic IN/OUT People Counting")
    st.caption(
        "Real-time YOLOv8n + ByteTrack bi-directional tripwire counting (`Current Crowd = Total Entries − Total Exits`) "
        "with privacy-preserving mode by default, optional face blur, and opt-in consent-based YuNet + SFace recognition."
    )

    locs_df = db.list_locations()
    cap_alerts_df = db.get_capacity_alerts(limit=40)
    unacked_cap_df = cap_alerts_df[cap_alerts_df["acknowledged"] == 0] if not cap_alerts_df.empty else pd.DataFrame()
    hourly_df = db.get_hourly_crossing_stats(days_back=2)
    daily_df = db.get_daily_crossing_stats(days_back=7)
    weekly_df = db.get_weekly_crossing_stats()
    faces_df = db.list_registered_faces(only_consented_active=False)
    sightings_df = db.get_face_sightings(limit=60)

    # Venue-wide IN/OUT totals across all monitored entry/exit gates
    agg_in = int(locs_df["total_in"].sum()) if not locs_df.empty else 0
    agg_out = int(locs_df["total_out"].sum()) if not locs_df.empty else 0
    agg_base = int(locs_df["baseline_occupancy"].sum()) if not locs_df.empty else 0
    agg_crowd = max(0, agg_base + agg_in - agg_out)
    agg_max_cap = max(1, int(locs_df["max_capacity"].sum())) if not locs_df.empty else 100
    agg_occ_pct = round((agg_crowd / float(agg_max_cap)) * 100.0, 1)
    agg_dens_lvl, agg_dens_col = classify_density_level(agg_occ_pct)

    peak_hr_lbl = "--"
    peak_hr_cnt = 0
    if not hourly_df.empty and int(hourly_df["entries"].max()) > 0:
        p_row = hourly_df.loc[hourly_df["entries"].idxmax()]
        peak_hr_lbl = str(p_row["hour_label"])
        peak_hr_cnt = int(p_row["entries"])

    consented_active = int(((faces_df["consent_given"] == 1) & (faces_df["active"] == 1)).sum()) if not faces_df.empty else 0
    online_cams = int((locs_df["camera_status"].isin(["ONLINE", "READY"])).sum()) if not locs_df.empty else 0

    # Emergency / Overcrowding Warning Banner
    if not locs_df.empty:
        crit_locs = locs_df[(locs_df["current_crowd"] / locs_df["max_capacity"].clip(lower=1) * 100.0) >= 90.0]
        high_locs = locs_df[
            ((locs_df["current_crowd"] / locs_df["max_capacity"].clip(lower=1) * 100.0) >= 70.0)
            & ((locs_df["current_crowd"] / locs_df["max_capacity"].clip(lower=1) * 100.0) < 90.0)
        ]
        if not crit_locs.empty:
            names = ", ".join(crit_locs["name"].tolist())
            st.markdown(
                f"""
                <div class="cp-rec-card" style="--accent:#EF4444; background:rgba(239,68,68,0.14); border-color:#EF4444;">
                  <strong style="color:#EF4444;">🚨 EMERGENCY CAPACITY WARNING:</strong>
                  <span style="color:#F8FAFC;"> Critical crowding (≥90% max capacity) detected at <strong>{names}</strong>! Halt new entries and open alternate exits immediately.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif not high_locs.empty:
            names = ", ".join(high_locs["name"].tolist())
            st.markdown(
                f"""
                <div class="cp-rec-card" style="--accent:#F97316; background:rgba(249,115,22,0.12); border-color:#F97316;">
                  <strong style="color:#F97316;">⚠️ HIGH DENSITY ALERT:</strong>
                  <span style="color:#F8FAFC;"> Approaching capacity limit (70–89%) at <strong>{names}</strong>. Prepare diversion marshals.</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Top 6 Admin KPI Cards
    pk1, pk2, pk3, pk4, pk5, pk6 = st.columns(6)
    pk1.markdown(kpi_card("Crowd Now", f"{agg_crowd}", f"Base {agg_base}+IN−OUT", "#00E5FF"), unsafe_allow_html=True)
    pk2.markdown(kpi_card("Entries (IN)", f"{agg_in}", "Total entered", "#10B981"), unsafe_allow_html=True)
    pk3.markdown(kpi_card("Exits (OUT)", f"{agg_out}", "Total exited", "#F97316"), unsafe_allow_html=True)
    pk4.markdown(kpi_card("Density %", f"{agg_occ_pct:.0f}%", f"{agg_dens_lvl} · Cap {agg_max_cap}", agg_dens_col), unsafe_allow_html=True)
    pk5.markdown(kpi_card("Peak Hour", peak_hr_lbl, f"{peak_hr_cnt}/hr", "#8B5CF6"), unsafe_allow_html=True)
    pk6.markdown(
        kpi_card(
            "Cams/Faces",
            f"{online_cams}/{len(locs_df)}",
            f"{consented_active} consented",
            "#10B981" if face_engine.models_ready else "#F59E0B",
        ),
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Real-Time Camera / Video Counting & Face Analysis Panel
    st.markdown("### 🎥 Real-Time Camera / Video Counting & Face Analysis")
    vc_cfg, vc_view = st.columns([1.05, 1.55])
    with vc_cfg:
        loc_ids = locs_df["location_id"].tolist() if not locs_df.empty else []
        sel_lid = st.selectbox(
            "Monitored Location / Gate",
            loc_ids,
            format_func=lambda x: f"{x} — {locs_df.loc[locs_df['location_id'] == x, 'name'].iloc[0]}",
            key="cnt_sel_loc",
        )
        sel_loc = db.get_location(sel_lid) if sel_lid else None

        cnt_src_type = st.radio(
            "Input Feed",
            ["Sample CCTV Video", "Upload Video File", "Live Webcam / RTSP"],
            horizontal=True,
            key="cnt_src_type",
        )
        cnt_video_path: Path | None = None
        cnt_stream_src = ""
        if cnt_src_type == "Sample CCTV Video":
            s_files = sorted(SAMPLES_DIR.glob("*.mp4"))
            default_s = next((i for i, p in enumerate(s_files) if "real_concourse" in p.name), 0)
            if s_files:
                cnt_video_path = st.selectbox(
                    "Select Sample Clip",
                    s_files,
                    index=default_s,
                    format_func=lambda p: p.stem.replace("_", " ").title(),
                    key="cnt_sample_sel",
                )
        elif cnt_src_type == "Upload Video File":
            up_cnt = st.file_uploader(
                "Upload Gate Video (.mp4, .avi, .mov, .mkv)",
                type=["mp4", "avi", "mov", "mkv"],
                key="cnt_uploader",
            )
            if up_cnt is not None:
                up_dst = UPLOADS_DIR / f"gate_{up_cnt.name}"
                with open(up_dst, "wb") as f:
                    f.write(up_cnt.getbuffer())
                cnt_video_path = up_dst
                st.success(f"Loaded `{up_cnt.name}`")
        else:
            cnt_stream_src = st.text_input("Webcam Index or RTSP / HTTP URL", value="0", key="cnt_rtsp_url")

        lc1, lc2 = st.columns(2)
        line_orient = lc1.selectbox(
            "Line Orientation",
            ["horizontal", "vertical"],
            index=0 if (sel_loc and sel_loc["line_orientation"] == "horizontal") else 1,
            key=f"cnt_orient_{sel_lid}",
        )
        line_pos = lc2.slider(
            "Line Position",
            0.20,
            0.80,
            float(sel_loc["line_pos"]) if sel_loc else 0.52,
            0.02,
            key=f"cnt_line_pos_{sel_lid}",
        )
        lc3, lc4 = st.columns(2)
        invert_dir = lc3.checkbox(
            "Swap IN / OUT",
            value=bool(sel_loc["invert_direction"]) if sel_loc else False,
            key=f"cnt_invert_{sel_lid}",
        )
        cnt_max_cap = lc4.number_input(
            "Max Capacity",
            min_value=5,
            max_value=5000,
            value=int(sel_loc["max_capacity"]) if sel_loc else 50,
            step=5,
            key=f"cnt_max_cap_{sel_lid}",
        )

        # Privacy-Preserving Controls (Default ON!)
        st.markdown("**Privacy & Recognition Mode**")
        pc1, pc2 = st.columns(2)
        run_face_det = pc1.checkbox("Detect Faces (YuNet)", value=True, key="cnt_face_det")
        blur_faces = pc2.checkbox("Blur Faces (Privacy)", value=True, key="cnt_blur")
        consent_rec = st.checkbox(
            "Consent Face Recognition (Opt-In)",
            value=False,
            help="Privacy-preserving anonymous counting is enabled by default. Enable only when recognizing registered, explicitly consenting individuals.",
            key="cnt_consent_rec",
        )
        sim_thresh = st.slider(
            "Face Match Threshold (Cosine)",
            0.28,
            0.60,
            float(DEFAULT_COSINE_THRESHOLD),
            0.01,
            disabled=not consent_rec,
            key="cnt_sim_th",
        )

        fc_a, fc_b, fc_c = st.columns(3)
        cnt_skip = fc_a.selectbox("Frame Skip", [1, 2, 3, 5], index=1, key="cnt_skip")
        cnt_max_f = fc_b.selectbox("Max Frames", [40, 80, 120, 200], index=1, key="cnt_maxf")
        cnt_notify = fc_c.checkbox("Alert", value=True, key="cnt_notify", help="Push automatic capacity alerts to assigned zone coordinators.")

        run_cnt_btn = st.button("▶ Run Counting & Face Analysis", type="primary", width="stretch", key="cnt_run_btn")

    with vc_view:
        if st.session_state.get("cnt_last_summary"):
            st.success(st.session_state["cnt_last_summary"])
        live_frame_ph = st.empty()
        live_metrics_ph = st.empty()
        if st.session_state.get("cnt_last_annotated") is not None:
            live_frame_ph.image(
                st.session_state["cnt_last_annotated"],
                caption="Last Processed Gate Frame (YOLOv8n + ByteTrack + YuNet/SFace)",
                width="stretch",
            )
        else:
            live_frame_ph.info("Configure a gate source on the left and click **▶ Run Counting & Face Analysis** to stream real-time IN/OUT counting and multi-face detection.")

        if st.session_state.get("cnt_export_mp4") and Path(st.session_state["cnt_export_mp4"]).exists():
            ep = Path(st.session_state["cnt_export_mp4"])
            st.video(str(ep))
            with open(ep, "rb") as vf:
                st.download_button(
                    f"⬇️ Download Annotated H.264 Video ({ep.name})",
                    data=vf.read(),
                    file_name=ep.name,
                    mime="video/mp4",
                    key="cnt_dl_mp4",
                )

    if run_cnt_btn and sel_loc is not None:
        source_arg = None
        if cnt_src_type == "Live Webcam / RTSP":
            source_arg = int(cnt_stream_src) if cnt_stream_src.strip().isdigit() else cnt_stream_src.strip()
        elif cnt_video_path is not None:
            source_arg = str(cnt_video_path)

        if source_arg is None:
            st.error("Please select or upload a video file first.")
        else:
            cap = cv2.VideoCapture(source_arg)
            if not cap.isOpened():
                st.error(f"Could not open video source `{source_arg}`. Try a bundled CCTV clip or uploaded MP4.")
            else:
                db.update_location_settings(
                    sel_lid,
                    max_capacity=int(cnt_max_cap),
                    line_orientation=line_orient,
                    line_pos=float(line_pos),
                    invert_direction=invert_dir,
                    baseline_occupancy=int(sel_loc["baseline_occupancy"]),
                )
                face_engine.cosine_threshold = float(sim_thresh)
                face_engine.reload_gallery()
                face_engine.reset_session()
                counter = BidirectionalPeopleCounter(
                    location_id=sel_lid,
                    location_name=sel_loc["name"],
                    max_capacity=int(cnt_max_cap),
                    zone_id=sel_loc["zone_id"],
                    line_orientation=line_orient,
                    line_pos=float(line_pos),
                    invert_direction=invert_dir,
                    baseline_occupancy=int(sel_loc["baseline_occupancy"]),
                    db=db,
                    face_engine=face_engine,
                    coordinator_mgr=pipeline.coordinators,
                    notify_coordinators=cnt_notify,
                )
                run_sid = f"cnt_{uuid.uuid4().hex[:7]}"
                src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                prog = st.progress(0.0, text="Running YOLOv8n + ByteTrack + YuNet face pipeline...")
                exported_frames: list[np.ndarray] = []
                processed = 0
                raw_idx = 0
                last_cf = None
                while cap.isOpened() and processed < int(cnt_max_f):
                    ok, frame = cap.read()
                    if not ok:
                        break
                    raw_idx += 1
                    if raw_idx % int(cnt_skip) != 0:
                        continue
                    t_sec = raw_idx / max(1.0, src_fps)
                    cf = counter.process_frame(
                        frame,
                        session_id=run_sid,
                        elapsed_sec=t_sec,
                        recognition_enabled=consent_rec,
                        blur_faces=(blur_faces and not consent_rec),
                        run_face_detection=run_face_det,
                        imgsz=640,
                        log_to_db=True,
                    )
                    last_cf = cf
                    exported_frames.append(cf.annotated_bgr)
                    rgb = cv2.cvtColor(cf.annotated_bgr, cv2.COLOR_BGR2RGB)
                    if processed % 2 == 0 or processed == int(cnt_max_f) - 1:
                        live_frame_ph.image(
                            rgb,
                            caption=f"{sel_loc['name']} • Frame {raw_idx} • IN {cf.total_in} | OUT {cf.total_out} | CURRENT {cf.current_crowd}/{cf.max_capacity} ({cf.density_level})",
                            width="stretch",
                        )
                        live_metrics_ph.markdown(
                            f"**Live Tally:** `IN: {cf.total_in}` &nbsp;|&nbsp; `OUT: {cf.total_out}` &nbsp;|&nbsp; "
                            f"`Current Crowd: {cf.current_crowd}` &nbsp;|&nbsp; `Occupancy: {cf.occupancy_pct:.0f}% ({cf.density_level})` &nbsp;|&nbsp; "
                            f"`Unique Faces: {cf.unique_faces}` &nbsp;|&nbsp; `Recognized: {cf.unique_recognized}`"
                        )
                    if cf.capacity_alert_triggered:
                        st.toast(cf.capacity_alert_triggered)
                    processed += 1
                    prog.progress(processed / float(cnt_max_f), text=f"Frame {processed}/{cnt_max_f} • IN {cf.total_in} | OUT {cf.total_out} | Faces {cf.unique_faces}")

                cap.release()
                prog.empty()
                if exported_frames:
                    out_mp4 = OUTPUTS_DIR / f"counted_{sel_lid}_{int(time.time())}.mp4"
                    encode_frames_h264(exported_frames, out_mp4, fps=max(6.0, src_fps / float(cnt_skip)))
                    st.session_state["cnt_export_mp4"] = str(out_mp4)
                    st.session_state["cnt_last_annotated"] = cv2.cvtColor(exported_frames[-1], cv2.COLOR_BGR2RGB)
                if last_cf is not None:
                    st.session_state["cnt_last_summary"] = (
                        f"Finished **{processed} frames** on `{sel_loc['name']}` — "
                        f"IN: **{last_cf.total_in}**, OUT: **{last_cf.total_out}**, "
                        f"Current Crowd: **{last_cf.current_crowd}/{last_cf.max_capacity}** (`{last_cf.density_level}`), "
                        f"Unique Faces: **{last_cf.unique_faces}** (Recognized: **{last_cf.unique_recognized}**)."
                    )
                st.rerun()

    st.markdown("---")

    # Multi-Location Capacity Matrix & Add New Gate
    st.markdown("### 🚪 Multi-Location Entry / Exit Gates & Capacity")
    gl1, gl2 = st.columns([1.45, 1.0])
    with gl1:
        st.plotly_chart(plot_location_occupancy_bars(locs_df), width="stretch")
        if not locs_df.empty:
            st.dataframe(
                locs_df[["location_id", "name", "zone_id", "camera_status", "total_in", "total_out", "baseline_occupancy", "current_crowd", "max_capacity"]],
                width="stretch",
                hide_index=True,
            )
    with gl2:
        with st.form("add_location_form", clear_on_submit=True):
            st.markdown("**Add New Entry / Exit Location**")
            nl_name = st.text_input("Location / Gate Name", placeholder="e.g. West Auditorium Entry")
            nc1, nc2 = st.columns(2)
            nl_zone = nc1.selectbox("Linked Zone (for alerts)", [z.zone_id for z in venue.zones], key="nl_zone")
            nl_cap = nc2.number_input("Max Capacity", min_value=5, max_value=10000, value=60, step=5, key="nl_cap")
            nl_base = st.number_input("Starting Crowd Inside", min_value=0, max_value=5000, value=0, step=1, key="nl_base")
            if st.form_submit_button("➕ Add Gate Location", type="primary", width="stretch"):
                if not nl_name.strip():
                    st.error("Please enter a gate/location name.")
                else:
                    new_lid = f"LOC-{uuid.uuid4().hex[:4].upper()}"
                    db.upsert_location(
                        {
                            "location_id": new_lid,
                            "name": nl_name.strip(),
                            "zone_id": nl_zone,
                            "max_capacity": int(nl_cap),
                            "baseline_occupancy": int(nl_base),
                            "camera_status": "READY",
                        }
                    )
                    st.success(f"Added `{new_lid}` — **{nl_name.strip()}** (Cap: {int(nl_cap)}).")
                    st.rerun()

        if sel_loc is not None:
            rc_a, rc_b = st.columns(2)
            if rc_a.button("🔄 Reset Counts", width="stretch", help=f"Reset IN/OUT counts for {sel_loc['name']}"):
                db.reset_location_counts(sel_lid)
                st.toast(f"Reset IN/OUT counts for {sel_loc['name']}.")
                st.rerun()
            if rc_b.button("🗑️ Remove Gate", width="stretch", disabled=(len(locs_df) <= 1), help=f"Remove {sel_loc['name']}"):
                db.delete_location(sel_lid)
                st.rerun()

    st.markdown("---")

    # Hourly / Daily / Weekly Crowd Analytics & Peak Hours
    st.markdown("### 📊 Hourly, Daily & Weekly Crowd-Count Analytics")
    at_hr, at_day, at_wk = st.tabs(["Hourly (24h)", "Daily (7 Days)", "Weekly"])
    with at_hr:
        ac1, ac2 = st.columns([1.25, 1.0])
        ac1.plotly_chart(plot_inout_analytics(hourly_df, "hour_label", "Hourly Entries vs. Exits & Net Crowd", show_curve=True), width="stretch")
        ac2.plotly_chart(plot_peak_hours_bars(hourly_df), width="stretch")
    with at_day:
        st.plotly_chart(plot_inout_analytics(daily_df, "date", "Daily Entries vs. Exits (Last 7 Days)", show_curve=False), width="stretch")
    with at_wk:
        st.plotly_chart(plot_inout_analytics(weekly_df, "week", "Weekly Entries vs. Exits Trend", show_curve=False), width="stretch")

    cross_log = db.get_crossing_events(limit=100)
    if not cross_log.empty:
        with st.expander("Recent IN / OUT Crossing Event Log & CSV Export", expanded=False):
            st.dataframe(cross_log[["event_ts", "location_id", "gate_name", "track_id", "direction", "person_label", "is_seed"]].head(40), width="stretch", hide_index=True)
            st.download_button(
                "⬇️ Export Crossing Events (CSV)",
                data=cross_log.to_csv(index=False).encode("utf-8"),
                file_name="crowdpulse_inout_crossings.csv",
                mime="text/csv",
                key="dl_cross_csv",
            )
    if not hourly_df.empty and "entries" in hourly_df.columns:
        _ent = hourly_df["entries"].astype(float)
        _mu = float(_ent.mean())
        _sd = float(_ent.std()) if len(_ent) > 1 else 0.0
        _anoms = hourly_df[_ent > (_mu + 1.8 * max(1.0, _sd))]
        if not _anoms.empty:
            _pk_lbls = ", ".join(str(x) for x in _anoms["hour_label"].head(4).tolist())
            st.warning(f"⚡ **Unusual Entry Pattern Detected:** Significant entry spike(s) above baseline (`>{_mu + 1.8 * max(1.0, _sd):.0f}` entries/hr) at **{_pk_lbls}**.")
        st.download_button(
            "⬇️ Export Hourly Flow Summary (CSV)",
            data=hourly_df.to_csv(index=False).encode("utf-8"),
            file_name="crowdpulse_hourly_flow_summary.csv",
            mime="text/csv",
            key="dl_hourly_csv",
        )

    st.markdown("---")

    # Consent-Based Face Registry & Sightings
    st.markdown("### 🧑‍💼 Consent-Based Face Registry (Privacy-Preserving Opt-In)")
    st.caption(
        "Anonymous people counting is always the default. Only individuals who provide **explicit consent** may be enrolled below; "
        "revoking consent deletes both their embedding and sighting history immediately."
    )
    fr_col, fs_col = st.columns([1.05, 1.35])
    with fr_col:
        with st.form("enroll_face_form", clear_on_submit=True):
            rf_name = st.text_input("Full Name", placeholder="e.g. Neha Sharma")
            rf_c1, rf_c2 = st.columns(2)
            rf_role = rf_c1.selectbox("Role", ["Zone Coordinator", "Staff / Security", "Medical Team", "Event Lead", "Authorized VIP"])
            rf_dept = rf_c2.text_input("Department", value="Crowd Operations")
            rf_photo = st.file_uploader("Upload Front-Facing Photo (.jpg, .png, .webp)", type=["jpg", "jpeg", "png", "webp"])
            rf_note = st.text_input("Consent Record Reference", placeholder="e.g. Signed opt-in form #104")
            rf_consent = st.checkbox("✅ I confirm explicit written/digital consent was obtained from this individual.", value=False)
            if st.form_submit_button("🛡️ Enroll Consented Face", type="primary", width="stretch"):
                if rf_photo is None:
                    st.error("Please upload a clear front-facing photo.")
                else:
                    file_bytes = np.asarray(bytearray(rf_photo.read()), dtype=np.uint8)
                    img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    res_en = face_engine.enroll_face_from_image(
                        image_bgr=img_bgr,
                        full_name=rf_name,
                        role=rf_role,
                        department=rf_dept,
                        consent_confirmed=rf_consent,
                        consent_note=rf_note,
                    )
                    if res_en["ok"]:
                        st.success(f"Enrolled **{res_en['full_name']}** (`{res_en['face_id']}`) — 128-D SFace embedding saved.")
                        st.rerun()
                    else:
                        st.error(res_en["error"])

    with fs_col:
        st.markdown(f"**Registered Consented Individuals ({len(faces_df)})**")
        if faces_df.empty:
            st.info("No individuals enrolled yet. CrowdPulse is operating in **100% anonymous privacy-preserving counting mode**.")
        else:
            for _, frow in faces_df.iterrows():
                is_act = bool(frow["active"])
                fc1, fc2, fc3 = st.columns([0.55, 2.3, 1.15])
                if frow["preview_path"] and Path(frow["preview_path"]).exists():
                    fc1.image(str(frow["preview_path"]), width=52)
                fc2.markdown(
                    f"**{frow['full_name']}** (`{frow['face_id']}`)  \n"
                    f"<span style='font-size:0.78rem;color:#94A3B8;'>{frow['role']} · {frow['department']} · Consent: {str(frow['consent_date'])[:10]} · {'ACTIVE' if is_act else 'PAUSED'}</span>",
                    unsafe_allow_html=True,
                )
                if fc3.button("Pause" if is_act else "Resume", key=f"ftog_{frow['face_id']}", width="stretch"):
                    db.set_face_active(frow["face_id"], not is_act)
                    face_engine.reload_gallery()
                    st.rerun()
                if fc3.button("Revoke & Delete", key=f"fdel_{frow['face_id']}", width="stretch"):
                    prev_p = db.delete_registered_face(frow["face_id"])
                    if prev_p and Path(prev_p).exists():
                        Path(prev_p).unlink(missing_ok=True)
                    face_engine.reload_gallery()
                    st.rerun()

        if not sightings_df.empty:
            st.markdown("**Deduplicated Face Sightings Log**")
            st.dataframe(sightings_df[["seen_ts", "location_id", "full_name", "is_recognized", "similarity"]].head(20), width="stretch", hide_index=True)

    st.markdown("---")

    # Real-Time Capacity Safety Alerts Log
    ca_h1, ca_h2 = st.columns([3.0, 1.0])
    ca_h1.markdown(f"### 🚨 Capacity Safety Alerts ({len(unacked_cap_df)} active)")
    if ca_h2.button("✅ ACK All Capacity Alerts", width="stretch", disabled=unacked_cap_df.empty):
        db.acknowledge_all_capacity_alerts()
        st.rerun()

    if cap_alerts_df.empty:
        st.info("No capacity breach alerts triggered yet. Breaches fire automatically when any location reaches ≥70% (HIGH) or ≥90% (CRITICAL).")
    else:
        for _, cr in cap_alerts_df.head(10).iterrows():
            col = "#EF4444" if cr["density_level"] == "CRITICAL" else ("#F97316" if cr["density_level"] == "HIGH" else "#10B981")
            st.markdown(
                f"""
                <div class="cp-rec-card" style="--accent:{col}; padding:10px 14px; margin-bottom:6px;">
                  <div class="cp-rec-head">
                    <div>
                      <span class="cp-badge" style="background:{col}22;color:{col};border:1px solid {col}66;">{cr['density_level']}</span>
                      &nbsp;<strong>{cr['location_name']} ({cr['location_id']})</strong>
                    </div>
                    <span style="font-size:0.74rem;color:{'#10B981' if cr['acknowledged'] else '#FBBF24'};font-family:'JetBrains Mono',monospace;">{'ACK' if cr['acknowledged'] else 'ACTIVE'}</span>
                  </div>
                  <div style="font-size:0.86rem;color:#E2E8F0;">{cr['message']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =========================== TAB 8: FACE RECOGNITION & IDENTITY MANAGEMENT ===========================
with tab_identity:
    render_identity_management_tab(db, id_mgr, last_res)


# =========================== TAB 9: SAFETY, OBJECTS & AI ASSISTANT ===========================
with tab_safety:
    render_safety_hub_tab(
        db=db,
        venue=venue,
        last_res=last_res,
        pred_report=pred_report,
        data_mode=current_data_mode,
        closed_zones=st.session_state["closed_zones"],
    )


# =========================== TAB 10: MOBILE FIELD CAMERA ===========================
with tab_mobile:
    render_mobile_field_tab(
        db=db,
        coord_mgr=pipeline.coordinators or CoordinatorManager(db=db),
        venue=venue,
        analyzer=mobile_analyzer,
        session_id=st.session_state["session_id"],
    )



