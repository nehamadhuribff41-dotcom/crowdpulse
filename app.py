"""CrowdPulse — AI-Powered Predictive Crowd Intelligence & Disaster Prevention System."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any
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
from core.auth import CoordinatorAuthManager
from core.coordinators import CHANNELS, CoordinatorManager
from core.database import CrowdDatabase
from core.emergency_assistant import compute_safety_score
from core.emergency_detector import EmergencyThresholds
from core.event_manager import build_venue_from_event, render_coordinator_login_panel, render_event_manager_tab
from core.mobile_field import MobileCrowdAnalyzer
from core.mobile_ui import render_mobile_field_tab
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
def get_mobile_analyzer() -> MobileCrowdAnalyzer:
    return MobileCrowdAnalyzer()


db = get_db()
auth_mgr = CoordinatorAuthManager(db=db)
mobile_analyzer = get_mobile_analyzer()
presets = get_venue_presets()

# ---------------------------------------------------------------------------
# Entry Routing: Default = Citizen's Eye (main) + Top-Right Coordinator Login
# ---------------------------------------------------------------------------
_view_param = str(st.query_params.get("view", "")).lower()
_invite_param = str(st.query_params.get("invite", "")).strip().upper()
current_coord_user = st.session_state.get("coord_auth")

if current_coord_user is None or _view_param in {"citizen", "mobile"}:
    # Hide sidebar on Citizen's Eye & Login screens for clean full-width UX
    st.markdown(
        "<style>[data-testid='stSidebar'],[data-testid='collapsedControl']{display:none!important;}</style>",
        unsafe_allow_html=True,
    )
    _hdr_left, _hdr_right = st.columns([3.2, 1.15])
    with _hdr_left:
        st.markdown(
            "<div style='font-size:1.35rem;font-weight:800;color:#F8FAFC;padding-top:4px;'>"
            "🛡️ Crowd<span style='color:#00E5FF;'>Pulse</span>"
            "<span style='font-size:0.88rem;font-weight:500;color:#94A3B8;'> · Citizen's Eye</span></div>",
            unsafe_allow_html=True,
        )
    _wants_login = (
        bool(st.session_state.get("show_login", False))
        or _view_param == "login"
        or bool(_invite_param)
    ) and (_view_param not in {"citizen", "mobile"} or bool(st.session_state.get("show_login", False)))

    with _hdr_right:
        if current_coord_user is not None:
            if st.button("🖥️ Coordinator Menu", type="primary", width="stretch", key="top_back_coord"):
                st.query_params.pop("view", None)
                st.session_state["show_login"] = False
                st.rerun()
        elif _wants_login:
            if st.button("← Citizen's Eye", width="stretch", key="top_back_citizen"):
                st.session_state["show_login"] = False
                st.query_params.clear()
                st.rerun()
        else:
            if st.button("🔐 Coordinator Login", type="primary", width="stretch", key="top_login_btn"):
                st.session_state["show_login"] = True
                st.query_params.pop("view", None)
                st.rerun()

    st.markdown("<hr style='margin:6px 0 12px 0;border-color:#1E293B;'>", unsafe_allow_html=True)

    if _wants_login and current_coord_user is None:
        render_coordinator_login_panel(db=db, auth=auth_mgr, prefill_invite=_invite_param)
        st.stop()

    render_mobile_field_tab(
        db=db,
        coord_mgr=CoordinatorManager(db=db),
        venue=presets.get("festival_plaza", next(iter(presets.values()))),
        analyzer=mobile_analyzer,
        session_id="citizen_eye",
        standalone_citizen=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Authenticated Coordinator Menu — Session State Initialization
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "session_id": f"sess_{uuid.uuid4().hex[:8]}",
        "session_started": False,
        "venue_id": "festival_plaza",
        "active_event_id": "",
        "source_mode": "Live Simulated CCTV",
        "sim_scenario": "festival_surge",
        "sim_obj": None,
        "sim_key": None,
        "pipeline": None,
        "pipeline_key": None,
        "last_result": None,
        "timeline": [],
        "zone_timeline": {},
        "cc_auto_live": True,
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

# Top-right Coordinator identity & logout bar
_ch1, _ch2, _ch3 = st.columns([3.0, 1.0, 0.8])
_active_ev_id_hdr = str(st.session_state.get("active_event_id", ""))
_active_ev_hdr = db.get_registered_event(_active_ev_id_hdr) if _active_ev_id_hdr else None
_ev_badge_hdr = f" · Active Event: **{_active_ev_hdr['event_name']}**" if _active_ev_hdr else ""
_ch1.markdown(
    f"<div style='font-size:0.84rem;color:#CBD5E1;padding-top:6px;'>"
    f"👤 <strong>{current_coord_user.get('display_name', 'Coordinator')}</strong> "
    f"<span style='color:#00E5FF;'>({current_coord_user.get('role', 'COORDINATOR')})</span>"
    f"{_ev_badge_hdr}</div>",
    unsafe_allow_html=True,
)
if _ch2.button("👁️ Citizen's Eye", width="stretch", key="coord_open_citizen"):
    st.query_params["view"] = "citizen"
    st.rerun()
if _ch3.button("🚪 Logout", width="stretch", key="coord_logout_btn"):
    st.session_state.pop("coord_auth", None)
    st.session_state.pop("auth_pw_mode", None)
    st.session_state["auth_form_gen"] = int(st.session_state.get("auth_form_gen", 0)) + 1
    st.session_state["show_login"] = False
    st.query_params.clear()
    st.rerun()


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

    if _active_ev_hdr is not None:
        st.success(f"🗓️ Active Event: **{_active_ev_hdr['event_name']}**")
        venue = build_venue_from_event(_active_ev_hdr)
        selected_venue_id = venue.venue_id
        if st.button("Switch to Preset Venue", width="stretch", key="sb_clr_event"):
            st.session_state["active_event_id"] = ""
            st.session_state["sim_obj"] = None
            st.session_state["pipeline"] = None
            st.session_state["last_result"] = None
            st.rerun()
    else:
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
    yolo_weights_map = {f"Pretrained COCO ({YOLO_MODEL_NAME})": YOLO_MODEL_NAME}
    if CUSTOM_YOLO_MODEL_PATH.exists():
        yolo_weights_map["Kaggle Crowd/Head (Fine-Tuned)"] = str(CUSTOM_YOLO_MODEL_PATH)
    if SHANGHAITECH_YOLO_MODEL_PATH.exists():
        yolo_weights_map["ShanghaiTech Crowd/Head (Fine-Tuned)"] = str(SHANGHAITECH_YOLO_MODEL_PATH)

    st.markdown("---")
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
        sim_agents = st.slider("Crowd Size", 40, 240, 145, 5)
        sim_panic = st.checkbox("Simulate Panic / Rush", value=False)
    elif source_mode == "Pre-Recorded Video":
        sample_files = sorted(SAMPLES_DIR.glob("*.mp4"), key=lambda p: (0 if "drive_live" in p.name else 1, p.name))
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
                "Or Choose Sample Video",
                sample_files,
                format_func=lambda p: p.stem.replace("_", " ").title(),
            )
            selected_video_path = chosen_sample
        else:
            st.warning("No sample videos found yet. Run `python scripts/generate_samples.py`.")
    else:
        rtsp_url = st.text_input("Camera Index or RTSP / HTTP URL", value=DEFAULT_RTSP_URL or "0", help="Enter 0 for webcam or rtsp://user:pass@host/stream")

    with st.expander("⚙️ Advanced Settings", expanded=False):
        det_label = st.selectbox("Detection & Tracking Engine", list(detector_label_map.keys()), index=default_det_idx)
        detector_mode = detector_label_map[det_label]
        yolo_weights_label = st.selectbox(
            "YOLO Model Weights",
            list(yolo_weights_map.keys()),
            index=0,
            disabled=(detector_mode != "yolo_bytetrack"),
            help="Switch between pretrained COCO full-body person detection and the fine-tuned crowd head detector.",
        )
        selected_yolo_model = yolo_weights_map[yolo_weights_label]
        conf_thresh = st.slider("YOLO Confidence Threshold", 0.15, 0.75, 0.30, 0.05)

        st.markdown("**Map & Video Overlays**")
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
            format_func=lambda s: "Safety (Green → Red)" if s == "safety" else "Turbo Spectrum",
        )
        heatmap_alpha = st.slider("Heatmap Opacity", 0.15, 0.75, 0.42, 0.05)

        st.markdown("**Alert Limits (Important Alerts Only)**")
        watch_th = st.slider("Watch", 15, 55, int(DEFAULT_WATCH_THRESHOLD), 1)
        warn_th = st.slider("Warning (Alert)", 40, 78, int(DEFAULT_WARNING_THRESHOLD), 1)
        crit_th = st.slider("Critical (Urgent)", 65, 95, int(DEFAULT_CRITICAL_THRESHOLD), 1)
        st.caption(f"Only alerts at Warning (≥{warn_th}) or Critical (≥{crit_th}) notify coordinators.")
        webhook_url = st.text_input("Optional Webhook URL", value=ALERT_WEBHOOK_URL, placeholder="https://hooks.slack.com/...")

    if st.button("🔄 Reset Session", width="stretch"):
        st.session_state["session_id"] = f"sess_{uuid.uuid4().hex[:8]}"
        st.session_state["session_started"] = False
        st.session_state["sim_obj"] = None
        st.session_state["pipeline"] = None
        st.session_state["timeline"] = []
        st.session_state["zone_timeline"] = {}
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
    t_val = round(res.elapsed_sec, 1)
    st.session_state["timeline"].append(
        {
            "elapsed_sec": t_val,
            "overall_risk": res.summary["overall_risk"],
            "total_count": res.summary["total_count"],
            "peak_density": res.summary["peak_density"],
            "avg_speed": res.summary["avg_speed"],
        }
    )
    if len(st.session_state["timeline"]) > 180:
        st.session_state["timeline"] = st.session_state["timeline"][-180:]
    zt = st.session_state.setdefault("zone_timeline", {})
    for zid, zrep in res.zone_reports.items():
        buf = zt.setdefault(zid, [])
        buf.append({"elapsed_sec": t_val, "risk_score": float(zrep.risk_score), "count": int(zrep.count)})
        if len(buf) > 180:
            zt[zid] = buf[-180:]


current_data_mode = "DEMO_MODE" if source_mode == "Live Simulated CCTV" else "LIVE_DATA"


def _step_simulation(steps: int = 1, log_interval_sec: float = 2.0) -> FrameAnalysisResult:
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
            log_interval_sec=log_interval_sec,
            heatmap_style=heatmap_style,
            show_hotspots=show_hotspots,
            data_mode=current_data_mode,
        )
        _record_timeline(last)
    return last


# Warm-start so dashboard is never blank on first load
if st.session_state["last_result"] is None:
    _step_simulation(steps=3)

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
tab_live, tab_events, tab_mobile, tab_safety, tab_pred, tab_route, tab_coord, tab_sim, tab_hist = st.tabs(
    [
        "📡 Live Overview",
        "🗓️ Events & Team",
        "👁️ Citizen's Eye",
        "🤖 Assistant & Cameras",
        "📈 Risks & Reports",
        "🧭 Safe Exit Routes",
        "📱 Coordinators",
        "🧪 Simulations",
        "🗂️ Past Reports",
    ]
)

# Pre-load cross-module alerts once per rerun for unified Command Center visibility
_cam_offline_df = db.get_camera_health_events(only_unresolved=True, limit=40)
_mob_cams_top = db.list_mobile_cameras(only_active=True)
_mob_reps_top = db.list_blind_spot_reports(limit=10)


def _crop_zone_feed(frame_bgr: np.ndarray, zone_obj: Any, cam_label: str, z_rep: Any) -> np.ndarray:
    """Crop the annotated CCTV frame to a single selected zone with a readable status header."""
    fh, fw = frame_bgr.shape[:2]
    pad_x = int(fw * 0.015)
    pad_y = int(fh * 0.02)
    x1 = max(0, int(round(zone_obj.x1 * fw)) - pad_x)
    x2 = min(fw, int(round(zone_obj.x2 * fw)) + pad_x)
    y1 = max(0, int(round(zone_obj.y1 * fh)) - pad_y)
    y2 = min(fh, int(round(zone_obj.y2 * fh)) + pad_y)
    crop = frame_bgr[y1:y2, x1:x2].copy()
    ch, cw = crop.shape[:2]
    if ch < 240 or cw < 360:
        scale = max(240.0 / max(1, ch), 360.0 / max(1, cw))
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)), interpolation=cv2.INTER_CUBIC)
    bar_h = 34
    canvas = np.zeros((crop.shape[0] + bar_h, crop.shape[1], 3), dtype=np.uint8)
    canvas[:bar_h, :] = (20, 15, 10)
    canvas[bar_h:, :] = crop
    header = (
        f"{zone_obj.zone_id} {zone_obj.name.upper()} | CAM: {cam_label} | "
        f"{z_rep.count} pax | {z_rep.density_ppm2:.2f}/m2 | R:{z_rep.risk_score:.0f} ({z_rep.risk_level})"
    )
    cv2.putText(canvas, header[:92], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 229, 255), 1, cv2.LINE_AA)
    return canvas


def _resolve_command_filters(
    locs_df: pd.DataFrame,
    venue_obj: Any,
    sel_cam: str,
    sel_zone: str,
) -> tuple[list[str], pd.DataFrame, str | None]:
    """Resolve active zone IDs and matching camera rows from Command Center filters."""
    all_zone_ids = [z.zone_id for z in venue_obj.zones]
    cam_to_zone: dict[str, str] = {}
    if not locs_df.empty and "location_id" in locs_df.columns and "zone_id" in locs_df.columns:
        cam_to_zone = dict(zip(locs_df["location_id"].astype(str), locs_df["zone_id"].astype(str)))

    mismatch_msg: str | None = None
    if sel_cam != "ALL" and sel_zone != "ALL":
        cam_z = cam_to_zone.get(sel_cam)
        if cam_z and cam_z != sel_zone:
            mismatch_msg = (
                f"Camera **`{sel_cam}`** is assigned to zone **`{cam_z}`**, not **`{sel_zone}`**. "
                f"Select **All Cameras** to inspect **`{sel_zone}`**, or switch Zone Filter to **`{cam_z}`**."
            )
            return [], locs_df.iloc[0:0], mismatch_msg
        active_zones = [sel_zone]
        filt_locs = locs_df[locs_df["location_id"].astype(str) == sel_cam] if not locs_df.empty else locs_df
        return active_zones, filt_locs, None

    if sel_cam != "ALL":
        cam_z = cam_to_zone.get(sel_cam)
        active_zones = [cam_z] if (cam_z in all_zone_ids) else all_zone_ids
        filt_locs = locs_df[locs_df["location_id"].astype(str) == sel_cam] if not locs_df.empty else locs_df
        return active_zones, filt_locs, None

    if sel_zone != "ALL":
        active_zones = [sel_zone]
        filt_locs = (
            locs_df[locs_df["zone_id"].astype(str) == sel_zone]
            if (not locs_df.empty and "zone_id" in locs_df.columns)
            else locs_df
        )
        return active_zones, filt_locs, None

    return all_zone_ids, locs_df, None


def _build_filtered_timeline_df(
    active_zone_ids: list[str],
    sel_time: str,
    full_venue: bool,
) -> tuple[pd.DataFrame, str, str, str]:
    """Return (df, x_col, x_label, chart_title) honoring Zone, Camera, and Time Period filters."""
    if sel_time == "Live Session":
        if full_venue:
            df = pd.DataFrame(st.session_state["timeline"])
            return df, "elapsed_sec", "Elapsed Time (s)", "Live Risk & Crowd Count Trajectory (All Zones)"
        zt_map: dict[str, list[dict[str, float]]] = st.session_state.get("zone_timeline", {})
        bucket: dict[float, dict[str, float]] = {}
        for zid in active_zone_ids:
            for pt in zt_map.get(zid, []):
                t = float(pt["elapsed_sec"])
                row = bucket.setdefault(t, {"elapsed_sec": t, "overall_risk": 0.0, "total_count": 0.0})
                row["overall_risk"] = max(row["overall_risk"], float(pt["risk_score"]))
                row["total_count"] += float(pt["count"])
        rows = [bucket[t] for t in sorted(bucket.keys())]
        z_lbl = ", ".join(active_zone_ids)
        return pd.DataFrame(rows), "elapsed_sec", "Elapsed Time (s)", f"Live Risk & Crowd Trajectory ({z_lbl})"

    hours_map = {"Last 1 Hour": 1.0, "Last 24 Hours": 24.0, "Last 7 Days": 168.0}
    hrs = hours_map.get(sel_time, 1.0)
    hist_df = db.get_zone_history_window(zone_ids=None if full_venue else active_zone_ids, hours_back=hrs, limit=360)
    if hist_df.empty:
        return pd.DataFrame(), "time_label", f"Time ({sel_time})", f"Crowd History ({sel_time} — awaiting samples)"
    hist_df["time_bucket"] = pd.to_datetime(hist_df["ts_iso"], errors="coerce", utc=True).dt.strftime("%m-%d %H:%M")
    agg = (
        hist_df.groupby("time_bucket", as_index=False)
        .agg(overall_risk=("risk_score", "max"), total_count=("count", "sum"))
        .rename(columns={"time_bucket": "time_label"})
    )
    scope_lbl = "All Zones" if full_venue else ", ".join(active_zone_ids)
    return agg, "time_label", f"UTC Time ({sel_time})", f"Risk & Crowd Trajectory — {scope_lbl} ({sel_time})"


# =========================== TAB 1: LIVE COMMAND CENTER ===========================
with tab_live:
    # Compact Mobile Blind-Spot Coverage indicator when citizens/coordinators submit field reports
    if not _mob_cams_top.empty or not _mob_reps_top.empty:
        _latest_rep_txt = ""
        if not _mob_reps_top.empty:
            _lr = _mob_reps_top.iloc[0]
            _latest_rep_txt = f" • Latest: **{_lr['area_label']} ({_lr['zone_id']})** — {int(_lr['peak_count'])} pax ({float(_lr['density_ppm2']):.2f}/m², {_lr['safety_level']})"
        st.info(f"📱 **Citizen's Eye Coverage Active:** **{len(_mob_cams_top)}** mobile camera(s), **{len(_mob_reps_top)}** recent field report(s){_latest_rep_txt}.")

    # Explicit data-source provenance & anonymous tracking pill
    mode_badge_col = "#F59E0B" if current_data_mode == "DEMO_MODE" else "#10B981"
    mode_badge_lbl = (
        "LIVE STREAMING ZONE TELEMETRY — Continuous Simulation Feed (switch Video Feed Source to Pre-Recorded Video or Live Camera / RTSP for real CCTV)"
        if current_data_mode == "DEMO_MODE"
        else f"LIVE DATA — Processing Real Video / Camera Feed ({source_mode})"
    )
    st.markdown(
        f"<div style='display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;"
        f"background:{mode_badge_col}18;border:1px solid {mode_badge_col}66;border-radius:8px;"
        f"padding:6px 12px;margin-bottom:8px;font-size:0.78rem;color:{mode_badge_col};font-weight:700;'>"
        f"<span>{'🟢 ' if current_data_mode == 'DEMO_MODE' else '📡 '}{mode_badge_lbl}</span>"
        f"<span style='color:#38BDF8;'>🛡️ ANONYMOUS TRACKING (Zero Facial Identity Stored)</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # Integrated Centralized Command Center Filters (Camera, Zone, Time Period) — directly drives ALL views below
    with st.expander("🎛️ Command Center Filters (Camera, Zone, Time Period)", expanded=True):
        fl1, fl2, fl3 = st.columns(3)
        _cam_label_map: dict[str, str] = {"ALL": "All Cameras (Venue-Wide)"}
        if not _locs_top.empty and "location_id" in _locs_top.columns:
            for _, _lr in _locs_top.iterrows():
                _lid = str(_lr["location_id"])
                _cam_label_map[_lid] = f"{_lid} — {_lr.get('name', _lid)} ({_lr.get('zone_id', '?')})"
        _cam_filter_opts = list(_cam_label_map.keys())
        _sel_cam_filter = fl1.selectbox(
            "Camera Filter",
            _cam_filter_opts,
            format_func=lambda k: _cam_label_map.get(k, k),
            key="cc_cam_filter",
        )
        _zone_label_map = {"ALL": "All Zones (Z1–Z6)"}
        for _z in venue.zones:
            _zone_label_map[_z.zone_id] = f"{_z.zone_id} — {_z.name}"
        _sel_zone_filter = fl2.selectbox(
            "Zone Filter",
            list(_zone_label_map.keys()),
            format_func=lambda k: _zone_label_map.get(k, k),
            key="cc_zone_filter",
        )
        _sel_time_filter = fl3.selectbox(
            "Time Period",
            ["Live Session", "Last 1 Hour", "Last 24 Hours", "Last 7 Days"],
            key="cc_time_filter",
        )

    # Live control bar for current source mode
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.35, 1.15, 1.15, 2.35])
    if source_mode == "Live Simulated CCTV":
        _auto_live = ctrl_col1.toggle(
            "🟢 Live Auto-Stream",
            key="cc_auto_live",
            help="Continuously updates zone feeds, heatmap, risk charts, and the telemetry table while this page stays open.",
        )
        btn_step = ctrl_col2.button("⏭ Step Frame", width="stretch", key="cc_step_btn")
        _refresh_sec = ctrl_col3.select_slider(
            "Refresh Rate",
            options=[4.0, 6.0, 10.0, 15.0],
            value=6.0,
            format_func=lambda x: f"{x:.0f}s",
            key="cc_refresh_sec",
        )
        ctrl_col4.caption("Zone feeds, KPIs, heatmap, risk bars, and the Zone Telemetry table update live automatically while the site is open.")
        if btn_step:
            _step_simulation(steps=1, log_interval_sec=0.0)
            st.rerun()
    elif source_mode == "Pre-Recorded Video":
        _auto_live = False
        _refresh_sec = 2.0
        btn_analyze = ctrl_col1.button("▶ Analyze Video", type="primary", width="stretch", disabled=(selected_video_path is None))
        frame_skip = ctrl_col2.selectbox("Frame Skip", [1, 2, 3, 5], index=1)
        max_frames = ctrl_col3.selectbox("Max Frames", [45, 75, 120, 200], index=1)
        export_mp4 = ctrl_col4.checkbox("Export Annotated MP4 Video", value=True)

        if btn_analyze and selected_video_path is not None:
            sid = _ensure_session_row(selected_video_path.name)
            pipeline.reset()
            st.session_state["timeline"] = []
            st.session_state["zone_timeline"] = {}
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
        _auto_live = False
        _refresh_sec = 2.0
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

    # Live fragment: keeps KPIs, tactical feed, heatmap, risk bars, trajectory chart & telemetry table LIVE automatically
    @st.fragment(run_every=_refresh_sec if (source_mode == "Live Simulated CCTV" and _auto_live) else None)
    def _render_live_command_panel() -> None:
        if source_mode == "Live Simulated CCTV" and _auto_live:
            cur_res = _step_simulation(steps=1, log_interval_sec=15.0)
        else:
            cur_res = st.session_state["last_result"]

        locs_now = db.list_locations()
        active_zones, filt_locs, mismatch_msg = _resolve_command_filters(
            locs_now, venue, _sel_cam_filter, _sel_zone_filter
        )
        full_venue = (_sel_cam_filter == "ALL" and _sel_zone_filter == "ALL")

        if mismatch_msg:
            st.warning(f"⚠️ {mismatch_msg}")
            st.info("No matching camera/zone feed for the selected combination. Adjust **Camera Filter** or **Zone Filter** above.")
            return

        filt_reports = {zid: rep for zid, rep in cur_res.zone_reports.items() if zid in active_zones}
        if not filt_reports:
            st.info("No active zone metrics match the selected filter.")
            return

        # Recompute scope-accurate KPIs strictly from the filtered zones / camera
        scope_risk = float(cur_res.summary["overall_risk"]) if full_venue else max(r.risk_score for r in filt_reports.values())
        scope_safety, scope_s_lbl, scope_s_col = compute_safety_score(scope_risk)
        scope_count = int(sum(r.count for r in filt_reports.values()))
        scope_cap = int(sum(z.safe_capacity for z in venue.zones if z.zone_id in active_zones))
        if not filt_locs.empty and "max_capacity" in filt_locs.columns:
            scope_cap = max(scope_cap, int(filt_locs["max_capacity"].sum()))
        scope_cap_pct = (scope_count / max(1, scope_cap)) * 100.0
        scope_in = int(filt_locs["total_in"].sum()) if (not filt_locs.empty and "total_in" in filt_locs.columns) else 0
        scope_out = int(filt_locs["total_out"].sum()) if (not filt_locs.empty and "total_out" in filt_locs.columns) else 0
        peak_z_rep = max(filt_reports.values(), key=lambda r: r.density_ppm2)
        peak_risk_rep = max(filt_reports.values(), key=lambda r: r.risk_score)
        high_risk_zones = [r.zone_id for r in filt_reports.values() if r.risk_score >= 60]

        inc_df_now = db.get_emergency_incidents(status="ACTIVE", limit=60)
        if not inc_df_now.empty and "zone_id" in inc_df_now.columns and not full_venue:
            inc_df_now = inc_df_now[inc_df_now["zone_id"].astype(str).isin(active_zones)]
        active_em_n = len(inc_df_now)

        cam_off_now = db.get_camera_health_events(only_unresolved=True, limit=40)
        if not cam_off_now.empty and not full_venue:
            if _sel_cam_filter != "ALL":
                cam_off_now = cam_off_now[cam_off_now["camera_id"].astype(str) == _sel_cam_filter]
            elif "zone_id" in cam_off_now.columns:
                cam_off_now = cam_off_now[cam_off_now["zone_id"].astype(str).isin(active_zones)]
        off_cam_n = int((cam_off_now["status"] == "OFFLINE").sum()) if not cam_off_now.empty else 0
        cams_total_s = len(filt_locs)
        cams_ready_s = int((filt_locs["camera_status"].isin(["ONLINE", "READY"])).sum()) if (not filt_locs.empty and "camera_status" in filt_locs.columns) else 0

        eta_s = cur_res.summary.get("eta_critical_sec") if full_venue else peak_risk_rep.eta_critical_sec
        eta_text = "BREACHED" if eta_s == 0 else (f"~{eta_s}s" if eta_s else ">15m")
        evac_status = "EVACUATE" if scope_safety < 35 else ("STANDBY" if scope_safety < 60 else "NORMAL")
        evac_col = "#EF4444" if evac_status == "EVACUATE" else ("#F97316" if evac_status == "STANDBY" else "#10B981")

        # Forecast scoped strictly to filtered zones
        scope_pred = _pred_engine.forecast(
            zone_reports=filt_reports,
            timeline_rows=st.session_state["timeline"],
            max_capacity=max(1, scope_cap),
            current_gate_crowd=None,
            data_mode=current_data_mode,
        )
        p15_s = next((h for h in scope_pred.horizons if h.horizon_min == 15), None)

        scope_tag = "All Zones & Cameras" if full_venue else f"Filtered: {', '.join(active_zones)} | Cam: {_sel_cam_filter} | {_sel_time_filter}"
        pulse_dot = "🟢 LIVE" if (source_mode == "Live Simulated CCTV" and _auto_live) else "⏸ PAUSED"
        st.caption(f"{pulse_dot} • **{scope_tag}** • UTC `{datetime.now(timezone.utc).strftime('%H:%M:%S')}`")

        # Plain-English "What To Do Right Now" Action Banner
        _live_router = SmartCrowdRouter(venue)
        _best_exit_info = _live_router.find_safest_exit_route(
            peak_risk_rep.zone_id, cur_res.zone_reports, closed_zones=st.session_state["closed_zones"]
        )
        if peak_risk_rep.risk_score >= 60:
            _bcol = "#EF4444" if peak_risk_rep.risk_score >= 80 else "#F97316"
            _blbl = "URGENT ACTION NEEDED" if peak_risk_rep.risk_score >= 80 else "ACTION NEEDED"
            _verb = "Stop new entries" if peak_risk_rep.risk_score >= 80 else "Slow down entries"
            _ex_txt = (
                f"Best Exit: <strong>{_best_exit_info.get('target_exit_name', 'Open Gate')}</strong> "
                f"({' → '.join(_best_exit_info.get('path', []))}) · {_best_exit_info.get('walk_time_label', '')} walk"
                if _best_exit_info.get("target_exit")
                else "Check nearest open exit immediately."
            )
            st.markdown(
                f"<div style='background:{_bcol}18;border:1px solid {_bcol}66;border-left:5px solid {_bcol};"
                f"border-radius:10px;padding:12px 16px;margin-bottom:10px;'>"
                f"<div style='font-size:0.72rem;font-weight:800;color:{_bcol};letter-spacing:0.05em;'>⚠️ {_blbl} · {peak_risk_rep.zone_id} {peak_risk_rep.zone_name}</div>"
                f"<div style='font-size:0.95rem;font-weight:700;color:#F8FAFC;margin-top:2px;'>{_verb} and guide crowd out. {_ex_txt}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div style='background:#10B98118;border:1px solid #10B98155;border-left:5px solid #10B981;"
                "border-radius:10px;padding:10px 16px;margin-bottom:10px;'>"
                "<span style='font-size:0.9rem;font-weight:700;color:#10B981;'>✅ All zones look safe right now</span>"
                "<span style='font-size:0.86rem;color:#CBD5E1;'> — Crowd is moving smoothly. No urgent action needed.</span>"
                "</div>",
                unsafe_allow_html=True,
            )

        # Clean KPI Grid (plain English labels)
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(
            kpi_card("Safety Score", f"{scope_safety:.0f}/100", f"{scope_s_lbl}", scope_s_col),
            unsafe_allow_html=True,
        )
        k2.markdown(
            kpi_card("People Present", f"{scope_count}", f"{scope_cap_pct:.0f}% full (cap {scope_cap})", "#00E5FF"),
            unsafe_allow_html=True,
        )
        k3.markdown(
            kpi_card("Entries / Exits", f"{scope_in} / {scope_out}", f"Inside change: {scope_in - scope_out:+d}", "#3B82F6"),
            unsafe_allow_html=True,
        )
        _crowd_word_pk = (
            "Very Packed" if peak_z_rep.density_ppm2 >= 3.5
            else ("Packed" if peak_z_rep.density_ppm2 >= 2.0 else ("Busy" if peak_z_rep.density_ppm2 >= 1.2 else "Open Space"))
        )
        k4.markdown(
            kpi_card(
                "Most Crowded",
                _crowd_word_pk,
                f"{peak_z_rep.zone_id} · {peak_z_rep.count} people",
                "#EF4444" if peak_z_rep.density_ppm2 >= 4.0 else ("#F97316" if peak_z_rep.density_ppm2 >= 2.0 else ("#FACC15" if peak_z_rep.density_ppm2 >= 1.0 else "#10B981")),
            ),
            unsafe_allow_html=True,
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(
            kpi_card(
                "Next 15 Min",
                f"{p15_s.predicted_crowd:.0f} people" if p15_s else "-",
                f"{p15_s.predicted_level} ({p15_s.confidence_pct:.0f}% sure)" if p15_s else "No forecast",
                p15_s.predicted_color if p15_s else "#94A3B8",
            ),
            unsafe_allow_html=True,
        )
        m2.markdown(
            kpi_card(
                "Important Alerts",
                f"{active_em_n}",
                f"Check: {', '.join(high_risk_zones) if high_risk_zones else 'None'}",
                "#EF4444" if active_em_n > 0 else "#10B981",
            ),
            unsafe_allow_html=True,
        )
        m3.markdown(
            kpi_card(
                "Zone to Watch",
                f"{peak_risk_rep.zone_id}",
                f"{peak_risk_rep.zone_name[:22]} · {peak_risk_rep.risk_level}",
                peak_risk_rep.risk_color,
            ),
            unsafe_allow_html=True,
        )
        m4.markdown(
            kpi_card(
                "Cameras / Exits",
                f"{max(0, cams_ready_s - off_cam_n)}/{max(1, cams_total_s)} OK" if cams_total_s > 0 else "Live Sim",
                f"Status: {evac_status}",
                evac_col if off_cam_n == 0 else "#EF4444",
            ),
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        # Tactical feed + Spatial Density Heatmap (cropped to single zone when filtered!)
        focus_zid = active_zones[0] if len(active_zones) == 1 else None
        col_feed, col_heat = st.columns([1.65, 1.0])
        with col_feed:
            if focus_zid and focus_zid in venue.zone_map() and focus_zid in filt_reports:
                cam_lbl = _sel_cam_filter if _sel_cam_filter != "ALL" else (
                    str(filt_locs.iloc[0]["location_id"]) if not filt_locs.empty else f"CAM-{focus_zid}"
                )
                feed_bgr = _crop_zone_feed(cur_res.annotated_bgr, venue.zone_map()[focus_zid], cam_lbl, filt_reports[focus_zid])
                feed_cap = f"{focus_zid} — {venue.zone_map()[focus_zid].name} • Status: {filt_reports[focus_zid].risk_level}"
            else:
                feed_bgr = cur_res.annotated_bgr
                feed_cap = f"Live Crowd View • Overall Status: {cur_res.summary['risk_level']} ({scope_risk:.0f}/100)"
            if feed_bgr.shape[1] > 720:
                _fh, _fw = feed_bgr.shape[:2]
                feed_disp = cv2.resize(feed_bgr, (720, int(round(_fh * 720.0 / _fw))), interpolation=cv2.INTER_AREA)
            else:
                feed_disp = feed_bgr
            st.image(cv2.cvtColor(feed_disp, cv2.COLOR_BGR2RGB), caption=feed_cap, width="stretch")

        with col_heat:
            st.plotly_chart(
                plot_spatial_heatmap(cur_res.density_grid, venue, focus_zone_id=focus_zid),
                width="stretch",
                key="cc_live_heatmap",
            )

        # Simple Live Zone Status Table (plain English, action-first!)
        st.markdown(f"#### 📊 Live Zone Status ({'All Zones' if full_venue else ', '.join(active_zones)})")
        simple_rows = []
        for r in sorted(filt_reports.values(), key=lambda x: -x.risk_score):
            c_word = (
                "Very Packed" if r.density_ppm2 >= 3.5
                else ("Packed" if r.density_ppm2 >= 2.0 else ("Busy" if r.density_ppm2 >= 1.2 else ("Light" if r.density_ppm2 >= 0.6 else "Open")))
            )
            rt_inf = _live_router.find_safest_exit_route(r.zone_id, cur_res.zone_reports, closed_zones=st.session_state["closed_zones"])
            action_str = (
                f"Guide to {rt_inf['target_exit_name']} ({rt_inf['walk_time_label']})"
                if r.risk_score >= 60 and rt_inf.get("target_exit")
                else "Keep monitoring"
            )
            trend_word = "Rising" if r.trend_per_min > 3.0 else ("Falling" if r.trend_per_min < -3.0 else "Steady")
            simple_rows.append(
                {
                    "Zone": f"{r.zone_id} — {r.zone_name}",
                    "Status": r.risk_level,
                    "People": r.count,
                    "Crowding": c_word,
                    "Best Action / Exit": action_str,
                    "Trend": trend_word,
                }
            )
        st.dataframe(pd.DataFrame(simple_rows), width="stretch", hide_index=True)

        # Full technical charts & telemetry neatly tucked away for specialists
        with st.expander("🔬 Technical Charts & Detailed Metrics", expanded=False):
            c_bar, c_tl = st.columns([1.0, 1.35])
            with c_bar:
                st.plotly_chart(plot_zone_risk_bars(filt_reports), width="stretch", key="cc_live_risk_bars")
            with c_tl:
                tl_df, x_col, x_lbl, tl_title = _build_filtered_timeline_df(active_zones, _sel_time_filter, full_venue)
                st.plotly_chart(
                    plot_live_timeline(
                        tl_df,
                        title=tl_title,
                        x_col=x_col,
                        x_label=x_lbl,
                        risk_label="Risk Score" if full_venue else f"{','.join(active_zones)} Risk",
                        count_label="Total Crowd" if full_venue else f"{','.join(active_zones)} Crowd",
                    ),
                    width="stretch",
                    key="cc_live_timeline",
                )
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
                for r in sorted(filt_reports.values(), key=lambda x: -x.risk_score)
            ]
            st.dataframe(pd.DataFrame(zone_rows), width="stretch", hide_index=True)

            filt_hotspots = [h for h in (cur_res.hotspots or []) if str(h.get("zone_id", "")) in active_zones]
            if filt_hotspots:
                st.markdown("**Active Congestion Hotspots**")
                hs_rows = [
                    {
                        "Hotspot": f"HS#{i}",
                        "Zone": f"{h['zone_id']} — {h['zone_name']}",
                        "Severity": h["severity"],
                        "Peak Heat (0–1)": h["peak_heat"],
                        "Est. People in Zone": h["est_people"],
                        "Location (norm)": f"({h['x_norm']:.2f}, {h['y_norm']:.2f})",
                    }
                    for i, h in enumerate(filt_hotspots, start=1)
                ]
                st.dataframe(pd.DataFrame(hs_rows), width="stretch", hide_index=True)

    _render_live_command_panel()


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
    st.markdown("### 📊 Hourly, Daily & Weekly Crowd-Count Analytics (Peak Risk Hours)")
    st.caption(
        "Historical entry/exit trends and peak crowd hours from SQLite (`crossing_events`) so coordinators can anticipate recurring crowd risk windows."
    )
    hourly_df = db.get_hourly_crossing_stats(days_back=2)
    daily_df = db.get_daily_crossing_stats(days_back=7)
    weekly_df = db.get_weekly_crossing_stats()
    at_hr, at_day, at_wk = st.tabs(["Hourly (24h)", "Daily (7 Days)", "Weekly"])
    with at_hr:
        ac1, ac2 = st.columns([1.25, 1.0])
        ac1.plotly_chart(
            plot_inout_analytics(hourly_df, "hour_label", "Hourly Entries vs. Exits & Net Crowd", show_curve=True),
            width="stretch",
            key="pred_hr_inout",
        )
        ac2.plotly_chart(plot_peak_hours_bars(hourly_df), width="stretch", key="pred_hr_peak")
    with at_day:
        st.plotly_chart(
            plot_inout_analytics(daily_df, "date", "Daily Entries vs. Exits (Last 7 Days)", show_curve=False),
            width="stretch",
            key="pred_day_inout",
        )
    with at_wk:
        st.plotly_chart(
            plot_inout_analytics(weekly_df, "week", "Weekly Entries vs. Exits Trend", show_curve=False),
            width="stretch",
            key="pred_wk_inout",
        )
    if not hourly_df.empty and "entries" in hourly_df.columns:
        _ent = hourly_df["entries"].astype(float)
        _mu = float(_ent.mean())
        _sd = float(_ent.std()) if len(_ent) > 1 else 0.0
        _anoms = hourly_df[_ent > (_mu + 1.8 * max(1.0, _sd))]
        if not _anoms.empty:
            _pk_lbls = ", ".join(str(x) for x in _anoms["hour_label"].head(4).tolist())
            st.warning(
                f"⚡ **Peak Risk Spike Detected:** Elevated entry volume above baseline (`>{_mu + 1.8 * max(1.0, _sd):.0f}` entries/hr) at **{_pk_lbls}**."
            )
        st.download_button(
            "⬇️ Export Hourly Crowd Analytics (CSV)",
            data=hourly_df.to_csv(index=False).encode("utf-8"),
            file_name="crowdpulse_hourly_risk_analytics.csv",
            mime="text/csv",
            key="pred_dl_hourly_csv",
        )

    st.markdown("---")
    with st.expander("🔬 Detailed Zone Forecast (Next 30s–300s & Risk Factors)", expanded=False):
        zone_ids = sorted(last_res.zone_reports.keys())
        default_hot = max(last_res.zone_reports.values(), key=lambda r: r.risk_score).zone_id
        sel_zid = st.selectbox(
            "Select Zone",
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

        f_rows = [
            {
                "Time Ahead": f"+{f.horizon_sec}s",
                "Expected People": f.predicted_count,
                "Expected Risk": f.predicted_risk,
                "Range": f"{f.lower_risk:.0f} – {f.upper_risk:.0f}",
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
    with st.expander("🤖 ML Prediction Model Training & Accuracy (Advanced)", expanded=False):
        st.caption(
            "Trains **RandomForestRegressor** and **GradientBoostingRegressor** on a chronological 75/25 split "
            "(uses real SQLite crossing history when ≥48 hourly buckets exist, otherwise labeled **SIMULATED** backfill)."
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
    st.subheader("Safe & Fast Exit Routing")
    st.caption(
        "Finds the **best exit routes** combining **safety** (avoiding packed or panicked areas) **and shortest walking time** across all open exits."
    )
    router = SmartCrowdRouter(venue)

    # Live Emergency Exit Status Strip
    exit_statuses = router.get_exit_statuses(last_res.zone_reports, closed_zones=st.session_state["closed_zones"])
    if exit_statuses:
        st.markdown("**Open Exit Status**")
        ex_cols = st.columns(len(exit_statuses))
        for ec, es in zip(ex_cols, exit_statuses):
            ec.markdown(
                kpi_card(
                    f"EXIT {es['exit_id']}",
                    es["status"],
                    f"{es['exit_name']} · {es['crowding_label']} ({es['occupancy_pct']:.0f}%)",
                    es["color"],
                ),
                unsafe_allow_html=True,
            )
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    rc1, rc2 = st.columns([1.05, 1.5])
    with rc1:
        origin_z = st.selectbox(
            "Where are people right now? (Start Zone)",
            [z.zone_id for z in venue.zones],
            index=min(1, len(venue.zones) - 1),
            format_func=lambda z: f"{z} — {venue.zone_map()[z].name}",
        )
        route_balance_pct = st.slider(
            "Route Balance: Shorter ↔ Safer",
            min_value=20,
            max_value=90,
            value=62,
            step=5,
            help="Higher % prioritizes safer, less-crowded detours. Lower % prefers shorter distance.",
        )
        safety_wt = route_balance_pct / 100.0
        closed_selection = st.multiselect(
            "Mark Any Blocked / Closed Zones or Exits",
            [z.zone_id for z in venue.zones],
            default=[z for z in st.session_state["closed_zones"] if z in venue.zone_map()],
            format_func=lambda z: f"{z} — {venue.zone_map()[z].name}",
        )
        new_closed = set(closed_selection)
        if new_closed != st.session_state["closed_zones"]:
            st.session_state["closed_zones"] = new_closed
            st.rerun()

        alt_routes = router.find_alternative_routes(
            origin_z,
            last_res.zone_reports,
            closed_zones=st.session_state["closed_zones"],
            k=3,
            safety_weight=safety_wt,
        )
        best_path = alt_routes[0]["path"] if alt_routes else [origin_z]
        backup_path = alt_routes[1]["path"] if len(alt_routes) >= 2 else None

        if alt_routes:
            for idx_r, ar in enumerate(alt_routes):
                ac = "#00E5FF" if idx_r == 0 else ar.get("badge_color", "#F59E0B")
                st.markdown(
                    f"""
                    <div class="cp-panel" style="margin-bottom:8px; border-left:4px solid {ac};">
                      <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span style="font-size:0.70rem;text-transform:uppercase;color:{ac};font-weight:800;">{ar['rank_label']}</span>
                        <span style="font-size:0.68rem;font-weight:700;color:{ar['badge_color']};">{ar['plain_status']}</span>
                      </div>
                      <div style="font-size:1.0rem;font-weight:800;color:#F8FAFC;margin-top:3px;">{' → '.join(ar['path'])}</div>
                      <div style="font-size:0.80rem;color:#CBD5E1;margin-top:2px;">{' → '.join(ar['path_names'])}</div>
                      <div style="font-size:0.78rem;color:#E2E8F0;margin-top:5px;">
                        Exit: <strong>{ar['target_exit_name']}</strong> &bull;
                        Walk: <strong>{ar['walk_time_label']}</strong> ({ar['distance_m']:.0f}m) &bull;
                        Safety: <strong style="color:{ar['badge_color']};">{ar['safety_score']:.0f}%</strong>
                      </div>
                      <div style="font-size:0.74rem;color:#94A3B8;margin-top:3px;">{ar['why_chosen']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.error("No open exit can be reached from this zone. Reopen at least one exit above.")

    with rc2:
        st.plotly_chart(
            plot_venue_routing_graph(
                venue,
                last_res.zone_reports,
                highlight_path=best_path,
                closed_zones=st.session_state["closed_zones"],
                backup_path=backup_path,
            ),
            width="stretch",
        )

    st.markdown("### All Zones — Quick Exit Plan")
    evac_plan = router.zone_evacuation_plan(
        last_res.zone_reports,
        closed_zones=st.session_state["closed_zones"],
        safety_weight=safety_wt,
    )
    evac_cols = ["Zone", "Status", "People", "Crowding", "Best Exit", "Best Path", "Walk Time", "Route Safety", "Backup Exit", "Backup Path"]
    evac_df = pd.DataFrame(evac_plan)
    st.dataframe(evac_df[[c for c in evac_cols if c in evac_df.columns]], width="stretch", hide_index=True)

    st.markdown("### What Coordinators Should Do Now")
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
                <span style="font-size:0.76rem;color:#00E5FF;font-family:'JetBrains Mono',monospace;">Path: {rec['route']}</span>
              </div>
              <div style="font-size:0.88rem;color:#E2E8F0;">{rec['action']}</div>
              <div style="font-size:0.78rem;color:#10B981;margin-top:4px;">{rec['impact']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# =========================== TAB 7: ROUTING SIMULATIONS ===========================
with tab_sim:
    st.subheader("Routing Simulations & Evacuation Stress-Testing")
    st.caption("Stress-test crowd surges, blocked gates, and panic events — then compare side-by-side against your routing and mitigation strategy.")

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

    if st.button("🚀 Run Side-by-Side Routing Simulation", type="primary"):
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
        st.info("Click **Run Side-by-Side Routing Simulation** above to evaluate congestion mitigation strategies.")

    st.markdown("---")
    st.markdown("### 🏟️ Large-Scale Venue Routing Simulation (100 – 10,000 People — SIMULATED)")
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

    if st.button("▶ Run Large-Scale Routing Simulation (100–10,000)", type="primary", key="ms_run_btn"):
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
    st.subheader("Past Event Reports & Crowd History")
    st.caption("Review previous sessions, peak crowds, and important alerts — download CSV reports anytime.")
    sessions_df = db.list_sessions(limit=30)
    if sessions_df.empty:
        st.info("No recorded sessions yet.")
    else:
        _hk1, _hk2, _hk3, _hk4 = st.columns(4)
        _hk1.markdown(kpi_card("Saved Sessions", f"{len(sessions_df)}", "Recorded logs", "#00E5FF"), unsafe_allow_html=True)
        _hk2.markdown(kpi_card("Highest Crowd", f"{int(sessions_df['peak_count'].max())}", "Peak people seen", "#3B82F6"), unsafe_allow_html=True)
        _hk3.markdown(kpi_card("Highest Risk", f"{float(sessions_df['peak_risk'].max()):.0f}/100", "Worst moment", "#F97316"), unsafe_allow_html=True)
        _hk4.markdown(kpi_card("Alerts Logged", f"{int(sessions_df['alert_count'].sum())}", "Across sessions", "#EF4444"), unsafe_allow_html=True)
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        _sess_show = sessions_df[["name", "source_type", "peak_count", "peak_risk", "alert_count", "started_at"]].rename(
            columns={
                "name": "Session / Event",
                "source_type": "Source",
                "peak_count": "Peak People",
                "peak_risk": "Peak Risk (0-100)",
                "alert_count": "Alerts",
                "started_at": "Started (UTC)",
            }
        )
        st.dataframe(_sess_show, width="stretch", hide_index=True)

        _s_ids = sessions_df["session_id"].tolist()
        _rich = sessions_df.index[sessions_df["snapshots"] >= 5].tolist()
        _default_sidx = int(_rich[0]) if _rich else 0
        chosen_sid = st.selectbox(
            "Choose a Session to View Details",
            _s_ids,
            index=_default_sidx,
            format_func=lambda s: f"{sessions_df.loc[sessions_df['session_id'] == s, 'name'].iloc[0]} ({s})",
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
                "⬇️ Download Session Report (CSV)",
                data=z_df.to_csv(index=False).encode("utf-8"),
                file_name=f"crowdpulse_{chosen_sid}_zones.csv",
                mime="text/csv",
            )
        if not a_df.empty:
            st.markdown("#### Important Alerts in This Session")
            _a_show = a_df[["ts_iso", "zone_id", "severity", "message", "recommendation"]].rename(
                columns={"ts_iso": "Time", "zone_id": "Zone", "severity": "Level", "message": "What Happened", "recommendation": "Action"}
            )
            st.dataframe(_a_show, width="stretch", hide_index=True)

    sims_df = db.get_simulation_runs(limit=15)
    if not sims_df.empty:
        with st.expander("🧪 Saved Routing Simulation Runs", expanded=False):
            st.dataframe(sims_df[["run_id", "ts_iso", "name", "venue_id", "peak_risk", "peak_density", "time_to_critical_sec", "avg_evac_sec"]], width="stretch", hide_index=True)

    st.markdown("---")
    with st.expander("🧠 AI Model Benchmarks & Dataset Training Reports (Technical)", expanded=False):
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
                f"Trained on public Kaggle datasets: **`{yrep.get('dataset_slug', '')}`** (YOLOv8n crowd/head detector) "
                f"and **`{mrep.get('dataset_slug', '')}`** (CCTV crowd-count calibrator)."
            )
            kc1, kc2, kc3, kc4 = st.columns(4)
            kc1.markdown(kpi_card("YOLOv8n Crowd mAP@50", f"{y_ft.get('map50', 0):.3f}", f"vs {y_base.get('map50', 0):.3f} COCO baseline", "#00E5FF"), unsafe_allow_html=True)
            kc2.markdown(kpi_card("YOLO Val Count MAE", f"{y_ft.get('count_mae', 0):.2f}", f"vs {y_base.get('count_mae', 0):.2f} baseline ({yrep.get('split', {}).get('val_images', 0)} imgs)", "#10B981"), unsafe_allow_html=True)
            kc3.markdown(kpi_card(f"Mall Test MAE ({best_m_label})", f"{m_best_t.get('mae', 0):.2f}", f"vs {m_raw_t.get('mae', 0):.2f} raw YOLOv8n", "#3B82F6"), unsafe_allow_html=True)
            kc4.markdown(kpi_card("Mall Test R² Score", f"{m_best_t.get('r2', 0):.3f}", f"MAPE: {m_best_t.get('mape_pct', 0):.1f}% held-out", "#8B5CF6"), unsafe_allow_html=True)

            kp1, kp2 = st.columns(2)
            with kp1:
                st.plotly_chart(plot_kaggle_model_comparison(mrep), width="stretch")
            with kp2:
                st.plotly_chart(plot_kaggle_calibration_curve(mrep.get("test_curve", []), best_label=best_m_label), width="stretch")

            y_raw_p = Path(yrep.get("comparison_image", ""))
            m_raw_p = Path(mrep.get("sample_image", ""))
            y_img = y_raw_p if y_raw_p.exists() else (OUTPUTS_DIR / y_raw_p.name if y_raw_p.name else Path(""))
            m_img = m_raw_p if m_raw_p.exists() else (OUTPUTS_DIR / m_raw_p.name if m_raw_p.name else Path(""))
            if y_img.is_file() or m_img.is_file():
                ic1, ic2 = st.columns(2)
                if y_img.is_file():
                    ic1.image(str(y_img), caption="Kaggle Transport Dataset: COCO vs Fine-Tuned YOLOv8n", width="stretch")
                if m_img.is_file():
                    ic2.image(str(m_img), caption="Kaggle Mall Dataset: Calibration Result", width="stretch")
        else:
            st.info("No Kaggle training report found yet.")

        if EXTERNAL_REPORT_PATH.exists():
            st.markdown("---")
            st.markdown("**External Dataset Benchmarks (ShanghaiTech, PNNL ParkingLOT & PETS2009)**")
            erep = json.loads(EXTERNAL_REPORT_PATH.read_text(encoding="utf-8"))
            st_b = erep["shanghaitech_yolo_part_b"]
            st_cal = erep["shanghaitech_count_calibrator"]
            ek1, ek2, ek3, ek4 = st.columns(4)
            ek1.markdown(kpi_card("COCO Baseline MAE", f"{st_b['baseline_coco']['mae']:.1f}", f"R² {st_b['baseline_coco']['r2']:.2f} (Part B)", "#EF4444"), unsafe_allow_html=True)
            ek2.markdown(kpi_card("Kaggle Head MAE", f"{st_b['kaggle_head_yolov8n']['mae']:.1f}", f"R² {st_b['kaggle_head_yolov8n']['r2']:.2f} (Part B)", "#F59E0B"), unsafe_allow_html=True)
            ek3.markdown(kpi_card("ShanghaiTech FT MAE", f"{st_b['shanghaitech_finetuned_yolov8n']['mae']:.1f}", f"R² {st_b['shanghaitech_finetuned_yolov8n']['r2']:.2f} (3.7× better)", "#10B981"), unsafe_allow_html=True)
            ek4.markdown(kpi_card("RF Calibrator MAE", f"{st_cal['models']['random_forest']['part_b_cctv']['mae']:.1f}", f"R² {st_cal['models']['random_forest']['part_b_cctv']['r2']:.2f} (Part B)", "#00E5FF"), unsafe_allow_html=True)
            ec1, ec2 = st.columns(2)
            st_img = OUTPUTS_DIR / "shanghaitech_eval_predictions.jpg"
            pl_img = OUTPUTS_DIR / "parkinglot_bytetrack_demo.jpg"
            if st_img.is_file():
                ec1.image(str(st_img), caption="ShanghaiTech Part B: GT vs COCO vs Fine-Tuned YOLOv8n", width="stretch")
            if pl_img.is_file():
                ec2.image(str(pl_img), caption="PNNL ParkingLOT 1: YOLOv8n + ByteTrack", width="stretch")

        _drive_rep_p = OUTPUTS_DIR / "drive_training_report.json"
        if _drive_rep_p.exists():
            st.markdown("---")
            st.markdown("**Google Drive Crowd Dataset Training (7 Real Videos)**")
            _drep = json.loads(_drive_rep_p.read_text(encoding="utf-8"))
            _dk1, _dk2, _dk3, _dk4 = st.columns(4)
            _dk1.markdown(kpi_card("Videos Used", "7 MP4s", f"{_drep['split']['train_frames']} train / {_drep['split']['val_frames']} val", "#00E5FF"), unsafe_allow_html=True)
            _dk2.markdown(kpi_card("Base FT Val MAE", f"{_drep.get('uncapped_eval', {}).get('base_mae', 317.4):.1f}", "ShanghaiTech FT (active)", "#10B981"), unsafe_allow_html=True)
            _dk3.markdown(kpi_card("Drive FT Val MAE", f"{_drep.get('uncapped_eval', {}).get('drive_ft_mae', 365.2):.1f}", "10-epoch transfer run", "#F59E0B"), unsafe_allow_html=True)
            _dk4.markdown(kpi_card("Live Feed Clip", "16.0s H.264", "3.7 MB looping CCTV", "#3B82F6"), unsafe_allow_html=True)
            _dcomp = OUTPUTS_DIR / "drive_training_comparison.jpg"
            if _dcomp.exists():
                st.image(str(_dcomp), caption="Held-Out Google Drive Validation Frames: Baseline vs Fine-Tuned", width="stretch")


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
            c_min_sev = fc6.selectbox(
                "Which Alerts to Send",
                ["WARNING", "CRITICAL", "WATCH", "ALL"],
                index=0,
                format_func=lambda s: {
                    "WARNING": "Important Only (Warning & Urgent)",
                    "CRITICAL": "Urgent Emergencies Only",
                    "WATCH": "Medium & Above (incl. Watch)",
                    "ALL": "All Updates",
                }[s],
            )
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
        st.markdown("#### ⚡ Send Simple Test Alert")
        st.caption("Preview & send a short alert (with Best Exit & Backup Exit) to only the selected zone's coordinators.")
        t_zone = st.selectbox("Target Zone", zone_ids_all, format_func=lambda zid: f"{zid} — {venue.zone_map()[zid].name}", key="coord_test_zone")
        t_trans = st.selectbox(
            "Situation",
            [
                ("SAFE", "WARNING", "SURGE", 68.0, 2.75),
                ("WARNING", "CRITICAL", "BOTTLENECK", 89.0, 4.35),
                ("SAFE", "WATCH", "NORMAL", 44.0, 1.65),
                ("CRITICAL", "SAFE", "NORMAL", 21.0, 0.72),
            ],
            format_func=lambda x: {
                ("SAFE", "WARNING", "SURGE", 68.0, 2.75): "High Crowd (Important Alert)",
                ("WARNING", "CRITICAL", "BOTTLENECK", 89.0, 4.35): "Urgent Overcrowding (Critical)",
                ("SAFE", "WATCH", "NORMAL", 44.0, 1.65): "Getting Busy (Watch — muted by default)",
                ("CRITICAL", "SAFE", "NORMAL", 21.0, 0.72): "Zone Clear Again (All Clear)",
            }[x],
        )
        _preview_router = SmartCrowdRouter(venue)
        _preview_exits = _preview_router.format_simple_exit_brief(
            t_zone, last_res.zone_reports, closed_zones=st.session_state["closed_zones"]
        )
        st.code(_preview_exits, language=None)
        t_force = st.checkbox("Send to all zone devices (override Important Only)", value=False)
        btn_sig_col, btn_clr_col = st.columns(2)
        if btn_sig_col.button("📣 Send Alert Signal", type="primary", width="stretch"):
            prev_s, new_s, btag, r_val, d_val = t_trans
            z_name = venue.zone_map()[t_zone].name
            _act_txt = (
                "Stop new entries and guide people out immediately."
                if new_s == "CRITICAL"
                else ("Slow down entries and guide crowd toward the Best Exit." if new_s == "WARNING" else "Zone is safe. Resume normal flow.")
            )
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
                action_text=_act_txt,
                force_all=t_force,
                exit_brief="" if new_s == "SAFE" else _preview_exits,
            )
            if sent:
                st.success(f"Sent simple alert + exit guide to **{len(sent)}** coordinator(s) in **{t_zone}**!")
                st.rerun()
            else:
                st.warning(f"No coordinators in {t_zone} receive `{new_s}` alerts (Important Only mode keeps minor alerts quiet).")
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
            with st.expander(f"{zid} — {z_label}  ({len(grp)} coordinator device{'s' if len(grp) != 1 else ''})", expanded=True):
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


# =========================== TAB 2: AUTOMATIC IN/OUT PEOPLE COUNTER ===========================
# =========================== TAB 4: SAFETY, OBJECTS & AI ASSISTANT ===========================
with tab_safety:
    render_safety_hub_tab(
        db=db,
        venue=venue,
        last_res=last_res,
        pred_report=pred_report,
        data_mode=current_data_mode,
        closed_zones=st.session_state["closed_zones"],
    )


# =========================== TAB 2: CITIZEN'S EYE ===========================
with tab_mobile:
    render_mobile_field_tab(
        db=db,
        coord_mgr=pipeline.coordinators or CoordinatorManager(db=db),
        venue=venue,
        analyzer=mobile_analyzer,
        session_id=st.session_state["session_id"],
        live_zone_reports=last_res.zone_reports,
        closed_zones=st.session_state["closed_zones"],
        standalone_citizen=False,
    )


# =========================== TAB: EVENTS & ACCESS ===========================
with tab_events:
    render_event_manager_tab(
        db=db,
        auth=auth_mgr,
        coord_mgr=pipeline.coordinators or CoordinatorManager(db=db),
        current_user=current_coord_user,
    )
