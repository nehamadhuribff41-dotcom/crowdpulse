"""Automated tests for CrowdPulse core AI, analytics, risk, routing, DB, and simulation engines."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import FRAME_HEIGHT, FRAME_WIDTH, get_los_info, get_risk_level
from config.venues import get_venue_presets, make_custom_grid_venue
from core.alerts import AlertManager, build_incident_report_html
from core.database import CrowdDatabase
from core.density import DensityAnalyzer
from core.detector import TrackedPerson
from core.movement import MovementAnalyzer
from core.risk_engine import RiskEngine
from core.routing import SmartCrowdRouter
from core.simulation import CrowdSimulator, SimulationParams, run_whatif_comparison
from core.video_pipeline import CrowdPulsePipeline


def test_los_and_risk_bands() -> None:
    assert get_los_info(0.2)[0] == "A"
    assert get_los_info(1.2)[0] == "C"
    assert get_los_info(4.5)[0] == "F"
    assert get_risk_level(12)[0] == "SAFE"
    assert get_risk_level(45)[0] == "WATCH"
    assert get_risk_level(70)[0] == "WARNING"
    assert get_risk_level(92)[0] == "CRITICAL"


def test_venue_presets_and_custom_grid() -> None:
    presets = get_venue_presets()
    assert {"festival_plaza", "railway_hub", "stadium_bowl"}.issubset(presets.keys())
    custom = make_custom_grid_venue("Test Arena", rows=2, cols=3)
    assert len(custom.zones) == 6
    assert len(custom.corridors) > 0


def test_density_movement_risk_routing_end_to_end(tmp_path: Path) -> None:
    db = CrowdDatabase(db_path=tmp_path / "test.db")
    db.create_session("s1", "Test Session", "test", "festival_plaza")
    venue = get_venue_presets()["festival_plaza"]
    sim = CrowdSimulator(venue=venue, params=SimulationParams(scenario="festival_surge", n_agents=130, seed=5))
    pipe = CrowdPulsePipeline(venue=venue, detector_mode="blob_overhead", db=db)

    res = None
    for _ in range(8):
        frame, agents = sim.step(dt=0.22)
        res = pipe.process_frame(frame, session_id="s1", elapsed_sec=sim.time_sec, ground_truth_agents=agents)

    assert res is not None
    assert res.annotated_bgr.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert res.summary["total_count"] == 130
    assert len(res.zone_reports) == 6
    for rep in res.zone_reports.values():
        assert 0.0 <= rep.risk_score <= 100.0
        assert len(rep.forecasts) == 4

    router = SmartCrowdRouter(venue)
    route = router.find_safest_exit_route("Z2", res.zone_reports, closed_zones={"Z3"})
    assert "Z3" not in route["path"]
    assert len(route["path"]) >= 1

    html = build_incident_report_html("s1", venue.name, res.summary, res.zone_reports, res.recommendations, [])
    assert "CrowdPulse Incident" in html

    sessions = db.list_sessions()
    assert len(sessions) == 1
    assert not db.get_session_zone_metrics("s1").empty


def test_overhead_blob_detector_on_synthetic_frame() -> None:
    venue = get_venue_presets()["railway_hub"]
    sim = CrowdSimulator(venue=venue, params=SimulationParams(scenario="railway_rush", n_agents=80, seed=9))
    pipe = CrowdPulsePipeline(venue=venue, detector_mode="blob_overhead")
    frame, _ = sim.step(dt=0.2)
    res = pipe.process_frame(frame, session_id="blob_test", elapsed_sec=0.2)
    assert res.backend_used == "blob_overhead"
    assert res.summary["total_count"] >= 20


def test_whatif_simulation_comparison() -> None:
    venue = get_venue_presets()["festival_plaza"]
    base = SimulationParams(scenario="festival_surge", n_agents=140, surge_multiplier=1.2, closed_exit_ids=("Z3",), seed=19)
    mit = SimulationParams(scenario="festival_surge", n_agents=140, surge_multiplier=0.95, diversion_pct=0.5, open_emergency_exit=True, seed=19)
    comp = run_whatif_comparison(venue, base, mit, steps=30, dt=0.25)
    assert "baseline" in comp and "mitigation" in comp
    assert len(comp["baseline"]["peak_risks"]) == 30
    assert comp["evac_time_saved"] > 0


def test_alert_hysteresis_and_deduplication(tmp_path: Path) -> None:
    db = CrowdDatabase(db_path=tmp_path / "alerts.db")
    db.create_session("sa", "Alert Test", "test", "festival_plaza")
    mgr = AlertManager(db=db, warning_threshold=60, critical_threshold=80, cooldown_sec=10.0)
    venue = get_venue_presets()["festival_plaza"]
    risk_eng = RiskEngine()
    dens = DensityAnalyzer()
    mov = MovementAnalyzer()

    # Build a synthetic dense crowd in Z2
    people = [
        TrackedPerson(
            track_id=i,
            bbox=(420, 100, 440, 130),
            confidence=0.95,
            foot_xy=(440.0 + (i % 7) * 8, 90.0 + (i // 7) * 8),
            center_xy=(440.0, 100.0),
            vx=0.5,
            vy=0.2,
            speed_mps=0.15,
            heading_rad=0.2,
        )
        for i in range(48)
    ]
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    buckets, zd = dens.assign_zones(people, venue, FRAME_WIDTH, FRAME_HEIGHT)
    zm = mov.analyze_zones(frame, buckets, zd, {z.zone_id: (z.x1, z.y1, z.x2, z.y2) for z in venue.zones}, 1.0)
    rep = {zid: risk_eng.assess_zone(zd[zid], zm[zid], 1.0) for zid in zd}

    ev1 = mgr.evaluate("sa", rep, {"Z2": "Divert"}, elapsed_sec=1.0)
    ev2 = mgr.evaluate("sa", rep, {"Z2": "Divert"}, elapsed_sec=2.0)  # within cooldown
    assert len(ev1) >= 1
    assert len(ev2) == 0


def test_database_historical_seed(tmp_path: Path) -> None:
    db = CrowdDatabase(db_path=tmp_path / "seed.db")
    db.seed_historical_data_if_empty()
    sessions = db.list_sessions()
    assert len(sessions) == 2
    assert not db.get_alerts().empty


def test_coordinator_device_registry_and_condition_change_dispatch(tmp_path: Path) -> None:
    from core.coordinators import CoordinatorManager
    from core.risk_engine import ZoneRiskReport

    db = CrowdDatabase(db_path=tmp_path / "coord.db")
    db.seed_coordinators_if_empty()
    assert len(db.list_coordinators()) >= 12
    # Each zone starts with 3 seeded devices (within 2-8 range)
    assert len(db.list_coordinators(zone_id="Z2")) == 3

    mgr = CoordinatorManager(db=db, cooldown_sec=1.0)
    # Add a 4th coordinator device to Z2
    new_dev = mgr.register_device(
        name="Test Marshal",
        role="Gate Marshal",
        zone_id="Z2",
        device_label="Test Phone Z2",
        channel="in_app_pager",
        min_severity="WARNING",
    )
    assert len(db.list_coordinators(zone_id="Z2")) == 4
    ping = mgr.ping_device(new_dev["coordinator_id"])
    assert ping["ok"] is True
    assert ping["status"] == "CONNECTED"

    def _make_rep(zid: str, name: str, risk: float, level: str, btag: str = "NORMAL") -> ZoneRiskReport:
        return ZoneRiskReport(
            zone_id=zid,
            zone_name=name,
            risk_score=risk,
            risk_level=level,
            risk_color="#10B981",
            density_ppm2=risk / 22.0,
            count=int(risk / 2),
            los_grade="E" if risk >= 60 else "B",
            los_label="Dense" if risk >= 60 else "Free",
            crowd_pressure=1.5,
            mean_speed_mps=0.9,
            direction_entropy=0.4,
            counter_flow_score=0.2,
            stagnation_score=0.3,
            net_inflow_rate=0.5,
            anomaly_score=0.2,
            behavior_tag=btag,
            trend_per_min=5.0,
            eta_critical_sec=60,
        )

    # First tick sets baseline (no spam)
    evs0 = mgr.evaluate_transitions(
        "s1",
        {"Z1": _make_rep("Z1", "Gate", 20, "SAFE"), "Z2": _make_rep("Z2", "Stage", 22, "SAFE")},
        {"Z1": "Normal", "Z2": "Normal"},
        elapsed_sec=0.0,
    )
    assert len(evs0) == 0

    # Condition change ONLY in Z2: SAFE -> WARNING
    evs1 = mgr.evaluate_transitions(
        "s1",
        {"Z1": _make_rep("Z1", "Gate", 20, "SAFE"), "Z2": _make_rep("Z2", "Stage", 68, "WARNING", "SURGE")},
        {"Z1": "Normal", "Z2": "Divert via Z3"},
        elapsed_sec=2.0,
    )
    # Only Z2 coordinators receive the alert signal (4 devices, Z1 untouched)
    assert len(evs1) == 4
    assert all(e.zone_id == "Z2" for e in evs1)
    assert all(e.signal_pattern == "DOUBLE_VIBRATE" for e in evs1)

    # Same state -> no duplicate dispatch
    evs_dup = mgr.evaluate_transitions(
        "s1",
        {"Z1": _make_rep("Z1", "Gate", 20, "SAFE"), "Z2": _make_rep("Z2", "Stage", 69, "WARNING", "SURGE")},
        {"Z1": "Normal", "Z2": "Divert via Z3"},
        elapsed_sec=3.0,
    )
    assert len(evs_dup) == 0

    # Escalation Z2: WARNING -> CRITICAL
    evs2 = mgr.evaluate_transitions(
        "s1",
        {"Z1": _make_rep("Z1", "Gate", 20, "SAFE"), "Z2": _make_rep("Z2", "Stage", 88, "CRITICAL", "BOTTLENECK")},
        {"Z1": "Normal", "Z2": "HALT & Divert via Z3"},
        elapsed_sec=4.0,
    )
    assert len(evs2) == 4
    assert all(e.signal_pattern == "SIREN_PULSE" for e in evs2)

    # Acknowledge one dispatch and verify persisted state
    db.acknowledge_dispatch(evs2[0].dispatch_id)
    dispatches = db.get_device_dispatches(zone_id="Z2")
    assert int(dispatches[dispatches["dispatch_id"] == evs2[0].dispatch_id]["acknowledged"].iloc[0]) == 1

    # Multi-step recovery: CRITICAL -> WATCH -> SAFE (within cooldown!) MUST still fire ALL_CLEAR
    _ = mgr.evaluate_transitions(
        "s1",
        {"Z1": _make_rep("Z1", "Gate", 20, "SAFE"), "Z2": _make_rep("Z2", "Stage", 45, "WATCH", "NORMAL")},
        {"Z1": "Normal", "Z2": "Monitor"},
        elapsed_sec=4.2,
    )
    evs_clear = mgr.evaluate_transitions(
        "s1",
        {"Z1": _make_rep("Z1", "Gate", 20, "SAFE"), "Z2": _make_rep("Z2", "Stage", 18, "SAFE", "NORMAL")},
        {"Z1": "Normal", "Z2": "Resume normal flow"},
        elapsed_sec=4.5,
    )
    assert len(evs_clear) == 4
    assert all(e.signal_pattern == "ALL_CLEAR" for e in evs_clear)
    assert "ALL CLEAR" in evs_clear[0].message

    # Manual Send Zone Clear broadcast
    evs_manual = mgr.send_all_clear("s1", "Z2", "Stage", risk_score=19.0, density_ppm2=0.65, prev_state="WARNING")
    assert len(evs_manual) == 4
    assert all(e.signal_pattern == "ALL_CLEAR" for e in evs_manual)

    # Clean up disabled/deleted coordinator
    mgr.db.delete_coordinator(new_dev["coordinator_id"])
    assert len(db.list_coordinators(zone_id="Z2")) == 3


def test_bidirectional_people_counter_zero_duplicates(tmp_path: Path) -> None:
    from core.people_counter import BidirectionalPeopleCounter, classify_density_level

    db = CrowdDatabase(db_path=tmp_path / "cnt.db")
    db.seed_locations_and_traffic_if_empty()
    db.seed_coordinators_if_empty()
    from core.coordinators import CoordinatorManager

    cmgr = CoordinatorManager(db=db)
    db.upsert_location(
        {
            "location_id": "LOC-TEST",
            "name": "Test Gate",
            "zone_id": "Z2",
            "max_capacity": 4,
            "line_orientation": "horizontal",
            "line_pos": 0.50,
            "invert_direction": 0,
            "baseline_occupancy": 0,
        }
    )

    counter = BidirectionalPeopleCounter(
        location_id="LOC-TEST",
        location_name="Test Gate",
        max_capacity=4,
        zone_id="Z2",
        line_orientation="horizontal",
        line_pos=0.50,
        invert_direction=False,
        deadband_px=12.0,
        db=db,
        coordinator_mgr=cmgr,
    )

    # Track #10 walks top -> deadband -> bottom (IN), then jitters in deadband -> MUST count ONCE
    assert counter.update_tracks([(10, (100, 100, 140, 200), 0.9)], 960, 540, "s1", 0.0) == []
    assert counter.update_tracks([(10, (100, 165, 140, 268), 0.9)], 960, 540, "s1", 0.2) == []  # deadband
    ev_in = counter.update_tracks([(10, (100, 220, 140, 320), 0.9)], 960, 540, "s1", 0.4)
    assert len(ev_in) == 1 and ev_in[0].direction == "IN"
    # Same track crosses back briefly and tries to re-enter -> IN still counted only once!
    assert counter.update_tracks([(10, (100, 220, 140, 320), 0.9)], 960, 540, "s1", 0.6) == []
    ev_out = counter.update_tracks([(10, (100, 100, 140, 200), 0.9)], 960, 540, "s1", 0.8)
    assert len(ev_out) == 1 and ev_out[0].direction == "OUT"
    assert counter.total_in == 1 and counter.total_out == 1
    assert counter.current_crowd == 0

    # Tracks #11, #12, #13, #14 enter -> Current Crowd = 4 / 4 (100% CRITICAL)
    for idx in (11, 12, 13, 14):
        counter.update_tracks([(idx, (100, 100, 140, 200), 0.9)], 960, 540, "s1", 1.0)
        counter.update_tracks([(idx, (100, 220, 140, 330), 0.9)], 960, 540, "s1", 1.2)
    assert counter.current_crowd == 4
    assert classify_density_level(100.0)[0] == "CRITICAL"
    assert classify_density_level(75.0)[0] == "HIGH"
    assert classify_density_level(50.0)[0] == "MEDIUM"
    assert classify_density_level(20.0)[0] == "LOW"

    # Trigger capacity alert check
    alert_msg = counter._check_capacity_alert("s1", 100.0, "CRITICAL")
    assert alert_msg is not None and "CRITICAL" in alert_msg
    assert not db.get_capacity_alerts().empty

    # Verify hourly/daily/weekly analytics queries succeed
    assert len(db.get_hourly_crossing_stats(days_back=2)) == 24
    assert not db.get_daily_crossing_stats(days_back=7).empty
    assert not db.get_weekly_crossing_stats().empty


def test_face_engine_privacy_and_consent_gate(tmp_path: Path) -> None:
    from core.face_engine import FaceRecognitionEngine

    db = CrowdDatabase(db_path=tmp_path / "faces.db")
    eng = FaceRecognitionEngine(db=db)
    assert eng.models_ready is True

    # Must reject enrollment without explicit consent
    dummy = np.zeros((320, 320, 3), dtype=np.uint8)
    rej = eng.enroll_face_from_image(dummy, "No Consent Person", consent_confirmed=False)
    assert rej["ok"] is False
    assert "consent" in rej["error"].lower()

    # Blank frame should detect 0 faces safely
    faces = eng.process_frame(dummy, "s1", "LOC-G1", 0.0, recognition_enabled=False, log_to_db=False)
    assert faces == []
    assert eng.unique_faces_count == 0


def test_safety_heatmap_and_hotspot_detection() -> None:
    from core.density import DensityAnalyzer, draw_hotspot_markers
    from core.detector import TrackedPerson

    venue = get_venue_presets()["festival_plaza"]
    da = DensityAnalyzer()
    # Pack 16 people densely inside Z2 region so a hotspot clearly forms
    people = [
        TrackedPerson(
            track_id=i,
            bbox=(420 + (i % 4) * 12, 80 + (i // 4) * 14, 434 + (i % 4) * 12, 108 + (i // 4) * 14),
            confidence=0.9,
            foot_xy=(427.0 + (i % 4) * 12, 108.0 + (i // 4) * 14),
            center_xy=(427.0 + (i % 4) * 12, 94.0 + (i // 4) * 14),
        )
        for i in range(16)
    ]
    grid = da.compute_heatmap_grid(people, 960, 540)
    buckets, _ = da.assign_zones(people, venue, 960, 540)
    hotspots = da.detect_hotspots(grid, buckets, venue, 960, 540, threshold=0.35)
    assert len(hotspots) >= 1
    assert hotspots[0]["zone_id"] == "Z2"

    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    safety_out = da.render_heatmap_overlay(frame, grid, style="safety")
    turbo_out = da.render_heatmap_overlay(frame, grid, style="turbo")
    assert safety_out.shape == frame.shape and turbo_out.shape == frame.shape
    marked = draw_hotspot_markers(safety_out, hotspots)
    assert marked.shape == frame.shape


def test_predictive_crowd_analytics_horizons(tmp_path: Path) -> None:
    from core.predictive_analytics import PredictiveCrowdAnalytics
    from core.risk_engine import ZoneRiskReport
    from core.ui_helpers import plot_predictive_horizons

    db = CrowdDatabase(db_path=tmp_path / "pred.db")
    db.seed_locations_and_traffic_if_empty()
    engine = PredictiveCrowdAnalytics(db=db)

    def _rep(zid: str, name: str, cnt: int, dens: float, risk: float) -> ZoneRiskReport:
        return ZoneRiskReport(
            zone_id=zid, zone_name=name, risk_score=risk, risk_level="WARNING" if risk >= 60 else "SAFE",
            risk_color="#F97316" if risk >= 60 else "#10B981", density_ppm2=dens, count=cnt,
            los_grade="E" if dens >= 2 else "B", los_label="Dense", crowd_pressure=2.0,
            mean_speed_mps=0.6, direction_entropy=0.4, counter_flow_score=0.2, stagnation_score=0.3,
            net_inflow_rate=0.5, anomaly_score=0.3, behavior_tag="SURGE", trend_per_min=3.0,
            eta_critical_sec=120, components={}, forecasts=[],
        )

    zone_reports = {"Z1": _rep("Z1", "Gate", 35, 1.8, 52.0), "Z2": _rep("Z2", "Stage", 55, 2.7, 74.0)}
    timeline = [
        {"elapsed_sec": i * 2.0, "total_count": 70 + i * 3, "peak_density": 1.9 + i * 0.08}
        for i in range(10)
    ]
    report = engine.forecast(zone_reports, timeline, max_capacity=120, data_mode="LIVE_DATA")
    assert [h.horizon_min for h in report.horizons] == [5, 15, 30, 60]
    assert report.historical_samples > 0
    assert len(report.peak_hours) >= 1
    assert all(40.0 <= h.confidence_pct <= 95.0 for h in report.horizons)
    assert report.data_mode == "LIVE_DATA"
    fig = plot_predictive_horizons(report)
    assert len(fig.data) == 3


def test_smart_emergency_detector_and_incidents_db(tmp_path: Path) -> None:
    from core.emergency_detector import SmartEmergencyDetector
    from core.risk_engine import ZoneRiskReport

    db = CrowdDatabase(db_path=tmp_path / "em.db")
    venue = get_venue_presets()["festival_plaza"]
    det = SmartEmergencyDetector(db=db)

    def _r(zid: str, name: str, cnt: int, dens: float, risk: float, tag: str, los: str) -> ZoneRiskReport:
        return ZoneRiskReport(
            zone_id=zid, zone_name=name, risk_score=risk, risk_level="CRITICAL" if risk >= 80 else "SAFE",
            risk_color="#EF4444" if risk >= 80 else "#10B981", density_ppm2=dens, count=cnt,
            los_grade=los, los_label=los, crowd_pressure=3.8 if dens >= 2.8 else 0.5,
            mean_speed_mps=2.5 if tag == "PANIC" else 0.8, direction_entropy=0.8 if tag == "PANIC" else 0.2,
            counter_flow_score=0.7 if tag == "COUNTER-FLOW" else 0.1, stagnation_score=0.7 if dens >= 2.8 else 0.1,
            net_inflow_rate=1.2, anomaly_score=0.82 if tag != "NORMAL" else 0.1, behavior_tag=tag,
            trend_per_min=5.0, eta_critical_sec=0 if risk >= 80 else None, components={}, forecasts=[],
        )

    # Seed baseline low density
    det.evaluate("s_em", venue, {"Z2": _r("Z2", "Stage Front", 12, 0.8, 22, "NORMAL", "B")}, {"Z2": "Normal"}, elapsed_sec=0.0)
    # Trigger surge + stampede + unusual movement + congestion + blocked exit
    det.evaluate("s_em", venue, {"Z2": _r("Z2", "Stage Front", 16, 1.0, 26, "NORMAL", "B")}, {"Z2": "Normal"}, elapsed_sec=1.0)
    incs = det.evaluate(
        "s_em",
        venue,
        {
            "Z2": _r("Z2", "Stage Front", 60, 3.6, 92, "PANIC", "F"),
            "Z3": _r("Z3", "East VIP Exit", 30, 2.2, 68, "NORMAL", "E"),
        },
        {"Z2": "HALT inflow", "Z3": "Open alternate"},
        routes_by_zone={"Z2": "Z2 -> Z5 -> Z6", "Z3": "Z3 -> Z6"},
        closed_zones={"Z3"},
        elapsed_sec=2.0,
        data_mode="LIVE_DATA",
    )
    types = {i.incident_type for i in incs}
    assert "SUDDEN_DENSITY_SURGE" in types
    assert "STAMPEDE_RISK" in types
    assert "BLOCKED_OR_OVERCROWDED_EXIT" in types
    assert "UNUSUAL_MOVEMENT" in types
    assert "DANGEROUS_CONGESTION_ZONE" in types

    df = db.get_emergency_incidents()
    assert len(df) >= 5
    first_id = int(df.iloc[0]["incident_id"])
    db.update_incident_status(first_id, "RESOLVED")
    df2 = db.get_emergency_incidents(status="RESOLVED")
    assert len(df2) == 1


def test_evacuation_assistant_and_pdf_reports(tmp_path: Path) -> None:
    from core.predictive_analytics import PredictiveCrowdAnalytics
    from core.report_generator import generate_incident_pdf, generate_session_pdf
    from core.risk_engine import ZoneRiskReport
    from core.routing import SmartCrowdRouter

    venue = get_venue_presets()["festival_plaza"]
    router = SmartCrowdRouter(venue)

    reps = {
        z.zone_id: ZoneRiskReport(
            zone_id=z.zone_id, zone_name=z.name, risk_score=85.0 if z.zone_id == "Z2" else 22.0,
            risk_level="CRITICAL" if z.zone_id == "Z2" else "SAFE",
            risk_color="#EF4444" if z.zone_id == "Z2" else "#10B981",
            density_ppm2=3.4 if z.zone_id == "Z2" else 0.7,
            count=40 if z.zone_id == "Z2" else 10,
            los_grade="E" if z.zone_id == "Z2" else "B", los_label="Dense",
            crowd_pressure=2.5, mean_speed_mps=0.6, direction_entropy=0.3,
            counter_flow_score=0.2, stagnation_score=0.5, net_inflow_rate=0.4,
            anomaly_score=0.5, behavior_tag="SURGE" if z.zone_id == "Z2" else "NORMAL",
            trend_per_min=2.0, eta_critical_sec=0 if z.zone_id == "Z2" else None,
            components={}, forecasts=[],
        )
        for z in venue.zones
    }
    exits = router.get_exit_statuses(reps, closed_zones={"Z3"})
    assert any(e["exit_id"] == "Z3" and e["status"] == "BLOCKED" for e in exits)
    alt = router.find_alternative_routes("Z2", reps, closed_zones={"Z3"}, k=3)
    assert len(alt) >= 1 and all(r["target_exit"] != "Z3" for r in alt)
    plan = router.zone_evacuation_plan(reps, closed_zones={"Z3"})
    assert len(plan) == len(venue.zones)

    # PDF generation verification (single incident + executive session)
    inc_pdf = generate_incident_pdf(
        {
            "incident_id": 1, "incident_type": "STAMPEDE_RISK", "zone_id": "Z2", "zone_name": "Stage Front",
            "severity": "CRITICAL", "density_before": 1.1, "density_during": 3.6,
            "count_before": 18, "count_during": 60, "risk_score": 92.0,
            "recommended_response": "HALT inflow immediately.", "evacuation_route": "Z2 -> Z5 -> Z6",
            "status": "ACTIVE", "data_mode": "DEMO_MODE", "detected_at": "2026-12-22T12:00:00Z",
        },
        venue_name=venue.name,
    )
    assert inc_pdf.startswith(b"%PDF-") and len(inc_pdf) > 1000

    pred = PredictiveCrowdAnalytics(db=None).forecast(reps, [], max_capacity=200, data_mode="DEMO_MODE")
    exec_pdf = generate_session_pdf(
        session_name="test_sess", venue_name=venue.name,
        summary={"total_count": 90, "peak_density": 3.4, "overall_risk": 72.0, "risk_level": "WARNING", "active_anomalies": 1},
        zone_reports=reps, recommendations=[{"priority": "P1", "title": "Decompress", "route": "Z2 -> Z5", "action": "Divert", "impact": "-1.2 p/m2"}],
        alerts=[], incidents=[], pred_report=pred, data_mode="DEMO_MODE",
    )
    assert exec_pdf.startswith(b"%PDF-") and len(exec_pdf) > 1500


def test_identity_crypto_and_rbac_auth(tmp_path: Path, monkeypatch) -> None:
    from cryptography.fernet import Fernet
    from core.identity_auth import (
        authenticate_role,
        configure_role_password,
        is_auth_configured,
        permissions_for,
    )
    from core.identity_crypto import decrypt_embedding, encrypt_embedding

    key = Fernet.generate_key().decode("utf-8")
    monkeypatch.setenv("CROWDPULSE_BIOMETRIC_KEY", key)

    vec = np.linspace(-0.5, 0.5, 128, dtype=np.float32)
    token = encrypt_embedding(vec)
    assert isinstance(token, str) and token.startswith("gAAAAA")
    assert "0.5" not in token  # ciphertext, never plaintext floats
    rec = decrypt_embedding(token)
    assert rec.shape == (1, 128)
    assert np.allclose(rec.flatten(), vec, atol=1e-5)

    db = CrowdDatabase(db_path=tmp_path / "rbac.db")
    cfg0 = is_auth_configured(db)
    assert cfg0["ADMIN"] is False and cfg0["OPERATOR"] is False
    ok, _ = configure_role_password(db, "ADMIN", "AdminPass!99")
    assert ok is True
    ok2, _ = configure_role_password(db, "OPERATOR", "OperPass!99")
    assert ok2 is True
    assert authenticate_role(db, "ADMIN", "AdminPass!99") is True
    assert authenticate_role(db, "ADMIN", "wrong") is False
    assert authenticate_role(db, "OPERATOR", "OperPass!99") is True
    assert permissions_for("VIEWER")["view_contact_pii"] is False
    assert permissions_for("OPERATOR")["view_profiles"] is True
    assert permissions_for("OPERATOR")["manage_identities"] is False
    assert permissions_for("ADMIN")["revoke_consent"] is True


def test_identity_management_end_to_end(tmp_path: Path, monkeypatch) -> None:
    import cv2
    from cryptography.fernet import Fernet
    from config.settings import DEMO_FACES_DIR
    from core.identity_manager import IdentityManager
    from core.ui_helpers import plot_recognition_daily_stats, plot_recognition_top_participants

    monkeypatch.setenv("CROWDPULSE_BIOMETRIC_KEY", Fernet.generate_key().decode("utf-8"))
    db = CrowdDatabase(db_path=tmp_path / "identity.db")
    db.seed_locations_and_traffic_if_empty()

    mgr = IdentityManager(db=db, auto_download_models=False)
    assert mgr.models_ready is True, "YuNet/SFace models must be present locally for full recognition test"

    # 1. Seed 15 fictional synthetic individuals & verify encrypted templates in SQLite
    seeded = mgr.seed_fictional_identities_if_empty()
    assert seeded == 15
    assert mgr.gallery_size == 15
    assert len(db.list_persons(only_active=True)) == 15
    profiles_df = db.list_active_face_profiles()
    assert len(profiles_df) == 15
    assert all(str(t).startswith("gAAAAA") for t in profiles_df["embedding_enc"])

    # 2. Registered person recognition (CP-ID-001 -> green match)
    p1_img = cv2.imread(str(DEMO_FACES_DIR / "CP-ID-001.jpg"))
    res_p1 = mgr.recognize_frame(p1_img, camera_id="CAM-TEST-1", log_to_db=True)
    assert res_p1.total_faces == 1
    assert res_p1.registered_count == 1
    assert res_p1.unknown_count == 0
    assert res_p1.matches[0].person_id == "CP-ID-001"
    assert res_p1.matches[0].is_registered is True

    # 3. Duplicate visitor prevention (same person again today -> is_new_visitor False, visits unchanged)
    visits_before = int(db.get_person_full_profile("CP-ID-001")["total_visits"])
    res_p1_dup = mgr.recognize_frame(p1_img, camera_id="CAM-TEST-1", log_to_db=True)
    visits_after = int(db.get_person_full_profile("CP-ID-001")["total_visits"])
    assert res_p1_dup.matches[0].is_new_visitor is False
    assert visits_after == visits_before

    # 4. Unknown person detection (unknown_test.jpg -> Unknown, yellow)
    unk_img = cv2.imread(str(DEMO_FACES_DIR / "unknown_test.jpg"))
    res_unk = mgr.recognize_frame(unk_img, camera_id="CAM-TEST-1", log_to_db=True)
    assert res_unk.total_faces == 1
    assert res_unk.unknown_count == 1
    assert res_unk.matches[0].is_registered is False
    assert res_unk.matches[0].full_name == "Unknown"

    # 5. Multiple faces in one frame (group_test_frame.jpg -> 4 faces: 3 registered + 1 unknown)
    grp_img = cv2.imread(str(DEMO_FACES_DIR / "group_test_frame.jpg"))
    res_grp = mgr.recognize_frame(grp_img, camera_id="CAM-TEST-GRP", log_to_db=True, record_entry_exit=True, gate_direction="IN", gate_id="LOC-G1")
    assert res_grp.total_faces == 4
    assert res_grp.registered_count == 3
    assert res_grp.unknown_count == 1
    matched_ids = {m.person_id for m in res_grp.matches if m.is_registered}
    assert matched_ids == {"CP-ID-001", "CP-ID-003", "CP-ID-005"}

    # 6. New person registration using unknown_test.jpg + explicit consent gate
    rej = mgr.register_person("CP-ID-099", "No Consent", unk_img, consent_confirmed=False)
    assert rej["ok"] is False
    reg = mgr.register_person(
        "CP-ID-099",
        "Test Enrollee",
        unk_img,
        category="Visitor",
        age=30,
        contact_info="enrollee@demo.invalid",
        consent_confirmed=True,
        recorded_by="ADMIN",
        is_demo=1,
        save_photo_path=tmp_path / "CP-ID-099.jpg",
    )
    assert reg["ok"] is True
    assert mgr.gallery_size == 16

    # 7. Individual profile retrieval by ID/Name and Face Image
    assert not db.search_persons("Test Enrollee").empty
    face_q = mgr.search_by_face_image(unk_img, top_k=3)
    assert face_q["ok"] is True and face_q["matches"][0]["person_id"] == "CP-ID-099"
    assert face_q["matches"][0]["matched"] is True
    full_prof = db.get_person_full_profile("CP-ID-001")
    assert full_prof is not None and not full_prof["entry_exit_history"].empty
    assert not full_prof["recognition_history"].empty

    # 8. Recognition history storage, analytics & Plotly charts
    logs_df = db.get_recognition_logs(status="ALL", limit=50)
    assert not logs_df.empty
    analytics = db.get_recognition_analytics()
    assert analytics["registered_total"] == 16
    assert analytics["total_recognized"] > 0 and analytics["unknown_detections"] > 0
    assert len(plot_recognition_top_participants(analytics["top_participants"]).data) == 1
    assert len(plot_recognition_daily_stats(analytics["daily_stats"]).data) == 2

    # 9. Consent withdrawal & biometric deletion -> face must no longer match!
    mgr.revoke_consent_and_delete("CP-ID-099", recorded_by="ADMIN", delete_person=True)
    assert mgr.gallery_size == 15
    res_after_del = mgr.recognize_frame(unk_img, camera_id="CAM-TEST-DEL", log_to_db=False)
    assert res_after_del.unknown_count == 1
    assert res_after_del.registered_count == 0
    with db._connect() as conn:
        c_row = conn.execute(
            "SELECT consent_status FROM consent_records WHERE person_id = 'CP-ID-099' ORDER BY consent_id DESC LIMIT 1"
        ).fetchone()
        assert c_row is not None and c_row["consent_status"] == "WITHDRAWN"
        fp_cnt = conn.execute("SELECT COUNT(*) FROM face_profiles WHERE person_id = 'CP-ID-099'").fetchone()[0]
        assert fp_cnt == 0


def test_identity_efficiency_scenes_and_benchmark(tmp_path: Path, monkeypatch) -> None:
    import json
    import cv2
    from cryptography.fernet import Fernet
    from config.settings import DEMO_FACES_DIR, IDENTITY_BENCHMARK_PATH, VENUE_SCENARIOS_CSV
    from core.identity_manager import IdentityManager, resize_for_inference
    from core.identity_ui import _esc
    from core.ui_helpers import plot_identity_robustness_bars

    # HTML escaping prevents markup injection
    assert "<script>" not in _esc("<script>alert(1)</script>")

    # Oversized upload downscaling preserves aspect ratio
    big = np.zeros((1600, 2400, 3), dtype=np.uint8)
    small = resize_for_inference(big, max_side=1280)
    assert max(small.shape[:2]) == 1280
    assert small.shape[1] == 1280 and small.shape[0] == 853

    monkeypatch.setenv("CROWDPULSE_BIOMETRIC_KEY", Fernet.generate_key().decode("utf-8"))
    db = CrowdDatabase(db_path=tmp_path / "eff.db")
    mgr = IdentityManager(db=db, auto_download_models=False)
    seeded = mgr.seed_fictional_identities_if_empty()
    assert seeded == 15

    # Seed consistency: Inside Now matches intended 9 INSIDE people & Unique Visitors populated (15 reg + 12 unk)
    analytics = db.get_recognition_analytics()
    assert analytics["currently_inside"] == 9
    assert analytics["unique_visitors"] == 27
    cams = db.get_recognition_cameras()
    assert "CAM-ID-01" in cams and "CAM-ID-02" in cams

    # Vectorized BLAS matching matches OpenCV SFace cosine score exactly
    probe = cv2.imread(str(DEMO_FACES_DIR / "CP-ID-001.jpg"))
    emb, _, _ = mgr.extract_embedding(probe)
    entry, vec_sim = mgr.match_embedding(emb)
    assert entry is not None and entry["person_id"] == "CP-ID-001"
    cv_sim = float(mgr._recognizer.match(emb, entry["embedding"], cv2.FaceRecognizerSF_FR_COSINE))
    assert abs(vec_sim - round(cv_sim, 3)) <= 0.002

    # All 4 new multi-condition synthetic scenes separate registered vs unknown accurately
    expected_scenes = {
        "scene_mixed_5faces.jpg": (5, 4, 1),
        "scene_dim_corridor.jpg": (4, 3, 1),
        "scene_entry_gate_blur.jpg": (3, 2, 1),
        "scene_distant_small_faces.jpg": (4, 3, 1),
    }
    for fname, (tot, reg, unk) in expected_scenes.items():
        im = cv2.imread(str(DEMO_FACES_DIR / fname))
        assert im is not None
        res = mgr.recognize_frame(im, camera_id="CAM-BENCH", log_to_db=False, is_demo=1)
        assert res.total_faces == tot, f"{fname}: got {res.total_faces} expected {tot}"
        assert res.registered_count == reg, f"{fname}: got {res.registered_count} reg expected {reg}"
        assert res.unknown_count == unk, f"{fname}: got {res.unknown_count} unk expected {unk}"
        assert res.latency_ms > 0.0

    # Benchmark JSON, venue scenarios CSV, and robustness Plotly chart
    assert IDENTITY_BENCHMARK_PATH.exists()
    bm = json.loads(IDENTITY_BENCHMARK_PATH.read_text(encoding="utf-8"))
    assert bm["summary"]["rank1_accuracy_pct"] >= 95.0
    assert bm["matching_speed_benchmark"]["N=1000"]["speedup_x"] > 10.0
    fig = plot_identity_robustness_bars(bm["perturbations"])
    assert len(fig.data) == 2
    assert VENUE_SCENARIOS_CSV.exists()


def test_abandoned_object_detector_and_human_review(tmp_path: Path) -> None:
    from core.abandoned_object import run_abandoned_bag_simulation

    db = CrowdDatabase(db_path=tmp_path / "ab.db")
    results, alerts = run_abandoned_bag_simulation(
        db=db,
        camera_id="CAM-GATE-N",
        zone_id="Z1",
        dwell_threshold_sec=10.0,
        owner_radius_px=95.0,
        log_to_db=True,
    )
    assert len(results) == 18
    assert len(alerts) == 1
    alert = alerts[0]
    assert alert["status"] == "PENDING_REVIEW"
    assert "dangerous" not in alert["review_note"].lower()
    assert alert["object_category"] == "Backpack"

    # Security staff review transitions: VERIFIED -> RESOLVED / FALSE_POSITIVE
    aid = int(alert["alert_id"])
    db.update_abandoned_object_status(aid, "VERIFIED", review_note="Guard dispatched to check backpack")
    df_v = db.get_abandoned_object_alerts(status="VERIFIED")
    assert len(df_v) == 1
    db.update_abandoned_object_status(aid, "FALSE_POSITIVE", review_note="Owner returned immediately")
    assert len(db.get_abandoned_object_alerts(status="FALSE_POSITIVE")) == 1


def test_ml_crowd_prediction_60m_and_sklearn_validation(tmp_path: Path) -> None:
    from core.predictive_analytics import train_and_evaluate_crowd_models
    from core.ui_helpers import plot_ml_actual_vs_predicted

    db = CrowdDatabase(db_path=tmp_path / "ml.db")
    db.seed_locations_and_traffic_if_empty()
    res = train_and_evaluate_crowd_models(db=db, max_capacity=225, horizon_steps=1)
    assert res["best_model"] in {"RandomForestRegressor", "GradientBoostingRegressor"}
    assert "mae" in res["best_metrics"] and "rmse" in res["best_metrics"] and "r2" in res["best_metrics"]
    assert res["test_samples"] >= 20
    assert len(res["validation_curve"]) > 10
    assert not db.get_prediction_model_runs().empty
    fig = plot_ml_actual_vs_predicted(res["validation_curve"], res["best_model"])
    assert len(fig.data) == 2


def test_large_scale_digital_twin_100_to_10000() -> None:
    from core.simulation import simulate_large_scale_venue
    from core.ui_helpers import plot_macro_density_heatmap, plot_macro_evac_curve

    sim_small = simulate_large_scale_venue(crowd_size=100, scenario="normal")
    sim_large = simulate_large_scale_venue(crowd_size=10000, exits=6, corridor_width_m=5.0, scenario="emergency_evacuation", blocked_exits=1)
    assert sim_small["crowd_size"] == 100
    assert sim_large["crowd_size"] == 10000
    assert sim_large["data_mode"] == "SIMULATED"
    assert len(sim_large["strategies"]) == 4
    # Combined response must evacuate faster than baseline
    assert sim_large["strategies"][3]["Est. Evac Time (min)"] < sim_large["strategies"][0]["Est. Evac Time (min)"]
    assert sim_large["normal_heatmap"].shape == sim_large["emergency_heatmap"].shape
    assert len(plot_macro_evac_curve(sim_large).data) == 2
    assert len(plot_macro_density_heatmap(sim_large["emergency_heatmap"], "Test").data) == 1


def test_ai_emergency_assistant_camera_health_and_api(tmp_path: Path) -> None:
    import json
    from core.emergency_assistant import AIEmergencyAssistant, compute_safety_score
    from core.predictive_analytics import PredictiveCrowdAnalytics
    from core.risk_engine import ZoneRiskReport
    from core.routing import SmartCrowdRouter
    from core.service_api import build_status_payload, serialize_status_json

    # Safety score color bands: Green >=80, Yellow 60-79, Orange 35-59, Red <35
    assert compute_safety_score(10)[1:] == ("Safe", "#10B981")
    assert compute_safety_score(30)[1:] == ("Moderate", "#FACC15")
    assert compute_safety_score(55)[1:] == ("High Risk", "#F97316")
    assert compute_safety_score(85)[1:] == ("Critical", "#EF4444")

    db = CrowdDatabase(db_path=tmp_path / "hub.db")
    db.seed_locations_and_traffic_if_empty()
    eid = db.log_camera_health_event("LOC-G2", "OFFLINE", "Signal lost", location_id="LOC-G2", zone_id="Z2", data_mode="SIMULATED")
    assert len(db.get_camera_health_events(only_unresolved=True)) == 1
    db.acknowledge_camera_event(eid, resolved=True)
    assert db.get_camera_health_events(only_unresolved=True).empty

    venue = get_venue_presets()["festival_plaza"]
    reps = {
        z.zone_id: ZoneRiskReport(
            zone_id=z.zone_id, zone_name=z.name, risk_score=82.0 if z.zone_id == "Z2" else 20.0,
            risk_level="CRITICAL" if z.zone_id == "Z2" else "SAFE",
            risk_color="#EF4444" if z.zone_id == "Z2" else "#10B981",
            density_ppm2=3.6 if z.zone_id == "Z2" else 0.7, count=48 if z.zone_id == "Z2" else 12,
            los_grade="E" if z.zone_id == "Z2" else "B", los_label="Dense" if z.zone_id == "Z2" else "Free",
            crowd_pressure=2.8, mean_speed_mps=0.5, direction_entropy=0.4,
            counter_flow_score=0.2, stagnation_score=0.5, net_inflow_rate=0.5,
            anomaly_score=0.6, behavior_tag="SURGE" if z.zone_id == "Z2" else "NORMAL",
            trend_per_min=2.0, eta_critical_sec=0 if z.zone_id == "Z2" else None,
            components={}, forecasts=[],
        )
        for z in venue.zones
    }
    pred = PredictiveCrowdAnalytics(db=db).forecast(reps, [], max_capacity=225, data_mode="DEMO_MODE")
    router = SmartCrowdRouter(venue)
    exits = router.get_exit_statuses(reps)
    plan = router.zone_evacuation_plan(reps)
    asst = AIEmergencyAssistant()

    for q, must_contain in [
        ("Which zone has the highest crowd density?", "Z2"),
        ("How many people are currently inside?", "Current Occupancy"),
        ("Which exit has the lowest congestion?", "lowest congestion"),
        ("What are the predicted crowd conditions in 15 minutes?", "+15 min"),
        ("Are there any active emergency incidents?", "Unattended Object"),
        ("What evacuation strategy is recommended?", "Throttle inflow"),
    ]:
        rep = asst.answer(
            q, reps, pred_report=pred, exit_statuses=exits, evac_plan=plan,
            locations_df=db.list_locations(), overall_risk=82.0, data_mode="DEMO_MODE",
        )
        assert "SIMULATED / DEMO MODE" in rep.answer_markdown
        assert must_contain.lower() in rep.answer_markdown.lower(), f"Failed on query: {q} -> {rep.answer_markdown}"
        if "evacuation strategy" in q.lower():
            assert "****" not in rep.answer_markdown and "Exit **N/A**" not in rep.answer_markdown

    # Unified incident timeline & REST JSON API snapshot
    uni_df = db.get_unified_incident_records()
    assert not uni_df.empty
    payload = build_status_payload(db, data_mode="DEMO_MODE")
    assert payload["service"] == "CrowdPulse"
    assert json.loads(serialize_status_json(db))["occupancy"]["current_occupancy"] >= 0


def test_external_datasets_report_accuracy() -> None:
    import json
    from config.settings import EXTERNAL_REPORT_PATH

    assert EXTERNAL_REPORT_PATH.exists()
    rep = json.loads(EXTERNAL_REPORT_PATH.read_text(encoding="utf-8"))
    st_eval = rep["shanghaitech_yolo_part_b"]
    assert st_eval["shanghaitech_finetuned_yolov8n"]["mae"] < st_eval["kaggle_head_yolov8n"]["mae"]
    assert st_eval["kaggle_head_yolov8n"]["mae"] < st_eval["baseline_coco"]["mae"]
    assert st_eval["shanghaitech_finetuned_yolov8n"]["r2"] > 0.60
    assert "PNNL_Parking_LOT_1" in rep["video_benchmarks"]["parkinglot_bytetrack"]
    assert "PNNL_Parking_LOT_2" in rep["video_benchmarks"]["parkinglot_bytetrack"]
    assert len(rep["sources_status"]) == 7


def test_mobile_field_camera_and_blind_spot_reports(tmp_path: Path) -> None:
    import cv2
    from config.settings import SAMPLES_DIR
    from core.coordinators import CoordinatorManager
    from core.mobile_field import MobileCrowdAnalyzer, submit_blind_spot_report

    db = CrowdDatabase(db_path=tmp_path / "mobile.db")
    db.seed_coordinators_if_empty()
    cmgr = CoordinatorManager(db=db)

    # Register a mobile blind-spot camera
    db.upsert_mobile_camera(
        {
            "cam_id": "MOB-Z2-001",
            "label": "West Alley Behind Stage",
            "zone_id": "Z2",
            "area_description": "Blind spot outside fixed CCTV",
            "reporter_name": "Citizen Tester",
            "reporter_role": "CITIZEN",
            "est_area_m2": 20.0,
        }
    )
    cams = db.list_mobile_cameras(only_active=True)
    assert len(cams) == 1 and cams.iloc[0]["cam_id"] == "MOB-Z2-001"

    analyzer = MobileCrowdAnalyzer()
    sample_vid = SAMPLES_DIR / "real_concourse_cctv.mp4"
    cap = cv2.VideoCapture(str(sample_vid))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None

    img_res = analyzer.analyze_image(frame, est_area_m2=20.0, area_label="West Alley Behind Stage", risk_flag="BLOCKED_EXIT")
    assert img_res.people_count > 0
    assert img_res.annotated_bgr.shape[:2] == img_res.original_bgr.shape[:2]
    assert img_res.risk_score >= 75.0  # BLOCKED_EXIT raises risk floor
    assert 0.0 <= img_res.safety_score <= 100.0

    # Video clip sampling analysis
    vid_res = analyzer.analyze_video_file(sample_vid, est_area_m2=25.0, area_label="Concourse Mobile", max_samples=4)
    assert vid_res.frames_analyzed >= 2
    assert vid_res.peak_count >= vid_res.avg_count

    # Submit report -> must persist AND auto-dispatch coordinator alert for Z2
    sub = submit_blind_spot_report(
        db=db,
        coord_mgr=cmgr,
        analysis=img_res,
        cam_id="MOB-Z2-001",
        zone_id="Z2",
        zone_name="Stage Front",
        area_label="West Alley Behind Stage",
        reporter_name="Citizen Tester",
        reporter_role="CITIZEN",
        media_type="CAMERA_SNAPSHOT",
        risk_flag="BLOCKED_EXIT",
        note="Exit blocked by crowd spillover",
        save_thumb=False,
    )
    assert sub["report_id"] >= 1
    assert sub["alert_triggered"] is True
    assert sub["dispatches_sent"] >= 1
    reps = db.list_blind_spot_reports(zone_id="Z2")
    assert len(reps) == 1 and int(reps.iloc[0]["dispatch_sent"]) >= 1
    db.delete_blind_spot_report(sub["report_id"])
    db.delete_mobile_camera("MOB-Z2-001")
    assert db.list_mobile_cameras().empty



