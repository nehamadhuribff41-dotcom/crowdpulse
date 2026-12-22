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


