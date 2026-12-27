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
    assert any(e["exit_id"] == "Z3" and e["status"] == "CLOSED" for e in exits)
    alt = router.find_alternative_routes("Z2", reps, closed_zones={"Z3"}, k=3)
    assert len(alt) >= 1 and all(r["target_exit"] != "Z3" for r in alt)
    assert "BEST (SAFER & SHORTER)" in alt[0]["rank_label"]
    assert 0.0 <= alt[0]["safety_score"] <= 100.0 and alt[0]["walk_time_label"]
    brief = router.format_simple_exit_brief("Z2", reps, closed_zones={"Z3"})
    assert "Best Exit:" in brief and "Path:" in brief
    plan = router.zone_evacuation_plan(reps, closed_zones={"Z3"})
    assert len(plan) == len(venue.zones)
    assert "Best Exit" in plan[0] and "Walk Time" in plan[0]

    # Verify a dangerously crowded shortcut loses to a safer detour when balancing safety & distance
    reps_detour = dict(reps)
    reps_detour["Z5"] = ZoneRiskReport(
        zone_id="Z5", zone_name="Central Plaza", risk_score=94.0,
        risk_level="CRITICAL", risk_color="#EF4444", density_ppm2=4.2, count=65,
        los_grade="F", los_label="Critical", crowd_pressure=3.8, mean_speed_mps=0.3,
        direction_entropy=0.9, counter_flow_score=0.8, stagnation_score=0.8,
        net_inflow_rate=1.5, anomaly_score=0.9, behavior_tag="PANIC",
        trend_per_min=8.0, eta_critical_sec=0, components={}, forecasts=[],
    )
    detour_routes = router.find_alternative_routes("Z2", reps_detour, closed_zones=set(), k=3, safety_weight=0.75)
    assert len(detour_routes) >= 1
    assert "Z5" not in detour_routes[0]["path"]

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


def test_abandoned_removed_and_zone_history_window(tmp_path: Path) -> None:
    import sqlite3
    from datetime import datetime, timezone

    from core.service_api import build_status_payload
    from core.ui_helpers import plot_spatial_heatmap
    from config.venues import get_venue_presets

    db_file = tmp_path / "clean.db"
    # Pre-create legacy table to verify startup migration drops it automatically
    with sqlite3.connect(db_file) as conn:
        conn.execute("CREATE TABLE abandoned_object_alerts (alert_id INTEGER PRIMARY KEY)")
    db = CrowdDatabase(db_path=db_file)
    with sqlite3.connect(db_file) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert "abandoned_object_alerts" not in tables
    assert not hasattr(db, "get_abandoned_object_alerts")

    payload = build_status_payload(db, data_mode="DEMO_MODE")
    assert "pending_unattended_objects" not in payload["alerts"]

    # Insert sample zone metrics and verify time-window + zone filtering
    db.create_session("s_win", "Test", "sim", "festival_plaza", "sim", "sim_gt")
    now_iso = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(db_file) as conn:
        conn.execute(
            """INSERT INTO zone_metrics
               (session_id, ts_iso, elapsed_sec, zone_id, zone_name, count, density_ppm2,
                risk_score, risk_level, crowd_pressure, mean_speed_mps, direction_entropy,
                anomaly_score, behavior_tag)
               VALUES (?, ?, 1.0, 'Z1', 'Main Gate North', 20, 2.1, 64.0, 'WARNING', 3.0, 1.1, 0.5, 0.2, 'NORMAL'),
                      (?, ?, 1.0, 'Z4', 'West Bypass', 10, 0.9, 24.0, 'SAFE', 1.0, 1.3, 0.3, 0.1, 'NORMAL')""",
            ("s_win", now_iso, "s_win", now_iso),
        )
    df_z1 = db.get_zone_history_window(zone_ids=["Z1"], hours_back=1.0)
    assert len(df_z1) == 1 and df_z1.iloc[0]["zone_id"] == "Z1"
    df_all = db.get_zone_history_window(zone_ids=None, hours_back=1.0)
    assert len(df_all) == 2

    # Focus-zone cropped heatmap renders cleanly
    venue = get_venue_presets()["festival_plaza"]
    fig = plot_spatial_heatmap(np.zeros((100, 150), dtype=np.float32), venue, focus_zone_id="Z1")
    assert "Z1" in (fig.layout.title.text or "")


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
        ("Are there any active emergency incidents?", "Active Emergency Incidents"),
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


def test_calibrated_risk_levels_and_all_zones_active() -> None:
    from config.settings import (
        DEFAULT_CRITICAL_THRESHOLD,
        DEFAULT_WARNING_THRESHOLD,
        DEFAULT_WATCH_THRESHOLD,
        get_risk_level,
    )
    from core.density import ZoneDensity
    from core.movement import ZoneMovement
    from core.risk_engine import RiskEngine

    # Default thresholds match RISK_BANDS exactly
    assert (DEFAULT_WATCH_THRESHOLD, DEFAULT_WARNING_THRESHOLD, DEFAULT_CRITICAL_THRESHOLD) == (35.0, 60.0, 80.0)
    assert get_risk_level(30, watch_threshold=28, warning_threshold=55, critical_threshold=75)[0] == "WATCH"
    assert get_risk_level(56, watch_threshold=28, warning_threshold=55, critical_threshold=75)[0] == "WARNING"
    assert get_risk_level(76, watch_threshold=28, warning_threshold=55, critical_threshold=75)[0] == "CRITICAL"

    # Sparse zone (0.3 p/m2) with noisy counter-flow must stay SAFE and below denser zone (1.0 p/m2)
    eng = RiskEngine()
    sparse_d = ZoneDensity("Z5", "Central Plaza", 5, 4.0, 30.0, 0.30, 0.11, "A", "Free Flow", "#10B981", False, False)
    noisy_m = ZoneMovement("Z5", 1.2, 0.5, 45.0, 0.90, 3.2, 0.85, 0.0, 1.4, 1.8, 0.70, True, "COUNTER-FLOW")
    busy_d = ZoneDensity("Z3", "East VIP Exit", 14, 16.8, 24.0, 1.60, 0.40, "D", "Severely Restricted", "#F59E0B", True, False)
    calm_m = ZoneMovement("Z3", 0.8, 0.2, 90.0, 0.40, 1.2, 0.30, 0.25, 0.7, 0.5, 0.15, False, "NORMAL")
    rep_sparse = eng.assess_zone(sparse_d, noisy_m, timestamp=1.0)
    rep_busy = eng.assess_zone(busy_d, calm_m, timestamp=1.0)
    assert rep_sparse.risk_level == "SAFE"
    assert rep_sparse.risk_score < rep_busy.risk_score
    assert rep_busy.risk_level in {"WATCH", "WARNING"}

    # Physical crush floor escalates LOS F cleanly to CRITICAL
    crush_d = ZoneDensity("Z1", "Main Gate", 60, 75.0, 26.0, 4.10, 1.58, "F", "Critical Crush Risk", "#EF4444", False, True)
    rep_crush = eng.assess_zone(crush_d, calm_m, timestamp=1.0)
    assert rep_crush.risk_level == "CRITICAL"

    # All 6 zones stay actively populated across rotating waves (no Z2-only monopoly)
    venue = get_venue_presets()["festival_plaza"]
    for scen in ("festival_surge", "railway_rush"):
        sim = CrowdSimulator(venue=venue, params=SimulationParams(scenario=scen, n_agents=135, seed=7))
        zone_totals = {z.zone_id: 0 for z in venue.zones}
        focus_seen = set()
        for _ in range(90):
            _, agents = sim.step(dt=0.8)
            focus_seen.update(sim._active_focus_zones())
            for ag in agents:
                nx, ny = ag["x"] / FRAME_WIDTH, ag["y"] / FRAME_HEIGHT
                for z in venue.zones:
                    if z.contains_norm(nx, ny):
                        zone_totals[z.zone_id] += 1
                        break
        assert len(focus_seen) == 6, f"{scen}: expected all 6 zones to take turns as focus, got {focus_seen}"
        min_share = min(zone_totals.values()) / max(1, sum(zone_totals.values()))
        max_share = max(zone_totals.values()) / max(1, sum(zone_totals.values()))
        assert min_share > 0.08, f"{scen}: under-utilized zone detected: {zone_totals}"
        assert max_share < 0.30, f"{scen}: single-zone monopoly detected: {zone_totals}"


def test_citizens_eye_free_area_blur_enhance_and_onnx(tmp_path: Path) -> None:
    import cv2
    from config.settings import SAMPLES_DIR
    from core.mobile_field import (
        MobileCrowdAnalyzer,
        compute_full_frame_area_metrics,
        compute_safer_exits_for_zone,
        enhance_if_blurry,
        estimate_zone_from_gps,
    )

    # 1. Full-frame union free-area calculation (never shrinks to crowd border!)
    # One 100x100 box inside a 500x500 frame = 4.0% occupied, 96.0% free
    occ_pct, free_pct, _ = compute_full_frame_area_metrics([(50, 50, 150, 150)], 500, 500)
    assert 3.5 <= occ_pct <= 4.5 and 95.5 <= free_pct <= 96.5
    # Overlapping identical boxes MUST NOT double-count area
    occ2, free2, _ = compute_full_frame_area_metrics([(50, 50, 150, 150), (50, 50, 150, 150)], 500, 500)
    assert occ2 == occ_pct and free2 == free_pct

    # 2. Automatic blur & low-resolution enhancement upscales and sharpens
    sample_vid = SAMPLES_DIR / "real_concourse_cctv.mp4"
    cap = cv2.VideoCapture(str(sample_vid))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None
    small_blur = cv2.GaussianBlur(cv2.resize(frame, (480, 270)), (9, 9), 2.5)
    enh, was_enh, b_before, b_after, note = enhance_if_blurry(small_blur)
    assert was_enh is True
    assert enh.shape[1] > small_blur.shape[1]
    assert b_after > b_before
    assert "Auto-enhanced" in note

    # 3. GPS Event Geofence registration, match vs unregistered fallback
    db = CrowdDatabase(db_path=tmp_path / "ce.db")
    db.upsert_registered_event(
        {
            "event_id": "EVT-HYD-1",
            "event_name": "Hyderabad Tech Fest",
            "venue_id": "festival_plaza",
            "center_lat": 17.3850,
            "center_lon": 78.4867,
            "radius_m": 250.0,
        }
    )
    ev_in = db.match_event_by_gps(17.3855, 78.4869)
    assert ev_in is not None and ev_in["event_id"] == "EVT-HYD-1"
    venue = get_venue_presets()["festival_plaza"]
    zone = estimate_zone_from_gps(ev_in, venue, 17.3855, 78.4869)
    assert zone.zone_id in {z.zone_id for z in venue.zones}
    exits = compute_safer_exits_for_zone(venue, zone.zone_id, top_k=3)
    assert len(exits) >= 1 and all("direction" in ex and "exit_name" in ex for ex in exits)
    assert db.match_event_by_gps(17.4500, 78.5500) is None
    db.delete_registered_event("EVT-HYD-1")
    assert db.list_registered_events().empty

    # 4. Real ONNX detection + full-frame free-space risk + sequential video reading
    analyzer = MobileCrowdAnalyzer()
    res = analyzer.analyze_image(frame, est_area_m2=25.0, area_label="Citizen's Eye")
    assert "onnx" in res.detector_backend or "yolo" in res.detector_backend
    assert res.peak_count >= 15
    assert 0.0 <= res.occupied_area_pct <= 100.0
    assert abs((res.occupied_area_pct + res.free_area_pct) - 100.0) <= 0.2
    assert res.free_area_pct >= 50.0  # Open concourse hall must show large free space!
    assert 0.0 <= res.stampede_risk_pct <= 100.0
    assert res.plain_risk_label in {"Safe", "Moderate", "High Risk", "Danger"}

    # Video analysis must work sequentially & detect humans on real street CCTV too
    vres = analyzer.analyze_video_file(SAMPLES_DIR / "real_street_cctv.mp4", max_samples=6)
    assert vres.frames_analyzed >= 3 and vres.peak_count >= 8
    assert abs((vres.occupied_area_pct + vres.free_area_pct) - 100.0) <= 0.2


def test_coordinator_email_password_invites_and_event_venue_builder(tmp_path: Path) -> None:
    from core.auth import CoordinatorAuthManager, build_invite_link
    from core.event_manager import build_venue_from_event, generate_default_exits, generate_default_zones

    db = CrowdDatabase(db_path=tmp_path / "auth_ev.db")
    auth = CoordinatorAuthManager(db=db)

    # Confirm OTP system has been completely removed
    assert not hasattr(auth, "request_otp")
    assert not hasattr(auth, "verify_otp_and_login")

    # 1. Invalid email / short password rejected
    assert not auth.register_with_password("not-an-email", "secret123")["ok"]
    assert not auth.register_with_password("short@crowd.org", "123")["ok"]

    # 2. Email & Password OWNER signup, duplicate rejection, wrong password rejection, login & hash stripping
    ok = auth.register_with_password("lead@festival.org", "leadpass99", display_name="Neha Lead")
    assert ok["ok"] and ok["account"]["role"] == "OWNER"
    assert "password_hash" not in ok["account"] and "password_salt" not in ok["account"]
    assert not auth.register_with_password("lead@festival.org", "otherpass99")["ok"]
    assert not auth.login_with_password("lead@festival.org", "wrongpw")["ok"]
    login_ok = auth.login_with_password("lead@festival.org", "leadpass99")
    assert login_ok["ok"] and login_ok["account"]["display_name"] == "Neha Lead"
    assert "password_hash" not in login_ok["account"]
    # Case-insensitive & whitespace-trimmed lookup succeeds
    login_ci = auth.login_with_password("  LEAD@Festival.ORG  ", "leadpass99")
    assert login_ci["ok"] and login_ci["account"]["account_id"] == ok["account"]["account_id"]

    # 3. Create full event with zones, exits, ntfy topic & camera feeds
    zones = generate_default_zones(4, total_area_m2=160.0, num_exits=2)
    exits = generate_default_exits(2)
    db.upsert_registered_event(
        {
            "event_id": "EV-TEST1",
            "event_name": "Temple Maha Utsav",
            "event_type": "Temple / Religious",
            "location_label": "Tirupati East Plaza",
            "venue_id": "ev_EV-TEST1",
            "center_lat": 13.6288,
            "center_lon": 79.4192,
            "radius_m": 400.0,
            "num_zones": 4,
            "num_exits": 2,
            "num_coordinators": 6,
            "zones_json": zones,
            "exits_json": exits,
            "camera_feeds_json": [{"cam_id": "CAM-1", "zone_id": "Z1", "stream_url": "0"}],
            "ntfy_topic": "crowdpulse-temple-test",
            "owner_account_id": ok["account"]["account_id"],
        }
    )
    ev = db.get_registered_event("EV-TEST1")
    assert ev is not None and ev["ntfy_topic"] == "crowdpulse-temple-test"
    v = build_venue_from_event(ev)
    assert len(v.zones) == 4 and any(z.is_exit for z in v.zones) and len(v.corridors) >= 3

    # 4. Invite another coordinator by code / link using Email & Password
    inv = auth.create_invite("EV-TEST1", created_by="lead@festival.org", role="COORDINATOR", max_uses=1, valid_hours=24)
    assert inv["invite_code"].startswith("CP-")
    assert inv["invite_code"] in build_invite_link(inv["invite_code"])
    assert auth.validate_invite_code(inv["invite_code"])["ok"]

    j_ok = auth.register_with_password(
        "arjun@festival.org", "arjunpass99", display_name="Arjun", invite_code=inv["invite_code"]
    )
    assert j_ok["ok"] and j_ok["joined_event_id"] == "EV-TEST1"
    # max_uses=1 must now reject second use
    assert not auth.validate_invite_code(inv["invite_code"])["ok"]


def test_camera_angle_and_perspective_free_space() -> None:
    from core.mobile_field import compute_perspective_free_area, estimate_camera_angle

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    # Eye-level perspective: distant people small near top, close people tall near bottom
    eye_boxes = [
        (100, 180, 122, 230),
        (220, 185, 245, 242),
        (360, 210, 410, 330),
        (480, 220, 560, 430),
        (40, 230, 130, 460),
    ]
    ang_eye = estimate_camera_angle(blank, eye_boxes)
    assert ang_eye["angle_deg"] < 40.0
    assert ang_eye["view_type"] in {"Eye-Level", "Elevated"}

    # Overhead: uniform compact square-ish boxes across frame
    ovh_boxes = [
        (40, 40, 74, 76),
        (220, 90, 252, 124),
        (410, 200, 444, 236),
        (140, 330, 174, 365),
        (500, 400, 535, 434),
    ]
    ang_ovh = estimate_camera_angle(blank, ovh_boxes)
    assert ang_ovh["angle_deg"] >= 55.0
    assert ang_ovh["view_type"] in {"High-Angle", "Overhead"}

    walk_occ, walk_free, raw_occ, raw_free = compute_perspective_free_area(eye_boxes, 640, 480, ang_eye)
    assert abs((walk_occ + walk_free) - 100.0) <= 0.2
    assert abs((raw_occ + raw_free) - 100.0) <= 0.2


def test_ai_chat_simulation_video_player() -> None:
    from core.emergency_assistant import AIEmergencyAssistant, parse_simulation_request
    from core.sim_video import build_heatmap_player_html, generate_heatmap_simulation_video

    # 1. Natural language simulation request parser
    req1 = parse_simulation_request("Run a panic evacuation heatmap video with 200 people and Z3 blocked", available_zones={"Z1", "Z2", "Z3", "Z4", "Z5", "Z6"})
    assert req1 is not None
    assert req1["scenario"] == "stadium_evac"
    assert req1["panic_mode"] is True
    assert req1["n_agents"] == 200
    assert "Z3" in req1["closed_zones"]

    req2 = parse_simulation_request("simulate counter-flow clash", available_zones={"Z1", "Z2", "Z3"})
    assert req2 is not None and req2["scenario"] == "counterflow_clash"
    assert parse_simulation_request("how many people are inside?") is None

    # 2. Assistant triggers sim_video_request cleanly & handles greetings
    asst = AIEmergencyAssistant()
    r_hi = asst.answer("hi", {}, data_mode="DEMO_MODE")
    assert "CrowdPulse AI" in r_hi.answer_markdown
    r_sim = asst.answer("run festival surge heatmap video with 120 people", {}, data_mode="DEMO_MODE")
    assert r_sim.sim_video_request is not None and r_sim.sim_video_request["n_agents"] == 120

    # 3. End-to-end heatmap simulation video + self-contained HTML5 player
    venue = get_venue_presets()["festival_plaza"]
    sres = generate_heatmap_simulation_video(
        venue=venue,
        scenario="festival_surge",
        n_agents=100,
        panic_mode=False,
        closed_zones={"Z3"},
        sim_steps=16,
        frame_stride=2,
        fps=6.0,
        width=480,
        height=270,
    )
    assert sres.frames_count >= 6
    assert len(sres.jpeg_frames_b64) == sres.frames_count
    assert (sres.mp4_bytes is not None and len(sres.mp4_bytes) > 5000) or (sres.webp_bytes is not None and len(sres.webp_bytes) > 5000)
    assert sres.best_exit_name and "Z3" not in sres.best_exit_path
    html = build_heatmap_player_html(sres, player_id="test_p1")
    assert "data:image/jpeg;base64," in html and "Pause" in html and "test_p1_scrub" in html


def test_event_gps_to_coordinates_converter() -> None:
    from core.event_manager import geocode_location_to_coords

    # Empty input rejected
    assert not geocode_location_to_coords("")["ok"]

    # Direct lat, lon coordinate pair (zero external dependency)
    r_direct = geocode_location_to_coords("17.3616, 78.4747")
    assert r_direct["ok"] is True
    assert abs(r_direct["lat"] - 17.3616) < 1e-4
    assert abs(r_direct["lon"] - 78.4747) < 1e-4
    assert r_direct["source"] == "Direct Coordinates"

    # Google Maps @lat,lon URL
    r_gmaps1 = geocode_location_to_coords("https://www.google.com/maps/@13.6288,79.4192,17z")
    assert r_gmaps1["ok"] is True
    assert abs(r_gmaps1["lat"] - 13.6288) < 1e-4
    assert abs(r_gmaps1["lon"] - 79.4192) < 1e-4
    assert r_gmaps1["source"] == "Google Maps URL"

    # Google Maps ?q=lat,lon URL
    r_gmaps2 = geocode_location_to_coords("https://maps.google.com/?q=19.0760,72.8777")
    assert r_gmaps2["ok"] is True
    assert abs(r_gmaps2["lat"] - 19.0760) < 1e-4
    assert abs(r_gmaps2["lon"] - 72.8777) < 1e-4


def test_firestore_sync_restores_logins_events_invites_and_devices(tmp_path: Path) -> None:
    from core.auth import CoordinatorAuthManager

    class _FakeFirestore:
        def __init__(self) -> None:
            self.store: dict[str, dict[str, dict]] = {}

        def is_enabled(self) -> bool:
            return True

        def upsert_doc(self, collection: str, doc_id: str, record: dict) -> bool:
            self.store.setdefault(collection, {})[str(doc_id)] = dict(record)
            return True

        def delete_doc(self, collection: str, doc_id: str) -> bool:
            self.store.get(collection, {}).pop(str(doc_id), None)
            return True

        def list_docs(self, collection: str, page_size: int = 200) -> list[dict]:
            return [dict(v) for v in self.store.get(collection, {}).values()]

    fake_fs = _FakeFirestore()

    # Instance 1 writes coordinator login, event, invite code, and alert device
    db1 = CrowdDatabase(db_path=tmp_path / "inst1.db", enable_firestore=False)
    db1.fs = fake_fs  # type: ignore[assignment]
    auth1 = CoordinatorAuthManager(db=db1)

    reg = auth1.register_with_password(
        "persist@crowdpulse.org", "persistpass99", display_name="Persist Tester", ntfy_topic="cp-persist-test"
    )
    assert reg["ok"]
    db1.upsert_registered_event(
        {
            "event_id": "EV-PERSIST-1",
            "event_name": "Persisted Maha Festival",
            "event_type": "Festival",
            "location_label": "Charminar, Hyderabad",
            "venue_id": "ev_EV-PERSIST-1",
            "center_lat": 17.3616,
            "center_lon": 78.4746,
            "radius_m": 300.0,
            "num_zones": 4,
            "num_exits": 2,
            "num_coordinators": 5,
            "zones_json": [],
            "exits_json": [],
            "camera_feeds_json": [{"cam_id": "CAM-P1", "zone_id": "Z1", "stream_url": "rtsp://example/cam"}],
            "ntfy_topic": "cp-persist-event",
            "owner_account_id": reg["account"]["account_id"],
        }
    )
    inv = auth1.create_invite("EV-PERSIST-1", created_by="persist@crowdpulse.org", max_uses=5)
    db1.upsert_coordinator(
        {
            "coordinator_id": "COORD-P1",
            "name": "Neha Field",
            "role": "Zone Marshal",
            "zone_id": "Z2",
            "device_label": "Android Phone",
            "channel": "NTFY",
            "endpoint": "cp-persist-neha",
            "pairing_code": "PAIR-1234",
            "min_severity": "WARNING",
            "enabled": 1,
            "status": "ONLINE",
            "last_ping_at": "2026-12-27T00:00:00Z",
            "created_at": "2026-12-27T00:00:00Z",
        }
    )
    assert len(fake_fs.store["coordinator_accounts"]) == 1
    assert len(fake_fs.store["registered_events"]) == 1
    assert len(fake_fs.store["event_invites"]) == 1
    assert len(fake_fs.store["coordinators"]) == 1

    # Instance 2 simulates a fresh Cloud Run container after redeploy (brand-new empty SQLite)
    db2 = CrowdDatabase(db_path=tmp_path / "inst2.db", enable_firestore=False)
    db2.fs = fake_fs  # type: ignore[assignment]
    restored = db2.pull_from_firestore()
    assert restored == {
        "coordinator_accounts": 1,
        "registered_events": 1,
        "event_invites": 1,
        "coordinators": 1,
    }
    auth2 = CoordinatorAuthManager(db=db2)
    login_ok = auth2.login_with_password("persist@crowdpulse.org", "persistpass99")
    assert login_ok["ok"] and login_ok["account"]["display_name"] == "Persist Tester"
    ev2 = db2.get_registered_event("EV-PERSIST-1")
    assert ev2 is not None and ev2["event_name"] == "Persisted Maha Festival"
    assert ev2["ntfy_topic"] == "cp-persist-event"
    assert auth2.validate_invite_code(inv["invite_code"])["ok"]
    coords2 = db2.list_coordinators()
    assert not coords2.empty and "COORD-P1" in set(coords2["coordinator_id"])

    # Deletes propagate cleanly to Firestore too
    db2.delete_registered_event("EV-PERSIST-1")
    db2.delete_coordinator("COORD-P1")
    assert "EV-PERSIST-1" not in fake_fs.store.get("registered_events", {})
    assert "COORD-P1" not in fake_fs.store.get("coordinators", {})
