"""SQLite persistence layer for CrowdPulse telemetry, alerts, actions, and simulations."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import random
try:
    import sqlite3
except ImportError:
    import pysqlite3 as sqlite3  # type: ignore[import-not-found,no-redef]
from typing import Any, Optional

import pandas as pd

from config.settings import DB_PATH


class CrowdDatabase:
    """Thread-safe lightweight SQLite repository for CrowdPulse."""

    def __init__(self, db_path: Path | str = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.db_path), timeout=15.0) as _conn:
            _conn.execute("PRAGMA journal_mode=WAL;")
            _conn.execute("PRAGMA synchronous=NORMAL;")
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute("PRAGMA cache_size=-8000;")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_ref TEXT,
                    venue_id TEXT NOT NULL,
                    detector_backend TEXT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    is_synthetic_seed INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS telemetry_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts_iso TEXT NOT NULL,
                    elapsed_sec REAL NOT NULL,
                    total_count INTEGER NOT NULL,
                    avg_density REAL NOT NULL,
                    peak_density REAL NOT NULL,
                    overall_risk REAL NOT NULL,
                    avg_speed REAL NOT NULL,
                    active_anomalies INTEGER NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS zone_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts_iso TEXT NOT NULL,
                    elapsed_sec REAL NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    density_ppm2 REAL NOT NULL,
                    risk_score REAL NOT NULL,
                    risk_level TEXT NOT NULL,
                    crowd_pressure REAL NOT NULL,
                    mean_speed_mps REAL NOT NULL,
                    direction_entropy REAL NOT NULL,
                    anomaly_score REAL NOT NULL,
                    behavior_tag TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    ts_iso TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    density_ppm2 REAL NOT NULL,
                    behavior_tag TEXT,
                    message TEXT NOT NULL,
                    recommendation TEXT,
                    acknowledged INTEGER DEFAULT 0,
                    acknowledged_at TEXT,
                    FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS simulation_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_iso TEXT NOT NULL,
                    name TEXT NOT NULL,
                    venue_id TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    peak_risk REAL NOT NULL,
                    peak_density REAL NOT NULL,
                    time_to_critical_sec REAL,
                    avg_evac_sec REAL,
                    summary_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS coordinators (
                    coordinator_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    device_label TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    endpoint TEXT DEFAULT '',
                    pairing_code TEXT NOT NULL,
                    min_severity TEXT DEFAULT 'WATCH',
                    enabled INTEGER DEFAULT 1,
                    status TEXT DEFAULT 'STANDBY',
                    last_ping_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS device_dispatches (
                    dispatch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    coordinator_id TEXT NOT NULL,
                    coordinator_name TEXT NOT NULL,
                    device_label TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    prev_state TEXT NOT NULL,
                    new_state TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    signal_pattern TEXT NOT NULL,
                    risk_score REAL NOT NULL,
                    density_ppm2 REAL NOT NULL,
                    behavior_tag TEXT,
                    message TEXT NOT NULL,
                    action_text TEXT,
                    delivery_status TEXT NOT NULL,
                    http_status INTEGER,
                    latency_ms REAL DEFAULT 0.0,
                    acknowledged INTEGER DEFAULT 0,
                    sent_at TEXT NOT NULL,
                    acked_at TEXT
                );

                CREATE TABLE IF NOT EXISTS locations_capacity (
                    location_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    zone_id TEXT DEFAULT 'Z1',
                    max_capacity INTEGER NOT NULL DEFAULT 50,
                    warn_pct REAL DEFAULT 40.0,
                    high_pct REAL DEFAULT 70.0,
                    crit_pct REAL DEFAULT 90.0,
                    camera_source TEXT DEFAULT '',
                    line_orientation TEXT DEFAULT 'horizontal',
                    line_pos REAL DEFAULT 0.52,
                    invert_direction INTEGER DEFAULT 0,
                    baseline_occupancy INTEGER DEFAULT 0,
                    total_in INTEGER DEFAULT 0,
                    total_out INTEGER DEFAULT 0,
                    current_crowd INTEGER DEFAULT 0,
                    camera_status TEXT DEFAULT 'STANDBY',
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS crossing_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    location_id TEXT NOT NULL,
                    gate_name TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    direction TEXT NOT NULL,
                    person_label TEXT DEFAULT 'Anonymous',
                    face_id TEXT,
                    event_ts TEXT NOT NULL,
                    hour_bucket INTEGER NOT NULL,
                    date_bucket TEXT NOT NULL,
                    is_seed INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS registered_faces (
                    face_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    role TEXT DEFAULT 'Staff / Visitor',
                    department TEXT DEFAULT 'Operations',
                    consent_given INTEGER NOT NULL DEFAULT 0,
                    consent_date TEXT NOT NULL,
                    consent_note TEXT DEFAULT '',
                    embedding_json TEXT NOT NULL,
                    preview_path TEXT DEFAULT '',
                    active INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS face_sightings (
                    sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    location_id TEXT NOT NULL,
                    face_id TEXT,
                    full_name TEXT NOT NULL,
                    similarity REAL DEFAULT 0.0,
                    is_recognized INTEGER DEFAULT 0,
                    seen_ts TEXT NOT NULL,
                    date_bucket TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS capacity_alerts (
                    cap_alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    location_id TEXT NOT NULL,
                    location_name TEXT NOT NULL,
                    density_level TEXT NOT NULL,
                    current_crowd INTEGER NOT NULL,
                    max_capacity INTEGER NOT NULL,
                    occupancy_pct REAL NOT NULL,
                    message TEXT NOT NULL,
                    sent_to_coordinators INTEGER DEFAULT 0,
                    acknowledged INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    acked_at TEXT
                );

                CREATE TABLE IF NOT EXISTS emergency_incidents (
                    incident_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    incident_type TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    density_before REAL NOT NULL,
                    density_during REAL NOT NULL,
                    count_before INTEGER NOT NULL,
                    count_during INTEGER NOT NULL,
                    risk_score REAL NOT NULL,
                    recommended_response TEXT NOT NULL,
                    evacuation_route TEXT,
                    status TEXT DEFAULT 'ACTIVE',
                    data_mode TEXT DEFAULT 'DEMO_MODE',
                    detected_at TEXT NOT NULL,
                    updated_at TEXT
                );

                CREATE TABLE IF NOT EXISTS persons (
                    person_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    age INTEGER,
                    category TEXT NOT NULL,
                    contact_info TEXT DEFAULT '',
                    entry_status TEXT DEFAULT 'OUTSIDE',
                    registration_date TEXT NOT NULL,
                    last_seen TEXT,
                    total_visits INTEGER DEFAULT 0,
                    photo_path TEXT DEFAULT '',
                    is_demo INTEGER DEFAULT 0,
                    active INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS face_profiles (
                    profile_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL UNIQUE,
                    embedding_enc TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    encryption_scheme TEXT NOT NULL,
                    consent_active INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    FOREIGN KEY (person_id) REFERENCES persons(person_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS recognition_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT,
                    recognized_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    confidence REAL DEFAULT 0.0,
                    camera_id TEXT DEFAULT 'CAM-ID-01',
                    track_id TEXT DEFAULT '',
                    ts_iso TEXT NOT NULL,
                    date_bucket TEXT NOT NULL,
                    hour_bucket INTEGER NOT NULL,
                    is_demo INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS visitor_tracking (
                    visit_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT,
                    track_id TEXT NOT NULL,
                    camera_id TEXT DEFAULT 'CAM-ID-01',
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    frame_hits INTEGER DEFAULT 1,
                    status TEXT DEFAULT 'ACTIVE',
                    date_bucket TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS entry_exit_logs (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    gate_id TEXT DEFAULT 'LOC-G1',
                    camera_id TEXT DEFAULT 'CAM-ID-01',
                    confidence REAL DEFAULT 0.0,
                    ts_iso TEXT NOT NULL,
                    date_bucket TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS consent_records (
                    consent_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    person_id TEXT NOT NULL,
                    consent_status TEXT NOT NULL,
                    consent_note TEXT DEFAULT '',
                    recorded_by TEXT DEFAULT 'ADMIN',
                    recorded_at TEXT NOT NULL,
                    withdrawn_at TEXT
                );

                CREATE TABLE IF NOT EXISTS identity_auth_creds (
                    role TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS abandoned_object_alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    object_category TEXT NOT NULL,
                    track_id TEXT,
                    stationary_sec REAL DEFAULT 0.0,
                    unattended_sec REAL DEFAULT 0.0,
                    nearest_person_px REAL DEFAULT 0.0,
                    confidence REAL DEFAULT 0.0,
                    status TEXT DEFAULT 'PENDING_REVIEW',
                    review_note TEXT DEFAULT '',
                    reviewed_by TEXT DEFAULT '',
                    data_mode TEXT DEFAULT 'LIVE_DATA',
                    detected_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS camera_health_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    camera_id TEXT NOT NULL,
                    location_id TEXT DEFAULT '',
                    zone_id TEXT DEFAULT '',
                    status TEXT NOT NULL,
                    severity TEXT DEFAULT 'HIGH',
                    message TEXT NOT NULL,
                    acknowledged INTEGER DEFAULT 0,
                    resolved INTEGER DEFAULT 0,
                    data_mode TEXT DEFAULT 'LIVE_DATA',
                    ts_iso TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS prediction_model_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT NOT NULL,
                    dataset_source TEXT NOT NULL,
                    samples_used INTEGER NOT NULL,
                    mae REAL NOT NULL,
                    rmse REAL NOT NULL,
                    r2 REAL NOT NULL,
                    horizon_min INTEGER NOT NULL,
                    metrics_json TEXT DEFAULT '{}',
                    trained_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_zone_metrics_session ON zone_metrics(session_id, elapsed_sec);
                CREATE INDEX IF NOT EXISTS idx_telemetry_session ON telemetry_snapshots(session_id, elapsed_sec);
                CREATE INDEX IF NOT EXISTS idx_alerts_session ON alerts(session_id, acknowledged);
                CREATE INDEX IF NOT EXISTS idx_coordinators_zone ON coordinators(zone_id, enabled);
                CREATE INDEX IF NOT EXISTS idx_dispatches_zone ON device_dispatches(zone_id, acknowledged);
                CREATE INDEX IF NOT EXISTS idx_crossings_loc_date ON crossing_events(location_id, date_bucket, hour_bucket);
                CREATE INDEX IF NOT EXISTS idx_sightings_loc ON face_sightings(location_id, date_bucket);
                CREATE INDEX IF NOT EXISTS idx_cap_alerts_ack ON capacity_alerts(location_id, acknowledged);
                CREATE INDEX IF NOT EXISTS idx_incidents_status ON emergency_incidents(status, detected_at);
                CREATE INDEX IF NOT EXISTS idx_rec_logs_person_date ON recognition_logs(person_id, date_bucket);
                CREATE INDEX IF NOT EXISTS idx_rec_logs_cam_status ON recognition_logs(camera_id, status, log_id DESC);
                CREATE INDEX IF NOT EXISTS idx_visitor_track_date ON visitor_tracking(track_id, date_bucket);
                CREATE INDEX IF NOT EXISTS idx_entry_exit_person ON entry_exit_logs(person_id, ts_iso);
                CREATE INDEX IF NOT EXISTS idx_ee_person_id ON entry_exit_logs(person_id, event_id DESC);
                CREATE INDEX IF NOT EXISTS idx_consent_person ON consent_records(person_id, consent_status);
                CREATE TABLE IF NOT EXISTS mobile_cameras (
                    cam_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    area_description TEXT DEFAULT '',
                    reporter_name TEXT DEFAULT 'Citizen Reporter',
                    reporter_role TEXT DEFAULT 'CITIZEN',
                    est_area_m2 REAL DEFAULT 25.0,
                    lat REAL,
                    lon REAL,
                    stream_url TEXT DEFAULT '',
                    active INTEGER DEFAULT 1,
                    last_report_at TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS blind_spot_reports (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cam_id TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    area_label TEXT NOT NULL,
                    reporter_name TEXT DEFAULT 'Citizen Reporter',
                    reporter_role TEXT DEFAULT 'CITIZEN',
                    media_type TEXT NOT NULL,
                    people_count INTEGER DEFAULT 0,
                    peak_count INTEGER DEFAULT 0,
                    frames_analyzed INTEGER DEFAULT 1,
                    est_area_m2 REAL DEFAULT 25.0,
                    density_ppm2 REAL DEFAULT 0.0,
                    safety_score REAL DEFAULT 100.0,
                    safety_level TEXT DEFAULT 'Safe',
                    risk_flag TEXT DEFAULT 'NONE',
                    note TEXT DEFAULT '',
                    detector_backend TEXT DEFAULT 'opencv_hog',
                    image_path TEXT DEFAULT '',
                    dispatch_sent INTEGER DEFAULT 0,
                    ts_iso TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_abandoned_status ON abandoned_object_alerts(status, detected_at DESC);
                CREATE INDEX IF NOT EXISTS idx_cam_health_status ON camera_health_events(camera_id, resolved, ts_iso DESC);
                CREATE INDEX IF NOT EXISTS idx_blind_spot_zone_ts ON blind_spot_reports(zone_id, ts_iso DESC);
                CREATE INDEX IF NOT EXISTS idx_mobile_cams_zone ON mobile_cameras(zone_id, active);
                """
            )

    def create_session(
        self,
        session_id: str,
        name: str,
        source_type: str,
        venue_id: str,
        source_ref: str = "",
        detector_backend: str = "",
        started_at: Optional[str] = None,
        is_synthetic_seed: int = 0,
    ) -> None:
        ts = started_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions
                (session_id, name, source_type, source_ref, venue_id, detector_backend, started_at, is_synthetic_seed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, name, source_type, source_ref, venue_id, detector_backend, ts, is_synthetic_seed),
            )

    def close_session(self, session_id: str, ended_at: Optional[str] = None) -> None:
        ts = ended_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("UPDATE sessions SET ended_at = ? WHERE session_id = ?", (ts, session_id))

    def log_snapshot(
        self,
        session_id: str,
        elapsed_sec: float,
        summary: dict[str, Any],
        zone_reports: dict[str, Any],
        ts_iso: Optional[str] = None,
    ) -> None:
        ts = ts_iso or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO telemetry_snapshots
                (session_id, ts_iso, elapsed_sec, total_count, avg_density, peak_density, overall_risk, avg_speed, active_anomalies)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    ts,
                    round(float(elapsed_sec), 2),
                    int(summary["total_count"]),
                    float(summary["avg_density"]),
                    float(summary["peak_density"]),
                    float(summary["overall_risk"]),
                    float(summary["avg_speed"]),
                    int(summary["active_anomalies"]),
                ),
            )
            conn.executemany(
                """
                INSERT INTO zone_metrics
                (session_id, ts_iso, elapsed_sec, zone_id, zone_name, count, density_ppm2, risk_score,
                 risk_level, crowd_pressure, mean_speed_mps, direction_entropy, anomaly_score, behavior_tag)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        session_id,
                        ts,
                        round(float(elapsed_sec), 2),
                        r.zone_id,
                        r.zone_name,
                        int(r.count),
                        float(r.density_ppm2),
                        float(r.risk_score),
                        r.risk_level,
                        float(r.crowd_pressure),
                        float(r.mean_speed_mps),
                        float(r.direction_entropy),
                        float(r.anomaly_score),
                        r.behavior_tag,
                    )
                    for r in zone_reports.values()
                ],
            )

    def log_alert(
        self,
        session_id: str,
        zone_id: str,
        zone_name: str,
        severity: str,
        risk_score: float,
        density_ppm2: float,
        behavior_tag: str,
        message: str,
        recommendation: str = "",
        ts_iso: Optional[str] = None,
    ) -> int:
        ts = ts_iso or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO alerts
                (session_id, ts_iso, zone_id, zone_name, severity, risk_score, density_ppm2, behavior_tag, message, recommendation)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    ts,
                    zone_id,
                    zone_name,
                    severity,
                    float(risk_score),
                    float(density_ppm2),
                    behavior_tag,
                    message,
                    recommendation,
                ),
            )
            return int(cur.lastrowid)

    def acknowledge_alert(self, alert_id: int) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE alerts SET acknowledged = 1, acknowledged_at = ? WHERE alert_id = ?",
                (ts, int(alert_id)),
            )

    def acknowledge_all_alerts(self, session_id: Optional[str] = None) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if session_id:
                conn.execute(
                    "UPDATE alerts SET acknowledged = 1, acknowledged_at = ? WHERE session_id = ? AND acknowledged = 0",
                    (ts, session_id),
                )
            else:
                conn.execute(
                    "UPDATE alerts SET acknowledged = 1, acknowledged_at = ? WHERE acknowledged = 0",
                    (ts,),
                )

    def log_simulation_run(
        self,
        name: str,
        venue_id: str,
        params: dict[str, Any],
        peak_risk: float,
        peak_density: float,
        time_to_critical_sec: Optional[float],
        avg_evac_sec: Optional[float],
        summary: dict[str, Any],
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO simulation_runs
                (ts_iso, name, venue_id, params_json, peak_risk, peak_density, time_to_critical_sec, avg_evac_sec, summary_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    name,
                    venue_id,
                    json.dumps(params),
                    float(peak_risk),
                    float(peak_density),
                    time_to_critical_sec,
                    avg_evac_sec,
                    json.dumps(summary),
                ),
            )
            return int(cur.lastrowid)

    def list_sessions(self, limit: int = 40) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT s.*,
                       (SELECT COUNT(*) FROM telemetry_snapshots t WHERE t.session_id = s.session_id) AS snapshots,
                       (SELECT ROUND(MAX(overall_risk), 1) FROM telemetry_snapshots t WHERE t.session_id = s.session_id) AS peak_risk,
                       (SELECT MAX(total_count) FROM telemetry_snapshots t WHERE t.session_id = s.session_id) AS peak_count,
                       (SELECT COUNT(*) FROM alerts a WHERE a.session_id = s.session_id) AS alert_count
                FROM sessions s
                ORDER BY s.started_at DESC
                LIMIT ?
                """,
                conn,
                params=(limit,),
            )

    def get_session_telemetry(self, session_id: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM telemetry_snapshots WHERE session_id = ? ORDER BY elapsed_sec ASC",
                conn,
                params=(session_id,),
            )

    def get_session_zone_metrics(self, session_id: str) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM zone_metrics WHERE session_id = ? ORDER BY elapsed_sec ASC, zone_id ASC",
                conn,
                params=(session_id,),
            )

    def get_alerts(
        self,
        session_id: Optional[str] = None,
        only_unacked: bool = False,
        limit: int = 120,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if only_unacked:
            clauses.append("acknowledged = 0")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM alerts {where} ORDER BY alert_id DESC LIMIT ?",
                conn,
                params=params,
            )

    def get_simulation_runs(self, limit: int = 20) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM simulation_runs ORDER BY run_id DESC LIMIT ?",
                conn,
                params=(limit,),
            )

    def seed_historical_data_if_empty(self) -> None:
        """Populate realistic historical sample sessions (clearly tagged) if DB is empty."""
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        if cnt > 0:
            return

        rng = random.Random(42)
        now = datetime.now(timezone.utc)
        seeds = [
            (
                "seed_festival_2026_12",
                "Festival Finale Surge (Sample History)",
                "sample_history",
                "festival_plaza",
                now - timedelta(hours=18),
                [
                    ("Z1", "Main Gate North", 18, 22, 1.3),
                    ("Z2", "Stage Front", 34, 48, 3.8),
                    ("Z3", "East VIP Exit", 14, 18, 1.1),
                    ("Z4", "West Bypass", 12, 16, 0.9),
                    ("Z5", "Central Plaza", 28, 35, 2.7),
                    ("Z6", "South Concourse", 16, 20, 1.4),
                ],
            ),
            (
                "seed_railway_rush",
                "Evening Express Arrival (Sample History)",
                "sample_history",
                "railway_hub",
                now - timedelta(days=2),
                [
                    ("Z1", "Ticket Hall", 20, 28, 1.8),
                    ("Z2", "Footbridge Entry", 30, 44, 3.9),
                    ("Z3", "Platform 1-2 Stairs", 26, 36, 3.1),
                    ("Z4", "West Underpass", 10, 15, 0.8),
                    ("Z5", "Central Waiting Hall", 24, 30, 2.2),
                    ("Z6", "Platform 3-4 Exit", 18, 24, 1.5),
                ],
            ),
        ]

        for sid, name, stype, vid, start_dt, zone_specs in seeds:
            self.create_session(
                sid,
                name,
                stype,
                vid,
                source_ref="Historical Seed Archive",
                detector_backend="yolov8n_bytetrack",
                started_at=start_dt.isoformat(),
                is_synthetic_seed=1,
            )
            with self._connect() as conn:
                alerted_zones: set[str] = set()
                for step in range(45):
                    elapsed = step * 10.0
                    ts = (start_dt + timedelta(seconds=elapsed)).isoformat()
                    wave = 0.55 + 0.50 * (1.0 - abs(step - 27) / 27.0)
                    total_cnt = 0
                    densities = []
                    risks = []
                    speeds = []
                    anoms = 0
                    for zid, zname, base_c, peak_boost, peak_d in zone_specs:
                        c = max(3, int(base_c * 0.65 + peak_boost * wave * 0.72 + rng.randint(-3, 4)))
                        d = round(max(0.2, peak_d * wave + rng.uniform(-0.18, 0.22)), 2)
                        spd = round(max(0.25, 1.85 - 0.34 * d + rng.uniform(-0.12, 0.14)), 2)
                        press = round(max(0.1, d * (0.4 + 0.38 * wave + rng.uniform(-0.08, 0.22))), 2)
                        ent = round(min(1.0, max(0.1, 0.28 + 0.42 * wave + rng.uniform(-0.08, 0.12))), 2)
                        risk = round(min(98.0, max(8.0, d * 19.5 + press * 6.5 + ent * 14.0 + rng.uniform(-4, 5))), 1)
                        level = "CRITICAL" if risk >= 80 else ("WARNING" if risk >= 60 else ("WATCH" if risk >= 35 else "SAFE"))
                        anom = round(min(0.95, max(0.05, (risk - 25) / 80.0)), 2)
                        btag = "BOTTLENECK" if (d >= 2.6 and spd <= 0.7) else ("SURGE" if (wave > 0.92 and d >= 2.2) else "NORMAL")
                        if btag != "NORMAL":
                            anoms += 1
                        total_cnt += c
                        densities.append(d)
                        risks.append(risk)
                        speeds.append(spd)
                        conn.execute(
                            """
                            INSERT INTO zone_metrics
                            (session_id, ts_iso, elapsed_sec, zone_id, zone_name, count, density_ppm2, risk_score,
                             risk_level, crowd_pressure, mean_speed_mps, direction_entropy, anomaly_score, behavior_tag)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            (sid, ts, elapsed, zid, zname, c, d, risk, level, press, spd, ent, anom, btag),
                        )
                        if risk >= 78 and zid not in alerted_zones:
                            alerted_zones.add(zid)
                            conn.execute(
                                """
                                INSERT INTO alerts
                                (session_id, ts_iso, zone_id, zone_name, severity, risk_score, density_ppm2,
                                 behavior_tag, message, recommendation, acknowledged)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                                """,
                                (
                                    sid,
                                    ts,
                                    zid,
                                    zname,
                                    "CRITICAL" if risk >= 82 else "WARNING",
                                    risk,
                                    d,
                                    btag,
                                    f"High congestion detected in {zname}: density {d:.2f} p/m² (Risk {risk:.0f}).",
                                    f"Divert incoming flow from {zname} toward bypass exits and pause entry gates for 2-3 minutes.",
                                    1,
                                ),
                            )

                    overall = round(0.65 * max(risks) + 0.35 * (sum(risks) / len(risks)), 1)
                    conn.execute(
                        """
                        INSERT INTO telemetry_snapshots
                        (session_id, ts_iso, elapsed_sec, total_count, avg_density, peak_density, overall_risk, avg_speed, active_anomalies)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            sid,
                            ts,
                            elapsed,
                            total_cnt,
                            round(sum(densities) / len(densities), 2),
                            round(max(densities), 2),
                            overall,
                            round(sum(speeds) / len(speeds), 2),
                            anoms,
                        ),
                    )
            self.close_session(sid, (start_dt + timedelta(seconds=450)).isoformat())

    # ------------------------------------------------------------------
    # Zone Coordinators & Device Dispatch Persistence
    # ------------------------------------------------------------------
    def upsert_coordinator(self, rec: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO coordinators
                (coordinator_id, name, role, zone_id, device_label, channel, endpoint,
                 pairing_code, min_severity, enabled, status, last_ping_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["coordinator_id"],
                    rec["name"],
                    rec["role"],
                    rec["zone_id"],
                    rec["device_label"],
                    rec["channel"],
                    rec.get("endpoint", ""),
                    rec["pairing_code"],
                    rec.get("min_severity", "WATCH"),
                    int(rec.get("enabled", 1)),
                    rec.get("status", "STANDBY"),
                    rec.get("last_ping_at"),
                    rec["created_at"],
                ),
            )

    def get_coordinator(self, coordinator_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM coordinators WHERE coordinator_id = ?",
                (coordinator_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_coordinators(
        self,
        zone_id: Optional[str] = None,
        only_enabled: bool = False,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[Any] = []
        if zone_id:
            clauses.append("zone_id = ?")
            params.append(zone_id)
        if only_enabled:
            clauses.append("enabled = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM coordinators {where} ORDER BY zone_id ASC, created_at ASC",
                conn,
                params=params,
            )

    def update_coordinator_status(
        self,
        coordinator_id: str,
        status: str,
        last_ping_at: Optional[str] = None,
    ) -> None:
        with self._connect() as conn:
            if last_ping_at:
                conn.execute(
                    "UPDATE coordinators SET status = ?, last_ping_at = ? WHERE coordinator_id = ?",
                    (status, last_ping_at, coordinator_id),
                )
            else:
                conn.execute(
                    "UPDATE coordinators SET status = ? WHERE coordinator_id = ?",
                    (status, coordinator_id),
                )

    def set_coordinator_enabled(self, coordinator_id: str, enabled: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE coordinators SET enabled = ? WHERE coordinator_id = ?",
                (1 if enabled else 0, coordinator_id),
            )

    def delete_coordinator(self, coordinator_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM coordinators WHERE coordinator_id = ?", (coordinator_id,))

    def log_device_dispatch(
        self,
        session_id: str,
        zone_id: str,
        zone_name: str,
        coordinator_id: str,
        coordinator_name: str,
        device_label: str,
        channel: str,
        prev_state: str,
        new_state: str,
        severity: str,
        signal_pattern: str,
        risk_score: float,
        density_ppm2: float,
        behavior_tag: str,
        message: str,
        action_text: str,
        delivery_status: str,
        http_status: Optional[int],
        latency_ms: float,
        sent_at: Optional[str] = None,
    ) -> int:
        ts = sent_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO device_dispatches
                (session_id, zone_id, zone_name, coordinator_id, coordinator_name, device_label,
                 channel, prev_state, new_state, severity, signal_pattern, risk_score,
                 density_ppm2, behavior_tag, message, action_text, delivery_status, http_status,
                 latency_ms, sent_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    zone_id,
                    zone_name,
                    coordinator_id,
                    coordinator_name,
                    device_label,
                    channel,
                    prev_state,
                    new_state,
                    severity,
                    signal_pattern,
                    float(risk_score),
                    float(density_ppm2),
                    behavior_tag,
                    message,
                    action_text,
                    delivery_status,
                    http_status,
                    float(latency_ms),
                    ts,
                ),
            )
            return int(cur.lastrowid)

    def acknowledge_dispatch(self, dispatch_id: int) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE device_dispatches SET acknowledged = 1, acked_at = ? WHERE dispatch_id = ?",
                (ts, int(dispatch_id)),
            )

    def acknowledge_all_dispatches(self, zone_id: Optional[str] = None) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if zone_id:
                conn.execute(
                    "UPDATE device_dispatches SET acknowledged = 1, acked_at = ? WHERE zone_id = ? AND acknowledged = 0",
                    (ts, zone_id),
                )
            else:
                conn.execute(
                    "UPDATE device_dispatches SET acknowledged = 1, acked_at = ? WHERE acknowledged = 0",
                    (ts,),
                )

    def get_device_dispatches(
        self,
        zone_id: Optional[str] = None,
        coordinator_id: Optional[str] = None,
        limit: int = 120,
    ) -> pd.DataFrame:
        clauses: list[str] = []
        params: list[Any] = []
        if zone_id:
            clauses.append("zone_id = ?")
            params.append(zone_id)
        if coordinator_id:
            clauses.append("coordinator_id = ?")
            params.append(coordinator_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM device_dispatches {where} ORDER BY dispatch_id DESC LIMIT ?",
                conn,
                params=params,
            )

    def seed_coordinators_if_empty(self) -> None:
        """Seed 3 demo coordinator devices per zone (Z1–Z6) so targeted alerts work immediately."""
        with self._connect() as conn:
            cnt = conn.execute("SELECT COUNT(*) FROM coordinators").fetchone()[0]
        if cnt > 0:
            return

        now = datetime.now(timezone.utc).isoformat()
        seed_roster = [
            # Zone Z1
            ("coord_z1_1", "Aarav Sharma", "Zone Lead", "Z1", "Handheld Radio + Pager #101", "CP-Z1-1041", "WATCH"),
            ("coord_z1_2", "Priya Nair", "Gate Marshal", "Z1", "Android Phone · Entry N", "CP-Z1-2084", "WATCH"),
            ("coord_z1_3", "Rohan Kulkarni", "Security", "Z1", "Pager Unit #103", "CP-Z1-3192", "WARNING"),
            # Zone Z2
            ("coord_z2_1", "Meera Iyer", "Zone Lead", "Z2", "Rugged Phone · Stage L", "CP-Z2-4410", "WATCH"),
            ("coord_z2_2", "Vikram Singh", "Evac Guide", "Z2", "Smartwatch Pager #202", "CP-Z2-5521", "WATCH"),
            ("coord_z2_3", "Ananya Reddy", "Medical Lead", "Z2", "EMS Tablet · Stage Bay", "CP-Z2-6638", "WARNING"),
            # Zone Z3
            ("coord_z3_1", "Karthik Menon", "Zone Lead", "Z3", "Android Phone · East Exit", "CP-Z3-7745", "WATCH"),
            ("coord_z3_2", "Sneha Patil", "Gate Marshal", "Z3", "Pager Unit #302", "CP-Z3-8852", "WARNING"),
            ("coord_z3_3", "Arjun Verma", "Security", "Z3", "Handheld Radio #303", "CP-Z3-9103", "WARNING"),
            # Zone Z4
            ("coord_z4_1", "Divya Gupta", "Zone Lead", "Z4", "Android Phone · West Bypass", "CP-Z4-2241", "WATCH"),
            ("coord_z4_2", "Siddharth Joshi", "Evac Guide", "Z4", "Pager Unit #402", "CP-Z4-3357", "WARNING"),
            ("coord_z4_3", "Neha Desai", "Medical", "Z4", "EMS Handheld #403", "CP-Z4-4469", "CRITICAL"),
            # Zone Z5
            ("coord_z5_1", "Aditya Rao", "Zone Lead", "Z5", "Rugged Phone · Plaza Center", "CP-Z5-5572", "WATCH"),
            ("coord_z5_2", "Kavya Krishnan", "Crowd Marshal", "Z5", "Pager Unit #502", "CP-Z5-6684", "WATCH"),
            ("coord_z5_3", "Manish Tiwari", "Security", "Z5", "Smartwatch Pager #503", "CP-Z5-7791", "WARNING"),
            # Zone Z6
            ("coord_z6_1", "Ishita Bose", "Zone Lead", "Z6", "Android Phone · South Gate", "CP-Z6-8812", "WATCH"),
            ("coord_z6_2", "Nikhil Das", "Gate Marshal", "Z6", "Pager Unit #602", "CP-Z6-9924", "WARNING"),
            ("coord_z6_3", "Pooja Mehta", "Evac Guide", "Z6", "Handheld Radio #603", "CP-Z6-1138", "WATCH"),
        ]
        for cid, name, role, zid, label, code, min_sev in seed_roster:
            self.upsert_coordinator(
                {
                    "coordinator_id": cid,
                    "name": name,
                    "role": role,
                    "zone_id": zid,
                    "device_label": label,
                    "channel": "in_app_pager",
                    "endpoint": "",
                    "pairing_code": code,
                    "min_severity": min_sev,
                    "enabled": 1,
                    "status": "CONNECTED",
                    "last_ping_at": now,
                    "created_at": now,
                }
            )

    # ------------------------------------------------------------------
    # Multi-Location Capacity, IN/OUT People Counting & Analytics
    # ------------------------------------------------------------------
    def upsert_location(self, loc: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        total_in = int(loc.get("total_in", 0))
        total_out = int(loc.get("total_out", 0))
        baseline = int(loc.get("baseline_occupancy", 0))
        current = max(0, baseline + total_in - total_out)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO locations_capacity
                (location_id, name, zone_id, max_capacity, warn_pct, high_pct, crit_pct,
                 camera_source, line_orientation, line_pos, invert_direction, baseline_occupancy,
                 total_in, total_out, current_crowd, camera_status, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    loc["location_id"],
                    loc["name"],
                    loc.get("zone_id", "Z1"),
                    int(loc.get("max_capacity", 50)),
                    float(loc.get("warn_pct", 40.0)),
                    float(loc.get("high_pct", 70.0)),
                    float(loc.get("crit_pct", 90.0)),
                    loc.get("camera_source", ""),
                    loc.get("line_orientation", "horizontal"),
                    float(loc.get("line_pos", 0.52)),
                    int(loc.get("invert_direction", 0)),
                    baseline,
                    total_in,
                    total_out,
                    current,
                    loc.get("camera_status", "STANDBY"),
                    loc.get("updated_at") or now,
                ),
            )

    def get_location(self, location_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM locations_capacity WHERE location_id = ?",
                (location_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_locations(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM locations_capacity ORDER BY location_id ASC",
                conn,
            )

    def update_location_counts(
        self,
        location_id: str,
        total_in: int,
        total_out: int,
        camera_status: str = "ONLINE",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT baseline_occupancy, max_capacity FROM locations_capacity WHERE location_id = ?",
                (location_id,),
            ).fetchone()
            baseline = int(row["baseline_occupancy"]) if row else 0
            current = max(0, baseline + int(total_in) - int(total_out))
            conn.execute(
                """
                UPDATE locations_capacity
                SET total_in = ?, total_out = ?, current_crowd = ?, camera_status = ?, updated_at = ?
                WHERE location_id = ?
                """,
                (int(total_in), int(total_out), current, camera_status, now, location_id),
            )
            return {
                "location_id": location_id,
                "total_in": int(total_in),
                "total_out": int(total_out),
                "current_crowd": current,
                "max_capacity": int(row["max_capacity"]) if row else 50,
            }

    def update_location_settings(
        self,
        location_id: str,
        max_capacity: int,
        line_orientation: str,
        line_pos: float,
        invert_direction: bool,
        baseline_occupancy: int = 0,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT total_in, total_out FROM locations_capacity WHERE location_id = ?",
                (location_id,),
            ).fetchone()
            cur = max(0, int(baseline_occupancy) + (int(row["total_in"]) - int(row["total_out"]) if row else 0))
            conn.execute(
                """
                UPDATE locations_capacity
                SET max_capacity = ?, line_orientation = ?, line_pos = ?, invert_direction = ?,
                    baseline_occupancy = ?, current_crowd = ?, updated_at = ?
                WHERE location_id = ?
                """,
                (
                    int(max_capacity),
                    line_orientation,
                    float(line_pos),
                    1 if invert_direction else 0,
                    int(baseline_occupancy),
                    cur,
                    now,
                    location_id,
                ),
            )

    def reset_location_counts(self, location_id: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE locations_capacity
                SET total_in = 0, total_out = 0, current_crowd = baseline_occupancy, updated_at = ?
                WHERE location_id = ?
                """,
                (now, location_id),
            )

    def delete_location(self, location_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM locations_capacity WHERE location_id = ?", (location_id,))

    def log_crossing_event(
        self,
        session_id: str,
        location_id: str,
        gate_name: str,
        track_id: int,
        direction: str,
        person_label: str = "Anonymous",
        face_id: Optional[str] = None,
        event_dt: Optional[datetime] = None,
        is_seed: int = 0,
    ) -> int:
        dt = event_dt or datetime.now(timezone.utc)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO crossing_events
                (session_id, location_id, gate_name, track_id, direction, person_label,
                 face_id, event_ts, hour_bucket, date_bucket, is_seed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    location_id,
                    gate_name,
                    int(track_id),
                    direction.upper(),
                    person_label,
                    face_id,
                    dt.isoformat(),
                    int(dt.hour),
                    dt.strftime("%Y-%m-%d"),
                    int(is_seed),
                ),
            )
            return int(cur.lastrowid)

    def get_crossing_events(
        self,
        location_id: Optional[str] = None,
        limit: int = 120,
    ) -> pd.DataFrame:
        where = "WHERE location_id = ?" if location_id else ""
        params: tuple[Any, ...] = (location_id, limit) if location_id else (limit,)
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM crossing_events {where} ORDER BY event_id DESC LIMIT ?",
                conn,
                params=params,
            )

    def get_hourly_crossing_stats(self, location_id: Optional[str] = None, days_back: int = 1) -> pd.DataFrame:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, days_back))).strftime("%Y-%m-%d")
        clauses = ["date_bucket >= ?"]
        params: list[Any] = [cutoff]
        if location_id:
            clauses.append("location_id = ?")
            params.append(location_id)
        where = " AND ".join(clauses)
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"""
                SELECT hour_bucket AS hour,
                       SUM(CASE WHEN direction = 'IN' THEN 1 ELSE 0 END) AS entries,
                       SUM(CASE WHEN direction = 'OUT' THEN 1 ELSE 0 END) AS exits
                FROM crossing_events
                WHERE {where}
                GROUP BY hour_bucket
                ORDER BY hour_bucket ASC
                """,
                conn,
                params=params,
            )
        # Ensure all 24 hours exist for clean visual charts
        base = pd.DataFrame({"hour": list(range(24))})
        merged = base.merge(df, on="hour", how="left").fillna(0)
        merged["entries"] = merged["entries"].astype(int)
        merged["exits"] = merged["exits"].astype(int)
        merged["net"] = merged["entries"] - merged["exits"]
        merged["occupancy_curve"] = merged["net"].cumsum().clip(lower=0)
        merged["hour_label"] = merged["hour"].apply(lambda h: f"{int(h):02d}:00")
        return merged

    def get_daily_crossing_stats(self, location_id: Optional[str] = None, days_back: int = 7) -> pd.DataFrame:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=max(1, days_back))).strftime("%Y-%m-%d")
        clauses = ["date_bucket >= ?"]
        params: list[Any] = [cutoff]
        if location_id:
            clauses.append("location_id = ?")
            params.append(location_id)
        where = " AND ".join(clauses)
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"""
                SELECT date_bucket AS date,
                       SUM(CASE WHEN direction = 'IN' THEN 1 ELSE 0 END) AS entries,
                       SUM(CASE WHEN direction = 'OUT' THEN 1 ELSE 0 END) AS exits
                FROM crossing_events
                WHERE {where}
                GROUP BY date_bucket
                ORDER BY date_bucket ASC
                """,
                conn,
                params=params,
            )
        if not df.empty:
            df["entries"] = df["entries"].astype(int)
            df["exits"] = df["exits"].astype(int)
            df["net"] = df["entries"] - df["exits"]
        return df

    def get_weekly_crossing_stats(self, location_id: Optional[str] = None) -> pd.DataFrame:
        where = "WHERE location_id = ?" if location_id else ""
        params: tuple[Any, ...] = (location_id,) if location_id else ()
        with self._connect() as conn:
            df = pd.read_sql_query(
                f"""
                SELECT strftime('%Y-W%W', date_bucket) AS week,
                       SUM(CASE WHEN direction = 'IN' THEN 1 ELSE 0 END) AS entries,
                       SUM(CASE WHEN direction = 'OUT' THEN 1 ELSE 0 END) AS exits
                FROM crossing_events
                {where}
                GROUP BY week
                ORDER BY week ASC
                """,
                conn,
                params=params,
            )
        if not df.empty:
            df["entries"] = df["entries"].astype(int)
            df["exits"] = df["exits"].astype(int)
            df["net"] = df["entries"] - df["exits"]
        return df

    # ------------------------------------------------------------------
    # Consent-Based Face Registry & Sightings
    # ------------------------------------------------------------------
    def upsert_registered_face(self, rec: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO registered_faces
                (face_id, full_name, role, department, consent_given, consent_date,
                 consent_note, embedding_json, preview_path, active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec["face_id"],
                    rec["full_name"],
                    rec.get("role", "Staff / Visitor"),
                    rec.get("department", "Operations"),
                    int(rec.get("consent_given", 0)),
                    rec.get("consent_date") or now,
                    rec.get("consent_note", ""),
                    rec["embedding_json"],
                    rec.get("preview_path", ""),
                    int(rec.get("active", 1)),
                    rec.get("created_at") or now,
                ),
            )

    def list_registered_faces(self, only_consented_active: bool = False) -> pd.DataFrame:
        where = "WHERE consent_given = 1 AND active = 1" if only_consented_active else ""
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM registered_faces {where} ORDER BY created_at DESC",
                conn,
            )

    def set_face_active(self, face_id: str, active: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE registered_faces SET active = ? WHERE face_id = ?",
                (1 if active else 0, face_id),
            )

    def delete_registered_face(self, face_id: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT preview_path FROM registered_faces WHERE face_id = ?",
                (face_id,),
            ).fetchone()
            preview = row["preview_path"] if row else None
            conn.execute("DELETE FROM registered_faces WHERE face_id = ?", (face_id,))
            conn.execute("DELETE FROM face_sightings WHERE face_id = ?", (face_id,))
            return preview

    def log_face_sighting(
        self,
        session_id: str,
        location_id: str,
        full_name: str,
        similarity: float = 0.0,
        is_recognized: bool = False,
        face_id: Optional[str] = None,
    ) -> int:
        now_dt = datetime.now(timezone.utc)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO face_sightings
                (session_id, location_id, face_id, full_name, similarity, is_recognized, seen_ts, date_bucket)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    location_id,
                    face_id,
                    full_name,
                    float(similarity),
                    1 if is_recognized else 0,
                    now_dt.isoformat(),
                    now_dt.strftime("%Y-%m-%d"),
                ),
            )
            return int(cur.lastrowid)

    def get_face_sightings(self, location_id: Optional[str] = None, limit: int = 100) -> pd.DataFrame:
        where = "WHERE location_id = ?" if location_id else ""
        params: tuple[Any, ...] = (location_id, limit) if location_id else (limit,)
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM face_sightings {where} ORDER BY sighting_id DESC LIMIT ?",
                conn,
                params=params,
            )

    # ------------------------------------------------------------------
    # Location Capacity Alerts
    # ------------------------------------------------------------------
    def log_capacity_alert(
        self,
        location_id: str,
        location_name: str,
        density_level: str,
        current_crowd: int,
        max_capacity: int,
        occupancy_pct: float,
        message: str,
        sent_to_coordinators: int = 0,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO capacity_alerts
                (location_id, location_name, density_level, current_crowd, max_capacity,
                 occupancy_pct, message, sent_to_coordinators, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    location_id,
                    location_name,
                    density_level,
                    int(current_crowd),
                    int(max_capacity),
                    round(float(occupancy_pct), 1),
                    message,
                    int(sent_to_coordinators),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_capacity_alerts(self, only_unacked: bool = False, limit: int = 60) -> pd.DataFrame:
        where = "WHERE acknowledged = 0" if only_unacked else ""
        with self._connect() as conn:
            return pd.read_sql_query(
                f"SELECT * FROM capacity_alerts {where} ORDER BY cap_alert_id DESC LIMIT ?",
                conn,
                params=(limit,),
            )

    def acknowledge_capacity_alert(self, cap_alert_id: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE capacity_alerts SET acknowledged = 1, acked_at = ? WHERE cap_alert_id = ?",
                (now, int(cap_alert_id)),
            )

    def acknowledge_all_capacity_alerts(self) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE capacity_alerts SET acknowledged = 1, acked_at = ? WHERE acknowledged = 0",
                (now,),
            )

    def seed_locations_and_traffic_if_empty(self) -> None:
        """Seed multi-gate monitored locations and realistic historical IN/OUT traffic if empty."""
        with self._connect() as conn:
            loc_cnt = conn.execute("SELECT COUNT(*) FROM locations_capacity").fetchone()[0]
        if loc_cnt == 0:
            now = datetime.now(timezone.utc).isoformat()
            gates = [
                ("LOC-G1", "Main Gate North", "Z1", 60, "real_concourse_cctv.mp4", "horizontal", 0.52, 0, 12, 34, 18),
                ("LOC-G2", "Stage Front Entry", "Z2", 45, "festival_stage_surge.mp4", "horizontal", 0.50, 0, 8, 29, 9),
                ("LOC-G3", "East VIP Exit", "Z3", 50, "real_street_cctv.mp4", "vertical", 0.52, 0, 6, 18, 12),
                ("LOC-G4", "South Concourse", "Z6", 70, "railway_footbridge_rush.mp4", "horizontal", 0.55, 0, 10, 22, 14),
            ]
            for lid, name, zid, cap, src, orient, pos, inv, base, tin, tout in gates:
                self.upsert_location(
                    {
                        "location_id": lid,
                        "name": name,
                        "zone_id": zid,
                        "max_capacity": cap,
                        "camera_source": src,
                        "line_orientation": orient,
                        "line_pos": pos,
                        "invert_direction": inv,
                        "baseline_occupancy": base,
                        "total_in": tin,
                        "total_out": tout,
                        "camera_status": "READY",
                        "updated_at": now,
                    }
                )

        with self._connect() as conn:
            ev_cnt = conn.execute("SELECT COUNT(*) FROM crossing_events").fetchone()[0]
        if ev_cnt > 0:
            return

        rng = random.Random(108)
        now_dt = datetime.now(timezone.utc)
        gate_info = [
            ("LOC-G1", "Main Gate North"),
            ("LOC-G2", "Stage Front Entry"),
            ("LOC-G3", "East VIP Exit"),
            ("LOC-G4", "South Concourse"),
        ]
        # Diurnal curve peaks morning (9-11) and evening (17-20)
        hour_weights = {
            6: 2, 7: 4, 8: 8, 9: 14, 10: 15, 11: 11, 12: 9,
            13: 8, 14: 7, 15: 9, 16: 12, 17: 16, 18: 19, 19: 17, 20: 12, 21: 6, 22: 3,
        }
        rows: list[tuple[Any, ...]] = []
        for day_offset in range(13, -1, -1):
            d = now_dt - timedelta(days=day_offset)
            date_str = d.strftime("%Y-%m-%d")
            day_scale = 0.7 if day_offset > 6 else 1.0
            for hr, base_vol in hour_weights.items():
                if day_offset == 0 and hr > now_dt.hour:
                    continue
                n_in = max(1, int(base_vol * day_scale * rng.uniform(0.55, 1.05)))
                n_out = max(0, int(n_in * rng.uniform(0.65, 0.98)))
                for k in range(n_in):
                    lid, gname = rng.choice(gate_info)
                    ts = d.replace(hour=hr, minute=rng.randint(0, 59), second=rng.randint(0, 59))
                    rows.append(("seed_history", lid, gname, 1000 + k, "IN", "Anonymous", None, ts.isoformat(), hr, date_str, 1))
                for k in range(n_out):
                    lid, gname = rng.choice(gate_info)
                    ts = d.replace(hour=hr, minute=rng.randint(0, 59), second=rng.randint(0, 59))
                    rows.append(("seed_history", lid, gname, 5000 + k, "OUT", "Anonymous", None, ts.isoformat(), hr, date_str, 1))

        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO crossing_events
                (session_id, location_id, gate_name, track_id, direction, person_label,
                 face_id, event_ts, hour_bucket, date_bucket, is_seed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    # ------------------------------------------------------------------
    # Emergency Incidents (Smart Emergency Detection & PDF Reports)
    # ------------------------------------------------------------------
    def log_emergency_incident(
        self,
        session_id: str,
        incident_type: str,
        zone_id: str,
        zone_name: str,
        severity: str,
        density_before: float,
        density_during: float,
        count_before: int,
        count_during: int,
        risk_score: float,
        recommended_response: str,
        evacuation_route: str = "-",
        status: str = "ACTIVE",
        data_mode: str = "DEMO_MODE",
        detected_at: Optional[str] = None,
    ) -> int:
        ts = detected_at or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO emergency_incidents
                (session_id, incident_type, zone_id, zone_name, severity,
                 density_before, density_during, count_before, count_during,
                 risk_score, recommended_response, evacuation_route, status,
                 data_mode, detected_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    incident_type,
                    zone_id,
                    zone_name,
                    severity,
                    float(density_before),
                    float(density_during),
                    int(count_before),
                    int(count_during),
                    float(risk_score),
                    recommended_response,
                    evacuation_route,
                    status,
                    data_mode,
                    ts,
                    ts,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_emergency_incidents(
        self,
        status: Optional[str] = None,
        limit: int = 80,
    ) -> pd.DataFrame:
        with self._connect() as conn:
            if status:
                return pd.read_sql_query(
                    "SELECT * FROM emergency_incidents WHERE status = ? ORDER BY incident_id DESC LIMIT ?",
                    conn,
                    params=(status, limit),
                )
            return pd.read_sql_query(
                "SELECT * FROM emergency_incidents ORDER BY incident_id DESC LIMIT ?",
                conn,
                params=(limit,),
            )

    def update_incident_status(self, incident_id: int, new_status: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE emergency_incidents SET status = ?, updated_at = ? WHERE incident_id = ?",
                (new_status, ts, int(incident_id)),
            )

    def acknowledge_all_incidents(self) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "UPDATE emergency_incidents SET status = 'ACKNOWLEDGED', updated_at = ? WHERE status = 'ACTIVE'",
                (ts,),
            )

    # ------------------------------------------------------------------
    # Identity Management, Encrypted Biometrics, Consent & RBAC Auth
    # ------------------------------------------------------------------
    def get_auth_hash(self, role: str) -> Optional[str]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT password_hash FROM identity_auth_creds WHERE role = ?",
                (role.upper(),),
            ).fetchone()
            return str(row["password_hash"]) if row else None

    def set_auth_hash(self, role: str, password_hash: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO identity_auth_creds (role, password_hash, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(role) DO UPDATE SET password_hash = excluded.password_hash, updated_at = excluded.updated_at
                """,
                (role.upper(), password_hash, ts),
            )

    def upsert_person(self, rec: dict[str, Any]) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO persons
                (person_id, full_name, age, category, contact_info, entry_status,
                 registration_date, last_seen, total_visits, photo_path, is_demo, active,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(person_id) DO UPDATE SET
                    full_name = excluded.full_name,
                    age = excluded.age,
                    category = excluded.category,
                    contact_info = excluded.contact_info,
                    entry_status = excluded.entry_status,
                    photo_path = CASE WHEN excluded.photo_path != '' THEN excluded.photo_path ELSE persons.photo_path END,
                    active = excluded.active,
                    updated_at = excluded.updated_at
                """,
                (
                    rec["person_id"],
                    rec["full_name"],
                    rec.get("age"),
                    rec.get("category", "Visitor"),
                    rec.get("contact_info", ""),
                    rec.get("entry_status", "OUTSIDE"),
                    rec.get("registration_date", ts[:10]),
                    rec.get("last_seen"),
                    int(rec.get("total_visits", 0)),
                    rec.get("photo_path", ""),
                    int(rec.get("is_demo", 0)),
                    int(rec.get("active", 1)),
                    rec.get("created_at", ts),
                    ts,
                ),
            )

    def update_person_info(
        self,
        person_id: str,
        full_name: str,
        age: Optional[int],
        category: str,
        contact_info: str,
        entry_status: str,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE persons
                SET full_name = ?, age = ?, category = ?, contact_info = ?, entry_status = ?, updated_at = ?
                WHERE person_id = ?
                """,
                (full_name.strip(), age, category.strip(), contact_info.strip(), entry_status.strip(), ts, person_id),
            )

    def upsert_face_profile(
        self,
        person_id: str,
        embedding_enc: str,
        embedding_dim: int,
        model_name: str = "SFace-2021dec",
        encryption_scheme: str = "fernet-aes128-hmac-sha256",
        consent_active: int = 1,
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO face_profiles
                (person_id, embedding_enc, embedding_dim, model_name, encryption_scheme, consent_active, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(person_id) DO UPDATE SET
                    embedding_enc = excluded.embedding_enc,
                    embedding_dim = excluded.embedding_dim,
                    model_name = excluded.model_name,
                    encryption_scheme = excluded.encryption_scheme,
                    consent_active = excluded.consent_active,
                    updated_at = excluded.updated_at
                """,
                (person_id, embedding_enc, int(embedding_dim), model_name, encryption_scheme, int(consent_active), ts, ts),
            )

    def record_consent(
        self,
        person_id: str,
        consent_status: str = "GRANTED",
        consent_note: str = "",
        recorded_by: str = "ADMIN",
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO consent_records (person_id, consent_status, consent_note, recorded_by, recorded_at, withdrawn_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    consent_status,
                    consent_note,
                    recorded_by,
                    ts,
                    ts if consent_status == "WITHDRAWN" else None,
                ),
            )

    def list_persons(self, only_active: bool = True, category: Optional[str] = None) -> pd.DataFrame:
        sql = """
            SELECT p.*,
                   CASE WHEN fp.profile_id IS NOT NULL AND fp.consent_active = 1 THEN 1 ELSE 0 END AS has_biometric,
                   fp.encryption_scheme,
                   fp.model_name
            FROM persons p
            LEFT JOIN face_profiles fp ON fp.person_id = p.person_id
            WHERE 1=1
        """
        params: list[Any] = []
        if only_active:
            sql += " AND p.active = 1"
        if category and category != "ALL":
            sql += " AND p.category = ?"
            params.append(category)
        sql += " ORDER BY p.person_id ASC"
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def list_active_face_profiles(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT p.person_id, p.full_name, p.category, p.entry_status, p.photo_path,
                       fp.embedding_enc, fp.embedding_dim, fp.model_name, fp.encryption_scheme
                FROM persons p
                INNER JOIN face_profiles fp ON fp.person_id = p.person_id
                WHERE p.active = 1 AND fp.consent_active = 1
                """,
                conn,
            )

    def search_persons(self, query: str) -> pd.DataFrame:
        q = f"%{query.strip()}%"
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT p.*,
                       CASE WHEN fp.profile_id IS NOT NULL AND fp.consent_active = 1 THEN 1 ELSE 0 END AS has_biometric
                FROM persons p
                LEFT JOIN face_profiles fp ON fp.person_id = p.person_id
                WHERE p.active = 1 AND (p.person_id LIKE ? OR p.full_name LIKE ? OR p.category LIKE ?)
                ORDER BY p.person_id ASC
                """,
                conn,
                params=(q, q, q),
            )

    def get_person_full_profile(self, person_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT p.*,
                       CASE WHEN fp.profile_id IS NOT NULL AND fp.consent_active = 1 THEN 1 ELSE 0 END AS has_biometric,
                       fp.encryption_scheme, fp.model_name
                FROM persons p
                LEFT JOIN face_profiles fp ON fp.person_id = p.person_id
                WHERE p.person_id = ?
                """,
                (person_id,),
            ).fetchone()
            if not row:
                return None
            profile = dict(row)
            first_rec = conn.execute(
                "SELECT MIN(ts_iso) AS first_seen, MAX(ts_iso) AS last_seen FROM recognition_logs WHERE person_id = ?",
                (person_id,),
            ).fetchone()
            profile["first_detection"] = first_rec["first_seen"] if first_rec else None
            profile["last_detection"] = first_rec["last_seen"] if first_rec else profile.get("last_seen")
            profile["entry_exit_history"] = pd.read_sql_query(
                "SELECT direction, gate_id, camera_id, confidence, ts_iso FROM entry_exit_logs WHERE person_id = ? ORDER BY event_id DESC LIMIT 40",
                conn,
                params=(person_id,),
            )
            profile["recognition_history"] = pd.read_sql_query(
                "SELECT status, confidence, camera_id, track_id, ts_iso FROM recognition_logs WHERE person_id = ? ORDER BY log_id DESC LIMIT 40",
                conn,
                params=(person_id,),
            )
            profile["consent_history"] = pd.read_sql_query(
                "SELECT consent_status, consent_note, recorded_by, recorded_at, withdrawn_at FROM consent_records WHERE person_id = ? ORDER BY consent_id DESC LIMIT 10",
                conn,
                params=(person_id,),
            )
            return profile

    def revoke_consent_and_delete_biometrics(self, person_id: str, recorded_by: str = "ADMIN", delete_person: bool = True) -> Optional[str]:
        """Withdraw consent, erase encrypted biometric embedding immediately, and optionally delete profile."""
        ts = datetime.now(timezone.utc).isoformat()
        photo_path: Optional[str] = None
        with self._connect() as conn:
            row = conn.execute("SELECT photo_path FROM persons WHERE person_id = ?", (person_id,)).fetchone()
            if row and row["photo_path"]:
                photo_path = str(row["photo_path"])
            conn.execute("DELETE FROM face_profiles WHERE person_id = ?", (person_id,))
            conn.execute(
                """
                INSERT INTO consent_records (person_id, consent_status, consent_note, recorded_by, recorded_at, withdrawn_at)
                VALUES (?, 'WITHDRAWN', 'Consent withdrawn and biometric template permanently erased', ?, ?, ?)
                """,
                (person_id, recorded_by, ts, ts),
            )
            if delete_person:
                conn.execute("DELETE FROM entry_exit_logs WHERE person_id = ?", (person_id,))
                conn.execute("DELETE FROM visitor_tracking WHERE person_id = ?", (person_id,))
                conn.execute("DELETE FROM recognition_logs WHERE person_id = ?", (person_id,))
                conn.execute("DELETE FROM persons WHERE person_id = ?", (person_id,))
            else:
                conn.execute("UPDATE persons SET active = 0, photo_path = '', updated_at = ? WHERE person_id = ?", (ts, person_id))
        return photo_path

    def log_recognition_event(
        self,
        person_id: Optional[str],
        recognized_name: str,
        status: str,
        confidence: float,
        camera_id: str = "CAM-ID-01",
        track_id: str = "",
        is_demo: int = 0,
        ts_iso: Optional[str] = None,
    ) -> int:
        now_dt = datetime.fromisoformat(ts_iso) if ts_iso else datetime.now(timezone.utc)
        ts_s = now_dt.isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO recognition_logs
                (person_id, recognized_name, status, confidence, camera_id, track_id, ts_iso, date_bucket, hour_bucket, is_demo)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    recognized_name,
                    status,
                    round(float(confidence), 3),
                    camera_id,
                    track_id,
                    ts_s,
                    now_dt.strftime("%Y-%m-%d"),
                    int(now_dt.hour),
                    int(is_demo),
                ),
            )
            if person_id and status == "RECOGNIZED":
                conn.execute(
                    "UPDATE persons SET last_seen = ?, updated_at = ? WHERE person_id = ?",
                    (ts_s, ts_s, person_id),
                )
            return int(cur.lastrowid or 0)

    def upsert_visitor_track(
        self,
        person_id: Optional[str],
        track_id: str,
        camera_id: str = "CAM-ID-01",
        ts_iso: Optional[str] = None,
        increment_visits: bool = True,
    ) -> bool:
        """Track unique visitors with deduplication. Returns True ONLY if this is a new visitor record today."""
        now_dt = datetime.fromisoformat(ts_iso) if ts_iso else datetime.now(timezone.utc)
        ts_s = now_dt.isoformat()
        date_b = now_dt.strftime("%Y-%m-%d")
        with self._connect() as conn:
            if person_id:
                existing = conn.execute(
                    "SELECT visit_id FROM visitor_tracking WHERE person_id = ? AND date_bucket = ? AND status = 'ACTIVE' ORDER BY visit_id DESC LIMIT 1",
                    (person_id, date_b),
                ).fetchone()
            else:
                existing = conn.execute(
                    "SELECT visit_id FROM visitor_tracking WHERE track_id = ? AND date_bucket = ? AND status = 'ACTIVE' ORDER BY visit_id DESC LIMIT 1",
                    (track_id, date_b),
                ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE visitor_tracking SET last_seen = ?, frame_hits = frame_hits + 1 WHERE visit_id = ?",
                    (ts_s, int(existing["visit_id"])),
                )
                return False
            conn.execute(
                """
                INSERT INTO visitor_tracking (person_id, track_id, camera_id, first_seen, last_seen, frame_hits, status, date_bucket)
                VALUES (?, ?, ?, ?, ?, 1, 'ACTIVE', ?)
                """,
                (person_id, track_id, camera_id, ts_s, ts_s, date_b),
            )
            if person_id and increment_visits:
                conn.execute(
                    "UPDATE persons SET total_visits = total_visits + 1, last_seen = ?, updated_at = ? WHERE person_id = ?",
                    (ts_s, ts_s, person_id),
                )
            return True

    def log_entry_exit(
        self,
        person_id: str,
        full_name: str,
        direction: str,
        gate_id: str = "LOC-G1",
        camera_id: str = "CAM-ID-01",
        confidence: float = 0.0,
        ts_iso: Optional[str] = None,
        update_status: bool = True,
    ) -> int:
        now_dt = datetime.fromisoformat(ts_iso) if ts_iso else datetime.now(timezone.utc)
        ts_s = now_dt.isoformat()
        d = direction.upper()
        new_entry_status = "INSIDE" if d == "IN" else "OUTSIDE"
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO entry_exit_logs (person_id, full_name, direction, gate_id, camera_id, confidence, ts_iso, date_bucket)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (person_id, full_name, d, gate_id, camera_id, round(float(confidence), 3), ts_s, now_dt.strftime("%Y-%m-%d")),
            )
            if update_status:
                conn.execute(
                    "UPDATE persons SET entry_status = ?, last_seen = ?, updated_at = ? WHERE person_id = ?",
                    (new_entry_status, ts_s, ts_s, person_id),
                )
            return int(cur.lastrowid or 0)

    def get_recognition_cameras(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT camera_id FROM recognition_logs WHERE camera_id IS NOT NULL ORDER BY camera_id ASC"
            ).fetchall()
            return [str(r[0]) for r in rows if r[0]]

    def get_recognition_logs(
        self,
        status: Optional[str] = None,
        camera_id: Optional[str] = None,
        limit: int = 120,
    ) -> pd.DataFrame:
        sql = "SELECT log_id, ts_iso, person_id, recognized_name, status, confidence, camera_id, track_id, is_demo FROM recognition_logs WHERE 1=1"
        params: list[Any] = []
        if status and status != "ALL":
            sql += " AND status = ?"
            params.append(status)
        if camera_id and camera_id != "ALL":
            sql += " AND camera_id = ?"
            params.append(camera_id)
        sql += " ORDER BY log_id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def get_recognition_analytics(self) -> dict[str, Any]:
        with self._connect() as conn:
            tot_rec = conn.execute("SELECT COUNT(*) FROM recognition_logs WHERE status = 'RECOGNIZED'").fetchone()[0]
            tot_unk = conn.execute("SELECT COUNT(*) FROM recognition_logs WHERE status = 'UNKNOWN'").fetchone()[0]
            uniq_reg = conn.execute("SELECT COUNT(DISTINCT person_id) FROM recognition_logs WHERE status = 'RECOGNIZED' AND person_id IS NOT NULL").fetchone()[0]
            uniq_vis = conn.execute("SELECT COUNT(*) FROM visitor_tracking").fetchone()[0]
            inside_cnt = conn.execute("SELECT COUNT(*) FROM persons WHERE active = 1 AND entry_status = 'INSIDE'").fetchone()[0]
            reg_total = conn.execute("SELECT COUNT(*) FROM persons WHERE active = 1").fetchone()[0]
            top_df = pd.read_sql_query(
                """
                SELECT r.person_id, r.recognized_name AS full_name, COALESCE(p.category, 'Visitor') AS category,
                       COUNT(*) AS detections, ROUND(AVG(r.confidence), 3) AS avg_conf
                FROM recognition_logs r
                LEFT JOIN persons p ON p.person_id = r.person_id
                WHERE r.status = 'RECOGNIZED' AND r.person_id IS NOT NULL
                GROUP BY r.person_id, r.recognized_name, p.category
                ORDER BY detections DESC
                LIMIT 10
                """,
                conn,
            )
            daily_df = pd.read_sql_query(
                """
                SELECT date_bucket,
                       SUM(CASE WHEN status = 'RECOGNIZED' THEN 1 ELSE 0 END) AS recognized,
                       SUM(CASE WHEN status = 'UNKNOWN' THEN 1 ELSE 0 END) AS unknown
                FROM recognition_logs
                GROUP BY date_bucket
                ORDER BY date_bucket ASC
                """,
                conn,
            )
            cat_df = pd.read_sql_query(
                "SELECT category, COUNT(*) AS count FROM persons WHERE active = 1 GROUP BY category ORDER BY count DESC",
                conn,
            )
        return {
            "total_recognized": int(tot_rec),
            "unknown_detections": int(tot_unk),
            "unique_recognized": int(uniq_reg),
            "unique_visitors": int(uniq_vis),
            "currently_inside": int(inside_cnt),
            "registered_total": int(reg_total),
            "top_participants": top_df,
            "daily_stats": daily_df,
            "categories": cat_df,
        }

    # ------------------------------------------------------------------
    # Abandoned / Unattended Object Alerts
    # ------------------------------------------------------------------
    def log_abandoned_object_alert(self, rec: dict[str, Any]) -> int:
        ts = rec.get("detected_at") or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO abandoned_object_alerts
                (camera_id, zone_id, object_category, track_id, stationary_sec, unattended_sec,
                 nearest_person_px, confidence, status, review_note, reviewed_by, data_mode, detected_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(rec["camera_id"]),
                    str(rec.get("zone_id", "")),
                    str(rec["object_category"]),
                    str(rec.get("track_id", "")),
                    float(rec.get("stationary_sec", 0.0)),
                    float(rec.get("unattended_sec", 0.0)),
                    float(rec.get("nearest_person_px", 0.0)),
                    float(rec.get("confidence", 0.0)),
                    str(rec.get("status", "PENDING_REVIEW")),
                    str(rec.get("review_note", "Potentially unattended item — human verification required")),
                    str(rec.get("reviewed_by", "")),
                    str(rec.get("data_mode", "LIVE_DATA")),
                    ts,
                    ts,
                ),
            )
            return int(cur.lastrowid or 0)

    def get_abandoned_object_alerts(self, status: Optional[str] = None, limit: int = 80) -> pd.DataFrame:
        sql = "SELECT * FROM abandoned_object_alerts"
        params: list[Any] = []
        if status and status != "ALL":
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY alert_id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def update_abandoned_object_status(
        self,
        alert_id: int,
        status: str,
        review_note: str = "",
        reviewed_by: str = "Security Operator",
    ) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE abandoned_object_alerts
                SET status = ?, review_note = ?, reviewed_by = ?, updated_at = ?
                WHERE alert_id = ?
                """,
                (status.upper(), review_note.strip(), reviewed_by.strip(), ts, int(alert_id)),
            )

    # ------------------------------------------------------------------
    # Camera Health & Disconnection Alerts
    # ------------------------------------------------------------------
    def log_camera_health_event(
        self,
        camera_id: str,
        status: str,
        message: str,
        location_id: str = "",
        zone_id: str = "",
        severity: str = "HIGH",
        data_mode: str = "LIVE_DATA",
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        st_u = status.upper()
        with self._connect() as conn:
            if st_u == "ONLINE":
                conn.execute(
                    "UPDATE camera_health_events SET resolved = 1, acknowledged = 1 WHERE camera_id = ? AND status = 'OFFLINE' AND resolved = 0",
                    (camera_id,),
                )
            cur = conn.execute(
                """
                INSERT INTO camera_health_events
                (camera_id, location_id, zone_id, status, severity, message, acknowledged, resolved, data_mode, ts_iso)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (camera_id, location_id, zone_id, st_u, severity.upper(), message, 1 if st_u == "ONLINE" else 0, data_mode, ts),
            )
            return int(cur.lastrowid or 0)

    def get_camera_health_events(self, only_unresolved: bool = False, limit: int = 80) -> pd.DataFrame:
        sql = "SELECT * FROM camera_health_events"
        params: list[Any] = []
        if only_unresolved:
            sql += " WHERE resolved = 0"
        sql += " ORDER BY event_id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def acknowledge_camera_event(self, event_id: int, resolved: bool = False) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE camera_health_events SET acknowledged = 1, resolved = ? WHERE event_id = ?",
                (1 if resolved else 0, int(event_id)),
            )

    # ------------------------------------------------------------------
    # ML Prediction Model Run History
    # ------------------------------------------------------------------
    def log_prediction_model_run(
        self,
        model_name: str,
        dataset_source: str,
        samples_used: int,
        mae: float,
        rmse: float,
        r2: float,
        horizon_min: int,
        metrics: dict[str, Any],
    ) -> int:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO prediction_model_runs
                (model_name, dataset_source, samples_used, mae, rmse, r2, horizon_min, metrics_json, trained_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (model_name, dataset_source, int(samples_used), float(mae), float(rmse), float(r2), int(horizon_min), json.dumps(metrics), ts),
            )
            return int(cur.lastrowid or 0)

    def get_prediction_model_runs(self, limit: int = 20) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM prediction_model_runs ORDER BY run_id DESC LIMIT ?",
                conn,
                params=(int(limit),),
            )

    def get_unified_incident_records(self, limit: int = 120) -> pd.DataFrame:
        """Merge emergency incidents, abandoned object alerts, and camera offline events into one timeline."""
        rows: list[dict[str, Any]] = []
        em_df = self.get_emergency_incidents(limit=limit)
        if not em_df.empty:
            for _, r in em_df.iterrows():
                rows.append(
                    {
                        "timestamp": str(r.get("detected_at", "")),
                        "category": "EMERGENCY",
                        "type": str(r.get("incident_type", "")),
                        "location": f"{r.get('zone_name', '')} ({r.get('zone_id', '')})",
                        "severity": str(r.get("severity", "WARNING")),
                        "status": str(r.get("status", "ACTIVE")),
                        "data_mode": str(r.get("data_mode", "DEMO_MODE")),
                        "summary": str(r.get("recommended_response", ""))[:140],
                    }
                )
        ab_df = self.get_abandoned_object_alerts(limit=limit)
        if not ab_df.empty:
            for _, r in ab_df.iterrows():
                rows.append(
                    {
                        "timestamp": str(r.get("detected_at", "")),
                        "category": "UNATTENDED_OBJECT",
                        "type": str(r.get("object_category", "Item")),
                        "location": f"{r.get('camera_id', '')} ({r.get('zone_id', '')})",
                        "severity": "WARNING",
                        "status": str(r.get("status", "PENDING_REVIEW")),
                        "data_mode": str(r.get("data_mode", "DEMO_MODE")),
                        "summary": f"Stationary {float(r.get('unattended_sec', 0)):.0f}s — {r.get('review_note', '')}"[:140],
                    }
                )
        ch_df = self.get_camera_health_events(limit=limit)
        if not ch_df.empty:
            for _, r in ch_df.iterrows():
                rows.append(
                    {
                        "timestamp": str(r.get("ts_iso", "")),
                        "category": "CAMERA_HEALTH",
                        "type": f"CAMERA_{r.get('status', 'OFFLINE')}",
                        "location": f"{r.get('camera_id', '')} ({r.get('zone_id', '')})",
                        "severity": str(r.get("severity", "HIGH")),
                        "status": "RESOLVED" if int(r.get("resolved", 0)) == 1 else ("ACK" if int(r.get("acknowledged", 0)) == 1 else "ACTIVE"),
                        "data_mode": str(r.get("data_mode", "DEMO_MODE")),
                        "summary": str(r.get("message", ""))[:140],
                    }
                )
        if not rows:
            return pd.DataFrame(columns=["timestamp", "category", "type", "location", "severity", "status", "data_mode", "summary"])
        df = pd.DataFrame(rows).sort_values("timestamp", ascending=False).head(limit).reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # Mobile Field Cameras & Citizen/Coordinator Blind-Spot Reports
    # ------------------------------------------------------------------
    def upsert_mobile_camera(self, rec: dict[str, Any]) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO mobile_cameras
                (cam_id, label, zone_id, area_description, reporter_name, reporter_role,
                 est_area_m2, lat, lon, stream_url, active, last_report_at, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(cam_id) DO UPDATE SET
                    label = excluded.label,
                    zone_id = excluded.zone_id,
                    area_description = excluded.area_description,
                    reporter_name = excluded.reporter_name,
                    reporter_role = excluded.reporter_role,
                    est_area_m2 = excluded.est_area_m2,
                    lat = excluded.lat,
                    lon = excluded.lon,
                    stream_url = excluded.stream_url,
                    active = excluded.active
                """,
                (
                    str(rec["cam_id"]),
                    str(rec["label"]),
                    str(rec["zone_id"]),
                    str(rec.get("area_description", "")),
                    str(rec.get("reporter_name", "Citizen Reporter")),
                    str(rec.get("reporter_role", "CITIZEN")).upper(),
                    float(rec.get("est_area_m2", 25.0)),
                    rec.get("lat"),
                    rec.get("lon"),
                    str(rec.get("stream_url", "")),
                    int(rec.get("active", 1)),
                    rec.get("last_report_at"),
                    rec.get("created_at", ts),
                ),
            )

    def list_mobile_cameras(self, only_active: bool = True, zone_id: Optional[str] = None) -> pd.DataFrame:
        sql = "SELECT * FROM mobile_cameras WHERE 1=1"
        params: list[Any] = []
        if only_active:
            sql += " AND active = 1"
        if zone_id and zone_id != "ALL":
            sql += " AND zone_id = ?"
            params.append(zone_id)
        sql += " ORDER BY COALESCE(last_report_at, created_at) DESC"
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def delete_mobile_camera(self, cam_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM mobile_cameras WHERE cam_id = ?", (cam_id,))

    def log_blind_spot_report(self, rec: dict[str, Any]) -> int:
        ts = rec.get("ts_iso") or datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO blind_spot_reports
                (cam_id, zone_id, area_label, reporter_name, reporter_role, media_type,
                 people_count, peak_count, frames_analyzed, est_area_m2, density_ppm2,
                 safety_score, safety_level, risk_flag, note, detector_backend, image_path,
                 dispatch_sent, ts_iso)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(rec["cam_id"]),
                    str(rec["zone_id"]),
                    str(rec["area_label"]),
                    str(rec.get("reporter_name", "Anonymous Reporter")),
                    str(rec.get("reporter_role", "CITIZEN")).upper(),
                    str(rec["media_type"]),
                    int(rec.get("people_count", 0)),
                    int(rec.get("peak_count", 0)),
                    int(rec.get("frames_analyzed", 1)),
                    float(rec.get("est_area_m2", 25.0)),
                    float(rec.get("density_ppm2", 0.0)),
                    float(rec.get("safety_score", 100.0)),
                    str(rec.get("safety_level", "Safe")),
                    str(rec.get("risk_flag", "NONE")),
                    str(rec.get("note", "")),
                    str(rec.get("detector_backend", "opencv_hog_anon")),
                    str(rec.get("image_path", "")),
                    int(rec.get("dispatch_sent", 0)),
                    ts,
                ),
            )
            conn.execute("UPDATE mobile_cameras SET last_report_at = ? WHERE cam_id = ?", (ts, str(rec["cam_id"])))
            return int(cur.lastrowid or 0)

    def list_blind_spot_reports(self, zone_id: Optional[str] = None, limit: int = 50) -> pd.DataFrame:
        sql = "SELECT * FROM blind_spot_reports WHERE 1=1"
        params: list[Any] = []
        if zone_id and zone_id != "ALL":
            sql += " AND zone_id = ?"
            params.append(zone_id)
        sql += " ORDER BY report_id DESC LIMIT ?"
        params.append(int(limit))
        with self._connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)

    def delete_blind_spot_report(self, report_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM blind_spot_reports WHERE report_id = ?", (int(report_id),))


