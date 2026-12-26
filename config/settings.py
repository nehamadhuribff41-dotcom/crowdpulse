"""Global configuration constants, safety thresholds, and visual tokens for CrowdPulse."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLES_DIR = DATA_DIR / "samples"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
MODELS_DIR = DATA_DIR / "models"
KAGGLE_DIR = DATA_DIR / "kaggle"
REPORTS_DIR = BASE_DIR / "reports"

for _d in (DATA_DIR, SAMPLES_DIR, UPLOADS_DIR, OUTPUTS_DIR, MODELS_DIR, KAGGLE_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CUSTOM_YOLO_MODEL_PATH = MODELS_DIR / "crowdpulse_kaggle_yolov8n.pt"
SHANGHAITECH_YOLO_MODEL_PATH = MODELS_DIR / "crowdpulse_shanghaitech_yolov8n.pt"
MALL_CALIBRATOR_PATH = MODELS_DIR / "mall_count_calibrator.joblib"
TRAINING_REPORT_PATH = REPORTS_DIR / "kaggle_training_report.json"
EXTERNAL_REPORT_PATH = REPORTS_DIR / "external_datasets_report.json"
DB_PATH = Path(os.getenv("CROWDPULSE_DB_PATH", str(DATA_DIR / "crowdpulse.db")))
YOLO_MODEL_NAME = os.getenv("CROWDPULSE_YOLO_MODEL", "yolov8n.pt")
ALERT_WEBHOOK_URL = os.getenv("CROWDPULSE_ALERT_WEBHOOK_URL", "")
DEFAULT_RTSP_URL = os.getenv("CROWDPULSE_DEFAULT_RTSP_URL", "")

# Video processing defaults
FRAME_WIDTH = 960
FRAME_HEIGHT = 540
DEFAULT_FPS = 15

# Fruin's Level of Service (LOS) crowd density thresholds (people / m^2)
LOS_LEVELS = [
    ("A", 0.0, 0.5, "Free Flow", "#10B981"),
    ("B", 0.5, 1.0, "Minor Conflict", "#34D399"),
    ("C", 1.0, 1.5, "Restricted Flow", "#FBBF24"),
    ("D", 1.5, 2.0, "Severely Restricted", "#F59E0B"),
    ("E", 2.0, 4.0, "Dense / Unstable", "#F97316"),
    ("F", 4.0, 99.0, "Critical Crush Risk", "#EF4444"),
]

# Risk score bands (0-100)
RISK_BANDS = {
    "SAFE": (0.0, 35.0, "#10B981"),
    "WATCH": (35.0, 60.0, "#FBBF24"),
    "WARNING": (60.0, 80.0, "#F97316"),
    "CRITICAL": (80.0, 100.0, "#EF4444"),
}

# Risk scoring weights (sum to 1.0) — physical density & pressure dominate so sparse zones stay SAFE
RISK_WEIGHTS = {
    "density": 0.45,
    "pressure": 0.20,
    "inflow": 0.12,
    "chaos": 0.09,
    "stagnation": 0.08,
    "anomaly": 0.06,
}

# Alerting thresholds & hysteresis (aligned 1:1 with RISK_BANDS, tuned to prevent alert spam)
DEFAULT_WATCH_THRESHOLD = 35.0
DEFAULT_WARNING_THRESHOLD = 60.0
DEFAULT_CRITICAL_THRESHOLD = 80.0
ALERT_COOLDOWN_SECONDS = 60.0
HYSTERESIS_MARGIN = 10.0

# Theme palette (Dark tactical command center)
THEME = {
    "bg": "#070B14",
    "surface": "#0F172A",
    "surface_alt": "#131C31",
    "border": "#1E293B",
    "text": "#E2E8F0",
    "muted": "#94A3B8",
    "cyan": "#00E5FF",
    "blue": "#3B82F6",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "orange": "#F97316",
    "red": "#EF4444",
    "violet": "#8B5CF6",
}


def get_los_info(density_ppm2: float) -> tuple[str, str, str]:
    """Return (grade, label, hex_color) for a given density in people/m^2."""
    for grade, low, high, label, color in LOS_LEVELS:
        if low <= density_ppm2 < high:
            return grade, label, color
    return "F", "Critical Crush Risk", "#EF4444"


def get_risk_level(
    score: float,
    watch_threshold: float = DEFAULT_WATCH_THRESHOLD,
    warning_threshold: float = DEFAULT_WARNING_THRESHOLD,
    critical_threshold: float = DEFAULT_CRITICAL_THRESHOLD,
) -> tuple[str, str]:
    """Return (level_name, hex_color) for a composite risk score (0-100)."""
    s = max(0.0, min(100.0, float(score)))
    if s >= critical_threshold:
        return "CRITICAL", RISK_BANDS["CRITICAL"][2]
    if s >= warning_threshold:
        return "WARNING", RISK_BANDS["WARNING"][2]
    if s >= watch_threshold:
        return "WATCH", RISK_BANDS["WATCH"][2]
    return "SAFE", RISK_BANDS["SAFE"][2]
