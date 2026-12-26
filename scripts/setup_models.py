"""Model setup helper for CrowdPulse (anonymous crowd detection via YOLOv8n)."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import MODELS_DIR, YOLO_MODEL_NAME


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Models directory ready at {MODELS_DIR}")
    print(f"[INFO] Active anonymous person detector: {YOLO_MODEL_NAME}")
    print("[INFO] YOLOv8n weights auto-download automatically on first run via Ultralytics.")


if __name__ == "__main__":
    main()
