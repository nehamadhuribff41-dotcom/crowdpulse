"""Download OpenCV Zoo YuNet & SFace ONNX models for CrowdPulse face detection/recognition."""

from __future__ import annotations

from pathlib import Path
import sys
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.settings import MODELS_DIR, SFACE_MODEL_PATH, YUNET_MODEL_PATH

MODELS = [
    (
        YUNET_MODEL_PATH,
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "YuNet Face Detector (~228 KB)",
    ),
    (
        SFACE_MODEL_PATH,
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "SFace Face Recognizer (~37 MB)",
    ),
]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for dest, url, label in MODELS:
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"[OK] {label} already exists at {dest}")
            continue
        print(f"[DOWNLOADING] {label}...")
        urllib.request.urlretrieve(url, str(dest))
        print(f"[DONE] Saved {dest} ({dest.stat().st_size // 1024} KB)")
    print("\nNote: YOLOv8n (yolov8n.pt) auto-downloads automatically on first run via Ultralytics.")


if __name__ == "__main__":
    main()
