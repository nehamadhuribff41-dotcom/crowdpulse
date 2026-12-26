# CrowdPulse — AI-Powered Predictive Crowd Intelligence & Disaster Prevention System

CrowdPulse is a real-time crowd monitoring, disaster prevention, **automatic anonymous IN/OUT people counting**, **mobile field blind-spot reporting**, and **zone coordinator alerting** platform built with **Python, YOLOv8, ByteTrack, OpenCV, Scikit-Learn, NetworkX, Streamlit, Plotly, and SQLite**.

## Key Features (9 Interactive Tabs)

1. **📡 Live Command Center:** Real-time crowd detection & tracking (`YOLOv8n + ByteTrack`, `Overhead Blob`, `OpenCV MOG2`, or live simulation), Turbo KDE density heatmaps, Fruin LOS A–F grading, velocity vectors, motion trails, and zone risk HUD overlays.
2. **📸 Mobile Field Camera:** Citizen/coordinator mobile blind-spot reporting (`?view=mobile`), live HTTPS camera capture, photo/video upload, anonymous person detection, density heatmap overlay, and automatic coordinator escalation.
3. **👥 Automatic People Counter:**
   - **Automatic Anonymous Bi-Directional IN/OUT Counting:** Virtual tripwire with hysteresis dead-band (`±10 px`), zero duplicate counts per track, and `Current Crowd = Baseline + Total Entries − Total Exits`.
   - **Multi-Location Gates & Capacity Alerts:** `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` density levels, emergency warning banner, and automatic coordinator notifications on breach.
   - **Hourly / Daily / Weekly Analytics & Peak Crowd Hours:** Interactive Plotly charts + CSV export + browser-playable H.264 MP4 export.
   - **100% Anonymous Privacy Mode:** Zero face detection, facial embeddings, or personal identity storage.
4. **🤖 Safety, Objects & AI Assistant:** Abandoned object detection with human review, camera health alerts, unified incident feed, JSON API, and data-grounded emergency assistant.
5. **📈 Predictive Risks & Alerts:** Short- and medium-horizon (`+5/+15/+30/+60m`) Ridge/RandomForest/GradientBoosting forecasts with confidence bands, risk decomposition radar, hysteresis-based alert log, and downloadable HTML/PDF incident reports.
6. **🧭 Smart Routing & Actions:** `NetworkX` risk-weighted Dijkstra evacuation/diversion routing with live gate-closure simulation and prioritized action playbooks (`P1`/`P2`/`P3`).
7. **📱 Zone Coordinators:** Register 2–8 coordinator devices per zone (`In-App Pager`, zero-key **ntfy** mobile push, `HTTP Webhook`, optional `SMS Gateway` / `Telegram`). Automatically sends targeted alerts on zone condition changes and **`ALL_CLEAR`** stand-down messages after warnings clear.
8. **🧪 What-If Digital Twin:** Vectorized NumPy Helbing-inspired crowd dynamics simulator (100–10,000 pax) comparing Baseline vs. Mitigation strategies side-by-side.
9. **🗂️ Historical Analytics:** Full SQLite session, zone metric, alert, and saved simulation archive with CSV export and crowd dataset benchmarks.

## Quick Start (Run Locally)

```bash
git clone <your-repo-url>
cd crowdpulse
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python scripts/setup_models.py        # Verifies models directory & YOLOv8n setup
python scripts/generate_samples.py    # Generates sample CCTV MP4s & seeds DB
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser once Streamlit starts.

## Optional Configuration

Copy `.env.example` to `.env` if you want to enable optional outbound alert integrations (no API keys are required to run CrowdPulse locally or use `ntfy` mobile push):

- `CROWDPULSE_ALERT_WEBHOOK_URL` — global alert webhook
- `CROWDPULSE_SMS_WEBHOOK_URL` — HTTP SMS gateway for coordinator phone numbers
- `CROWDPULSE_TELEGRAM_BOT_TOKEN` — Telegram bot token (use each coordinator's `chat_id` as endpoint)
- `CROWDPULSE_DEFAULT_RTSP_URL` — default RTSP/HTTP camera stream

## Kaggle Datasets & Trained Models

Reproducibly download both public Kaggle crowd datasets, fine-tune **YOLOv8n** for dense crowd/head detection, and train/evaluate the **CCTV crowd-count calibrator** (`Ridge`, `Random Forest`, `Gradient Boosting` vs raw `YOLOv8n`):

```bash
python scripts/train_kaggle_models.py --yolo-epochs 8 --yolo-imgsz 416 --mall-stride 4
```

| Model | Kaggle Dataset | Split | Baseline → Trained |
| :--- | :--- | :--- | :--- |
| **YOLOv8n Crowd Head Detector** (`data/models/crowdpulse_kaggle_yolov8n.pt`) | `masum1834e/public-transport-crowd-counting` (285 imgs, 8,310 boxes) | Leak-free grouped 228/57 (48 val groups) | `mAP@50`: `0.001 → 0.549` · Count MAE: `16.98 → 5.02` (−70.4%) |
| **Ridge Crowd-Count Calibrator** (`data/models/mall_count_calibrator.joblib`) | `chaozhuang/mall-dataset` (2,000 CCTV frames, 62,315 pedestrians) | Strict chronological (1–1400 / 1401–1700 / 1701–2000) | Test MAE: `14.04 → 2.35` (−83.3%) · `R²`: `−8.234 → 0.635` · MAPE: `7.28%` |
| **YOLOv8n ShanghaiTech FT** (`data/models/crowdpulse_shanghaitech_yolov8n.pt`) | ShanghaiTech Part B (240 train / 80 val street CCTV) | 80 held-out eval images | Test MAE: `121.45 → 32.84` (`R²`: `−1.27 → 0.65`) · 16-img re-check: `29.81` vs `124.75` COCO |
| **RF Count Calibrator** (`data/models/shanghaitech_count_calibrator.joblib`) | ShanghaiTech Part A+B (360 train / 180 test) | Part B held-out CCTV | Part B MAE: `31.24` · `R²`: `0.691` |
| **Forecast Engine (`GradientBoostingRegressor`)** | App telemetry / seasonal backfill (479 samples) | Time-series holdout | MAE: `10.46` · RMSE: `12.99` · `R²`: `0.923` (`RandomForest`: `10.97` / `0.916`) |

Full machine-readable metrics live in [`reports/kaggle_training_report.json`](reports/kaggle_training_report.json) and [`reports/external_datasets_report.json`](reports/external_datasets_report.json) and render automatically in the **Historical Analytics** tab (raw downloaded datasets, zip archives, and duplicate clips are excluded after training).

## Tests

```bash
pytest -v tests/test_core.py
```
