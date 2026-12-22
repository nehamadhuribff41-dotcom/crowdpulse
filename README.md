# CrowdPulse — AI-Powered Predictive Crowd Intelligence & Disaster Prevention System

CrowdPulse is a real-time crowd monitoring, disaster prevention, **automatic IN/OUT people counting**, **privacy-preserving face detection & consent-based recognition**, and **zone coordinator alerting** platform built with **Python, YOLOv8, ByteTrack, OpenCV (YuNet & SFace), Scikit-Learn, NetworkX, Streamlit, Plotly, and SQLite**.

## Key Features (7 Interactive Tabs)

1. **📡 Live Command Center:** Real-time crowd detection & tracking (`YOLOv8n + ByteTrack`, `Overhead Blob`, `OpenCV MOG2`, or live simulation), Turbo KDE density heatmaps, Fruin LOS A–F grading, velocity vectors, motion trails, and zone risk HUD overlays.
2. **👥 Face & People Counter:**
   - **Automatic Bi-Directional IN/OUT Counting:** Virtual tripwire with hysteresis dead-band (`±10 px`), zero duplicate counts per track, and `Current Crowd = Baseline + Total Entries − Total Exits`.
   - **Multi-Location Gates & Capacity Alerts:** `LOW` / `MEDIUM` / `HIGH` / `CRITICAL` density levels, emergency warning banner, and automatic coordinator notifications on breach.
   - **Hourly / Daily / Weekly Analytics & Peak Crowd Hours:** Interactive Plotly charts + CSV export + browser-playable H.264 MP4 export.
   - **Privacy-Preserving Face Detection (YuNet) & Consent-Based Recognition (SFace):** Anonymous counting with optional Gaussian face blur by default; opt-in recognition matches only explicitly consenting registered individuals (with pause/revoke/delete erasure).
3. **📈 Predictive Risks & Alerts:** Short-horizon Ridge + momentum risk forecasts (`T+30s`–`T+300s`) with confidence bands, risk decomposition radar, hysteresis-based alert log, and downloadable HTML executive incident reports.
4. **🧭 Smart Routing & Actions:** `NetworkX` risk-weighted Dijkstra evacuation/diversion routing with live gate-closure simulation and prioritized action playbooks (`P1`/`P2`/`P3`).
5. **📱 Zone Coordinators:** Register 2–8 coordinator devices per zone (`In-App Pager`, zero-key **ntfy** mobile push, `HTTP Webhook`, optional `SMS Gateway` / `Telegram`). Automatically sends targeted alerts on zone condition changes and **`ALL_CLEAR`** stand-down messages after warnings clear.
6. **🧪 What-If Digital Twin:** Vectorized NumPy Helbing-inspired crowd dynamics simulator comparing Baseline vs. Mitigation strategies side-by-side.
7. **🗂️ Historical Analytics:** Full SQLite session, zone metric, alert, and saved simulation archive with CSV export.

## Quick Start (Run Locally)

```bash
git clone <your-repo-url>
cd crowdpulse
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python scripts/setup_models.py        # Downloads YuNet & SFace ONNX models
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

## Tests

```bash
pytest -v tests/test_core.py
```
