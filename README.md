# AI Smart Surveillance System

An AI-powered real-time multi-zone smart surveillance system built with **YOLOv8**, **OpenCV**, and **Flask**. It monitors four security zones simultaneously from a live webcam or a demo video feed, logs alerts to CSV, triggers audible alarms, sends instant Telegram notifications, and streams a unified 4-zone dashboard to a dark-themed web interface.

> **Platform Note:** This project targets **Windows** because it uses the built-in `winsound` module for local audible alarm beeps.

---

## Dashboard Preview

![AI Smart Surveillance Dashboard](docs/dashboard-placeholder.png)
*(Replace this placeholder with a screenshot of your running web dashboard.)*

---

## 4 Detection Zones

| Zone | Detection Target | Details |
| --- | --- | --- |
| **Zone 1: Fire** | Fire / Flames | Uses the custom `fire.pt` YOLOv8 model (`conf > 0.4`, alert triggered above `0.5`). |
| **Zone 2: Abandoned Object** | Unattended Bags | Uses `yolov8s.pt` (`imgsz=480`) + ByteTrack (`conf >= 0.20`) with a `5s` grace period; alerts when stationary for `> 7s` with no person within `150px`. |
| **Zone 3: Crowd Gathering** | Crowd Activity | Counts tracked persons; triggers a crowd gathering alert when `3+` people remain present for `> 5s`. |
| **Zone 4: Weapon** | Weapons | Runs custom `best_weapon.pt` (`guns`, `knife`, `conf >= 0.5`) every 2nd frame plus secondary COCO `knife` (`>= 0.30`) and `scissors` (`>= 0.50`). |

---

## Features

- **Real-Time 4-Zone Video Stream:** Unified 2x2 OpenCV dashboard streamed over HTTP (`multipart/x-mixed-replace`) via `/video_feed`.
- **Live Camera & Demo Video Switching:** Switch seamlessly between webcam input and `demo_surveillance.mp4` from the web UI (`POST /api/mode`).
- **Automated Alerting & Cooldowns:** 10-second per-zone cooldown with local audible alerts (`winsound`) and Telegram Bot API HTML notifications.
- **Event Logging & Live Table:** Appends alerts to `surveillance_log.csv` and updates the dashboard's **Recent Alerts** table every 3 seconds via `/api/events`.
- **Environment-Based Secrets:** Telegram credentials are stored safely in `.env` (excluded from version control).

---

## Tech Stack

- **Computer Vision & AI:** Ultralytics YOLOv8 (`fire.pt`, `yolov8s.pt`, `best_weapon.pt`), PyTorch, OpenCV, NumPy
- **Backend:** Flask, Pandas, Python-dotenv, Requests
- **Frontend:** HTML5, CSS3, Vanilla JavaScript
- **Notifications:** Telegram Bot API, Windows `winsound`

---

## Folder Structure

```text
AI_Surveillance_system/
├── app.py                  # Flask web server and REST/MJPEG endpoints
├── detector.py             # YOLOv8 multi-zone detection & MJPEG frame generator
├── final4.py               # Original standalone OpenCV desktop script
├── train_my_model.py       # Custom YOLOv8 training script
├── fire.pt                 # Custom YOLOv8 fire detection weights (used by detector.py)
├── yolov8s.pt              # YOLOv8 small object & tracking weights (auto-downloaded if missing)
├── best_weapon.pt          # Custom YOLOv8 weapon detection weights (guns, knife)
├── yolov8n.pt              # YOLOv8 nano weights (used by final4.py)
├── requirements.txt        # Python dependencies
├── .env.example            # Template for Telegram environment variables
├── .gitignore              # Git ignore rules (.env, logs, videos, datasets, venv)
├── templates/
│   └── index.html          # Dark-themed responsive web dashboard
├── old_versions/           # Archived earlier scripts and unused model weights
└── README.md               # Project documentation
```

---

## Setup Instructions (Windows)

1. **Clone the repository**
   ```powershell
   git clone <your-repository-url>
   cd AI_Surveillance_system
   ```

2. **Create and activate a virtual environment**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Copy `.env.example` to `.env` and add your Telegram Bot token and Chat ID:
   ```powershell
   Copy-Item .env.example .env
   ```
   Edit `.env`:
   ```env
   TELEGRAM_TOKEN=your_telegram_bot_token_here
   TELEGRAM_CHAT_ID=your_telegram_chat_id_here
   ```

5. **Run the web dashboard**
   ```powershell
   python app.py
   ```
   Open your browser and go to: `http://127.0.0.1:5000`

---

## Usage

- **Live Stream:** The left panel displays the combined 4-zone surveillance feed with FPS and active mode indicators.
- **Recent Alerts:** The right panel fetches the 10 most recent logged incidents from `/api/events` every 3 seconds.
- **Switch Input Mode:** Click **Switch to Video Demo** / **Switch to Live Camera** in the top-right header to toggle between your webcam and `demo_surveillance.mp4` (if present in the project root).
