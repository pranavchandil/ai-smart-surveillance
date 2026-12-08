import os
import time
import threading
from collections import defaultdict
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import requests
import torch
import winsound
from dotenv import load_dotenv
from ultralytics import YOLO

load_dotenv()

# ============================= TELEGRAM CONFIG =============================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")


def send_telegram_alert(message):
    try:
        if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
            return
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}
        response = requests.post(url, json=payload, timeout=8)
        if response.status_code == 200:
            print(" Telegram Alert Sent!")
    except Exception:
        pass


# ============================= GPU SETUP =============================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f" Using Device: {device}")

torch.set_num_threads(4)

# ============================= CONFIG =============================
USE_VIDEO = False
VIDEO_PATH = "demo_surveillance.mp4"

# Cooldown for alerts
last_alert = {"fire": 0, "abandoned": 0, "weapon": 0, "crowd": 0}
COOLDOWN = 10

capture_lock = threading.Lock()
log_lock = threading.Lock()


def get_capture():
    global USE_VIDEO
    if USE_VIDEO:
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            print(" Video file not found! Switching to Live...")
            USE_VIDEO = False
            return cv2.VideoCapture(0)
        print(" VIDEO DEMO Mode")
        return cap
    else:
        print(" LIVE CAMERA Mode")
        return cv2.VideoCapture(0)


cap = get_capture()


def get_mode():
    """Return current capture mode as a human-readable string and boolean."""
    with capture_lock:
        return {
            "use_video": USE_VIDEO,
            "mode": "Video Demo" if USE_VIDEO else "Live Camera",
            "video_available": os.path.exists(VIDEO_PATH),
        }


def set_mode(use_video=None):
    """Switch between Live Camera and Video Demo mode safely."""
    global USE_VIDEO, cap
    with capture_lock:
        target = (not USE_VIDEO) if use_video is None else bool(use_video)
        if target and not os.path.exists(VIDEO_PATH):
            return {
                "use_video": USE_VIDEO,
                "mode": "Video Demo" if USE_VIDEO else "Live Camera",
                "video_available": False,
                "error": f"Demo video '{VIDEO_PATH}' not found.",
            }
        USE_VIDEO = target
        if cap is not None:
            cap.release()
        cap = get_capture()
        return {
            "use_video": USE_VIDEO,
            "mode": "Video Demo" if USE_VIDEO else "Live Camera",
            "video_available": os.path.exists(VIDEO_PATH),
        }


# ============================= MODELS =============================
fire_model = YOLO("fire.pt").to(device)
object_model = YOLO("yolov8n.pt").to(device)

log_file = "surveillance_log.csv"
object_trackers = defaultdict(
    lambda: {"start_time": None, "last_pos": None, "stationary_time": 0}
)
abandoned_alerted = set()
crowd_start_time = None

last_beep = 0
fps_start_time = time.time()
frame_count = 0
fps = 0

if not os.path.exists(log_file):
    pd.DataFrame(columns=["Time", "Zone", "Event", "Confidence"]).to_csv(
        log_file, index=False
    )


def log_event(zone, event, confidence=0.0):
    current_time = time.time()
    alert_type = zone.lower()
    if current_time - last_alert.get(alert_type, 0) < COOLDOWN:
        return

    last_alert[alert_type] = current_time

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_data = pd.DataFrame(
        [[now, zone, event, round(confidence, 2)]],
        columns=["Time", "Zone", "Event", "Confidence"],
    )
    with log_lock:
        try:
            old = pd.read_csv(log_file)
            new_data = pd.concat([old, new_data], ignore_index=True)
        except Exception:
            pass
        new_data.to_csv(log_file, index=False)

    alert_text = f" SURVEILLANCE ALERT!\nZone: {zone}\nEvent: {event}\nTime: {now}"
    if confidence > 0:
        alert_text += f"\nConfidence: {confidence:.2f}"
    send_telegram_alert(alert_text)


def beep():
    global last_beep
    if time.time() - last_beep > 1.5:
        winsound.Beep(1300, 500)
        last_beep = time.time()


def calculate_distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))


def _build_offline_dashboard(message):
    """Build a fallback 4-zone dashboard frame when camera input is unavailable."""
    zone_h, zone_w = 360, 640
    blank = np.zeros((zone_h, zone_w, 3), dtype=np.uint8)
    blank[:] = (18, 22, 32)
    cv2.putText(
        blank,
        message,
        (60, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 200, 255),
        2,
    )
    dashboard = np.vstack((np.hstack((blank, blank)), np.hstack((blank, blank))))
    header = np.zeros((70, dashboard.shape[1], 3), dtype=np.uint8)
    header[:] = (20, 20, 35)
    cv2.putText(
        header,
        "AI SMART SURVEILLANCE SYSTEM",
        (140, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 255),
        2,
    )
    mode_text = "VIDEO DEMO" if USE_VIDEO else "LIVE CAMERA"
    cv2.putText(
        header,
        f"FPS: 0 | {mode_text}",
        (dashboard.shape[1] - 380, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
    )
    return np.vstack((header, dashboard))


def generate_frames():
    """Yield multipart/x-mixed-replace JPEG frames of the 4-zone dashboard."""
    global cap, crowd_start_time, fps_start_time, frame_count, fps

    while True:
        with capture_lock:
            if cap is None or not cap.isOpened():
                ret, frame = False, None
            else:
                ret, frame = cap.read()
                if not ret and USE_VIDEO:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame = cap.read()

        if not ret or frame is None:
            fallback = _build_offline_dashboard("Camera unavailable - Switch to Video Demo")
            ok, buffer = cv2.imencode(".jpg", fallback)
            if ok:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
            time.sleep(0.5)
            continue

        frame = cv2.resize(frame, (640, 480))
        original = frame.copy()

        frame_count += 1
        if time.time() - fps_start_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_start_time = time.time()

        # ==================== ZONE 1: FIRE ====================
        fire_frame = original.copy()
        fire_results = fire_model(fire_frame, imgsz=480, verbose=False, conf=0.4)
        fire_conf = 0.0
        fire_detected = False

        for r in fire_results:
            for box in r.boxes:
                fire_detected = True
                fire_conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(fire_frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

        if fire_detected and fire_conf > 0.5:
            cv2.rectangle(fire_frame, (180, 80), (460, 130), (0, 0, 255), -1)
            cv2.putText(
                fire_frame,
                "FIRE ALERT",
                (200, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                3,
            )
            beep()
            log_event("Zone 1", "Fire Detected", fire_conf)

        cv2.putText(
            fire_frame,
            "ZONE 1: FIRE",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
        )

        # ==================== OBJECT DETECTION ====================
        obj_frame = original.copy()
        weapon_frame = original.copy()
        activity_frame = original.copy()

        results = object_model.track(
            original,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=480,
            verbose=False,
            conf=0.4,
            device=device,
        )

        current_persons = []
        person_count = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = object_model.names[cls]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                track_id = int(box.id[0]) if box.id is not None else None

                if label == "person":
                    person_count += 1
                    current_persons.append((cx, cy))
                    cv2.rectangle(obj_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # ==================== ZONE 2: ABANDONED ====================
                if label in ["backpack", "handbag", "suitcase"]:
                    cv2.rectangle(obj_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                    cv2.putText(
                        obj_frame,
                        label.upper(),
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                    )

                    if track_id:
                        if track_id not in object_trackers:
                            object_trackers[track_id] = {
                                "start_time": time.time(),
                                "last_pos": (cx, cy),
                                "stationary_time": 0,
                            }

                        t = object_trackers[track_id]
                        dist = calculate_distance(t["last_pos"], (cx, cy))

                        if dist < 35:
                            t["stationary_time"] = time.time() - t["start_time"]
                        else:
                            t["start_time"] = time.time()
                            t["stationary_time"] = 0
                        t["last_pos"] = (cx, cy)

                        if t["stationary_time"] > 7:  # Adjusted for better detection
                            is_abandoned = True
                            for px, py in current_persons:
                                if calculate_distance((cx, cy), (px, py)) < 220:
                                    is_abandoned = False
                                    break
                            if is_abandoned and track_id not in abandoned_alerted:
                                abandoned_alerted.add(track_id)
                                cv2.rectangle(
                                    obj_frame, (100, 80), (540, 140), (0, 0, 255), -1
                                )
                                cv2.putText(
                                    obj_frame,
                                    "ABANDONED OBJECT!",
                                    (140, 115),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.9,
                                    (255, 255, 255),
                                    3,
                                )
                                beep()
                                log_event(
                                    "Zone 2", f"Abandoned {label} (ID:{track_id})", conf
                                )

                # ==================== ZONE 4: WEAPON ====================
                if label in ["knife", "scissors"]:
                    cv2.rectangle(weapon_frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                    cv2.putText(
                        weapon_frame,
                        "WEAPON DETECTED",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (255, 0, 255),
                        3,
                    )
                    beep()
                    log_event("Zone 4", f"Weapon: {label}", conf)

        # ==================== ZONE 3: ACTIVITY ====================
        cv2.putText(
            activity_frame,
            f"PERSON COUNT: {person_count}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2,
        )

        if person_count >= 3:
            if crowd_start_time is None:
                crowd_start_time = time.time()
            if time.time() - crowd_start_time > 5:
                cv2.rectangle(
                    activity_frame, (150, 90), (490, 140), (0, 165, 255), -1
                )
                cv2.putText(
                    activity_frame,
                    "CROWD GATHERING ALERT!",
                    (170, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (255, 255, 255),
                    3,
                )
                beep()
                log_event("Zone 3", f"Crowd Gathering ({person_count} persons)")

        cv2.putText(
            activity_frame,
            "ZONE 3: ACTIVITY",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
        )

        # ==================== FIXED 4 GRID DASHBOARD ====================
        zone_h = 360
        zone_w = 640

        fire_frame = cv2.resize(fire_frame, (zone_w, zone_h))
        obj_frame = cv2.resize(obj_frame, (zone_w, zone_h))
        activity_frame = cv2.resize(activity_frame, (zone_w, zone_h))
        weapon_frame = cv2.resize(weapon_frame, (zone_w, zone_h))

        # Labels
        cv2.putText(
            obj_frame,
            "ZONE 2: ABANDONED",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            weapon_frame,
            "ZONE 4: WEAPON",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 0, 255),
            2,
        )

        top = np.hstack((fire_frame, obj_frame))
        bottom = np.hstack((activity_frame, weapon_frame))
        dashboard = np.vstack((top, bottom))

        header = np.zeros((70, dashboard.shape[1], 3), dtype=np.uint8)
        header[:] = (20, 20, 35)
        cv2.putText(
            header,
            "AI SMART SURVEILLANCE SYSTEM",
            (140, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
        )

        mode_text = "VIDEO DEMO" if USE_VIDEO else "LIVE CAMERA"
        cv2.putText(
            header,
            f"FPS: {fps} | {mode_text}",
            (dashboard.shape[1] - 380, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        final_dashboard = np.vstack((header, dashboard))

        ok, buffer = cv2.imencode(".jpg", final_dashboard)
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
        )
