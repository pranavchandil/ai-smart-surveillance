import os
from dotenv import load_dotenv
load_dotenv()
import cv2
import time
import numpy as np
import pandas as pd
from ultralytics import YOLO
from datetime import datetime
import winsound
import torch
import requests
from collections import defaultdict

# ============================= TELEGRAM CONFIG =============================
TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN")          
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")      

def send_telegram_alert(message):
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
        payload = {
            "chat_id": TELEGRAM_CHAT_ID,
            "text": message,
            "parse_mode": "HTML"
        }
        response = requests.post(url, json=payload, timeout=10)
        
        if response.status_code == 200:
            print(" Telegram Alert Sent Successfully!")
        else:
            print(f"Telegram API Error: {response.status_code}")
    except requests.exceptions.Timeout:
        print(" Telegram Timeout: Network slow hai")
    except Exception as e:
        print(f" Telegram Alert Failed: {str(e)[:80]}")

# ============================= GPU SETUP =============================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f" Using Device: {device}")

torch.set_num_threads(4)

# ============================= CONFIG =============================
USE_VIDEO = False
VIDEO_PATH = "demo_surveillance.mp4"

# ============================= SAFE CAPTURE =============================
def get_capture():
    global USE_VIDEO
    if USE_VIDEO:
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            print(f" Video file '{VIDEO_PATH}' not found! Switching to Live Camera...")
            USE_VIDEO = False
            return cv2.VideoCapture(0)
        print(" VIDEO DEMO Mode Activated")
        return cap
    else:
        print(" LIVE CAMERA Mode Activated")
        return cv2.VideoCapture(0)

cap = get_capture()

# ============================= MODELS =============================
fire_model = YOLO("fire.pt").to(device)
object_model = YOLO("yolov8n.pt").to(device)

# ============================= VARIABLES =============================
log_file = "surveillance_log.csv"
object_trackers = defaultdict(lambda: {"start_time": None, "last_pos": None, "stationary_time": 0})
abandoned_alerted = set()
crowd_start_time = None

last_beep = 0
fps_start_time = time.time()
frame_count = 0
fps = 0

# Initial CSV Creation
if not pd.io.common.file_exists(log_file):
    pd.DataFrame(columns=["Time", "Zone", "Event", "Confidence"]).to_csv(log_file, index=False)
    print(" surveillance_log.csv file created successfully")

def log_event(zone, event, confidence=0.0):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_data = pd.DataFrame([[now, zone, event, round(confidence, 2)]],
                           columns=["Time", "Zone", "Event", "Confidence"])
    try:
        old = pd.read_csv(log_file)
        new_data = pd.concat([old, new_data], ignore_index=True)
    except:
        pass
    new_data.to_csv(log_file, index=False)

    # Telegram Alert
    alert_text = f" <b>SURVEILLANCE ALERT!</b>\n\n" \
                 f"Zone: <b>{zone}</b>\n" \
                 f"Event: <b>{event}</b>\n" \
                 f"Time: {now}"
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

# ============================= MAIN LOOP =============================
print("\nPress 'd' → Switch Live Camera / Video Demo")
print("Press ESC → Exit\n")

while True:
    ret, frame = cap.read()
    if not ret:
        if USE_VIDEO:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        else:
            break

    frame = cv2.resize(frame, (640, 480))
    original = frame.copy()

    # FPS Calculation
    frame_count += 1
    if time.time() - fps_start_time >= 1.0:
        fps = frame_count
        frame_count = 0
        fps_start_time = time.time()

    # ==================== ZONE 1: FIRE ====================
    fire_frame = original.copy()
    fire_results = fire_model(fire_frame, imgsz=640, verbose=False, conf=0.4)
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
        cv2.putText(fire_frame, " FIRE ALERT ", (200, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 3)
        beep()
        log_event("Zone 1", "Fire Detected", fire_conf)

    cv2.putText(fire_frame, "ZONE 1: FIRE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    # ==================== OBJECT DETECTION ====================
    obj_frame = original.copy()
    weapon_frame = original.copy()
    activity_frame = original.copy()

    results = object_model.track(original, persist=True, tracker="bytetrack.yaml", 
                                 imgsz=640, verbose=False, conf=0.4, device=device)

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

            # Abandoned Object - Zone 2
            if label in ["backpack", "handbag", "suitcase"]:
                cv2.rectangle(obj_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(obj_frame, label.upper(), (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

                if track_id:
                    if track_id not in object_trackers:
                        object_trackers[track_id] = {"start_time": time.time(), "last_pos": (cx,cy), "stationary_time": 0}

                    t = object_trackers[track_id]
                    dist = calculate_distance(t["last_pos"], (cx, cy))

                    if dist < 30:
                        t["stationary_time"] = time.time() - t["start_time"]
                    else:
                        t["start_time"] = time.time()
                        t["stationary_time"] = 0
                    t["last_pos"] = (cx, cy)

                    if t["stationary_time"] > 8:
                        is_abandoned = True
                        for px, py in current_persons:
                            if calculate_distance((cx, cy), (px, py)) < 180:
                                is_abandoned = False
                                break
                        if is_abandoned and track_id not in abandoned_alerted:
                            abandoned_alerted.add(track_id)
                            cv2.rectangle(obj_frame, (100, 80), (540, 140), (0, 0, 255), -1)
                            cv2.putText(obj_frame, "ABANDONED OBJECT!", (140, 115), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 3)
                            beep()
                            log_event("Zone 2", f"Abandoned {label} (ID:{track_id})", conf)

            # Weapon - Zone 4
            if label in ["knife", "scissors"]:
                cv2.rectangle(weapon_frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
                cv2.putText(weapon_frame, " WEAPON DETECTED", (x1, y1-10), 
                          cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,0,255), 3)
                beep()
                log_event("Zone 4", f"Weapon: {label}", conf)

    # ==================== ZONE 3: ACTIVITY ====================
    cv2.putText(activity_frame, f"PERSON COUNT: {person_count}", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    if person_count >= 3:
        if crowd_start_time is None:
            crowd_start_time = time.time()
        if time.time() - crowd_start_time > 5:
            cv2.rectangle(activity_frame, (150, 90), (490, 140), (0, 165, 255), -1)
            cv2.putText(activity_frame, "CROWD GATHERING ALERT!", (170, 120), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255,255,255), 3)
            beep()
            log_event("Zone 3", f"Crowd Gathering ({person_count} persons)")

    cv2.putText(activity_frame, "ZONE 3: ACTIVITY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # ==================== 4 GRID DASHBOARD ====================
    top = np.hstack((fire_frame, obj_frame))
    bottom = np.hstack((activity_frame, weapon_frame))
    dashboard = np.vstack((top, bottom))

    header = np.zeros((70, dashboard.shape[1], 3), dtype=np.uint8)
    header[:] = (20, 20, 35)
    cv2.putText(header, "AI SMART SURVEILLANCE SYSTEM", (130, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    
    mode_text = "VIDEO DEMO" if USE_VIDEO else "LIVE CAMERA"
    cv2.putText(header, f"FPS: {fps} | {mode_text}", (dashboard.shape[1]-400, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    final_dashboard = np.vstack((header, dashboard))

    cv2.imshow("AI Smart Surveillance Dashboard (4 Zones)", final_dashboard)

    # ==================== CONTROLS ====================
    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break
    elif key == ord('d'):
        USE_VIDEO = not USE_VIDEO
        cap.release()
        cap = get_capture()

cap.release()
cv2.destroyAllWindows()
print("Program Closed Successfully")