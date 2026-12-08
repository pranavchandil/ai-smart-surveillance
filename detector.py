import os
import time
import threading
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


def _post_telegram_alert(message):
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


def send_telegram_alert(message):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    threading.Thread(
        target=_post_telegram_alert, args=(message,), daemon=True
    ).start()


# ============================= GPU SETUP =============================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f" Using Device: {device}")

torch.set_num_threads(4)

# ============================= CONFIG =============================
USE_VIDEO = False
VIDEO_PATH = "demo_surveillance.mp4"

# Model paths & inference config
FIRE_MODEL_PATH = "fire.pt"
OBJECT_MODEL_PATH = "yolov8s.pt"
OBJECT_IMGSZ = 480
WEAPON_MODEL_PATH = "best_weapon.pt"
WEAPON_IMGSZ = 640
WEAPON_USE_PERSON_CROPS = True
WEAPON_USE_CLAHE = False
WEAPON_EVERY_N_FRAMES = 2
WEAPON_CONFIRM_FRAMES = 2
WEAPON_CONFIRM_WINDOW = 1.5
WEAPON_CLASS_THRESHOLDS = {
    "guns": 0.45,
    "knife": 0.35,
}
WEAPON_GLOBAL_CONF = min(WEAPON_CLASS_THRESHOLDS.values())

# Cooldown for alerts
last_alert = {"fire": 0, "abandoned": 0, "weapon": 0, "crowd": 0}
COOLDOWN = 10

# Abandoned object tracking constants
ABANDONED_SECONDS = 7
ABANDONED_PERSON_DISTANCE = 150
STATIONARY_PIXELS = 35
TRACK_GRACE_SECONDS = 5
TRACK_INHERIT_DISTANCE = 60
ALERT_BANNER_SECONDS = 5.0

# Detection confidence thresholds
GLOBAL_CONF = 0.20
CLASS_THRESHOLDS = {
    "fire": 0.4,
    "person": 0.4,
    "backpack": 0.20,
    "handbag": 0.20,
    "suitcase": 0.20,
    "knife": 0.30,
    "scissors": 0.50,
}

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
    global USE_VIDEO, cap, crowd_start_time
    global abandoned_banner_until, weapon_alert_until, last_weapon_box
    global weapon_frame_counter, last_custom_weapon_detections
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
        object_trackers.clear()
        abandoned_alerted.clear()
        abandoned_banner_until = 0.0
        weapon_alert_until = 0.0
        last_weapon_box = None
        weapon_frame_counter = 0
        last_custom_weapon_detections = []
        weapon_confirm_history.clear()
        crowd_start_time = None
        return {
            "use_video": USE_VIDEO,
            "mode": "Video Demo" if USE_VIDEO else "Live Camera",
            "video_available": os.path.exists(VIDEO_PATH),
        }


# ============================= MODELS =============================
fire_model = YOLO(FIRE_MODEL_PATH).to(device)
object_model = YOLO(OBJECT_MODEL_PATH).to(device)
weapon_model = YOLO(WEAPON_MODEL_PATH).to(device)

log_file = "surveillance_log.csv"
object_trackers = {}
abandoned_alerted = set()
abandoned_banner_until = 0.0
weapon_alert_until = 0.0
last_weapon_box = None
weapon_frame_counter = 0
last_custom_weapon_detections = []
weapon_confirm_history = {}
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


def _apply_clahe(bgr_image):
    """Apply CLAHE contrast enhancement on the LAB L channel."""
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    return cv2.cvtColor(cv2.merge((l_enhanced, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def _find_matching_track(cx, cy, now, exclude_ids):
    """Find the closest recent track within TRACK_GRACE_SECONDS and TRACK_INHERIT_DISTANCE."""
    best_id = None
    best_dist = TRACK_INHERIT_DISTANCE
    for tid, t in object_trackers.items():
        if tid in exclude_ids:
            continue
        if now - t["last_seen"] <= TRACK_GRACE_SECONDS:
            d = calculate_distance(t["last_pos"], (cx, cy))
            if d <= best_dist:
                best_dist = d
                best_id = tid
    return best_id


def generate_frames():
    """Yield multipart/x-mixed-replace JPEG frames of the 4-zone dashboard."""
    global cap, crowd_start_time, fps_start_time, frame_count, fps
    global abandoned_banner_until, weapon_alert_until, last_weapon_box
    global weapon_frame_counter, last_custom_weapon_detections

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

        now = time.time()
        raw_frame = frame
        frame = cv2.resize(raw_frame, (640, 480))
        original = frame.copy()

        frame_count += 1
        if now - fps_start_time >= 1.0:
            fps = frame_count
            frame_count = 0
            fps_start_time = now

        # ==================== ZONE 1: FIRE ====================
        fire_frame = original.copy()
        fire_results = fire_model(
            fire_frame, imgsz=480, verbose=False, conf=CLASS_THRESHOLDS["fire"]
        )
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
            imgsz=OBJECT_IMGSZ,
            verbose=False,
            conf=GLOBAL_CONF,
            device=device,
        )

        current_persons = []
        person_boxes = []
        person_count = 0
        bag_detections = []
        coco_weapon_detections = []

        # Pass 1: collect all persons and filter detections by per-class thresholds
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = object_model.names[cls]
                conf = float(box.conf[0])
                threshold = CLASS_THRESHOLDS.get(label)
                if threshold is None or conf < threshold:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                track_id = int(box.id[0]) if box.id is not None else None

                if label == "person":
                    person_count += 1
                    current_persons.append((cx, cy))
                    person_boxes.append((x1, y1, x2, y2))
                    cv2.rectangle(obj_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                elif label in ["backpack", "handbag", "suitcase"]:
                    bag_detections.append((track_id, label, conf, x1, y1, x2, y2, cx, cy))
                elif label in ["knife", "scissors"]:
                    coco_weapon_detections.append((label, conf, x1, y1, x2, y2))

        # Pass 2: evaluate bags with complete current_persons list
        seen_bag_ids = set()
        for track_id, label, conf, x1, y1, x2, y2, cx, cy in bag_detections:
            box_color = (0, 255, 255)
            box_thickness = 2
            box_label = label.upper()

            effective_id = track_id
            if effective_id is None:
                effective_id = _find_matching_track(cx, cy, now, seen_bag_ids)

            if effective_id is not None:
                seen_bag_ids.add(effective_id)
                if effective_id not in object_trackers:
                    old_id = _find_matching_track(cx, cy, now, seen_bag_ids)
                    if old_id is not None:
                        inherited = object_trackers.pop(old_id)
                        object_trackers[effective_id] = {
                            "start_time": inherited["start_time"],
                            "last_pos": (cx, cy),
                            "stationary_time": now - inherited["start_time"],
                            "last_seen": now,
                            "alert_until": inherited["alert_until"],
                            "alerted": inherited["alerted"],
                            "last_box": (x1, y1, x2, y2),
                            "label": label,
                        }
                        if old_id in abandoned_alerted:
                            abandoned_alerted.add(effective_id)
                    else:
                        object_trackers[effective_id] = {
                            "start_time": now,
                            "last_pos": (cx, cy),
                            "stationary_time": 0.0,
                            "last_seen": now,
                            "alert_until": 0.0,
                            "alerted": False,
                            "last_box": (x1, y1, x2, y2),
                            "label": label,
                        }

                t = object_trackers[effective_id]
                dist = calculate_distance(t["last_pos"], (cx, cy))

                if dist < STATIONARY_PIXELS:
                    t["stationary_time"] = now - t["start_time"]
                else:
                    t["start_time"] = now
                    t["stationary_time"] = 0.0

                t["last_pos"] = (cx, cy)
                t["last_seen"] = now
                t["last_box"] = (x1, y1, x2, y2)
                t["label"] = label

                if t["stationary_time"] > ABANDONED_SECONDS:
                    is_abandoned = True
                    for px, py in current_persons:
                        if calculate_distance((cx, cy), (px, py)) < ABANDONED_PERSON_DISTANCE:
                            is_abandoned = False
                            break
                    if is_abandoned and not t["alerted"] and effective_id not in abandoned_alerted:
                        t["alerted"] = True
                        abandoned_alerted.add(effective_id)
                        t["alert_until"] = now + ALERT_BANNER_SECONDS
                        abandoned_banner_until = max(abandoned_banner_until, t["alert_until"])
                        beep()
                        log_event(
                            "Zone 2", f"Abandoned {label} (ID:{effective_id})", conf
                        )

                if now < t["alert_until"]:
                    box_color = (0, 0, 255)
                    box_thickness = 3
                    box_label = f"ABANDONED {label.upper()}"

            cv2.rectangle(obj_frame, (x1, y1), (x2, y2), box_color, box_thickness)
            cv2.putText(
                obj_frame,
                box_label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2,
            )

        # Keep red box for flickering tracks during alert_until and prune expired lost tracks
        for tid in list(object_trackers.keys()):
            if tid in seen_bag_ids:
                continue
            t = object_trackers[tid]
            if now < t["alert_until"]:
                bx1, by1, bx2, by2 = t["last_box"]
                cv2.rectangle(obj_frame, (bx1, by1), (bx2, by2), (0, 0, 255), 3)
                cv2.putText(
                    obj_frame,
                    f"ABANDONED {t['label'].upper()}",
                    (bx1, by1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2,
                )
            elif now - t["last_seen"] > TRACK_GRACE_SECONDS:
                del object_trackers[tid]

        if now < abandoned_banner_until:
            cv2.rectangle(obj_frame, (100, 80), (540, 140), (0, 0, 255), -1)
            cv2.putText(
                obj_frame,
                "ABANDONED OBJECT!",
                (140, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                3,
            )

        # ==================== ZONE 4: WEAPON ====================
        weapon_frame_counter += 1
        weapon_ran_now = (weapon_frame_counter - 1) % WEAPON_EVERY_N_FRAMES == 0
        if weapon_ran_now:
            fresh_weapons = []
            if WEAPON_USE_PERSON_CROPS:
                h_raw, w_raw = raw_frame.shape[:2]
                sx, sy = w_raw / 640.0, h_raw / 480.0
                for px1, py1, px2, py2 in person_boxes:
                    rx1, rx2 = px1 * sx, px2 * sx
                    ry1, ry2 = py1 * sy, py2 * sy
                    bw, bh = rx2 - rx1, ry2 - ry1
                    cx1 = max(0, int(rx1 - 0.2 * bw))
                    cy1 = max(0, int(ry1 - 0.2 * bh))
                    cx2 = min(w_raw, int(rx2 + 0.2 * bw))
                    cy2 = min(h_raw, int(ry2 + 0.2 * bh))
                    if cx2 <= cx1 or cy2 <= cy1:
                        continue
                    crop = raw_frame[cy1:cy2, cx1:cx2]
                    if WEAPON_USE_CLAHE:
                        crop = _apply_clahe(crop)
                    weapon_results = weapon_model(
                        crop,
                        imgsz=WEAPON_IMGSZ,
                        verbose=False,
                        conf=WEAPON_GLOBAL_CONF,
                        device=device,
                    )
                    for wr in weapon_results:
                        for wbox in wr.boxes:
                            wcls = int(wbox.cls[0])
                            wlabel = weapon_model.names[wcls]
                            wconf = float(wbox.conf[0])
                            w_thresh = WEAPON_CLASS_THRESHOLDS.get(wlabel)
                            if w_thresh is None or wconf < w_thresh:
                                continue
                            bx1, by1, bx2, by2 = map(float, wbox.xyxy[0])
                            gx1 = max(0, min(639, int((cx1 + bx1) / sx)))
                            gy1 = max(0, min(479, int((cy1 + by1) / sy)))
                            gx2 = max(0, min(639, int((cx1 + bx2) / sx)))
                            gy2 = max(0, min(479, int((cy1 + by2) / sy)))
                            fresh_weapons.append((wlabel, wconf, gx1, gy1, gx2, gy2))
            else:
                weapon_input = _apply_clahe(original) if WEAPON_USE_CLAHE else original
                weapon_results = weapon_model(
                    weapon_input,
                    imgsz=WEAPON_IMGSZ,
                    verbose=False,
                    conf=WEAPON_GLOBAL_CONF,
                    device=device,
                )
                for wr in weapon_results:
                    for wbox in wr.boxes:
                        wcls = int(wbox.cls[0])
                        wlabel = weapon_model.names[wcls]
                        wconf = float(wbox.conf[0])
                        w_thresh = WEAPON_CLASS_THRESHOLDS.get(wlabel)
                        if w_thresh is None or wconf < w_thresh:
                            continue
                        wx1, wy1, wx2, wy2 = map(int, wbox.xyxy[0])
                        fresh_weapons.append((wlabel, wconf, wx1, wy1, wx2, wy2))
            last_custom_weapon_detections = fresh_weapons

        weapon_detections = list(last_custom_weapon_detections) + coco_weapon_detections
        weapon_seen_now = False
        for label, conf, x1, y1, x2, y2 in weapon_detections:
            weapon_seen_now = True
            last_weapon_box = (x1, y1, x2, y2, label)
            cv2.rectangle(weapon_frame, (x1, y1), (x2, y2), (255, 0, 255), 3)
            cv2.putText(
                weapon_frame,
                f"WEAPON: {label.upper()}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 0, 255),
                3,
            )

        fresh_trigger_detections = (
            list(last_custom_weapon_detections) if weapon_ran_now else []
        ) + coco_weapon_detections
        confirmed_triggers = []
        if fresh_trigger_detections:
            seen_classes_this_frame = set()
            for lbl, c, *_ in fresh_trigger_detections:
                if lbl not in seen_classes_this_frame:
                    seen_classes_this_frame.add(lbl)
                    hist = weapon_confirm_history.get(lbl, [])
                    hist = [ts for ts in hist if now - ts <= WEAPON_CONFIRM_WINDOW]
                    hist.append(now)
                    weapon_confirm_history[lbl] = hist
                if len(weapon_confirm_history.get(lbl, [])) >= WEAPON_CONFIRM_FRAMES:
                    confirmed_triggers.append((lbl, c))

        if confirmed_triggers:
            weapon_alert_until = now + ALERT_BANNER_SECONDS
            top_label, top_conf = max(confirmed_triggers, key=lambda item: item[1])
            beep()
            log_event("Zone 4", f"Weapon: {top_label}", top_conf)

        if now < weapon_alert_until:
            if not weapon_seen_now and last_weapon_box is not None:
                wx1, wy1, wx2, wy2, wlabel = last_weapon_box
                cv2.rectangle(weapon_frame, (wx1, wy1), (wx2, wy2), (255, 0, 255), 3)
                cv2.putText(
                    weapon_frame,
                    f"WEAPON: {wlabel.upper()}",
                    (wx1, wy1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 0, 255),
                    3,
                )
            cv2.rectangle(weapon_frame, (140, 80), (500, 130), (255, 0, 255), -1)
            cv2.putText(
                weapon_frame,
                "WEAPON DETECTED!",
                (165, 115),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                3,
            )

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
