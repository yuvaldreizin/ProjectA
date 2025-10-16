# yolo_finite_webcam.py
# Finite labels + periodic speech + first-detect + disappeared logic

import os, sys, time, threading, queue
import cv2
from ultralytics import YOLO
from sound_output import speak_direction
from depth_estimator import DepthEstimator

# ---------------- CONFIG ----------------
MODEL_PATH = "yolo8/yolov8n.pt"      # or your trained weights: "runs/detect/train/weights/best.pt"
DEPTH_MODEL = r"models\depth_anything_v2_vitb_indoor_dynamic (1).onnx"
OPTIONS    = ["bottle"]        # finite set of allowed labels (must exist in model.names)
CONF_MIN   = 0.35              # below this -> unknown
CAM_INDEX  = 0
FRAME_W, FRAME_H, FPS_REQ = 640, 480, 30
SPEAK_INTERVAL = 2.0           # seconds (cadence for speech)
DEPTH_INTERVAL = 10.0          # seconds (how often to compute depth)
DISAPPEAR_SECS = 1.0           # seconds without detections => "item disappeared"
UNKNOWN_TAG = "unknown"
FORCE_DIRECTSHOW = True        # fixes MSMF grab issues on Windows
ENABLE_DEPTH = True            # Set to False to disable depth estimation (saves CPU/memory)
KNOWN_HEIGHTS = {"bottle": 0.25, "cup": 0.10}  # known object heights for depth calibration
# ---------------------------------------

# Unbuffer console prints (so you see logs immediately)
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# Prefer DirectShow (stable on Windows)
if FORCE_DIRECTSHOW:
    os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

# ---------- Tiny speech worker (non-blocking) ----------
class Speaker:
    """Drop old messages, speak only the latest, non-blocking."""
    def __init__(self):
        self.q = queue.Queue(maxsize=1)
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()
    def say(self, text: str):
        try:
            # drop any pending message so we don't build a backlog
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass
        try:
            self.q.put_nowait(text)
        except queue.Full:
            pass
    def _worker(self):
        while True:
            text = self.q.get()
            try:
                speak_direction(text)
            except Exception as e:
                print(f"[TTS ERROR] {e}", flush=True)

speaker = Speaker()

# ---------- Depth callback for audio announcements ----------
def announce_distance(distance_meters):
    """Callback to announce distance when computed."""
    if distance_meters < 1.0:
        # Convert to centimeters for short distances
        cm = int(distance_meters * 100)
        text = f"{cm} centimeters"
    else:
        text = f"{distance_meters:.1f} meters"
    speaker.say(text)

# ---------- Initialize depth estimator ----------
depth_estimator = None
if ENABLE_DEPTH:
    try:
        depth_estimator = DepthEstimator(
            model_path=DEPTH_MODEL,
            compute_interval=DEPTH_INTERVAL,
            known_heights=KNOWN_HEIGHTS,
            model_input_size=384,
            smooth_alpha=0.6,
            on_distance_callback=announce_distance
        )
        print(f"[INFO] Depth estimation enabled (interval: {DEPTH_INTERVAL}s)", flush=True)
    except Exception as e:
        print(f"[WARN] Failed to initialize depth estimator: {e}", flush=True)
        print("[INFO] Continuing without depth estimation...", flush=True)
        depth_estimator = None
else:
    print("[INFO] Depth estimation disabled", flush=True)

# ---------- Load model & class map ----------
model = YOLO(MODEL_PATH)
id2name = model.names                      # e.g., {0:'person', 39:'bottle', ...}
name2id = {v: k for k, v in id2name.items()}
missing = [n for n in OPTIONS if n not in name2id]
if missing:
    print(f"[WARN] Not in this model's label set: {missing}", flush=True)
ALLOWED_IDS = {name2id[n] for n in OPTIONS if n in name2id}

def region_of(x_center: int, y_center: int, width: int, height: int) -> str:
    """Determine region in a 3x3 grid based on x,y position."""
    third_w = width // 3
    third_h = height // 3
    
    # Horizontal position
    if x_center < third_w:
        h_pos = "left"
    elif x_center >= 2 * third_w:
        h_pos = "right"
    else:
        h_pos = "center"
    
    # Vertical position
    if y_center < third_h:
        v_pos = "top"
    elif y_center >= 2 * third_h:
        v_pos = "bottom"
    else:
        v_pos = "middle"
    
    # Combine positions
    if v_pos == "middle" and h_pos == "center":
        return "center"
    elif v_pos == "middle":
        return h_pos  # "left" or "right"
    elif h_pos == "center":
        return v_pos  # "top" or "bottom"
    else:
        return f"{v_pos} {h_pos}"  # "top left", "bottom right", etc.

def best_allowed_detection(res, conf_min=CONF_MIN):
    """Return (found:bool, region:str|None, conf:float|None, box tuple|None)."""
    if res.boxes is None or len(res.boxes) == 0:
        return False, None, None, None
    best = None
    for b in res.boxes:
        cls = int(b.cls[0])
        conf = float(b.conf[0])
        if cls not in ALLOWED_IDS or conf < conf_min:
            continue
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        if (best is None) or (conf > best[2]):
            x_center = (x1 + x2) // 2
            y_center = (y1 + y2) // 2
            best = (region_of(x_center, y_center, FRAME_W, FRAME_H), (x1, y1, x2, y2), conf)
    if best is None:
        return False, None, None, None
    region, box, conf = best
    return True, region, conf, box

# ---------- Camera ----------
backend = cv2.CAP_DSHOW if FORCE_DIRECTSHOW else cv2.CAP_ANY
cap = cv2.VideoCapture(CAM_INDEX, backend)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
cap.set(cv2.CAP_PROP_FPS,         FPS_REQ)
if not cap.isOpened():
    raise SystemExit(f"Failed to open camera index {CAM_INDEX}")

depth_status = "ON" if ENABLE_DEPTH and depth_estimator is not None else "OFF"
print(f"[INFO] Options={OPTIONS} | conf_min={CONF_MIN} | speak every {SPEAK_INTERVAL}s | depth={depth_status}", flush=True)

# ---------- State for logic ----------
last_region = None           # str: left/center/right
last_seen_t = 0.0            # time of last *valid* detection
first_announced = False      # first detection "Item detected..." gate
disappeared_announced = False
next_speak_t = time.time()   # schedule for scan/direction cadence
ema_fps, alpha = 0.0, 0.1

# ---------- Main loop ----------
while True:
    t0 = time.time()
    ok, frame = cap.read()
    if not ok:
        print("[WARN] Frame grab failed; retrying...", flush=True)
        continue

    # Inference; restrict classes to speed up if you like:
    results = model.predict(
        source=frame,
        imgsz=640,
        conf=0.01,   # keep low here; we'll filter with CONF_MIN
        iou=0.5,
        verbose=False,
        classes=list(ALLOWED_IDS) if ALLOWED_IDS else None  # None => all classes
    )
    r = results[0]
    annotated = frame.copy()

    # Draw and pick best target
    found, region, conf, box = best_allowed_detection(r, CONF_MIN)
    if found:
        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(annotated, f"{OPTIONS[0]} {conf:.2f}", (x1, max(0, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        last_region = region
        last_seen_t = t0
        
        # Update depth estimator with current frame, box, and class name (if enabled)
        if depth_estimator is not None:
            depth_estimator.update(frame, box, OPTIONS[0])

    # FPS overlay
    dt = max(time.time() - t0, 1e-6)
    fps = 1.0 / dt
    ema_fps = fps if ema_fps == 0 else (1 - alpha) * ema_fps + alpha * fps
    cv2.putText(annotated, f"FPS: {ema_fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    now = time.time()
    status_text = ""

    # --- Speech & status logic (cadenced every SPEAK_INTERVAL) ---
    # 1) First detection -> speak immediately once
    if found and not first_announced:
        text = f"Item detected. It's to your {region}."
        speaker.say(text)
        print(f"[SAY] {text}", flush=True)
        first_announced = True
        disappeared_announced = False
        next_speak_t = now + SPEAK_INTERVAL  # reset cadence
        status_text = f"{OPTIONS[0].capitalize()} → {region.upper()}"

    # 2) No detection -> if it just disappeared, announce once
    elif (not found) and last_seen_t > 0 and not disappeared_announced and (now - last_seen_t) >= DISAPPEAR_SECS:
        text = "Item disappeared."
        speaker.say(text)
        print(f"[SAY] {text}", flush=True)
        disappeared_announced = True
        first_announced = False
        next_speak_t = now + SPEAK_INTERVAL
        status_text = "DISAPPEARED"

    # 3) Cadenced speech every SPEAK_INTERVAL
    if now >= next_speak_t:
        if found or (last_region is not None and (now - last_seen_t) < DISAPPEAR_SECS):
            # speak last known direction while it's considered present
            text = f"{last_region}"
            speaker.say(text)
            print(f"[SAY] {text}", flush=True)
            status_text = f"{OPTIONS[0].capitalize()} → {last_region.upper()}"
        else:
            text = "scanning"
            speaker.say(text)
            print(f"[SAY] {text}", flush=True)
            status_text = "SCANNING"
        next_speak_t = now + SPEAK_INTERVAL

    # HUD text
    if status_text:
        cv2.putText(annotated, status_text, (FRAME_W//2 - 140, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)

    cv2.imshow("YOLOv8 — finite options", annotated)
    if (cv2.waitKey(1) & 0xFF) in (27, ord('q')):
        break

cap.release()
cv2.destroyAllWindows()

# Clean up depth estimator thread
if depth_estimator is not None:
    depth_estimator.stop()
    print("[INFO] Depth estimator stopped", flush=True)
