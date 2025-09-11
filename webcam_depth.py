# webcam_depth.py  —  Depth Anything V2 (ONNX, dynamic) + YOLO
# Fast CPU defaults, optional GPU, 2-point calibration to meters, FPS overlay.

import os, math, time, json
from pathlib import Path
import numpy as np
import cv2 as cv
import onnxruntime as ort
from ultralytics import YOLO

# ===================== CONFIG =====================
# If you want to force a specific ONNX file inside ./models/, set the exact filename here.
# Examples you might have: "depth_anything_v2_vits_indoor_dynamic.onnx", "depth_anything_v2_vitb_indoor_dynamic.onnx"
FORCE_MODEL_FILENAME = None  # e.g. "depth_anything_v2_vits_indoor_dynamic.onnx"

# Webcam size (lower = faster)
WEBCAM_W, WEBCAM_H = 640, 360

# Model input size (square). 384 is a good CPU sweet spot. 320 is faster, 448 is slower but a bit sharper.
MODEL_INPUT_HW = 384

# YOLO settings (run detection every N frames; smaller imgsz = faster)
YOLO_WEIGHTS = "yolov8n.pt"
YOLO_EVERY_N = 3
YOLO_IMGSZ = 416
CLASSES_TO_REPORT = {"bottle": 0.25, "person": 1.70}

# Depth→meters calibration (for dynamic model)
IS_METRIC_MODEL = False     # keep False; we’ll fit A,B once
A, B = 1.0, 0.0
CALIB_PATH = Path("captures/metric_scale.json")

# Camera horizontal FOV (affects fallback and angle only)
HFOV_DEG = 60.0
SMOOTH_ALPHA = 0.6
SAVE_DIR = Path("captures")
WINDOW_TITLE = "RGB | DAV2 dynamic (ONNX) + YOLO"
# ==================================================


# --------- robust model resolver (relative to file) ----------
def resolve_onnx_under_models(preferred_name_hint=None):
    here = Path(__file__).resolve().parent
    models_dir = here / "models"
    if not models_dir.exists():
        raise SystemExit(f"[error] models folder not found at: {models_dir}")

    if preferred_name_hint:
        cand = models_dir / preferred_name_hint
        if cand.exists():
            print(f"[model] Using (explicit): {cand}")
            return str(cand)

    cands = sorted(models_dir.glob("depth_anything_v2_*dynamic.onnx"))
    if not cands:
        raise SystemExit(
            "[error] No Depth-Anything v2 dynamic ONNX found under ./models.\n"
            "       Place a file like 'depth_anything_v2_vits_indoor_dynamic.onnx' there."
        )

    # prefer small/indoor if present
    order = ["vits_indoor_dynamic.onnx", "vitb_indoor_dynamic.onnx",
             "vits_outdoor_dynamic.onnx", "vitb_outdoor_dynamic.onnx",
             "vitl_indoor_dynamic.onnx", "vitl_outdoor_dynamic.onnx"]
    for tail in order:
        for p in cands:
            if p.name.endswith(tail):
                print(f"[model] Using (preferred): {p}")
                return str(p)

    print(f"[model] Using (first found): {cands[0]}")
    return str(cands[0])

MODEL_DAV2 = resolve_onnx_under_models(FORCE_MODEL_FILENAME)
print(f"[cwd] CWD: {Path.cwd()}")
print(f"[abs] Will load ONNX: {MODEL_DAV2}")

# --------- ONNX Runtime perf knobs ----------
os.environ.setdefault("OMP_NUM_THREADS", str(max(1, os.cpu_count() - 1)))
os.environ.setdefault("OMP_WAIT_POLICY", "ACTIVE")

so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
so.intra_op_num_threads = max(1, os.cpu_count() - 1)
so.inter_op_num_threads = 1
so.enable_mem_pattern = True

# Try CUDA if user has onnxruntime-gpu, else CPU.
providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
try:
    sess = ort.InferenceSession(MODEL_DAV2, sess_options=so, providers=providers)
    print("[ort] Using CUDAExecutionProvider (if available) + CPUExecutionProvider")
except Exception:
    providers = ["CPUExecutionProvider"]
    sess = ort.InferenceSession(MODEL_DAV2, sess_options=so, providers=providers)
    print("[ort] Using CPUExecutionProvider")

inp = sess.get_inputs()[0]
# Many DAV2 ONNX exports use dynamic dims (strings). Force ints:
def _as_int(x):
    return int(x) if isinstance(x, (int, np.integer)) else None
shape = inp.shape
H = _as_int(shape[2]) if len(shape) >= 4 else None
W = _as_int(shape[3]) if len(shape) >= 4 else None
if H is None or W is None:
    H = W = MODEL_INPUT_HW
    print(f"[model] Dynamic input detected; using fixed {W}x{H}")
else:
    # You can still override here to speed up:
    H = W = MODEL_INPUT_HW
    print(f"[model] Model reported size {shape[3]}x{shape[2]} → forcing {W}x{H} for speed")

# --------- camera intrinsics ----------
def approx_intrinsics(w, h, hfov_deg):
    hfov = math.radians(hfov_deg)
    fx = (0.5 * w) / math.tan(0.5 * hfov)
    fy = fx * (h / w)
    cx, cy = w/2.0, h/2.0
    return fx, fy, cx, cy

# --------- DAV2 preprocess/postprocess ----------
def preprocess(bgr, W, H):
    """Letterbox to (W,H); **convert to RGB** (important), normalize to 0..1, CHW,N=1."""
    h, w = bgr.shape[:2]
    scale = min(W/w, H/h)
    nw, nh = int(w*scale), int(h*scale)
    resized = cv.resize(bgr, (nw, nh), interpolation=cv.INTER_LINEAR)
    pad = np.zeros((H, W, 3), dtype=np.uint8)
    pad[:nh, :nw] = resized
    rgb = cv.cvtColor(pad, cv.COLOR_BGR2RGB)  # critical for accuracy
    x = rgb.astype(np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None, ...]
    return x, (h, w, nh, nw)

def postprocess(depth_raw, ctx):
    h, w, nh, nw = ctx
    depth = depth_raw[0, 0] if depth_raw.ndim == 4 else depth_raw[0]
    depth = depth[:nh, :nw]
    depth = cv.resize(depth, (w, h), interpolation=cv.INTER_LINEAR)
    return depth

def to_meters(D):
    return D.astype(np.float32) if IS_METRIC_MODEL else (A * D + B).astype(np.float32)

def median_in_bbox(D, x1, y1, x2, y2):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(D.shape[1]-1, int(x2)), min(D.shape[0]-1, int(y2))
    if x2 <= x1 or y2 <= y1:
        return float("nan")
    patch = D[y1:y2+1, x1:x2+1].reshape(-1)
    return float(np.median(patch)) if patch.size else float("nan")

def center_patch_median(D, frac=0.3):
    h, w = D.shape
    cw, ch = int(frac*w), int(frac*h)
    x1, y1 = (w - cw)//2, (h - ch)//2
    return median_in_bbox(D, x1, y1, x1+cw, y1+ch)

# --------- calibration helpers (A,B) ----------
def load_calib():
    global A, B
    if CALIB_PATH.exists():
        try:
            d = json.loads(CALIB_PATH.read_text())
            A, B = float(d.get("A", 1.0)), float(d.get("B", 0.0))
            print(f"[calib] Loaded A={A:.6f}, B={B:.6f}")
        except Exception as e:
            print("[calib] Failed to load:", e)

def save_calib():
    CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIB_PATH.write_text(json.dumps({"A": A, "B": B}, indent=2))
    print(f"[calib] Saved A={A:.6f}, B={B:.6f} -> {CALIB_PATH}")

calib_pairs = []  # list of (D_rel_center, Z_true_m)

def add_calib_pair(D_rel_frame):
    D_rel = float(center_patch_median(D_rel_frame, frac=0.30))
    if not np.isfinite(D_rel):
        print("[calib] Invalid sample, try again.")
        return
    try:
        z_true = float(input("Enter true center distance (meters): ").strip())
    except Exception:
        print("[calib] Bad input.")
        return
    calib_pairs.append((D_rel, z_true))
    print(f"[calib] Added pair: D_rel={D_rel:.6f}, Z_true={z_true:.6f}")
    if len(calib_pairs) >= 2:
        Dv = np.array([p[0] for p in calib_pairs], dtype=np.float64)
        Zv = np.array([p[1] for p in calib_pairs], dtype=np.float64)
        M = np.stack([Dv, np.ones_like(Dv)], axis=1)     # [D 1] * [A;B] = Z
        sol, _, _, _ = np.linalg.lstsq(M, Zv, rcond=None)
        global A, B
        A, B = float(sol[0]), float(sol[1])
        save_calib()

# --------- load YOLO ----------
det = YOLO(YOLO_WEIGHTS)

# --------- webcam ----------
cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FRAME_WIDTH, WEBCAM_W)
cap.set(cv.CAP_PROP_FRAME_HEIGHT, WEBCAM_H)
if not cap.isOpened():
    raise SystemExit("Webcam not found")

fx = fy = cx = cy = None
ema = None
last_print = 0.0
SAVE_DIR.mkdir(exist_ok=True, parents=True)
load_calib()

# FPS tracking
frame_count, fps = 0, 0.0
t0 = time.time()

print("[info] Hotkeys: 'c' calibrate (type meters), 's' save depth .npy, 'q'/ESC quit")

i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break

    h, w = frame.shape[:2]
    if fx is None:
        fx, fy, cx, cy = approx_intrinsics(w, h, HFOV_DEG)

    # ---- depth (relative -> meters) ----
    x, ctx = preprocess(frame, W, H)
    Draw = sess.run(None, {inp.name: x})[0]
    D_rel = postprocess(Draw, ctx)
    Dm = to_meters(D_rel)

    # ---- detection (skip frames for speed) ----
    res = None
    if i % YOLO_EVERY_N == 0:
        res = det.predict(frame, imgsz=YOLO_IMGSZ, conf=0.35, verbose=False)[0]
    i += 1

    best_txt = None
    if res is not None:
        for b in res.boxes:
            cls_id = int(b.cls[0].item())
            cls_name = res.names[cls_id]
            if cls_name not in CLASSES_TO_REPORT:
                continue

            x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
            u = 0.5 * (x1 + x2)

            z_m = median_in_bbox(Dm, x1, y1, x2, y2)
            if (not np.isfinite(z_m)) or z_m <= 0:
                h_px = max(1.0, y2 - y1)
                H_real = CLASSES_TO_REPORT[cls_name]
                z_m = (fy * H_real) / h_px

            angle_deg = math.degrees(math.atan((u - cx) / fx))
            ema = z_m if ema is None else (SMOOTH_ALPHA * z_m + (1 - SMOOTH_ALPHA) * ema)

            cv.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            txt = f"{cls_name}: {ema:.2f} m, angle {angle_deg:.1f}°"
            cv.putText(frame, txt, (int(x1), max(20, int(y1) - 8)),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            best_txt = txt
            break

    # ---- FPS ----
    frame_count += 1
    if frame_count >= 10:
        elapsed = time.time() - t0
        fps = frame_count / max(1e-6, elapsed)
        t0, frame_count = time.time(), 0
    cv.putText(frame, f"FPS: {fps:.1f}", (10, 30),
               cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    # ---- depth viz ----
    dvis = cv.normalize(Dm, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    dvis = cv.applyColorMap(dvis, cv.COLORMAP_MAGMA)
    show = np.hstack([frame, dvis])

    if best_txt and time.time() - last_print > 0.5:
        print(best_txt)
        last_print = time.time()

    cv.imshow(WINDOW_TITLE, show)
    key = cv.waitKey(1) & 0xFF
    if key in (27, ord('q')):
        break
    if key == ord('s'):
        np.save(SAVE_DIR / "depth_latest.npy", Dm.astype(np.float32))
        print("Saved numeric depth to captures/depth_latest.npy")
    if key == ord('c'):
        print("[calib] Sampling center patch…")
        add_calib_pair(D_rel)

cap.release()
cv.destroyAllWindows()


''' 
import cv2 as cv, numpy as np, onnxruntime as ort, math, time
from ultralytics import YOLO
from pathlib import Path

# ---------------- CONFIG ----------------
MODEL_DAV2 = "models/depth_anything_v2_vitb.onnx"   # your ONNX path
IS_METRIC_MODEL = False                             # True if you use the *metric* indoor/outdoor checkpoint
A, B = 1.0, 0.0                                     # scale for relative->meters, Zm = A*D + B (set after quick calibration)
YOLO_WEIGHTS = "yolov8n.pt"                         # tiny + fast
CLASSES_TO_REPORT = {"bottle": 0.25, "person": 1.70}# known heights (m) for fallback (if still not metric)
HFOV_DEG = 60.0                                     # approximate camera horizontal FOV (adjust if you know yours)
# ----------------------------------------

def approx_intrinsics(w, h, hfov_deg):
    hfov = math.radians(hfov_deg)
    fx = (0.5 * w) / math.tan(0.5 * hfov)
    fy = fx * (h / w)
    cx, cy = w/2.0, h/2.0
    return fx, fy, cx, cy

def preprocess(bgr, W, H):
    h, w = bgr.shape[:2]
    scale = min(W/w, H/h)
    nw, nh = int(w*scale), int(h*scale)
    resized = cv.resize(bgr, (nw, nh), interpolation=cv.INTER_LINEAR)
    pad = np.zeros((H, W, 3), dtype=np.uint8)
    pad[:nh, :nw] = resized
    x = pad.astype(np.float32)/255.0
    x = x.transpose(2,0,1)[None, ...]
    return x, (h, w, nh, nw)

def postprocess(depth_raw, ctx):
    h, w, nh, nw = ctx
    depth = depth_raw[0,0] if depth_raw.ndim==4 else depth_raw[0]
    depth = depth[:nh, :nw]
    depth = cv.resize(depth, (w, h), interpolation=cv.INTER_LINEAR)
    return depth

def to_meters(D):
    return D.astype(np.float32) if IS_METRIC_MODEL else (A*D + B).astype(np.float32)

def median_in_bbox(D, x1, y1, x2, y2):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(D.shape[1]-1, int(x2)), min(D.shape[0]-1, int(y2))
    if x2 <= x1 or y2 <= y1: return float("nan")
    patch = D[y1:y2+1, x1:x2+1].reshape(-1)
    if patch.size == 0: return float("nan")
    return float(np.median(patch))

# ---- Load models
sess = ort.InferenceSession(MODEL_DAV2, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0]; _, _, H, W = inp.shape
det = YOLO(YOLO_WEIGHTS)

cap = cv.VideoCapture(0)
if not cap.isOpened(): raise SystemExit("Webcam not found")

fx = fy = cx = cy = None
ema = None; alpha = 0.6
last_print = 0
save_dir = Path("captures"); save_dir.mkdir(exist_ok=True)

while True:
    ok, frame = cap.read()
    if not ok: break
    h, w = frame.shape[:2]
    if fx is None: fx, fy, cx, cy = approx_intrinsics(w, h, HFOV_DEG)

    # depth
    x, ctx = preprocess(frame, W, H)
    Draw = sess.run(None, {inp.name: x})[0]
    D = postprocess(Draw, ctx)
    Dm = to_meters(D)

    # detection (one pass per frame; you can lower imgsz or raise conf for speed)
    res = det.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]

    best_txt = None
    for b in res.boxes:
        cls_id = int(b.cls[0].item())
        cls_name = res.names[cls_id]
        if cls_name not in CLASSES_TO_REPORT:  # limit to bottle/person for now
            continue
        x1,y1,x2,y2 = map(float, b.xyxy[0].tolist())
        u = 0.5*(x1+x2); v = 0.5*(y1+y2)

        # depth at bbox (median) -> meters (if calibrated/metric)
        z_m = median_in_bbox(Dm, x1, y1, x2, y2)

        # fallback if not metric or z invalid: known-size formula Z = fy * H / h_px
        if (not np.isfinite(z_m)) or z_m <= 0:
            h_px = max(1.0, y2-y1)
            H_real = CLASSES_TO_REPORT[cls_name]
            z_m = (fy * H_real) / h_px

        # left/right angle from center (radians)
        angle = math.atan(((u - cx)/fx))

        # smooth
        ema = z_m if ema is None else (alpha*z_m + (1-alpha)*ema)

        # draw
        cv.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), (0,255,0), 2)
        txt = f"{cls_name}: {ema:.2f} m, angle {math.degrees(angle):.1f}°"
        cv.putText(frame, txt, (int(x1), max(20,int(y1)-8)), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        best_txt = txt
        break  # only first matching object (remove to show all)

    # visualize depth too (right panel), while keeping numeric values available
    dvis = cv.normalize(Dm, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    dvis = cv.applyColorMap(dvis, cv.COLORMAP_MAGMA)
    show = np.hstack([frame, dvis])

    if best_txt and time.time()-last_print > 0.5:
        print(best_txt)  # prints to console for logging/telemetry
        last_print = time.time()

    cv.imshow("RGB | DepthAnythingV2 + YOLO", show)
    key = cv.waitKey(1) & 0xFF
    if key in (27, ord('q')): break
    if key == ord('s'):
        np.save(save_dir/"depth_latest.npy", Dm.astype(np.float32))
        print("Saved numeric depth to captures/depth_latest.npy")

cap.release(); cv.destroyAllWindows()
