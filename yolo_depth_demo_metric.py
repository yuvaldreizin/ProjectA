import math, time, os
from pathlib import Path
import numpy as np
import cv2 as cv
import onnxruntime as ort
from ultralytics import YOLO

# -------- CONFIG --------
MODEL_DAV2 = r"models\depth_anything_v2_vitb_indoor_dynamic (1).onnx"  # your file (dynamic)
IS_METRIC_MODEL = False                         # dynamic -> False
YOLO_WEIGHTS = "yolov8n.pt"
CLASSES_TO_REPORT = { "bottle", "cup"} # which classes to show
KNOWN_HEIGHTS = { "bottle": 0.25, "cup": 0.10}  # meters (approx)
SMOOTH_ALPHA = 0.6                              # EMA for displayed distance
WINDOW_TITLE = "RGB | DAV2 dynamic (ONNX) + YOLO (auto-scale)"
# ------------------------

def round14(n): return int(round(n/14.0)*14)

def approx_intrinsics(w, h, hfov_deg=60.0):
    hfov = math.radians(hfov_deg)
    fx = (0.5*w)/math.tan(0.5*hfov)
    fy = fx*(h/w)
    cx, cy = w/2.0, h/2.0
    return fx, fy, cx, cy

def preprocess_dynamic(bgr, W, H):
    h, w = bgr.shape[:2]
    scale = min(W/w, H/h)
    nw, nh = int(w*scale), int(h*scale)
    resized = cv.resize(bgr, (nw, nh), interpolation=cv.INTER_LINEAR)
    pad = np.zeros((H, W, 3), dtype=np.uint8)
    pad[:nh, :nw] = resized
    rgb = cv.cvtColor(pad, cv.COLOR_BGR2RGB)  # IMPORTANT for DAV2
    x = rgb.astype(np.float32)/255.0
    x = x.transpose(2,0,1)[None, ...]         # NCHW
    return x, (h, w, nh, nw)

def postprocess(depth_raw, ctx):
    h, w, nh, nw = ctx
    depth = depth_raw[0,0] if depth_raw.ndim==4 else depth_raw[0]
    depth = depth[:nh, :nw]
    depth = cv.resize(depth, (w, h), interpolation=cv.INTER_LINEAR)
    return depth  # relative depth (arbitrary scale)

def median_in_bbox(D, x1, y1, x2, y2):
    x1, y1 = max(0,int(x1)), max(0,int(y1))
    x2, y2 = min(D.shape[1]-1,int(x2)), min(D.shape[0]-1,int(y2))
    if x2<=x1 or y2<=y1: return float("nan")
    patch = D[y1:y2+1, x1:x2+1].reshape(-1)
    return float(np.median(patch)) if patch.size else float("nan")

# ---- ONNX session (CPU; install onnxruntime-gpu + use CUDAExecutionProvider for speed) ----
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
providers = ["CPUExecutionProvider"]
sess = ort.InferenceSession(MODEL_DAV2, sess_options=so, providers=providers)
inp = sess.get_inputs()[0]

# ---- YOLO ----
det = YOLO(YOLO_WEIGHTS)

# ---- Webcam ----
cap = cv.VideoCapture(0)
if not cap.isOpened(): raise SystemExit("Webcam not found")

emaZ = None
scale = 1.0   # auto-learned scale (Z_meters = scale * D_rel)
last_print = 0.0
save_dir = Path("captures"); save_dir.mkdir(exist_ok=True)

print("[info] Press 's' to save depth .npy, 'q'/ESC to quit")

while True:
    ok, frame = cap.read()
    if not ok: break
    h, w = frame.shape[:2]
    fx, fy, cx, cy = approx_intrinsics(w, h, hfov_deg=60.0)

    # pick a valid input size (multiple of 14; keep moderate for speed)
    H = round14(min(384, h))
    W = round14(min(384, w))

    # depth (relative)
    x, ctx = preprocess_dynamic(frame, W, H)
    Drel = postprocess(sess.run(None, {inp.name: x})[0], ctx)  # relative
    Dm = (Drel.astype(np.float32) if IS_METRIC_MODEL else (scale * Drel).astype(np.float32))

    # detection
    res = det.predict(frame, imgsz=416, conf=0.35, verbose=False)[0]

    best_txt = None
    # --- auto-scale update using known object heights ---
    # compute a per-frame scale candidate from each known object (then smooth into 'scale')
    scale_candidates = []
    for b in res.boxes:
        cls_id = int(b.cls[0].item()); name = res.names[cls_id]
        if name not in KNOWN_HEIGHTS: continue
        x1,y1,x2,y2 = map(float, b.xyxy[0].tolist())
        h_px = max(1.0, y2 - y1)
        H_real = KNOWN_HEIGHTS[name]
        Z_expected = (fy * H_real) / h_px              # pinhole geometry
        Z_model = median_in_bbox(Drel, x1,y1,x2,y2)    # model's relative depth
        if np.isfinite(Z_model) and Z_model > 1e-6:
            scale_candidates.append(Z_expected / Z_model)

    if scale_candidates:
        # robust average (median) then smooth
        s_new = float(np.median(scale_candidates))
        scale = 0.9*scale + 0.1*s_new  # slow EMA so it doesn't jitter

    # draw one reported object
    for b in res.boxes:
        cls_id = int(b.cls[0].item()); name = res.names[cls_id]
        if name not in CLASSES_TO_REPORT: continue
        x1,y1,x2,y2 = map(float, b.xyxy[0].tolist())
        u = 0.5*(x1+x2)
        z_m = median_in_bbox(Dm, x1,y1,x2,y2)
        if np.isfinite(z_m):
            emaZ = z_m if emaZ is None else (SMOOTH_ALPHA*z_m + (1-SMOOTH_ALPHA)*emaZ)
        angle = math.degrees(math.atan((u - cx)/fx))
        cv.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), (0,255,0), 2)
        txt = f"{name}: {emaZ:.2f} m (scale {scale:.2f}), angle {angle:.1f}°" if emaZ is not None else f"{name}: --"
        cv.putText(frame, txt, (int(x1), max(20,int(y1)-8)), cv.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,0), 2)
        best_txt = txt
        break

    # visualize depth (right)
    dvis = cv.normalize(Dm, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
    dvis = cv.applyColorMap(dvis, cv.COLORMAP_MAGMA)
    show = np.hstack([frame, dvis])

    if best_txt and time.time()-last_print > 0.5:
        print(best_txt); last_print = time.time()

    cv.imshow(WINDOW_TITLE, show)
    k = cv.waitKey(1) & 0xFF
    if k in (27, ord('q')): break
    if k == ord('s'):
        np.save(save_dir/"depth_latest_meters.npy", Dm.astype(np.float32))
        print("Saved numeric depth (meters) to captures/depth_latest_meters.npy")

cap.release(); cv.destroyAllWindows()
