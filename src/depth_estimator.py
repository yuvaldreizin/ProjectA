# depth_estimator.py
# Clean depth estimation module using Depth Anything V2

import threading
import time
import math
import numpy as np
import cv2
import onnxruntime as ort


class DepthEstimator:
    """
    Depth estimation using Depth Anything V2 ONNX model.
    Runs in a separate thread and computes depth at specified intervals.
    """
    
    def __init__(self, model_path, compute_interval=10.0, known_heights=None, 
                 model_input_size=384, smooth_alpha=0.6, on_distance_callback=None):
        """
        Initialize the depth estimator.
        
        Args:
            model_path: Path to the ONNX depth model
            compute_interval: How often to compute depth (seconds)
            known_heights: Dict of {class_name: height_in_meters} for scale calibration
            model_input_size: Input size for the depth model (must be multiple of 14)
            smooth_alpha: Smoothing factor for distance estimates (0-1)
            on_distance_callback: Optional callback function(distance_meters) called when distance is computed
        """
        self.compute_interval = compute_interval
        self.known_heights = known_heights or {"bottle": 0.25, "cup": 0.10}
        self.model_input_size = self._round14(model_input_size)
        self.smooth_alpha = smooth_alpha
        self.on_distance_callback = on_distance_callback
        
        # Thread-safe data sharing
        self.latest_frame = None
        self.latest_box = None
        self.latest_class_name = None
        self.estimated_distance = None
        self.lock = threading.Lock()
        self.running = True
        
        # Auto-learned scale (Z_meters = scale * D_rel)
        self.scale = 1.0
        self.ema_distance = None
        
        # Load ONNX depth model
        self.depth_sess = None
        self.depth_input = None
        try:
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.depth_sess = ort.InferenceSession(
                model_path, 
                sess_options=so,
                providers=["CPUExecutionProvider"]
            )
            self.depth_input = self.depth_sess.get_inputs()[0]
            print(f"[DEPTH] Loaded model: {model_path}", flush=True)
        except Exception as e:
            print(f"[DEPTH ERROR] Could not load depth model: {e}", flush=True)
            return
        
        # Start worker thread
        self.worker_thread = threading.Thread(target=self._worker, daemon=True)
        self.worker_thread.start()
        print(f"[DEPTH] Worker started (interval: {compute_interval}s)", flush=True)
    
    def _round14(self, n):
        """Round to nearest multiple of 14 (required by Depth Anything V2)."""
        return int(round(n / 14.0) * 14)
    
    def update(self, frame, box, class_name=None):
        """
        Update the latest frame and detection for depth calculation.
        
        Args:
            frame: BGR frame from camera
            box: Bounding box tuple (x1, y1, x2, y2)
            class_name: Optional class name for calibration
        """
        if frame is None or box is None:
            return
        
        with self.lock:
            self.latest_frame = frame.copy()
            self.latest_box = box
            self.latest_class_name = class_name
    
    def get_distance(self):
        """Get the latest estimated distance in meters."""
        with self.lock:
            return self.estimated_distance
    
    def stop(self):
        """Stop the worker thread."""
        self.running = False
    
    def _approx_intrinsics(self, w, h, hfov_deg=60.0):
        """Approximate camera intrinsics from FOV."""
        hfov = math.radians(hfov_deg)
        fx = (0.5 * w) / math.tan(0.5 * hfov)
        fy = fx * (h / w)
        cx, cy = w / 2.0, h / 2.0
        return fx, fy, cx, cy
    
    def _preprocess(self, bgr, W, H):
        """Preprocess frame for depth model (letterbox + RGB + normalize)."""
        h, w = bgr.shape[:2]
        scale = min(W / w, H / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        
        # Pad to model input size
        pad = np.zeros((H, W, 3), dtype=np.uint8)
        pad[:nh, :nw] = resized
        
        # IMPORTANT: Convert BGR to RGB for Depth Anything V2
        rgb = cv2.cvtColor(pad, cv2.COLOR_BGR2RGB)
        
        # Normalize and convert to NCHW format
        x = rgb.astype(np.float32) / 255.0
        x = x.transpose(2, 0, 1)[None, ...]
        return x, (h, w, nh, nw)
    
    def _postprocess(self, depth_raw, ctx):
        """Postprocess depth output to original frame size."""
        h, w, nh, nw = ctx
        depth = depth_raw[0, 0] if depth_raw.ndim == 4 else depth_raw[0]
        depth = depth[:nh, :nw]
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        return depth
    
    def _median_in_bbox(self, D, x1, y1, x2, y2):
        """Get median depth value within bounding box."""
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(D.shape[1] - 1, int(x2)), min(D.shape[0] - 1, int(y2))
        if x2 <= x1 or y2 <= y1:
            return float("nan")
        patch = D[y1:y2+1, x1:x2+1].reshape(-1)
        return float(np.median(patch)) if patch.size else float("nan")
    
    def _worker(self):
        """Worker thread that computes depth at specified intervals."""
        while self.running:
            time.sleep(self.compute_interval)
            
            if self.depth_sess is None:
                continue
            
            # Get latest frame and detection
            with self.lock:
                frame = self.latest_frame
                box = self.latest_box
                class_name = self.latest_class_name
            
            if frame is None or box is None:
                continue
            
            try:
                h, w = frame.shape[:2]
                fx, fy, cx, cy = self._approx_intrinsics(w, h, hfov_deg=60.0)
                
                # Run depth inference
                x, ctx = self._preprocess(frame, self.model_input_size, self.model_input_size)
                depth_raw = self.depth_sess.run(None, {self.depth_input.name: x})[0]
                D_rel = self._postprocess(depth_raw, ctx)  # Relative depth
                
                # Get median depth in bounding box
                x1, y1, x2, y2 = box
                depth_value = self._median_in_bbox(D_rel, x1, y1, x2, y2)
                
                if not np.isfinite(depth_value) or depth_value <= 1e-6:
                    continue
                
                # Auto-scale calibration using known object heights
                if class_name and class_name in self.known_heights:
                    h_px = max(1.0, y2 - y1)
                    H_real = self.known_heights[class_name]
                    Z_expected = (fy * H_real) / h_px  # Pinhole geometry
                    
                    # Update scale with slow EMA
                    scale_new = Z_expected / depth_value
                    self.scale = 0.9 * self.scale + 0.1 * scale_new
                
                # Convert to meters
                z_meters = self.scale * depth_value
                
                # Smooth the distance estimate
                if self.ema_distance is None:
                    self.ema_distance = z_meters
                else:
                    self.ema_distance = (self.smooth_alpha * z_meters + 
                                        (1 - self.smooth_alpha) * self.ema_distance)
                
                # Update shared state
                with self.lock:
                    self.estimated_distance = self.ema_distance
                
                print(f"[DEPTH] Distance: {self.ema_distance:.2f} m (scale: {self.scale:.2f})", 
                      flush=True)
                
                # Call callback if provided
                if self.on_distance_callback:
                    try:
                        self.on_distance_callback(self.ema_distance)
                    except Exception as e:
                        print(f"[DEPTH] Callback error: {e}", flush=True)
                
            except Exception as e:
                print(f"[DEPTH ERROR] {e}", flush=True)

