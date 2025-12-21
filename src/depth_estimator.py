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
    
    def __init__(self, model_path, compute_interval=2.5, known_heights=None, 
                 model_input_size=384, smooth_alpha=0.6, on_distance_callback=None, 
                 camera_hfov=70.0, change_threshold=0.30, max_silent_interval=5.0):
        """
        Initialize the depth estimator.
        
        Args:
            model_path: Path to the ONNX depth model
            compute_interval: How often to compute depth (seconds) - default 2.5s
            known_heights: Dict of {class_name: height_in_meters} for scale calibration
            model_input_size: Input size for the depth model (must be multiple of 14)
            smooth_alpha: Smoothing factor for distance estimates (0-1)
            on_distance_callback: Optional callback function(distance_meters) called when distance is computed
            camera_hfov: Camera horizontal field of view in degrees (default: 70, typical webcam)
            change_threshold: Minimum relative change (0-1) to trigger announcement (default: 0.40 = 40%)
            max_silent_interval: Max seconds without announcement before forcing one (default: 5.0s)
        """
        self.compute_interval = compute_interval
        self.known_heights = known_heights or {"bottle": 0.30, "cup": 0.10, "sunglasses": 0.05}
        self.model_input_size = self._round14(model_input_size)
        self.smooth_alpha = smooth_alpha
        self.on_distance_callback = on_distance_callback
        self.camera_hfov = camera_hfov
        self.change_threshold = change_threshold
        self.max_silent_interval = max_silent_interval
        
        # Thread-safe data sharing
        self.latest_frame = None
        self.latest_box = None
        self.latest_class_name = None
        self.estimated_distance = None
        self.latest_depth_map = None  # Store the depth map for visualization
        self.lock = threading.Lock()
        self.running = True
        
        # Auto-learned scale (Z_meters = scale * D_rel)
        self.scale = None  # Start with None, will be set on first calibration
        self.scale_calibration_count = 0  # Track how many calibrations we've done
        self.ema_distance = None
        
        # Smart announcement state machine
        self.last_announced_distance = None  # Last distance that was announced
        self.last_announcement_time = 0.0     # When we last announced
        self.first_detection = True           # Flag for first detection
        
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
    
    def update(self, frame, box=None, class_name=None):
        """
        Update the latest frame and detection for depth calculation.
        
        Args:
            frame: BGR frame from camera
            box: Bounding box tuple (x1, y1, x2, y2) - optional, if None computes full frame depth
            class_name: Optional class name for calibration
        """
        if frame is None:
            return
        
        with self.lock:
            self.latest_frame = frame.copy()
            self.latest_box = box
            self.latest_class_name = class_name
    
    def get_distance(self):
        """Get the latest estimated distance in meters."""
        with self.lock:
            return self.estimated_distance
    
    def get_depth_map(self):
        """Get the latest depth map for visualization."""
        with self.lock:
            return self.latest_depth_map
    
    def clear(self):
        """Clear the latest frame and detection data (call when no object detected)."""
        with self.lock:
            self.latest_frame = None
            self.latest_box = None
            self.latest_class_name = None
            self.latest_depth_map = None  # Clear depth map visualization
            # Reset announcement state for next detection
            self.first_detection = True
            self.last_announced_distance = None
            self.last_announcement_time = 0.0
    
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
            # Get latest frame and detection FIRST (before sleeping)
            with self.lock:
                frame = self.latest_frame
                box = self.latest_box
                class_name = self.latest_class_name
                is_first = self.first_detection
            
            if self.depth_sess is None:
                time.sleep(self.compute_interval)
                continue
            
            if frame is None:
                time.sleep(self.compute_interval)
                continue
            
            try:
                h, w = frame.shape[:2]
                fx, fy, cx, cy = self._approx_intrinsics(w, h, hfov_deg=self.camera_hfov)
                
                # Run depth inference
                x, ctx = self._preprocess(frame, self.model_input_size, self.model_input_size)
                depth_raw = self.depth_sess.run(None, {self.depth_input.name: x})[0]
                D_rel = self._postprocess(depth_raw, ctx)  # Relative depth
                
                # Always store depth map for visualization
                with self.lock:
                    self.latest_depth_map = D_rel
                
                # Only compute distance if we have a detection box
                if box is None:
                    time.sleep(self.compute_interval)
                    continue
                
                # Get median depth in bounding box
                x1, y1, x2, y2 = box
                depth_value = self._median_in_bbox(D_rel, x1, y1, x2, y2)
                
                if not np.isfinite(depth_value) or depth_value <= 1e-6:
                    time.sleep(self.compute_interval)
                    continue
                
                # Calculate distance using pinhole geometry when we have known object
                z_meters = None
                if class_name and class_name in self.known_heights:
                    h_px = max(1.0, y2 - y1)
                    H_real = self.known_heights[class_name]
                    z_pinhole = (fy * H_real) / h_px  # Direct pinhole calculation
                    
                    # Auto-scale calibration for depth model
                    scale_new = z_pinhole / depth_value
                    
                    # Fast convergence for first few calibrations, then slower
                    if self.scale is None:
                        # First calibration - use it directly
                        self.scale = scale_new
                        self.scale_calibration_count = 1
                    elif self.scale_calibration_count < 5:
                        # First 5 calibrations - fast learning (50% weight to new)
                        self.scale = 0.5 * self.scale + 0.5 * scale_new
                        self.scale_calibration_count += 1
                    else:
                        # After 5 calibrations - slower updates (20% weight to new)
                        self.scale = 0.8 * self.scale + 0.2 * scale_new
                    
                    # Use pinhole geometry directly for better accuracy
                    z_meters = z_pinhole
                else:
                    # No known object - use scaled depth if available
                    if self.scale is not None:
                        z_meters = self.scale * depth_value
                    else:
                        # No calibration yet - skip
                        continue
                
                # Smooth the distance estimate (but less aggressively)
                if self.ema_distance is None:
                    self.ema_distance = z_meters
                else:
                    # Use lighter smoothing for faster response
                    self.ema_distance = (0.7 * z_meters + 0.3 * self.ema_distance)
                
                # Update shared state
                with self.lock:
                    self.estimated_distance = self.ema_distance
                    self.latest_depth_map = D_rel  # Store depth map for visualization
                
                # ========== SMART ANNOUNCEMENT STATE MACHINE ==========
                current_time = time.time()
                should_announce = False
                announcement_reason = ""
                
                if self.first_detection:
                    # STATE: First detection - always announce
                    should_announce = True
                    announcement_reason = "FIRST DETECTION"
                    self.first_detection = False
                    self.last_announced_distance = self.ema_distance
                    self.last_announcement_time = current_time
                    
                elif self.last_announced_distance is not None:
                    # Calculate change percentage
                    distance_change = abs(self.ema_distance - self.last_announced_distance)
                    change_ratio = distance_change / max(self.last_announced_distance, 0.01)
                    time_since_announcement = current_time - self.last_announcement_time
                    
                    if change_ratio >= self.change_threshold:
                        # STATE: Big change (≥40%) - announce immediately
                        should_announce = True
                        announcement_reason = f"BIG CHANGE ({change_ratio*100:.0f}%)"
                        self.last_announced_distance = self.ema_distance
                        self.last_announcement_time = current_time
                        
                    elif time_since_announcement >= self.max_silent_interval:
                        # STATE: Max silent time reached (5s) - force announcement
                        should_announce = True
                        announcement_reason = f"PERIODIC ({change_ratio*100:.0f}% change)"
                        self.last_announced_distance = self.ema_distance
                        self.last_announcement_time = current_time
                    else:
                        # STATE: Small change, not enough time - stay silent
                        announcement_reason = f"SILENT (only {change_ratio*100:.0f}% change, {time_since_announcement:.1f}s elapsed)"
                
                # Call callback only if we should announce
                if should_announce and self.on_distance_callback:
                    try:
                        self.on_distance_callback(self.ema_distance)
                    except Exception as e:
                        print(f"[DEPTH] Callback error: {e}", flush=True)
                
            except Exception as e:
                print(f"[DEPTH ERROR] {e}", flush=True)
            
            # Sleep at the END so first detection processes immediately
            time.sleep(self.compute_interval)

