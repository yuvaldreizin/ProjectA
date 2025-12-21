# yolo_finite_webcam.py
# Finite labels + periodic speech + first-detect + disappeared logic

import os, sys, time, threading, queue
from datetime import datetime
import wave
import numpy as np
import cv2
from ultralytics import YOLO
from sound_output import speak_direction
from depth_estimator import DepthEstimator

# Try to import pyaudio for audio recording
try:
    import pyaudio
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False
    print("[WARN] pyaudio not installed. Recording will be video-only.", flush=True)
    print("[INFO] To enable audio: pip install pyaudio", flush=True)

# Try to import moviepy for video+audio merging (safer than external ffmpeg)
try:
    # MoviePy 2.x uses different import structure
    from moviepy import VideoFileClip, AudioFileClip
    MOVIEPY_AVAILABLE = True
    print("[INFO] MoviePy loaded successfully!", flush=True)
except ImportError:
    # Try old MoviePy 1.x import
    try:
        from moviepy.editor import VideoFileClip, AudioFileClip
        MOVIEPY_AVAILABLE = True
        print("[INFO] MoviePy loaded successfully!", flush=True)
    except ImportError as e:
        MOVIEPY_AVAILABLE = False
        print(f"[WARN] moviepy import failed: {e}", flush=True)
        if AUDIO_AVAILABLE:
            print("[WARN] Audio and video will be saved separately.", flush=True)
            print("[INFO] To merge them: pip install moviepy", flush=True)
except Exception as e:
    MOVIEPY_AVAILABLE = False
    print(f"[ERROR] moviepy import error: {e}", flush=True)
    if AUDIO_AVAILABLE:
        print("[WARN] Audio and video will be saved separately.", flush=True)

# ---------------- CONFIG ----------------
MODEL_PATH = "yolo8/yolov8n.pt"      # or your trained weights: "runs/detect/train/weights/best.pt"
DEPTH_MODEL = r"models\depth_anything_v2_vitb_indoor_dynamic.onnx"
OPTIONS    = ["bottle"]        # finite set of allowed labels (must exist in model.names)
CONF_MIN   = 0.15              # below this -> unknown

# Video Source Selection
USE_STREAM = True             # True = HTTP/TCP Stream, False = Webcam (default)

# Webcam settings (used when USE_STREAM = False)
CAM_INDEX = 0                  # Webcam index (usually 0)
FORCE_DIRECTSHOW = True        # Windows: use DirectShow for stable capture

# HTTP/TCP Stream settings (used when USE_STREAM = True)
STREAM_IP  = "192.168.238.52"   # IP address of your camera/stream source
STREAM_PORT = "81"             # Port number (typically 81 for ESP32-CAM, 8080 for others)
STREAM_PATH = "/stream"        # Stream endpoint path

FRAME_W, FRAME_H, FPS_REQ = 640, 480, 30
SPEAK_INTERVAL = 2.0           # seconds (cadence for speech)
DEPTH_INTERVAL = 2.5           # seconds (how often to check depth - smart announcements)
DEPTH_CHANGE_THRESHOLD = 0.30  # 30% change required to announce immediately  
DEPTH_MAX_SILENT = 5.0         # seconds - max time without announcement before forcing one
DISAPPEAR_SECS = 1.0           # seconds without detections => "item disappeared"
UNKNOWN_TAG = "unknown"
ENABLE_DEPTH = True            # Set to False to disable depth estimation (saves CPU/memory)
SHOW_DEPTH_MAP = False         # Set to True to show depth visualization window (Depth Anything V2 output)
KNOWN_HEIGHTS = {"bottle": 0.30, "cup": 0.10, "sunglasses": 0.05}  # known object heights in meters for depth calibration
CAMERA_HFOV = 70.0             # Camera horizontal field of view in degrees (adjust if depth is wrong: 60-80 typical)

# Recording settings
RECORDING_FOLDER = "recordings"  # Folder to save recordings
# FPS is auto-detected from actual stream frame rate
# ---------------------------------------

# Unbuffer console prints (so you see logs immediately)
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass

# Setup DirectShow for Windows webcam (if using webcam mode)
if not USE_STREAM and FORCE_DIRECTSHOW:
    os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

# ---------- Audio Recorder (for screen recording with audio) ----------
class AudioRecorder:
    """Records audio from speakers (system audio output) to WAV file in a background thread."""
    def __init__(self, output_path, sample_rate=44100, channels=2, chunk_size=1024):
        if not AUDIO_AVAILABLE:
            raise RuntimeError("pyaudio not available")
        
        self.output_path = output_path
        self.sample_rate = sample_rate
        self.channels = channels
        self.chunk_size = chunk_size
        self.is_recording = False
        self.frames = []
        self.thread = None
        self.audio = pyaudio.PyAudio()
        self.loopback_device = None
        
        # Try to find Windows loopback device (Stereo Mix / What U Hear)
        self._find_loopback_device()
        
    def _find_loopback_device(self):
        """Find loopback device for recording system audio (speakers output)."""
        try:
            # On Windows, look for WASAPI loopback device
            host_api_count = self.audio.get_host_api_count()
            for i in range(host_api_count):
                host_api = self.audio.get_host_api_info_by_index(i)
                if 'WASAPI' in host_api.get('name', ''):
                    # Found WASAPI, now look for loopback devices
                    for j in range(host_api.get('deviceCount', 0)):
                        dev_index = self.audio.get_host_api_info_by_index(i)['devices'][j]
                        dev_info = self.audio.get_device_info_by_index(dev_index)
                        # Loopback devices have "Stereo Mix" or are output devices we can use as input
                        if dev_info.get('maxInputChannels', 0) > 0:
                            name = dev_info.get('name', '').lower()
                            if 'stereo mix' in name or 'wave out' in name or 'loopback' in name:
                                self.loopback_device = dev_index
                                print(f"[AUDIO] Found loopback device: {dev_info.get('name')}", flush=True)
                                return
            
            # If no specific loopback found, try default input (might be Stereo Mix if enabled)
            print(f"[AUDIO] Using default input device for speaker recording", flush=True)
            print(f"[AUDIO] Note: Enable 'Stereo Mix' in Windows Sound settings for speaker audio", flush=True)
            
        except Exception as e:
            print(f"[AUDIO] Could not find loopback device: {e}", flush=True)
        
    def start(self):
        """Start recording audio in background thread."""
        self.is_recording = True
        self.frames = []
        self.thread = threading.Thread(target=self._record, daemon=True)
        self.thread.start()
        
    def _record(self):
        """Background thread recording function."""
        try:
            # Try to open loopback device, fallback to default
            stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=self.loopback_device,
                frames_per_buffer=self.chunk_size
            )
            
            while self.is_recording:
                try:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    self.frames.append(data)
                except Exception as e:
                    print(f"[AUDIO ERROR] {e}", flush=True)
                    break
            
            stream.stop_stream()
            stream.close()
        except Exception as e:
            print(f"[AUDIO ERROR] Failed to start speaker recording: {e}", flush=True)
            print(f"[AUDIO HELP] Enable 'Stereo Mix' in Windows Sound Control Panel:", flush=True)
            print(f"[AUDIO HELP] 1. Right-click speaker icon → Sounds", flush=True)
            print(f"[AUDIO HELP] 2. Recording tab → Right-click → Show Disabled Devices", flush=True)
            print(f"[AUDIO HELP] 3. Enable 'Stereo Mix' → Set as Default", flush=True)
    
    def stop(self):
        """Stop recording and save to file."""
        self.is_recording = False
        if self.thread:
            self.thread.join(timeout=2.0)
        
        # Save audio to WAV file
        try:
            if len(self.frames) == 0:
                print(f"[AUDIO WARN] No audio recorded - check Stereo Mix is enabled", flush=True)
                return False
                
            wf = wave.open(self.output_path, 'wb')
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.audio.get_sample_size(pyaudio.paInt16))
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(self.frames))
            wf.close()
            return True
        except Exception as e:
            print(f"[AUDIO ERROR] Failed to save audio: {e}", flush=True)
            return False
    
    def cleanup(self):
        """Clean up audio resources."""
        try:
            self.audio.terminate()
        except:
            pass

# ---------- Tiny speech worker (non-blocking) with priority ----------
class Speaker:
    """Drop old messages, speak only the latest, non-blocking. Depth announcements have priority."""
    def __init__(self):
        self.q = queue.Queue(maxsize=3)  # Increased queue size
        self.lock = threading.Lock()
        self.priority_message = None  # For high-priority messages (depth)
        t = threading.Thread(target=self._worker, daemon=True)
        t.start()
    
    def say(self, text: str, priority=False):
        """Say text. If priority=True, it won't be overwritten."""
        with self.lock:
            if priority:
                # High priority (depth) - store separately and clear queue for it
                self.priority_message = text
                # Clear regular queue to make room
                while not self.q.empty():
                    try:
                        self.q.get_nowait()
                    except queue.Empty:
                        break
                # Add priority message
                try:
                    self.q.put_nowait(text)
                except queue.Full:
                    pass
            else:
                # Low priority (direction) - only add if no priority message waiting
                if self.priority_message is None:
                    # Drop old low-priority messages
                    while self.q.qsize() > 1:
                        try:
                            self.q.get_nowait()
                        except queue.Empty:
                            break
                    try:
                        self.q.put_nowait(text)
                    except queue.Full:
                        pass
    
    def _worker(self):
        while True:
            text = self.q.get()
            # Clear priority flag after getting message
            with self.lock:
                if text == self.priority_message:
                    self.priority_message = None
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
    print(f"[DEPTH ANNOUNCE] Calling speaker.say('{text}', priority=True)", flush=True)
    speaker.say(text, priority=True)  # High priority - won't be overwritten!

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
            on_distance_callback=announce_distance,
            camera_hfov=CAMERA_HFOV,
            change_threshold=DEPTH_CHANGE_THRESHOLD,
            max_silent_interval=DEPTH_MAX_SILENT
        )
        print(f"[INFO] Depth estimation enabled (check every {DEPTH_INTERVAL}s, announce if >{DEPTH_CHANGE_THRESHOLD*100:.0f}% change or >{DEPTH_MAX_SILENT}s)", flush=True)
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
    """Determine horizontal region based on x position only."""
    third_w = width // 3
    
    # Horizontal position only (ignore vertical)
    if x_center < third_w:
        return "left"
    elif x_center >= 2 * third_w:
        return "right"
    else:
        return "center"

def best_allowed_detection(res, frame_width, frame_height, conf_min=CONF_MIN):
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
            best = (region_of(x_center, y_center, frame_width, frame_height), (x1, y1, x2, y2), conf)
    if best is None:
        return False, None, None, None
    region, box, conf = best
    return True, region, conf, box

# ---------- Video Source Setup ----------
if USE_STREAM:
    # HTTP/TCP Stream mode
    STREAM_URL = f"http://{STREAM_IP}:{STREAM_PORT}{STREAM_PATH}"
    print(f"[INFO] Connecting to HTTP stream: {STREAM_URL}", flush=True)
    cap = cv2.VideoCapture(STREAM_URL)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Failed to connect to video stream at {STREAM_URL}\n"
                         f"        Please check:\n"
                         f"        1. IP address ({STREAM_IP}) is correct\n"
                         f"        2. Stream is accessible at {STREAM_URL}\n"
                         f"        3. Your device is on the same network")
else:
    # Webcam mode (default)
    print(f"[INFO] Opening webcam (index: {CAM_INDEX})...", flush=True)
    backend = cv2.CAP_DSHOW if FORCE_DIRECTSHOW else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAM_INDEX, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_FPS, FPS_REQ)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Failed to open webcam at index {CAM_INDEX}")

depth_status = "ON" if ENABLE_DEPTH and depth_estimator is not None else "OFF"
print(f"[INFO] Options={OPTIONS} | conf_min={CONF_MIN} | speak every {SPEAK_INTERVAL}s | depth={depth_status}", flush=True)

# ---------- Recording setup ----------
# Create recordings folder if it doesn't exist
if not os.path.exists(RECORDING_FOLDER):
    os.makedirs(RECORDING_FOLDER)
    print(f"[INFO] Created recordings folder: {RECORDING_FOLDER}", flush=True)

is_recording = False
video_writer = None
audio_recorder = None
recording_start_time = None
current_recording_path = None
temp_video_path = None
temp_audio_path = None

if AUDIO_AVAILABLE:
    if MOVIEPY_AVAILABLE:
        print(f"[INFO] Press 'r' to start/stop recording (MP4 with video + speaker audio, auto FPS)", flush=True)
        print(f"[INFO] Speaker audio: Enable 'Stereo Mix' in Windows Sound settings", flush=True)
    else:
        print(f"[INFO] Press 'r' to start/stop recording (video + audio saved separately)", flush=True)
        print(f"[INFO] To merge them into one file: pip install moviepy", flush=True)
else:
    print(f"[INFO] Press 'r' to start/stop recording (MP4 video only, auto FPS)", flush=True)
    print(f"[INFO] Install pyaudio for speaker audio: pip install pyaudio", flush=True)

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
    
    # Get actual frame dimensions
    frame_height, frame_width = frame.shape[:2]

    # Draw and pick best target
    found, region, conf, box = best_allowed_detection(r, frame_width, frame_height, CONF_MIN)
    
    # Always update depth estimator with frame for visualization
    if depth_estimator is not None:
        if found:
            # Object detected - update with frame, box, and class name
            depth_estimator.update(frame, box, OPTIONS[0])
        else:
            # No object - update with frame only (for visualization, no distance calculation)
            depth_estimator.update(frame, None, None)
    
    if found:
        x1, y1, x2, y2 = box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(annotated, f"{OPTIONS[0]} {conf:.2f}", (x1, max(0, y1-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        last_region = region
        last_seen_t = t0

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
        frame_height, frame_width = annotated.shape[:2]
        cv2.putText(annotated, status_text, (frame_width//2 - 140, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    
    # Recording status overlay
    if is_recording:
        # Calculate recording duration
        elapsed = time.time() - recording_start_time
        mins, secs = divmod(int(elapsed), 60)
        rec_text = f"REC {mins:02d}:{secs:02d}"
        
        # Get actual frame dimensions for overlay positioning
        frame_height, frame_width = annotated.shape[:2]
        
        # Red circle indicator
        cv2.circle(annotated, (frame_width - 80, 30), 8, (0, 0, 255), -1)
        cv2.putText(annotated, rec_text, (frame_width - 130, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Write frame to video file
        if video_writer is not None and video_writer.isOpened():
            video_writer.write(annotated)

    cv2.imshow("YOLOv8 — finite options", annotated)
    
    # Show depth map visualization if enabled
    if SHOW_DEPTH_MAP and depth_estimator is not None:
        depth_map = depth_estimator.get_depth_map()
        if depth_map is not None:
            # Normalize depth map to 0-255 range
            depth_normalized = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX)
            depth_normalized = depth_normalized.astype(np.uint8)
            
            # Apply colormap (TURBO for better visualization)
            depth_colored = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_TURBO)
            
            # Resize to match camera view if needed
            if depth_colored.shape[:2] != (frame_height, frame_width):
                depth_colored = cv2.resize(depth_colored, (frame_width, frame_height))
            
            # Add text overlay
            cv2.putText(depth_colored, "Depth Map (Depth Anything V2)", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(depth_colored, "Close: RED | Far: BLUE", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow("Depth Map", depth_colored)
    
    # Keyboard controls
    key = cv2.waitKey(1) & 0xFF
    
    # Toggle recording with 'r' key
    if key == ord('r'):
        if not is_recording:
            # Start recording
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Use temp files for video and audio, then merge with FFmpeg
            temp_video_path = os.path.join(RECORDING_FOLDER, f"temp_video_{timestamp}.mp4")
            temp_audio_path = os.path.join(RECORDING_FOLDER, f"temp_audio_{timestamp}.wav")
            current_recording_path = os.path.join(RECORDING_FOLDER, f"recording_{timestamp}.mp4")
            
            # Get actual frame dimensions (important for streams where size may vary)
            actual_height, actual_width = annotated.shape[:2]
            
            # Auto-detect FPS from actual stream frame rate (ema_fps)
            # This captures frames exactly as they arrive and plays back at the same speed
            # Fallback to 15 FPS if FPS hasn't stabilized yet
            recording_fps_actual = max(ema_fps, 5.0) if ema_fps > 1.0 else 15.0
            
            # Initialize video writer with MP4V codec (MPEG-4, built into OpenCV)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(
                temp_video_path,
                fourcc,
                recording_fps_actual,
                (actual_width, actual_height)
            )
            
            if video_writer.isOpened():
                # Start audio recording if available
                if AUDIO_AVAILABLE:
                    try:
                        audio_recorder = AudioRecorder(temp_audio_path)
                        audio_recorder.start()
                    except Exception as e:
                        print(f"[WARN] Audio recording failed: {e}", flush=True)
                        audio_recorder = None
                
                is_recording = True
                recording_start_time = time.time()
                status_msg = "with audio" if AUDIO_AVAILABLE and audio_recorder else "video only"
                print(f"[RECORDING] Started ({status_msg}) - Auto-detected FPS: {recording_fps_actual:.1f}", flush=True)
                print(f"[RECORDING] Saving to: {current_recording_path}", flush=True)
            else:
                print(f"[ERROR] Failed to start recording", flush=True)
                video_writer = None
        else:
            # Stop recording
            is_recording = False
            elapsed = time.time() - recording_start_time
            
            # Stop video recording
            if video_writer is not None:
                video_writer.release()
                video_writer = None
            
            # Stop audio recording
            audio_saved = False
            if audio_recorder is not None:
                audio_saved = audio_recorder.stop()
                audio_recorder.cleanup()
                audio_recorder = None
            
            # Merge video and audio if both exist
            if audio_saved and AUDIO_AVAILABLE and os.path.exists(temp_video_path) and os.path.exists(temp_audio_path):
                if MOVIEPY_AVAILABLE:
                    print(f"[RECORDING] Merging video and audio...", flush=True)
                    try:
                        # Use moviepy to merge video and audio (safe Python library)
                        video_clip = VideoFileClip(temp_video_path)
                        audio_clip = AudioFileClip(temp_audio_path)
                        
                        # MoviePy 2.x uses with_audio instead of set_audio
                        try:
                            final_clip = video_clip.with_audio(audio_clip)
                        except AttributeError:
                            # Fallback for older MoviePy versions
                            final_clip = video_clip.set_audio(audio_clip)
                        
                        # Write the final video
                        final_clip.write_videofile(
                            current_recording_path,
                            codec='libx264',
                            audio_codec='aac',
                            temp_audiofile='temp-audio.m4a',
                            remove_temp=True,
                            logger=None  # Suppress moviepy verbose output
                        )
                        
                        # Close clips to free resources
                        video_clip.close()
                        audio_clip.close()
                        final_clip.close()
                        
                        print(f"[RECORDING] Stopped - Duration: {elapsed:.1f}s - Saved to: {current_recording_path}", flush=True)
                        
                        # Clean up temp files
                        try:
                            os.remove(temp_video_path)
                            os.remove(temp_audio_path)
                        except:
                            pass
                            
                    except Exception as e:
                        print(f"[ERROR] Failed to merge with moviepy: {e}", flush=True)
                        print(f"[INFO] Video saved to: {temp_video_path}", flush=True)
                        print(f"[INFO] Audio saved to: {temp_audio_path}", flush=True)
                else:
                    # MoviePy not available - save separately
                    print(f"[RECORDING] Stopped - Duration: {elapsed:.1f}s", flush=True)
                    print(f"[INFO] Video saved to: {temp_video_path}", flush=True)
                    print(f"[INFO] Audio saved to: {temp_audio_path}", flush=True)
                    print(f"[INFO] Install moviepy to merge them: pip install moviepy", flush=True)
            elif os.path.exists(temp_video_path):
                # Video only - rename temp to final
                try:
                    os.rename(temp_video_path, current_recording_path)
                    print(f"[RECORDING] Stopped - Duration: {elapsed:.1f}s - Saved to: {current_recording_path}", flush=True)
                except:
                    print(f"[RECORDING] Stopped - Duration: {elapsed:.1f}s - Saved to: {temp_video_path}", flush=True)
            else:
                print(f"[RECORDING] Stopped - Duration: {elapsed:.1f}s", flush=True)
            
            # Reset paths
            current_recording_path = None
            temp_video_path = None
            temp_audio_path = None
            recording_start_time = None
    
    # Quit with 'q' or ESC
    if key in (27, ord('q')):
        break

cap.release()
cv2.destroyAllWindows()

# Clean up video writer and audio recorder if still recording
if video_writer is not None:
    video_writer.release()
    elapsed = time.time() - recording_start_time
    
    # Stop audio if recording
    if audio_recorder is not None:
        audio_recorder.stop()
        audio_recorder.cleanup()
    
    print(f"[RECORDING] Stopped (program exit) - Duration: {elapsed:.1f}s", flush=True)
    if temp_video_path and os.path.exists(temp_video_path):
        print(f"[INFO] Partial recording saved to: {temp_video_path}", flush=True)
    if temp_audio_path and os.path.exists(temp_audio_path):
        print(f"[INFO] Audio saved to: {temp_audio_path}", flush=True)

# Clean up depth estimator thread
if depth_estimator is not None:
    depth_estimator.stop()
    print("[INFO] Depth estimator stopped", flush=True)
