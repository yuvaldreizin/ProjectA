# AI Vision Assistant - Object Detection with Depth Estimation

## About This Project

This is an intelligent vision assistance system designed to help visually impaired individuals navigate their environment. The system uses an IP camera (ESP32-CAM) to detect objects in real-time, estimates their distance using AI-based depth estimation, and provides audio feedback about object locations and distances through text-to-speech.

The project combines:
- **YOLOv8** for real-time object detection
- **Depth Anything V2** for monocular depth estimation
- **Text-to-Speech** for audio feedback
- **Smart State Machine** for intelligent depth announcements

**Note:** While the primary use case is IP camera streaming (ESP32-CAM), the system also supports webcam input for development and debugging purposes (`USE_STREAM = False`).

---

## Features

### Object Detection
- Real-time YOLO-based object detection
- Configurable object classes (bottles, cups, etc.)
- Adjustable confidence thresholds
- Visual overlay with bounding boxes

### Depth Estimation
- Monocular depth estimation using Depth Anything V2 (ONNX)
- Automatic scale calibration using known object heights
- Pinhole camera model for metric distance calculation
- Smart announcement system with configurable thresholds

### Audio Feedback
- Text-to-speech announcements for object positions (left, center, right, etc.)
- Distance announcements with intelligent timing
- Priority-based message queue (depth announcements have priority over direction)
- Configurable announcement intervals

### Video Input
- IP camera streaming via HTTP/TCP (primary use case)
- ESP32-CAM compatible
- Webcam support for development/debugging

### Recording
- **Video + Audio Recording**: Press 'r' to start/stop recording
- Records camera view with all overlays (bounding boxes, FPS, status)
- Captures speaker audio (TTS announcements) - requires Stereo Mix enabled
- Auto-detects actual FPS for real-time playback
- Outputs MP4 files (H.264 video + AAC audio)
- Saved to `recordings/` folder with timestamp: `recording_YYYYMMDD_HHMMSS.mp4`

### Depth Visualization (Optional)
- Real-time depth map visualization using Depth Anything V2
- Color-coded depth display (RED=close, BLUE=far)
- Side-by-side view with main camera
- Configurable: `SHOW_DEPTH_MAP = True/False`

---

## Installation

### Prerequisites
- Windows 10/11
- Python 3.8 or higher
- ESP32-CAM or other IP camera with MJPEG stream
- Speakers for audio feedback

**For development/debugging:** A standard webcam can be used instead of IP camera.

### Required Models

This project requires two model files (not included in git due to size):

**1. YOLO Model** (Object Detection)
- File: `yolo8/yolov8n.pt` (~6MB)
- Download: [YOLOv8n from Ultralytics](https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt)
- Place in: `yolo8/` folder

**2. Depth Model** (Depth Estimation)
- File: `models/depth_anything_v2_vitb_indoor_dynamic.onnx` (~100MB)
- Download: From Depth Anything V2 releases or convert from PyTorch
- Place in: `models/` folder

### Setup (Quick Start)

**Option 1: Automated Setup (Recommended)**

1. Clone the repository:
```bash
git clone <repository-url>
cd ProjectA
```

2. Run the installation script:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

This will:
- Create a Python virtual environment (`.venv/`)
- Install all required dependencies (PyTorch, OpenCV, Ultralytics, ONNX Runtime, etc.)
- Configure OpenCV settings for Windows

3. Activate the virtual environment:
```powershell
.\.venv\Scripts\Activate.ps1
```

4. Place the required model files:
   - `yolo8/yolov8n.pt` - Will auto-download on first run
   - `models/depth_anything_v2_vitb_indoor_dynamic.onnx` - Must be obtained separately

5. Run the main application:
```bash
python src/main.py
```

---

**Option 2: Manual Setup**

If you already have a virtual environment or prefer manual setup:

1. Create and activate virtual environment:
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Install dependencies:
```powershell
pip install -r requirements.txt
```

3. Place model files (see "Required Models" section above)

4. Run the application:
```bash
python src/main.py
```

---

**Note:** The YOLO model (`yolov8n.pt`) will auto-download on first run if not present. The depth model must be obtained separately (see "Required Models" section).

---

## Configuration

All configuration is in `src/main.py`:

### Video Source

```python
# Video Source Selection
USE_STREAM = True             # True = IP Camera (default), False = Webcam (dev/debug)

# HTTP/TCP Stream settings
STREAM_IP = "192.168.1.100"    # IP address of camera
STREAM_PORT = "81"             # Port number (81 for ESP32-CAM)
STREAM_PATH = "/stream"        # Stream endpoint path
```

**For development/debugging:** Set `USE_STREAM = False` to use webcam (index 0).

### Object Detection

```python
# Detection Configuration
OPTIONS = ["bottle", "cup"]    # Objects to detect (COCO classes)
CONF_MIN = 0.15               # Minimum confidence threshold (0.0-1.0)
```

### Depth Estimation

```python
# Depth Configuration
ENABLE_DEPTH = True           # Enable/disable depth estimation
DEPTH_INTERVAL = 2.5          # Check depth every 2.5 seconds
DEPTH_CHANGE_THRESHOLD = 0.30 # 30% change triggers immediate announcement
DEPTH_MAX_SILENT = 5.0        # Maximum 5 seconds between announcements

# Known object heights for calibration (meters)
KNOWN_HEIGHTS = {
    "bottle": 0.25,           # 25cm water bottle
    "cup": 0.10,              # 10cm cup
}

CAMERA_HFOV = 70.0            # Camera horizontal field of view (degrees)
```

### Audio

```python
# Speech Configuration
SPEAK_INTERVAL = 2.0          # Direction announcements every 2 seconds
```

### Recording

```python
# Recording Configuration
RECORDING_FOLDER = "recordings"  # Folder to save recordings
SHOW_DEPTH_MAP = False          # Show depth visualization window (True/False)
```

**Audio Recording (Speaker Output):**
To record TTS announcements with video:
1. Enable "Stereo Mix" in Windows Sound settings
2. Right-click speaker icon → Sounds → Recording tab
3. Right-click → Show Disabled Devices → Enable "Stereo Mix"
4. Set as Default Device

**Requirements:**
- `pyaudio` for audio capture
- `moviepy` for video+audio merging
- Both are included in `requirements.txt`

---

## How It Works

### Depth Estimation Pipeline

The system uses a hybrid approach combining deep learning and classical computer vision:

1. **Depth Anything V2 (Neural Network)**
   - Processes camera frames to generate relative depth maps
   - ONNX runtime for efficient CPU inference
   - 384x384 input resolution

2. **Pinhole Camera Model (Physics)**
   - Calculates metric distance using: `distance = (focal_length × object_height) / pixel_height`
   - Uses known object heights for calibration

3. **Scale Calibration**
   - Combines both methods to compute scale factor: `scale = pinhole_distance / model_depth`
   - Continuously refines scale over multiple detections
   - First 5 detections: fast learning (50% weight)
   - After 5 detections: stable updates (20% weight)

### State Machine for Depth Announcements

The system uses a state machine to intelligently decide when to announce depth:

**State 1: First Detection**
- Trigger: Object detected for the first time
- Action: Announce immediately
- Example: "40 centimeters"

**State 2: Big Change (≥30%)**
- Trigger: Distance changed ≥30% from last announcement
- Check: Every 2.5 seconds
- Action: Announce immediately and reset timer
- Example: Distance changed from 50cm to 70cm (40% change)

**State 3: Periodic Update (5s timeout)**
- Trigger: 5 seconds passed since last announcement
- Action: Force announcement regardless of change
- Example: Distance changed only 5% but 5 seconds elapsed

**State 4: Silent**
- Trigger: Change <30% AND <5 seconds elapsed
- Action: Wait and continue monitoring

### Timeline Example

```
Time    Event                   Depth    Change    State           Action
-----   ----------------------  -------  --------  --------------  -----------------------
0.0s    Object detected         0.50m    --        First Detection Announce "50 centimeters"
2.0s    Direction update        --       --        --              Announce "left"
2.5s    Depth check             0.51m    2%        Silent          No announcement
4.0s    Direction update        --       --        --              Announce "left"
5.0s    Depth check             0.52m    4%        Periodic        Announce "52 centimeters"
7.5s    Depth check             0.53m    2%        Silent          No announcement
10.0s   Depth check             0.54m    4%        Periodic        Announce "54 centimeters"
12.5s   Depth check             0.75m    39%       Big Change      Announce "75 centimeters"
```

---

## Project Structure

```
ProjectA/
├── src/
│   ├── main.py                    # Main application (run this!)
│   ├── depth_estimator.py         # Depth estimation module
│   └── sound_output.py            # Text-to-speech module
├── models/
│   └── depth_anything_v2_vitb_indoor_dynamic.onnx  # Depth model (download separately)
├── yolo8/
│   └── yolov8n.pt                 # YOLO model (download separately)
├── recordings/                     # Recorded videos (auto-created)
│   └── recording_*.mp4            # Timestamped recordings
├── scripts/
│   └── setup.ps1                  # Installation script
├── venv/                           # Virtual environment (created by setup)
├── .gitignore                     # Git ignore rules
├── requirements.txt               # Python dependencies
├── test_stream.py                 # Stream testing utility
├── README.md                      # This file
├── STATE_MACHINE_SUMMARY.md       # Depth announcement state machine docs
├── STREAM_SETUP.md                # IP camera setup guide
└── DEPTH_TIMING_EXPLAINED.md      # Timing system documentation
```

**Note:** Model files (`.pt`, `.onnx`) are not included in git due to their size. See "Required Models" section above for download instructions.

---

## Usage

### Basic Setup (ESP32-CAM)

```python
# Configure in src/main.py
USE_STREAM = True
STREAM_IP = "192.168.1.100"
STREAM_PORT = "81"
STREAM_PATH = "/stream"
```

**Test stream first:**
- Browser: `http://192.168.1.100:81/stream`
- Or run: `python test_stream.py`

**Expected behavior:**
- Detects configured objects in camera feed
- Announces position: "Item detected. It's to your left."
- Announces distance: "45 centimeters"
- Direction updates every 2 seconds
- Depth updates every 2.5-5 seconds based on change

### Recording Video + Audio

**To record what you see and hear:**

1. **Start recording:** Press `r` key
   - You'll see a red "REC" indicator with timer
   - Message: `[RECORDING] Started (with audio) at X.X FPS`

2. **Stop recording:** Press `r` key again
   - Video and audio automatically merge
   - Saved to: `recordings/recording_YYYYMMDD_HHMMSS.mp4`

3. **Find your recordings:**
   - Location: `ProjectA/recordings/` folder
   - Format: MP4 with H.264 video + AAC audio
   - Includes: All visual elements (detections, FPS, status) + TTS voice

**Note:** Recording captures speaker output (not microphone), so you'll hear the TTS announcements ("left", "right", "scanning", distances) in the video.

### Depth Map Visualization (Optional)

To see what Depth Anything V2 "sees":

1. Set `SHOW_DEPTH_MAP = True` in `src/main.py`
2. Run the application
3. Two windows will appear:
   - **Main window:** Camera view with detections
   - **Depth Map:** Color-coded depth (RED=close, BLUE=far)

Useful for:
- Understanding depth estimation
- Debugging distance accuracy
- Visualizing 3D scene understanding

### Development/Debug Mode

For development without IP camera, set `USE_STREAM = False` in `src/main.py` to use webcam (index 0).

### Keyboard Controls

| Key | Action |
|-----|--------|
| `r` | Start/Stop recording (video + audio) |
| `q` or `ESC` | Quit application |

---

## Calibration

### Depth Calibration

If depth readings are inaccurate:

**Method 1: Adjust Camera Field of View**
```python
CAMERA_HFOV = 70.0  # Try values: 60, 65, 70, 75, 80
```
- Lower FOV (60°) → Reports larger distances
- Higher FOV (80°) → Reports smaller distances

**Method 2: Adjust Object Heights**
```python
# Measure your actual object height
KNOWN_HEIGHTS = {"bottle": 0.28}  # If your bottle is 28cm
```

**Method 3: Let it Converge**
The scale factor improves automatically over multiple detections. After 5-10 detections, accuracy stabilizes.

### Finding Optimal Settings

1. Measure actual distance with tape measure (e.g., 50cm)
2. Run application and check terminal output:
   ```
   [DEPTH DEBUG] h_px=215.0, H_real=0.25m, z_pinhole=0.40m, ...
   [DEPTH] Distance: 0.40 m
   ```
3. If reported distance is wrong:
   - If consistently too small: increase CAMERA_HFOV
   - If consistently too large: decrease CAMERA_HFOV
   - Or adjust object height in KNOWN_HEIGHTS

---

## Troubleshooting

### No Video Feed

**IP Camera:**
- Verify IP address: `ping 192.168.1.100`
- Test in browser: `http://192.168.1.100:81/stream`
- Check firewall settings
- Ensure camera and computer on same network

**Development (webcam):** Set `USE_STREAM = False` and verify webcam with:
```bash
python -c "import cv2; cap = cv2.VideoCapture(0); print('OK' if cap.isOpened() else 'FAILED')"
```

### Depth Readings Inaccurate

1. Check terminal for debug output:
   ```
   [DEPTH DEBUG] h_px=215.0, H_real=0.25m, z_pinhole=0.40m, ...
   ```
   The `z_pinhole` value should match actual measured distance

2. Adjust `CAMERA_HFOV` (most common fix)
3. Verify object heights in `KNOWN_HEIGHTS`
4. Ensure object is in focus and well-lit

### No Speech Output

Test Windows Text-to-Speech:
```powershell
Add-Type -AssemblyName System.Speech
$speak = New-Object System.Speech.Synthesis.SpeechSynthesizer
$speak.Speak("Test")
```

Check terminal for `[TTS ERROR]` messages

### Depth Not Announcing

Look for in terminal:
```
[DEPTH] Distance: 0.40 m | FIRST DETECTION
[DEPTH ANNOUNCE] Calling speaker.say('40 centimeters', priority=True)
[SAY] 40 centimeters
```

If `[DEPTH ANNOUNCE]` appears but `[SAY]` doesn't, the speaker queue is dropping messages (check for conflicts with direction announcements).

### Recording Issues

**No audio in recorded video:**
1. Verify Stereo Mix is enabled (see Audio Recording setup above)
2. Set Stereo Mix as Default Recording Device
3. Check terminal for `[AUDIO]` messages during recording
4. Look for: `[AUDIO] Found loopback device: Stereo Mix`

**Video plays too fast/slow:**
- The FPS is auto-detected from your stream
- Check terminal: `[RECORDING] Started ... at X.X FPS`
- The recorded video matches the actual stream speed

**Recording failed:**
1. Verify `moviepy` is installed: `pip show moviepy`
2. Check terminal for `[ERROR]` messages
3. Look in `recordings/` for temp files:
   - `temp_video_*.mp4` = video only
   - `temp_audio_*.wav` = audio only
4. If merge failed, install moviepy: `pip install moviepy`

**No recording folder:**
- Folder is auto-created on first recording
- Location: `ProjectA/recordings/`
- If missing permissions, manually create the folder

---

## Advanced Configuration

### Performance Tuning

**Faster Processing:**
```python
model_input_size = 320      # Default: 384 (lower = faster)
DEPTH_INTERVAL = 5.0       # Check less frequently
```

**Better Accuracy:**
```python
model_input_size = 448      # Higher resolution
CONF_MIN = 0.25            # Stricter confidence
```

### Announcement Behavior

**More Frequent Depth Updates:**
```python
DEPTH_MAX_SILENT = 3.0     # Announce every 3 seconds
```

**More Sensitive to Changes:**
```python
DEPTH_CHANGE_THRESHOLD = 0.20  # 20% change triggers announcement
```

**Less Frequent Direction Updates:**
```python
SPEAK_INTERVAL = 5.0       # Every 5 seconds
```

---

## Technical Details

### Models

**YOLOv8 Nano** (`yolov8n.pt`)
- Ultralytics implementation
- 80 COCO object classes
- Real-time performance (~30 FPS on CPU)

**Depth Anything V2** (`depth_anything_v2_vitb_indoor_dynamic.onnx`)
- Vision Transformer (ViT-B) architecture
- Indoor scene optimization
- Relative depth output
- ONNX Runtime for cross-platform inference

### Dependencies

Core:
- Python 3.8+
- PyTorch
- OpenCV (cv2)
- ONNX Runtime
- Ultralytics YOLO
- NumPy

Audio & Recording:
- pyttsx3 (Text-to-Speech)
- pywin32 (Windows Speech API)
- pyaudio (Audio capture for recording)
- moviepy (Video+Audio merging)

See `requirements.txt` for complete dependency list.

### System Requirements

**Minimum:**
- CPU: Intel i5 or equivalent
- RAM: 4GB
- Storage: 2GB free space
- OS: Windows 10/11

**Recommended:**
- CPU: Intel i7 or equivalent
- RAM: 8GB+

---

## ESP32-CAM Setup

Common ESP32-CAM configurations:

| Setting | Value | Notes |
|---------|-------|-------|
| Default IP | 192.168.1.100 | Check serial monitor or router |
| Port | 81 | Some firmware uses port 80 |
| Stream Path | /stream | Standard MJPEG endpoint |
| Full URL | http://192.168.1.100:81/stream | Test in browser |

**Finding ESP32-CAM IP:**
- Check serial monitor during boot
- Look in router's DHCP client list
- Use network scanner (e.g., Advanced IP Scanner)

---

## Cleanup / Unused Files

If you cloned this repository and see extra files, you can safely delete:

### Unused Demo Scripts
- `webcam_depth.py` - Old demo (replaced by `src/main.py`)
- `yolo_depth_demo_metric.py` - Old demo
- `src/main_full_interface.py` - Duplicate/old version
- `src/stream_config.py` - Unused config file

### Unused Model Files
- `yolov8n.pt` (root directory) - Duplicate, use `yolo8/yolov8n.pt` instead
- `yolo8/yolov8n.onnx` - ONNX versions (we use PyTorch `.pt`)
- `yolo8/yolov8n_fp16.onnx`
- `yolo8/yolov8n_480_fp16.onnx`
- `models/depth_anything_v2_vitb_indoor_dynamic_fp16.onnx` - FP16 version (we use FP32)

### Development Folders (Safe to Delete)
- `Depth-Anything-V2/` - Original source code (we only use ONNX model)
- `esp32_camera_demo/` - ESP32 firmware (separate project)
- `venv/` or `.venv/` - Virtual environment (recreate with `setup.ps1`)
- `.vscode/` - Editor settings

**Quick cleanup command (PowerShell):**
```powershell
Remove-Item webcam_depth.py, yolo_depth_demo_metric.py, yolov8n.pt -ErrorAction SilentlyContinue
Remove-Item src/main_full_interface.py, src/stream_config.py -ErrorAction SilentlyContinue
Remove-Item yolo8/*.onnx -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force Depth-Anything-V2, esp32_camera_demo -ErrorAction SilentlyContinue
```

---

## Contributing

Contributions are welcome. Areas for improvement:
- Additional object detection classes
- GPU acceleration support
- Mobile app integration
- Web-based interface
- Advanced analytics and logging
- Multi-camera support

---


## Acknowledgments

- YOLOv8: Ultralytics team
- Depth Anything V2: Original research paper authors
- ONNX Runtime: Microsoft
- OpenCV: Open Source Computer Vision Library

---

## Contact

For issues or questions, please check:
1. Troubleshooting section above
2. Terminal output for error messages
3. Configuration settings in `src/main.py`
4. Additional documentation in repository
