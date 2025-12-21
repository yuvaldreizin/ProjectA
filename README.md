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
- File: `models/depth_anything_v2_vitb_indoor_dynamic.onnx` (371 MB)
- Source: [Depth-Anything-ONNX v2.0.0](https://github.com/fabio-sim/Depth-Anything-ONNX/releases)
- **Auto-downloads** when running `setup.ps1`
- Or download manually: [Direct Link](https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vitb_indoor_dynamic.onnx)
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
- **Download the depth model** (371 MB - may take a few minutes)
- Configure OpenCV settings for Windows

3. Activate the virtual environment:
```powershell
.\.venv\Scripts\Activate.ps1
```

4. Models are automatically handled:
   - `yolo8/yolov8n.pt` - Auto-downloads on first run
   - `models/depth_anything_v2_vitb_indoor_dynamic.onnx` - Downloaded by setup.ps1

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

3. Download the depth model manually (371 MB):
```powershell
# Create models directory
New-Item -ItemType Directory -Force -Path models

# Download depth model
Invoke-WebRequest -Uri "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vitb_indoor_dynamic.onnx" -OutFile "models\depth_anything_v2_vitb_indoor_dynamic.onnx"
```

Or download manually from browser: [Direct Link](https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vitb_indoor_dynamic.onnx)

4. Run the application:
```bash
python src/main.py
```

---

**Note:** 
- YOLO model (`yolov8n.pt`) auto-downloads on first run
- Depth model auto-downloads when running `setup.ps1` (automated setup)
- For manual setup, see download commands above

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

## Hardware Setup (ESP32-CAM)

This project uses **ESP32-CAM** as the IP camera for streaming video over WiFi/network.

### 📦 Hardware Package

All ESP32-CAM hardware setup, wiring diagrams, Arduino code, and configuration instructions are provided in:

**`CameraWebServer.zip`**

This ZIP file contains README with complete hardware setup instructions


### Quick Hardware Overview

**Components needed:**
- ESP32-CAM module
- WiFi network

### Testing Your ESP32-CAM Stream

After hardware setup, test the stream:

**Method 1: Web Browser**
```
http://192.168.1.100:81/stream
```
You should see live video feed.


**Method 2: Configure in Application**
Edit `src/main.py`:
```python
USE_STREAM = True
STREAM_IP = "192.168.1.100"    # Your ESP32-CAM IP
STREAM_PORT = "81"
STREAM_PATH = "/stream"
```

### 📖 For Complete Hardware Instructions

**Extract and read:** `CameraWebServer.zip`

This contains everything you need for:
- Physical wiring and connections
- Arduino IDE setup
- Firmware upload
- WiFi configuration
- Network troubleshooting
- Camera optimization

---

## Project Structure

```
ProjectA/
├── src/
│   ├── main.py                    # Main application (run this!)
│   ├── depth_estimator.py         # Depth estimation module
│   └── sound_output.py            # Text-to-speech module
├── models/
│   └── depth_anything_v2_vitb_indoor_dynamic.onnx  # Depth model (auto-downloads from GitHub)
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

## Running the Application

### Keyboard Controls

| Key | Action |
|-----|--------|
| `r` | Start/Stop recording (video + audio) |
| `q` or `ESC` | Quit application |

### Expected Behavior

Once running, the application will:
- Detect configured objects in camera feed
- Announce position: "Item detected. It's to your left."
- Announce distance: "45 centimeters"
- Direction updates every 2 seconds
- Depth updates every 2.5-5 seconds based on change

### Development Mode

For development without IP camera, set `USE_STREAM = False` in `src/main.py` to use webcam (index 0).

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
- Source: [fabio-sim/Depth-Anything-ONNX](https://github.com/fabio-sim/Depth-Anything-ONNX/releases)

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

## Acknowledgments

- YOLOv8: Ultralytics team
- Depth Anything V2: Original research paper authors
- ONNX Runtime: Microsoft
- OpenCV: Open Source Computer Vision Library
