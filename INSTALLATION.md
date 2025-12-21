# Installation Guide

Complete step-by-step installation instructions for the AI Vision Assistant project.

---

## Prerequisites

Before you begin, ensure you have:

- **Windows 10/11** (64-bit)
- **Python 3.8 or higher** ([Download here](https://www.python.org/downloads/))
  - ✅ Make sure to check "Add Python to PATH" during installation
- **Git** (optional, for cloning) ([Download here](https://git-scm.com/))
- **Internet connection** (for downloading dependencies)

---

## Method 1: Automated Setup (Recommended)

This is the easiest way to get started.

### Step 1: Get the Code

**Option A: Clone with Git**
```powershell
git clone <repository-url>
cd ProjectA
```

**Option B: Download ZIP**
1. Download the project as ZIP
2. Extract to a folder (e.g., `C:\ProjectA`)
3. Open PowerShell in that folder

### Step 2: Run Setup Script

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1
```

**What this does:**
- Creates a Python virtual environment (`.venv/`)
- Upgrades pip, setuptools, and wheel
- Installs all dependencies from `requirements.txt`:
  - PyTorch (CPU version)
  - OpenCV
  - Ultralytics YOLO
  - ONNX Runtime
  - pywin32 (for Text-to-Speech)
  - pyaudio (for audio recording)
  - moviepy (for video+audio merging)
- Runs sanity checks
- Configures OpenCV for Windows

**Expected output:**
```
==> Creating venv: .venv
==> Upgrading pip/setuptools/wheel
==> Installing requirements
...
OpenCV: 4.12.0.88
Torch: 2.8.0 CUDA: False
PyAudio: OK (for audio recording)
MoviePy: 1.0.3 (for video+audio merging)
Sanity check complete.
==> Setup complete. Open a NEW PowerShell for the env var to take effect.
```

### Step 3: Activate Virtual Environment

**Every time you want to run the application**, activate the virtual environment first:

```powershell
.\.venv\Scripts\Activate.ps1
```

You should see `(.venv)` at the start of your prompt:
```
(.venv) PS C:\ProjectA>
```

**Troubleshooting activation:**
If you get an error about execution policy:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Step 4: Get Model Files

The application needs two model files (not included in git due to size):

**1. YOLO Model (Auto-downloads)**
- File: `yolo8/yolov8n.pt`
- This will automatically download on first run
- Or manually download: [YOLOv8n](https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt)
- Place in: `yolo8/` folder

**2. Depth Model (Auto-downloads)**
- File: `models/depth_anything_v2_vitb_indoor_dynamic.onnx`
- Size: 371 MB
- Source: [Depth-Anything-ONNX v2.0.0](https://github.com/fabio-sim/Depth-Anything-ONNX/releases)
- **Automatically downloaded** by `setup.ps1`
- Manual download: [Direct Link](https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vitb_indoor_dynamic.onnx)
- Place in: `models/` folder

**Create directories if needed:**
```powershell
New-Item -ItemType Directory -Force -Path models, yolo8
```

### Step 5: Run the Application

```powershell
python src/main.py
```

**First run:** YOLO will download the model (~6MB), this may take a minute.

**Expected output:**
```
[INFO] Depth estimation enabled (check every 2.5s, announce if >30% change or >5.0s)
[DEPTH] Loaded model: models\depth_anything_v2_vitb_indoor_dynamic.onnx
[DEPTH] Worker started (interval: 2.5s)
[INFO] Options=['bottle'] | conf_min=0.15 | speak every 2.0s | depth=ON
[INFO] Connecting to HTTP stream: http://192.168.238.52:81/stream
```

---

## Method 2: Manual Setup

If you prefer manual control or already have a virtual environment:

### Step 1: Create Virtual Environment

```powershell
python -m venv venv
```

### Step 2: Activate Virtual Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Upgrade pip

```powershell
python -m pip install --upgrade pip setuptools wheel
```

### Step 4: Install Dependencies

```powershell
pip install -r requirements.txt
```

**Dependencies installed:**
- `ultralytics==8.3.198` - YOLO object detection
- `opencv-python==4.12.0.88` - Computer vision
- `torch==2.8.0` - PyTorch (CPU)
- `torchvision==0.23.0` - PyTorch vision utilities
- `pyttsx3==2.90` - Text-to-Speech (alternative)
- `pywin32==306` - Windows COM for SAPI TTS
- `onnxruntime>=1.20.0` - ONNX model inference
- `numpy>=1.24.0` - Numerical computing
- `pyaudio>=0.2.11` - Audio recording
- `moviepy>=1.0.3` - Video+audio merging

### Step 5: Post-install for pywin32

```powershell
python .\venv\Scripts\pywin32_postinstall.py -install
```

### Step 6: Get Model Files

Same as Method 1, Step 4 above.

### Step 7: Run the Application

```powershell
python src/main.py
```

---

## Verifying Installation

### Check Python Version

```powershell
python --version
```
Should show Python 3.8 or higher.

### Check Virtual Environment

When activated, you should see `(.venv)` or `(venv)` in your prompt.

### Test Imports

```powershell
python -c "import cv2, torch, onnxruntime, ultralytics; print('All imports OK')"
```

### Test Camera Access

```powershell
python -c "import cv2; cap = cv2.VideoCapture(0); print('Webcam OK' if cap.isOpened() else 'Webcam FAILED')"
```

### Test Text-to-Speech

```powershell
python -c "from src.sound_output import speak_direction; speak_direction('test')"
```

---

## Common Issues

### Issue: "python is not recognized"

**Solution:** Python not in PATH. Reinstall Python and check "Add Python to PATH".

### Issue: "cannot be loaded because running scripts is disabled"

**Solution:** Enable script execution:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

### Issue: PyAudio installation fails

**Solution:** 
1. Download precompiled wheel from [here](https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio)
2. Install manually:
```powershell
pip install PyAudio-0.2.11-cp311-cp311-win_amd64.whl
```
(Adjust filename for your Python version)

### Issue: MoviePy installation fails

**Solution:** MoviePy is optional. If it fails:
```powershell
pip install moviepy --no-deps
pip install decorator imageio imageio-ffmpeg
```

### Issue: ONNX Runtime not found

**Solution:**
```powershell
pip install onnxruntime --upgrade
```

### Issue: "No module named 'win32com'"

**Solution:** Reinstall pywin32:
```powershell
pip uninstall pywin32
pip install pywin32==306
python .\venv\Scripts\pywin32_postinstall.py -install
```

---

## Updating Dependencies

To update all packages to latest versions:

```powershell
pip install --upgrade -r requirements.txt
```

To update a specific package:

```powershell
pip install --upgrade ultralytics
```

---

## Uninstalling

### Remove Virtual Environment

```powershell
Remove-Item -Recurse -Force .venv
# or
Remove-Item -Recurse -Force venv
```

### Remove All Project Files

```powershell
cd ..
Remove-Item -Recurse -Force ProjectA
```

---

## Next Steps

After installation:

1. **Configure camera settings** in `src/main.py`:
   ```python
   USE_STREAM = True
   STREAM_IP = "192.168.1.100"
   ```

2. **Test stream connection**:
   ```powershell
   python test_stream.py
   ```

3. **Read the documentation**:
   - `README.md` - Main documentation
   - `STREAM_SETUP.md` - IP camera setup
   - `STATE_MACHINE_SUMMARY.md` - Depth announcement logic

4. **Run the application**:
   ```powershell
   python src/main.py
   ```

---

## Quick Reference

**Activate environment:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**Deactivate environment:**
```powershell
deactivate
```

**Run application:**
```powershell
python src/main.py
```

**Test stream:**
```powershell
python test_stream.py
```

**Update packages:**
```powershell
pip install --upgrade -r requirements.txt
```

---

## Support

If you encounter issues:

1. Check this guide's "Common Issues" section
2. Verify all prerequisites are met
3. Check terminal output for error messages
4. Ensure model files are in correct locations
5. Try manual setup if automated setup fails

