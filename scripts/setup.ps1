param([string]$VenvName = ".venv")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path
Set-Location $root

Write-Host "==> Creating venv: $VenvName"
python -m venv $VenvName

Write-Host "==> Upgrading pip/setuptools/wheel"
& ".\$VenvName\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel

Write-Host "==> Installing requirements"
& ".\$VenvName\Scripts\python.exe" -m pip install --no-cache-dir -r requirements.txt

Write-Host "==> Running pywin32 post-install (if needed)"
if (Test-Path ".\$VenvName\Scripts\pywin32_postinstall.py") {
    & ".\$VenvName\Scripts\python.exe" ".\$VenvName\Scripts\pywin32_postinstall.py" -install
}

Write-Host "==> Downloading depth model (371 MB, this may take a few minutes)..."
$depthModelPath = "models\depth_anything_v2_vitb_indoor_dynamic.onnx"
$depthModelUrl = "https://github.com/fabio-sim/Depth-Anything-ONNX/releases/download/v2.0.0/depth_anything_v2_vitb_indoor_dynamic.onnx"

if (-Not (Test-Path $depthModelPath)) {
    Write-Host "   Depth model not found, downloading from GitHub..."
    New-Item -ItemType Directory -Force -Path "models" | Out-Null
    try {
        Invoke-WebRequest -Uri $depthModelUrl -OutFile $depthModelPath -UseBasicParsing
        Write-Host "   Depth model downloaded successfully"
    } catch {
        Write-Host "   Failed to download depth model: $_"
        Write-Host "   Please download manually from:"
        Write-Host "   $depthModelUrl"
    }
} else {
    Write-Host "   Depth model already exists"
}

Write-Host "==> Persisting OpenCV fix (prefer DirectShow over MSMF)"
setx OPENCV_VIDEOIO_PRIORITY_MSMF 0 | Out-Null

Write-Host "==> Sanity check"
$sanity = @'
import cv2, torch, sys
try:
    import onnxruntime
except ImportError:
    print("WARNING: onnxruntime not installed")
try:
    import pythoncom
except ImportError:
    print("WARNING: pywin32/pythoncom not installed")
try:
    import pyaudio
    print("PyAudio: OK (for audio recording)")
except ImportError:
    print("WARNING: pyaudio not installed (audio recording disabled)")
try:
    import moviepy
    print("MoviePy:", moviepy.__version__, "(for video+audio merging)")
except ImportError:
    print("WARNING: moviepy not installed (audio/video will be saved separately)")
print("OpenCV:", cv2.__version__)
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
print("Sanity check complete.")
'@

$tmp = Join-Path $env:TEMP "sanity_check.py"
$sanity | Set-Content -Path $tmp -Encoding utf8
& ".\$VenvName\Scripts\python.exe" $tmp
Remove-Item $tmp -ErrorAction SilentlyContinue

Write-Host "==> Setup complete. Open a NEW PowerShell for the env var to take effect."
