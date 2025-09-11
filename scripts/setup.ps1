# scripts/setup.ps1
param([string]$VenvName = ".venv")

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path
Set-Location $root

Write-Host "==> Creating venv: $VenvName"
python -m venv $VenvName

Write-Host "==> Upgrading pip/setuptools/wheel"
.\$VenvName\Scripts\python.exe -m pip install --upgrade pip setuptools wheel

Write-Host "==> Installing requirements"
.\$VenvName\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "==> Persisting OpenCV fix (prefer DirectShow over MSMF)"
setx OPENCV_VIDEOIO_PRIORITY_MSMF 0 | Out-Null

Write-Host "==> Sanity check"
.\$VenvName\Scripts\python.exe - <<'PY'
import cv2, torch
from ultralytics import YOLO
print("OpenCV:", cv2.__version__)
print("Torch:", torch.__version__, "CUDA:", torch.cuda.is_available())
YOLO("yolov8n.pt")  # will auto-download on first run if missing
print("Ultralytics OK")
PY

Write-Host "==> Setup complete. Open a NEW PowerShell for the env var to take effect."