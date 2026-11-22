# One-time setup for RVC v2 on Windows + NVIDIA using a Python virtual environment (.venv).
#   cd $HOME\Desktop\SVC-RVC ; powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# Requires Python 3.12 x64 on PATH (or the "py" launcher).
#   -Cuda cu118  (default) RTX 20/30/40 series and older
#   -Cuda cu128  RTX 50 series (Blackwell) - needs a recent NVIDIA driver
param([ValidateSet("cu118","cu128")][string]$Cuda = "cu118")
$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"

Write-Host "== 1/6 Checking GPU ==" -ForegroundColor Cyan
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ($LASTEXITCODE -ne 0) { throw "nvidia-smi failed. Install/update the NVIDIA driver first." }

Write-Host "== 2/6 Creating virtual environment .venv (Python 3.12) ==" -ForegroundColor Cyan
if (-not (Test-Path $Py)) {
  if (Get-Command py -ErrorAction SilentlyContinue) { py -3.12 -m venv $Venv } else { python -m venv $Venv }
  if ($LASTEXITCODE -ne 0) { throw "could not create venv" }
}
& $Py --version
function Run-Py { & $Py @args; if ($LASTEXITCODE -ne 0) { throw "command failed: python $args" } }

Write-Host "== 3/6 Upgrading pip ==" -ForegroundColor Cyan
Run-Py -m pip install --upgrade pip

Write-Host "== 4/6 Installing PyTorch 2.7.1 + $Cuda ==" -ForegroundColor Cyan
Run-Py -m pip install "torch==2.7.1+$Cuda" "torchaudio==2.7.1+$Cuda" --index-url "https://download.pytorch.org/whl/$Cuda" --extra-index-url https://pypi.org/simple

Write-Host "== 5/6 Installing RVC dependencies (official PyPI) ==" -ForegroundColor Cyan
$req = Join-Path $Root "RVC\requirments_$($Cuda)_py312.txt"
$reqOfficial = Join-Path $Root "RVC\requirements_official.txt"
Get-Content $req | Where-Object { $_ -notmatch '^\s*--index-url' } | Set-Content $reqOfficial
Push-Location (Join-Path $Root "RVC")
Run-Py -m pip install -r requirements_official.txt "huggingface_hub>=0.26,<1.0"
Pop-Location

Write-Host "== 6/6 Downloading base models (HuBERT, RMVPE, v2 pretrained, ffmpeg) ==" -ForegroundColor Cyan
Run-Py (Join-Path $Root "scripts\download_assets.py")

Write-Host "`nSetup finished. Now run:  run_check.bat" -ForegroundColor Green
