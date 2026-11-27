# Recreate the Python venv for ai-twin (Windows, RTX 5080 / CUDA 13).
# Requires Python 3.11.x on PATH.

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = (py -3.11 -c "import sys; print(sys.executable)" 2>$null)
if (-not $py) {
    throw "Python 3.11 not found. Install 3.11.9 x64, then rerun this script."
}

if (Test-Path ".\venv") {
    Write-Host "Removing old .\venv ..."
    Remove-Item -Recurse -Force ".\venv"
}

& $py -m venv venv
& .\venv\Scripts\python.exe -m pip install --upgrade pip
& .\venv\Scripts\pip.exe install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130

Write-Host ""
Write-Host "venv restored. Activate with:"
Write-Host "  .\venv\Scripts\Activate.ps1"
Write-Host "Check GPU torch:"
Write-Host "  python -c `"import torch; print(torch.__version__, torch.cuda.is_available())`""
