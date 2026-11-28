@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [RoArt] Creating virtual environment...
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

set PYTHONPATH=%~dp0src
".venv\Scripts\pythonw.exe" -m roart.main %*
if errorlevel 1 (
    ".venv\Scripts\python.exe" -m roart.main %*
    pause
)
