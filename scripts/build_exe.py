"""Build RoArt standalone Windows executable with custom icon and Desktop deployment."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
ASSETS = ROOT / "assets"
DIST = ROOT / "dist"
BUILD = ROOT / "build"

EXCLUDED_MODULES = [
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtQuick3D",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtSql",
    "PySide6.QtTest",
    "PySide6.QtBluetooth",
    "PySide6.QtNfc",
    "PySide6.QtPositioning",
    "PySide6.QtLocation",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtNetworkAuth",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtGraphs",
    "PySide6.QtRemoteObjects",
    "PySide6.QtScxml",
    "PySide6.QtStateMachine",
    "PySide6.QtTextToSpeech",
    "PySide6.QtHttpServer",
    "PySide6.QtSpatialAudio",
    "matplotlib",
    "tkinter",
    "pytest",
]


def build(onefile: bool = True, deploy_desktop: bool = True) -> Path:
    ico = ASSETS / "roart.ico"
    png = ASSETS / "roart.png"
    entry = SRC / "roart" / "main.py"
    if not ico.exists():
        raise FileNotFoundError(f"Missing app icon: {ico}")

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--name",
        "RoArt",
        "--icon",
        str(ico),
        "--paths",
        str(SRC),
        "--add-data",
        f"{ico};assets",
        "--add-data",
        f"{png};assets",
        "--hidden-import",
        "PySide6.QtSvg",
        "--hidden-import",
        "scipy.spatial",
    ]
    if onefile:
        cmd.append("--onefile")
    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    cmd.append(str(entry))

    print("[RoArt Build] Running PyInstaller...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    exe_path = DIST / "RoArt.exe" if onefile else DIST / "RoArt" / "RoArt.exe"
    if not exe_path.exists():
        raise FileNotFoundError(f"Expected built executable not found: {exe_path}")

    size_mb = exe_path.stat().st_size / (1024 * 1024)
    print(f"[RoArt Build] Built: {exe_path} ({size_mb:.1f} MB)")

    if deploy_desktop and onefile:
        desktop = Path.home() / "Desktop"
        if not desktop.exists():
            # Fallback via PowerShell Desktop folder query
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", "[Environment]::GetFolderPath('Desktop')"],
                capture_output=True,
                text=True,
                check=True,
            )
            desktop = Path(res.stdout.strip())
        target = desktop / "RoArt.exe"
        shutil.copy2(exe_path, target)
        print(f"[RoArt Build] Deployed to Desktop: {target}")
        return target

    return exe_path


if __name__ == "__main__":
    build(onefile=True, deploy_desktop=True)
