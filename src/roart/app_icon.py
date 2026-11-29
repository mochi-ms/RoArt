"""App preferences & custom program photo/icon manager (live window, taskbar, brand, & shortcut ICO)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from PIL import Image, ImageDraw


@dataclass
class AppSettings:
    """User-level RoArt application preferences."""

    auto_capture_enabled: bool = True
    auto_capture_dir: str = ""  # Optional extra export folder (library/captures is always saved)
    auto_record_enabled: bool = True
    auto_record_dir: str = ""  # Optional extra export folder (library/videos is always saved)
    custom_icon_enabled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class AppSettingsStore:
    """Persistent store for app settings and custom program photo/icon assets."""

    def __init__(self, config_dir: Path | None = None) -> None:
        if config_dir is None:
            config_dir = Path.home() / ".roart"
        self.config_dir = Path(config_dir)
        self.settings_path = self.config_dir / "app_settings.json"
        self.custom_icon_png = self.config_dir / "custom_icon.png"
        self.custom_icon_ico = self.config_dir / "custom_icon.ico"

    def load(self) -> AppSettings:
        if not self.settings_path.exists():
            return AppSettings()
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
            settings = AppSettings.from_dict(raw)
            if settings.custom_icon_enabled and not self.custom_icon_png.exists():
                settings.custom_icon_enabled = False
            return settings
        except Exception:
            return AppSettings()

    def save(self, settings: AppSettings) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(settings.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp.replace(self.settings_path)

    def active_custom_icon_png(self) -> Path | None:
        settings = self.load()
        if settings.custom_icon_enabled and self.custom_icon_png.exists():
            return self.custom_icon_png
        return None

    def active_custom_icon_ico(self) -> Path | None:
        settings = self.load()
        if settings.custom_icon_enabled and self.custom_icon_ico.exists():
            return self.custom_icon_ico
        return None

    def install_custom_icon(self, source_image: str | Path) -> tuple[Path, Path]:
        """Center-crop source image into a crisp squircle RGBA PNG + multi-resolution Windows ICO."""
        self.config_dir.mkdir(parents=True, exist_ok=True)
        with Image.open(source_image) as raw:
            im = raw.convert("RGBA")
            w, h = im.size
            side = min(w, h)
            left = (w - side) // 2
            top = (h - side) // 2
            sq = im.crop((left, top, left + side, top + side)).resize(
                (256, 256), Image.Resampling.LANCZOS
            )

        # Apply subtle modern desktop squircle rounded mask (22% corner radius)
        mask = Image.new("L", (256, 256), 0)
        draw = ImageDraw.Draw(mask)
        draw.rounded_rectangle((4, 4, 251, 251), radius=54, fill=255)
        out = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        out.paste(sq, (0, 0), mask=mask)

        out.save(self.custom_icon_png, format="PNG")
        out.save(
            self.custom_icon_ico,
            format="ICO",
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
        )

        settings = self.load()
        settings.custom_icon_enabled = True
        self.save(settings)
        return self.custom_icon_png, self.custom_icon_ico

    def reset_custom_icon(self) -> None:
        settings = self.load()
        settings.custom_icon_enabled = False
        self.save(settings)
        for p in (self.custom_icon_png, self.custom_icon_ico):
            try:
                if p.exists():
                    p.unlink()
            except Exception:
                pass


def create_custom_icon_shortcut(
    target_exe: str | Path,
    ico_path: str | Path,
    shortcut_path: str | Path | None = None,
) -> Path | None:
    """Create/update a Windows .lnk shortcut using the user's custom .ico (never modifies .exe)."""
    if sys.platform != "win32":
        return None
    target = Path(target_exe)
    ico = Path(ico_path)
    if not target.exists() or not ico.exists():
        return None
    if shortcut_path is None:
        shortcut_path = Path.home() / "Desktop" / "RoArt (커스텀 아이콘).lnk"
    lnk = Path(shortcut_path)

    def _ps_escape(val: str) -> str:
        return val.replace("'", "''")

    script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut('{_ps_escape(str(lnk))}'); "
        f"$sc.TargetPath = '{_ps_escape(str(target))}'; "
        f"$sc.WorkingDirectory = '{_ps_escape(str(target.parent))}'; "
        f"$sc.IconLocation = '{_ps_escape(str(ico))},0'; "
        "$sc.Save()"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", script],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if res.returncode == 0 and lnk.exists():
            return lnk
    except Exception:
        return None
    return None
