"""Built-in and user-saved whiteboard calibration profiles (Podiums defaults)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from roart.models import NormalizedPoint, NormalizedRect, SafeZone, TimingProfile, WhiteboardProfile


def default_podiums_safe_zones() -> list[SafeZone]:
    """Exact overlay button exclusion zones measured from Roblox Podiums whiteboard (+1.8% safety margin)."""
    return [
        SafeZone("Undo / Redo", NormalizedRect(0.000, 0.000, 0.228, 0.122), True),
        SafeZone("Trash / Close", NormalizedRect(0.770, 0.000, 1.000, 0.122), True),
        SafeZone("Brush Slider", NormalizedRect(0.000, 0.275, 0.088, 0.725), True),
        SafeZone("Tool Dock", NormalizedRect(0.868, 0.332, 1.000, 0.670), True),
    ]


def default_podiums_profile() -> WhiteboardProfile:
    """Default 16:9 Roblox Podiums whiteboard profile measured from real game UI (brush 3..60)."""
    return WhiteboardProfile(
        name="Podiums 16:9 (Default)",
        canvas_rect=NormalizedRect(0.2236, 0.2083, 0.5391, 0.7691),
        safe_zones=default_podiums_safe_zones(),
        pencil_btn=NormalizedPoint(0.5161, 0.4337),
        eraser_btn=NormalizedPoint(0.5161, 0.4887),
        bucket_btn=NormalizedPoint(0.5161, 0.5437),
        slider_top=NormalizedPoint(0.2349, 0.3767),
        slider_bottom=NormalizedPoint(0.2349, 0.5990),
        brush_min_value=3,
        brush_max_value=60,
        brush_min_diameter_frac=0.0056,
        brush_max_diameter_frac=0.0790,
        hex_input=NormalizedPoint(0.6455, 0.7431),
        hsv_square=NormalizedRect(0.5537, 0.5573, 0.6426, 0.7066),
        hsv_hue_reversed=True,
        value_bar=NormalizedRect(0.6484, 0.5573, 0.6602, 0.7066),
        color_preview_swatch=NormalizedPoint(0.5680, 0.7431),
        layer_add_btn=NormalizedPoint(0.6508, 0.3925),
        color_mode="hsv",
        hex_include_hash=True,
        use_bucket_bg=False,
        use_safe_zones=True,
        verify_live_feedback=True,
    )


def default_generic_profile() -> WhiteboardProfile:
    """Clean generic whiteboard profile without Podiums overlay exclusions."""
    return WhiteboardProfile(
        name="Generic Whiteboard",
        canvas_rect=NormalizedRect(0.2500, 0.1800, 0.7500, 0.8200),
        safe_zones=[],
        pencil_btn=NormalizedPoint(0.1500, 0.3000),
        eraser_btn=NormalizedPoint(0.1500, 0.3800),
        bucket_btn=NormalizedPoint(0.1500, 0.4600),
        slider_top=NormalizedPoint(0.1500, 0.5500),
        slider_bottom=NormalizedPoint(0.1500, 0.7500),
        brush_min_value=1,
        brush_max_value=50,
        brush_min_diameter_frac=0.0120,
        brush_max_diameter_frac=0.1200,
        hex_input=NormalizedPoint(0.8400, 0.7500),
        hsv_square=NormalizedRect(0.7800, 0.4500, 0.9000, 0.6500),
        hsv_hue_reversed=False,
        value_bar=NormalizedRect(0.9100, 0.4500, 0.9300, 0.6500),
        layer_add_btn=NormalizedPoint(0.8500, 0.3000),
        color_mode="hex",
        hex_include_hash=True,
        use_bucket_bg=False,
        use_safe_zones=False,
    )


class ProfileStore:
    """Persistent JSON profile and timing settings store."""

    def __init__(self, config_dir: Path | None = None) -> None:
        if config_dir is None:
            config_dir = Path.home() / ".roart"
        self.config_dir = config_dir
        self.profiles_path = self.config_dir / "profiles.json"

    def load_all(self) -> tuple[dict[str, WhiteboardProfile], str, TimingProfile]:
        builtins = {
            "Podiums 16:9 (Default)": default_podiums_profile(),
            "Generic Whiteboard": default_generic_profile(),
        }
        active_name = "Podiums 16:9 (Default)"
        timing = TimingProfile()

        if not self.profiles_path.exists():
            return builtins, active_name, timing

        try:
            raw: dict[str, Any] = json.loads(self.profiles_path.read_text(encoding="utf-8"))
            schema_v = int(raw.get("schema_version", 1))
            profiles = dict(builtins)
            for name, pdata in raw.get("profiles", {}).items():
                if schema_v < 6 and name == "Podiums 16:9 (Default)":
                    continue
                prof = WhiteboardProfile.from_dict(pdata)
                if schema_v < 6:
                    if "Podiums" in name:
                        if schema_v < 5:
                            prof.color_mode = "hsv"
                        prof.use_bucket_bg = False
                        prof.verify_live_feedback = True
                        # Expand old inset-shrunk brush slider endpoints (which capped min brush at ~8!)
                        span_y = prof.slider_bottom.y - prof.slider_top.y
                        if 0.16 <= span_y <= 0.21:
                            pad_y = span_y * 0.068
                            prof.slider_top = NormalizedPoint(
                                prof.slider_top.x, max(0.0, prof.slider_top.y - pad_y)
                            )
                            prof.slider_bottom = NormalizedPoint(
                                prof.slider_bottom.x, min(1.0, prof.slider_bottom.y + pad_y)
                            )
                    prof.monitor_left = 0
                    prof.monitor_top = 0
                    prof.monitor_width = 0
                    prof.monitor_height = 0
                if schema_v < 7 and "Podiums" in name:
                    if abs(prof.brush_min_diameter_frac - 0.0065) < 0.0005:
                        prof.brush_min_diameter_frac = 0.0056
                if schema_v < 8 and "Podiums" in name:
                    if abs(prof.brush_max_diameter_frac - 0.1120) < 0.005:
                        prof.brush_max_diameter_frac = 0.0790
                profiles[name] = prof
            active_name = raw.get("active_profile", active_name)
            if active_name not in profiles:
                active_name = next(iter(profiles))
            if "timing" in raw and schema_v >= 6:
                timing = TimingProfile.from_dict(raw["timing"])
            return profiles, active_name, timing
        except Exception:
            return builtins, active_name, timing

    def save_all(
        self,
        profiles: dict[str, WhiteboardProfile],
        active_name: str,
        timing: TimingProfile,
    ) -> None:
        self.config_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 8,
            "active_profile": active_name,
            "timing": timing.to_dict(),
            "profiles": {name: p.to_dict() for name, p in profiles.items()},
        }
        self.profiles_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
