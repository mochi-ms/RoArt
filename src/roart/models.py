"""Core data structures shared across RoArt engine, automation, and UI."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Literal


@dataclass(frozen=True)
class NormalizedPoint:
    """Point normalized to [0.0, 1.0] relative to screen or canvas."""

    x: float
    y: float

    def to_pixels(self, width: int, height: int, ox: int = 0, oy: int = 0) -> tuple[int, int]:
        return (int(round(ox + self.x * width)), int(round(oy + self.y * height)))

    def to_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizedPoint:
        return cls(x=float(data["x"]), y=float(data["y"]))


@dataclass(frozen=True)
class NormalizedRect:
    """Rectangle normalized to [0.0, 1.0]."""

    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    def contains(self, x: float, y: float, pad: float = 0.0) -> bool:
        return (self.x0 - pad) <= x <= (self.x1 + pad) and (self.y0 - pad) <= y <= (self.y1 + pad)

    def to_pixel_rect(self, width: int, height: int, ox: int = 0, oy: int = 0) -> tuple[int, int, int, int]:
        return (
            int(round(ox + self.x0 * width)),
            int(round(oy + self.y0 * height)),
            int(round(ox + self.x1 * width)),
            int(round(oy + self.y1 * height)),
        )

    def to_dict(self) -> dict[str, float]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NormalizedRect:
        return cls(
            x0=float(data["x0"]),
            y0=float(data["y0"]),
            x1=float(data["x1"]),
            y1=float(data["y1"]),
        )


@dataclass
class SafeZone:
    """Overlay exclusion zone inside the whiteboard canvas (canvas-normalized 0..1)."""

    name: str
    rect: NormalizedRect
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "rect": self.rect.to_dict(), "enabled": self.enabled}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SafeZone:
        return cls(
            name=str(data["name"]),
            rect=NormalizedRect.from_dict(data["rect"]),
            enabled=bool(data.get("enabled", True)),
        )


@dataclass
class WhiteboardProfile:
    """Calibration profile mapping normalized UI controls on a target screen/window."""

    name: str
    canvas_rect: NormalizedRect
    safe_zones: list[SafeZone] = field(default_factory=list)
    pencil_btn: NormalizedPoint = field(default_factory=lambda: NormalizedPoint(0.5161, 0.4337))
    eraser_btn: NormalizedPoint = field(default_factory=lambda: NormalizedPoint(0.5161, 0.4887))
    bucket_btn: NormalizedPoint = field(default_factory=lambda: NormalizedPoint(0.5161, 0.5437))
    slider_top: NormalizedPoint = field(default_factory=lambda: NormalizedPoint(0.2363, 0.3906))
    slider_bottom: NormalizedPoint = field(default_factory=lambda: NormalizedPoint(0.2363, 0.5868))
    brush_min_value: int = 3
    brush_max_value: int = 60
    brush_min_diameter_frac: float = 0.0056
    brush_max_diameter_frac: float = 0.0790
    hex_input: NormalizedPoint = field(default_factory=lambda: NormalizedPoint(0.6455, 0.7431))
    hsv_square: NormalizedRect = field(
        default_factory=lambda: NormalizedRect(0.5537, 0.5573, 0.6426, 0.7066)
    )
    hsv_hue_reversed: bool = True
    value_bar: NormalizedRect = field(
        default_factory=lambda: NormalizedRect(0.6484, 0.5573, 0.6602, 0.7066)
    )
    color_preview_swatch: NormalizedPoint = field(
        default_factory=lambda: NormalizedPoint(0.5680, 0.7431)
    )
    layer_add_btn: NormalizedPoint = field(default_factory=lambda: NormalizedPoint(0.6508, 0.3925))
    color_mode: Literal["hex", "hsv"] = "hsv"
    hex_include_hash: bool = True
    use_bucket_bg: bool = False
    use_safe_zones: bool = True
    verify_live_feedback: bool = True
    draw_rect: NormalizedRect | None = None
    # Optional reference monitor rectangle in virtual desktop pixels (0 = primary monitor)
    monitor_left: int = 0
    monitor_top: int = 0
    monitor_width: int = 0
    monitor_height: int = 0

    def slider_fraction_for_diameter(self, diameter_frac: float) -> float:
        """Map desired canvas-relative brush diameter fraction to slider t in [0=bottom/min, 1=top/max]."""
        span = max(1e-6, self.brush_max_diameter_frac - self.brush_min_diameter_frac)
        t = (diameter_frac - self.brush_min_diameter_frac) / span
        return max(0.0, min(1.0, t))

    def slider_point_for_diameter(self, diameter_frac: float) -> NormalizedPoint:
        t = self.slider_fraction_for_diameter(diameter_frac)
        x = self.slider_bottom.x + t * (self.slider_top.x - self.slider_bottom.x)
        y = self.slider_bottom.y + t * (self.slider_top.y - self.slider_bottom.y)
        return NormalizedPoint(x, y)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "canvas_rect": self.canvas_rect.to_dict(),
            "safe_zones": [z.to_dict() for z in self.safe_zones],
            "pencil_btn": self.pencil_btn.to_dict(),
            "eraser_btn": self.eraser_btn.to_dict(),
            "bucket_btn": self.bucket_btn.to_dict(),
            "slider_top": self.slider_top.to_dict(),
            "slider_bottom": self.slider_bottom.to_dict(),
            "brush_min_value": self.brush_min_value,
            "brush_max_value": self.brush_max_value,
            "brush_min_diameter_frac": self.brush_min_diameter_frac,
            "brush_max_diameter_frac": self.brush_max_diameter_frac,
            "hex_input": self.hex_input.to_dict(),
            "hsv_square": self.hsv_square.to_dict(),
            "hsv_hue_reversed": self.hsv_hue_reversed,
            "value_bar": self.value_bar.to_dict(),
            "color_preview_swatch": self.color_preview_swatch.to_dict(),
            "layer_add_btn": self.layer_add_btn.to_dict(),
            "color_mode": self.color_mode,
            "hex_include_hash": self.hex_include_hash,
            "use_bucket_bg": self.use_bucket_bg,
            "use_safe_zones": self.use_safe_zones,
            "verify_live_feedback": self.verify_live_feedback,
            "draw_rect": self.draw_rect.to_dict() if self.draw_rect is not None else None,
            "monitor_left": self.monitor_left,
            "monitor_top": self.monitor_top,
            "monitor_width": self.monitor_width,
            "monitor_height": self.monitor_height,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WhiteboardProfile:
        return cls(
            name=str(data.get("name", "Custom")),
            canvas_rect=NormalizedRect.from_dict(data["canvas_rect"]),
            safe_zones=[SafeZone.from_dict(z) for z in data.get("safe_zones", [])],
            pencil_btn=NormalizedPoint.from_dict(data["pencil_btn"]),
            eraser_btn=NormalizedPoint.from_dict(data["eraser_btn"]),
            bucket_btn=NormalizedPoint.from_dict(data["bucket_btn"]),
            slider_top=NormalizedPoint.from_dict(data["slider_top"]),
            slider_bottom=NormalizedPoint.from_dict(data["slider_bottom"]),
            brush_min_value=int(data.get("brush_min_value", 3)),
            brush_max_value=int(data.get("brush_max_value", 60)),
            brush_min_diameter_frac=float(data.get("brush_min_diameter_frac", 0.0056)),
            brush_max_diameter_frac=float(data.get("brush_max_diameter_frac", 0.0790)),
            hex_input=NormalizedPoint.from_dict(data["hex_input"]),
            hsv_square=NormalizedRect.from_dict(data["hsv_square"]),
            hsv_hue_reversed=bool(data.get("hsv_hue_reversed", True)),
            value_bar=NormalizedRect.from_dict(data["value_bar"]),
            color_preview_swatch=(
                NormalizedPoint.from_dict(data["color_preview_swatch"])
                if data.get("color_preview_swatch") is not None
                else NormalizedPoint(0.5680, 0.7431)
            ),
            layer_add_btn=NormalizedPoint.from_dict(data["layer_add_btn"]),
            color_mode=data.get("color_mode", "hsv"),
            hex_include_hash=bool(data.get("hex_include_hash", True)),
            use_bucket_bg=bool(data.get("use_bucket_bg", False)),
            use_safe_zones=bool(data.get("use_safe_zones", True)),
            verify_live_feedback=bool(data.get("verify_live_feedback", True)),
            draw_rect=(
                NormalizedRect.from_dict(data["draw_rect"])
                if data.get("draw_rect") is not None
                else None
            ),
            monitor_left=int(data.get("monitor_left", 0)),
            monitor_top=int(data.get("monitor_top", 0)),
            monitor_width=int(data.get("monitor_width", 0)),
            monitor_height=int(data.get("monitor_height", 0)),
        )


@dataclass
class TimingProfile:
    """Frame-synchronized input timing profile to eliminate Roblox stray-line bugs."""

    preset_name: str = "Balanced (60fps)"
    target_fps: int = 60
    move_settle_ms: float = 22.0
    down_dwell_ms: float = 24.0
    drag_step_px: float = 6.0
    drag_step_ms: float = 3.0
    end_dwell_ms: float = 16.0
    after_up_ms: float = 34.0
    color_change_ms: float = 100.0
    brush_change_ms: float = 95.0
    min_drag_for_dot_px: float = 1.5
    failsafe_jump_px: int = 180
    human_pacing: bool = True  # Organic part-transition breath pauses & careful facial detail rhythm

    def min_safe_release_ms(self) -> float:
        """Minimum release pause to cross at least 1 Roblox render frame cleanly."""
        return (1000.0 / max(24, self.target_fps)) * 1.25

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TimingProfile:
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


TIMING_PRESETS: dict[str, TimingProfile] = {
    "turbo": TimingProfile(
        preset_name="Turbo (Fast 60fps)",
        target_fps=60,
        move_settle_ms=18.0,
        down_dwell_ms=20.0,
        drag_step_px=6.5,
        drag_step_ms=2.5,
        end_dwell_ms=14.0,
        after_up_ms=28.0,
        color_change_ms=95.0,
        brush_change_ms=90.0,
    ),
    "balanced": TimingProfile(
        preset_name="Balanced (60fps)",
        target_fps=60,
        move_settle_ms=22.0,
        down_dwell_ms=24.0,
        drag_step_px=6.0,
        drag_step_ms=3.0,
        end_dwell_ms=16.0,
        after_up_ms=34.0,
        color_change_ms=100.0,
        brush_change_ms=95.0,
    ),
    "safe": TimingProfile(
        preset_name="Ultra-Safe (Low FPS)",
        target_fps=40,
        move_settle_ms=30.0,
        down_dwell_ms=32.0,
        drag_step_px=5.0,
        drag_step_ms=4.5,
        end_dwell_ms=20.0,
        after_up_ms=44.0,
        color_change_ms=140.0,
        brush_change_ms=120.0,
    ),
}


@dataclass
class StyleConfig:
    """Photo-to-Art preprocessing settings."""

    style_mode: Literal["original", "anime", "oil", "watercolor", "sketch"] = "original"
    strength: float = 0.60
    brightness: float = 0.0
    contrast: float = 1.04
    saturation: float = 1.06
    sharpness: float = 0.25
    lineart_weight: float = 0.35
    fit_mode: Literal["cover", "contain", "stretch"] = "contain"
    bg_fill_rgb: tuple[int, int, int] = (255, 255, 255)


@dataclass
class RenderConfig:
    """Stroke synthesis and quality-vs-speed parameters."""

    engine_mode: Literal["painterly", "vector_anime", "precision_rle", "fast_sketch"] = "precision_rle"
    quality_preset: Literal["fast", "balanced", "high", "ultra"] = "balanced"
    canvas_res: int = 384
    num_colors: int = 64
    brush_tiers: list[float] = field(default_factory=lambda: [0.042, 0.018, 0.0075])
    max_strokes: int = 2400
    detail_error_threshold: float = 6.0
    edge_boost: float = 1.65
    add_lineart_pass: bool = False
    use_bucket_bg: bool = False
    respect_safe_zones: bool = True
    safe_inset_frame: bool = True  # Frame entire artwork strictly inside obstacle-free inner box by default
    clean_light_bg: bool = True  # Auto-skip border-connected near-white studio backdrops on white canvas
    drawing_order: Literal["artist", "fast"] = "artist"  # "artist": rough sketch -> part-by-part -> eyes/mouth -> highlights
    add_under_sketch: bool = True  # Light top-to-bottom silhouette & landmark guide sketch first in artist mode

    @classmethod
    def from_preset(
        cls,
        preset: Literal["fast", "balanced", "high", "ultra"],
        engine_mode: Literal["painterly", "vector_anime", "precision_rle", "fast_sketch"] = "precision_rle",
        min_brush_frac: float = 0.0056,
    ) -> RenderConfig:
        b_min = max(0.0050, min_brush_frac)
        b_fine = max(0.0072, b_min * 1.25)
        b_mid = min(0.024, max(0.0155, b_min * 2.9))
        b_coarse = min(0.050, max(0.036, b_min * 7.4))
        if preset == "fast":
            return cls(
                engine_mode=engine_mode,
                quality_preset="fast",
                canvas_res=320,
                num_colors=36,
                brush_tiers=[b_coarse, b_mid, max(0.010, b_fine * 1.3)],
                max_strokes=1100,
                detail_error_threshold=9.5,
                edge_boost=1.5,
                use_bucket_bg=False,
                safe_inset_frame=True,
            )
        if preset == "high":
            return cls(
                engine_mode=engine_mode,
                quality_preset="high",
                canvas_res=416,
                num_colors=96,
                brush_tiers=[b_coarse, b_mid, b_min],
                max_strokes=3800,
                detail_error_threshold=4.2,
                edge_boost=1.85,
                use_bucket_bg=False,
                safe_inset_frame=True,
            )
        if preset == "ultra":
            return cls(
                engine_mode=engine_mode,
                quality_preset="ultra",
                canvas_res=448,
                num_colors=128,
                brush_tiers=[b_coarse, b_mid, b_min],
                max_strokes=5400,
                detail_error_threshold=3.0,
                edge_boost=2.0,
                use_bucket_bg=False,
                safe_inset_frame=True,
            )
        return cls(
            engine_mode=engine_mode,
            quality_preset="balanced",
            canvas_res=384,
            num_colors=64,
            brush_tiers=[b_coarse, b_mid, b_min],
            max_strokes=2400,
            detail_error_threshold=5.6,
            edge_boost=1.75,
            use_bucket_bg=False,
            safe_inset_frame=True,
        )


@dataclass
class Stroke:
    """Single continuous pen stroke or bucket fill in canvas-normalized coordinates."""

    points: list[tuple[float, float]]
    color_rgb: tuple[int, int, int]
    brush_diameter_frac: float
    brush_tier_idx: int = 0
    is_bucket_fill: bool = False
    pass_name: str = ""
    region_tag: str = ""  # Semantic artist part (e.g. "sketch", "bg", "skin", "hair", "clothes_0", "eye_left", "eye_right", "mouth_nose")

    @property
    def hex_color(self) -> str:
        r, g, b = self.color_rgb
        return f"#{r:02X}{g:02X}{b:02X}"


@dataclass
class RenderStats:
    """Quality, efficiency, and timing telemetry for a generated PaintPlan."""

    stroke_count: int
    point_count: int
    color_count: int
    color_switches: int
    brush_switches: int
    estimated_seconds: float
    ssim_score: float
    psnr_db: float
    mean_delta_e: float
    clipped_strokes: int = 0
    compute_ms: float = 0.0


@dataclass
class PaintPlan:
    """Complete drawing plan ready for preview and execution."""

    strokes: list[Stroke]
    palette_rgb: list[tuple[int, int, int]]
    background_rgb: tuple[int, int, int]
    styled_image: Any  # np.ndarray (H, W, 3) uint8 RGB
    simulated_canvas: Any  # np.ndarray (H, W, 3) uint8 RGB
    stats: RenderStats
    canvas_res: int
