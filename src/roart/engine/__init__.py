"""RoArt rendering engine: Photo-to-Art styling, CIELAB quantization, stroke synthesis, and optimization."""

from roart.engine.color import (
    compute_quality_metrics,
    quantize_image_lab,
    rgb_to_podiums_hsv_coords,
)
from roart.engine.neural_style import (
    discover_onnx_models,
    is_onnx_available,
    run_animegan_onnx,
)
from roart.engine.optimizer import (
    batch_and_sort_strokes,
    clip_strokes_to_safe_zones,
    estimate_draw_time,
    simplify_polyline,
)
from roart.engine.renderer import (
    build_paint_plan,
    simulate_strokes,
)
from roart.engine.styles import (
    apply_style,
    compute_xdog_edges,
    kuwahara_filter,
)

__all__ = [
    "apply_style",
    "batch_and_sort_strokes",
    "build_paint_plan",
    "clip_strokes_to_safe_zones",
    "compute_quality_metrics",
    "compute_xdog_edges",
    "discover_onnx_models",
    "estimate_draw_time",
    "is_onnx_available",
    "kuwahara_filter",
    "quantize_image_lab",
    "rgb_to_podiums_hsv_coords",
    "run_animegan_onnx",
    "simplify_polyline",
    "simulate_strokes",
]
