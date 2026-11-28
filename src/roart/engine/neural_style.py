"""Optional ONNX Runtime neural style transfer adapter (AnimeGANv2 / AnimeGANv3).

Allows dropping any standard AnimeGANv2 / AnimeGANv3 `.onnx` model (e.g.
`AnimeGANv2_Hayao.onnx`, `AnimeGANv2_Shinkai.onnx`, `AnimeGANv3_Portrait.onnx`)
into `models/` or `~/.roart/models/` for true neural photo-to-anime stylization,
with graceful offline fallback to RoArt's built-in Kuwahara + XDoG anime engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover - optional runtime
    ort = None  # type: ignore[assignment]


_SESSION_CACHE: dict[str, Any] = {}


def discover_onnx_models(extra_dirs: list[Path] | None = None) -> list[Path]:
    """Return sorted `.onnx` style model paths found in standard RoArt model directories."""
    search_dirs: list[Path] = [
        Path.home() / ".roart" / "models",
        Path(__file__).resolve().parents[3] / "models",
    ]
    if extra_dirs:
        search_dirs.extend(extra_dirs)

    found: dict[str, Path] = {}
    for d in search_dirs:
        if d.is_dir():
            for p in sorted(d.glob("*.onnx")):
                found[p.name] = p
    return list(found.values())


def is_onnx_available() -> bool:
    return ort is not None


def run_animegan_onnx(image_rgb: np.ndarray, model_path: Path | str) -> np.ndarray:
    """Run AnimeGANv2/v3 ONNX inference on an RGB uint8 image and return RGB uint8."""
    if ort is None:
        raise RuntimeError("onnxruntime is not installed")
    path_str = str(Path(model_path).resolve())
    session = _SESSION_CACHE.get(path_str)
    if session is None:
        available = ort.get_available_providers()
        providers = [
            p for p in ("DmlExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
            if p in available
        ] or ["CPUExecutionProvider"]
        session = ort.InferenceSession(path_str, providers=providers)
        _SESSION_CACHE[path_str] = session

    inp = session.get_inputs()[0]
    shape = inp.shape
    h, w = image_rgb.shape[:2]

    # Align to multiple of 32 (required by AnimeGAN encoder/decoder)
    nh = max(64, ((h + 15) // 32) * 32)
    nw = max(64, ((w + 15) // 32) * 32)
    resized = cv2.resize(image_rgb, (nw, nh), interpolation=cv2.INTER_AREA if nw < w else cv2.INTER_LANCZOS4)
    tensor = resized.astype(np.float32) / 127.5 - 1.0

    # Support both NHWC (AnimeGANv2/v3 TF-exported) and NCHW (PyTorch-exported) layouts
    is_nchw = len(shape) == 4 and (shape[1] == 3)
    if is_nchw:
        batch = np.transpose(tensor, (2, 0, 1))[None, ...]
    else:
        batch = tensor[None, ...]

    out = session.run(None, {inp.name: batch})[0]
    arr = np.squeeze(out, axis=0)
    if is_nchw and arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    arr = np.clip((arr + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
    if arr.shape[0] != h or arr.shape[1] != w:
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LANCZOS4)
    return arr
