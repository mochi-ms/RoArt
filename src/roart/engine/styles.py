"""Offline Photo-to-Art style preprocessing (vectorized Kuwahara, true XDoG, tone adjustments)."""

from __future__ import annotations

import cv2
import numpy as np

from roart.models import StyleConfig


def _ensure_rgb_uint8(image: np.ndarray, bg_fill_rgb: tuple[int, int, int]) -> np.ndarray:
    """Normalize arbitrary grayscale/RGB/RGBA input to contiguous uint8 RGB."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        if arr.dtype != np.uint8:
            arr_f = np.clip(arr.astype(np.float32), 0.0, 255.0)
            if arr_f.max() <= 1.0:
                arr_f = arr_f * 255.0
        else:
            arr_f = arr.astype(np.float32)
        alpha = arr_f[:, :, 3:4] / 255.0
        bg = np.array(bg_fill_rgb, dtype=np.float32).reshape(1, 1, 3)
        comp = arr_f[:, :, :3] * alpha + bg * (1.0 - alpha)
        return np.ascontiguousarray(np.clip(np.round(comp), 0, 255).astype(np.uint8))
    elif arr.ndim == 3 and arr.shape[2] > 4:
        arr = arr[:, :, :3]

    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        if arr_f.max() <= 1.0 and arr_f.min() >= 0.0:
            arr_f = arr_f * 255.0
        arr = np.clip(np.round(arr_f), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def _resize_smart(img: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Resize using INTER_AREA when downscaling and INTER_LANCZOS4 when upscaling."""
    h, w = img.shape[:2]
    new_w = max(1, int(new_w))
    new_h = max(1, int(new_h))
    if w == new_w and h == new_h:
        return img.copy()
    interp = cv2.INTER_AREA if (new_w < w or new_h < h) else cv2.INTER_LANCZOS4
    return cv2.resize(img, (new_w, new_h), interpolation=interp)


def _fit_to_square(
    img: np.ndarray,
    target_size: int,
    fit_mode: str,
    bg_fill_rgb: tuple[int, int, int],
) -> np.ndarray:
    """Resize/crop/pad an RGB image into target_size x target_size."""
    target_size = max(16, int(target_size))
    h, w = img.shape[:2]
    if fit_mode == "stretch":
        return _resize_smart(img, target_size, target_size)

    if fit_mode == "contain":
        scale = min(target_size / max(1, w), target_size / max(1, h))
        new_w = max(1, min(target_size, int(round(w * scale))))
        new_h = max(1, min(target_size, int(round(h * scale))))
        resized = _resize_smart(img, new_w, new_h)
        canvas = np.empty((target_size, target_size, 3), dtype=np.uint8)
        canvas[:, :] = bg_fill_rgb
        y0 = (target_size - new_h) // 2
        x0 = (target_size - new_w) // 2
        canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
        return canvas

    # Default: "cover" (scale to fill square completely, center-crop)
    scale = max(target_size / max(1, w), target_size / max(1, h))
    new_w = max(target_size, int(round(w * scale)))
    new_h = max(target_size, int(round(h * scale)))
    resized = _resize_smart(img, new_w, new_h)
    y0 = max(0, (new_h - target_size) // 2)
    x0 = max(0, (new_w - target_size) // 2)
    return np.ascontiguousarray(resized[y0 : y0 + target_size, x0 : x0 + target_size])


def _apply_tone_adjustments(img_rgb: np.ndarray, config: StyleConfig) -> np.ndarray:
    """Apply brightness, contrast, and saturation adjustments in float32."""
    out = img_rgb.astype(np.float32)

    # Brightness: normalized [-1, 1] -> pixel shift, or direct pixel delta if |b| > 1.5
    if abs(config.brightness) > 1e-4:
        delta = config.brightness * 255.0 if abs(config.brightness) <= 1.5 else config.brightness
        out = out + delta

    # Contrast around mid-gray (128)
    if abs(config.contrast - 1.0) > 1e-4:
        out = 128.0 + (out - 128.0) * float(config.contrast)

    out = np.clip(out, 0.0, 255.0)

    # Saturation in float32 HSV (exact hue & value preservation, zero banding)
    if abs(config.saturation - 1.0) > 1e-4:
        hsv = cv2.cvtColor(out / 255.0, cv2.COLOR_RGB2HSV)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(config.saturation), 0.0, 1.0)
        out = np.clip(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB) * 255.0, 0.0, 255.0)

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def _apply_unsharp_mask(img_rgb: np.ndarray, amount: float, sigma: float = 1.2) -> np.ndarray:
    """Apply clean unsharp-mask sharpening."""
    if abs(amount) <= 1e-4:
        return img_rgb
    img_f = img_rgb.astype(np.float32)
    blurred = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharp = img_f + (img_f - blurred) * float(amount * 1.45)
    return np.clip(np.round(sharp), 0, 255).astype(np.uint8)


def kuwahara_filter(
    image_rgb: np.ndarray,
    radius: int = 3,
    softness: float = 0.0,
) -> np.ndarray:
    """Vectorized 4-quadrant Kuwahara edge-preserving painterly filter via single cv2.boxFilter.

    Computes all 4 quadrant means and color-aware variances with a single padded boxFilter
    pass (4 zero-copy quadrant slices) for ~5ms speed on 384x384 RGB images.

    Args:
        image_rgb: (H, W, 3) uint8 RGB image.
        radius: Quadrant overlap radius >= 1 (window size = 2*radius + 1).
        softness: 0.0 for classic crisp min-variance Kuwahara (painterly oil facets),
                  >0.0 (e.g. 6.0..12.0) for smooth inverse-variance weighted Kuwahara (cel anime).
    """
    r = max(1, int(radius))
    h, w = image_rgb.shape[:2]
    img_f = image_rgb.astype(np.float32)

    # Pad by r on all sides so anchor=(0, 0) boxFilter of size (r+1, r+1) covers all 4 quadrants
    pad = cv2.copyMakeBorder(img_f, r, r, r, r, cv2.BORDER_REFLECT_101)
    ksize = (r + 1, r + 1)

    mean_full = cv2.boxFilter(pad, cv2.CV_32F, ksize, anchor=(0, 0), normalize=True)
    sq_full = cv2.boxFilter(pad * pad, cv2.CV_32F, ksize, anchor=(0, 0), normalize=True)

    # 4 zero-copy quadrant slices: TL, TR, BL, BR
    slices = (
        (slice(0, h), slice(0, w)),
        (slice(0, h), slice(r, r + w)),
        (slice(r, r + h), slice(0, w)),
        (slice(r, r + h), slice(r, r + w)),
    )

    means = np.stack([mean_full[sy, sx] for sy, sx in slices], axis=0)  # (4, H, W, 3)
    sqs = np.stack([sq_full[sy, sx] for sy, sx in slices], axis=0)  # (4, H, W, 3)

    # Color-aware variance across RGB channels (prevents bleeding across isoluminant color borders)
    variances = np.sum(np.maximum(0.0, sqs - means * means), axis=3)  # (4, H, W)

    if softness > 0.0:
        # Generalized smooth Kuwahara weighting (eliminates blocky corner stair-steps for anime)
        std = np.sqrt(variances + 1.0)
        weights = np.power(std + 1.0, -float(softness))
        w_sum = np.sum(weights, axis=0, keepdims=True) + 1e-8
        out = np.sum(means * (weights / w_sum)[:, :, :, None], axis=0)
    else:
        # Classic crisp argmin-variance Kuwahara
        min_idx = np.argmin(variances, axis=0)  # (H, W)
        out = np.take_along_axis(means, min_idx[None, :, :, None], axis=0)[0]

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def compute_xdog_edges(
    image_rgb: np.ndarray,
    sigma: float = 0.72,
    k: float = 1.6,
    p: float = 21.0,
    epsilon: float = 0.42,
    phi: float = 12.0,
    edge_only: float = 0.85,
    chroma_weight: float = 0.30,
) -> np.ndarray:
    """True Extended Difference of Gaussians (Winnemoller / XDoG) ink map in [0.0=ink, 1.0=paper].

    Parameters follow canonical XDoG formulation:
      - sigma: base Gaussian standard deviation (scaled gently to image resolution)
      - k: secondary Gaussian scale ratio (typically 1.6)
      - p: edge sharpness / DoG gain (typically 15..30)
      - epsilon: soft-threshold cutoff
      - phi: tanh ramp steepness
      - edge_only: blend between pure luminance-invariant ink lines (1.0) and tonal dark-fill XDoG (0.0)
      - chroma_weight: chromatic CIELAB boundary boost for isoluminant color borders
    """
    h, w = image_rgb.shape[:2]
    scale = max(0.65, min(1.5, min(h, w) / 384.0))
    sig = max(0.45, float(sigma) * scale)

    # Light denoise eliminates sensor/JPEG speckle without blurring crisp outlines
    smooth = cv2.bilateralFilter(image_rgb, d=5, sigmaColor=18, sigmaSpace=5)
    lab = cv2.cvtColor(smooth.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    lum = lab[:, :, 0] * 0.01  # [0, 1]

    g1 = cv2.GaussianBlur(lum, (0, 0), sigmaX=sig, sigmaY=sig)
    g2 = cv2.GaussianBlur(lum, (0, 0), sigmaX=sig * float(k), sigmaY=sig * float(k))

    # Canonical sharpened DoG: S_tonal = (1 + p)*g1 - p*g2 = g1 + p*(g1 - g2)
    # Luminance-invariant ink form: S_edge = 0.5 + p*(g1 - g2)
    dog_diff = g1 - g2
    s_tonal = g1 + float(p) * dog_diff
    s_edge = 0.5 + float(p) * dog_diff
    e_blend = float(np.clip(edge_only, 0.0, 1.0))
    response = (1.0 - e_blend) * s_tonal + e_blend * s_edge

    xdog = np.ones_like(response, dtype=np.float32)
    mask = response < float(epsilon)
    if np.any(mask):
        xdog[mask] = np.clip(1.0 + np.tanh(float(phi) * (response[mask] - float(epsilon))), 0.0, 1.0)

    # Chromatic boundary response catches isoluminant anime/color borders cleanly
    if chroma_weight > 0.0:
        a_ch = lab[:, :, 1] * (1.0 / 128.0)
        b_ch = lab[:, :, 2] * (1.0 / 128.0)
        gxa = cv2.Sobel(a_ch, cv2.CV_32F, 1, 0, ksize=3)
        gya = cv2.Sobel(a_ch, cv2.CV_32F, 0, 1, ksize=3)
        gxb = cv2.Sobel(b_ch, cv2.CV_32F, 1, 0, ksize=3)
        gyb = cv2.Sobel(b_ch, cv2.CV_32F, 0, 1, ksize=3)
        chroma_grad = np.sqrt(gxa * gxa + gya * gya + gxb * gxb + gyb * gyb)
        chroma_edge = np.clip((chroma_grad - 0.14) * 2.8, 0.0, 1.0)
        xdog = np.minimum(xdog, 1.0 - float(chroma_weight) * chroma_edge)

    return np.clip(xdog, 0.0, 1.0)


def _style_original(img_rgb: np.ndarray, config: StyleConfig) -> np.ndarray:
    """Subtle photographic clarity + light bilateral denoise for clean whiteboard strokes."""
    strength = float(np.clip(config.strength, 0.0, 1.0))
    denoised = cv2.bilateralFilter(img_rgb, d=5, sigmaColor=18, sigmaSpace=14)
    alpha_denoise = 0.22 + 0.30 * strength
    clean = cv2.addWeighted(img_rgb, 1.0 - alpha_denoise, denoised, alpha_denoise, 0.0)

    # Subtle mid-scale local clarity boost (enhances micro-contrast without noise)
    clean_f = clean.astype(np.float32)
    low = cv2.GaussianBlur(clean_f, (0, 0), sigmaX=6.0)
    detail = clean_f - low
    clarity_amt = 0.10 + 0.14 * strength
    out = np.clip(clean_f + detail * clarity_amt, 0.0, 255.0).astype(np.uint8)
    return _apply_unsharp_mask(out, config.sharpness)


def _style_anime(img_rgb: np.ndarray, config: StyleConfig) -> np.ndarray:
    """Crisp anime/webtoon cel-shading that preserves thin ink outlines and star-eye sparkles."""
    strength = float(np.clip(config.strength, 0.0, 1.0))

    # Pre-sharpen mildly so delicate anime micro-details (eyes, lashes, star pupils) stay crisp
    pre_sharp = _apply_unsharp_mask(img_rgb, max(0.18, config.sharpness))

    # Protect existing thin dark ink ridges & tiny bright eye/star catchlights BEFORE smoothing
    # so real anime illustrations (e.g. star eyes, thin arm outlines) never melt into blobs!
    pre_lab = cv2.cvtColor(pre_sharp.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    pre_L = pre_lab[:, :, 0]
    k5 = np.ones((5, 5), dtype=np.uint8)
    blackhat = cv2.morphologyEx(pre_L, cv2.MORPH_BLACKHAT, k5)
    tophat = cv2.morphologyEx(pre_L, cv2.MORPH_TOPHAT, k5)
    ink_protect = np.clip((blackhat - 13.0) / 22.0, 0.0, 1.0) * (pre_L < 58.0).astype(np.float32)
    sparkle_protect = np.clip((tophat - 15.0) / 20.0, 0.0, 1.0) * (pre_L > 72.0).astype(np.float32)
    detail_protect = np.clip(np.maximum(ink_protect, sparkle_protect), 0.0, 1.0)

    # Stage 1: Light edge-preserving bilateral + soft Kuwahara ONLY on smooth interiors
    kuw = kuwahara_filter(pre_sharp, radius=2, softness=9.0)
    bil = cv2.bilateralFilter(pre_sharp, d=5, sigmaColor=24, sigmaSpace=5)
    cel = cv2.addWeighted(kuw, 0.30, bil, 0.70, 0.0)

    # Stage 2: Single crisp bilateral pass for clean cel flats without eroding thin outlines
    for _ in range(1 if strength < 0.75 else 2):
        cel = cv2.bilateralFilter(cel, d=5, sigmaColor=22, sigmaSpace=4)

    # Re-anchor protected crisp ink outlines & eye catchlights onto the cel surface
    cel_f = cel.astype(np.float32) * (1.0 - detail_protect[:, :, None]) + pre_sharp.astype(np.float32) * detail_protect[:, :, None]
    cel = np.clip(np.round(cel_f), 0, 255).astype(np.uint8)

    # Stage 3: Smooth LAB lightness cel-quantization (soft tanh tonal steps) + vibrant chroma
    lab = cv2.cvtColor(cel.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    L = lab[:, :, 0]
    num_bands = max(6, int(round(11.0 - 3.6 * strength)))
    step = 100.0 / float(num_bands)
    scaled = L / step
    base_band = np.floor(scaled)
    frac = scaled - base_band
    k_steep = 4.2 + 4.0 * strength
    smooth_frac = 0.5 * (1.0 + np.tanh(k_steep * (frac - 0.5)) / np.tanh(0.5 * k_steep))
    L_cel = np.clip((base_band + smooth_frac) * step, 0.0, 100.0)
    cel_blend_l = (0.65 * strength) * (1.0 - detail_protect * 0.85)
    lab[:, :, 0] = L * (1.0 - cel_blend_l) + L_cel * cel_blend_l

    chroma_boost = 1.0 + 0.16 * strength
    lab[:, :, 1] = np.clip(lab[:, :, 1] * chroma_boost, -127.0, 127.0)
    lab[:, :, 2] = np.clip(lab[:, :, 2] * chroma_boost, -127.0, 127.0)
    cel_rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0, 0.0, 255.0)

    # Blend stylized cel surface with tone-adjusted base by strength
    base_f = img_rgb.astype(np.float32)
    blended = base_f * (1.0 - strength) + cel_rgb * strength

    # Stage 4: Crisp delicate XDoG ink lineart blended by lineart_weight and strength
    line_w = float(np.clip(config.lineart_weight, 0.0, 1.0))
    if line_w > 1e-3:
        xdog = compute_xdog_edges(
            pre_sharp,
            sigma=0.58,
            k=1.55,
            p=18.0,
            epsilon=0.40,
            phi=12.5,
            edge_only=0.92,
            chroma_weight=0.18,
        )
        ink_strength = np.clip((1.0 - xdog) * line_w * (0.40 + 0.60 * strength) * 1.25, 0.0, 0.88)
        ink_color = np.array([26.0, 22.0, 36.0], dtype=np.float32).reshape(1, 1, 3)
        blended = blended * (1.0 - ink_strength[:, :, None]) + ink_color * ink_strength[:, :, None]

    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _style_oil(img_rgb: np.ndarray, config: StyleConfig) -> np.ndarray:
    """Rich painterly oil style: vectorized Kuwahara facets + edgePreservingFilter + impasto relief."""
    strength = float(np.clip(config.strength, 0.0, 1.0))
    h, w = img_rgb.shape[:2]

    # Stage 1: Crisp 4-quadrant Kuwahara creates authentic oil-paint brush facets
    kuw_r = max(2, int(round((2.2 + 2.2 * strength) * (min(h, w) / 384.0))))
    kuw_r = min(5, kuw_r)
    kuw = kuwahara_filter(img_rgb, radius=kuw_r, softness=0.0)

    # Stage 2: Edge-preserving recursive filter blends Kuwahara facets smoothly while keeping edges
    bgr = cv2.cvtColor(kuw, cv2.COLOR_RGB2BGR)
    sigma_s = 36.0 + 28.0 * strength
    sigma_r = 0.34 + 0.16 * strength
    epf = cv2.edgePreservingFilter(bgr, flags=cv2.RECURS_FILTER, sigma_s=sigma_s, sigma_r=sigma_r)
    oil_u8 = cv2.cvtColor(epf, cv2.COLOR_BGR2RGB)
    # Blend crisp Kuwahara facets (55%) with smooth EPF (45%) for rich brush-ready oil texture
    oil_u8 = cv2.addWeighted(kuw, 0.55, oil_u8, 0.45, 0.0)
    oil_f = oil_u8.astype(np.float32)

    # Stage 3: Directional impasto pigment-ridge relief + local contrast boost
    gray = cv2.cvtColor(oil_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    ridge = cv2.GaussianBlur(gx * 0.65 - gy * 0.76, (0, 0), sigmaX=1.0)
    impasto_lift = np.clip(ridge * (16.0 + 18.0 * strength), -18.0, 18.0)

    low = cv2.GaussianBlur(oil_f, (0, 0), sigmaX=7.0)
    oil_f = np.clip(oil_f + (oil_f - low) * (0.20 + 0.24 * strength) + impasto_lift[:, :, None], 0.0, 255.0)

    # Rich warm pigment saturation boost in LAB
    lab = cv2.cvtColor(oil_f / 255.0, cv2.COLOR_RGB2Lab)
    lab[:, :, 1] = np.clip(lab[:, :, 1] * (1.0 + 0.15 * strength), -127.0, 127.0)
    lab[:, :, 2] = np.clip(lab[:, :, 2] * (1.0 + 0.15 * strength), -127.0, 127.0)
    edge_darken = np.clip(grad_mag * 0.20 * strength, 0.0, 0.12)
    lab[:, :, 0] = np.clip(lab[:, :, 0] * (1.0 - edge_darken), 0.0, 100.0)
    styled = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255.0, 0.0, 255.0)

    out = img_rgb.astype(np.float32) * (1.0 - strength) + styled * strength
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return _apply_unsharp_mask(out_u8, config.sharpness)


def _style_watercolor(img_rgb: np.ndarray, config: StyleConfig) -> np.ndarray:
    """Delicate luminous watercolor: OpenCV stylization + soft wash + wet edge pooling + paper lift."""
    strength = float(np.clip(config.strength, 0.0, 1.0))
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Combine luminous edge-preserving wash with OpenCV stylization (avoids heavy black comic lines)
    sigma_s = 50.0 + 25.0 * strength
    stylized_bgr = cv2.stylization(bgr, sigma_s=sigma_s, sigma_r=0.30 + 0.12 * strength)
    soft_bgr = cv2.edgePreservingFilter(bgr, flags=cv2.RECURS_FILTER, sigma_s=55.0, sigma_r=0.45)
    wc_bgr = cv2.addWeighted(soft_bgr, 0.58, stylized_bgr, 0.42, 0.0)
    wc = cv2.cvtColor(wc_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    # Delicate wet-pigment edge pooling (pigment concentrates softly along wet color borders)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    g_small = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.0)
    g_large = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.8)
    edge_pool = np.clip((g_large - g_small) * 4.2, 0.0, 1.0)
    edge_weight = (0.10 + 0.14 * strength) * (0.5 + 0.5 * float(np.clip(config.lineart_weight, 0.0, 1.0)))
    wc = wc * (1.0 - edge_pool[:, :, None] * edge_weight)

    # Airy warm paper luminance lift (brightens highlights & gives translucent wash feel)
    paper = np.array([252.0, 249.0, 244.0], dtype=np.float32).reshape(1, 1, 3)
    lum = (0.299 * wc[:, :, 0] + 0.587 * wc[:, :, 1] + 0.114 * wc[:, :, 2]) / 255.0
    paper_blend = (0.08 + 0.16 * strength) * (0.45 + 0.55 * lum)
    wc = wc * (1.0 - paper_blend[:, :, None]) + paper * paper_blend[:, :, None]

    # Gentle translucent pastel lift
    wc = np.clip(255.0 * np.power(np.clip(wc / 255.0, 0.0, 1.0), 1.0 - 0.12 * strength), 0.0, 255.0)

    out = img_rgb.astype(np.float32) * (1.0 - strength) + wc * strength
    out_u8 = np.clip(np.round(out), 0, 255).astype(np.uint8)
    return _apply_unsharp_mask(out_u8, config.sharpness * 0.65)


def _style_sketch(img_rgb: np.ndarray, config: StyleConfig) -> np.ndarray:
    """Crisp true-XDoG manga/ink linework + subtle hand-drawn cross-hatching on white paper."""
    strength = float(np.clip(config.strength, 0.0, 1.0))
    line_w = float(np.clip(config.lineart_weight, 0.0, 1.0))
    h, w = img_rgb.shape[:2]

    pre_sharp = _apply_unsharp_mask(img_rgb, max(0.25, config.sharpness))

    # Crisp true XDoG ink outlines (slightly stronger tonal ink blacks in deep shadows)
    xdog = compute_xdog_edges(
        pre_sharp,
        sigma=0.72,
        k=1.6,
        p=24.0,
        epsilon=0.43,
        phi=14.0,
        edge_only=0.78,
        chroma_weight=0.28,
    )

    # Smooth luminance map for tonal shading & cross-hatching
    lab = cv2.cvtColor(pre_sharp.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    lum = cv2.GaussianBlur(lab[:, :, 0] * 0.01, (0, 0), sigmaX=1.8)  # [0, 1]

    # Procedural diagonal cross-hatching grids with subtle organic wobble
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    spacing = max(4.5, min(7.5, min(h, w) / 64.0))
    freq = (2.0 * np.pi) / spacing
    wobble = 0.55 * np.sin(xx * 0.045 + yy * 0.03) + 0.35 * np.cos(yy * 0.055 - xx * 0.02)

    h1_wave = 0.5 + 0.5 * np.sin((xx + yy) * freq * 0.7071 + wobble)
    hatch1 = np.clip((h1_wave - 0.62) / 0.38, 0.0, 1.0)

    h2_wave = 0.5 + 0.5 * np.sin((xx - yy) * freq * 0.7071 - wobble * 0.85)
    hatch2 = np.clip((h2_wave - 0.65) / 0.35, 0.0, 1.0)

    mid_shadow = np.clip((0.68 - lum) / 0.36, 0.0, 1.0)
    deep_shadow = np.clip((0.38 - lum) / 0.28, 0.0, 1.0)
    core_black = np.clip((0.16 - lum) / 0.16, 0.0, 1.0)

    hatch_density = 0.35 + 0.50 * strength
    shade = (
        mid_shadow * hatch1 * 0.42 * hatch_density
        + deep_shadow * hatch2 * 0.48 * hatch_density
        + core_black * 0.55 * hatch_density
    )
    shade = np.clip(shade, 0.0, 0.84)

    ink_gain = 0.78 + 0.45 * line_w
    ink = np.clip((1.0 - xdog) * ink_gain, 0.0, 1.0)
    darkness = np.clip(np.maximum(ink, shade * 0.86) + ink * shade * 0.14, 0.0, 0.94)

    paper_rgb = np.array([252.0, 252.0, 250.0], dtype=np.float32).reshape(1, 1, 3)
    graphite_rgb = np.array([22.0, 22.0, 26.0], dtype=np.float32).reshape(1, 1, 3)
    sketch = paper_rgb * (1.0 - darkness[:, :, None]) + graphite_rgb * darkness[:, :, None]

    return np.clip(np.round(sketch), 0, 255).astype(np.uint8)


def apply_style(image_rgb: np.ndarray, config: StyleConfig, target_size: int) -> np.ndarray:
    """Resize/fit, tone-adjust, and apply the configured Photo-to-Art style.

    Returns a contiguous uint8 RGB array of shape (target_size, target_size, 3).
    """
    rgb = _ensure_rgb_uint8(image_rgb, config.bg_fill_rgb)
    fitted = _fit_to_square(rgb, target_size, config.fit_mode, config.bg_fill_rgb)
    toned = _apply_tone_adjustments(fitted, config)

    mode = config.style_mode
    if mode == "anime":
        out = _style_anime(toned, config)
    elif mode == "oil":
        out = _style_oil(toned, config)
    elif mode == "watercolor":
        out = _style_watercolor(toned, config)
    elif mode == "sketch":
        out = _style_sketch(toned, config)
    else:
        out = _style_original(toned, config)

    return np.ascontiguousarray(out, dtype=np.uint8)
