"""Fast perceptual CIELAB quantization, Podiums HSV mapping, and image quality metrics."""

from __future__ import annotations

import colorsys
import math

import cv2
import numpy as np

from roart.models import NormalizedPoint, WhiteboardProfile


def rgb_to_lab_f32(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image (H, W, 3) to true float32 CIELAB (L: 0..100, a/b: -127..127)."""
    if rgb.dtype == np.uint8:
        rgb_f = rgb.astype(np.float32) * (1.0 / 255.0)
    else:
        rgb_f = np.clip(rgb.astype(np.float32), 0.0, 255.0)
        if rgb_f.max() > 1.0:
            rgb_f = rgb_f * (1.0 / 255.0)
    return cv2.cvtColor(rgb_f, cv2.COLOR_RGB2Lab)


def lab_centers_to_rgb_u8(centers_lab: np.ndarray) -> np.ndarray:
    """Convert (K, 3) float32 CIELAB centers into (K, 3) uint8 RGB."""
    lab_img = np.ascontiguousarray(centers_lab.reshape(1, -1, 3), dtype=np.float32)
    rgb_f = cv2.cvtColor(lab_img, cv2.COLOR_Lab2RGB).reshape(-1, 3)
    return np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)


def _assign_nearest_lab_chunked(
    pixels_lab: np.ndarray,
    centers_lab: np.ndarray,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Assign each (N, 3) LAB pixel to its nearest (K, 3) LAB center via BLAS matmul."""
    n_pixels = pixels_lab.shape[0]
    centers_t = np.ascontiguousarray(centers_lab.T, dtype=np.float32)  # (3, K)
    centers_sq = np.sum(centers_lab * centers_lab, axis=1, dtype=np.float32)  # (K,)
    labels = np.empty(n_pixels, dtype=np.int32)

    for start in range(0, n_pixels, chunk_size):
        end = min(n_pixels, start + chunk_size)
        chunk = pixels_lab[start:end]  # (C, 3)
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2 * x @ c.T; argmin omits constant ||x||^2
        dist_proxy = centers_sq[None, :] - 2.0 * (chunk @ centers_t)
        labels[start:end] = np.argmin(dist_proxy, axis=1)

    return labels


def quantize_image_lab(
    image_rgb: np.ndarray,
    num_colors: int,
    saliency_map: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """Quantize an RGB image in perceptual CIELAB space using smart saliency-weighted sampling.

    Returns:
        (quantized_rgb, label_map, palette_rgb) where:
          - quantized_rgb: (H, W, 3) uint8 RGB image
          - label_map: (H, W) int32 indices into palette_rgb
          - palette_rgb: list of (R, G, B) int tuples actually used in label_map
    """
    rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    h, w = rgb.shape[:2]
    n_pixels = h * w
    k_target = max(1, int(num_colors))

    # Fast exact path when the image already has <= num_colors unique RGB values
    flat_rgb = rgb.reshape(n_pixels, 3)
    packed = (
        (flat_rgb[:, 0].astype(np.uint32) << 16)
        | (flat_rgb[:, 1].astype(np.uint32) << 8)
        | flat_rgb[:, 2].astype(np.uint32)
    )
    uniq_packed, inv_idx = np.unique(packed, return_inverse=True)
    if len(uniq_packed) <= k_target:
        palette_arr = np.stack(
            [
                ((uniq_packed >> 16) & 0xFF).astype(np.uint8),
                ((uniq_packed >> 8) & 0xFF).astype(np.uint8),
                (uniq_packed & 0xFF).astype(np.uint8),
            ],
            axis=1,
        )
        palette_rgb = [(int(r), int(g), int(b)) for r, g, b in palette_arr]
        label_map = inv_idx.reshape(h, w).astype(np.int32)
        return rgb.copy(), label_map, palette_rgb

    if k_target == 1:
        mean_rgb = tuple(int(round(v)) for v in flat_rgb.mean(axis=0))
        quantized = np.empty_like(rgb)
        quantized[:, :] = mean_rgb
        return quantized, np.zeros((h, w), dtype=np.int32), [mean_rgb]

    # Convert full image to float32 true CIELAB
    lab_img = rgb_to_lab_f32(rgb)
    flat_lab = lab_img.reshape(n_pixels, 3)

    # Smart stratified + saliency/chroma-weighted + diversity-bin sample for k-means
    rng = np.random.default_rng(42)
    sample_budget = min(n_pixels, max(5500, min(11000, k_target * 125)))

    if n_pixels <= sample_budget:
        samples = flat_lab
    else:
        n_strat = int(sample_budget * 0.44)
        n_sal = int(sample_budget * 0.44)
        n_div = sample_budget - n_strat - n_sal

        # 1) Regular spatial stratified sample (even coverage of backgrounds/gradients)
        stride = max(1.0, n_pixels / float(n_strat))
        strat_idx = np.floor(np.arange(n_strat, dtype=np.float64) * stride).astype(np.int64)
        strat_idx = np.clip(strat_idx, 0, n_pixels - 1)

        # 2) Saliency + chroma + extreme-luminance weighted sample (eyes, lips, lapel pins, anime accents)
        L = flat_lab[:, 0]
        chroma = np.sqrt(flat_lab[:, 1] * flat_lab[:, 1] + flat_lab[:, 2] * flat_lab[:, 2])
        chroma_norm = np.clip(chroma * (1.0 / 85.0), 0.0, 1.4)
        extreme_lum = np.where((L < 16.0) | (L > 88.0), 0.90, 0.0).astype(np.float32)

        if saliency_map is not None:
            sal = np.asarray(saliency_map, dtype=np.float32)
            if sal.shape[:2] != (h, w):
                sal = cv2.resize(sal, (w, h), interpolation=cv2.INTER_AREA)
            sal_flat = np.clip(sal.reshape(n_pixels), 0.0, 1.0)
            weights = (0.20 + 1.65 * sal_flat) * (1.0 + 1.55 * chroma_norm + extreme_lum)
        else:
            # Estimate fast local gradient saliency directly from LAB L channel
            gx = cv2.Sobel(lab_img[:, :, 0], cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(lab_img[:, :, 0], cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            gmax = float(np.percentile(gmag, 98.0)) + 1e-5
            sal_flat = np.clip(gmag.reshape(n_pixels) / gmax, 0.0, 1.0)
            weights = (0.22 + 1.45 * sal_flat) * (1.0 + 1.55 * chroma_norm + extreme_lum)

        w_sum = float(np.sum(weights, dtype=np.float64))
        if w_sum <= 1e-9:
            sal_idx = rng.integers(0, n_pixels, size=n_sal)
        else:
            probs = (weights.astype(np.float64)) / w_sum
            sal_idx = rng.choice(n_pixels, size=n_sal, replace=False, p=probs)

        # 3) Color-diversity bin sample: give vivid/rare accent bins (badges, star eyes, ribbons)
        #    enough k-means mass (up to 5x per vivid bin) so small colorful details never vanish!
        l_bin = np.clip((L * (10.0 / 100.0)).astype(np.int32), 0, 9)
        a_bin = np.clip(((flat_lab[:, 1] + 128.0) * (10.0 / 256.0)).astype(np.int32), 0, 9)
        b_bin = np.clip(((flat_lab[:, 2] + 128.0) * (10.0 / 256.0)).astype(np.int32), 0, 9)
        bin_id = l_bin * 100 + a_bin * 10 + b_bin
        _, first_occ = np.unique(bin_id, return_index=True)
        vivid_mask = chroma[first_occ] >= 24.0
        vivid_occ = first_occ[vivid_mask]
        if len(vivid_occ) > 0:
            div_pool = np.concatenate([first_occ, np.repeat(vivid_occ, 4)])
        else:
            div_pool = first_occ
        if len(div_pool) > n_div:
            div_idx = rng.choice(div_pool, size=n_div, replace=False)
        else:
            div_idx = div_pool

        sample_idx = np.concatenate([strat_idx, sal_idx, div_idx])
        samples = np.ascontiguousarray(flat_lab[sample_idx], dtype=np.float32)

    k_actual = min(k_target, len(samples))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 22, 0.45)
    _, _, centers_lab = cv2.kmeans(
        samples,
        k_actual,
        None,
        criteria,
        1,
        cv2.KMEANS_PP_CENTERS,
    )

    # Convert centers to exact drawable uint8 RGB, deduplicate, and re-convert to LAB
    centers_rgb_u8 = lab_centers_to_rgb_u8(centers_lab)
    packed_c = (
        (centers_rgb_u8[:, 0].astype(np.uint32) << 16)
        | (centers_rgb_u8[:, 1].astype(np.uint32) << 8)
        | centers_rgb_u8[:, 2].astype(np.uint32)
    )
    _, uniq_c_idx = np.unique(packed_c, return_index=True)
    uniq_c_idx.sort()
    centers_rgb_u8 = centers_rgb_u8[uniq_c_idx]
    exact_centers_lab = rgb_to_lab_f32(centers_rgb_u8.reshape(1, -1, 3)).reshape(-1, 3)

    # Vectorized nearest-center assignment across all pixels
    labels_flat = _assign_nearest_lab_chunked(flat_lab, exact_centers_lab)

    # Prune any unused center indices so palette_rgb and label_map are tightly packed
    used_labels, remapped = np.unique(labels_flat, return_inverse=True)
    used_rgb = centers_rgb_u8[used_labels]
    palette_rgb = [(int(r), int(g), int(b)) for r, g, b in used_rgb]
    label_map = remapped.reshape(h, w).astype(np.int32)
    quantized_rgb = np.ascontiguousarray(used_rgb[label_map], dtype=np.uint8)

    return quantized_rgb, label_map, palette_rgb


def rgb_to_podiums_hsv_coords(
    rgb: tuple[int, int, int],
    profile: WhiteboardProfile,
) -> tuple[NormalizedPoint, NormalizedPoint]:
    """Map an (R, G, B) 0..255 color to Podiums HSV square and Value bar normalized points."""
    r = max(0, min(255, int(rgb[0]))) / 255.0
    g = max(0, min(255, int(rgb[1]))) / 255.0
    b = max(0, min(255, int(rgb[2]))) / 255.0
    h, s, v = colorsys.rgb_to_hsv(r, g, b)

    u = (1.0 - h) if profile.hsv_hue_reversed else h
    v_sat = 1.0 - s
    u = max(0.0, min(1.0, u))
    v_sat = max(0.0, min(1.0, v_sat))
    vy = max(0.0, min(1.0, 1.0 - v))

    sq = profile.hsv_square
    hsv_pt = NormalizedPoint(
        x=sq.x0 + u * sq.width,
        y=sq.y0 + v_sat * sq.height,
    )
    vb = profile.value_bar
    val_pt = NormalizedPoint(
        x=vb.x0 + 0.5 * vb.width,
        y=vb.y0 + vy * vb.height,
    )
    return hsv_pt, val_pt


def compute_quality_metrics(
    target_rgb: np.ndarray,
    simulated_rgb: np.ndarray,
) -> tuple[float, float, float]:
    """Compute vectorized (ssim_score, psnr_db, mean_delta_e) between two RGB uint8 images."""
    t_u8 = np.ascontiguousarray(target_rgb, dtype=np.uint8)
    s_u8 = np.ascontiguousarray(simulated_rgb, dtype=np.uint8)
    if s_u8.shape[:2] != t_u8.shape[:2]:
        s_u8 = cv2.resize(s_u8, (t_u8.shape[1], t_u8.shape[0]), interpolation=cv2.INTER_AREA)

    t_f = t_u8.astype(np.float32)
    s_f = s_u8.astype(np.float32)

    # 1) PSNR (dB)
    diff = t_f - s_f
    mse = float(np.mean(diff * diff, dtype=np.float64))
    if mse <= 1e-10:
        psnr_db = 99.0
    else:
        psnr_db = float(10.0 * math.log10((255.0 * 255.0) / mse))

    # 2) Gaussian-windowed RGB SSIM (Wang et al. 2004: 11x11 kernel, sigma=1.5)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ksize = (11, 11)
    sigma = 1.5

    mu1 = cv2.GaussianBlur(t_f, ksize, sigma)
    mu2 = cv2.GaussianBlur(s_f, ksize, sigma)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(0.0, cv2.GaussianBlur(t_f * t_f, ksize, sigma) - mu1_sq)
    sigma2_sq = np.maximum(0.0, cv2.GaussianBlur(s_f * s_f, ksize, sigma) - mu2_sq)
    sigma12 = cv2.GaussianBlur(t_f * s_f, ksize, sigma) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-8)

    # Crop border padding matching standard valid-window SSIM
    if ssim_map.shape[0] > 14 and ssim_map.shape[1] > 14:
        ssim_map = ssim_map[5:-5, 5:-5, :]
    ssim_score = float(np.clip(np.mean(ssim_map, dtype=np.float64), 0.0, 1.0))

    # 3) Mean perceptual CIELAB CIE76 Delta-E
    t_lab = rgb_to_lab_f32(t_u8)
    s_lab = rgb_to_lab_f32(s_u8)
    dlab = t_lab - s_lab
    delta_e = np.sqrt(np.sum(dlab * dlab, axis=2, dtype=np.float32))
    mean_delta_e = float(np.mean(delta_e, dtype=np.float64))

    return ssim_score, psnr_db, mean_delta_e
