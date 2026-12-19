"""Offline hidden-watermark stripping and reveal diagnostics for UI screenshots.

Uses only NumPy + Pillow (zero heavy dependencies). Tuned via multi-seed Pareto sweeps
to preserve crisp UI text and colored controls while neutralizing 7 hidden/blind watermark families:
  1. File metadata / PNG text chunks / EXIF payloads
  2. Low-opacity tiled dark/light text watermarks (±1..±8 RGB shifts)
  3. High-amplitude blue/chroma-channel stealth watermarks (via asymmetric YCbCr snapping)
  4. Spatial LSB steganography
  5. 2D FFT frequency-domain peak watermarks
  6. 8x8 DCT mid-frequency pair & DWT-DCT-SVD QIM blind watermarks (resisting resync search)
  7. 2D spread-spectrum PN blind watermarks
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image, ImageFilter

WatermarkLevel = Literal["none", "light", "medium", "strong"]
RevealMode = Literal["contrast", "bitplane", "fft"]

VALID_WATERMARK_LEVELS: tuple[str, ...] = ("none", "light", "medium", "strong")
VALID_REVEAL_MODES: tuple[str, ...] = ("contrast", "bitplane", "fft")


@dataclass(frozen=True)
class WatermarkStats:
    level: str
    elapsed_ms: float
    orig_size: tuple[int, int]
    out_size: tuple[int, int]
    flat_ratio: float


def _estimate_local_background(image: Image.Image, downscale: int = 4, median_size: int = 5) -> np.ndarray:
    """Estimate clean local surface colors via nearest-subsampled median filter (~20px window).

    NEAREST subsampling avoids blending crisp text/panel edges into the background estimate,
    while the median filter recovers the exact underlying UI background color across tiled watermarks.
    """
    rgb = image.convert("RGB")
    w, h = rgb.size
    ds = max(1, downscale)
    sw = max(8, w // ds)
    sh = max(8, h // ds)
    small = rgb.resize((sw, sh), Image.Resampling.NEAREST)
    k = median_size if median_size % 2 == 1 else median_size + 1
    k = max(3, min(k, sw if sw % 2 == 1 else sw - 1, sh if sh % 2 == 1 else sh - 1))
    if k >= 3:
        small = small.filter(ImageFilter.MedianFilter(size=k))
    up = small.resize((w, h), Image.Resampling.NEAREST)
    return np.asarray(up, dtype=np.int16)


def _luma_gradient_map(y_plane: np.ndarray) -> np.ndarray:
    """Fast 1px luminance finite-difference gradient to protect crisp UI text anti-aliasing."""
    grad = np.zeros_like(y_plane)
    dx = np.abs(y_plane[:, 1:] - y_plane[:, :-1])
    dy = np.abs(y_plane[1:, :] - y_plane[:-1, :])
    grad[:, 1:] = np.maximum(grad[:, 1:], dx)
    grad[:, :-1] = np.maximum(grad[:, :-1], dx)
    grad[1:, :] = np.maximum(grad[1:, :], dy)
    grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    return grad


def _flatten_ycbcr_and_lsb(
    image: Image.Image,
    y_hard: float,
    y_delta: float,
    c_delta: float,
    edge_thresh: float,
    lsb_bits: int,
    rng: np.random.Generator,
    median_size: int = 5,
) -> tuple[Image.Image, float]:
    """Asymmetric YCbCr flat-surface snapping + non-flat LSB scrambling.

    Strict luminance threshold (`y_hard`/`y_delta`) protects sharp dark/gray text and 1px UI dividers,
    while wider chroma tolerance (`c_delta`) eliminates high-amplitude blue/yellow stealth text
    (e.g. -16..-24 B-channel shifts) that humans barely perceive on flat surfaces.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    bg = _estimate_local_background(image, downscale=4, median_size=median_size).astype(np.float32)

    dr = arr[:, :, 0] - bg[:, :, 0]
    dg = arr[:, :, 1] - bg[:, :, 1]
    db = arr[:, :, 2] - bg[:, :, 2]

    dy = np.abs(0.299 * dr + 0.587 * dg + 0.114 * db)
    dcb = np.abs(-0.168736 * dr - 0.331264 * dg + 0.5 * db)
    dcr = np.abs(0.5 * dr - 0.418688 * dg - 0.081312 * db)
    dc = np.maximum(dcb, dcr)

    y_plane = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    grad = _luma_gradient_map(y_plane)

    flat_mask = (dc <= c_delta) & ((dy <= y_hard) | ((dy <= y_delta) & (grad < edge_thresh)))
    flat_ratio = float(np.mean(flat_mask))

    out = np.rint(arr).astype(np.int16)
    bg_clean = np.rint(bg).astype(np.int16) & (~1)
    out[flat_mask] = bg_clean[flat_mask]

    if lsb_bits > 0:
        non_flat = ~flat_mask
        n_non = int(np.sum(non_flat))
        if n_non > 0:
            mask_val = ~((1 << lsb_bits) - 1)
            noise = rng.integers(0, 1 << lsb_bits, size=(n_non, 3), dtype=np.int16)
            out[non_flat] = (out[non_flat] & mask_val) | noise

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB"), round(flat_ratio, 4)


def _apply_dual_scale_illumination_drift(
    image: Image.Image,
    amp: float,
    rng: np.random.Generator,
) -> Image.Image:
    """Apply an imperceptible dual-scale smooth luminance field (macro + meso waves).

    Zero edge blur to UI text, while wrapping DWT-DCT-SVD QIM singular values (`S[0] % d`)
    continuously across full quantization periods even inside narrow 220px UI sidebars,
    preventing forensic resynchronization recovery.
    """
    if amp <= 0.0:
        return image.convert("RGB")
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if w < 32 or h < 32:
        return image.convert("RGB")

    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]
    p = rng.uniform(0.0, 2.0 * np.pi, size=4)

    w1 = float(rng.uniform(620.0, 960.0))
    h1 = float(rng.uniform(520.0, 860.0))
    w2 = float(rng.uniform(180.0, 260.0))
    h2 = float(rng.uniform(180.0, 260.0))

    macro = np.sin(2.0 * np.pi * xs / w1 + p[0]) * np.cos(2.0 * np.pi * ys / h1 + p[1])
    meso = (
        np.sin(2.0 * np.pi * (xs / w2 + ys / h2) + p[2])
        + 0.5 * np.cos(2.0 * np.pi * (xs / w2 - ys / h2) + p[3])
    ) / 1.5
    # Taper near pure black (0) / pure white (255) so clean white pages stay spotless while
    # dark/mid-tone UI surfaces and text blocks get full QIM singular-value phase randomization.
    y_ch = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    taper = np.clip(np.minimum(y_ch / 18.0, (255.0 - y_ch) / 14.0), 0.0, 1.0)
    field = amp * (0.45 * macro + 0.45 * meso) * taper
    out = np.clip(np.rint(arr + field[..., None]), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def _desync_crop_and_scale(
    image: Image.Image,
    crop_range: tuple[int, int],
    scale_range: tuple[float, float],
    rng: np.random.Generator,
) -> Image.Image:
    """Single-pass Lanczos asymmetric border crop + anisotropic resize to break 8x8/FFT/PN sync."""
    w, h = image.size
    lo, hi = crop_range
    if w > hi * 4 + 64 and h > hi * 4 + 64:
        cl = int(rng.integers(lo, hi + 1))
        ct = int(rng.integers(lo, hi + 1))
        cr = int(rng.integers(lo, hi + 1))
        cb = int(rng.integers(lo, hi + 1))
        image = image.crop((cl, ct, w - cr, h - cb))

    cw, ch = image.size
    sx = float(rng.uniform(*scale_range))
    sy = float(rng.uniform(*scale_range))
    if abs(sx - sy) < 0.005:
        sy = max(scale_range[0], min(scale_range[1], sx - 0.006 if sx > scale_range[0] + 0.007 else sx + 0.006))
    nw = max(32, int(round(cw * sx)))
    nh = max(32, int(round(ch * sy)))
    return image.resize((nw, nh), Image.Resampling.LANCZOS)


def _combined_crop_scale_warp(
    image: Image.Image,
    crop_range: tuple[int, int],
    scale_range: tuple[float, float],
    warp_amp: float,
    rng: np.random.Generator,
    unsharp: bool = True,
) -> Image.Image:
    """Single-pass combined crop + anisotropic scale + smooth micro-wave warp (+ optional text edge restore).

    Fusing warp and resize into one interpolation pass prevents double-resampling text softness.
    """
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if w < 32 or h < 32:
        return image.convert("RGB")

    lo, hi = crop_range
    if w > hi * 4 + 64 and h > hi * 4 + 64:
        cl = int(rng.integers(lo, hi + 1))
        ct = int(rng.integers(lo, hi + 1))
        cr = int(rng.integers(lo, hi + 1))
        cb = int(rng.integers(lo, hi + 1))
    else:
        cl = ct = cr = cb = 0

    cw, ch = w - cl - cr, h - ct - cb
    sx = float(rng.uniform(*scale_range))
    sy = float(rng.uniform(*scale_range))
    if abs(sx - sy) < 0.006:
        sy = max(scale_range[0], min(scale_range[1], sx - 0.007 if sx > scale_range[0] + 0.008 else sx + 0.007))
    nw = max(32, int(round(cw * sx)))
    nh = max(32, int(round(ch * sy)))

    ys = np.linspace(ct, ct + ch - 1, nh, dtype=np.float32)[:, None]
    xs = np.linspace(cl, cl + cw - 1, nw, dtype=np.float32)[None, :]

    if warp_amp > 0.0:
        px = float(rng.uniform(220.0, 340.0))
        py = float(rng.uniform(220.0, 340.0))
        p1, p2, p3, p4 = rng.uniform(0.0, 2.0 * np.pi, size=4)
        dx = warp_amp * (0.75 * np.sin(2.0 * np.pi * ys / py + p1) + 0.25 * np.cos(2.0 * np.pi * xs / px + p2))
        dy = warp_amp * (0.75 * np.sin(2.0 * np.pi * xs / px + p3) + 0.25 * np.cos(2.0 * np.pi * ys / py + p4))
        xs = np.clip(xs + dx, 0.0, float(w - 1))
        ys = np.clip(ys + dy, 0.0, float(h - 1))

    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (xs - x0)[..., None]
    wy = (ys - y0)[..., None]

    top = arr[y0, x0] * (1.0 - wx) + arr[y0, x1] * wx
    bot = arr[y1, x0] * (1.0 - wx) + arr[y1, x1] * wx
    res = Image.fromarray(np.clip(np.rint(top * (1.0 - wy) + bot * wy), 0, 255).astype(np.uint8), mode="RGB")
    if unsharp:
        res = res.filter(ImageFilter.UnsharpMask(radius=0.8, percent=70, threshold=8))
    return res


def _jpeg_chroma_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    """Re-encode through 4:2:0 JPEG to attenuate hidden high-frequency & chroma-channel energy."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        return im.convert("RGB").copy()


def strip_watermark(
    image: Image.Image,
    level: str = "medium",
    seed: int | None = None,
) -> tuple[Image.Image, WatermarkStats]:
    """Strip hidden/blind watermarks while preserving UI text legibility and colored controls.

    Levels (Pareto-tuned across 7 watermark families):
      - "none":   no-op (returns clean RGB copy with metadata stripped)
      - "light":  metadata strip + asymmetric YCbCr snapping (y=5/6, c=14) + 1-bit LSB scramble
      - "medium": YCbCr (y=6/8, c=18) + dual-scale illumination drift (±5.5) + Lanczos crop/scale
                  + 4:2:0 JPEG (q=88) + YCbCr chroma tail cleanup
      - "strong": YCbCr (y=7/9, c=22) + dual-scale illumination drift (±9.0) + single-pass combined
                  crop/scale/micro-wave warp (±1.8px) with UnsharpMask edge restore + 4:2:0 JPEG (q=84)
                  + YCbCr tail cleanup
    """
    lvl = level.lower().strip()
    if lvl not in VALID_WATERMARK_LEVELS:
        raise ValueError(f"Unsupported watermark strip level: {level!r}. Expected one of {VALID_WATERMARK_LEVELS}.")

    t0 = time.perf_counter()
    clean_rgb = Image.fromarray(np.asarray(image.convert("RGB"), dtype=np.uint8), mode="RGB")
    orig_size = clean_rgb.size
    if lvl == "none":
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return clean_rgb, WatermarkStats(lvl, ms, orig_size, clean_rgb.size, 0.0)

    rng = np.random.default_rng(seed)

    if lvl == "light":
        out, flat_ratio = _flatten_ycbcr_and_lsb(
            clean_rgb, y_hard=5.0, y_delta=6.0, c_delta=14.0, edge_thresh=18.0, lsb_bits=1, rng=rng
        )
    elif lvl == "medium":
        out, flat_ratio = _flatten_ycbcr_and_lsb(
            clean_rgb, y_hard=6.0, y_delta=8.0, c_delta=18.0, edge_thresh=20.0, lsb_bits=2, rng=rng
        )
        out = _apply_dual_scale_illumination_drift(out, amp=5.5, rng=rng)
        out = _desync_crop_and_scale(out, crop_range=(2, 6), scale_range=(0.974, 0.992), rng=rng)
        out = _jpeg_chroma_roundtrip(out, quality=88)
        out, _ = _flatten_ycbcr_and_lsb(
            out, y_hard=5.0, y_delta=6.0, c_delta=14.0, edge_thresh=16.0, lsb_bits=1, rng=rng, median_size=7
        )
    else:  # strong
        out, flat_ratio = _flatten_ycbcr_and_lsb(
            clean_rgb, y_hard=7.0, y_delta=9.0, c_delta=22.0, edge_thresh=20.0, lsb_bits=2, rng=rng
        )
        out = _apply_dual_scale_illumination_drift(out, amp=9.0, rng=rng)
        out = _combined_crop_scale_warp(
            out, crop_range=(4, 8), scale_range=(0.950, 0.982), warp_amp=1.8, rng=rng, unsharp=True
        )
        out = _jpeg_chroma_roundtrip(out, quality=84)
        out, _ = _flatten_ycbcr_and_lsb(
            out, y_hard=6.0, y_delta=7.0, c_delta=16.0, edge_thresh=16.0, lsb_bits=1, rng=rng, median_size=7
        )

    # Rebuild from raw array to guarantee zero residual file metadata
    final = Image.fromarray(np.asarray(out, dtype=np.uint8), mode="RGB")
    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return final, WatermarkStats(lvl, ms, orig_size, final.size, flat_ratio)


def reveal_watermark(image: Image.Image, mode: str = "contrast", gain: float = 24.0) -> Image.Image:
    """Generate a diagnostic visualization exposing invisible watermarks.

    Modes:
      - "contrast": amplifies tiny deviations from local background (±1..±6 RGB -> high-contrast)
      - "bitplane": amplifies lowest 2 bits (`(px & 3) * 85`) to reveal LSB steganography
      - "fft":      centered 2D FFT log-magnitude spectrum to expose frequency-domain blind marks
    """
    m = mode.lower().strip()
    if m not in VALID_REVEAL_MODES:
        raise ValueError(f"Unsupported reveal mode: {mode!r}. Expected one of {VALID_REVEAL_MODES}.")

    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.int16)

    if m == "contrast":
        bg = _estimate_local_background(rgb)
        res = (arr - bg).astype(np.float32) * float(gain) + 128.0
        vis = np.clip(res, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(vis, mode="RGB")

    if m == "bitplane":
        vis = ((arr & 0x03) * 85).astype(np.uint8)
        return Image.fromarray(vis, mode="RGB")

    # 2D FFT log-magnitude spectrum (capped at 1024px side for crisp & fast rendering)
    w, h = rgb.size
    max_side = 1024
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb = rgb.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BILINEAR)
    gray = np.asarray(rgb.convert("L"), dtype=np.float32)
    gray -= np.mean(gray)
    wy = np.hanning(gray.shape[0])[:, None]
    wx = np.hanning(gray.shape[1])[None, :]
    spec = np.fft.fftshift(np.fft.fft2(gray * (wy * wx)))
    mag = np.log1p(np.abs(spec))
    lo, hi = np.percentile(mag, [5.0, 99.6])
    norm = np.clip((mag - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    r = np.clip(u8.astype(np.float32) * 1.15 - 30.0, 0, 255).astype(np.uint8)
    g = u8
    b = np.clip(255.0 - np.abs(u8.astype(np.float32) - 140.0) * 1.4, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=2), mode="RGB")
