"""Offline hidden-watermark stripping and reveal diagnostics for UI screenshots.

Uses only NumPy + Pillow (zero heavy dependencies). Designed specifically to preserve
crisp UI text edges while neutralizing four common hidden-watermark families:
  1. File metadata / PNG text chunks / EXIF payloads
  2. Ultra-low-opacity tiled dark/light text watermarks (±1..±8 RGB shifts on flat UI surfaces)
  3. Spatial LSB steganography
  4. Frequency-domain (FFT / DCT / DWT) & block-aligned blind watermarks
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

    Using NEAREST subsampling avoids blending crisp text/panel edges into the background estimate,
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


def _edge_gradient_map(arr: np.ndarray) -> np.ndarray:
    """Fast max-channel 1px finite-difference gradient to protect crisp UI text edges."""
    grad = np.zeros(arr.shape[:2], dtype=np.int16)
    dx = np.max(np.abs(arr[:, 1:, :] - arr[:, :-1, :]), axis=2)
    dy = np.max(np.abs(arr[1:, :, :] - arr[:-1, :, :]), axis=2)
    grad[:, 1:] = np.maximum(grad[:, 1:], dx)
    grad[:, :-1] = np.maximum(grad[:, :-1], dx)
    grad[1:, :] = np.maximum(grad[1:, :], dy)
    grad[:-1, :] = np.maximum(grad[:-1, :], dy)
    return grad


def _flatten_low_opacity_and_lsb(
    image: Image.Image,
    delta: int,
    edge_thresh: int,
    lsb_bits: int,
    rng: np.random.Generator,
    median_size: int = 5,
) -> tuple[Image.Image, float]:
    """Snap low-delta flat-surface perturbations to local background and scramble LSBs elsewhere."""
    arr = np.asarray(image.convert("RGB"), dtype=np.int16)
    bg = _estimate_local_background(image, median_size=median_size)
    diff = np.max(np.abs(arr - bg), axis=2)
    grad = _edge_gradient_map(arr)

    # Pixels within ±5 of local background are visually indistinguishable from flat surface
    # even adjacent to crisp text; only guard larger deltas (>5) with the edge gradient map.
    flat_mask = (diff <= min(delta, 5)) | ((diff <= delta) & (grad < edge_thresh))
    flat_ratio = float(np.mean(flat_mask))

    out = arr.copy()
    # Clean flat surfaces completely (kills ±1..±delta invisible text + zeros their LSB)
    bg_clean = bg & (~1)
    out[flat_mask] = bg_clean[flat_mask]

    # Scramble lowest `lsb_bits` on non-flat areas (images/icons/text) to break LSB stego
    if lsb_bits > 0:
        non_flat = ~flat_mask
        n_non = int(np.sum(non_flat))
        if n_non > 0:
            mask_val = ~((1 << lsb_bits) - 1)
            noise = rng.integers(0, 1 << lsb_bits, size=(n_non, 3), dtype=np.int16)
            out[non_flat] = (out[non_flat] & mask_val) | noise

    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB"), round(flat_ratio, 4)


def _apply_micro_wave_warp(image: Image.Image, amp_px: float, rng: np.random.Generator) -> Image.Image:
    """Apply an imperceptible smooth low-frequency geometric warp (±amp_px) to break FFT/DCT sync."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    if w < 32 or h < 32:
        return image.convert("RGB")

    ys = np.arange(h, dtype=np.float32)[:, None]
    xs = np.arange(w, dtype=np.float32)[None, :]

    px = float(rng.uniform(260.0, 420.0))
    py = float(rng.uniform(260.0, 420.0))
    p1, p2, p3, p4 = rng.uniform(0.0, 2.0 * np.pi, size=4)

    dx = amp_px * (0.75 * np.sin(2.0 * np.pi * ys / py + p1) + 0.25 * np.cos(2.0 * np.pi * xs / px + p2))
    dy = amp_px * (0.75 * np.sin(2.0 * np.pi * xs / px + p3) + 0.25 * np.cos(2.0 * np.pi * ys / py + p4))

    src_x = np.clip(xs + dx, 0.0, float(w - 1))
    src_y = np.clip(ys + dy, 0.0, float(h - 1))

    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = (src_x - x0)[..., None]
    wy = (src_y - y0)[..., None]

    top = arr[y0, x0] * (1.0 - wx) + arr[y0, x1] * wx
    bot = arr[y1, x0] * (1.0 - wx) + arr[y1, x1] * wx
    warped = top * (1.0 - wy) + bot * wy
    return Image.fromarray(np.clip(np.rint(warped), 0, 255).astype(np.uint8), mode="RGB")


def _jpeg_chroma_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    """Re-encode through 4:2:0 JPEG to attenuate hidden high-frequency & chroma-channel energy."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
    buf.seek(0)
    with Image.open(buf) as im:
        im.load()
        return im.convert("RGB").copy()


def _desync_crop_and_scale(
    image: Image.Image,
    crop_range: tuple[int, int],
    scale_range: tuple[float, float],
    rng: np.random.Generator,
) -> Image.Image:
    """Apply subtle asymmetric border crop + non-integer anisotropic resize to break 8x8/FFT sync."""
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
    if abs(sx - sy) < 0.004:
        sy = max(scale_range[0], min(scale_range[1], sx - 0.005 if sx > (scale_range[0] + 0.006) else sx + 0.005))
    nw = max(32, int(round(cw * sx)))
    nh = max(32, int(round(ch * sy)))
    return image.resize((nw, nh), Image.Resampling.LANCZOS)


def strip_watermark(
    image: Image.Image,
    level: str = "medium",
    seed: int | None = None,
) -> tuple[Image.Image, WatermarkStats]:
    """Strip hidden/blind watermarks while preserving UI text legibility.

    Levels:
      - "none":   no-op (returns clean RGB copy with metadata stripped)
      - "light":  metadata strip + flat-surface low-opacity snapping (±6) + LSB scramble
      - "medium": light + subtle crop/anisotropic scale + 4:2:0 JPEG (q=88) chroma attenuation
      - "strong": medium + smooth micro-wave warp (±1.3px) + JPEG (q=82) + stronger flat pass (±10)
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
        out, flat_ratio = _flatten_low_opacity_and_lsb(clean_rgb, delta=6, edge_thresh=18, lsb_bits=1, rng=rng)
    elif lvl == "medium":
        out, flat_ratio = _flatten_low_opacity_and_lsb(clean_rgb, delta=8, edge_thresh=20, lsb_bits=2, rng=rng)
        out = _desync_crop_and_scale(out, crop_range=(2, 6), scale_range=(0.976, 0.992), rng=rng)
        out = _jpeg_chroma_roundtrip(out, quality=88)
        # Re-snap JPEG 4:2:0 flat chroma blocks with a wider median window so reveal stays clean
        out, _ = _flatten_low_opacity_and_lsb(out, delta=6, edge_thresh=16, lsb_bits=1, rng=rng, median_size=7)
    else:  # strong
        out, flat_ratio = _flatten_low_opacity_and_lsb(clean_rgb, delta=11, edge_thresh=22, lsb_bits=2, rng=rng)
        out = _apply_micro_wave_warp(out, amp_px=1.35, rng=rng)
        out = _desync_crop_and_scale(out, crop_range=(4, 8), scale_range=(0.962, 0.986), rng=rng)
        out = _jpeg_chroma_roundtrip(out, quality=82)
        out, _ = _flatten_low_opacity_and_lsb(out, delta=7, edge_thresh=16, lsb_bits=1, rng=rng, median_size=7)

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
    # Hann window suppresses cross-shaped border leakage so embedded marks stand out clearly
    wy = np.hanning(gray.shape[0])[:, None]
    wx = np.hanning(gray.shape[1])[None, :]
    spec = np.fft.fftshift(np.fft.fft2(gray * (wy * wx)))
    mag = np.log1p(np.abs(spec))
    lo, hi = np.percentile(mag, [5.0, 99.6])
    norm = np.clip((mag - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    # Subtle teal-gold heat tint for high visual readability
    r = np.clip(u8.astype(np.float32) * 1.15 - 30.0, 0, 255).astype(np.uint8)
    g = u8
    b = np.clip(255.0 - np.abs(u8.astype(np.float32) - 140.0) * 1.4, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=2), mode="RGB")
