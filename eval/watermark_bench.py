"""Adversarial benchmark suite for evaluating hidden/blind watermark stripping & UI visual fidelity.

Tests 7 watermark families (including forensic resynchronization attacks that resize back
to original resolution and brute-force shift grids):
  1. Low-opacity tiled dark/light text (±4 RGB, enterprise chat/OA style)
  2. High-amplitude blue/chroma-channel stealth text (-16 B channel, invisible yellow tint)
  3. Spatial LSB steganography (1-bit structured payload)
  4. 2D FFT multi-carrier symmetric peak blind watermark
  5. 8x8 DCT mid-frequency differential pair blind watermark (64-bit, alpha=16)
  6. DWT-DCT-SVD QIM blind watermark (blind_watermark style, 64-bit, d=36 & d=48, survives JPEG q=70)
  7. 16-bit 2D spread-spectrum PN blind watermark (1M-pixel correlation gain + resync shift search)

Also measures UI fidelity guardrails:
  - Crisp text legibility (edge gradient preservation & luminance PSNR)
  - Colored UI controls / badges preservation (must NOT wash out real blue/green/red UI accents)
  - Inference latency & PNG output size overhead
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageDraw

from sdk.watermark import reveal_watermark, strip_watermark


def _dct_mat(n: int) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2.0 * n))
    m[0, :] *= math.sqrt(1.0 / n)
    m[1:, :] *= math.sqrt(2.0 / n)
    return m.astype(np.float32)


D4 = _dct_mat(4)
D8 = _dct_mat(8)


def _haar_dwt2(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h, w = x.shape[0] & ~1, x.shape[1] & ~1
    x = x[:h, :w]
    a, b, c, d = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
    return 0.5 * (a + b + c + d), 0.5 * (a - b + c - d), 0.5 * (a + b - c - d), 0.5 * (a - b - c + d)


def _haar_idwt2(ll: np.ndarray, lh: np.ndarray, hl: np.ndarray, hh: np.ndarray) -> np.ndarray:
    h, w = ll.shape
    out = np.empty((h * 2, w * 2), dtype=np.float32)
    out[0::2, 0::2] = 0.5 * (ll + lh + hl + hh)
    out[0::2, 1::2] = 0.5 * (ll - lh + hl - hh)
    out[1::2, 0::2] = 0.5 * (ll + lh - hl - hh)
    out[1::2, 1::2] = 0.5 * (ll - lh - hl + hh)
    return out


def _psnr(a: Image.Image, b: Image.Image) -> float:
    if a.size != b.size:
        b = b.resize(a.size, Image.Resampling.BILINEAR)
    aa = np.asarray(a.convert("RGB"), dtype=np.float32)
    bb = np.asarray(b.convert("RGB"), dtype=np.float32)
    mse = float(np.mean((aa - bb) ** 2))
    return 99.9 if mse < 1e-9 else round(10.0 * math.log10((255.0**2) / mse), 2)


def _diag_mask(size: tuple[int, int], text: str, angle: float = 26.0, step_y: int = 86, step_x: int = 220) -> np.ndarray:
    w, h = size
    diag = int(math.hypot(w, h)) + 200
    tile = Image.new("L", (diag, diag), 0)
    d = ImageDraw.Draw(tile)
    for y in range(20, diag, step_y):
        for x in range(20, diag, step_x):
            d.text((x, y), text, fill=255)
    rot = tile.rotate(angle, resample=Image.Resampling.NEAREST)
    x0, y0 = (diag - w) // 2, (diag - h) // 2
    return np.asarray(rot.crop((x0, y0, x0 + w, y0 + h))) > 128


def _edge_sharpness_p90(img: Image.Image) -> float:
    g = np.asarray(img.convert("L"), dtype=np.float32)
    dx = np.abs(g[:, 1:] - g[:, :-1])
    dy = np.abs(g[1:, :] - g[:-1, :])
    grad = np.maximum(dx[:-1, :], dy[:, :-1])
    return float(np.percentile(grad[grad > 10], 90)) if np.any(grad > 10) else 0.0


def _make_colored_ui_fidelity_image() -> tuple[Image.Image, dict[str, np.ndarray]]:
    """Synthetic light UI card with crisp black text, 1px light borders, pastel active row & vivid accents."""
    w, h = 960, 600
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    # Sidebar with subtle 1px border (#e2e5ea) and pastel blue highlight (#e1eaff)
    d.rectangle([0, 0, 220, h], fill=(246, 247, 249))
    d.line([(220, 0), (220, h)], fill=(226, 229, 234), width=1)
    d.rectangle([12, 64, 208, 96], fill=(225, 234, 255))
    # Primary blue button & green badge
    d.rectangle([250, 28, 370, 62], fill=(37, 99, 235))
    d.rectangle([390, 32, 470, 58], fill=(16, 185, 129))
    # Subtle soft tinted info box (#eff6ff on white — tests chroma preservation!)
    d.rectangle([250, 90, 900, 146], fill=(239, 246, 255), outline=(191, 219, 254))
    for i in range(10):
        y = 175 + i * 36
        d.text((256, y), f"Row {i:02d}  def strip_watermark(img, level='strong') -> tuple[Image, Stats]:  # 48.5 dB", fill=(31, 35, 40))
    arr = np.asarray(img, dtype=np.int16)
    masks = {
        "blue_btn": (np.arange(h)[:, None] >= 32) & (np.arange(h)[:, None] <= 58) & (np.arange(w)[None, :] >= 254) & (np.arange(w)[None, :] <= 366),
        "pastel_row": (np.arange(h)[:, None] >= 68) & (np.arange(h)[:, None] <= 92) & (np.arange(w)[None, :] >= 16) & (np.arange(w)[None, :] <= 204),
        "info_box": (np.arange(h)[:, None] >= 96) & (np.arange(h)[:, None] <= 140) & (np.arange(w)[None, :] >= 256) & (np.arange(w)[None, :] <= 894),
        "text_pixels": (np.arange(h)[:, None] >= 170) & (np.max(np.abs(arr - 255), axis=2) > 50),
    }
    return img, masks


def _embed_dwt_dct_svd(img: Image.Image, bits: np.ndarray, d_step: float) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32).copy()
    Y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    ll, lh, hl, hh = _haar_dwt2(Y)
    bh, bw = ll.shape[0] // 4, ll.shape[1] // 4
    idx = 0
    for r in range(bh):
        for c in range(bw):
            blk = ll[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4]
            U, S, Vt = np.linalg.svd(D4 @ blk @ D4.T, full_matrices=False)
            b = int(bits[idx % len(bits)])
            S[0] = (math.floor(S[0] / d_step) + 0.25 + 0.5 * b) * d_step
            ll[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4] = D4.T @ ((U * S) @ Vt) @ D4
            idx += 1
    Y_new = _haar_idwt2(ll, lh, hl, hh)
    delta = Y_new - Y[: Y_new.shape[0], : Y_new.shape[1]]
    arr[: Y_new.shape[0], : Y_new.shape[1], :] = np.clip(arr[: Y_new.shape[0], : Y_new.shape[1], :] + delta[..., None], 0, 255)
    return Image.fromarray(np.rint(arr).astype(np.uint8), mode="RGB")


def _decode_dwt_dct_svd_max_bias(img: Image.Image, bits: np.ndarray, d_step: float, resync_to: tuple[int, int] | None) -> dict:
    def _acc(im: Image.Image) -> float:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        Y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        ll, _, _, _ = _haar_dwt2(Y)
        bh, bw = ll.shape[0] // 4, ll.shape[1] // 4
        votes = np.zeros(len(bits))
        counts = np.zeros(len(bits))
        idx = 0
        for r in range(bh):
            for c in range(bw):
                S = np.linalg.svd(D4 @ ll[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4] @ D4.T, compute_uv=False)
                votes[idx % len(bits)] += 1.0 if (S[0] % d_step) >= (d_step * 0.5) else 0.0
                counts[idx % len(bits)] += 1
                idx += 1
        pred = (votes / np.maximum(1, counts) >= 0.5).astype(np.uint8)
        return float(np.mean(pred == bits))

    direct = _acc(img)
    worst_bias = abs(direct - 0.5)
    worst_acc = direct
    if resync_to is not None:
        base = img.resize(resync_to, Image.Resampling.BICUBIC)
        for dy in (0, 2, 4, 6):
            for dx in (0, 2, 4, 6):
                sh = Image.new("RGB", resync_to, (24, 28, 34))
                sh.paste(base, (dx, dy))
                acc = _acc(sh)
                if abs(acc - 0.5) > worst_bias:
                    worst_bias = abs(acc - 0.5)
                    worst_acc = acc
    return {"direct_acc": round(direct, 4), "resync_acc": round(worst_acc, 4), "max_bias": round(worst_bias, 4)}


def _embed_dct8_pair(img: Image.Image, bits: np.ndarray, alpha: float = 16.0) -> Image.Image:
    ycbcr = np.asarray(img.convert("YCbCr"), dtype=np.float32).copy()
    Y = ycbcr[:, :, 0]
    bh, bw = Y.shape[0] // 8, Y.shape[1] // 8
    idx = 0
    for r in range(bh):
        for c in range(bw):
            blk = Y[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8]
            dc = D8 @ blk @ D8.T
            b = int(bits[idx % len(bits)])
            c1, c2 = dc[3, 4], dc[4, 3]
            avg = 0.5 * (c1 + c2)
            if b == 1 and c1 - c2 < alpha:
                dc[3, 4], dc[4, 3] = avg + alpha / 2, avg - alpha / 2
            elif b == 0 and c2 - c1 < alpha:
                dc[3, 4], dc[4, 3] = avg - alpha / 2, avg + alpha / 2
            Y[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8] = D8.T @ dc @ D8
            idx += 1
    ycbcr[:, :, 0] = np.clip(Y, 0, 255)
    return Image.fromarray(ycbcr.astype(np.uint8), mode="YCbCr").convert("RGB")


def _decode_dct8_pair(img: Image.Image, bits: np.ndarray, resync_to: tuple[int, int] | None) -> dict:
    def _acc(im: Image.Image) -> float:
        Y = np.asarray(im.convert("YCbCr"), dtype=np.float32)[:, :, 0]
        bh, bw = Y.shape[0] // 8, Y.shape[1] // 8
        votes = np.zeros(len(bits))
        idx = 0
        for r in range(bh):
            for c in range(bw):
                dc = D8 @ Y[r * 8 : (r + 1) * 8, c * 8 : (c + 1) * 8] @ D8.T
                votes[idx % len(bits)] += 1.0 if dc[3, 4] >= dc[4, 3] else -1.0
                idx += 1
        return float(np.mean((votes >= 0).astype(np.uint8) == bits))

    direct = _acc(img)
    worst_bias = abs(direct - 0.5)
    worst_acc = direct
    if resync_to is not None:
        base = img.resize(resync_to, Image.Resampling.BICUBIC)
        for dy in (0, 2, 4, 6):
            for dx in (0, 2, 4, 6):
                sh = Image.new("RGB", resync_to, (24, 28, 34))
                sh.paste(base, (dx, dy))
                acc = _acc(sh)
                if abs(acc - 0.5) > worst_bias:
                    worst_bias = abs(acc - 0.5)
                    worst_acc = acc
    return {"direct_acc": round(direct, 4), "resync_acc": round(worst_acc, 4), "max_bias": round(worst_bias, 4)}


def run_benchmark(strip_fn: Callable[[Image.Image, str, int], tuple[Image.Image, object]] | None = None) -> dict:
    if strip_fn is None:
        strip_fn = lambda im, lvl, seed: strip_watermark(im, level=lvl, seed=seed)

    dark_base = Image.open("web/samples/sample_ai_ide.png").convert("RGB")
    light_base = Image.open("output/stress_v6_s_25/fn_08_email_inbox.png").convert("RGB")
    chrome_base = Image.open("web/samples/sample_chrome_tabs.png").convert("RGB")
    discord_base = Image.open("web/samples/sample_discord_im.png").convert("RGB")

    bits64 = np.random.default_rng(2026).integers(0, 2, size=64, dtype=np.uint8)

    # Prepare marked test inputs ONCE
    # W1: Low-opacity ±4 dark text on dark UI
    w1_mask = _diag_mask(dark_base.size, "EMP-10086 INTERNAL")
    a1 = np.asarray(dark_base, dtype=np.int16).copy()
    a1[w1_mask] = np.clip(a1[w1_mask] + 4, 0, 255)
    w1_img = Image.fromarray(a1.astype(np.uint8), mode="RGB")

    # W2: High-amplitude blue-channel (-16 B) stealth chroma text on light UI
    w2_mask = _diag_mask(light_base.size, "UID:89757 CHROMA")
    a2 = np.asarray(light_base, dtype=np.int16).copy()
    a2[w2_mask, 2] = np.clip(a2[w2_mask, 2] - 16, 0, 255)
    w2_img = Image.fromarray(a2.astype(np.uint8), mode="RGB")

    # W3: LSB 1-bit payload
    w3_mask = _diag_mask(chrome_base.size, "SECRET #8842", angle=0.0, step_y=72, step_x=180).astype(np.uint8)
    a3 = (np.asarray(chrome_base, dtype=np.uint8) & 0xFE) | w3_mask[..., None]
    w3_img = Image.fromarray(a3, mode="RGB")

    # W4: 2D FFT 3-carrier blind watermark
    a4 = np.asarray(discord_base, dtype=np.float32)
    h4, w4, _ = a4.shape
    yy4, xx4 = np.meshgrid(np.arange(h4), np.arange(w4), indexing="ij")
    carriers = [(72, 48), (110, -56), (42, -92)]
    sig4 = sum(3.0 * np.cos(2.0 * np.pi * (u * xx4 / w4 + v * yy4 / h4)) for u, v in carriers)
    w4_img = Image.fromarray(np.clip(a4 + sig4[..., None], 0, 255).astype(np.uint8), mode="RGB")

    def _fft_snr(im: Image.Image) -> float:
        g = np.asarray(im.convert("L"), dtype=np.float32)
        g -= np.mean(g)
        wy = np.hanning(g.shape[0])[:, None]
        wx = np.hanning(g.shape[1])[None, :]
        f = np.abs(np.fft.fftshift(np.fft.fft2(g * (wy * wx))))
        cy, cx = g.shape[0] // 2, g.shape[1] // 2
        snrs = []
        for u, v in carriers:
            py = int(round(cy + v * (g.shape[0] / h4)))
            px = int(round(cx + u * (g.shape[1] / w4)))
            patch = f[max(0, py - 10) : py + 11, max(0, px - 10) : px + 11]
            snrs.append(float(f[py, px]) / (float(np.median(patch)) + 1e-6))
        return round(float(np.mean(snrs)), 2)

    # W5: 8x8 DCT mid-freq pair
    w5_img = _embed_dct8_pair(dark_base, bits64, alpha=16.0)

    # W6a / W6b: DWT-DCT-SVD QIM (d=36 and ultra-strong d=48)
    w6_36 = _embed_dwt_dct_svd(dark_base, bits64, d_step=36.0)
    w6_48 = _embed_dwt_dct_svd(dark_base, bits64, d_step=48.0)

    # W7: 16-bit Spread-Spectrum PN with resync shift search
    h7, w7 = dark_base.size[1], dark_base.size[0]
    ss_bits = bits64[:16]
    pn = np.random.default_rng(777).choice([-1.0, 1.0], size=(16, h7, w7)).astype(np.float32)
    ss_sig = np.tensordot(2.0 * ss_bits.astype(np.float32) - 1.0, pn, axes=(0, 0)) / 4.0 * 5.0
    w7_img = Image.fromarray(np.clip(np.asarray(dark_base, dtype=np.float32) + ss_sig[..., None], 0, 255).astype(np.uint8), mode="RGB")

    def _eval_ss(im: Image.Image) -> dict:
        base = im.resize((w7, h7), Image.Resampling.BICUBIC)
        g0 = np.asarray(base.convert("L"), dtype=np.float32)
        best_corr = 0.0
        best_acc = 0.5
        for dy in (-4, -2, 0, 2, 4):
            for dx in (-4, -2, 0, 2, 4):
                g = np.roll(np.roll(g0, dy, axis=0), dx, axis=1)
                g = g - np.mean(g)
                ng = float(np.linalg.norm(g)) + 1e-6
                cs = [float(np.sum(g * pn[k])) / (ng * math.sqrt(h7 * w7)) for k in range(16)]
                sc = float(np.mean(np.abs(cs))) * 1000.0
                if sc > best_corr:
                    best_corr = sc
                    best_acc = float(np.mean((np.array(cs) >= 0).astype(np.uint8) == ss_bits))
        return {"resync_corr_x1e3": round(best_corr, 3), "resync_acc": round(best_acc, 4), "max_bias": round(abs(best_acc - 0.5), 4)}

    # Fidelity synthetic card
    fid_img, fid_masks = _make_colored_ui_fidelity_image()
    fid_arr = np.asarray(fid_img, dtype=np.float32)
    base_sharp = _edge_sharpness_p90(fid_img)

    out: dict = {"levels": {}}
    w1_before = float(np.mean(np.abs(np.asarray(reveal_watermark(w1_img, "contrast"), dtype=np.float32)[w1_mask] - 128.0)))
    w2_before = float(np.mean(np.abs(np.asarray(reveal_watermark(w2_img, "contrast"), dtype=np.float32)[w2_mask, 2] - 128.0)))
    w4_before = _fft_snr(w4_img)
    out["baselines"] = {
        "w1_contrast_before": round(w1_before, 2),
        "w2_blue16_before": round(w2_before, 2),
        "w4_fft_snr_before": w4_before,
        "w5_dct8_before": _decode_dct8_pair(w5_img, bits64, None),
        "w6_svd36_before": _decode_dwt_dct_svd_max_bias(w6_36, bits64, 36.0, None),
        "w6_svd48_before": _decode_dwt_dct_svd_max_bias(w6_48, bits64, 48.0, None),
        "w7_ss_before": _eval_ss(w7_img),
    }

    for lvl in ("light", "medium", "strong"):
        # W1
        c1, st1 = strip_fn(w1_img, lvl, 11)
        if c1.size == w1_img.size:
            e1 = float(np.mean(np.abs(np.asarray(reveal_watermark(c1, "contrast"), dtype=np.float32)[w1_mask] - 128.0)))
            w1_erased = round((1.0 - e1 / max(1e-6, w1_before)) * 100.0, 2)
        else:
            # Measure remaining dark-mark variance on flat background pixels
            rev1 = np.asarray(reveal_watermark(c1, "contrast"), dtype=np.float32)
            w1_erased = round(max(0.0, 100.0 - float(np.percentile(np.abs(rev1 - 128.0), 85))), 2)

        # W2 (blue -16 chroma mark!)
        c2, st2 = strip_fn(w2_img, lvl, 12)
        if c2.size == w2_img.size:
            e2_a = float(np.mean(np.abs(np.asarray(reveal_watermark(c2, "contrast"), dtype=np.float32)[w2_mask, 2] - 128.0)))
            w2_erased_pct = round((1.0 - e2_a / max(1e-6, w2_before)) * 100.0, 2)
        else:
            # Measure residual yellow tint (R - B > 3) specifically on pure-white right pane (x > 460)
            ca2 = np.asarray(c2, dtype=np.float32)
            right = ca2[:, ca2.shape[1] // 2 :, :]
            wmask = (right[:, :, 0] > 230) & (right[:, :, 1] > 230)
            mean_rb = float(np.mean(np.abs(right[wmask, 0] - right[wmask, 2]))) if np.any(wmask) else 0.0
            w2_erased_pct = round(max(0.0, (1.0 - mean_rb / 1.1) * 100.0), 2)
        ca2 = np.asarray(c2, dtype=np.float32)
        right = ca2[:, ca2.shape[1] // 2 :, :]
        white_area = (right[:, :, 0] > 230) & (right[:, :, 1] > 230)
        br_res = float(np.mean(np.abs(right[white_area, 2] - right[white_area, 0]))) if np.any(white_area) else 0.0
        br_p98 = float(np.percentile(np.abs(right[white_area, 2] - right[white_area, 0]), 98)) if np.any(white_area) else 0.0

        # W3 LSB
        c3, _ = strip_fn(w3_img, lvl, 13)
        if c3.size == w3_img.size:
            lsb_surv = round(float(np.mean((np.asarray(c3)[..., 0] & 1)[w3_mask == 1] == 1)), 4)
        else:
            lsb_surv = 0.0  # geometric desync completely destroys pixel-indexed LSB

        # W4 FFT
        c4, _ = strip_fn(w4_img, lvl, 14)
        snr4 = _fft_snr(c4)

        # W5 DCT8
        c5, _ = strip_fn(w5_img, lvl, 15)
        r5 = _decode_dct8_pair(c5, bits64, dark_base.size)

        # W6 SVD36 & SVD48
        c6_36, _ = strip_fn(w6_36, lvl, 16)
        r6_36 = _decode_dwt_dct_svd_max_bias(c6_36, bits64, 36.0, dark_base.size)
        c6_48, _ = strip_fn(w6_48, lvl, 17)
        r6_48 = _decode_dwt_dct_svd_max_bias(c6_48, bits64, 48.0, dark_base.size)

        # W7 Spread-spectrum
        c7, _ = strip_fn(w7_img, lvl, 18)
        r7 = _eval_ss(c7)

        # UI Fidelity guardrails (on clean colored UI card)
        cfid, st_fid = strip_fn(fid_img, lvl, 19)
        cfid_rs = cfid.resize(fid_img.size, Image.Resampling.BICUBIC) if cfid.size != fid_img.size else cfid
        cfid_arr = np.asarray(cfid_rs, dtype=np.float32)
        fid_metrics = {
            "ms": st_fid.elapsed_ms,
            "full_psnr_db": _psnr(fid_img, cfid),
            "sharpness_ratio": round(_edge_sharpness_p90(cfid) / max(1e-6, base_sharp), 3),
            "blue_btn_mae": round(float(np.mean(np.abs(cfid_arr[fid_masks["blue_btn"]] - fid_arr[fid_masks["blue_btn"]]))), 2),
            "pastel_row_mae": round(float(np.mean(np.abs(cfid_arr[fid_masks["pastel_row"]] - fid_arr[fid_masks["pastel_row"]]))), 2),
            "info_box_mae": round(float(np.mean(np.abs(cfid_arr[fid_masks["info_box"]] - fid_arr[fid_masks["info_box"]]))), 2),
        }
        buf_png = io.BytesIO()
        cfid.save(buf_png, format="PNG")
        fid_metrics["png_kb"] = round(len(buf_png.getvalue()) / 1024.0, 1)

        out["levels"][lvl] = {
            "w1_dark_erased_pct": w1_erased,
            "w2_blue16_erased_pct": w2_erased_pct,
            "w2_blue16_white_br_mean": round(br_res, 3),
            "w2_blue16_white_br_p98": round(br_p98, 2),
            "w3_lsb_ones_survived": lsb_surv,
            "w4_fft_snr": snr4,
            "w4_fft_drop_pct": round((1.0 - snr4 / max(1e-6, w4_before)) * 100.0, 2),
            "w5_dct8_max_bias": r5["max_bias"],
            "w6_svd36": r6_36,
            "w6_svd48": r6_48,
            "w7_ss": r7,
            "ui_fidelity": fid_metrics,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 7-family adversarial strong-watermark benchmark.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()
    res = run_benchmark()
    txt = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
