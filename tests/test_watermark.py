"""Unit tests verifying hidden-watermark stripping and reveal across all 4 watermark families."""

from __future__ import annotations

import io
import unittest

import numpy as np
from PIL import Image, ImageDraw, PngImagePlugin

from sdk.watch import ClipboardWatcher, WatchConfig
from sdk.watermark import reveal_watermark, strip_watermark
from tests.test_watch import FakeClipboard, FakeDetector


def _make_ui_canvas(w: int = 480, h: int = 320) -> tuple[Image.Image, np.ndarray]:
    """Create a synthetic crisp white UI page with dark text lines and return (image, text_mask)."""
    img = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(img)
    # Crisp dark header bar and body text blocks
    draw.rectangle([20, 20, w - 20, 56], fill=(30, 34, 42))
    for row in range(6):
        y = 80 + row * 34
        draw.text((36, y), f"Confidential UI Line {row}: status=OK latency=32ms", fill=(20, 24, 30))
    arr = np.asarray(img, dtype=np.int16)
    text_mask = np.max(np.abs(arr - 248), axis=2) > 40
    return img, text_mask


class TestWatermarkStripAndReveal(unittest.TestCase):
    def test_metadata_chunks_are_stripped(self) -> None:
        base, _ = _make_ui_canvas(240, 160)
        meta = PngImagePlugin.PngInfo()
        meta.add_text("EmployeeID", "EMP-99421")
        meta.add_text("TraceTag", "internal-secret")
        buf = io.BytesIO()
        base.save(buf, format="PNG", pnginfo=meta)
        buf.seek(0)
        loaded = Image.open(buf)
        self.assertEqual(loaded.info.get("EmployeeID"), "EMP-99421")

        cleaned, stats = strip_watermark(loaded, level="light", seed=42)
        self.assertEqual(stats.level, "light")
        out_buf = io.BytesIO()
        cleaned.save(out_buf, format="PNG")
        out_buf.seek(0)
        reloaded = Image.open(out_buf)
        self.assertNotIn("EmployeeID", reloaded.info)
        self.assertNotIn("TraceTag", reloaded.info)

    def test_low_opacity_tiled_text_watermark_is_erased_while_text_preserved(self) -> None:
        base, text_mask = _make_ui_canvas(480, 320)
        # Inject an invisible ±3 gray tiled watermark overlay (typical enterprise chat/OA mark)
        overlay = Image.new("L", base.size, 0)
        odraw = ImageDraw.Draw(overlay)
        for y in range(10, 310, 44):
            for x in range(10, 440, 140):
                odraw.text((x, y), "ID:10086", fill=255)
        wm_mask = (np.asarray(overlay) > 128) & (~text_mask)
        self.assertGreater(int(np.sum(wm_mask)), 200)

        arr = np.asarray(base, dtype=np.int16).copy()
        arr[wm_mask] -= 3  # subtle -3 RGB shift invisible to naked eye
        marked = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

        # Reveal contrast mode must expose strong deviation on watermark pixels before stripping
        rev_before = np.asarray(reveal_watermark(marked, mode="contrast"), dtype=np.int16)
        before_energy = float(np.mean(np.abs(rev_before[wm_mask] - 128)))
        self.assertGreater(before_energy, 35.0)

        cleaned, stats = strip_watermark(marked, level="light", seed=7)
        self.assertGreater(stats.flat_ratio, 0.5)

        rev_after = np.asarray(reveal_watermark(cleaned, mode="contrast"), dtype=np.int16)
        after_energy = float(np.mean(np.abs(rev_after[wm_mask] - 128)))
        # Invisible watermark residual on flat background drops by >95%
        self.assertLess(after_energy, before_energy * 0.05)

        # Crisp UI text & header remain intact (mean pixel error <= 2)
        clean_arr = np.asarray(cleaned, dtype=np.int16)
        base_arr = np.asarray(base, dtype=np.int16)
        text_mae = float(np.mean(np.abs(clean_arr[text_mask] - base_arr[text_mask])))
        self.assertLess(text_mae, 2.5)

    def test_lsb_steganography_is_neutralized(self) -> None:
        rng = np.random.default_rng(123)
        # Rich textured image so non-flat LSB scrambling path is also exercised
        tex = rng.integers(30, 225, size=(200, 240, 3), dtype=np.uint8)
        secret_bits = ((np.arange(200)[:, None] + np.arange(240)[None, :]) % 2).astype(np.uint8)
        stego = (tex & 0xFE) | secret_bits[..., None]
        stego_img = Image.fromarray(stego, mode="RGB")

        # Verify 100% recovery before stripping
        before_match = float(np.mean((np.asarray(stego_img)[..., 0] & 1) == secret_bits))
        self.assertEqual(before_match, 1.0)

        cleaned, _ = strip_watermark(stego_img, level="light", seed=99)
        after_match = float(np.mean((np.asarray(cleaned)[..., 0] & 1) == secret_bits))
        # Recovery collapses to near chance (~0.50)
        self.assertLess(abs(after_match - 0.5), 0.05)

    def test_fft_frequency_peak_blind_watermark_is_attenuated(self) -> None:
        base, _ = _make_ui_canvas(512, 384)
        arr = np.asarray(base, dtype=np.float32)
        h, w, _ = arr.shape
        yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        # Inject symmetric mid-frequency sinusoidal carrier (classic FFT blind watermark peak)
        u0, v0 = 48, 36
        carrier = 4.0 * np.cos(2.0 * np.pi * (u0 * xx / w + v0 * yy / h))
        marked = Image.fromarray(np.clip(arr + carrier[..., None], 0, 255).astype(np.uint8), mode="RGB")

        def peak_snr(im: Image.Image) -> float:
            g = np.asarray(im.convert("L"), dtype=np.float32)
            g -= np.mean(g)
            f = np.abs(np.fft.fftshift(np.fft.fft2(g)))
            cy, cx = g.shape[0] // 2, g.shape[1] // 2
            # Peak at (cy + v0, cx + u0) scaled to current shape
            py = int(round(cy + v0 * (g.shape[0] / h)))
            px = int(round(cx + u0 * (g.shape[1] / w)))
            patch = f[max(0, py - 8) : py + 9, max(0, px - 8) : px + 9]
            center = float(f[py, px])
            bg_med = float(np.median(patch)) + 1e-6
            return center / bg_med

        snr_before = peak_snr(marked)
        self.assertGreater(snr_before, 8.0)

        cleaned_light, _ = strip_watermark(marked, level="light", seed=17)
        cleaned_med, _ = strip_watermark(marked, level="medium", seed=17)
        cleaned_str, _ = strip_watermark(marked, level="strong", seed=17)
        # Even zero-resize `light` mode surgically notches isolated FFT peak carriers
        self.assertEqual(cleaned_light.size, marked.size)
        self.assertLess(peak_snr(cleaned_light), snr_before * 0.15)
        self.assertLess(peak_snr(cleaned_med), snr_before * 0.15)
        self.assertLess(peak_snr(cleaned_str), snr_before * 0.15)

    def test_reveal_modes_return_valid_rgb_images(self) -> None:
        base, _ = _make_ui_canvas(320, 240)
        for mode in ("contrast", "bitplane", "fft"):
            vis = reveal_watermark(base, mode=mode)
            self.assertEqual(vis.mode, "RGB")
            self.assertGreater(vis.width, 0)
            self.assertGreater(vis.height, 0)

    def test_clipboard_watcher_strips_watermark_even_with_zero_layout_detections(self) -> None:
        base, _ = _make_ui_canvas(320, 240)
        cb = FakeClipboard()
        det = FakeDetector([])  # 0 privacy regions detected
        watcher = ClipboardWatcher(det, cb, WatchConfig(strip_watermark="medium"))
        watcher.prime()

        cb.set_external_image(base)
        ev = watcher.step()
        self.assertIsNotNone(ev)
        self.assertEqual(ev.status, "watermarked")
        self.assertEqual(cb.write_count, 1)
        self.assertGreater(ev.watermark_ms, 0.0)

        # Must not loop on rewritten watermark-stripped image
        self.assertIsNone(watcher.step())
        cb.bump_sequence()
        self.assertIsNone(watcher.step())
        self.assertEqual(cb.write_count, 1)

        # One-key restore still brings back the untouched original without re-triggering
        self.assertTrue(watcher.restore_last_original())
        self.assertEqual(cb.read_image().size, base.size)
        self.assertIsNone(watcher.step())

    def test_blue_chroma_channel_stealth_watermark_is_erased_at_light(self) -> None:
        base, text_mask = _make_ui_canvas(480, 320)
        overlay = Image.new("L", base.size, 0)
        odraw = ImageDraw.Draw(overlay)
        for y in range(16, 300, 48):
            for x in range(16, 440, 140):
                odraw.text((x, y), "UID:89757", fill=255)
        wm_mask = (np.asarray(overlay) > 128) & (~text_mask)
        arr = np.asarray(base, dtype=np.int16).copy()
        # High-amplitude pure blue-channel shift (-16 B: invisible faint yellow text)
        arr[wm_mask, 2] = np.clip(arr[wm_mask, 2] - 16, 0, 255)
        marked = Image.fromarray(arr.astype(np.uint8), mode="RGB")

        before_e = float(np.mean(np.abs(np.asarray(reveal_watermark(marked, "contrast"), dtype=np.float32)[wm_mask, 2] - 128.0)))
        cleaned, _ = strip_watermark(marked, level="light", seed=17)
        after_e = float(np.mean(np.abs(np.asarray(reveal_watermark(cleaned, "contrast"), dtype=np.float32)[wm_mask, 2] - 128.0)))
        self.assertGreater(before_e, 80.0)
        self.assertLess(after_e, before_e * 0.05)

    def test_colored_ui_controls_are_preserved(self) -> None:
        w, h = 400, 240
        img = Image.new("RGB", (w, h), (255, 255, 255))
        d = ImageDraw.Draw(img)
        d.rectangle([20, 20, 140, 60], fill=(37, 99, 235))    # vivid blue button
        d.rectangle([160, 20, 260, 60], fill=(16, 185, 129))  # green badge
        d.rectangle([20, 90, 360, 140], fill=(239, 246, 255), outline=(191, 219, 254))  # soft pastel info box

        cleaned, _ = strip_watermark(img, level="light", seed=5)
        a0 = np.asarray(img, dtype=np.float32)
        a1 = np.asarray(cleaned, dtype=np.float32)
        # Interior of button, badge, and pastel box must remain virtually untouched
        self.assertLess(float(np.mean(np.abs(a1[25:55, 25:135] - a0[25:55, 25:135]))), 2.0)
        self.assertLess(float(np.mean(np.abs(a1[25:55, 165:255] - a0[25:55, 165:255]))), 2.0)
        self.assertLess(float(np.mean(np.abs(a1[96:134, 26:354] - a0[96:134, 26:354]))), 2.0)

    def test_dwt_dct_svd_qim_blind_watermark_neutralized_even_after_resync(self) -> None:
        # Lightweight 32-bit Haar DWT + 4x4 DCT + SVD QIM blind watermark (blind_watermark family)
        import math

        k = np.arange(4)[:, None]
        idx = np.arange(4)[None, :]
        d4 = np.cos(np.pi * (2 * idx + 1) * k / 8.0).astype(np.float32)
        d4[0, :] *= math.sqrt(0.25)
        d4[1:, :] *= math.sqrt(0.5)

        def dwt(x: np.ndarray):
            hh, ww = x.shape[0] & ~1, x.shape[1] & ~1
            x = x[:hh, :ww]
            a, b, c, dd = x[0::2, 0::2], x[0::2, 1::2], x[1::2, 0::2], x[1::2, 1::2]
            return 0.5 * (a + b + c + dd), 0.5 * (a - b + c - dd), 0.5 * (a + b - c - dd), 0.5 * (a - b - c + dd)

        def idwt(ll, lh, hl, hh_b):
            out = np.empty((ll.shape[0] * 2, ll.shape[1] * 2), dtype=np.float32)
            out[0::2, 0::2] = 0.5 * (ll + lh + hl + hh_b)
            out[0::2, 1::2] = 0.5 * (ll - lh + hl - hh_b)
            out[1::2, 0::2] = 0.5 * (ll + lh - hl - hh_b)
            out[1::2, 1::2] = 0.5 * (ll - lh - hl + hh_b)
            return out

        base, _ = _make_ui_canvas(384, 256)
        bits = np.random.default_rng(2026).integers(0, 2, size=32, dtype=np.uint8)
        d_step = 36.0
        arr = np.asarray(base, dtype=np.float32).copy()
        y_ch = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        ll, lh, hl, hh_b = dwt(y_ch)
        bh, bw = ll.shape[0] // 4, ll.shape[1] // 4
        n = 0
        for r in range(bh):
            for c in range(bw):
                u, s, vt = np.linalg.svd(d4 @ ll[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4] @ d4.T, full_matrices=False)
                s[0] = (math.floor(s[0] / d_step) + 0.25 + 0.5 * int(bits[n % len(bits)])) * d_step
                ll[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4] = d4.T @ ((u * s) @ vt) @ d4
                n += 1
        delta = idwt(ll, lh, hl, hh_b) - y_ch
        marked = Image.fromarray(np.clip(np.rint(arr + delta[..., None]), 0, 255).astype(np.uint8), mode="RGB")

        def decode_acc(im: Image.Image) -> float:
            a = np.asarray(im.convert("RGB"), dtype=np.float32)
            yy = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
            ll_d, _, _, _ = dwt(yy)
            votes = np.zeros(len(bits))
            counts = np.zeros(len(bits))
            ni = 0
            for r in range(ll_d.shape[0] // 4):
                for c in range(ll_d.shape[1] // 4):
                    sv = np.linalg.svd(d4 @ ll_d[r * 4 : (r + 1) * 4, c * 4 : (c + 1) * 4] @ d4.T, compute_uv=False)
                    votes[ni % len(bits)] += 1.0 if (sv[0] % d_step) >= (d_step * 0.5) else 0.0
                    counts[ni % len(bits)] += 1
                    ni += 1
            return float(np.mean((votes / np.maximum(1, counts) >= 0.5).astype(np.uint8) == bits))

        self.assertEqual(decode_acc(marked), 1.0)
        cleaned, _ = strip_watermark(marked, level="strong", seed=11)
        resynced = cleaned.resize(base.size, Image.Resampling.BICUBIC)
        self.assertLessEqual(abs(decode_acc(resynced) - 0.5), 0.1875)

    def test_smooth_gradient_stays_banding_free_and_lsb_balanced(self) -> None:
        w, h = 320, 240
        xs = np.linspace(140.0, 225.0, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.0, 30.0, h, dtype=np.float32)[:, None]
        grad_arr = np.stack(
            [
                np.clip(xs - ys * 0.4, 0, 255),
                np.clip(xs - ys * 0.2, 0, 255),
                np.clip(xs + ys * 0.3, 0, 255),
            ],
            axis=2,
        )
        grad_img = Image.fromarray(np.rint(grad_arr).astype(np.uint8), mode="RGB")

        for lvl in ("light", "medium", "strong"):
            cleaned, _ = strip_watermark(grad_img, level=lvl, seed=42)
            ca = np.asarray(cleaned, dtype=np.uint8)
            lsb_ones = float(np.mean(ca[:, :, 0] & 1))
            self.assertGreaterEqual(lsb_ones, 0.38, f"{lvl} introduced even-LSB bias: {lsb_ones}")
            self.assertLessEqual(lsb_ones, 0.62, f"{lvl} introduced odd-LSB bias: {lsb_ones}")
            # Smooth horizontal gradient must not develop coarse staircase jumps >= 4 levels
            y_ch = 0.299 * ca[:, :, 0] + 0.587 * ca[:, :, 1] + 0.114 * ca[:, :, 2]
            jump_rate = float(np.mean(np.abs(np.diff(y_ch, axis=1)) >= 4.0))
            self.assertLess(jump_rate, 0.005, f"{lvl} created visible gradient banding: {jump_rate}")

    def test_straight_vertical_line_remains_straight_and_aspect_locked(self) -> None:
        w, h = 640, 400
        img = Image.new("RGB", (w, h), (220, 218, 212))
        d = ImageDraw.Draw(img)
        d.rectangle([220, 0, 228, h], fill=(24, 26, 28))

        orig_ar = w / float(h)
        for lvl in ("medium", "strong"):
            cleaned, _ = strip_watermark(img, level=lvl, seed=42)
            out_ar = cleaned.width / float(cleaned.height)
            self.assertLess(abs(out_ar - orig_ar) / orig_ar, 0.005, f"{lvl} distorted aspect ratio: {out_ar} vs {orig_ar}")

            gray = np.asarray(cleaned.convert("L"), dtype=np.float32)
            # Track x-centroid of the dark vertical bar across rows: must remain razor straight (std < 0.35px)
            xs = []
            for row in range(30, gray.shape[0] - 30):
                dark = np.where(gray[row] < 100.0)[0]
                if len(dark) > 0:
                    xs.append(float(np.mean(dark)))
            self.assertGreater(len(xs), 100)
            self.assertLess(float(np.std(xs)), 0.35, f"{lvl} bent straight vertical line (std={np.std(xs):.3f}px)")
            self.assertLess(float(np.max(xs) - np.min(xs)), 1.2, f"{lvl} waved vertical line (span={np.max(xs)-np.min(xs):.3f}px)")


if __name__ == "__main__":
    unittest.main()
