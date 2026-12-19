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

        cleaned_med, _ = strip_watermark(marked, level="medium", seed=17)
        cleaned_str, _ = strip_watermark(marked, level="strong", seed=17)
        self.assertLess(peak_snr(cleaned_med), snr_before * 0.35)
        self.assertLess(peak_snr(cleaned_str), snr_before * 0.25)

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


if __name__ == "__main__":
    unittest.main()
