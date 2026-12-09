"""Unit tests for clipboard auto-redaction watcher and DIB/PNG encoders."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from sdk.clipboard import encode_dib_bytes, encode_png_bytes
from sdk.detector import Detection, redact_image
from sdk.watch import ClipboardWatcher, WatchConfig, image_fingerprint


def _make_patterned_image(size: tuple[int, int] = (320, 240), seed_color: tuple[int, int, int] = (20, 120, 220)) -> Image.Image:
    img = Image.new("RGB", size, (240, 242, 246))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 10, 110, size[1] - 10], fill=seed_color)
    draw.rectangle([24, 30, 96, 52], fill=(255, 255, 255))
    draw.rectangle([24, 70, 96, 92], fill=(20, 20, 20))
    return img


class FakeClipboard:
    def __init__(self, use_sequence: bool = True) -> None:
        self._use_sequence = use_sequence
        self._seq = 1
        self._image: Image.Image | None = None
        self.write_count = 0

    def set_external_image(self, image: Image.Image | None) -> None:
        self._image = image.copy() if image is not None else None
        self._seq += 1

    def bump_sequence(self) -> None:
        self._seq += 1

    def get_sequence(self) -> int | None:
        return self._seq if self._use_sequence else None

    def read_image(self) -> Image.Image | None:
        return self._image.copy() if self._image is not None else None

    def write_image(self, image: Image.Image) -> int | None:
        self._image = image.copy()
        self._seq += 1
        self.write_count += 1
        return self._seq if self._use_sequence else None


class FakeDetector:
    def __init__(self, detections: list[Detection]) -> None:
        self.detections = detections
        self.calls = 0

    def detect(self, image, **kwargs):
        self.calls += 1
        return list(self.detections), 12.5


class TestClipboardEncoding(unittest.TestCase):
    def test_encode_dib_and_png_roundtrip(self) -> None:
        img = _make_patterned_image((160, 100))
        dib = encode_dib_bytes(img)
        # Re-prepend standard 14-byte BITMAPFILEHEADER and verify Pillow decodes it back losslessly
        file_size = 14 + len(dib)
        header = struct.pack("<2sIHHI", b"BM", file_size, 0, 0, 54)
        decoded_dib = Image.open(io.BytesIO(header + dib)).convert("RGB")
        self.assertEqual(decoded_dib.size, img.size)
        self.assertEqual(image_fingerprint(decoded_dib), image_fingerprint(img))

        png = encode_png_bytes(img)
        decoded_png = Image.open(io.BytesIO(png)).convert("RGB")
        self.assertEqual(image_fingerprint(decoded_png), image_fingerprint(img))

    def test_redact_image_padding_expands_box_safely(self) -> None:
        img = Image.new("RGB", (100, 100), (255, 255, 255))
        det = [Detection(0, "chat_sidebar", 0.95, (20, 20, 40, 40))]
        out = redact_image(img, det, mode="solid", pad=5)
        self.assertEqual(out.getpixel((15, 15)), (32, 34, 38))
        self.assertEqual(out.getpixel((44, 44)), (32, 34, 38))
        self.assertEqual(out.getpixel((14, 14)), (255, 255, 255))


class TestClipboardWatcher(unittest.TestCase):
    def test_prime_ignores_preexisting_image_by_default(self) -> None:
        cb = FakeClipboard()
        cb.set_external_image(_make_patterned_image())
        det = FakeDetector([Detection(0, "chat_sidebar", 0.95, (10, 10, 110, 230))])
        watcher = ClipboardWatcher(det, cb, WatchConfig(mode="solid"))
        watcher.prime()

        self.assertIsNone(watcher.step())
        self.assertEqual(det.calls, 0)
        self.assertEqual(cb.write_count, 0)

    def test_redact_and_loop_prevention(self) -> None:
        cb = FakeClipboard()
        det = FakeDetector([Detection(0, "chat_sidebar", 0.96, (10, 10, 110, 230))])
        watcher = ClipboardWatcher(det, cb, WatchConfig(mode="solid"))
        watcher.prime()

        orig = _make_patterned_image()
        cb.set_external_image(orig)
        ev = watcher.step()
        self.assertIsNotNone(ev)
        self.assertEqual(ev.status, "redacted")
        self.assertEqual(cb.write_count, 1)
        self.assertNotEqual(image_fingerprint(cb.read_image()), image_fingerprint(orig))

        # Immediate re-poll must be a no-op
        self.assertIsNone(watcher.step())
        # Even if an external clipboard manager bumps sequence with the same redacted image, hash guard stops loops
        cb.bump_sequence()
        self.assertIsNone(watcher.step())
        self.assertEqual(det.calls, 1)
        self.assertEqual(cb.write_count, 1)

    def test_clean_image_does_not_overwrite_clipboard(self) -> None:
        cb = FakeClipboard()
        det = FakeDetector([])
        watcher = ClipboardWatcher(det, cb, WatchConfig())
        watcher.prime()

        cb.set_external_image(_make_patterned_image())
        ev = watcher.step()
        self.assertIsNotNone(ev)
        self.assertEqual(ev.status, "clean")
        self.assertEqual(cb.write_count, 0)

    def test_small_image_is_skipped(self) -> None:
        cb = FakeClipboard()
        det = FakeDetector([Detection(0, "chat_sidebar", 0.95, (0, 0, 40, 40))])
        watcher = ClipboardWatcher(det, cb, WatchConfig(min_size=120))
        watcher.prime()

        cb.set_external_image(_make_patterned_image((64, 64)))
        ev = watcher.step()
        self.assertIsNotNone(ev)
        self.assertEqual(ev.status, "skipped_small")
        self.assertEqual(det.calls, 0)
        self.assertEqual(cb.write_count, 0)

    def test_pause_and_resume_skips_images_copied_while_paused(self) -> None:
        cb = FakeClipboard()
        det = FakeDetector([Detection(0, "chat_sidebar", 0.95, (10, 10, 110, 230))])
        watcher = ClipboardWatcher(det, cb, WatchConfig(mode="solid"))
        watcher.prime()

        self.assertTrue(watcher.toggle_pause())
        cb.set_external_image(_make_patterned_image(seed_color=(200, 40, 40)))
        self.assertIsNone(watcher.step())

        self.assertFalse(watcher.toggle_pause())
        self.assertIsNone(watcher.step())
        self.assertEqual(det.calls, 0)
        self.assertEqual(cb.write_count, 0)

    def test_restore_last_original_does_not_retrigger(self) -> None:
        cb = FakeClipboard()
        det = FakeDetector([Detection(0, "chat_sidebar", 0.95, (10, 10, 110, 230))])
        watcher = ClipboardWatcher(det, cb, WatchConfig(mode="solid"))
        watcher.prime()

        orig = _make_patterned_image()
        orig_fp = image_fingerprint(orig)
        cb.set_external_image(orig)
        ev = watcher.step()
        self.assertEqual(ev.status, "redacted")
        self.assertNotEqual(image_fingerprint(cb.read_image()), orig_fp)

        self.assertTrue(watcher.restore_last_original())
        self.assertEqual(image_fingerprint(cb.read_image()), orig_fp)
        self.assertEqual(watcher.stats["restored"], 1)

        # Even if sequence bumps, restored original must stay unredacted
        cb.bump_sequence()
        self.assertIsNone(watcher.step())
        self.assertEqual(image_fingerprint(cb.read_image()), orig_fp)
        self.assertEqual(det.calls, 1)

    def test_save_dirs_and_beep(self) -> None:
        cb = FakeClipboard()
        det = FakeDetector([Detection(2, "project_tree", 0.91, (10, 10, 110, 230))])
        beeps: list[int] = []
        with tempfile.TemporaryDirectory() as td:
            save_dir = Path(td) / "redacted"
            orig_dir = Path(td) / "originals"
            cfg = WatchConfig(mode="mosaic", beep=True, save_dir=save_dir, save_originals_dir=orig_dir)
            watcher = ClipboardWatcher(det, cb, cfg, on_beep=lambda: beeps.append(1))
            watcher.prime()

            cb.set_external_image(_make_patterned_image())
            ev = watcher.step()
            self.assertEqual(ev.status, "redacted")
            self.assertEqual(len(beeps), 1)
            self.assertIsNotNone(ev.saved_path)
            self.assertTrue(ev.saved_path.is_file())
            self.assertEqual(len(list(orig_dir.glob("*_original.png"))), 1)

    def test_hash_only_backend_without_sequence_numbers(self) -> None:
        cb = FakeClipboard(use_sequence=False)
        det = FakeDetector([Detection(0, "chat_sidebar", 0.92, (10, 10, 110, 230))])
        watcher = ClipboardWatcher(det, cb, WatchConfig(mode="solid"))
        cb.set_external_image(_make_patterned_image(seed_color=(10, 10, 10)))
        watcher.prime()

        # Pre-existing image ignored even without sequence numbers
        self.assertIsNone(watcher.step())
        self.assertEqual(det.calls, 0)

        # New image gets redacted once and never loops
        cb.set_external_image(_make_patterned_image(seed_color=(90, 200, 30)))
        ev = watcher.step()
        self.assertEqual(ev.status, "redacted")
        self.assertIsNone(watcher.step())
        self.assertEqual(det.calls, 1)


if __name__ == "__main__":
    unittest.main()
