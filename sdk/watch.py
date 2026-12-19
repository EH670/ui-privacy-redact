"""Clipboard auto-redaction watcher: monitors screenshots and writes redacted images back locally.

Usage:
    ui-privacy-redact watch
    ui-privacy-redact watch --model models/ui_privacy_v5_s.onnx --mode mosaic --beep
    python -m sdk.watch --mode blur --conf 0.50
"""

from __future__ import annotations

import argparse
import hashlib
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Protocol

from PIL import Image

from .clipboard import (
    ClipboardBackend,
    WindowsHotkeyListener,
    create_default_clipboard,
    play_notify_beep,
)
from .detector import Detection, UIPrivacyDetector, redact_image
from .watermark import VALID_WATERMARK_LEVELS, strip_watermark

DEFAULT_MODEL_NAMES = (
    "ui_privacy_v6_s.onnx",
    "ui_privacy_v6_n.onnx",
    "ui_privacy_v5_s.onnx",
    "ui_privacy_v5_n.onnx",
)


class DetectorLike(Protocol):
    def detect(
        self,
        image: Image.Image | str | Path,
        conf_thresh: float = 0.50,
        iou_thresh: float = 0.45,
        categories: set[str] | None = None,
        class_thresholds: dict[str, float] | None = None,
        merge_strips: bool = True,
    ) -> tuple[list[Detection], float]: ...


@dataclass
class WatchConfig:
    mode: str = "blur"
    strength: int = 16
    pad: int = 4
    conf_thresh: float = 0.50
    categories: set[str] | None = None
    merge_strips: bool = True
    draw_boxes: bool = False
    strip_watermark: str = "none"
    poll_interval: float = 0.20
    min_size: int = 120
    redact_existing: bool = False
    beep: bool = False
    hotkeys: bool = True
    save_dir: Path | None = None
    save_originals_dir: Path | None = None


@dataclass
class WatchEvent:
    status: str  # "redacted" | "watermarked" | "clean" | "skipped_small" | "skipped_duplicate" | "error"
    image_size: tuple[int, int] | None = None
    inference_ms: float = 0.0
    watermark_ms: float = 0.0
    detections: list[Detection] = field(default_factory=list)
    saved_path: Path | None = None
    message: str = ""


def image_fingerprint(image: Image.Image) -> str:
    """Fast collision-resistant content fingerprint for loop prevention."""
    rgb = image.convert("RGB")
    h = hashlib.blake2b(digest_size=16)
    h.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def resolve_model_path(model_arg: Path | None) -> Path:
    """Resolve an explicit model path or auto-discover a local v5 ONNX weight."""
    if model_arg is not None:
        if model_arg.is_file():
            return model_arg
        raise FileNotFoundError(f"ONNX model not found: {model_arg}")

    repo_root = Path(__file__).resolve().parent.parent
    cache_dir = Path.home() / ".cache" / "ui-privacy-redact"
    candidates: list[Path] = []
    for base in (Path.cwd() / "models", repo_root / "models", cache_dir):
        for name in DEFAULT_MODEL_NAMES:
            candidates.append(base / name)

    for cand in candidates:
        if cand.is_file():
            return cand

    searched = ", ".join(str(p) for p in candidates[:4])
    raise FileNotFoundError(
        "No default ONNX model found. Pass --model <path-to-.onnx> "
        f"(downloaded from GitHub Releases) or place ui_privacy_v5_n.onnx in models/. Checked: {searched}"
    )


class ClipboardWatcher:
    """Polls clipboard images, runs local ONNX privacy detection, and writes redacted images back."""

    def __init__(
        self,
        detector: DetectorLike,
        clipboard: ClipboardBackend,
        config: WatchConfig | None = None,
        max_seen: int = 32,
        on_beep: Callable[[], None] = play_notify_beep,
    ) -> None:
        self.detector = detector
        self.clipboard = clipboard
        self.config = config or WatchConfig()
        self._on_beep = on_beep

        self._max_seen = max(4, max_seen)
        self._seen_order: deque[str] = deque()
        self._seen_set: set[str] = set()

        self._last_seq: int | None = None
        self._paused: bool = False
        self._last_original: Image.Image | None = None
        self._last_original_hash: str | None = None

        self.stats = {"checked": 0, "redacted": 0, "clean": 0, "restored": 0}

    @property
    def paused(self) -> bool:
        return self._paused

    def _remember_hash(self, fp: str) -> None:
        if fp in self._seen_set:
            return
        self._seen_order.append(fp)
        self._seen_set.add(fp)
        while len(self._seen_order) > self._max_seen:
            old = self._seen_order.popleft()
            self._seen_set.discard(old)

    def prime(self) -> None:
        """Initialize sequence/hash tracking so pre-existing clipboard contents are not touched unexpectedly."""
        if self.config.redact_existing:
            self._last_seq = None
            return
        seq = self.clipboard.get_sequence()
        if seq is not None:
            self._last_seq = seq
            return
        try:
            existing = self.clipboard.read_image()
            if existing is not None:
                self._remember_hash(image_fingerprint(existing))
        except Exception:
            pass

    def toggle_pause(self) -> bool:
        self._paused = not self._paused
        if not self._paused:
            # Sync current clipboard state so images copied intentionally while paused are not retroactively redacted
            seq = self.clipboard.get_sequence()
            if seq is not None:
                self._last_seq = seq
            else:
                try:
                    cur = self.clipboard.read_image()
                    if cur is not None:
                        self._remember_hash(image_fingerprint(cur))
                except Exception:
                    pass
        return self._paused

    def restore_last_original(self) -> bool:
        """Write the most recently redacted original screenshot back to clipboard without re-triggering."""
        if self._last_original is None or self._last_original_hash is None:
            return False
        self._remember_hash(self._last_original_hash)
        new_seq = self.clipboard.write_image(self._last_original)
        if new_seq is not None:
            self._last_seq = new_seq
        self.stats["restored"] += 1
        return True

    def step(self) -> WatchEvent | None:
        """Run one poll cycle. Returns a WatchEvent if an image was evaluated, else None."""
        if self._paused:
            seq = self.clipboard.get_sequence()
            if seq is not None:
                self._last_seq = seq
            return None

        seq = self.clipboard.get_sequence()
        if seq is not None:
            if seq == self._last_seq:
                return None
            self._last_seq = seq

        try:
            img = self.clipboard.read_image()
        except Exception as exc:
            return WatchEvent(status="error", message=f"Clipboard read failed: {exc}")

        if img is None:
            return None

        fp = image_fingerprint(img)
        if fp in self._seen_set:
            return None

        w, h = img.size
        if w < self.config.min_size or h < self.config.min_size:
            self._remember_hash(fp)
            return WatchEvent(status="skipped_small", image_size=(w, h))

        self._remember_hash(fp)
        self.stats["checked"] += 1

        wm_enabled = self.config.strip_watermark != "none"
        detect_img = strip_watermark(img, level="light")[0] if wm_enabled else img
        dets, ms = self.detector.detect(
            detect_img,
            conf_thresh=self.config.conf_thresh,
            categories=self.config.categories,
            merge_strips=self.config.merge_strips,
        )

        if not dets and not wm_enabled:
            self.stats["clean"] += 1
            return WatchEvent(status="clean", image_size=(w, h), inference_ms=ms)

        self._last_original = img.copy()
        self._last_original_hash = fp

        redacted = (
            redact_image(
                img,
                dets,
                mode=self.config.mode,
                strength=self.config.strength,
                draw_boxes=self.config.draw_boxes,
                pad=self.config.pad,
            )
            if dets
            else img.copy()
        )
        wm_ms = 0.0
        if wm_enabled:
            redacted, wm_stats = strip_watermark(redacted, level=self.config.strip_watermark)
            wm_ms = wm_stats.elapsed_ms

        redacted_fp = image_fingerprint(redacted)
        self._remember_hash(redacted_fp)

        try:
            new_seq = self.clipboard.write_image(redacted)
            if new_seq is not None:
                self._last_seq = new_seq
        except Exception as exc:
            return WatchEvent(
                status="error",
                image_size=(w, h),
                inference_ms=ms,
                watermark_ms=wm_ms,
                detections=dets,
                message=f"Clipboard write failed: {exc}",
            )

        saved_path: Path | None = None
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        if self.config.save_dir is not None:
            self.config.save_dir.mkdir(parents=True, exist_ok=True)
            saved_path = self.config.save_dir / f"{stamp}_redacted.png"
            redacted.save(saved_path)
        if self.config.save_originals_dir is not None:
            self.config.save_originals_dir.mkdir(parents=True, exist_ok=True)
            img.save(self.config.save_originals_dir / f"{stamp}_original.png")

        if self.config.beep:
            self._on_beep()

        self.stats["redacted"] += 1
        return WatchEvent(
            status="redacted" if dets else "watermarked",
            image_size=(w, h),
            inference_ms=ms,
            watermark_ms=wm_ms,
            detections=dets,
            saved_path=saved_path,
        )

    def run_forever(self, log: Callable[[str], None] = print) -> None:
        self.prime()
        hotkeys = WindowsHotkeyListener() if self.config.hotkeys else None
        hk_status = hotkeys.register() if hotkeys is not None else {"pause": False, "restore": False}

        if self.config.hotkeys:
            if hk_status["pause"] or hk_status["restore"]:
                bindings = []
                if hk_status["pause"]:
                    bindings.append("Ctrl+Alt+Shift+P = Pause/Resume")
                if hk_status["restore"]:
                    bindings.append("Ctrl+Alt+Shift+Z = Restore last original")
                log(f"Hotkeys active: {' | '.join(bindings)}")
            else:
                log("Hotkeys unavailable (non-Windows or already bound by another app); use Ctrl+C to stop.")

        log("Watching clipboard for screenshots... Press Ctrl+C to stop.")
        try:
            while True:
                if hotkeys is not None:
                    for action in hotkeys.poll():
                        now = datetime.now().strftime("%H:%M:%S")
                        if action == "toggle_pause":
                            state_lbl = "PAUSED" if self.toggle_pause() else "ACTIVE"
                            log(f"[{now}] Auto-redaction {state_lbl}")
                        elif action == "restore_last":
                            if self.restore_last_original():
                                log(f"[{now}] Restored last original screenshot to clipboard (skipping re-redaction).")
                            else:
                                log(f"[{now}] No previous original screenshot to restore.")

                ev = self.step()
                if ev is not None:
                    now = datetime.now().strftime("%H:%M:%S")
                    if ev.status == "redacted":
                        cats = ", ".join(f"{d.category}({d.confidence:.2f})" for d in ev.detections)
                        wm_tag = f" + wm:{self.config.strip_watermark}({ev.watermark_ms:.0f}ms)" if self.config.strip_watermark != "none" else ""
                        extra = f" -> saved {ev.saved_path}" if ev.saved_path else ""
                        w, h = ev.image_size or (0, 0)
                        log(f"[{now}] REDACTED {w}x{h} in {ev.inference_ms:.1f} ms{wm_tag} | {len(ev.detections)} region(s): {cats}{extra}")
                    elif ev.status == "watermarked":
                        extra = f" -> saved {ev.saved_path}" if ev.saved_path else ""
                        w, h = ev.image_size or (0, 0)
                        log(f"[{now}] WM_STRIP {w}x{h} in {ev.inference_ms:.1f} + {ev.watermark_ms:.1f} ms ({self.config.strip_watermark}) | 0 regions{extra}")
                    elif ev.status == "clean":
                        w, h = ev.image_size or (0, 0)
                        log(f"[{now}] CLEAN    {w}x{h} in {ev.inference_ms:.1f} ms | no privacy regions (clipboard untouched)")
                    elif ev.status == "error":
                        log(f"[{now}] ERROR    {ev.message}")

                time.sleep(self.config.poll_interval)
        except KeyboardInterrupt:
            log(
                f"\nStopped. Session summary: checked={self.stats['checked']}, "
                f"redacted={self.stats['redacted']}, clean={self.stats['clean']}, "
                f"restored={self.stats['restored']}."
            )
        finally:
            if hotkeys is not None:
                hotkeys.unregister()


def build_watch_parser(prog: str = "ui-privacy-redact watch") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Watch the system clipboard and automatically redact newly captured screenshots locally.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to .onnx model (auto-detects local models/ui_privacy_v5_n.onnx if omitted).",
    )
    parser.add_argument("--mode", choices=["blur", "mosaic", "solid"], default="blur", help="Redaction style.")
    parser.add_argument("--strength", type=int, default=16, help="Blur radius or mosaic block size.")
    parser.add_argument("--pad", type=int, default=4, help="Expand each redacted box outward by N pixels (default: 4).")
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold.")
    parser.add_argument(
        "--categories",
        type=str,
        default="",
        help="Optional comma-separated whitelist (chat_sidebar,contact_list,project_tree,browser_tabs).",
    )
    parser.add_argument("--no-merge-strips", action="store_true", help="Disable horizontal tab strip merging.")
    parser.add_argument("--draw-boxes", action="store_true", help="Overlay colored debug bounding boxes.")
    parser.add_argument(
        "--strip-watermark",
        choices=list(VALID_WATERMARK_LEVELS),
        default="none",
        help="Also strip hidden/blind watermarks from every screenshot (none|light|medium|strong).",
    )
    parser.add_argument("--interval", type=float, default=0.20, help="Clipboard polling interval in seconds (default: 0.20).")
    parser.add_argument("--min-size", type=int, default=120, help="Ignore tiny clipboard images smaller than this in px.")
    parser.add_argument(
        "--redact-existing",
        action="store_true",
        help="Also inspect and redact an image already in the clipboard at startup.",
    )
    parser.add_argument("--beep", action="store_true", help="Play a subtle system sound when a screenshot is redacted.")
    parser.add_argument("--no-hotkeys", action="store_true", help="Disable Windows global hotkeys.")
    parser.add_argument("--save-dir", type=Path, default=None, help="Optional directory to archive redacted PNGs.")
    parser.add_argument(
        "--save-originals-dir",
        type=Path,
        default=None,
        help="Optional directory to keep original unredacted copies locally.",
    )
    return parser


def run_watch_cli(argv: list[str] | None = None, prog: str = "ui-privacy-redact watch") -> None:
    parser = build_watch_parser(prog=prog)
    args = parser.parse_args(argv)

    model_path = resolve_model_path(args.model)
    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None

    detector = UIPrivacyDetector(model_path)
    clipboard = create_default_clipboard()
    cfg = WatchConfig(
        mode=args.mode,
        strength=args.strength,
        pad=max(0, args.pad),
        conf_thresh=args.conf,
        categories=cats,
        merge_strips=not args.no_merge_strips,
        draw_boxes=args.draw_boxes,
        strip_watermark=args.strip_watermark,
        poll_interval=max(0.05, args.interval),
        min_size=max(1, args.min_size),
        redact_existing=args.redact_existing,
        beep=args.beep,
        hotkeys=not args.no_hotkeys,
        save_dir=args.save_dir,
        save_originals_dir=args.save_originals_dir,
    )

    print(
        f"ui-privacy-redact watch | model={model_path.name} (imgsz={detector.imgsz}, "
        f"providers={detector.providers}) | mode={cfg.mode} conf={cfg.conf_thresh:.2f} "
        f"wm={cfg.strip_watermark}"
    )
    watcher = ClipboardWatcher(detector=detector, clipboard=clipboard, config=cfg)
    watcher.run_forever()


if __name__ == "__main__":
    run_watch_cli(prog="python -m sdk.watch")
