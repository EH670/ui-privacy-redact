"""Console CLI for ui-privacy-redact supporting single-file, batch directory, and clipboard watch modes.

Usage:
    ui-privacy-redact --model models/ui_privacy_v5_n.onnx --input shot.png --out redacted.png
    ui-privacy-redact --model models/ui_privacy_v5_n.onnx --input ./screenshots/ --out ./redacted/
    ui-privacy-redact watch --mode blur --beep
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from PIL import Image

from .detector import UIPrivacyDetector, redact_image
from .watch import resolve_model_path, run_watch_cli
from .watermark import (
    VALID_REVEAL_MODES,
    VALID_WATERMARK_LEVELS,
    reveal_watermark,
    strip_watermark,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "watch":
        run_watch_cli(raw_argv[1:], prog="ui-privacy-redact watch")
        return

    parser = argparse.ArgumentParser(
        prog="ui-privacy-redact",
        description="Offline ONNX privacy region detector & redactor for desktop/browser screenshots.",
        epilog="Clipboard auto-redaction mode: run `ui-privacy-redact watch --help`.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Path to .onnx model file (auto-detects local models/ui_privacy_v5_n.onnx if omitted).",
    )
    parser.add_argument("--input", "-i", type=Path, required=True, help="Input image file or directory.")
    parser.add_argument("--out", "-o", type=Path, required=True, help="Output image file or directory.")
    parser.add_argument("--mode", choices=["blur", "mosaic", "solid"], default="blur", help="Redaction style.")
    parser.add_argument("--strength", type=int, default=16, help="Blur radius or mosaic block size.")
    parser.add_argument("--pad", type=int, default=0, help="Expand each redacted box outward by N pixels.")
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
        help="Strip hidden/blind watermarks after redaction (none|light|medium|strong).",
    )
    parser.add_argument(
        "--reveal-watermark",
        choices=list(VALID_REVEAL_MODES),
        default=None,
        help="Diagnostic mode: output a hidden-watermark reveal image (contrast|bitplane|fft) without ONNX detection.",
    )
    parser.add_argument("--json-only", action="store_true", help="Print JSON detections without writing images.")
    args = parser.parse_args(raw_argv)

    if args.input.is_dir():
        inputs = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        is_batch = True
    else:
        inputs = [args.input]
        is_batch = False

    # Pure diagnostic reveal mode (optionally after --strip-watermark for before/after verification)
    if args.reveal_watermark is not None:
        records = []
        for src in inputs:
            img = Image.open(src).convert("RGB")
            wm_ms = 0.0
            if args.strip_watermark != "none":
                img, wm_stats = strip_watermark(img, level=args.strip_watermark)
                wm_ms = wm_stats.elapsed_ms
            vis = reveal_watermark(img, mode=args.reveal_watermark)
            out_path = (args.out / src.name) if is_batch else args.out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            vis.save(out_path)
            records.append(
                {
                    "input": str(src),
                    "output": str(out_path),
                    "strip_watermark": args.strip_watermark,
                    "watermark_ms": wm_ms,
                    "reveal_mode": args.reveal_watermark,
                }
            )
        print(json.dumps({"processed": len(records), "results": records}, indent=2, ensure_ascii=False))
        return

    model_path = resolve_model_path(args.model)
    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None
    detector = UIPrivacyDetector(model_path)

    records = []
    for src in inputs:
        img = Image.open(src).convert("RGB")
        # Pre-denoise at 1:1 resolution when watermark stripping is enabled so heavy carrier ripples never hurt recall
        detect_img = strip_watermark(img, level="light")[0] if args.strip_watermark != "none" else img
        dets, ms = detector.detect(
            detect_img,
            conf_thresh=args.conf,
            categories=cats,
            merge_strips=not args.no_merge_strips,
        )
        dst_str = None
        wm_ms = 0.0
        if not args.json_only:
            out_path = (args.out / src.name) if is_batch else args.out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            redacted = redact_image(
                img,
                dets,
                mode=args.mode,
                strength=args.strength,
                draw_boxes=args.draw_boxes,
                pad=max(0, args.pad),
            )
            if args.strip_watermark != "none":
                redacted, wm_stats = strip_watermark(redacted, level=args.strip_watermark)
                wm_ms = wm_stats.elapsed_ms
            redacted.save(out_path)
            dst_str = str(out_path)

        records.append(
            {
                "input": str(src),
                "output": dst_str,
                "inference_ms": ms,
                "strip_watermark": args.strip_watermark,
                "watermark_ms": wm_ms,
                "detections": [asdict(d) for d in dets],
            }
        )

    print(
        json.dumps(
            {
                "model": str(model_path),
                "imgsz": detector.imgsz,
                "providers": detector.providers,
                "processed": len(records),
                "results": records,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
