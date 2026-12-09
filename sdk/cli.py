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
    parser.add_argument("--conf", type=float, default=0.50, help="Confidence threshold.")
    parser.add_argument(
        "--categories",
        type=str,
        default="",
        help="Optional comma-separated whitelist (chat_sidebar,contact_list,project_tree,browser_tabs).",
    )
    parser.add_argument("--no-merge-strips", action="store_true", help="Disable horizontal tab strip merging.")
    parser.add_argument("--draw-boxes", action="store_true", help="Overlay colored debug bounding boxes.")
    parser.add_argument("--json-only", action="store_true", help="Print JSON detections without writing images.")
    args = parser.parse_args(raw_argv)

    model_path = resolve_model_path(args.model)
    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None
    detector = UIPrivacyDetector(model_path)

    if args.input.is_dir():
        inputs = sorted(p for p in args.input.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        is_batch = True
    else:
        inputs = [args.input]
        is_batch = False

    records = []
    for src in inputs:
        img = Image.open(src).convert("RGB")
        dets, ms = detector.detect(
            img,
            conf_thresh=args.conf,
            categories=cats,
            merge_strips=not args.no_merge_strips,
        )
        dst_str = None
        if not args.json_only:
            out_path = (args.out / src.name) if is_batch else args.out
            out_path.parent.mkdir(parents=True, exist_ok=True)
            redacted = redact_image(img, dets, mode=args.mode, strength=args.strength, draw_boxes=args.draw_boxes)
            redacted.save(out_path)
            dst_str = str(out_path)

        records.append(
            {
                "input": str(src),
                "output": dst_str,
                "inference_ms": ms,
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
