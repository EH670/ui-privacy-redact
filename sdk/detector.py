"""Pure-local ONNX Runtime detector & redactor (no torch/cv2 required).

Usage:
    python -m sdk.detector --model models/ui_privacy_v3.onnx --image test.png --out out_blur.png
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from synth.taxonomy import ID_TO_CLASS

DEFAULT_CLASS_THRESHOLDS: dict[str, float] = {
    "chat_sidebar": 0.50,
    "contact_list": 0.50,
    "project_tree": 0.50,
    "browser_tabs": 0.35,
}


@dataclass
class Detection:
    class_id: int
    category: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image pixels


def _letterbox(img: Image.Image, target: int = 640) -> tuple[np.ndarray, float, tuple[float, float]]:
    w, h = img.size
    scale = min(target / w, target / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)

    pad_w = (target - nw) / 2.0
    pad_h = (target - nh) / 2.0
    canvas = Image.new("RGB", (target, target), (114, 114, 114))
    canvas.paste(resized, (int(round(pad_w - 0.1)), int(round(pad_h - 0.1))))

    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]  # NCHW
    return np.ascontiguousarray(arr), scale, (pad_w, pad_h)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        order = order[1:][iou <= iou_thresh]
    return keep


def merge_horizontal_tab_strips(
    detections: list[Detection],
    max_strip_height: int = 130,
    max_x_gap: int = 120,
    min_y_overlap_ratio: float = 0.45,
) -> list[Detection]:
    """Merge fragmented horizontal `browser_tabs` detections belonging to the same top bar.

    Ultra-wide thin strips (aspect ratio > 20:1, such as Chrome tab bars and bookmark bars)
    are frequently predicted as 2-3 adjacent horizontal segments by single-stage detectors.
    """
    strips: list[Detection] = []
    others: list[Detection] = []
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        w, h = x2 - x1, y2 - y1
        if d.category == "browser_tabs" and h <= max_strip_height and w >= h * 2.5:
            strips.append(d)
        else:
            others.append(d)

    if len(strips) <= 1:
        return detections

    strips.sort(key=lambda d: (d.bbox[1], d.bbox[0]))
    merged: list[Detection] = []
    for cur in strips:
        cx1, cy1, cx2, cy2 = cur.bbox
        ch = max(1, cy2 - cy1)
        placed = False
        for idx, m in enumerate(merged):
            mx1, my1, mx2, my2 = m.bbox
            mh = max(1, my2 - my1)
            y_inter = max(0, min(cy2, my2) - max(cy1, my1))
            y_ratio = y_inter / min(ch, mh)
            x_gap = max(0, max(cx1 - mx2, mx1 - cx2))
            if y_ratio >= min_y_overlap_ratio and x_gap <= max_x_gap:
                merged[idx] = Detection(
                    class_id=m.class_id,
                    category=m.category,
                    confidence=round(max(m.confidence, cur.confidence), 4),
                    bbox=(min(mx1, cx1), min(my1, cy1), max(mx2, cx2), max(my2, cy2)),
                )
                placed = True
                break
        if not placed:
            merged.append(cur)

    result = others + merged
    result.sort(key=lambda d: d.confidence, reverse=True)
    return result


class UIPrivacyDetector:
    def __init__(self, model_path: str | Path, imgsz: int | None = None) -> None:
        self.model_path = Path(model_path)
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        avail = set(ort.get_available_providers())
        use_providers = [p for p in providers if p in avail] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=use_providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        if imgsz is None:
            shape_h = inp.shape[2] if len(inp.shape) >= 4 else 640
            self.imgsz = int(shape_h) if isinstance(shape_h, int) else 640
        else:
            self.imgsz = imgsz
        self.providers = self.session.get_providers()

    def detect(
        self,
        image: Image.Image | str | Path,
        conf_thresh: float = 0.50,
        iou_thresh: float = 0.45,
        categories: set[str] | None = None,
        class_thresholds: dict[str, float] | None = None,
        merge_strips: bool = True,
    ) -> tuple[list[Detection], float]:
        img = Image.open(image).convert("RGB") if not isinstance(image, Image.Image) else image.convert("RGB")
        orig_w, orig_h = img.size

        eff_thresholds = {c.name: conf_thresh for c in ID_TO_CLASS.values()}
        if class_thresholds:
            eff_thresholds.update(class_thresholds)
        min_thresh = min(eff_thresholds.values())

        t0 = time.perf_counter()
        tensor, scale, (pad_w, pad_h) = _letterbox(img, self.imgsz)
        raw = self.session.run(None, {self.input_name: tensor})[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        dets: list[Detection] = []

        # Case 1: End-to-end / nms=True output: (1, N, 6) -> [x1, y1, x2, y2, score, cls]
        if raw.ndim == 3 and raw.shape[2] == 6:
            for row in raw[0]:
                score = float(row[4])
                if score < min_thresh:
                    continue
                cls_id = int(round(float(row[5])))
                if cls_id not in ID_TO_CLASS:
                    continue
                cat = ID_TO_CLASS[cls_id].name
                if score < eff_thresholds.get(cat, conf_thresh):
                    continue
                if categories and cat not in categories:
                    continue
                x1 = int(np.clip((row[0] - pad_w) / scale, 0, orig_w))
                y1 = int(np.clip((row[1] - pad_h) / scale, 0, orig_h))
                x2 = int(np.clip((row[2] - pad_w) / scale, 0, orig_w))
                y2 = int(np.clip((row[3] - pad_h) / scale, 0, orig_h))
                if x2 > x1 and y2 > y1:
                    dets.append(Detection(cls_id, cat, round(score, 4), (x1, y1, x2, y2)))
            if merge_strips:
                dets = merge_horizontal_tab_strips(dets)
            return dets, round(elapsed_ms, 2)

        # Case 2: Standard Ultralytics YOLO11 output: (1, 4 + num_classes, num_anchors)
        preds = raw[0].T
        xywh = preds[:, :4]
        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(preds)), cls_ids]

        mask = scores >= min_thresh
        xywh, scores, cls_ids = xywh[mask], scores[mask], cls_ids[mask]
        if len(scores) == 0:
            return [], round(elapsed_ms, 2)

        boxes = np.empty_like(xywh)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2.0
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2.0
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2.0
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2.0

        # Class-agnostic NMS
        keep = _nms(boxes, scores, iou_thresh=iou_thresh)
        for j in keep:
            cid = int(cls_ids[j])
            if cid not in ID_TO_CLASS:
                continue
            cat = ID_TO_CLASS[cid].name
            sc = float(scores[j])
            if sc < eff_thresholds.get(cat, conf_thresh):
                continue
            if categories and cat not in categories:
                continue
            x1 = int(np.clip((boxes[j, 0] - pad_w) / scale, 0, orig_w))
            y1 = int(np.clip((boxes[j, 1] - pad_h) / scale, 0, orig_h))
            x2 = int(np.clip((boxes[j, 2] - pad_w) / scale, 0, orig_w))
            y2 = int(np.clip((boxes[j, 3] - pad_h) / scale, 0, orig_h))
            if x2 > x1 and y2 > y1:
                dets.append(Detection(cid, cat, round(sc, 4), (x1, y1, x2, y2)))

        if merge_strips:
            dets = merge_horizontal_tab_strips(dets)
        dets.sort(key=lambda d: d.confidence, reverse=True)
        return dets, round(elapsed_ms, 2)


def redact_image(
    image: Image.Image,
    detections: list[Detection],
    mode: str = "blur",
    strength: int = 16,
    draw_boxes: bool = False,
    pad: int = 0,
) -> Image.Image:
    out = image.convert("RGB").copy()
    w, h = out.size
    pad = max(0, int(pad))
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        if pad > 0:
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
        if x2 <= x1 or y2 <= y1:
            continue
        region = out.crop((x1, y1, x2, y2))
        if mode == "mosaic":
            block = max(6, strength)
            sw = max(1, region.width // block)
            sh = max(1, region.height // block)
            redacted = region.resize((sw, sh), Image.Resampling.BILINEAR).resize(
                region.size, Image.Resampling.NEAREST
            )
        elif mode == "solid":
            redacted = Image.new("RGB", region.size, (32, 34, 38))
        else:
            redacted = region.filter(ImageFilter.GaussianBlur(radius=strength))
        out.paste(redacted, (x1, y1))

    if draw_boxes:
        draw = ImageDraw.Draw(out, "RGBA")
        font = ImageFont.load_default()
        for d in detections:
            x1, y1, x2, y2 = d.bbox
            r, g, b = ID_TO_CLASS[d.class_id].color_rgb
            draw.rectangle([x1, y1, x2, y2], outline=(r, g, b, 255), width=3)
            label = f"{d.category} {d.confidence:.2f}"
            ty = max(2, y1 + 4)
            draw.rectangle([x1 + 2, ty - 2, x1 + len(label) * 6 + 10, ty + 14], fill=(r, g, b, 230))
            draw.text((x1 + 6, ty), label, fill=(15, 15, 15, 255), font=font)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local ONNX UI privacy detection & redaction.")
    parser.add_argument("--model", type=Path, required=True, help="Path to ONNX model.")
    parser.add_argument("--image", type=Path, required=True, help="Input screenshot path.")
    parser.add_argument("--out", type=Path, required=True, help="Output redacted image path.")
    parser.add_argument("--mode", choices=["blur", "mosaic", "solid"], default="blur")
    parser.add_argument("--strength", type=int, default=16, help="Blur radius or mosaic block size.")
    parser.add_argument("--conf", type=float, default=0.50, help="Base confidence threshold.")
    parser.add_argument(
        "--categories",
        type=str,
        default="",
        help="Optional comma-separated whitelist (e.g. chat_sidebar,contact_list).",
    )
    parser.add_argument("--no-merge-strips", action="store_true", help="Disable horizontal tab strip merging.")
    parser.add_argument("--draw-boxes", action="store_true")
    args = parser.parse_args()

    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None
    detector = UIPrivacyDetector(args.model)
    img = Image.open(args.image).convert("RGB")
    dets, ms = detector.detect(
        img,
        conf_thresh=args.conf,
        categories=cats,
        merge_strips=not args.no_merge_strips,
    )
    result = redact_image(img, dets, mode=args.mode, strength=args.strength, draw_boxes=args.draw_boxes)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.out)

    print(
        json.dumps(
            {
                "providers": detector.providers,
                "imgsz": detector.imgsz,
                "inference_ms": ms,
                "detections": [asdict(d) for d in dets],
                "saved_to": str(args.out),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
