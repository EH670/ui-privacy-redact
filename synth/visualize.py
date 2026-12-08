"""Visualize YOLO bounding boxes on generated images and build a contact sheet."""

from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from .taxonomy import ID_TO_CLASS


def draw_yolo_boxes(image_path: Path, label_path: Path, out_path: Path) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default()

    if label_path.exists():
        lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        lines = []

    if not lines:
        draw.rectangle([8, 8, 175, 30], fill=(40, 40, 40, 210))
        draw.text((14, 14), "NEGATIVE (no privacy box)", fill=(230, 230, 230, 255), font=font)
    else:
        for ln in lines:
            parts = ln.split()
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h

            meta = ID_TO_CLASS[cls_id]
            r, g, b = meta.color_rgb
            draw.rectangle([x1, y1, x2, y2], fill=(r, g, b, 55), outline=(r, g, b, 255), width=3)

            tag = f"{cls_id}:{meta.name}"
            tx = max(2, min(x1 + 4, w - 120))
            ty = max(2, y1 + 4)
            draw.rectangle([tx - 2, ty - 2, tx + len(tag) * 6 + 6, ty + 14], fill=(r, g, b, 230))
            draw.text((tx + 2, ty), tag, fill=(15, 15, 15, 255), font=font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return img


def make_contact_sheet(images: list[Image.Image], out_path: Path, cols: int = 3, cell_w: int = 480, cell_h: int = 300) -> None:
    if not images:
        return
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 24, 28))
    for idx, im in enumerate(images):
        r, c = divmod(idx, cols)
        thumb = im.copy()
        thumb.thumbnail((cell_w - 12, cell_h - 12), Image.Resampling.LANCZOS)
        ox = c * cell_w + (cell_w - thumb.width) // 2
        oy = r * cell_h + (cell_h - thumb.height) // 2
        sheet.paste(thumb, (ox, oy))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
