"""Playwright-based v2 synthetic YOLO dataset generator with multi-window Z-order occlusion handling.

Usage:
    python -m synth.generate --count 100 --out output/dataset_v2_preview --format jpg --preview-count 16
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Playwright

from .taxonomy import CLASSES, NAME_TO_ID
from .templates import render_scene
from .visualize import draw_yolo_boxes, make_contact_sheet

VIEWPORTS = [
    (2560, 1440),
    (2240, 1260),
    (1920, 1080),
    (1600, 960),
    (1440, 900),
    (1366, 768),
    (1280, 900),
]

EXTRACT_SCENE_JS = """() => {
  const wins = Array.from(document.querySelectorAll('[data-z]')).map(w => {
    const r = w.getBoundingClientRect();
    return {
      z: parseInt(w.getAttribute('data-z') || '0', 10),
      x1: r.left, y1: r.top, x2: r.right, y2: r.bottom
    };
  });
  const boxes = Array.from(document.querySelectorAll('[data-privacy-class]')).map(el => {
    const r = el.getBoundingClientRect();
    const owner = el.closest('[data-z]');
    const z = owner ? parseInt(owner.getAttribute('data-z') || '0', 10) : 0;
    return {
      cls: el.getAttribute('data-privacy-class'),
      z,
      x1: r.left, y1: r.top, x2: r.right, y2: r.bottom
    };
  });
  return { wins, boxes };
}"""


def launch_browser(p: Playwright) -> Browser:
    for channel in ("msedge", "chrome", None):
        try:
            if channel:
                return p.chromium.launch(headless=True, channel=channel)
            return p.chromium.launch(headless=True)
        except Exception:
            continue
    raise RuntimeError("No Chromium/Edge/Chrome browser available for Playwright.")


def _subtract_rect(
    r: tuple[float, float, float, float],
    occ: tuple[float, float, float, float],
) -> list[tuple[float, float, float, float]]:
    """Subtract occluder rectangle `occ` from `r`, returning up to 4 disjoint visible pieces."""
    x1, y1, x2, y2 = r
    ox1, oy1, ox2, oy2 = occ
    ix1, iy1 = max(x1, ox1), max(y1, oy1)
    ix2, iy2 = min(x2, ox2), min(y2, oy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return [r]

    out: list[tuple[float, float, float, float]] = []
    # Top strip
    if iy1 > y1:
        out.append((x1, y1, x2, iy1))
    # Bottom strip
    if iy2 < y2:
        out.append((x1, iy2, x2, y2))
    # Left strip (between iy1 and iy2)
    if ix1 > x1:
        out.append((x1, iy1, ix1, iy2))
    # Right strip (between iy1 and iy2)
    if ix2 < x2:
        out.append((ix2, iy1, x2, iy2))
    return out


def resolve_visible_boxes(
    scene_data: dict,
    crop_rect: tuple[int, int, int, int],
) -> list[str]:
    cx0, cy0, cw, ch = crop_rect
    cx1, cy1 = cx0 + cw, cy0 + ch
    wins = scene_data["wins"]
    yolo_lines: list[str] = []

    for b in scene_data["boxes"]:
        cls_name = b["cls"]
        if cls_name not in NAME_TO_ID:
            continue

        # First clip box to viewport/crop rectangle
        rx1 = max(float(b["x1"]), float(cx0))
        ry1 = max(float(b["y1"]), float(cy0))
        rx2 = min(float(b["x2"]), float(cx1))
        ry2 = min(float(b["y2"]), float(cy1))
        if rx2 <= rx1 or ry2 <= ry1:
            continue

        orig_area = max(1.0, (float(b["x2"]) - float(b["x1"])) * (float(b["y2"]) - float(b["y1"])))
        pieces = [(rx1, ry1, rx2, ry2)]

        # Subtract every higher-z window that overlaps this box
        bz = int(b["z"])
        for w in wins:
            if int(w["z"]) <= bz:
                continue
            occ = (float(w["x1"]), float(w["y1"]), float(w["x2"]), float(w["y2"]))
            next_pieces: list[tuple[float, float, float, float]] = []
            for p in pieces:
                next_pieces.extend(_subtract_rect(p, occ))
            pieces = next_pieces
            if not pieces:
                break

        if not pieces:
            continue

        # Class-aware minimum visible box dimensions (horizontal bookmark bar is ~28px tall)
        min_w = 32 if cls_name != "browser_tabs" else 28
        min_h = 20 if cls_name == "browser_tabs" else 44

        # Keep valid visible pieces (avoid tiny slivers)
        valid_pieces = [
            p for p in pieces
            if (p[2] - p[0]) >= min_w and (p[3] - p[1]) >= min_h
        ]
        if not valid_pieces:
            continue

        # Keep pieces representing meaningful visible area (>=18% of original container)
        for px1, py1, px2, py2 in valid_pieces:
            pw, ph = px2 - px1, py2 - py1
            if (pw * ph) / orig_area < 0.18:
                continue
            nx = ((px1 - cx0) + pw / 2.0) / cw
            ny = ((py1 - cy0) + ph / 2.0) / ch
            nw = pw / cw
            nh = ph / ch
            yolo_lines.append(f"{NAME_TO_ID[cls_name]} {nx:.6f} {ny:.6f} {nw:.6f} {nh:.6f}")

    return yolo_lines


def choose_crop_rect(rng: random.Random, vw: int, vh: int, has_boxes: bool) -> tuple[int, int, int, int]:
    mode = rng.choices(["tall_sidebar", "sidebar_crop", "window_subregion"], weights=[0.25, 0.35, 0.40], k=1)[0]
    if mode == "tall_sidebar" and has_boxes:
        cw = rng.randint(340, min(580, int(vw * 0.45)))
        ch = rng.randint(int(vh * 0.72), vh)
        x0 = rng.randint(0, min(60, vw - cw))
        y0 = rng.randint(0, vh - ch)
        return (x0, y0, cw, ch)
    if mode == "sidebar_crop" and has_boxes:
        cw = rng.randint(int(vw * 0.40), int(vw * 0.78))
        ch = rng.randint(int(vh * 0.55), vh)
        x0 = rng.randint(0, min(120, vw - cw))
        y0 = rng.randint(0, vh - ch)
        return (x0, y0, cw, ch)
    cw = rng.randint(int(vw * 0.48), int(vw * 0.92))
    ch = rng.randint(int(vh * 0.48), int(vh * 0.92))
    x0 = rng.randint(0, vw - cw)
    y0 = rng.randint(0, vh - ch)
    return (x0, y0, cw, ch)


def write_data_yaml(out_dir: Path, relative_path: bool = True) -> None:
    names_block = "\n".join(f"  {c.id}: {c.name}" for c in CLASSES)
    path_val = "." if relative_path else out_dir.resolve().as_posix()
    content = (
        f"path: {path_val}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"names:\n{names_block}\n"
    )
    (out_dir / "data.yaml").write_text(content, encoding="utf-8")


def _worker_generate_chunk(
    indices: list[int],
    total_count: int,
    out_dir_str: str,
    base_seed: int,
    crop_ratio: float,
    val_ratio: float,
    img_format: str,
    worker_id: int,
) -> dict:
    out_dir = Path(out_dir_str)
    rng = random.Random(base_seed + worker_id * 100003)
    ext = "jpg" if img_format == "jpg" else "png"
    stats = {
        "train": 0,
        "val": 0,
        "cropped": 0,
        "negative_samples": 0,
        "class_instances": {c.name: 0 for c in CLASSES},
        "modes": {},
    }

    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = launch_browser(p)
        page = browser.new_page()

        for idx in indices:
            vw, vh = rng.choice(VIEWPORTS)
            page.set_viewport_size({"width": vw, "height": vh})

            html_doc, meta = render_scene(rng, vw, vh)
            page.set_content(html_doc, wait_until="load")

            scene_data = page.evaluate(EXTRACT_SCENE_JS)
            split = "val" if (idx / max(1, total_count)) >= (1.0 - val_ratio) else "train"
            stem = f"synth_v2_{idx:05d}"
            img_path = out_dir / "images" / split / f"{stem}.{ext}"
            lbl_path = out_dir / "labels" / split / f"{stem}.txt"

            shot_kwargs: dict = {"path": str(img_path)}
            if ext == "jpg":
                shot_kwargs["type"] = "jpeg"
                # 20% of images use heavier real-world IM compression (quality 58..78)
                shot_kwargs["quality"] = rng.choice([58, 68, 76]) if rng.random() < 0.20 else rng.choice([88, 92, 95])

            do_crop = rng.random() < crop_ratio
            if do_crop:
                crop_rect = choose_crop_rect(rng, vw, vh, bool(scene_data["boxes"]))
                shot_kwargs["clip"] = {
                    "x": crop_rect[0],
                    "y": crop_rect[1],
                    "width": crop_rect[2],
                    "height": crop_rect[3],
                }
                stats["cropped"] += 1
            else:
                crop_rect = (0, 0, vw, vh)

            page.screenshot(**shot_kwargs)

            # Occasional mild downscale-upscale blur to simulate DPI scaling / compressed shares
            if ext == "jpg" and rng.random() < 0.12:
                with Image.open(img_path) as im:
                    iw, ih = im.size
                    factor = rng.choice([0.78, 0.85])
                    blurry = im.resize((max(32, int(iw * factor)), max(32, int(ih * factor))), Image.Resampling.BILINEAR).resize(
                        (iw, ih), Image.Resampling.BILINEAR
                    )
                    blurry.save(img_path, "JPEG", quality=rng.choice([65, 78]))

            yolo_lines = resolve_visible_boxes(scene_data, crop_rect)
            lbl_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            stats[split] += 1
            m = meta["mode"]
            stats["modes"][m] = stats["modes"].get(m, 0) + 1
            if not yolo_lines:
                stats["negative_samples"] += 1
            else:
                for ln in yolo_lines:
                    cid = int(ln.split()[0])
                    cname = CLASSES[cid].name
                    stats["class_instances"][cname] += 1

        browser.close()

    return stats


def generate_dataset(
    count: int,
    out_dir: Path,
    seed: int = 2026,
    crop_ratio: float = 0.35,
    val_ratio: float = 0.15,
    preview_count: int = 16,
    img_format: str = "jpg",
    workers: int = 1,
) -> dict:
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    workers = max(1, min(workers, count))
    chunks: list[list[int]] = [[] for _ in range(workers)]
    for idx in range(count):
        chunks[idx % workers].append(idx)

    if workers == 1:
        part_stats = [
            _worker_generate_chunk(chunks[0], count, str(out_dir), seed, crop_ratio, val_ratio, img_format, 0)
        ]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [
                ex.submit(
                    _worker_generate_chunk, chunks[w], count, str(out_dir), seed, crop_ratio, val_ratio, img_format, w
                )
                for w in range(workers)
            ]
            part_stats = [f.result() for f in futs]

    stats = {
        "total": count,
        "train": sum(s["train"] for s in part_stats),
        "val": sum(s["val"] for s in part_stats),
        "cropped": sum(s["cropped"] for s in part_stats),
        "negative_samples": sum(s["negative_samples"] for s in part_stats),
        "class_instances": {c.name: sum(s["class_instances"][c.name] for s in part_stats) for c in CLASSES},
        "modes": {},
    }
    for s in part_stats:
        for k, v in s["modes"].items():
            stats["modes"][k] = stats["modes"].get(k, 0) + v

    ext = "jpg" if img_format == "jpg" else "png"
    preview_imgs: list[Image.Image] = []
    if preview_count > 0:
        for idx in range(min(preview_count, count)):
            split = "val" if (idx / max(1, count)) >= (1.0 - val_ratio) else "train"
            stem = f"synth_v2_{idx:05d}"
            img_path = out_dir / "images" / split / f"{stem}.{ext}"
            lbl_path = out_dir / "labels" / split / f"{stem}.txt"
            if img_path.exists():
                preview_imgs.append(draw_yolo_boxes(img_path, lbl_path, preview_dir / f"{stem}_vis.png"))

    write_data_yaml(out_dir, relative_path=True)
    if preview_imgs:
        cols = 4 if len(preview_imgs) >= 12 else 3
        make_contact_sheet(preview_imgs, preview_dir / "contact_sheet.png", cols=cols, cell_w=460, cell_h=275)
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v2 synthetic YOLO dataset for UI privacy regions.")
    parser.add_argument("--count", type=int, default=100, help="Number of images to generate.")
    parser.add_argument("--out", type=Path, default=Path("output/dataset_v2_sample100"), help="Output dataset directory.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    parser.add_argument("--crop-ratio", type=float, default=0.35, help="Fraction of partial-cropped screenshots.")
    parser.add_argument("--preview-count", type=int, default=16, help="How many labeled preview images to render.")
    parser.add_argument("--format", choices=["jpg", "png"], default="jpg", help="Image format.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel Playwright browser workers.")
    args = parser.parse_args()

    stats = generate_dataset(
        count=args.count,
        out_dir=args.out,
        seed=args.seed,
        crop_ratio=args.crop_ratio,
        preview_count=args.preview_count,
        img_format=args.format,
        workers=args.workers,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
