"""Dual-tier Colab CLI training script for v0.6 / v6 models:
generates 4,800 v6 images ONCE (covering ultrawide 2K split views, embedded dark browsers,
borderless low-contrast sidebars, emoji/no-rail flipped light IDEs, and code-tab hard negatives),
then trains both YOLO11n (fast/WebGPU) and YOLO11s (high-accuracy desktop) at imgsz=960.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import tarfile
import time


def run(cmd: str) -> None:
    print(">>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def main() -> None:
    t0 = time.time()
    count = int(os.environ.get("COUNT", "4800"))
    epochs_n = int(os.environ.get("EPOCHS_N", "60"))
    epochs_s = int(os.environ.get("EPOCHS_S", "55"))
    imgsz = int(os.environ.get("IMGSZ", "960"))
    seed = int(os.environ.get("SEED", "6026"))

    os.makedirs("/content/work", exist_ok=True)
    os.chdir("/content/work")
    run("nvidia-smi --query-gpu=name,memory.total --format=csv")

    shutil.rmtree("/content/work/synth", ignore_errors=True)
    with tarfile.open("/content/synth_v6.tar.gz", "r:gz") as tf:
        tf.extractall("/content/work")

    if not os.path.exists("/usr/share/fonts/opentype/noto"):
        run("apt-get update -qq && apt-get install -y -qq fonts-noto-cjk fonts-noto-color-emoji >/dev/null")
    missing = [p for p in ("playwright", "ultralytics", "onnx", "onnxslim") if not importlib.util.find_spec(p)]
    if missing:
        run("pip install -q " + " ".join(missing))
    if not os.path.exists("/root/.cache/ms-playwright"):
        run("playwright install chromium && playwright install-deps chromium >/dev/null")

    ds_dir = "/content/work/dataset_v6"
    runs_dir = "/content/work/runs_v6"
    run(f"rm -rf {ds_dir} {runs_dir}")
    workers = min(8, max(2, os.cpu_count() or 2))
    run(
        f"python -m synth.generate --count {count} --out {ds_dir} "
        f"--format jpg --seed {seed} --preview-count 0 --workers {workers}"
    )

    yaml_path = f"{ds_dir}/data.yaml"
    txt = open(yaml_path, encoding="utf-8").read().replace("path: .", f"path: {ds_dir}")
    open(yaml_path, "w", encoding="utf-8").write(txt)
    print(txt, flush=True)

    import torch
    from ultralytics import YOLO

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
    print(f"Detected VRAM: {vram_gb:.1f} GB", flush=True)

    all_metrics: dict[str, dict] = {}
    plans = [
        ("v6_n", "yolo11n.pt", epochs_n, 32 if vram_gb >= 32 else 16),
        ("v6_s", "yolo11s.pt", epochs_s, 24 if vram_gb >= 32 else (16 if vram_gb >= 20 else 8)),
    ]

    for tag, base_model, ep, bs in plans:
        ts = time.time()
        print(f"=== TRAINING {tag} ({base_model}, epochs={ep}, batch={bs}) ===", flush=True)
        model = YOLO(base_model)
        model.train(
            data=yaml_path,
            epochs=ep,
            imgsz=imgsz,
            batch=bs,
            patience=15,
            mosaic=0.45,
            scale=0.40,
            fliplr=0.25,
            hsv_h=0.02,
            hsv_s=0.35,
            hsv_v=0.25,
            project=runs_dir,
            name=f"ui_privacy_{tag}",
            exist_ok=True,
            verbose=False,
        )
        metrics = model.val(data=yaml_path, imgsz=imgsz)
        summary = {
            "tag": tag,
            "base_model": base_model,
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50_95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
            "per_class_ap50": [round(float(x), 4) for x in metrics.box.ap50],
            "train_min": round((time.time() - ts) / 60.0, 2),
        }
        all_metrics[tag] = summary
        print(f"METRICS_{tag.upper()}:", json.dumps(summary), flush=True)

        best_pt = f"{runs_dir}/ui_privacy_{tag}/weights/best.pt"
        best = YOLO(best_pt)
        best.export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
        out_onnx = f"/content/ui_privacy_{tag}.onnx"
        run(f"cp {runs_dir}/ui_privacy_{tag}/weights/best.onnx {out_onnx} && ls -lh {out_onnx}")

        del model, best
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_metrics["total_elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    print("ALL_METRICS_V6:", json.dumps(all_metrics), flush=True)
    print("ALL_DONE_V6_DUAL_READY", flush=True)


if __name__ == "__main__":
    main()
