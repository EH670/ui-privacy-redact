"""Remote Colab CLI training script for ui-privacy-redact v3 (3,000 imgs @ 960px)."""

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
    os.makedirs("/content/work", exist_ok=True)
    os.chdir("/content/work")

    run("nvidia-smi --query-gpu=name,memory.total --format=csv")

    shutil.rmtree("/content/work/synth", ignore_errors=True)
    with tarfile.open("/content/synth_v3.tar.gz", "r:gz") as tf:
        tf.extractall("/content/work")

    if not os.path.exists("/usr/share/fonts/opentype/noto"):
        run("apt-get update -qq && apt-get install -y -qq fonts-noto-cjk >/dev/null")
    missing = [p for p in ("playwright", "ultralytics", "onnx", "onnxslim") if not importlib.util.find_spec(p)]
    if missing:
        run("pip install -q " + " ".join(missing))
    if not os.path.exists("/root/.cache/ms-playwright"):
        run("playwright install chromium && playwright install-deps chromium >/dev/null")

    run("rm -rf /content/work/dataset_v3 /content/work/runs_v3")
    workers = min(8, max(2, os.cpu_count() or 2))
    run(
        f"python -m synth.generate --count 3000 --out /content/work/dataset_v3 "
        f"--format jpg --seed 3026 --preview-count 0 --workers {workers}"
    )

    yaml_path = "/content/work/dataset_v3/data.yaml"
    txt = open(yaml_path, encoding="utf-8").read().replace("path: .", "path: /content/work/dataset_v3")
    open(yaml_path, "w", encoding="utf-8").write(txt)
    print(txt, flush=True)

    import torch
    from ultralytics import YOLO

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0
    batch_size = 32 if vram_gb >= 32 else 16
    print(f"Detected VRAM: {vram_gb:.1f} GB -> using batch={batch_size}", flush=True)

    model = YOLO("yolo11n.pt")
    model.train(
        data=yaml_path,
        epochs=50,
        imgsz=960,
        batch=batch_size,
        patience=15,
        mosaic=0.45,
        scale=0.35,
        fliplr=0.25,
        project="/content/work/runs_v3",
        name="ui_privacy_v3",
        exist_ok=True,
        verbose=False,
    )
    metrics = model.val(data=yaml_path, imgsz=960)
    summary = {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_ap50": [round(float(x), 4) for x in metrics.box.ap50],
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    print("METRICS_JSON:", json.dumps(summary), flush=True)

    best = YOLO("/content/work/runs_v3/ui_privacy_v3/weights/best.pt")
    best.export(format="onnx", imgsz=960, opset=12, simplify=True)
    run("cp /content/work/runs_v3/ui_privacy_v3/weights/best.onnx /content/ui_privacy_v3.onnx && ls -lh /content/ui_privacy_v3.onnx")
    print("ALL_DONE_V3_READY", flush=True)


if __name__ == "__main__":
    main()
