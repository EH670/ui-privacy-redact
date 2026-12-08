"""Parameterized remote Colab CLI training script for ui-privacy-redact.

Reads configuration via environment variables (passed via `colab exec --env KEY=VAL`):
    TAG=v4               Output suffix (produces /content/ui_privacy_<TAG>.onnx)
    BASE_MODEL=yolo11n.pt
    COUNT=3600
    EPOCHS=55
    IMGSZ=960
    SEED=4026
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
    tag = os.environ.get("TAG", "v4")
    base_model = os.environ.get("BASE_MODEL", "yolo11n.pt")
    count = int(os.environ.get("COUNT", "3600"))
    epochs = int(os.environ.get("EPOCHS", "55"))
    imgsz = int(os.environ.get("IMGSZ", "960"))
    seed = int(os.environ.get("SEED", "4026"))
    tar_path = os.environ.get("TAR_PATH", "/content/synth.tar.gz")

    print(
        f"CONFIG: tag={tag} model={base_model} count={count} epochs={epochs} imgsz={imgsz} seed={seed}",
        flush=True,
    )

    os.makedirs("/content/work", exist_ok=True)
    os.chdir("/content/work")

    run("nvidia-smi --query-gpu=name,memory.total --format=csv")

    shutil.rmtree("/content/work/synth", ignore_errors=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall("/content/work")

    if not os.path.exists("/usr/share/fonts/opentype/noto"):
        run("apt-get update -qq && apt-get install -y -qq fonts-noto-cjk >/dev/null")
    missing = [p for p in ("playwright", "ultralytics", "onnx", "onnxslim") if not importlib.util.find_spec(p)]
    if missing:
        run("pip install -q " + " ".join(missing))
    if not os.path.exists("/root/.cache/ms-playwright"):
        run("playwright install chromium && playwright install-deps chromium >/dev/null")

    ds_dir = f"/content/work/dataset_{tag}"
    runs_dir = f"/content/work/runs_{tag}"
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
    if "11s" in base_model:
        batch_size = 24 if vram_gb >= 32 else (16 if vram_gb >= 20 else 8)
    else:
        batch_size = 32 if vram_gb >= 32 else 16
    print(f"Detected VRAM: {vram_gb:.1f} GB -> batch={batch_size}", flush=True)

    model = YOLO(base_model)
    model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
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
        "count": count,
        "imgsz": imgsz,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "per_class_ap50": [round(float(x), 4) for x in metrics.box.ap50],
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    print("METRICS_JSON:", json.dumps(summary), flush=True)

    best_pt = f"{runs_dir}/ui_privacy_{tag}/weights/best.pt"
    best = YOLO(best_pt)
    best.export(format="onnx", imgsz=imgsz, opset=12, simplify=True)
    out_onnx = f"/content/ui_privacy_{tag}.onnx"
    run(f"cp {runs_dir}/ui_privacy_{tag}/weights/best.onnx {out_onnx} && ls -lh {out_onnx}")
    print(f"ALL_DONE_{tag.upper()}_READY", flush=True)


if __name__ == "__main__":
    main()
