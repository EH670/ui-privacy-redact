"""Build a lossless v2 Colab .ipynb with SHA256-verified embedded synth/ code."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for p in sorted((ROOT / "synth").glob("*.py")):
            tf.add(p, arcname=p.relative_to(ROOT).as_posix())
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(raw).decode("ascii")

    cell1_code = f'''import base64, hashlib, importlib.util, io, json, os, shutil, subprocess, tarfile, time

t0 = time.time()
B64_SYNTH = "{b64}"
EXPECTED_SHA256 = "{sha}"

raw = base64.b64decode(B64_SYNTH)
actual_sha = hashlib.sha256(raw).hexdigest()
assert actual_sha == EXPECTED_SHA256, f"SHA mismatch: {{actual_sha}} != {{EXPECTED_SHA256}}"

os.makedirs("/content/work", exist_ok=True)
os.chdir("/content/work")
shutil.rmtree("/content/work/synth", ignore_errors=True)
with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
    tf.extractall("/content/work")

def run(cmd):
    print(">>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)

run("nvidia-smi --query-gpu=name,memory.total --format=csv")

if not os.path.exists("/usr/share/fonts/opentype/noto"):
    run("apt-get update -qq && apt-get install -y -qq fonts-noto-cjk >/dev/null")
missing = [p for p in ("playwright", "ultralytics", "onnx", "onnxslim") if not importlib.util.find_spec(p)]
if missing:
    run("pip install -q " + " ".join(missing))
if not os.path.exists("/root/.cache/ms-playwright"):
    run("playwright install chromium && playwright install-deps chromium >/dev/null")

run("rm -rf /content/work/dataset_v2 /content/work/runs_v2")
workers = min(4, max(2, os.cpu_count() or 2))
run(f"python -m synth.generate --count 2000 --out /content/work/dataset_v2 --format jpg --preview-count 0 --workers {{workers}}")

yaml_path = "/content/work/dataset_v2/data.yaml"
txt = open(yaml_path, encoding="utf-8").read().replace("path: .", "path: /content/work/dataset_v2")
open(yaml_path, "w", encoding="utf-8").write(txt)
print(txt, flush=True)

from ultralytics import YOLO
model = YOLO("yolo11n.pt")
model.train(
    data=yaml_path,
    epochs=50,
    imgsz=960,
    batch=16,
    patience=15,
    mosaic=0.5,
    scale=0.35,
    fliplr=0.2,
    project="/content/work/runs_v2",
    name="ui_privacy_v2",
    exist_ok=True,
    verbose=False,
)
metrics = model.val(data=yaml_path, imgsz=960)
summary = {{
    "mAP50": round(float(metrics.box.map50), 4),
    "mAP50_95": round(float(metrics.box.map), 4),
    "precision": round(float(metrics.box.mp), 4),
    "recall": round(float(metrics.box.mr), 4),
    "per_class_ap50": [round(float(x), 4) for x in metrics.box.ap50],
    "elapsed_min": round((time.time() - t0) / 60.0, 2),
}}
print("METRICS_JSON:", json.dumps(summary), flush=True)

best = YOLO("/content/work/runs_v2/ui_privacy_v2/weights/best.pt")
best.export(format="onnx", imgsz=960, opset=12, simplify=True)
run("cp /content/work/runs_v2/ui_privacy_v2/weights/best.onnx /content/ui_privacy_v2.onnx && ls -lh /content/ui_privacy_v2.onnx")
print("ALL_DONE_V2_READY", flush=True)
'''

    cell2_code = '''from google.colab import files
files.download("/content/ui_privacy_v2.onnx")
'''

    nb = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [ln + "\n" for ln in cell1_code.splitlines()],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [ln + "\n" for ln in cell2_code.splitlines()],
            },
        ],
    }

    out_path = ROOT / "colab" / "ui_privacy_v2_train.ipynb"
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Built {out_path} ({out_path.stat().st_size} bytes, sha256={sha[:16]})")


if __name__ == "__main__":
    main()
