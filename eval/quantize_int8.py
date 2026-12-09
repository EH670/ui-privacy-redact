"""Static full-activation INT8 quantization CLI for ui-privacy-redact YOLO11 ONNX models.

Uses ONNX Runtime QOperator format (U8S8 per-channel symmetric weights, asymmetric uint8
activations) across backbone + neck (including Sigmoid/Mul/Stem) while protecting the YOLO11
Detect head (`/model.23/*`) and C2PSA attention (`/model.10/*` MatMul/Softmax) in FP32.

Usage:
    python -m eval.quantize_int8 \
      --input models/ui_privacy_v6_n.onnx \
      --output models/ui_privacy_v6_n_int8.onnx \
      --calib-dir output/v6_smoke/images output/dataset_v2_sample100/images \
      --method percentile
"""

from __future__ import annotations

import argparse
import hashlib
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import version_converter
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from sdk.detector import _letterbox


def collect_images(dirs: list[Path], max_count: int) -> list[Path]:
    imgs: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            continue
        files = sorted(
            p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg")
        )
        imgs.extend(files)
        if len(imgs) >= max_count:
            break
    if len(imgs) > max_count:
        step = len(imgs) / max_count
        imgs = [imgs[int(i * step)] for i in range(max_count)]
    return imgs


class UIImageCalibReader(CalibrationDataReader):
    def __init__(self, paths: list[Path], input_name: str = "images", imgsz: int = 960):
        self.paths = paths
        self.input_name = input_name
        self.imgsz = imgsz
        self._iter = iter(self.paths)

    def get_next(self) -> dict[str, np.ndarray] | None:
        p = next(self._iter, None)
        if p is None:
            return None
        img = Image.open(p).convert("RGB")
        tensor = _letterbox(img, target=self.imgsz)[0]
        if tensor.ndim == 3:
            tensor = np.expand_dims(tensor, 0)
        return {self.input_name: np.ascontiguousarray(tensor, dtype=np.float32)}

    def rewind(self) -> None:
        self._iter = iter(self.paths)


def quantize_model(
    input_path: Path,
    output_path: Path,
    calib_images: list[Path],
    method: str = "percentile",
    percentile: float = 99.99,
    imgsz: int = 960,
) -> Path:
    if not calib_images:
        raise ValueError("No calibration images found.")

    with tempfile.TemporaryDirectory(prefix="uiprivacy_quant_") as tmp:
        tmp_dir = Path(tmp)
        model = onnx.load(str(input_path))
        if model.opset_import[0].version < 13:
            model = version_converter.convert_version(model, 13)
        op13_path = tmp_dir / "op13.onnx"
        prep_path = tmp_dir / "prep.onnx"
        onnx.save(model, str(op13_path))

        quant_pre_process(
            input_model_path=str(op13_path),
            output_model_path=str(prep_path),
            skip_optimization=False,
            skip_onnx_shape=False,
            skip_symbolic_shape=False,
            auto_merge=True,
        )

        pm = onnx.load(str(prep_path))
        exclude_nodes = [n.name for n in pm.graph.node if "/model.23/" in n.name] + [
            n.name
            for n in pm.graph.node
            if "/model.10/" in n.name and n.op_type in ("MatMul", "Softmax", "Div", "Transpose")
        ]

        calib_method = (
            CalibrationMethod.Percentile if method == "percentile" else CalibrationMethod.MinMax
        )
        extra: dict[str, object] = {
            "ActivationSymmetric": False,
            "WeightSymmetric": True,
        }
        if calib_method == CalibrationMethod.Percentile:
            extra["CalibPercentile"] = percentile

        output_path.parent.mkdir(parents=True, exist_ok=True)
        quantize_static(
            model_input=str(prep_path),
            model_output=str(output_path),
            calibration_data_reader=UIImageCalibReader(calib_images, imgsz=imgsz),
            quant_format=QuantFormat.QOperator,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=False,
            calibrate_method=calib_method,
            op_types_to_quantize=None,
            nodes_to_exclude=exclude_nodes,
            extra_options=extra,
        )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Static INT8 QOperator quantizer for ui-privacy-redact.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--calib-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--max-calib", type=int, default=96)
    parser.add_argument("--method", choices=["minmax", "percentile"], default="percentile")
    parser.add_argument("--percentile", type=float, default=99.99)
    parser.add_argument("--imgsz", type=int, default=960)
    args = parser.parse_args()

    imgs = collect_images(args.calib_dir, args.max_calib)
    t0 = time.perf_counter()
    quantize_model(args.input, args.output, imgs, args.method, args.percentile, args.imgsz)
    dt = time.perf_counter() - t0
    sha = hashlib.sha256(args.output.read_bytes()).hexdigest()
    mb = args.output.stat().st_size / (1024 * 1024)
    print(f"Saved {args.output} ({mb:.2f} MB) in {dt:.1f}s | calib={len(imgs)} | sha256={sha}")


if __name__ == "__main__":
    main()
