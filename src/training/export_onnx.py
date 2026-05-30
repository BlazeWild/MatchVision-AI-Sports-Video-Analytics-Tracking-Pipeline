"""Export trained YOLO weights to ONNX and optionally quantize."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.common.logging_utils import configure_logging

LOGGER = logging.getLogger(__name__)

try:
    from ultralytics import YOLO
except ImportError:  # pragma: no cover
    YOLO = None

try:
    from onnxruntime.quantization import QuantType, quantize_dynamic
except ImportError:  # pragma: no cover
    QuantType = None
    quantize_dynamic = None


def export_onnx(weights_path: str, imgsz: int, opset: int = 12, simplify: bool = True) -> Path:
    if YOLO is None:
        raise ImportError("ultralytics is required for ONNX export")

    model = YOLO(weights_path)
    output_path = model.export(format="onnx", imgsz=imgsz, opset=opset, simplify=simplify)
    return Path(output_path)


def quantize_int8(onnx_path: Path, output_path: Path) -> None:
    if quantize_dynamic is None:
        raise ImportError("onnxruntime quantization extra is required for INT8 export")

    quantize_dynamic(
        model_input=str(onnx_path),
        model_output=str(output_path),
        weight_type=QuantType.QUInt8,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO weights to ONNX")
    parser.add_argument("--weights", required=True, help="Input .pt weights path")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size for export")
    parser.add_argument("--output-dir", default="weights", help="Output directory")
    parser.add_argument("--int8", action="store_true", help="Also export INT8 quantized ONNX")
    args = parser.parse_args()

    configure_logging()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = export_onnx(args.weights, args.imgsz)
    target_fp32 = output_dir / f"{Path(args.weights).stem}_fp32.onnx"
    fp32_path.replace(target_fp32)
    LOGGER.info("Exported FP32 ONNX to %s", target_fp32)

    if args.int8:
        target_int8 = output_dir / f"{Path(args.weights).stem}_int8.onnx"
        quantize_int8(target_fp32, target_int8)
        LOGGER.info("Exported INT8 ONNX to %s", target_int8)


if __name__ == "__main__":
    main()
