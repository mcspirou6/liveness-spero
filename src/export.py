"""E5: export the trained PyTorch model to ONNX and TFLite (for the Flutter demo app)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from .common import DEFAULT_RESULTS_DIR, CLASSES, ensure_dir, save_json
from .data import IMAGENET_MEAN, IMAGENET_STD
from .evaluate import load_checkpoint


def _size_mb(path: Path) -> float | None:
    if path.exists():
        return round(path.stat().st_size / (1024 * 1024), 2)
    return None


def main():
    parser = argparse.ArgumentParser(description="Export checkpoint to ONNX and TFLite.")
    parser.add_argument("--ckpt", default=str(DEFAULT_RESULTS_DIR / "best.pt"))
    parser.add_argument("--out", default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    ckpt, model = load_checkpoint(args.ckpt, torch.device("cpu"))
    img_size = int(ckpt["img_size"])
    model = model.eval()
    dummy = torch.randn(1, 3, img_size, img_size)

    status = {
        "status": "ok",
        "arch": ckpt["arch"],
        "img_size": img_size,
        "input_shape_nchw": [1, 3, img_size, img_size],
        "classes": CLASSES,
        "onnx": {"ok": False},
        "tflite": {"ok": False},
    }

    onnx_path = out_dir / "model.onnx"
    try:
        torch.onnx.export(
            model, dummy, str(onnx_path), opset_version=13,
            input_names=["input"], output_names=["logits"], dynamo=False,
        )
        status["onnx"] = {"ok": True, "path": onnx_path.name, "size_mb": _size_mb(onnx_path)}
        print(f"[export] ONNX ok: {onnx_path} ({status['onnx']['size_mb']} MB)")
    except Exception as exc:
        status["onnx"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        print(f"[export] ONNX failed: {exc}")

    tflite_path = out_dir / "model.tflite"
    try:
        try:
            import ai_edge_torch as edge_lib
        except ImportError:
            import litert_torch as edge_lib

        edge = edge_lib.convert(model, (dummy,))
        edge.export(str(tflite_path))
        status["tflite"] = {"ok": True, "path": tflite_path.name, "size_mb": _size_mb(tflite_path)}
        print(f"[export] TFLite ok: {tflite_path} ({status['tflite']['size_mb']} MB)")
    except Exception as exc:
        status["tflite"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                            "hint": "pip install ai-edge-torch (or litert-torch) in a separate environment. ONNX is still available."}
        print(f"[export] TFLite failed: {exc}")

    save_json(status, out_dir / "export_status.json")
    save_json(
        {
            "arch": ckpt["arch"],
            "img_size": img_size,
            "classes": CLASSES,
            "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
            "output": "logits [real, spoof]; apply softmax",
            "tflite_layout": "ai-edge-torch exports NHWC [1, img_size, img_size, 3] by default; check tensor shape in the app",
            "onnx_layout": "NCHW [1, 3, img_size, img_size]",
        },
        out_dir / "model_meta.json",
    )
    print("[export] done")


if __name__ == "__main__":
    main()
