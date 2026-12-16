"""Run the trained checkpoint on one or more images (smoke test / demo).

This is not a face detector: crop or frame the face before testing, as in the
training data. The model was trained on LCC-FASD and is close to chance on
CASIA-FASD, so a single-image result is only a sanity check.
"""

from __future__ import annotations

import argparse
import json

import torch
from PIL import Image, ImageOps

from .common import CLASSES, DEFAULT_RESULTS_DIR
from .data import build_transform
from .evaluate import load_checkpoint


def predict_image(model, image_path, img_size: int, device, threshold: float = 0.5) -> dict:
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        tensor = build_transform(img_size, train=False)(im).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu()
    p_spoof = float(probs[1])
    return {
        "image": str(image_path),
        "label": CLASSES[int(p_spoof >= threshold)],
        "p_real": round(float(probs[0]), 4),
        "p_spoof": round(p_spoof, 4),
        "threshold": threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict LIVE/SPOOF on one or more images.")
    parser.add_argument("--image", nargs="+", required=True, help="Image path(s)")
    parser.add_argument("--ckpt", default=str(DEFAULT_RESULTS_DIR / "best.pt"))
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold on p(spoof)")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of one line per image")
    args = parser.parse_args()

    device = torch.device("cpu")
    ckpt, model = load_checkpoint(args.ckpt, device)
    img_size = int(ckpt["img_size"])

    rows = []
    for image_path in args.image:
        row = predict_image(model, image_path, img_size, device, args.threshold)
        rows.append(row)
        if not args.json:
            print(f"{row['image']}: p(spoof)={row['p_spoof']:.4f} -> {row['label'].upper()}")
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
