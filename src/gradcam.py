"""E4: Grad-CAM explainability and qualitative error analysis on LCC-FASD test."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from .common import CLASSES, DEFAULT_RESULTS_DIR, ensure_dir, get_device, save_json
from .data import LCCFASDDataset, build_transform
from .evaluate import load_checkpoint


class GradCAM:
    def __init__(self, model: nn.Module):
        self.model = model
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        if not convs:
            raise RuntimeError("No Conv2d layer found for Grad-CAM")
        self.target = convs[-1]
        self.activations = None
        self.gradients = None
        self.target.register_forward_hook(self._forward_hook)
        self.target.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        probs = torch.softmax(logits.float(), dim=1)[0].detach().cpu().numpy()
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[0, class_idx].backward()
        acts = self.activations[0]
        grads = self.gradients[0]
        weights = grads.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=0))
        cam = cam - cam.min()
        cam = cam / cam.max().clamp(min=1e-8)
        return cam.detach().cpu().numpy(), probs, class_idx


def _overlay(pil_img: Image.Image, cam: np.ndarray, size: int = 224, alpha: float = 0.45) -> np.ndarray:
    import cv2
    from matplotlib import colormaps

    img = np.asarray(pil_img.resize((size, size)), dtype=np.float32) / 255.0
    cam_r = cv2.resize(cam.astype(np.float32), (size, size), interpolation=cv2.INTER_LINEAR)
    heat = colormaps["jet"](cam_r)[..., :3].astype(np.float32)
    out = (1.0 - alpha) * img + alpha * heat
    return np.clip(out, 0.0, 1.0)


def main():
    parser = argparse.ArgumentParser(description="Grad-CAM + error analysis.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--ckpt", default=str(DEFAULT_RESULTS_DIR / "best.pt"))
    parser.add_argument("--out", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--max-scan", type=int, default=400)
    parser.add_argument("--n-samples", type=int, default=4)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    device = get_device()
    ckpt, model = load_checkpoint(args.ckpt, device)
    img_size = int(ckpt["img_size"])
    eval_tf = build_transform(img_size, train=False)

    raw_ds = LCCFASDDataset(args.data_root, "test", transform=None)
    n_scan = min(len(raw_ds), args.max_scan)
    print(f"[gradcam] test items={len(raw_ds)} scanning={n_scan}")

    errors, correct_real, correct_spoof = [], [], []
    batch_tensors, batch_meta = [], []

    def flush():
        if not batch_tensors:
            return
        x = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(x).float(), dim=1)[:, 1].detach().cpu().numpy()
        for (idx, label), score in zip(batch_meta, probs):
            pred = 1 if score >= 0.5 else 0
            rec = {"index": idx, "label": int(label), "pred": int(pred), "score": round(float(score), 4)}
            if pred != label:
                errors.append(rec)
            elif label == 0:
                correct_real.append(rec)
            else:
                correct_spoof.append(rec)
        batch_tensors.clear()
        batch_meta.clear()

    for i in range(n_scan):
        img, label, _ = raw_ds[i]
        batch_tensors.append(eval_tf(img))
        batch_meta.append((i, label))
        if len(batch_tensors) >= 64:
            flush()
    flush()

    errors_sorted = sorted(errors, key=lambda r: -abs(r["score"] - 0.5))
    save_json(
        {
            "status": "ok",
            "scanned": n_scan,
            "errors_found": len(errors),
            "error_rate_on_scan": round(len(errors) / max(n_scan, 1), 4),
            "top_errors": [
                {**e, "path": raw_ds.items[e["index"]][0].name} for e in errors_sorted[:15]
            ],
        },
        out_dir / "error_analysis.json",
    )

    chosen = list(errors_sorted[:2])
    used = {c["index"] for c in chosen}

    def add_first(pool) -> bool:
        for rec in pool:
            if rec["index"] not in used and len(chosen) < args.n_samples:
                chosen.append(rec)
                used.add(rec["index"])
                return True
        return False

    min_each = 2 if args.n_samples >= 4 else 1
    for label, pool in ((0, correct_real), (1, correct_spoof)):
        while sum(1 for c in chosen if c["label"] == label) < min_each and len(chosen) < args.n_samples:
            if not add_first(pool):
                break
    for pool in (errors_sorted, correct_real, correct_spoof):
        while len(chosen) < args.n_samples and add_first(pool):
            pass
    chosen = chosen[: args.n_samples]

    cam_engine = GradCAM(model)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = []
    fig, axes = plt.subplots(len(chosen), 2, figsize=(6.4, 3.0 * len(chosen)), dpi=130)
    if len(chosen) == 1:
        axes = np.expand_dims(axes, 0)
    for row, rec in enumerate(chosen):
        img, label, path = raw_ds[rec["index"]]
        x = eval_tf(img).unsqueeze(0).to(device)
        cam, probs, pred = cam_engine(x, class_idx=rec["pred"])
        flag = " [ERROR]" if rec["pred"] != label else ""
        axes[row, 0].imshow(img.convert("RGB"), cmap=None)
        axes[row, 0].set_title(f"true={CLASSES[label]} | pred={CLASSES[pred]} | p(spoof)={probs[1]:.3f}{flag}", fontsize=8.5)
        axes[row, 1].imshow(_overlay(img, cam, size=224))
        axes[row, 1].set_title("Grad-CAM", fontsize=9)
        for c in range(2):
            axes[row, c].axis("off")
        items.append({"path": Path(path).name, "true": CLASSES[label], "pred": CLASSES[pred],
                      "p_spoof": round(float(probs[1]), 4), "error": rec["pred"] != label})
    fig.tight_layout()
    ensure_dir(out_dir / "figures")
    fig.savefig(out_dir / "figures" / "gradcam.png")
    plt.close(fig)
    save_json({"status": "ok", "items": items}, out_dir / "gradcam.json")
    print(f"[gradcam] saved {out_dir / 'figures' / 'gradcam.png'} ({len(items)} samples)")


if __name__ == "__main__":
    main()
