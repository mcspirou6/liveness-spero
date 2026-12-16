"""E1 test evaluation + E3 compression robustness on LCC-FASD."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import DEFAULT_RESULTS_DIR, ensure_dir, get_device, save_json
from .data import CORRUPTIONS, CorruptedDataset, LCCFASDDataset, build_transform
from .metrics import compute_metrics, roc_points
from .models import build_model, count_parameters
from .train import evaluate_loader


def load_checkpoint(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["arch"], num_classes=2, pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return ckpt, model


def plot_roc(labels, scores, path: Path, title: str, auc_value: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr = roc_points(labels, scores)
    fig, ax = plt.subplots(figsize=(5.2, 4.8), dpi=130)
    ax.plot(fpr, tpr, lw=2.0, label=f"AUC = {auc_value:.3f}")
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="gray")
    ax.set_xlabel("BPCER (false spoof rate on real faces)")
    ax.set_ylabel("APCER (attacks accepted as real)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    ensure_dir(path.parent)
    fig.savefig(path)
    plt.close(fig)


def plot_robustness(rows, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [r["condition"] for r in rows]
    acer = [r["acer"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=130)
    bars = ax.bar(names, acer, color="#1b3a5c")
    ax.set_ylabel("ACER (lower is better)")
    ax.set_title("Robustness to mobile-style corruptions (LCC-FASD test)")
    ax.set_ylim(0, max(0.05, min(1.0, max(acer) * 1.25 + 0.02)))
    for b, v in zip(bars, acer):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    ensure_dir(path.parent)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate checkpoint on LCC-FASD test and corruption robustness.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--ckpt", default=str(DEFAULT_RESULTS_DIR / "best.pt"))
    parser.add_argument("--out", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-test", type=int, default=None, help="Max images per class on test (smoke tests only)")
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--corruptions", default=",".join(CORRUPTIONS))
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    device = get_device()
    ckpt, model = load_checkpoint(args.ckpt, device)
    img_size = int(ckpt["img_size"])
    eval_tf = build_transform(img_size, train=False)
    print(f"[evaluate] device={device} arch={ckpt['arch']} epoch={ckpt.get('epoch')} img_size={img_size}")

    if not args.skip_test:
        test_ds = LCCFASDDataset(args.data_root, "test", transform=eval_tf, max_per_class=args.max_test)
        print(f"[evaluate] test set: {len(test_ds)} images {test_ds.class_counts()}")
        loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                            pin_memory=(device.type == "cuda"))
        t0 = time.time()
        labels, scores, _ = evaluate_loader(model, loader, device)
        metrics = compute_metrics(labels, scores, threshold=0.5)
        payload = {
            "status": "ok",
            "dataset": "LCC-FASD evaluation",
            "split": "test",
            "arch": ckpt["arch"],
            "params": count_parameters(model),
            "epoch": ckpt.get("epoch"),
            "val_metrics": ckpt.get("val_metrics"),
            "metrics": metrics,
            "seconds": round(time.time() - t0, 1),
        }
        save_json(payload, out_dir / "test_metrics.json")
        plot_roc(labels, scores, out_dir / "figures" / "roc_curve.png",
                 f"LCC-FASD test - {ckpt['arch']}", metrics["auc"])
        print(f"[evaluate] TEST ACER={metrics['acer']:.4f} APCER={metrics['apcer']:.4f} "
              f"BPCER={metrics['bpcer']:.4f} AUC={metrics['auc']:.4f} EER={metrics['eer']:.4f}")

    if not args.skip_robustness:
        corruptions = [c.strip() for c in args.corruptions.split(",") if c.strip()]
        base = LCCFASDDataset(args.data_root, "test", transform=None, max_per_class=args.max_test)
        base_counts = base.class_counts()
        rows = []
        for corr in corruptions:
            t0 = time.time()
            ds = CorruptedDataset(base, corr, transform=eval_tf)
            loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                                pin_memory=(device.type == "cuda"))
            labels, scores, _ = evaluate_loader(model, loader, device)
            m = compute_metrics(labels, scores, threshold=0.5)
            rows.append({
                "condition": corr,
                "acer": m["acer"],
                "apcer": m["apcer"],
                "bpcer": m["bpcer"],
                "auc": m["auc"],
                "eer": m["eer"],
                "seconds": round(time.time() - t0, 1),
            })
            print(f"[evaluate] corruption={corr:<10} ACER={m['acer']:.4f} APCER={m['apcer']:.4f} "
                  f"BPCER={m['bpcer']:.4f} AUC={m['auc']:.4f} ({rows[-1]['seconds']}s)")
        save_json({"status": "ok", "dataset": "LCC-FASD test", "arch": ckpt["arch"],
                   "n_real": base_counts["real"], "n_spoof": base_counts["spoof"], "conditions": rows},
                  out_dir / "robustness.json")
        plot_robustness(rows, out_dir / "figures" / "robustness.png")
        print("[evaluate] robustness done")


if __name__ == "__main__":
    main()
