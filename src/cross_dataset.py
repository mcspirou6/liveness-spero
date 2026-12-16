"""E2: cross-dataset evaluation on a second, unseen dataset (images and/or videos)."""

from __future__ import annotations

import argparse
import time
from collections import Counter

import torch
from torch.utils.data import DataLoader

from .common import DEFAULT_RESULTS_DIR, ensure_dir, get_device, save_json
from .data import GenericFaceDataset, build_transform, discover_generic
from .evaluate import load_checkpoint, plot_roc
from .metrics import compute_metrics
from .train import evaluate_loader


def main():
    parser = argparse.ArgumentParser(description="Evaluate a LCC-FASD checkpoint on an unseen dataset.")
    parser.add_argument("--data-root", default=None, help="Root folder of the second dataset")
    parser.add_argument("--ckpt", default=str(DEFAULT_RESULTS_DIR / "best.pt"))
    parser.add_argument("--out", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--split", default="auto", help="auto | test | all | train | val")
    parser.add_argument("--max-per-class", type=int, default=300)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    out_dir = ensure_dir(args.out)
    if not args.data_root:
        save_json({"status": "skipped", "reason": "no second dataset attached"}, out_dir / "cross_dataset.json")
        print("[cross] skipped: no second dataset")
        return

    items = discover_generic(args.data_root, split=args.split, max_per_class=args.max_per_class)
    counts = Counter(y for _, y, _ in items)
    n_real, n_spoof = int(counts.get(0, 0)), int(counts.get(1, 0))
    if n_real == 0 or n_spoof == 0:
        payload = {"status": "skipped", "root": str(args.data_root),
                   "reason": f"no labelled real/spoof items found (real={n_real}, spoof={n_spoof})"}
        save_json(payload, out_dir / "cross_dataset.json")
        print(f"[cross] skipped: {payload['reason']}")
        return

    dirs = Counter()
    n_videos = 0
    for p, y, frac in items:
        if frac is not None:
            n_videos += 1
        dirs[p.parent.name] += 1
    print(f"[cross] root={args.data_root} split={args.split} real={n_real} spoof={n_spoof} videos={n_videos}")

    device = get_device()
    ckpt, model = load_checkpoint(args.ckpt, device)
    ds = GenericFaceDataset(items, transform=build_transform(int(ckpt["img_size"]), train=False))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=(device.type == "cuda"))
    t0 = time.time()
    labels, scores, _ = evaluate_loader(model, loader, device)
    metrics = compute_metrics(labels, scores, threshold=0.5)
    payload = {
        "status": "ok",
        "root": str(args.data_root),
        "split": args.split,
        "n_real": n_real,
        "n_spoof": n_spoof,
        "n_videos": n_videos,
        "max_per_class": args.max_per_class,
        "video_sampling": "one mid-frame per video" if n_videos else "none",
        "top_dirs": dict(dirs.most_common(10)),
        "metrics": metrics,
        "seconds": round(time.time() - t0, 1),
    }
    save_json(payload, out_dir / "cross_dataset.json")
    plot_roc(labels, scores, out_dir / "figures" / "cross_roc.png",
             "Cross-dataset evaluation (unseen domain)", metrics["auc"])
    print(f"[cross] ACER={metrics['acer']:.4f} APCER={metrics['apcer']:.4f} "
          f"BPCER={metrics['bpcer']:.4f} AUC={metrics['auc']:.4f} EER={metrics['eer']:.4f}")


if __name__ == "__main__":
    main()
