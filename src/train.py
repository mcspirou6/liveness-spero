"""E1: train MobileNetV3 (small/large) on LCC-FASD and keep the best checkpoint on dev ACER."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .common import (
    CLASSES,
    DEFAULT_RESULTS_DIR,
    ensure_dir,
    env_info,
    get_device,
    load_json,
    read_config,
    save_json,
    seed_everything,
)
from .data import IMAGENET_MEAN, IMAGENET_STD, LCCFASDDataset, build_transform
from .metrics import compute_metrics
from .models import build_model, count_parameters


def evaluate_loader(model, loader, device, criterion=None):
    model.eval()
    labels, scores = [], []
    loss_sum, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            x, y, _ = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            logits = model(x)
            if criterion is not None:
                loss_sum += float(criterion(logits, y).item()) * len(y)
                n += len(y)
            prob = torch.softmax(logits.float(), dim=1)[:, 1]
            scores.extend(prob.detach().cpu().numpy().tolist())
            labels.extend(y.detach().cpu().numpy().tolist())
    mean_loss = loss_sum / max(n, 1) if criterion is not None else float("nan")
    return labels, scores, mean_loss


def main():
    parser = argparse.ArgumentParser(description="Train a lightweight face anti-spoofing model on LCC-FASD.")
    parser.add_argument("--data-root", required=True, help="Folder containing LCC_FASD_training / _development / _evaluation")
    parser.add_argument("--config", default="configs/mobilenetv3_small.json")
    parser.add_argument("--out", default=str(DEFAULT_RESULTS_DIR))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--arch", default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Max images per class (smoke tests only)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    cfg = {
        "arch": "mobilenet_v3_small",
        "img_size": 128,
        "epochs": 12,
        "batch_size": 64,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.1,
        "patience": 4,
        "class_weights": True,
        "pretrained": True,
        "seed": 42,
    }
    try:
        file_cfg = read_config(args.config)
        cfg.update(file_cfg)
    except Exception as exc:  # config optional
        print(f"[train] could not read config {args.config}: {exc}; using defaults")
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["lr"] = args.lr
    if args.arch is not None:
        cfg["arch"] = args.arch
    if args.img_size is not None:
        cfg["img_size"] = args.img_size
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.no_pretrained:
        cfg["pretrained"] = False

    seed = int(cfg["seed"])
    seed_everything(seed)
    device = get_device()
    out_dir = ensure_dir(args.out)
    print(f"[train] device={device} config={json.dumps(cfg)}")

    img_size = int(cfg["img_size"])
    train_ds = LCCFASDDataset(args.data_root, "train", transform=build_transform(img_size, train=True),
                              max_per_class=args.limit, seed=seed)
    val_ds = LCCFASDDataset(args.data_root, "dev", transform=build_transform(img_size, train=False),
                            max_per_class=args.limit, seed=seed)
    counts = train_ds.class_counts()
    print(f"[train] train={len(train_ds)} {counts} | dev={len(val_ds)} {val_ds.class_counts()}")
    if counts["real"] == 0 or counts["spoof"] == 0:
        raise RuntimeError(f"Training split needs both classes, got {counts}")

    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=args.workers,
                              pin_memory=(device.type == "cuda"), drop_last=False, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=args.workers,
                            pin_memory=(device.type == "cuda"), persistent_workers=args.workers > 0)

    pretrained = bool(cfg["pretrained"])
    try:
        model = build_model(cfg["arch"], num_classes=2, pretrained=pretrained)
    except Exception as exc:
        if not pretrained:
            raise
        print(f"[train] WARNING: pretrained weights unavailable ({exc}); training from scratch")
        pretrained = False
        model = build_model(cfg["arch"], num_classes=2, pretrained=False)
    model = model.to(device)
    print(f"[train] arch={cfg['arch']} params={count_parameters(model):,} pretrained={pretrained}")

    if cfg.get("class_weights", True):
        n_total = counts["real"] + counts["spoof"]
        w = torch.tensor([n_total / (2.0 * counts["real"]), n_total / (2.0 * counts["spoof"])], dtype=torch.float32, device=device)
    else:
        w = None
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=float(cfg["label_smoothing"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(cfg["epochs"])), eta_min=1e-6)

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_acer = float("inf")
    best_loss = float("inf")
    best_epoch = 0
    patience = int(cfg["patience"])
    bad_epochs = 0
    history = []
    ckpt_path = out_dir / "best.pt"
    t_start = time.time()

    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        running_loss, seen = 0.0, 0
        t0 = time.time()
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(y)
            seen += len(y)
        scheduler.step()

        val_labels, val_scores, val_loss = evaluate_loader(model, val_loader, device, criterion)
        val_metrics = compute_metrics(val_labels, val_scores, threshold=0.5)
        train_loss = running_loss / max(seen, 1)
        dt = time.time() - t0
        history.append({
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_loss, 4),
            "val_loss": round(float(val_loss), 4),
            "val_acer": val_metrics["acer"],
            "val_auc": val_metrics["auc"],
            "val_eer": val_metrics["eer"],
            "seconds": round(dt, 1),
        })
        print(
            f"[train] epoch {epoch}/{cfg['epochs']} train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_ACER={val_metrics['acer']:.4f} val_AUC={val_metrics['auc']:.4f} ({dt:.1f}s)"
        )

        improved = (val_metrics["acer"] < best_acer - 1e-9) or (
            abs(val_metrics["acer"] - best_acer) <= 1e-9 and val_loss < best_loss - 1e-9
        )
        if improved:
            best_acer = val_metrics["acer"]
            best_loss = float(val_loss)
            best_epoch = epoch
            bad_epochs = 0
            torch.save(
                {
                    "arch": cfg["arch"],
                    "img_size": img_size,
                    "num_classes": 2,
                    "classes": CLASSES,
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                    "val_loss": round(float(val_loss), 4),
                    "config": cfg,
                    "seed": seed,
                    "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
                    "pretrained": pretrained,
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[train] early stopping at epoch {epoch} (no dev ACER improvement for {patience} epochs)")
                break

    summary = {
        "status": "ok",
        "arch": cfg["arch"],
        "params": count_parameters(model),
        "pretrained": pretrained,
        "best_epoch": best_epoch,
        "best_val_acer": best_acer,
        "best_val_loss": round(best_loss, 4),
        "epochs_run": len(history),
        "train_counts": counts,
        "dev_counts": val_ds.class_counts(),
        "total_seconds": round(time.time() - t_start, 1),
        "config": cfg,
        "env": env_info(),
    }
    save_json(history, out_dir / "history.json")
    save_json(summary, out_dir / "train_summary.json")
    print(f"[train] done. best epoch={best_epoch} val_ACER={best_acer:.4f} saved={ckpt_path}")


if __name__ == "__main__":
    main()
