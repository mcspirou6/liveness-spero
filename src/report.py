"""Aggregate result JSON files into SUMMARY.md and inject the results block into README.md."""

from __future__ import annotations

import argparse
from pathlib import Path

from .common import PROJECT_ROOT, load_json, now_iso, save_json


def f4(value) -> str:
    try:
        v = float(value)
        if v != v:  # NaN
            return "n/a"
        return f"{v:.4f}"
    except (TypeError, ValueError):
        return "n/a"


def build_block(out_dir: Path) -> str:
    lines: list[str] = []
    lines.append(f"_Auto-generated on {now_iso()} from `results/*.json`. Do not edit by hand._")
    lines.append("")

    train = load_json(out_dir / "train_summary.json")
    test = load_json(out_dir / "test_metrics.json")
    rob = load_json(out_dir / "robustness.json")
    cross = load_json(out_dir / "cross_dataset.json")
    exp = load_json(out_dir / "export_status.json")
    err = load_json(out_dir / "error_analysis.json")

    if train:
        lines.append("### Training (LCC-FASD, dev split)")
        lines.append("")
        lines.append(f"- Backbone: `{train.get('arch')}` ({train.get('params'):,} params, pretrained={train.get('pretrained')})")
        lines.append(f"- Best epoch: {train.get('best_epoch')} / {train.get('epochs_run')} — best dev ACER **{f4(train.get('best_val_acer'))}**")
        lines.append(f"- Training time: {train.get('total_seconds')} s")
        lines.append("")

    if test and test.get("metrics"):
        m = test["metrics"]
        cf = m.get("confusion", {})
        lines.append(f"### E1 — Test set: LCC-FASD evaluation ({m.get('n_real')} real / {m.get('n_spoof')} spoof)")
        lines.append("")
        lines.append("| ACER | APCER | BPCER | EER | AUC | Accuracy |")
        lines.append("|---|---|---|---|---|---|")
        lines.append(f"| **{f4(m.get('acer'))}** | {f4(m.get('apcer'))} | {f4(m.get('bpcer'))} | {f4(m.get('eer'))} | {f4(m.get('auc'))} | {f4(m.get('accuracy'))} |")
        lines.append("")
        lines.append(f"Confusion matrix at threshold 0.5: TN={cf.get('tn')} FP={cf.get('fp')} FN={cf.get('fn')} TP={cf.get('tp')}")
        lines.append("")

    if rob and rob.get("conditions"):
        lines.append("### E3 — Robustness to mobile-style corruptions (LCC-FASD test)")
        lines.append("")
        lines.append("| Condition | ACER | APCER | BPCER | AUC |")
        lines.append("|---|---|---|---|---|")
        for c in rob["conditions"]:
            lines.append(f"| {c.get('condition')} | {f4(c.get('acer'))} | {f4(c.get('apcer'))} | {f4(c.get('bpcer'))} | {f4(c.get('auc'))} |")
        lines.append("")

    if cross:
        if cross.get("status") == "ok":
            cm = cross.get("metrics", {})
            lines.append(f"### E2 — Cross-dataset evaluation (unseen domain, {cross.get('n_real')} real / {cross.get('n_spoof')} spoof)")
            lines.append("")
            lines.append("| ACER | APCER | BPCER | EER | AUC |")
            lines.append("|---|---|---|---|---|")
            lines.append(f"| **{f4(cm.get('acer'))}** | {f4(cm.get('apcer'))} | {f4(cm.get('bpcer'))} | {f4(cm.get('eer'))} | {f4(cm.get('auc'))} |")
            lines.append("")
            lines.append(f"Source: `{cross.get('root')}` (split={cross.get('split')}, videos={cross.get('n_videos')}, sampling={cross.get('video_sampling')}).")
            lines.append("")
        else:
            lines.append(f"### E2 — Cross-dataset evaluation: not run ({cross.get('reason', 'skipped')})")
            lines.append("")

    if err:
        lines.append(f"### E4 — Error analysis (first {err.get('scanned')} test images)")
        lines.append("")
        lines.append(f"- Misclassified: {err.get('errors_found')} / {err.get('scanned')} ({f4(err.get('error_rate_on_scan'))})")
        lines.append("- Grad-CAM grid: `results/figures/gradcam.png`")
        lines.append("")

    if exp:
        onnx = exp.get("onnx", {})
        tfl = exp.get("tflite", {})
        lines.append("### E5 — Model export")
        lines.append("")
        lines.append(f"- ONNX: {'ok' if onnx.get('ok') else 'failed'}" + (f" ({onnx.get('size_mb')} MB)" if onnx.get("ok") else ""))
        lines.append(f"- TFLite: {'ok' if tfl.get('ok') else 'failed'}" + (f" ({tfl.get('size_mb')} MB)" if tfl.get("ok") else ""))
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main():
    parser = argparse.ArgumentParser(description="Build results summary and update README.")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--readme", default=str(PROJECT_ROOT / "README.md"))
    args = parser.parse_args()

    out_dir = Path(args.out)
    block = build_block(out_dir)
    (out_dir / "SUMMARY.md").write_text("# Results summary\n\n" + block, encoding="utf-8")

    all_metrics = {}
    for name in ("train_summary", "test_metrics", "robustness", "cross_dataset", "gradcam",
                 "error_analysis", "export_status", "run_report"):
        data = load_json(out_dir / f"{name}.json")
        if data is not None:
            all_metrics[name] = data
    save_json(all_metrics, out_dir / "all_metrics.json")

    readme = Path(args.readme)
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
        if start in text and end in text:
            pre = text.split(start)[0]
            post = text.split(end, 1)[1]
            readme.write_text(pre + start + "\n" + block + "\n" + end + post, encoding="utf-8")
            print(f"[report] README updated: {readme}")
        else:
            print("[report] README markers not found; skipped README injection")
    print(f"[report] summary written: {out_dir / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
