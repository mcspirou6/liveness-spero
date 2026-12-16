"""Orchestrator: runs every stage in a separate subprocess, records status, never stops on a failed stage."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import PROJECT_ROOT, env_info, load_json, now_iso, save_json
from .data import find_cross_dataset_dirs, find_lcc_root

ALL_STAGES = ["train", "evaluate", "robustness", "cross", "gradcam", "export", "report"]


def autodetect_data_root():
    for base in ("/kaggle/input", str(PROJECT_ROOT / "data")):
        if Path(base).exists():
            found = find_lcc_root(base)
            if found:
                return str(found)
    return None


def autodetect_cross_root(data_root):
    exclude = [PROJECT_ROOT]
    if data_root:
        exclude.append(data_root)
    for base in ("/kaggle/input", str(PROJECT_ROOT / "data")):
        if not Path(base).exists():
            continue
        found = find_cross_dataset_dirs(base, exclude)
        if found:
            return found[0]["root"]
    return None


def main():
    parser = argparse.ArgumentParser(description="Run the full liveness-on-budget pipeline.")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--cross-root", default=None)
    parser.add_argument("--out", default=str(PROJECT_ROOT / "results"))
    parser.add_argument("--config", default="configs/mobilenetv3_small.json")
    parser.add_argument("--stages", default=",".join(ALL_STAGES))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--max-per-class", type=int, default=300, help="Cross-dataset cap per class")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--readme", default=str(PROJECT_ROOT / "README.md"))
    args = parser.parse_args()

    data_root = args.data_root or autodetect_data_root()
    if not data_root:
        print("[run_all] FATAL: LCC-FASD not found. Attach the dataset or pass --data-root.")
        sys.exit(1)
    cross_root = args.cross_root if args.cross_root is not None else autodetect_cross_root(data_root)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = str(out_dir / "best.pt")
    print(f"[run_all] data_root={data_root}")
    print(f"[run_all] cross_root={cross_root}")
    print(f"[run_all] out={out_dir}")

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    env["MPLBACKEND"] = "Agg"

    def base(module: str):
        return [sys.executable, "-m", module]

    commands: dict[str, list[str]] = {}
    common_train = ["--data-root", str(data_root), "--out", str(out_dir), "--config", args.config,
                    "--workers", str(args.workers)]
    if args.epochs is not None:
        common_train += ["--epochs", str(args.epochs)]
    if args.batch_size is not None:
        common_train += ["--batch-size", str(args.batch_size)]
    if args.limit is not None:
        common_train += ["--limit", str(args.limit)]
    if args.seed is not None:
        common_train += ["--seed", str(args.seed)]

    commands["train"] = base("src.train") + common_train

    ev_common = ["--data-root", str(data_root), "--ckpt", ckpt, "--out", str(out_dir), "--workers", str(args.workers)]
    if args.max_test is not None:
        ev_common += ["--max-test", str(args.max_test)]
    commands["evaluate"] = base("src.evaluate") + ev_common + ["--skip-robustness"]
    commands["robustness"] = base("src.evaluate") + ev_common + ["--skip-test"]

    cross_cmd = base("src.cross_dataset") + ["--ckpt", ckpt, "--out", str(out_dir), "--workers", str(args.workers),
                                             "--max-per-class", str(args.max_per_class)]
    if cross_root:
        cross_cmd += ["--data-root", str(cross_root)]
    commands["cross"] = cross_cmd

    commands["gradcam"] = base("src.gradcam") + ["--data-root", str(data_root), "--ckpt", ckpt, "--out", str(out_dir)]
    commands["export"] = base("src.export") + ["--ckpt", ckpt, "--out", str(out_dir)]
    commands["report"] = base("src.report") + ["--out", str(out_dir), "--readme", args.readme]

    run_report = load_json(out_dir / "run_report.json", default={}) or {}
    run_report.setdefault("stages", {})
    run_report["env"] = env_info()

    for stage in stages:
        if stage not in commands:
            print(f"[run_all] unknown stage '{stage}', skipping")
            continue
        cmd = commands[stage]
        print(f"\n[run_all] ===== stage: {stage} =====")
        print("[run_all] $" + " ".join(cmd))
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=False)
            rc = proc.returncode
        except Exception as exc:
            print(f"[run_all] stage {stage} crashed to launch: {exc}")
            rc = -1
        ok = rc == 0
        run_report["stages"][stage] = {
            "ok": ok,
            "returncode": rc,
            "seconds": round(time.time() - t0, 1),
            "finished": now_iso(),
        }
        save_json(run_report, out_dir / "run_report.json")
        print(f"[run_all] stage {stage}: {'OK' if ok else 'FAILED'} ({run_report['stages'][stage]['seconds']}s)")
        if not ok and stage in ("train", "evaluate"):
            print(f"[run_all] stage '{stage}' failed; dependent stages will be attempted but may fail.")

    print("\n[run_all] all requested stages processed. run_report.json updated.")


if __name__ == "__main__":
    main()
