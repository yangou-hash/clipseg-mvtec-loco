#!/usr/bin/env python3
"""Periodically refresh ablation summaries and report while experiments are running."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-yaml", default="experiments/mvtec_loco_ablation.yaml")
    parser.add_argument(
        "--status-json",
        nargs="+",
        default=[
            "logs_logic/mvtec_loco_ablation_run_status.json",
            "logs_logic/mvtec_loco_ablation_run_status_breakfast_extra.json",
            "logs_logic/mvtec_loco_ablation_run_status_juice.json",
            "logs_logic/mvtec_loco_ablation_run_status_juice_extra.json",
            "logs_logic/mvtec_loco_ablation_run_status_juice_extra_31.json",
            "logs_logic/mvtec_loco_ablation_run_status_pushpins.json",
            "logs_logic/mvtec_loco_ablation_run_status_pushpins_extra.json",
            "logs_logic/mvtec_loco_ablation_run_status_screw_bag.json",
            "logs_logic/mvtec_loco_ablation_run_status_splicing_connectors.json",
        ],
    )
    parser.add_argument("--merged-status-json", default="logs_logic/mvtec_loco_ablation_run_status_merged.json")
    parser.add_argument("--interval-sec", type=int, default=300)
    return parser.parse_args()


def load_status(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def refresh(experiment_yaml: str, status_paths: list[str], merged_status_path: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "tools/merge_mvtec_loco_ablation_status.py",
            "--output-json",
            merged_status_path,
            "--status-json",
            *status_paths,
        ],
        check=False,
    )
    subprocess.run(
        [
            sys.executable,
            "tools/summarize_mvtec_loco_ablation.py",
            "--experiment-yaml",
            experiment_yaml,
        ],
        check=False,
    )
    subprocess.run(
        [
            sys.executable,
            "tools/build_mvtec_loco_ablation_report.py",
            "--experiment-path",
            experiment_yaml,
            "--status-json",
            *status_paths,
        ],
        check=False,
    )
    subprocess.run(
        [
            sys.executable,
            "tools/build_mvtec_loco_ablation_thesis_cn.py",
        ],
        check=False,
    )


def main() -> None:
    args = parse_args()
    merged_status_path = Path(args.merged_status_json)

    while True:
        refresh(args.experiment_yaml, args.status_json, args.merged_status_json)
        status = load_status(merged_status_path)
        exp_map = status.get("experiments", {})
        if exp_map:
            states = {str(v.get("status")) for v in exp_map.values()}
            if states <= {"completed"}:
                break
            if any(s.endswith("failed") for s in states):
                break
        time.sleep(args.interval_sec)

    refresh(args.experiment_yaml, args.status_json, args.merged_status_json)


if __name__ == "__main__":
    main()
