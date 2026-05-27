#!/usr/bin/env python3
"""Maintain an effective MVTec LOCO ablation queue with bounded concurrency."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


JOBS = [
    (12, "logs_logic/mvtec_loco_ablation_run_status.json", "logs_logic/ablation_runs"),
    (13, "logs_logic/mvtec_loco_ablation_run_status.json", "logs_logic/ablation_runs"),
    (14, "logs_logic/mvtec_loco_ablation_run_status_breakfast_extra.json", "logs_logic/ablation_runs_breakfast_extra"),
    (15, "logs_logic/mvtec_loco_ablation_run_status_breakfast_extra.json", "logs_logic/ablation_runs_breakfast_extra"),
    (27, "logs_logic/mvtec_loco_ablation_run_status_juice.json", "logs_logic/ablation_runs_juice"),
    (28, "logs_logic/mvtec_loco_ablation_run_status_juice.json", "logs_logic/ablation_runs_juice"),
    (29, "logs_logic/mvtec_loco_ablation_run_status_juice_extra.json", "logs_logic/ablation_runs_juice_extra"),
    (30, "logs_logic/mvtec_loco_ablation_run_status_juice_extra.json", "logs_logic/ablation_runs_juice_extra"),
    (31, "logs_logic/mvtec_loco_ablation_run_status_juice_extra.json", "logs_logic/ablation_runs_juice_extra"),
    (46, "logs_logic/mvtec_loco_ablation_run_status_pushpins.json", "logs_logic/ablation_runs_pushpins"),
    (47, "logs_logic/mvtec_loco_ablation_run_status_pushpins_extra.json", "logs_logic/ablation_runs_pushpins_extra"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-yaml", default="mvtec_loco_ablation.yaml")
    parser.add_argument("--experiment-path", default="experiments/mvtec_loco_ablation.yaml")
    parser.add_argument("--max-concurrent", type=int, default=6)
    parser.add_argument("--poll-sec", type=int, default=30)
    return parser.parse_args()


def load_status(path: str) -> dict:
    p = Path(path)
    if not p.exists():
        return {"experiments": {}}
    return json.loads(p.read_text(encoding="utf-8"))


def job_name(exp_id: int, experiment_path: str) -> str:
    import yaml

    exp = yaml.safe_load(Path(experiment_path).read_text(encoding="utf-8"))
    return exp["individual_configurations"][exp_id]["name"]


def record_for(exp_id: int, status_path: str, experiment_path: str) -> dict | None:
    name = job_name(exp_id, experiment_path)
    return load_status(status_path).get("experiments", {}).get(name)


def is_completed(exp_id: int, status_path: str, experiment_path: str) -> bool:
    rec = record_for(exp_id, status_path, experiment_path)
    return bool(rec and rec.get("status") == "completed")


def running_status_count(experiment_path: str) -> int:
    count = 0
    for exp_id, status_path, _ in JOBS:
        rec = record_for(exp_id, status_path, experiment_path)
        if rec and rec.get("status") == "running":
            count += 1
    return count


def start_job(args: argparse.Namespace, exp_id: int, status_path: str, log_dir: str) -> subprocess.Popen:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    python_exe = str(Path(env.get("CONDA_PREFIX", "/root/miniconda3/envs/clipseg")) / "bin" / "python")
    if not Path(python_exe).exists():
        python_exe = sys.executable
    cmd = [
        python_exe,
        "tools/run_mvtec_loco_ablation.py",
        "--experiment-yaml",
        args.experiment_yaml,
        "--experiment-path",
        args.experiment_path,
        "--status-json",
        status_path,
        "--log-dir",
        log_dir,
        "--force",
        "--start-id",
        str(exp_id),
        "--end-id",
        str(exp_id),
    ]
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env)


def main() -> None:
    args = parse_args()
    active: dict[int, subprocess.Popen] = {}

    while True:
        for exp_id, proc in list(active.items()):
            if proc.poll() is not None:
                active.pop(exp_id)

        all_done = all(is_completed(exp_id, status_path, args.experiment_path) for exp_id, status_path, _ in JOBS)
        if all_done:
            break

        running = running_status_count(args.experiment_path) + len(active)
        for exp_id, status_path, log_dir in JOBS:
            if running >= args.max_concurrent:
                break
            if exp_id in active or is_completed(exp_id, status_path, args.experiment_path):
                continue
            rec = record_for(exp_id, status_path, args.experiment_path)
            if rec and rec.get("status") == "running":
                continue
            active[exp_id] = start_job(args, exp_id, status_path, log_dir)
            running += 1
            time.sleep(2)

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
