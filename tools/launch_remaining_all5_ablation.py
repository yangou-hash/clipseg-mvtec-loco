#!/usr/bin/env python3
"""Launch remaining 5-class ablation shards when GPU runner slots become available."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import List, Tuple


SHARDS: List[Tuple[str, int, int, str, str]] = [
    (
        "screw_bag",
        48,
        63,
        "logs_logic/mvtec_loco_ablation_run_status_screw_bag.json",
        "logs_logic/ablation_runs_screw_bag",
    ),
    (
        "splicing_connectors",
        64,
        79,
        "logs_logic/mvtec_loco_ablation_run_status_splicing_connectors.json",
        "logs_logic/ablation_runs_splicing_connectors",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-yaml", default="mvtec_loco_ablation_all5.yaml")
    parser.add_argument("--experiment-path", default="experiments/mvtec_loco_ablation_all5.yaml")
    parser.add_argument("--max-concurrent", type=int, default=3)
    parser.add_argument("--poll-sec", type=int, default=60)
    return parser.parse_args()


def count_running(status_paths: List[str]) -> int:
    running = 0
    for raw_path in status_paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for record in data.get("experiments", {}).values():
            if record.get("status") == "running":
                running += 1
    return running


def shard_done(status_path: str) -> bool:
    path = Path(status_path)
    if not path.exists():
        return False
    data = json.loads(path.read_text(encoding="utf-8"))
    states = {str(v.get("status")) for v in data.get("experiments", {}).values()}
    return bool(states) and states <= {"completed"}


def start_shard(args: argparse.Namespace, shard: Tuple[str, int, int, str, str]) -> subprocess.Popen:
    _, start_id, end_id, status_json, log_dir = shard
    cmd = (
        "source /root/miniconda3/etc/profile.d/conda.sh\n"
        "conda activate clipseg\n"
        "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "
        f"python tools/run_mvtec_loco_ablation.py --experiment-yaml {args.experiment_yaml} "
        f"--experiment-path {args.experiment_path} --status-json {status_json} "
        f"--log-dir {log_dir} --force --start-id {start_id} --end-id {end_id}"
    )
    return subprocess.Popen(
        ["bash", "-lc", cmd],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )


def main() -> None:
    args = parse_args()
    watched_statuses = [
        "logs_logic/mvtec_loco_ablation_run_status.json",
        "logs_logic/mvtec_loco_ablation_run_status_juice.json",
        "logs_logic/mvtec_loco_ablation_run_status_pushpins.json",
        "logs_logic/mvtec_loco_ablation_run_status_screw_bag.json",
        "logs_logic/mvtec_loco_ablation_run_status_splicing_connectors.json",
    ]
    active: dict[str, subprocess.Popen] = {}
    pending = list(SHARDS)

    while pending or active:
        for name, proc in list(active.items()):
            if proc.poll() is not None:
                print(f"Shard exited: {name} rc={proc.returncode}", flush=True)
                active.pop(name)

        while pending and count_running(watched_statuses) < args.max_concurrent:
            shard = pending.pop(0)
            name = shard[0]
            if shard_done(shard[3]):
                print(f"Shard already completed: {name}", flush=True)
                continue
            proc = start_shard(args, shard)
            active[name] = proc
            print(f"Started shard: {name}", flush=True)
            time.sleep(5)

        time.sleep(args.poll_sec)


if __name__ == "__main__":
    main()
