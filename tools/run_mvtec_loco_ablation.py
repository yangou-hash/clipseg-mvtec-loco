#!/usr/bin/env python3
"""Run MVTec LOCO CLIPSeg ablation experiments sequentially with resume support."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Dict, List

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-yaml", default="mvtec_loco_ablation.yaml")
    parser.add_argument("--experiment-path", default="experiments/mvtec_loco_ablation.yaml")
    parser.add_argument("--status-json", default="logs_logic/mvtec_loco_ablation_run_status.json")
    parser.add_argument("--log-dir", default="logs_logic/ablation_runs")
    parser.add_argument("--start-id", type=int, default=0)
    parser.add_argument("--end-id", type=int, default=None)
    parser.add_argument("--only-missing", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-experiments", type=int, default=None)
    parser.add_argument("--skip-score", action="store_true")
    parser.add_argument("--conda-env", default=None, help="Optional conda env name for documentation only; run after activating env.")
    return parser.parse_args()


def load_experiment(path: Path) -> Dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_status(path: Path) -> Dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"experiments": {}}


def write_status(path: Path, status: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def run_command(cmd: List[str], out_path: Path, env: Dict[str, str]) -> Dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with out_path.open("w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "duration_sec": time.time() - start,
        "log_path": str(out_path),
    }


def experiment_done(entry_name: str) -> bool:
    return (Path("logs") / entry_name / "weights.pth").exists()


def main() -> None:
    args = parse_args()
    exp = load_experiment(Path(args.experiment_path))
    entries = exp["individual_configurations"]
    status_path = Path(args.status_json)
    status = load_status(status_path)
    log_dir = Path(args.log_dir)

    env = os.environ.copy()
    # Some shells export invalid thread counts such as "0", which makes libgomp
    # abort before training starts. Override them explicitly for runner jobs.
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    python_executable = sys.executable
    conda_prefix = env.get("CONDA_PREFIX")
    if conda_prefix:
        candidate = Path(conda_prefix) / "bin" / "python"
        if candidate.exists():
            python_executable = str(candidate)

    end_id = args.end_id if args.end_id is not None else len(entries) - 1
    ran = 0
    for exp_id, entry in enumerate(entries):
        if exp_id < args.start_id or exp_id > end_id:
            continue
        if args.max_experiments is not None and ran >= args.max_experiments:
            break

        name = entry["name"]
        previous = status["experiments"].get(name, {})
        if not args.force and previous.get("status") == "completed" and experiment_done(name):
            print(f"[skip completed] {exp_id}: {name}")
            continue
        if args.only_missing and experiment_done(name):
            print(f"[skip has weights] {exp_id}: {name}")
            continue

        print(f"[train] {exp_id}: {name}", flush=True)
        record = {
            "experiment_id": exp_id,
            "name": name,
            "class_key": entry.get("class_key"),
            "ablation_id": entry.get("ablation_id"),
            "ablation_group": entry.get("ablation_group"),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "status": "running",
            "train": None,
            "scores": [],
        }
        status["experiments"][name] = record
        write_status(status_path, status)

        train_log = log_dir / f"{exp_id:03d}_{name}_train.out"
        train_result = run_command([python_executable, "training.py", args.experiment_yaml, str(exp_id)], train_log, env)
        record["train"] = train_result
        if train_result["returncode"] != 0:
            record["status"] = "train_failed"
            record["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            write_status(status_path, status)
            print(f"[train failed] {exp_id}: {name}", flush=True)
            break

        if not args.skip_score:
            for score_id, test_cfg in enumerate(exp["test_configuration"]):
                print(f"[score] {exp_id}: {name} test={score_id}:{test_cfg['name']}", flush=True)
                score_log = log_dir / f"{exp_id:03d}_{name}_score{score_id}_{test_cfg['name']}.out"
                score_result = run_command(
                    [python_executable, "score.py", args.experiment_yaml, str(exp_id), str(score_id)],
                    score_log,
                    env,
                )
                record["scores"].append(score_result)
                if score_result["returncode"] != 0:
                    record["status"] = "score_failed"
                    record["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                    write_status(status_path, status)
                    print(f"[score failed] {exp_id}: {name} score={score_id}", flush=True)
                    break
            if record["status"] == "score_failed":
                break

        record["status"] = "completed"
        record["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        write_status(status_path, status)
        ran += 1
        print(f"[completed] {exp_id}: {name}", flush=True)


if __name__ == "__main__":
    main()
