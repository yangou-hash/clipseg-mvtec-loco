#!/usr/bin/env python3
"""Merge multiple ablation run status files into a single consolidated status JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


STATUS_PRIORITY = {
    "completed": 4,
    "score_failed": 3,
    "train_failed": 2,
    "running": 1,
    None: 0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
    parser.add_argument("--output-json", default="logs_logic/mvtec_loco_ablation_run_status_merged.json")
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def choose_record(current: Dict | None, candidate: Dict | None) -> Dict | None:
    if current is None:
        return candidate
    if candidate is None:
        return current

    current_prio = STATUS_PRIORITY.get(current.get("status"), 0)
    candidate_prio = STATUS_PRIORITY.get(candidate.get("status"), 0)
    if candidate_prio != current_prio:
        return candidate if candidate_prio > current_prio else current

    current_scores = len(current.get("scores", []))
    candidate_scores = len(candidate.get("scores", []))
    if candidate_scores != current_scores:
        return candidate if candidate_scores > current_scores else current

    current_finish = current.get("finished_at") or ""
    candidate_finish = candidate.get("finished_at") or ""
    if candidate_finish != current_finish:
        return candidate if candidate_finish > current_finish else current

    return candidate


def merge(paths: List[str]) -> Dict:
    merged = {"experiments": {}}
    for raw_path in paths:
        status = load_json(Path(raw_path))
        for name, record in status.get("experiments", {}).items():
            merged["experiments"][name] = choose_record(
                merged["experiments"].get(name),
                record,
            )
    return merged


def main() -> None:
    args = parse_args()
    merged = merge(args.status_json)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    counts: Dict[str, int] = {}
    for record in merged.get("experiments", {}).values():
        key = record.get("status")
        counts[key] = counts.get(key, 0) + 1
    print(f"Wrote merged status: {out_path}")
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
