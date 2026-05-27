#!/usr/bin/env python3
"""Summarize generated MVTec LOCO ablation experiments into CSV/Markdown tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-yaml", default="experiments/mvtec_loco_ablation.yaml")
    parser.add_argument("--output-csv", default="logs_logic/mvtec_loco_ablation_summary.csv")
    parser.add_argument("--output-md", default="logs_logic/mvtec_loco_ablation_summary.md")
    return parser.parse_args()


def load_experiment(path: Path) -> Dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_log_config(log_dir: Path) -> Dict | None:
    config_path = log_dir / "config.json"
    if not config_path.exists():
        return None
    return json.loads(config_path.read_text(encoding="utf-8"))


def extract_row(entry: Dict, log_config: Dict | None) -> Dict:
    row = {
        "name": entry["name"],
        "class_key": entry.get("class_key"),
        "experiment_stem": entry.get("experiment_stem"),
        "ablation_id": entry.get("ablation_id"),
        "ablation_group": entry.get("ablation_group"),
        "ablation_title": entry.get("ablation_title"),
        "dataset": entry.get("dataset"),
        "version": entry.get("version"),
        "extract_layers": str(entry.get("extract_layers")),
        "reduce_dim": entry.get("reduce_dim"),
        "n_heads": entry.get("n_heads"),
        "cond_layer": entry.get("cond_layer"),
        "extra_blocks": entry.get("extra_blocks", 0),
        "complex_trans_conv": entry.get("complex_trans_conv"),
        "mask": entry.get("mask"),
        "mix": entry.get("mix"),
        "text_weight": entry.get("text_weight"),
        "status": "ready" if log_config is not None else "not_run",
    }

    if log_config is not None:
        row["logged_model"] = log_config.get("model")
        row["logged_dataset_config"] = log_config.get("dataset_config")
    else:
        row["logged_model"] = None
        row["logged_dataset_config"] = None
    return row


def write_csv(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_markdown(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MVTec LOCO Ablation Summary",
        "",
        "| name | class | group | dataset | backbone | layers | D | heads | cond_layer | extra_blocks | refined_head | train_cond | status |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for row in rows:
        class_label = row.get("class_key") or row.get("experiment_stem") or "unknown"
        lines.append(
            f"| {row['name']} | {class_label} | {row['ablation_group']} | {row['dataset']} | {row['version']} | "
            f"{row['extract_layers']} | {row['reduce_dim']} | {row['n_heads']} | {row['cond_layer']} | "
            f"{row['extra_blocks']} | {row['complex_trans_conv']} | {row['mask']} | {row['status']} |"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    exp = load_experiment(Path(args.experiment_yaml))

    rows: List[Dict] = []
    for entry in exp["individual_configurations"]:
        log_config = load_log_config(Path("logs") / entry["name"])
        rows.append(extract_row(entry, log_config))

    write_csv(rows, Path(args.output_csv))
    write_markdown(rows, Path(args.output_md))
    print(f"Wrote CSV summary: {args.output_csv}")
    print(f"Wrote Markdown summary: {args.output_md}")


if __name__ == "__main__":
    main()
