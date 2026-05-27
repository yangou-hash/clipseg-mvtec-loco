#!/usr/bin/env python3
"""Validate MVTec LOCO logic rules on ground-truth segmentation masks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mvtec_logic.common import load_json, resolve_repo_path
from mvtec_logic.loco_rule_builder import evaluate_loco_logic_rules, summarize_rule_results
from mvtec_logic.loco_utils import extract_dataset_part_features, label_from_rgb, load_rgb, masks_from_label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-key",
        required=True,
        choices=["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"],
    )
    parser.add_argument("--rules", required=True)
    parser.add_argument("--mask-root", required=True)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def evaluate_split(dataset_key: str, rules: Dict, split_dir: Path) -> Dict[str, object]:
    paths = sorted(split_dir.glob("*.png"))
    records: List[Dict] = []
    anomaly_count = 0
    for path in paths:
        rgb = load_rgb(path)
        label, class_names = label_from_rgb(rgb, dataset_key)
        masks = masks_from_label(label, class_names)
        part_features = extract_dataset_part_features(dataset_key, masks)
        image_path = path
        mask_root_idx = None
        for idx, part in enumerate(path.parts):
            if part == "MVTec_LOCO_AD_seg_all":
                mask_root_idx = idx
                break
        if mask_root_idx is not None:
            rel = Path(*path.parts[mask_root_idx + 2 :])
            candidate = PROJECT_ROOT / "orig_512" / dataset_key / rel
            image_path = candidate if candidate.exists() else path
        image_rgb = load_rgb(image_path) if image_path.exists() else None
        rule_results = evaluate_loco_logic_rules(part_features, rules, image_rgb=image_rgb, masks_by_name=masks)
        summary = summarize_rule_results(rule_results, rules)
        anomaly_count += int(summary["is_logical_anomaly"])
        records.append(
            {
                "path": str(path),
                "summary": summary,
                "failed_rules": list(summary["failed_rules"]),
            }
        )
    return {
        "split": str(split_dir),
        "num_samples": len(paths),
        "num_predicted_anomalies": anomaly_count,
        "anomaly_rate": float(anomaly_count / len(paths)) if paths else 0.0,
        "records": records,
    }


def main() -> None:
    args = parse_args()
    rules = load_json(args.rules)
    mask_root = resolve_repo_path(args.mask_root)
    payload = {
        "dataset_key": args.dataset_key,
        "rules_path": str(resolve_repo_path(args.rules)),
        "splits": {},
    }
    for split in ["train/good", "validation/good", "test/good", "test/logical_anomalies"]:
        split_dir = mask_root / split
        if split_dir.exists():
            payload["splits"][split] = evaluate_split(args.dataset_key, rules, split_dir)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output:
        output_path = resolve_repo_path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
