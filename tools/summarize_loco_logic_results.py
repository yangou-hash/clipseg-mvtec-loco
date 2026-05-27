#!/usr/bin/env python3
"""Summarize LOCO logic inference results with false-positive/false-negative details."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Mapping, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mvtec_logic.common import resolve_repo_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Batch RGB or GT validation JSON. Repeat to add multiple files.",
    )
    parser.add_argument(
        "--output-md",
        required=True,
        help="Markdown report path.",
    )
    parser.add_argument(
        "--output-json",
        default=None,
        help="Optional machine-readable summary path.",
    )
    parser.add_argument(
        "--max-paths-per-rule",
        type=int,
        default=30,
        help="Maximum number of paths listed for each rule bucket.",
    )
    return parser.parse_args()


def _load_json(path_like: str | Path) -> Dict:
    path = resolve_repo_path(path_like)
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_inputs(paths: Iterable[str]) -> List[Path]:
    return [resolve_repo_path(path) for path in paths]


def _expected_positive(source: str) -> bool:
    return str(source) == "logical_anomalies"


def _record_path(record: Mapping[str, object]) -> str:
    return str(record.get("image_path") or record.get("path") or "")


def _summary(record: Mapping[str, object]) -> Mapping[str, object]:
    return record.get("summary", {}) if isinstance(record.get("summary", {}), Mapping) else {}


def _failed_rules(record: Mapping[str, object]) -> List[str]:
    summary = _summary(record)
    failed = summary.get("failed_rules", record.get("failed_rules", []))
    return [str(item) for item in failed] if isinstance(failed, list) else []


def _predicted_positive(record: Mapping[str, object]) -> bool:
    summary = _summary(record)
    return bool(summary.get("is_logical_anomaly", False))


def _score(record: Mapping[str, object]) -> float:
    summary = _summary(record)
    try:
        return float(summary.get("logical_anomaly_score", 0.0))
    except Exception:
        return 0.0


def _normalize_splits(payload: Mapping[str, object]) -> Iterable[Tuple[str, str, Mapping[str, object]]]:
    splits = payload.get("splits", {})
    if not isinstance(splits, Mapping):
        return []
    for split_name, split_payload in splits.items():
        if not isinstance(split_payload, Mapping):
            continue
        if "records" in split_payload:
            source_name = "logical_anomalies" if "logical_anomalies" in str(split_name) else "good"
            yield str(split_name), source_name, split_payload
            continue
        for source_name, source_payload in split_payload.items():
            if isinstance(source_payload, Mapping) and "records" in source_payload:
                yield str(split_name), str(source_name), source_payload


def summarize_payload(path: Path, payload: Mapping[str, object], max_paths_per_rule: int) -> Dict[str, object]:
    dataset_key = str(payload.get("dataset_key", path.stem))
    rule_counter: Dict[str, int] = defaultdict(int)
    rule_paths: Dict[str, List[str]] = defaultdict(list)
    fps: List[Dict[str, object]] = []
    fns: List[Dict[str, object]] = []
    per_split = []
    total_tp = total_tn = total_fp = total_fn = 0

    for split_name, source_name, source_payload in _normalize_splits(payload):
        records = source_payload.get("records", [])
        if not isinstance(records, list):
            continue
        expected_pos = _expected_positive(source_name)
        tp = tn = fp = fn = 0
        for record in records:
            if not isinstance(record, Mapping):
                continue
            predicted = _predicted_positive(record)
            path_str = _record_path(record)
            score = _score(record)
            failed_rules = _failed_rules(record)
            for rule_name in failed_rules:
                rule_counter[rule_name] += 1
                if len(rule_paths[rule_name]) < max_paths_per_rule:
                    rule_paths[rule_name].append(path_str)
            row = {
                "path": path_str,
                "score": score,
                "failed_rules": failed_rules,
            }
            if expected_pos and predicted:
                tp += 1
            elif (not expected_pos) and (not predicted):
                tn += 1
            elif (not expected_pos) and predicted:
                fp += 1
                fps.append({**row, "split": split_name, "source": source_name})
            elif expected_pos and (not predicted):
                fn += 1
                fns.append({**row, "split": split_name, "source": source_name})
        total_tp += tp
        total_tn += tn
        total_fp += fp
        total_fn += fn
        num = len(records)
        per_split.append(
            {
                "split": split_name,
                "source": source_name,
                "num_samples": num,
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "predicted_anomalies": tp + fp,
                "anomaly_rate": float((tp + fp) / num) if num else 0.0,
            }
        )

    hit_rate = float(total_tp / max(total_tp + total_fn, 1))
    false_alarm_rate = float(total_fp / max(total_fp + total_tn, 1))
    rule_rank = sorted(rule_counter.items(), key=lambda item: (-item[1], item[0]))
    fps.sort(key=lambda row: (-float(row["score"]), str(row["path"])))
    fns.sort(key=lambda row: (float(row["score"]), str(row["path"])))
    return {
        "dataset_key": dataset_key,
        "input_path": str(path),
        "per_split": per_split,
        "totals": {
            "tp": total_tp,
            "tn": total_tn,
            "fp": total_fp,
            "fn": total_fn,
            "hit_rate": hit_rate,
            "false_alarm_rate": false_alarm_rate,
        },
        "rule_counts": [{"rule": rule, "count": count, "paths": rule_paths[rule]} for rule, count in rule_rank],
        "false_positives": fps,
        "false_negatives": fns,
    }


def render_markdown(reports: Sequence[Mapping[str, object]]) -> str:
    lines: List[str] = []
    lines.append("# LOCO Logic Result Summary")
    lines.append("")
    lines.append("## Overview")
    lines.append("")
    lines.append("This report summarizes per-file logic inference results, including rule-hit frequencies, false positives, and false negatives.")
    for report in reports:
        dataset_key = str(report["dataset_key"])
        totals = report["totals"]
        lines.append("")
        lines.append(f"## {dataset_key}")
        lines.append("")
        lines.append(f"- input: `{report['input_path']}`")
        lines.append(f"- hit rate: `{float(totals['hit_rate']):.4f}`")
        lines.append(f"- false alarm rate: `{float(totals['false_alarm_rate']):.4f}`")
        lines.append(f"- TP / TN / FP / FN: `{totals['tp']} / {totals['tn']} / {totals['fp']} / {totals['fn']}`")
        lines.append("")
        lines.append("### Split Metrics")
        lines.append("")
        lines.append("| split | source | num | TP | TN | FP | FN | predicted_anomalies | anomaly_rate |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in report["per_split"]:
            lines.append(
                f"| {row['split']} | {row['source']} | {row['num_samples']} | {row['tp']} | {row['tn']} | {row['fp']} | {row['fn']} | {row['predicted_anomalies']} | {float(row['anomaly_rate']):.4f} |"
            )
        lines.append("")
        lines.append("### Rule Violation Counts")
        lines.append("")
        rule_counts = report["rule_counts"]
        if not rule_counts:
            lines.append("- no violated rules recorded")
        else:
            for row in rule_counts:
                lines.append(f"- `{row['rule']}`: `{row['count']}`")
                if row["paths"]:
                    lines.append("  paths:")
                    for path in row["paths"]:
                        lines.append(f"  - `{path}`")
        lines.append("")
        lines.append("### False Positives")
        lines.append("")
        if not report["false_positives"]:
            lines.append("- none")
        else:
            for row in report["false_positives"]:
                lines.append(
                    f"- `{row['path']}` | split=`{row['split']}` | score=`{float(row['score']):.4f}` | failed_rules=`{', '.join(row['failed_rules'])}`"
                )
        lines.append("")
        lines.append("### False Negatives")
        lines.append("")
        if not report["false_negatives"]:
            lines.append("- none")
        else:
            for row in report["false_negatives"]:
                lines.append(
                    f"- `{row['path']}` | split=`{row['split']}` | score=`{float(row['score']):.4f}` | failed_rules=`{', '.join(row['failed_rules'])}`"
                )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    reports = []
    for path in _iter_inputs(args.input):
        payload = _load_json(path)
        reports.append(summarize_payload(path, payload, max_paths_per_rule=args.max_paths_per_rule))
    out_md = resolve_repo_path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(reports), encoding="utf-8")
    if args.output_json:
        out_json = resolve_repo_path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps({"reports": reports}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote markdown report: {out_md}")
    if args.output_json:
        print(f"Wrote json summary: {resolve_repo_path(args.output_json)}")


if __name__ == "__main__":
    main()
