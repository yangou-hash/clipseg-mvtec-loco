#!/usr/bin/env python3
"""Build a paper-style markdown report from MVTec LOCO ablation status and logs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import re
from typing import Dict, List, Tuple

import yaml


METRIC_PAT = re.compile(r"^(val_(text|visual|mixed))\s+(fgiou_best|fgiou_0\.5|biniou_best|biniou_0\.5)\s+([0-9.]+)$")
SCORE_METRICS = [
    "val_text_fgiou_best",
    "val_visual_fgiou_best",
    "val_mixed_fgiou_best",
    "val_text_biniou_best",
    "val_visual_biniou_best",
    "val_mixed_biniou_best",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-path", default="experiments/mvtec_loco_ablation.yaml")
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
    parser.add_argument("--output-md", default="logs_logic/mvtec_loco_ablation_report.md")
    parser.add_argument("--output-json", default="logs_logic/mvtec_loco_ablation_report.json")
    return parser.parse_args()


def load_yaml(path: Path) -> Dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


STATUS_PRIORITY = {
    "completed": 4,
    "score_failed": 3,
    "train_failed": 2,
    "running": 1,
    None: 0,
}


def merge_status_records(current: Dict | None, candidate: Dict | None) -> Dict | None:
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


def load_and_merge_status(paths: List[str]) -> Dict:
    merged = {"experiments": {}}
    for raw_path in paths:
        status = load_json(Path(raw_path))
        for name, record in status.get("experiments", {}).items():
            merged["experiments"][name] = merge_status_records(
                merged["experiments"].get(name),
                record,
            )
    return merged


def parse_score_log(path: Path) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if not path.exists():
        return metrics
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        m = METRIC_PAT.match(line)
        if not m:
            continue
        prefix, _, metric_name, value = m.groups()
        metrics[f"{prefix}_{metric_name}"] = float(value)
    return metrics


def collect_rows(exp: Dict, status: Dict) -> List[Dict]:
    rows: List[Dict] = []
    status_map = status.get("experiments", {})
    for exp_id, entry in enumerate(exp["individual_configurations"]):
        name = entry["name"]
        rec = status_map.get(name, {})
        row = {
            "experiment_id": exp_id,
            "name": name,
            "class_key": entry.get("class_key"),
            "ablation_id": entry.get("ablation_id"),
            "ablation_group": entry.get("ablation_group"),
            "ablation_title": entry.get("ablation_title"),
            "ablation_hypothesis": entry.get("ablation_hypothesis"),
            "status": rec.get("status", "not_started"),
            "train_duration_sec": (rec.get("train") or {}).get("duration_sec"),
            "score_duration_sec": sum(
                score_rec.get("duration_sec", 0.0)
                for score_rec in rec.get("scores", [])
                if isinstance(score_rec, dict)
            ),
            "started_at": rec.get("started_at"),
            "finished_at": rec.get("finished_at"),
        }
        for score_rec in rec.get("scores", []):
            metrics = parse_score_log(Path(score_rec["log_path"]))
            row.update(metrics)
        rows.append(row)
    rows.sort(key=lambda r: (int(r["experiment_id"]), str(r["class_key"])))
    return rows


def group_rows(rows: List[Dict]) -> Dict[Tuple[str, str], List[Dict]]:
    grouped: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["class_key"]), str(row["ablation_group"]))].append(row)
    return grouped


def best_row(rows: List[Dict], metric_key: str) -> Dict | None:
    valid = [r for r in rows if metric_key in r]
    if not valid:
        return None
    return max(valid, key=lambda r: r[metric_key])


def status_counts(rows: List[Dict]) -> Dict[str, int]:
    counts: Dict[str, int] = defaultdict(int)
    for row in rows:
        counts[str(row.get("status"))] += 1
    return dict(counts)


def completed_rows(rows: List[Dict], class_key: str | None = None) -> List[Dict]:
    filtered = [row for row in rows if row.get("status") == "completed"]
    if class_key is not None:
        filtered = [row for row in filtered if str(row.get("class_key")) == class_key]
    return filtered


def baseline_by_class(rows: List[Dict]) -> Dict[str, Dict]:
    baselines: Dict[str, Dict] = {}
    for class_key in sorted(set(str(row["class_key"]) for row in rows)):
        candidates = [
            row
            for row in rows
            if str(row.get("class_key")) == class_key and row.get("ablation_id") == "base"
        ]
        if not candidates:
            continue
        baselines[class_key] = candidates[0]
    return baselines


def format_metric(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def format_delta(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:+.4f}"


def metric_delta(row: Dict, baseline: Dict | None, metric_key: str) -> float | None:
    if baseline is None:
        return None
    if metric_key not in row or metric_key not in baseline:
        return None
    return float(row[metric_key]) - float(baseline[metric_key])


def build_report_summary(rows: List[Dict]) -> Dict:
    baselines = baseline_by_class(rows)
    summary: Dict[str, Dict] = {
        "progress": status_counts(rows),
        "best_by_class": {},
        "best_conditioning": {},
    }

    for class_key in sorted(set(str(row["class_key"]) for row in rows)):
        class_completed = completed_rows(rows, class_key)
        baseline = baselines.get(class_key)
        class_summary: Dict[str, Dict] = {}
        for metric_key in ("val_text_fgiou_best", "val_visual_fgiou_best", "val_mixed_fgiou_best"):
            best = best_row(class_completed, metric_key)
            if best is None:
                continue
            class_summary[metric_key] = {
                "name": best["name"],
                "ablation_id": best["ablation_id"],
                "ablation_group": best["ablation_group"],
                "value": best[metric_key],
                "delta_vs_base": metric_delta(best, baseline, metric_key),
            }
        summary["best_by_class"][class_key] = class_summary

        conditioning_rows = [
            row for row in class_completed if row.get("ablation_group") == "conditioning"
        ]
        best_conditioning = best_row(conditioning_rows, "val_mixed_fgiou_best")
        if best_conditioning is not None:
            summary["best_conditioning"][class_key] = {
                "name": best_conditioning["name"],
                "ablation_id": best_conditioning["ablation_id"],
                "value": best_conditioning["val_mixed_fgiou_best"],
                "delta_vs_base": metric_delta(best_conditioning, baseline, "val_mixed_fgiou_best"),
            }

    return summary


def render_markdown(rows: List[Dict]) -> str:
    grouped = group_rows(completed_rows(rows))
    counts = status_counts(rows)
    report_summary = build_report_summary(rows)
    baselines = baseline_by_class(rows)
    lines: List[str] = []
    lines.append("# MVTec LOCO CLIPSeg Ablation Report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("- This report summarizes CLIPSeg network/conditioning ablations on MVTec LOCO segmentation.")
    lines.append("- Metrics are extracted from `score.py` logs for three evaluation modes: `val_text`, `val_visual`, and `val_mixed`.")
    lines.append(
        f"- Progress: total `{len(rows)}`, completed `{counts.get('completed', 0)}`, "
        f"running `{counts.get('running', 0)}`, train_failed `{counts.get('train_failed', 0)}`, "
        f"score_failed `{counts.get('score_failed', 0)}`, not_started `{counts.get('not_started', 0)}`."
    )
    lines.append("")

    if not rows:
        lines.append("No completed experiment rows were found yet.")
        return "\n".join(lines)

    classes = sorted(set(str(r["class_key"]) for r in rows))
    for class_key in classes:
        lines.append(f"## {class_key}")
        lines.append("")
        class_rows = [r for r in rows if str(r["class_key"]) == class_key]
        baseline = baselines.get(class_key)

        lines.append("### Best Configurations")
        lines.append("")
        best_info = report_summary["best_by_class"].get(class_key, {})
        for metric_key, label in (
            ("val_text_fgiou_best", "text"),
            ("val_visual_fgiou_best", "visual"),
            ("val_mixed_fgiou_best", "mixed"),
        ):
            best = best_info.get(metric_key)
            if best is None:
                lines.append(f"- `{label}`: no completed result yet.")
                continue
            lines.append(
                f"- `{label}`: `{best['ablation_id']}` (`{best['ablation_group']}`) = "
                f"`{best['value']:.4f}` ({format_delta(best['delta_vs_base'])} vs base)."
            )
        lines.append("")

        lines.append("| ablation | group | status | text fgiou | visual fgiou | mixed fgiou | Δ mixed vs base |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: |")
        for row in class_rows:
            mixed_delta = metric_delta(row, baseline, "val_mixed_fgiou_best")
            lines.append(
                f"| {row['ablation_id']} | {row['ablation_group']} | {row['status']} | "
                f"{format_metric(row.get('val_text_fgiou_best'))} | "
                f"{format_metric(row.get('val_visual_fgiou_best'))} | "
                f"{format_metric(row.get('val_mixed_fgiou_best'))} | "
                f"{format_delta(mixed_delta)} |"
            )
        lines.append("")

        lines.append("### Group Analysis")
        lines.append("")
        for (ckey, group), group_rows_ in sorted(grouped.items()):
            if ckey != class_key:
                continue
            best = best_row(group_rows_, "val_mixed_fgiou_best")
            if best is None:
                lines.append(f"- `{group}`: no completed `val_mixed_fgiou_best` results yet.")
            else:
                lines.append(
                    f"- `{group}`: current best by `val_mixed_fgiou_best` is `{best['ablation_id']}` "
                    f"with `{best['val_mixed_fgiou_best']:.4f}` "
                    f"({format_delta(metric_delta(best, baseline, 'val_mixed_fgiou_best'))} vs base)."
                )
        lines.append("")

        conditioning_rows = [
            row for row in completed_rows(rows, class_key)
            if row.get("ablation_group") == "conditioning"
        ]
        if conditioning_rows:
            lines.append("### Conditioning Comparison")
            lines.append("")
            lines.append("| training condition | text fgiou | visual fgiou | mixed fgiou |")
            lines.append("| --- | ---: | ---: | ---: |")
            if baseline is not None:
                lines.append(
                    f"| base | {format_metric(baseline.get('val_text_fgiou_best'))} | "
                    f"{format_metric(baseline.get('val_visual_fgiou_best'))} | "
                    f"{format_metric(baseline.get('val_mixed_fgiou_best'))} |"
                )
            for ablation_id in ("text_only_train", "visual_only_train", "mixed_fixed_05"):
                row = next((r for r in conditioning_rows if r["ablation_id"] == ablation_id), None)
                if row is None:
                    continue
                lines.append(
                    f"| {ablation_id} | {format_metric(row.get('val_text_fgiou_best'))} | "
                    f"{format_metric(row.get('val_visual_fgiou_best'))} | "
                    f"{format_metric(row.get('val_mixed_fgiou_best'))} |"
                )
            lines.append("")

    lines.append("## Conclusions")
    lines.append("")
    if counts.get("completed", 0) != len(rows):
        lines.append("- Results are provisional because not all ablations have completed yet.")
    else:
        lines.append("- All configured ablations have completed; the rankings above can be treated as final for this run.")
    lines.append("- The most important paper-facing comparisons remain `multi_layer_features`, `decoder_capacity`, `prediction_head`, and `conditioning`.")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    exp = load_yaml(Path(args.experiment_path))
    status = load_and_merge_status(args.status_json)
    rows = collect_rows(exp, status)

    report_json = {
        "summary": build_report_summary(rows),
        "rows": rows,
    }
    Path(args.output_json).write_text(json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(args.output_md).write_text(render_markdown(rows), encoding="utf-8")
    print(f"Wrote JSON report: {args.output_json}")
    print(f"Wrote Markdown report: {args.output_md}")


if __name__ == "__main__":
    main()
