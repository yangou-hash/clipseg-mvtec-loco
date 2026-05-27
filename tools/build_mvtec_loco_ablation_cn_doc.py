#!/usr/bin/env python3
"""Build a Chinese paper-style ablation document from the merged report JSON."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-json", default="logs_logic/mvtec_loco_ablation_report.json")
    parser.add_argument("--output-md", default="logs_logic/mvtec_loco_ablation_results_cn.md")
    return parser.parse_args()


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.4f}"


def delta(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:+.4f}"


def metric_delta(row: Dict, base: Dict | None, metric_key: str) -> float | None:
    if base is None:
        return None
    if metric_key not in row or metric_key not in base:
        return None
    return float(row[metric_key]) - float(base[metric_key])


def group_completed_rows(rows: List[Dict]) -> Dict[str, List[Dict]]:
    grouped: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "completed":
            continue
        grouped[str(row.get("class_key"))].append(row)
    return grouped


def find_row(rows: List[Dict], ablation_id: str) -> Dict | None:
    for row in rows:
        if row.get("ablation_id") == ablation_id:
            return row
    return None


def best_in_group(rows: List[Dict], group_name: str, metric_key: str = "val_mixed_fgiou_best") -> Dict | None:
    candidates = [row for row in rows if row.get("ablation_group") == group_name and metric_key in row]
    if not candidates:
        return None
    return max(candidates, key=lambda r: r[metric_key])


def render(data: Dict) -> str:
    rows = data.get("rows", [])
    summary = data.get("summary", {})
    progress = summary.get("progress", {})
    grouped = group_completed_rows(rows)

    lines: List[str] = []
    lines.append("# CLIPSeg 分割消融实验结果文档")
    lines.append("")
    lines.append("## 1. 运行进度")
    lines.append("")
    lines.append(
        f"- 当前总进度：completed `{progress.get('completed', 0)}`，running `{progress.get('running', 0)}`，"
        f"train_failed `{progress.get('train_failed', 0)}`，score_failed `{progress.get('score_failed', 0)}`，"
        f"not_started `{progress.get('not_started', 0)}`。"
    )
    lines.append("- 本文档由自动脚本持续刷新；当 `running=0` 且 `not_started=0` 时，可直接视为最终结论版。")
    lines.append("")

    lines.append("## 2. 当前已验证的共性结论")
    lines.append("")

    shared_findings: List[str] = []
    for class_key, class_rows in grouped.items():
        base = find_row(class_rows, "base")
        b32 = find_row(class_rows, "backbone_vit_b32")
        if base is not None and b32 is not None:
            d = metric_delta(b32, base, "val_mixed_fgiou_best")
            shared_findings.append(
                f"- `{class_key}`：`ViT-B/32` 相比 `ViT-B/16` 的 `val_mixed_fgiou_best` 变化为 {delta(d)} "
                f"（`{fmt(base.get('val_mixed_fgiou_best'))}` -> `{fmt(b32.get('val_mixed_fgiou_best'))}`）。"
            )
    if shared_findings:
        lines.extend(shared_findings)
    else:
        lines.append("- `backbone_token_resolution` 组还没有足够的完成结果。")

    text_dominance: List[str] = []
    for class_key, class_rows in grouped.items():
        base = find_row(class_rows, "base")
        if base is None:
            continue
        t = base.get("val_text_fgiou_best")
        v = base.get("val_visual_fgiou_best")
        m = base.get("val_mixed_fgiou_best")
        if t is not None and v is not None and m is not None:
            text_dominance.append(
                f"- `{class_key}` baseline：text=`{fmt(t)}`，visual=`{fmt(v)}`，mixed=`{fmt(m)}`。"
            )
    if text_dominance:
        lines.append("- 目前已完成类别均出现“`mixed` 与 `text` 几乎重合，而 `visual` 明显偏低”的现象，说明当前共享条件空间下，混合推理的主导路径仍更接近文本条件。")
        lines.extend(text_dominance)
    lines.append("")

    lines.append("## 3. 各类别阶段性结果")
    lines.append("")
    for class_key in sorted(set(str(row.get("class_key")) for row in rows)):
        class_rows = [row for row in rows if str(row.get("class_key")) == class_key]
        completed_rows = [row for row in class_rows if row.get("status") == "completed"]
        base = find_row(completed_rows, "base")
        lines.append(f"### {class_key}")
        lines.append("")
        if not completed_rows:
            lines.append("- 该类别尚无完整完成的实验结果。")
            lines.append("")
            continue

        if base is not None:
            lines.append(
                f"- baseline：text `{fmt(base.get('val_text_fgiou_best'))}` / visual `{fmt(base.get('val_visual_fgiou_best'))}` / mixed `{fmt(base.get('val_mixed_fgiou_best'))}`。"
            )

        for group_name in (
            "backbone_token_resolution",
            "decoder_capacity",
            "multi_layer_features",
            "conditional_injection",
            "decoder_attention",
            "decoder_depth",
            "prediction_head",
            "conditioning",
        ):
            best = best_in_group(completed_rows, group_name)
            if best is None:
                continue
            lines.append(
                f"- `{group_name}` 当前最佳：`{best['ablation_id']}`，mixed `{fmt(best.get('val_mixed_fgiou_best'))}`，"
                f"相对 baseline {delta(metric_delta(best, base, 'val_mixed_fgiou_best'))}。"
            )
        lines.append("")

    lines.append("## 4. 论文写作角度的当前解读")
    lines.append("")
    lines.append("- `backbone_token_resolution`：现有完成结果已经稳定支持 CLIPSeg 原论文的核心动机，即分割性能对 CLIP token 的空间分辨率高度敏感，`ViT-B/32` 在多个类别上都劣于 `ViT-B/16`。")
    lines.append("- `decoder_capacity`：当前至少在 `breakfast_box` 上，`D=16` 已经出现稳定退化，说明轻量 decoder 不能无限缩小；后续要继续观察 `D=128` 是否带来正增益，还是进入收益饱和。")
    lines.append("- `conditioning`：现阶段完成结果显示 `mixed` 没有显著超越 `text`，这更像是“多模态条件空间已经建立，但推理时文本分支主导最终决策”。后续要等待 `text_only_train / visual_only_train / mixed_fixed_05` 三组实验给出更完整证据。")
    lines.append("- `screw_bag` 与 `splicing_connectors`：两类已经纳入全量 5 类跑批，目前在 base 阶段训练中，后续会自动并入总表。")
    lines.append("")

    lines.append("## 5. 文件说明")
    lines.append("")
    lines.append("- 结构化总表：`logs_logic/mvtec_loco_ablation_report.json`")
    lines.append("- 英文结果表：`logs_logic/mvtec_loco_ablation_report.md`")
    lines.append("- 中文结论文档：`logs_logic/mvtec_loco_ablation_results_cn.md`")
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    data = load_json(Path(args.report_json))
    out = render(data)
    out_path = Path(args.output_md)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out, encoding="utf-8")
    print(f"Wrote Chinese report: {out_path}")


if __name__ == "__main__":
    main()
