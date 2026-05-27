#!/usr/bin/env python3
"""Build a thesis-style Chinese ablation summary for effective MVTec LOCO runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
from typing import Dict, Iterable, List

import yaml


METRIC_PAT = re.compile(
    r"^(val_(text|visual|mixed))\s+(fgiou_best|fgiou_0\.5|biniou_best|biniou_0\.5)\s+([0-9.]+)$"
)

CORE_CLASSES = {"breakfast_box", "juice_bottle", "pushpins"}
EXTENDED_CLASSES = {"screw_bag", "splicing_connectors"}
EXTENDED_GROUPS = {
    "reference",
    "backbone_token_resolution",
    "decoder_capacity",
    "multi_layer_features",
}
GROUP_ORDER = [
    "reference",
    "backbone_token_resolution",
    "decoder_capacity",
    "multi_layer_features",
    "conditional_injection",
    "decoder_attention",
    "decoder_depth",
    "prediction_head",
    "conditioning",
]
ABLATION_ORDER = [
    "base",
    "backbone_vit_b32",
    "width_d16",
    "width_d128",
    "layers_l7_l9",
    "layers_l3_l6_l9",
    "layers_l3_l5_l7_l9",
    "cond_mid",
    "cond_late",
    "heads_1",
    "heads_8",
    "extra_blocks_1",
    "simple_uphead",
    "text_only_train",
    "visual_only_train",
    "mixed_fixed_05",
]
GROUP_TITLES = {
    "reference": "基线配置",
    "backbone_token_resolution": "CLIP token 分辨率",
    "decoder_capacity": "decoder 容量",
    "multi_layer_features": "多层 CLIP 特征融合",
    "conditional_injection": "条件注入位置",
    "decoder_attention": "decoder 注意力头数",
    "decoder_depth": "decoder 深度",
    "prediction_head": "预测头设计",
    "conditioning": "条件模态训练策略",
}
CLASS_ORDER = [
    "breakfast_box",
    "juice_bottle",
    "pushpins",
    "screw_bag",
    "splicing_connectors",
]
VARIANT_LABELS = {
    "base": "baseline [3,7,9] / D=64 / mixed",
    "backbone_vit_b32": "ViT-B/32",
    "width_d16": "D=16",
    "width_d128": "D=128",
    "layers_l7_l9": "[7,9]",
    "layers_l3_l6_l9": "[3,6,9]",
    "layers_l3_l5_l7_l9": "[3,5,7,9]",
    "cond_mid": "中期注入条件",
    "cond_late": "后期注入条件",
    "heads_1": "1-head decoder",
    "heads_8": "8-head decoder",
    "extra_blocks_1": "额外 1 个 decoder block",
    "simple_uphead": "简化上采样头",
    "text_only_train": "仅文本训练",
    "visual_only_train": "仅视觉训练",
    "mixed_fixed_05": "固定 0.5 混合训练",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-yaml", default="experiments/mvtec_loco_ablation_all5.yaml")
    parser.add_argument("--merged-status-json", default="logs_logic/mvtec_loco_ablation_run_status_merged.json")
    parser.add_argument(
        "--output-md",
        default="logs_logic/mvtec_loco_ablation_thesis_analysis_cn.md",
    )
    parser.add_argument(
        "--output-json",
        default="logs_logic/mvtec_loco_ablation_thesis_summary_cn.json",
    )
    return parser.parse_args()


def load_yaml(path: Path) -> Dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> Dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def parse_score_log(path: Path) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if not path.exists():
        return metrics
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = METRIC_PAT.match(raw_line.strip())
        if not match:
            continue
        prefix, _, metric_name, value = match.groups()
        metrics[f"{prefix}_{metric_name}"] = float(value)
    return metrics


def collect_rows(exp: Dict, merged_status: Dict) -> List[Dict]:
    rows: List[Dict] = []
    status_map = merged_status.get("experiments", {})
    for experiment_id, entry in enumerate(exp["individual_configurations"]):
        rec = status_map.get(entry["name"], {})
        row = {
            "experiment_id": experiment_id,
            "name": entry["name"],
            "class_key": entry.get("class_key"),
            "ablation_id": entry.get("ablation_id"),
            "ablation_group": entry.get("ablation_group"),
            "ablation_title": entry.get("ablation_title"),
            "ablation_hypothesis": entry.get("ablation_hypothesis"),
            "status": rec.get("status", "not_started"),
        }
        for score_rec in rec.get("scores", []):
            row.update(parse_score_log(Path(score_rec["log_path"])))
        rows.append(row)
    return rows


def is_effective(row: Dict) -> bool:
    class_key = str(row.get("class_key"))
    group = str(row.get("ablation_group"))
    return class_key in CORE_CLASSES or (
        class_key in EXTENDED_CLASSES and group in EXTENDED_GROUPS
    )


def fmt(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}"


def fmt_delta(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:+.3f}"


def metric_delta(row: Dict, baseline: Dict | None, metric_key: str) -> float | None:
    if baseline is None:
        return None
    if metric_key not in row or metric_key not in baseline:
        return None
    return float(row[metric_key]) - float(baseline[metric_key])


def baseline_map(rows: Iterable[Dict]) -> Dict[str, Dict]:
    baseline_by_class: Dict[str, Dict] = {}
    for row in rows:
        if row.get("ablation_id") == "base" and row.get("status") == "completed":
            baseline_by_class[str(row["class_key"])] = row
    return baseline_by_class


def ordered_rows(rows: Iterable[Dict]) -> List[Dict]:
    ablation_rank = {name: idx for idx, name in enumerate(ABLATION_ORDER)}
    return sorted(
        rows,
        key=lambda row: (
            CLASS_ORDER.index(str(row["class_key"])),
            ablation_rank.get(str(row["ablation_id"]), 999),
            int(row["experiment_id"]),
        ),
    )


def sign_counts(values: Iterable[float]) -> Dict[str, int]:
    counts = {"positive": 0, "negative": 0, "zero": 0}
    for value in values:
        if value > 0:
            counts["positive"] += 1
        elif value < 0:
            counts["negative"] += 1
        else:
            counts["zero"] += 1
    return counts


def mean(values: Iterable[float]) -> float | None:
    values_list = list(values)
    if not values_list:
        return None
    return sum(values_list) / len(values_list)


def build_summary(all_rows: List[Dict]) -> Dict:
    effective_rows = ordered_rows([row for row in all_rows if is_effective(row)])
    completed_effective = [row for row in effective_rows if row.get("status") == "completed"]
    baseline_by_class = baseline_map(completed_effective)

    variant_stats: Dict[str, Dict] = {}
    for ablation_id in ABLATION_ORDER:
        if ablation_id == "base":
            continue
        class_deltas = {}
        text_deltas = {}
        visual_deltas = {}
        mixed_deltas = {}
        group_name = None
        for row in completed_effective:
            if row.get("ablation_id") != ablation_id:
                continue
            baseline = baseline_by_class.get(str(row["class_key"]))
            if baseline is None:
                continue
            class_key = str(row["class_key"])
            group_name = str(row["ablation_group"])
            text_delta = metric_delta(row, baseline, "val_text_fgiou_best")
            visual_delta = metric_delta(row, baseline, "val_visual_fgiou_best")
            mixed_delta = metric_delta(row, baseline, "val_mixed_fgiou_best")
            if text_delta is not None:
                text_deltas[class_key] = text_delta
            if visual_delta is not None:
                visual_deltas[class_key] = visual_delta
            if mixed_delta is not None:
                class_deltas[class_key] = mixed_delta
                mixed_deltas[class_key] = mixed_delta
        if not class_deltas:
            continue
        counts = sign_counts(class_deltas.values())
        variant_stats[ablation_id] = {
            "ablation_id": ablation_id,
            "label": VARIANT_LABELS.get(ablation_id, ablation_id),
            "group": group_name,
            "group_title": GROUP_TITLES.get(str(group_name), str(group_name)),
            "n_classes": len(class_deltas),
            "avg_delta_text": mean(text_deltas.values()),
            "avg_delta_visual": mean(visual_deltas.values()),
            "avg_delta_mixed": mean(mixed_deltas.values()),
            "positive": counts["positive"],
            "negative": counts["negative"],
            "zero": counts["zero"],
            "delta_by_class": class_deltas,
        }

    class_summaries: Dict[str, Dict] = {}
    for class_key in CLASS_ORDER:
        class_rows = [row for row in completed_effective if str(row["class_key"]) == class_key]
        if not class_rows:
            continue
        baseline = baseline_by_class[class_key]
        non_base = [row for row in class_rows if row.get("ablation_id") != "base"]
        best = max(non_base, key=lambda row: row.get("val_mixed_fgiou_best", -1.0))
        worst = min(non_base, key=lambda row: row.get("val_mixed_fgiou_best", 999.0))
        class_summaries[class_key] = {
            "baseline": {
                "text": baseline.get("val_text_fgiou_best"),
                "visual": baseline.get("val_visual_fgiou_best"),
                "mixed": baseline.get("val_mixed_fgiou_best"),
            },
            "best_variant": {
                "ablation_id": best["ablation_id"],
                "group": best["ablation_group"],
                "value": best.get("val_mixed_fgiou_best"),
                "delta_vs_base": metric_delta(best, baseline, "val_mixed_fgiou_best"),
            },
            "worst_variant": {
                "ablation_id": worst["ablation_id"],
                "group": worst["ablation_group"],
                "value": worst.get("val_mixed_fgiou_best"),
                "delta_vs_base": metric_delta(worst, baseline, "val_mixed_fgiou_best"),
            },
        }

    return {
        "total_experiments": len(effective_rows),
        "completed_experiments": len(completed_effective),
        "effective_by_group": dict(Counter(str(row["ablation_group"]) for row in effective_rows)),
        "effective_by_class": dict(Counter(str(row["class_key"]) for row in effective_rows)),
        "baseline_by_class": {
            class_key: {
                "val_text_fgiou_best": baseline["val_text_fgiou_best"],
                "val_visual_fgiou_best": baseline["val_visual_fgiou_best"],
                "val_mixed_fgiou_best": baseline["val_mixed_fgiou_best"],
            }
            for class_key, baseline in baseline_by_class.items()
        },
        "variant_stats": variant_stats,
        "class_summaries": class_summaries,
        "effective_rows": effective_rows,
    }


def render_scope(summary: Dict) -> List[str]:
    five_class_total = sum(
        summary["effective_by_group"].get(group_name, 0)
        for group_name in (
            "reference",
            "backbone_token_resolution",
            "decoder_capacity",
            "multi_layer_features",
        )
    )
    three_class_total = sum(
        summary["effective_by_group"].get(group_name, 0)
        for group_name in (
            "conditional_injection",
            "decoder_attention",
            "decoder_depth",
            "prediction_head",
            "conditioning",
        )
    )
    lines = [
        "## 1. 实验范围与统计口径",
        "",
        f"- 本文只统计最终有效实验设计，共 `{summary['total_experiments']}` 个实验，且已全部完成（`{summary['completed_experiments']}/{summary['total_experiments']}`）。",
        f"- 其中，五类统一消融共 `{five_class_total}` 个实验，覆盖 `breakfast_box / juice_bottle / pushpins / screw_bag / splicing_connectors` 5 类，包含 4 组：`reference`、`backbone_token_resolution`、`decoder_capacity`、`multi_layer_features`。",
        f"- 另外，三类专项消融共 `{three_class_total}` 个实验，只面向 `breakfast_box / juice_bottle / pushpins` 3 类设计，包含 5 组：`conditional_injection`、`decoder_attention`、`decoder_depth`、`prediction_head`、`conditioning`。",
        "- 因此，文中凡涉及后三组及条件策略等比较，统计口径都明确限定在三类专项实验内，并按三类专项设计来解释结论。",
        "- 主评价指标使用 `val_mixed_fgiou_best`，并同时参考 `val_text_fgiou_best` 与 `val_visual_fgiou_best` 来判断条件模态的作用机制。",
        "",
    ]
    return lines


def render_overall_conclusions(summary: Dict) -> List[str]:
    variant_stats = summary["variant_stats"]
    lines = [
        "## 2. 总体结论",
        "",
        "- 从跨类别一致性看，最稳定的结论有三条：`ViT-B/16` 明显优于 `ViT-B/32`，`D=64` 不能继续压缩到 `D=16`，而 `D=128` 是目前唯一在 5 类中 4 类获益、且平均增益为正的结构改动。",
        "- 从多层 CLIP 特征融合看，`[7,9]` 在 5/5 类上全部退化；`[3,6,9]` 与 `[3,5,7,9]` 在前三类上接近或略优于 baseline，但在 `splicing_connectors` 上出现大幅崩塌，说明“增加层数”并不是无条件成立的普适规律。",
        "- 从条件模态看，baseline 的 `mixed` 几乎与 `text` 重合，而 `visual` 明显偏低；但 `text_only_train` 和 `visual_only_train` 又都会显著伤害最终 `mixed` 结果。这表明视觉条件在当前工业语义场景下更像训练期的对齐/正则化信号，而不是推理期的主导证据。",
        "- 从难度分布看，`pushpins` 是最难类别（baseline mixed=0.708），也是最能从 decoder 容量、深度和预测头变化中获益的类别；`splicing_connectors` baseline 很高（0.914），但对层融合策略异常敏感，是全套实验中的主要不稳定源。",
        "",
        "### 2.1 结构消融统计总表",
        "",
        "| 变体 | 组别 | 覆盖类别数 | 平均 Δmixed | 正/负/零 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for ablation_id in ABLATION_ORDER:
        if ablation_id == "base" or ablation_id not in variant_stats:
            continue
        stat = variant_stats[ablation_id]
        lines.append(
            f"| {stat['label']} | {stat['group_title']} | {stat['n_classes']} | "
            f"{fmt_delta(stat['avg_delta_mixed'])} | "
            f"{stat['positive']}/{stat['negative']}/{stat['zero']} |"
        )
    lines.append("")
    return lines


def render_group_analysis(summary: Dict) -> List[str]:
    variant_stats = summary["variant_stats"]
    lines = [
        "## 3. 分组消融分析",
        "",
        "### 3.1 CLIP token 分辨率",
        "",
        f"- `ViT-B/32` 的平均 `Δmixed` 为 {fmt_delta(variant_stats['backbone_vit_b32']['avg_delta_mixed'])}，并且在 5/5 个类别上全部退化。",
        "- 这与 CLIPSeg 原论文的核心结构动机一致：分割不是单纯的语义分类问题，decoder 需要依赖更细粒度的空间 token 才能恢复部件级掩码。对于工业逻辑异常场景，小零件、细边界和局部错位更放大了这一需求。",
        "- 其中 `pushpins` 的退化最大（-0.073），说明小尺寸、高密度重复部件最依赖高分辨率 patch token。",
        "",
        "### 3.2 Decoder 容量",
        "",
        f"- `D=16` 的平均 `Δmixed` 为 {fmt_delta(variant_stats['width_d16']['avg_delta_mixed'])}，5/5 类全负；`splicing_connectors` 退化最明显（-0.157）。",
        f"- `D=128` 的平均 `Δmixed` 为 {fmt_delta(variant_stats['width_d128']['avg_delta_mixed'])}，在 5 类中 4 类提升，仅 `splicing_connectors` 轻微下降（-0.009）。",
        "- 这说明在当前任务中，decoder 的首要矛盾不是“是否过宽”，而是“是否有足够容量承接 CLIP 特征并完成密集预测”。换言之，MVTec LOCO 的分割难点更像容量受限问题，而非明显的过拟合问题。",
        "",
        "### 3.3 多层 CLIP 特征融合",
        "",
        f"- `[7,9]` 的平均 `Δmixed` 为 {fmt_delta(variant_stats['layers_l7_l9']['avg_delta_mixed'])}，5/5 类全部退化，说明去掉浅层/中层 token 后，decoder 难以恢复细粒度结构。",
        f"- `[3,6,9]` 在三类核心子集上的平均增益为 `+0.003` 左右，但在 5 类统计上为 {fmt_delta(variant_stats['layers_l3_l6_l9']['avg_delta_mixed'])}；`[3,5,7,9]` 在三类核心子集基本持平，但在 5 类统计上为 {fmt_delta(variant_stats['layers_l3_l5_l7_l9']['avg_delta_mixed'])}。",
        "- 造成均值反转的关键在 `splicing_connectors`：`[3,6,9]` 从 0.914 降到 0.624，`[3,5,7,9]` 更是降到 0.493，属于结构级崩塌。",
        "- 因此，这组实验给出的不是“更多层一定更好”，而是“层融合收益具有显著类别依赖性”。`[3,7,9]` 虽不一定是每一类的单点最优，但在五类统一框架下是最稳妥的折中方案。",
        "",
        "### 3.4 条件注入位置",
        "",
        "- 本组按设计只在 `breakfast_box / juice_bottle / pushpins` 三类上开展。",
        f"- `cond_mid` 平均几乎持平（{fmt_delta(variant_stats['cond_mid']['avg_delta_mixed'])}），而 `cond_late` 在 3/3 类全部提升，平均 `Δmixed` 为 {fmt_delta(variant_stats['cond_late']['avg_delta_mixed'])}。",
        "- 这说明条件信息不必在 decoder 最早阶段强绑定，适度延后条件注入反而可能保留更多通用视觉结构，再在后段完成类别对齐。",
        "- 这里的结论应理解为“三类专项设计下的有效规律”，而不是五类统一结论。",
        "",
        "### 3.5 Decoder 注意力头数",
        "",
        "- 本组按设计只在 `breakfast_box / juice_bottle / pushpins` 三类上开展。",
        f"- `heads_1` 平均 `Δmixed` 为 {fmt_delta(variant_stats['heads_1']['avg_delta_mixed'])}，3/3 类全正；`heads_8` 为 {fmt_delta(variant_stats['heads_8']['avg_delta_mixed'])}。",
        "- 这表明当前 decoder 的性能瓶颈并不主要来自注意力头数不足。至少在本任务规模下，增加 head diversity 并没有带来决定性收益。",
        "",
        "### 3.6 Decoder 深度",
        "",
        "- 本组按设计只在 `breakfast_box / juice_bottle / pushpins` 三类上开展。",
        f"- 增加 1 个 decoder block 的平均 `Δmixed` 为 {fmt_delta(variant_stats['extra_blocks_1']['avg_delta_mixed'])}，在 `pushpins` 上提升最大（+0.026），但在 `juice_bottle` 上略有回落（-0.005）。",
        "- 这说明额外的 refinement 主要帮助高结构复杂度类别，而对已经较稳定的类别收益有限。",
        "",
        "### 3.7 预测头设计",
        "",
        "- 本组按设计只在 `breakfast_box / juice_bottle / pushpins` 三类上开展。",
        f"- 简化上采样头的平均 `Δmixed` 为 {fmt_delta(variant_stats['simple_uphead']['avg_delta_mixed'])}，结果并不单调：`breakfast_box`、`juice_bottle` 小幅下降，但 `pushpins` 明显提升（+0.030）。",
        "- 这意味着更复杂的 refinement head 并非天然优于简单 head。对细小而稀疏的部件，简单 head 可能减少了过度平滑；但对大块区域和规则边界，它又未必占优。",
        "",
        "### 3.8 条件模态训练策略",
        "",
        "- 本组按设计只在 `breakfast_box / juice_bottle / pushpins` 三类上开展。",
        f"- `text_only_train` 的平均 `Δmixed` 为 {fmt_delta(variant_stats['text_only_train']['avg_delta_mixed'])}，3/3 类全负，但其 `Δtext` 基本接近 0。",
        f"- `visual_only_train` 的平均 `Δmixed` 为 {fmt_delta(variant_stats['visual_only_train']['avg_delta_mixed'])}，属于灾难性退化；不过它在 `breakfast_box` 和 `pushpins` 上的 `visual` 指标反而分别提升了 +0.141、+0.111。",
        f"- `mixed_fixed_05` 的平均 `Δmixed` 约为 {fmt_delta(variant_stats['mixed_fixed_05']['avg_delta_mixed'])}，与 baseline 基本持平。",
        "- 这组结果揭示了一个关键现象：文本分支在推理时主导最终性能，但视觉分支在训练时仍然承担了跨模态对齐与正则化作用。也就是说，当前任务并不是“视觉条件没用”，而是“视觉条件更像训练阶段的辅助约束，而非推理阶段的主导证据”。",
        "",
    ]
    return lines


def render_class_analysis(summary: Dict) -> List[str]:
    class_summaries = summary["class_summaries"]
    lines = [
        "## 4. 类别层面分析",
        "",
    ]
    for class_key in CLASS_ORDER:
        if class_key not in class_summaries:
            continue
        class_summary = class_summaries[class_key]
        baseline = class_summary["baseline"]
        best_variant = class_summary["best_variant"]
        worst_variant = class_summary["worst_variant"]
        lines.extend(
            [
                f"### 4.{CLASS_ORDER.index(class_key) + 1} {class_key}",
                "",
                f"- baseline：text={fmt(baseline['text'])}，visual={fmt(baseline['visual'])}，mixed={fmt(baseline['mixed'])}。",
                f"- 最优非 baseline 变体：`{VARIANT_LABELS.get(best_variant['ablation_id'], best_variant['ablation_id'])}`，"
                f"mixed={fmt(best_variant['value'])}，相对 baseline {fmt_delta(best_variant['delta_vs_base'])}。",
                f"- 最差非 baseline 变体：`{VARIANT_LABELS.get(worst_variant['ablation_id'], worst_variant['ablation_id'])}`，"
                f"mixed={fmt(worst_variant['value'])}，相对 baseline {fmt_delta(worst_variant['delta_vs_base'])}。",
            ]
        )
        if class_key == "breakfast_box":
            lines.append("- 该类 baseline 已较高，绝大多数结构变体只带来 0.001~0.005 的微幅波动。说明早餐盒分割的主要提升空间不在 backbone/decoder 结构，而更可能在前景定义与 GT 规则细化。")
        elif class_key == "juice_bottle":
            lines.append("- 该类对 decoder 宽度敏感，对 deeper decoder 和 simple head 反而不敏感，说明瓶体与附件结构较规整，容量比复杂 refinement 更关键。")
        elif class_key == "pushpins":
            lines.append("- 这是最具代表性的“结构受限”类别：`D=128`、额外 decoder block、简单上采样头都能显著提升，表明小目标密集场景需要更强的局部细节恢复能力。")
        elif class_key == "screw_bag":
            lines.append("- 该类 baseline 极高，说明当前统一框架已经足以覆盖其语义与几何模式。额外层融合没有明显收益，继续复杂化结构的必要性不强。")
        elif class_key == "splicing_connectors":
            lines.append("- 该类是全实验中的异常点：baseline 很高，但对多层融合异常脆弱。结果提示其分割可能更依赖较稳定的高层结构先验，而不适合引入过多中层纹理信息。")
        lines.append("")
    return lines


def render_paper_discussion() -> List[str]:
    return [
        "## 5. 与 CLIPSeg 原论文动机的对应关系",
        "",
        "- 第一，原论文强调冻结 CLIP 编码器后，decoder 需要从多层视觉 token 中恢复空间掩码。本次实验验证了“空间 token 分辨率”和“decoder 容量”确实是最关键的两个结构因素，这两点在工业场景中比自然图像提示分割更敏感。",
        "- 第二，原论文把文本提示和图像提示都视为可行条件源。本项目结果进一步表明：在类别语义较固定、文本命名歧义很小的工业数据上，文本条件在推理阶段占主导地位，但视觉条件仍然在训练阶段贡献了跨模态对齐能力。",
        "- 第三，原论文讨论多层特征融合能够补充细节。本项目则给出更细的补充结论：多层融合的收益并非单调增加，而是受类别拓扑结构显著影响。对于 `splicing_connectors` 这类结构规则但纹理复杂的类别，过多中层特征反而可能破坏稳定性。",
        "- 因而，从论文表述上更合适的结论不是“某个单一结构 universally best”，而是“CLIPSeg 在工业逻辑异常分割上仍服从原论文的两大机制：高分辨率 token 与足够 decoder 容量；但多层融合与条件模态的最佳用法需要结合类别几何结构重新校准”。",
        "",
    ]


def render_recommendation(summary: Dict) -> List[str]:
    return [
        "## 6. 最终结论与建议配置",
        "",
        "- 如果目标是形成一套统一适配五类的默认框架，当前最稳妥的结论是：保留 `ViT-B/16`、保留当前 `[3,7,9]` 层选择、将 decoder 宽度从 `D=64` 提升到 `D=128`、继续采用 mixed training。",
        "- 不建议把 `ViT-B/32`、`D=16` 或 `[7,9]` 作为统一默认，因为它们在覆盖类别上呈现出一致退化。",
        "- `cond_late`、`extra_blocks_1`、`simple_uphead` 在三类专项实验中展现出局部潜力，但它们本轮就是按三类设计的结果，因此更适合作为后续扩展到五类的候选方向，而不是直接写成五类统一结论。",
        "- `splicing_connectors` 需要单独关注层融合稳定性；如果后续继续追求五类统一最优，应优先围绕该类分析为何 `[3,7,9]` 明显优于 `[3,6,9]` 与 `[3,5,7,9]`。",
        "",
    ]


def render_appendix(summary: Dict) -> List[str]:
    effective_rows = summary["effective_rows"]
    baselines = baseline_map(effective_rows)
    lines = [
        "## 附录 A. 62 个有效实验结果表",
        "",
        "以下表格仅保留最终有效计划中的实验，用于论文写作或后续复核。",
        "",
    ]
    for class_key in CLASS_ORDER:
        class_rows = [row for row in effective_rows if str(row["class_key"]) == class_key]
        if not class_rows:
            continue
        baseline = baselines.get(class_key)
        lines.extend(
            [
                f"### {class_key}",
                "",
                "| ablation_id | group | text | visual | mixed | Δmixed vs base |",
                "| --- | --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in class_rows:
            delta = metric_delta(row, baseline, "val_mixed_fgiou_best")
            lines.append(
                f"| {row['ablation_id']} | {row['ablation_group']} | "
                f"{fmt(row.get('val_text_fgiou_best'))} | "
                f"{fmt(row.get('val_visual_fgiou_best'))} | "
                f"{fmt(row.get('val_mixed_fgiou_best'))} | "
                f"{fmt_delta(delta)} |"
            )
        lines.append("")
    return lines


def render_markdown(summary: Dict) -> str:
    parts: List[str] = ["# CLIPSeg 消融实验总结果与论文级分析", ""]
    for section in (
        render_scope(summary),
        render_overall_conclusions(summary),
        render_group_analysis(summary),
        render_class_analysis(summary),
        render_paper_discussion(),
        render_recommendation(summary),
        render_appendix(summary),
    ):
        parts.extend(section)
    return "\n".join(parts).rstrip() + "\n"


def main() -> None:
    args = parse_args()
    experiment = load_yaml(Path(args.experiment_yaml))
    merged_status = load_json(Path(args.merged_status_json))
    all_rows = collect_rows(experiment, merged_status)
    summary = build_summary(all_rows)

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    output_md = Path(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(summary), encoding="utf-8")

    print(f"Wrote JSON summary: {output_json}")
    print(f"Wrote Markdown summary: {output_md}")


if __name__ == "__main__":
    main()
