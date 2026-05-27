#!/usr/bin/env python3
"""Render thesis-style visualizations for LOCO logical inference JSON files."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
import sys
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mvtec_logic.common import resolve_repo_path


DEFAULT_COLORS = [
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
    (57, 59, 121),
    (82, 84, 163),
]

DATASET_DISPLAY_NAMES = {
    "breakfast_box": "早餐盒",
    "juice_bottle": "果汁瓶",
    "pushpins": "图钉",
    "screw_bag": "螺丝包",
    "splicing_connectors": "接线端子",
}

CHINESE_FONT_FILES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
]

CHINESE_FONT_CANDIDATES = [
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Serif CJK SC",
    "Noto Serif CJK JP",
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Zen Hei",
    "DejaVu Sans",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Detailed inference JSON file or directory. Repeat to add multiple inputs.",
    )
    parser.add_argument(
        "--output-dir",
        default="logs_visualization/logic_thesis",
        help="Directory for PNG figures and visualization index.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional maximum number of detailed JSON files to render.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="Figure DPI. Use 220-300 for thesis-quality raster output.",
    )
    parser.add_argument(
        "--format",
        choices=["png"],
        default="png",
        help="Output format. Only PNG is supported.",
    )
    parser.add_argument(
        "--only-anomalies",
        action="store_true",
        help="Render only samples predicted as logical anomalies.",
    )
    parser.add_argument(
        "--include-passed",
        action="store_true",
        help="Also include passed rules in the rule panel. Defaults to failed rules only.",
    )
    return parser.parse_args()


def _safe_stem(text: str) -> str:
    text = str(text).replace("\\", "/")
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_")[:180] or "sample"


def _iter_json_files(inputs: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for item in inputs:
        path = resolve_repo_path(item)
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(f"Input not found: {path}")
    return paths


def _load_image(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(resolve_repo_path(path)).convert("RGB"), dtype=np.float32) / 255.0


def _resize_image(image: np.ndarray, shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    if image.shape[:2] == (h, w):
        return image
    pil = Image.fromarray(np.clip(image * 255.0, 0, 255).astype(np.uint8))
    return np.asarray(pil.resize((w, h), resample=Image.BILINEAR), dtype=np.float32) / 255.0


def _class_maps(detail: Mapping[str, object]) -> Tuple[Dict[str, int], Dict[int, str]]:
    class_id_map = detail["semantic_segmentation"]["class_id_map"]  # type: ignore[index]
    name_to_id = {str(name): int(class_id) for name, class_id in class_id_map.items()}  # type: ignore[union-attr]
    id_to_name = {class_id: name for name, class_id in name_to_id.items()}
    return name_to_id, id_to_name


def _color_map(names: Sequence[str]) -> Dict[str, Tuple[float, float, float]]:
    return {
        name: tuple(float(v) / 255.0 for v in DEFAULT_COLORS[idx % len(DEFAULT_COLORS)])
        for idx, name in enumerate(names)
    }


def _semantic_overlay(
    image: np.ndarray,
    label: np.ndarray,
    id_to_name: Mapping[int, str],
    colors: Mapping[str, Tuple[float, float, float]],
    alpha: float = 0.52,
) -> np.ndarray:
    overlay = image.copy()
    for class_id, name in id_to_name.items():
        mask = label == int(class_id)
        if not np.any(mask):
            continue
        color = np.asarray(colors[name], dtype=np.float32)
        overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color
    return np.clip(overlay, 0.0, 1.0)


def _failed_rule_names(detail: Mapping[str, object]) -> List[str]:
    summary = detail.get("summary", {})
    if isinstance(summary, Mapping):
        failed = summary.get("failed_rules", [])
        return [str(name) for name in failed]
    return []


def _rule_score(rule: Mapping[str, object]) -> float:
    try:
        return float(rule.get("score", 0.0))
    except Exception:
        return 0.0


def _parts_from_failed_rules(failed_rules: Iterable[str], parts: Mapping[str, object]) -> List[str]:
    part_names = list(parts.keys())
    hits = []
    for rule in failed_rules:
        for name in part_names:
            if name in rule and name not in hits:
                hits.append(name)
    return hits


def _violation_heatmap(
    label: np.ndarray,
    name_to_id: Mapping[str, int],
    failed_parts: Sequence[str],
    rule_results: Mapping[str, Mapping[str, object]],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    heat = np.zeros(image_shape, dtype=np.float32)
    failed_set = set(failed_parts)
    max_score = max([_rule_score(rule) for rule in rule_results.values()] + [0.0])
    base_score = max(0.35, min(1.0, max_score))
    for name in failed_set:
        class_id = name_to_id.get(name)
        if class_id is None:
            continue
        heat[label == class_id] = np.maximum(heat[label == class_id], base_score)
    if not np.any(heat) and max_score > 0.0:
        heat[label > 0] = max_score * 0.45
    return heat


def _short_rule_label(rule_name: str) -> str:
    if len(rule_name) <= 42:
        return rule_name
    return rule_name[:39] + "..."


def _display_dataset_name(dataset_key: str) -> str:
    return DATASET_DISPLAY_NAMES.get(dataset_key, dataset_key)


def _font_family() -> List[str]:
    for font_file in CHINESE_FONT_FILES:
        path = Path(font_file)
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    available = {font.name for font in font_manager.fontManager.ttflist}
    selected = [name for name in CHINESE_FONT_CANDIDATES if name in available]
    return selected or ["DejaVu Sans"]


def _draw_rule_panel(ax, detail: Mapping[str, object], include_passed: bool) -> None:
    rule_results = detail.get("rule_results", {})
    if not isinstance(rule_results, Mapping):
        ax.axis("off")
        return
    rows = []
    for name, raw_rule in rule_results.items():
        if not isinstance(raw_rule, Mapping):
            continue
        score = _rule_score(raw_rule)
        passed = bool(raw_rule.get("passed", score <= 0.0))
        if passed and not include_passed:
            continue
        rows.append((str(name), score, str(raw_rule.get("category", "")), bool(raw_rule.get("hard_failure", False))))
    rows.sort(key=lambda item: (item[1], item[3]), reverse=True)
    rows = rows[:12]
    if not rows:
        ax.text(0.02, 0.72, "无规则违反", fontsize=11, color="#2ca02c", transform=ax.transAxes)
        ax.axis("off")
        return
    labels = [_short_rule_label(name) for name, _, _, _ in rows][::-1]
    scores = [score for _, score, _, _ in rows][::-1]
    colors = ["#b2182b" if hard else "#ef8a62" for _, _, _, hard in rows][::-1]
    y = np.arange(len(rows))
    ax.barh(y, scores, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0.0, 1.0)
    ax.set_xlabel("规则违反分数", fontsize=8)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title("规则违反情况", fontsize=11, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _legend_handles(names: Sequence[str], colors: Mapping[str, Tuple[float, float, float]]) -> List[Line2D]:
    handles = []
    for name in names:
        handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="",
                markersize=7,
                markerfacecolor=colors[name],
                markeredgecolor="white",
                label=name,
            )
        )
    return handles


def render_detail(detail_path: Path, output_dir: Path, dpi: int, output_format: str, include_passed: bool) -> Dict[str, object]:
    detail = json.loads(detail_path.read_text(encoding="utf-8"))
    image = _load_image(str(detail["image_path"]))
    label = np.asarray(detail["semantic_segmentation"]["label_map"], dtype=np.int32)
    image = _resize_image(image, label.shape)
    name_to_id, id_to_name = _class_maps(detail)
    ordered_names = [name for name, _ in sorted(name_to_id.items(), key=lambda item: item[1])]
    colors = _color_map(ordered_names)
    overlay = _semantic_overlay(image, label, id_to_name, colors)
    failed_rules = _failed_rule_names(detail)
    parts = detail.get("parts", {})
    if not isinstance(parts, Mapping):
        parts = {}
    failed_parts = _parts_from_failed_rules(failed_rules, parts)
    rule_results = detail.get("rule_results", {})
    if not isinstance(rule_results, Mapping):
        rule_results = {}
    heat = _violation_heatmap(label, name_to_id, failed_parts, rule_results, label.shape)
    summary = detail.get("summary", {})
    is_anomaly = bool(summary.get("is_logical_anomaly", False)) if isinstance(summary, Mapping) else False
    anomaly_score = float(summary.get("logical_anomaly_score", 0.0)) if isinstance(summary, Mapping) else 0.0
    hard_failure = bool(summary.get("hard_failure", False)) if isinstance(summary, Mapping) else False
    dataset_key = str(detail.get("dataset_key", "dataset"))
    dataset_name = _display_dataset_name(dataset_key)

    plt.rcParams.update(
        {
            "font.family": _font_family(),
            "axes.titlesize": 11,
            "axes.labelsize": 8,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.unicode_minus": False,
        }
    )
    fig = plt.figure(figsize=(17.2, 8.8), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.35, 1.05], height_ratios=[1.0, 0.11])
    ax_img = fig.add_subplot(grid[0, 0])
    ax_seg = fig.add_subplot(grid[0, 1])
    ax_rules = fig.add_subplot(grid[0, 2])
    ax_legend = fig.add_subplot(grid[1, :])

    ax_img.imshow(image)
    ax_img.set_title(f"正常{dataset_name}图像", pad=10)
    ax_img.axis("off")

    ax_seg.imshow(overlay)
    if np.any(heat > 0):
        ax_seg.imshow(heat, cmap="OrRd", alpha=np.clip(heat, 0.0, 0.86) * 0.50, vmin=0.0, vmax=1.0)
    ax_seg.set_title(f"具体逻辑异常类别的{dataset_name}图像", pad=10)
    ax_seg.axis("off")

    _draw_rule_panel(ax_rules, detail, include_passed=include_passed)
    ax_legend.axis("off")
    handles = _legend_handles(ordered_names, colors)
    ncol = min(5, max(1, math.ceil(len(handles) / 2)))
    ax_legend.legend(
        handles=handles,
        loc="center",
        ncol=ncol,
        frameon=False,
        fontsize=8.5,
        columnspacing=1.2,
        handletextpad=0.4,
    )

    rel = detail.get("image_rel_path") or detail.get("image_path")
    title = (
        f"{dataset_name} | {rel} | "
        f"预测={'逻辑异常' if is_anomaly else '正常'} | "
        f"分数={anomaly_score:.3f} | 严格违反={'是' if hard_failure else '否'}"
    )
    fig.suptitle(title, fontsize=12, y=1.01)

    rel_stem = str(Path(str(rel)).with_suffix(""))
    stem = _safe_stem(f"{dataset_key}_{rel_stem}")
    sample_dir = output_dir / dataset_key
    sample_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    if output_format == "png":
        out = sample_dir / f"{stem}.png"
        fig.savefig(out, dpi=dpi, bbox_inches="tight")
        outputs.append(str(out))
    plt.close(fig)
    return {
        "detail_path": str(detail_path),
        "image_path": detail.get("image_path"),
        "image_rel_path": rel,
        "dataset_key": dataset_key,
        "is_logical_anomaly": is_anomaly,
        "logical_anomaly_score": anomaly_score,
        "failed_rules": failed_rules,
        "outputs": outputs,
    }


def main() -> None:
    args = parse_args()
    detail_paths = _iter_json_files(args.input)
    if args.max_images is not None:
        detail_paths = detail_paths[: args.max_images]
    out_dir = resolve_repo_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, detail_path in enumerate(detail_paths, start=1):
        detail = json.loads(detail_path.read_text(encoding="utf-8"))
        summary = detail.get("summary", {})
        predicted = bool(summary.get("is_logical_anomaly", False)) if isinstance(summary, Mapping) else False
        if args.only_anomalies and not predicted:
            continue
        record = render_detail(
            detail_path=detail_path,
            output_dir=out_dir,
            dpi=args.dpi,
            output_format=args.format,
            include_passed=args.include_passed,
        )
        records.append(record)
        if idx % 25 == 0:
            print(f"rendered {idx}/{len(detail_paths)}", flush=True)
    index_path = out_dir / "visualization_index.json"
    index_path.write_text(json.dumps({"records": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(records)} visualizations. Index: {index_path}")


if __name__ == "__main__":
    main()
