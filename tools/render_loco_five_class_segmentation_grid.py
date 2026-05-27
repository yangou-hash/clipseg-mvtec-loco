#!/usr/bin/env python3
"""Render a 5x3 MVTec LOCO semantic segmentation summary figure.

This script intentionally follows the existing LOCO logic-visualization pipeline:
1. load the same checkpoint ids used by tools/batch_loco_logic_infer.py;
2. build the fixed support conditionals with text_weight=0.5;
3. infer the semantic_segmentation.label_map the same way as _infer_one();
4. render a compact original / colored semantic mask / Chinese legend grid.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from torchvision.transforms import InterpolationMode

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from general_utils import build_model_from_config, filter_args, get_attribute
from mvtec_logic.common import resolve_repo_path
from mvtec_logic.loco_inference import (
    _build_support_dataset,
    _fixed_support_lookup,
    _infer_conditional,
    _semantic_from_probs,
)


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    title_cn: str
    config_path: Path
    checkpoint_id: str


DATASETS: Tuple[DatasetSpec, ...] = (
    DatasetSpec("breakfast_box", "早餐盒", Path("configs/mvtec_loco_breakfast/dataset_config.yaml"), "mvtec-breakfast-rd64-maskedmix-352"),
    DatasetSpec("juice_bottle", "果汁瓶", Path("configs/mvtec_loco_juice/dataset_config.yaml"), "mvtec-juice-rd64-maskedmix-352"),
    DatasetSpec("pushpins", "图钉盒", Path("configs/mvtec_loco_pushpins/dataset_config.yaml"), "mvtec-pushpins-rd64-maskedmix-352"),
    DatasetSpec("screw_bag", "螺丝袋", Path("configs/mvtec_loco_screw_bag/dataset_config.yaml"), "mvtec-screw-bag-rd64-maskedmix-352"),
    DatasetSpec("splicing_connectors", "接线端子", Path("configs/mvtec_loco_splicing_connectors/dataset_config.yaml"), "mvtec-splicing-connectors-rd64-maskedmix-352"),
)

CLASS_NAME_CN: Dict[str, str] = {
    "nectarine": "油桃",
    "tangerine": "橘子",
    "cereals": "谷物",
    "banana_chips": "香蕉片",
    "almonds": "杏仁",
    "white_plastic_breakfast_box": "白色塑料早餐盒",
    "bottle_cap": "瓶盖",
    "lower_label": "下部标签",
    "lemon_upper_label": "柠檬上标签",
    "banana_upper_label": "香蕉上标签",
    "cherry_upper_label": "樱桃上标签",
    "lemon_juice_liquid": "柠檬果汁液体",
    "banana_juice_liquid": "香蕉果汁液体",
    "cherry_juice_liquid": "樱桃果汁液体",
    "pushpin": "图钉",
    "vertical_divider": "竖直隔板",
    "transparent_plastic_bag": "透明塑料袋",
    "screw_head": "螺丝头",
    "short_screw_shaft": "短螺杆",
    "long_screw_shaft": "长螺杆",
    "round_nut": "圆螺母",
    "hex_nut": "六角螺母",
    "two_clamp_left_terminal": "两夹左端子",
    "two_clamp_right_terminal": "两夹右端子",
    "two_clamp_wire": "两夹导线",
    "five_clamp_left_terminal": "五夹左端子",
    "five_clamp_right_terminal": "五夹右端子",
    "five_clamp_wire": "五夹导线",
    "three_clamp_left_terminal": "三夹左端子",
    "three_clamp_right_terminal": "三夹右端子",
    "three_clamp_wire": "三夹导线",
}

FALLBACK_COLORS: Tuple[Tuple[int, int, int], ...] = (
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
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="logs_visualization/loco_five_classes_segmentation_grid.png")
    parser.add_argument("--metadata-output", default=None)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.15, help="Require best class probability to exceed runner-up by this margin.")
    parser.add_argument("--min-component-area", type=int, default=160, help="Drop per-class connected components smaller than this.")
    parser.add_argument("--text-weight", type=float, default=0.5)
    parser.add_argument("--weights-file", default="weights.pth")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--legend-width", type=int, default=352)
    parser.add_argument("--gap", type=int, default=0)
    parser.add_argument("--mask-render", choices=["solid", "overlay"], default="overlay")
    parser.add_argument("--alpha", type=float, default=0.52)
    parser.add_argument("--prefer-split", choices=["train", "val"], default="val")
    return parser.parse_args()


def load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def read_yaml(path: Path) -> Dict:
    return yaml.safe_load(resolve_repo_path(path).read_text(encoding="utf-8"))


def load_model(checkpoint_id: str, weights_file: str, device: torch.device):
    config_path = resolve_repo_path(Path("logs") / checkpoint_id / "config.json")
    train_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    state = torch.load(resolve_repo_path(Path("logs") / checkpoint_id / weights_file), map_location="cpu")
    model = build_model_from_config(
        train_cfg,
        state_dict=state,
        strict=False,
        checkpoint_label=f"{checkpoint_id}/{weights_file}",
    )
    model.to(device)
    model.eval()
    return model, train_cfg


def resolve_image_root(config: Mapping[str, object], dataset_key: str) -> Path:
    configured = resolve_repo_path(str(config["image_root"]))
    if configured.exists():
        return configured
    fallback = resolve_repo_path(Path("orig_512") / dataset_key)
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"Image root not found: {configured} or {fallback}")


def choose_normal_entry(config: Mapping[str, object], prefer_split: str, rng: random.Random) -> Tuple[str, Dict]:
    manifest = json.loads(resolve_repo_path(str(config["split_file"])).read_text(encoding="utf-8"))
    for split in [prefer_split, "train" if prefer_split == "val" else "val"]:
        entries = [entry for entry in manifest.get(split, []) if entry.get("source") == "good" and "/good/" in entry.get("path", "")]
        if entries:
            return split, rng.choice(entries)
    raise RuntimeError("No normal/good image found in split manifest")


def load_image_tensor(image_path: Path, image_size: int) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return transform(Image.open(image_path).convert("RGB"))


def class_color(cls: Mapping[str, object], index: int) -> Tuple[int, int, int]:
    # Match tools/visualize_loco_logic_report.py: use visualization palette, not dataset mask colors.
    del cls
    return FALLBACK_COLORS[index % len(FALLBACK_COLORS)]


def class_cn_name(name: str) -> str:
    return CLASS_NAME_CN.get(name, name.replace("_", " "))


def prepare_conditionals(model, train_cfg: Mapping[str, object], classes: Sequence[Mapping[str, object]], text_weight: float, device: torch.device):
    support_dataset = _build_support_dataset(train_cfg)
    supports = _fixed_support_lookup(support_dataset)
    conds: Dict[str, torch.Tensor] = {}
    support_meta: Dict[str, str] = {}
    for cls in classes:
        name = str(cls["name"])
        prompt = str(cls["prompt"])
        support = supports[name]
        conds[name] = _infer_conditional(
            model=model,
            prompt=prompt,
            support_image=support["support_image"],
            support_mask=support["support_mask"],
            text_weight=text_weight,
            device=str(device),
        )
        support_meta[name] = str(support["support_rel_path"])
    return conds, support_meta


def _filter_components(label_map: np.ndarray, classes: Sequence[Mapping[str, object]], min_component_area: int) -> np.ndarray:
    if min_component_area <= 1:
        return label_map
    cleaned = np.zeros_like(label_map, dtype=np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    for cls in classes:
        class_id = int(cls["class_id"])
        mask = (label_map == class_id).astype(np.uint8)
        if mask.sum() == 0:
            continue
        # Close tiny holes, then remove isolated/striped noise islands.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for idx in range(1, n):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area >= min_component_area:
                cleaned[comp == idx] = class_id
    return cleaned


def infer_label_map(
    model,
    image_path: Path,
    image_size: int,
    classes: Sequence[Mapping[str, object]],
    conds: Mapping[str, torch.Tensor],
    threshold: float,
    margin: float,
    min_component_area: int,
    device: torch.device,
) -> Tuple[np.ndarray, Dict[str, float]]:
    query = load_image_tensor(image_path, image_size).unsqueeze(0).to(device)
    probs_by_name: Dict[str, np.ndarray] = {}
    max_probs: Dict[str, float] = {}
    names = [str(cls["name"]) for cls in classes]
    for cls in classes:
        name = str(cls["name"])
        with torch.no_grad():
            pred, _, _, _ = model(query, conds[name], return_features=True)
            prob = torch.sigmoid(pred)[0, 0].detach().cpu().numpy()
        probs_by_name[name] = prob
        max_probs[name] = float(prob.max())

    prob_stack = np.stack([probs_by_name[name] for name in names], axis=0)
    best_idx = np.argmax(prob_stack, axis=0)
    best = np.max(prob_stack, axis=0)
    if prob_stack.shape[0] > 1:
        second = np.partition(prob_stack, -2, axis=0)[-2]
    else:
        second = np.zeros_like(best)
    confident = (best >= threshold) & ((best - second) >= margin)
    label_map = np.zeros(best.shape, dtype=np.uint8)
    for idx, cls in enumerate(classes):
        label_map[(best_idx == idx) & confident] = int(cls["class_id"])
    label_map = _filter_components(label_map, classes, min_component_area=min_component_area)
    return label_map, max_probs


def resize_rgb(path: Path, size: int) -> Image.Image:
    return Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)


def render_mask(original: Image.Image, label: np.ndarray, classes: Sequence[Mapping[str, object]], size: int, mode: str, alpha: float) -> Image.Image:
    if label.shape != (size, size):
        label_img = Image.fromarray(label.astype(np.uint8), mode="L")
        label = np.asarray(label_img.resize((size, size), Image.Resampling.NEAREST), dtype=np.uint8)
    color_layer = np.zeros((size, size, 3), dtype=np.uint8)
    for idx, cls in enumerate(classes):
        color_layer[label == int(cls["class_id"])] = class_color(cls, idx)
    if mode == "solid":
        return Image.fromarray(color_layer)
    base = np.asarray(original).astype(np.float32)
    fg = label > 0
    out = base.copy()
    out[fg] = (1.0 - alpha) * out[fg] + alpha * color_layer[fg].astype(np.float32)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def render_legend(spec: DatasetSpec, classes: Sequence[Mapping[str, object]], size: Tuple[int, int], rel_path: str) -> Image.Image:
    width, height = size
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = load_font(24, bold=True)
    font = load_font(18)
    small_font = load_font(13)
    y = 10
    draw.text((12, y), f"{spec.title_cn} 图例", fill=(0, 0, 0), font=title_font)
    y += 34
    draw.text((12, y), f"正常样本：{rel_path}", fill=(70, 70, 70), font=small_font)
    y += 23
    draw.text((12, y), "分割来源：logic_thesis 同款语义 label_map", fill=(70, 70, 70), font=small_font)
    y += 22
    draw.line((10, y, width - 10, y), fill=(220, 220, 220), width=1)
    y += 10
    row_h = max(24, min(36, (height - y - 8) // max(len(classes), 1)))
    for idx, cls in enumerate(classes):
        name = str(cls["name"])
        color = class_color(cls, idx)
        draw.rectangle((12, y + 3, 32, y + 23), fill=color, outline=(0, 0, 0))
        draw.text((42, y), f"{int(cls['class_id'])}. {class_cn_name(name)}", fill=(0, 0, 0), font=font)
        y += row_h
    return img


def paste_grid(rows: Sequence[Sequence[Image.Image]], gap: int) -> Image.Image:
    widths = [max(row[c].width for row in rows) for c in range(len(rows[0]))]
    heights = [max(cell.height for cell in row) for row in rows]
    canvas = Image.new("RGB", (sum(widths) + gap * 2, sum(heights) + gap * (len(rows) - 1)), "white")
    y = 0
    for r, row in enumerate(rows):
        x = 0
        for c, cell in enumerate(row):
            canvas.paste(cell, (x, y))
            x += widths[c] + gap
        y += heights[r] + gap
    return canvas


def process_spec(spec: DatasetSpec, args: argparse.Namespace, rng: random.Random, device: torch.device) -> Tuple[List[Image.Image], Dict]:
    config = read_yaml(spec.config_path)
    classes = list(config["classes"])
    split, entry = choose_normal_entry(config, args.prefer_split, rng)
    rel_path = entry["path"]
    image_path = resolve_image_root(config, spec.key) / rel_path

    model, train_cfg = load_model(spec.checkpoint_id, args.weights_file, device)
    conds, support_meta = prepare_conditionals(model, train_cfg, classes, args.text_weight, device)
    label, max_probs = infer_label_map(
        model, image_path, int(train_cfg["image_size"]), classes, conds,
        args.threshold, args.margin, args.min_component_area, device
    )

    original = resize_rgb(image_path, args.image_size)
    mask = render_mask(original, label, classes, args.image_size, args.mask_render, args.alpha)
    legend = render_legend(spec, classes, (args.legend_width, args.image_size), rel_path)
    metadata = {
        "dataset_key": spec.key,
        "title_cn": spec.title_cn,
        "checkpoint_id": spec.checkpoint_id,
        "weights_file": args.weights_file,
        "dataset_config": str(spec.config_path),
        "split": split,
        "image_rel_path": rel_path,
        "threshold": args.threshold,
        "margin": args.margin,
        "min_component_area": args.min_component_area,
        "text_weight": args.text_weight,
        "method": "batch_loco_logic_infer/_semantic_from_probs label_map + visualize_loco_logic_report-style rendering",
        "classes": [
            {
                "class_id": int(cls["class_id"]),
                "name": str(cls["name"]),
                "name_cn": class_cn_name(str(cls["name"])),
                "prompt": str(cls["prompt"]),
                "color": list(class_color(cls, i)),
                "support_rel_path": support_meta[str(cls["name"])],
                "max_probability": max_probs[str(cls["name"])],
                "predicted_pixels": int((label == int(cls["class_id"])).sum()),
            }
            for i, cls in enumerate(classes)
        ],
    }
    return [original, mask, legend], metadata


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    rng = random.Random(args.seed)
    rows: List[List[Image.Image]] = []
    metadata = {
        "seed": args.seed,
        "device": str(device),
        "layout": "5 rows x 3 columns: original, colored semantic mask, Chinese legend",
        "datasets": [],
    }
    for spec in DATASETS:
        print(f"[LOCO] {spec.key}: {spec.checkpoint_id}", flush=True)
        row, record = process_spec(spec, args, rng, device)
        rows.append(row)
        metadata["datasets"].append(record)
    output = resolve_repo_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    paste_grid(rows, args.gap).save(output)
    meta_output = resolve_repo_path(args.metadata_output) if args.metadata_output else output.with_suffix(".json")
    meta_output.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved image: {output}")
    print(f"saved metadata: {meta_output}")


if __name__ == "__main__":
    main()
