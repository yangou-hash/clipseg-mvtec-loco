"""Shared utilities for MVTec LOCO logical-anomaly rule building."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import yaml
from PIL import Image

from datasets.mvtec_loco_breakfast import MVTecLocoBreakfastPromptDataset
from datasets.mvtec_loco_juice import MVTecLocoJuicePromptDataset
from datasets.mvtec_loco_pushpins import MVTecLocoPushpinsPromptDataset
from datasets.mvtec_loco_screw_bag import MVTecLocoScrewBagPromptDataset
from datasets.mvtec_loco_splicing_connectors import MVTecLocoSplicingConnectorsPromptDataset
from mvtec_logic.common import resolve_repo_path
from mvtec_logic.components import extract_part_features, extract_part_features_with_reference_mask


DEFAULT_RULE_QUANTILES = {
    "area_low": 0.05,
    "area_high": 0.95,
    "position_low": 0.01,
    "position_high": 0.99,
    "component_low": 0.05,
    "component_high": 0.95,
}

DEFAULT_LOCO_SPLITS = (
    "train/good",
    "validation/good",
    "test/good",
)


@dataclass(frozen=True)
class LocoPart:
    class_id: int
    name: str
    prompt: str
    color: Tuple[int, int, int] | None
    role: str | None


def load_dataset_config(dataset_config_path: str | Path) -> Dict:
    path = resolve_repo_path(dataset_config_path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_parts(dataset_config_path: str | Path) -> List[LocoPart]:
    config = load_dataset_config(dataset_config_path)
    parts: List[LocoPart] = []
    for cls in config["classes"]:
        color_raw = cls.get("color")
        parts.append(
            LocoPart(
                class_id=int(cls["class_id"]),
                name=str(cls["name"]),
                prompt=str(cls["prompt"]),
                color=tuple(int(v) for v in color_raw) if color_raw is not None else None,
                role=str(cls["role"]) if "role" in cls else None,
            )
        )
    return parts


def get_parts_by_name(dataset_config_path: str | Path) -> Dict[str, LocoPart]:
    return {part.name: part for part in load_parts(dataset_config_path)}


def get_color_map(dataset_config_path: str | Path) -> Dict[str, Tuple[int, int, int]]:
    return {
        part.name: part.color
        for part in load_parts(dataset_config_path)
        if part.color is not None
    }


def _quantile_range(values: Sequence[float], low_q: float, high_q: float) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("Cannot compute a quantile range from an empty sequence.")
    return {
        "min": float(np.quantile(arr, low_q)),
        "max": float(np.quantile(arr, high_q)),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "count": int(arr.size),
    }


def quantile_range(values: Sequence[float], low_q: float, high_q: float) -> Dict[str, float]:
    return _quantile_range(values, low_q, high_q)


def collect_mask_paths(mask_roots: Iterable[str | Path], splits: Sequence[str] = DEFAULT_LOCO_SPLITS) -> List[Path]:
    paths: List[Path] = []
    for root in mask_roots:
        root_path = resolve_repo_path(root)
        for split in splits:
            split_path = root_path / split
            if split_path.exists():
                paths.extend(sorted(split_path.glob("*.png")))
    if not paths:
        raise RuntimeError("No mask files were found for rule building.")
    return paths


def load_rgb(path: str | Path) -> np.ndarray:
    image_path = resolve_repo_path(path)
    return np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)


def instantiate_dataset_parser(dataset_key: str):
    if dataset_key == "breakfast_box":
        config = load_dataset_config("configs/mvtec_loco_breakfast/dataset_config.yaml")
        parser = MVTecLocoBreakfastPromptDataset.__new__(MVTecLocoBreakfastPromptDataset)
        parser.background_color = tuple(config["background"]["color"])
        parser.class_colors = [tuple(cls["color"]) for cls in config["classes"]]
        class_names = [str(cls["name"]) for cls in config["classes"]]
        return parser, class_names

    if dataset_key == "juice_bottle":
        config = load_dataset_config("configs/mvtec_loco_juice/dataset_config.yaml")
        parser = MVTecLocoJuicePromptDataset.__new__(MVTecLocoJuicePromptDataset)
        parser.classes = config["classes"]
        parser.color_to_class = {}
        parser.cap_color = None
        parser.lower_label_color = None
        parser.upper_label_colors = set()
        parser.liquid_colors = set()
        parser.min_component_area = 64
        for cls in config["classes"]:
            color = tuple(int(v) for v in cls["color"])
            parser.color_to_class[color] = int(cls["class_id"])
            role = str(cls.get("role", "")).strip().lower()
            if role == "cap":
                parser.cap_color = color
            elif role == "lower_label":
                parser.lower_label_color = color
            elif role == "upper_label":
                parser.upper_label_colors.add(color)
            elif role == "liquid":
                parser.liquid_colors.add(color)
        class_names = [str(cls["name"]) for cls in config["classes"]]
        return parser, class_names

    if dataset_key == "pushpins":
        config = load_dataset_config("configs/mvtec_loco_pushpins/dataset_config.yaml")
        parser = MVTecLocoPushpinsPromptDataset.__new__(MVTecLocoPushpinsPromptDataset)
        parser.background_color = tuple(config["background"]["color"])
        parser.use_color_prior = True
        parser.pin_palette = {
            tuple(int(x) for x in color)
            for color in config.get("pushpin_palette", [])
        }
        parser.divider_palette = {
            tuple(int(x) for x in color)
            for color in config.get("vertical_divider_palette", [])
        }
        rule = config.get("vertical_rule", {})
        parser.vrule_max_width = int(rule.get("max_width", 8))
        parser.vrule_min_height = int(rule.get("min_height", 40))
        parser.vrule_min_aspect_ratio = float(rule.get("min_aspect_ratio", 6.0))
        parser.vrule_min_area = int(rule.get("min_area", 120))
        class_names = [str(cls["name"]) for cls in config["classes"]]
        return parser, class_names

    if dataset_key == "screw_bag":
        config = load_dataset_config("configs/mvtec_loco_screw_bag/dataset_config.yaml")
        parser = MVTecLocoScrewBagPromptDataset.__new__(MVTecLocoScrewBagPromptDataset)
        parser.background_color = tuple(config["background"]["color"])
        parser.class_colors = [tuple(cls["color"]) for cls in config["classes"]]
        class_names = [str(cls["name"]) for cls in config["classes"]]
        return parser, class_names

    if dataset_key == "splicing_connectors":
        config = load_dataset_config("configs/mvtec_loco_splicing_connectors/dataset_config.yaml")
        parser = MVTecLocoSplicingConnectorsPromptDataset.__new__(MVTecLocoSplicingConnectorsPromptDataset)
        parser.color_to_class = {}
        parser.color_roles = {}
        parser.min_component_area = 64
        parser.upper_region_max_y = 0.45
        for cls in config["classes"]:
            color = tuple(int(v) for v in cls["color"])
            parser.color_to_class[color] = int(cls["class_id"])
            parser.color_roles[color] = str(cls.get("role", "")).strip().lower()
        class_names = [str(cls["name"]) for cls in config["classes"]]
        return parser, class_names

    raise KeyError(f"Unsupported dataset key: {dataset_key}")


def label_from_rgb(rgb: np.ndarray, dataset_key: str) -> Tuple[np.ndarray, List[str]]:
    parser, class_names = instantiate_dataset_parser(dataset_key)
    label = parser._rgb_to_label(rgb).numpy()
    return label, class_names


def masks_from_label(label: np.ndarray, class_names: Sequence[str]) -> Dict[str, np.ndarray]:
    return {name: (label == idx) for idx, name in enumerate(class_names, start=1)}


def reference_mask_for_dataset(dataset_key: str, masks_by_name: Mapping[str, np.ndarray]) -> np.ndarray:
    if dataset_key == "breakfast_box":
        parts = ["white_plastic_breakfast_box"]
    elif dataset_key == "juice_bottle":
        parts = [
            "bottle_cap",
            "lower_label",
            "lemon_upper_label",
            "banana_upper_label",
            "cherry_upper_label",
            "lemon_juice_liquid",
            "banana_juice_liquid",
            "cherry_juice_liquid",
        ]
    elif dataset_key == "pushpins":
        parts = ["pushpin", "vertical_divider"]
    elif dataset_key == "screw_bag":
        parts = ["transparent_plastic_bag"]
    elif dataset_key == "splicing_connectors":
        parts = list(masks_by_name.keys())
    else:
        raise KeyError(f"Unsupported dataset key: {dataset_key}")

    ref = None
    for name in parts:
        mask = masks_by_name.get(name)
        if mask is None:
            continue
        ref = mask.astype(bool) if ref is None else (ref | mask.astype(bool))
    if ref is None:
        raise ValueError(f"Failed to build reference mask for dataset '{dataset_key}'.")
    return ref.astype(bool)


def dataset_key_from_config_path(dataset_config_path: str | Path) -> str:
    config = load_dataset_config(dataset_config_path)
    dataset_name = str(config.get("dataset_name", "")).lower()
    if "breakfast" in dataset_name:
        return "breakfast_box"
    if "juice" in dataset_name:
        return "juice_bottle"
    if "pushpins" in dataset_name:
        return "pushpins"
    if "screw_bag" in dataset_name:
        return "screw_bag"
    if "splicing_connectors" in dataset_name:
        return "splicing_connectors"
    raise KeyError(f"Could not infer dataset key from dataset_name='{dataset_name}'.")


def extract_dataset_part_features(
    dataset_key: str,
    masks_by_name: Mapping[str, np.ndarray],
) -> Dict[str, Dict]:
    if dataset_key == "breakfast_box":
        return extract_part_features(masks_by_name, reference_part="white_plastic_breakfast_box")
    if dataset_key == "screw_bag":
        return extract_part_features(masks_by_name, reference_part="transparent_plastic_bag")
    ref_mask = reference_mask_for_dataset(dataset_key, masks_by_name)
    if not np.any(ref_mask):
        fallback = None
        for mask in masks_by_name.values():
            if fallback is None:
                fallback = np.zeros_like(mask, dtype=bool)
            fallback |= mask.astype(bool)
        if fallback is None or not np.any(fallback):
            # Create a single-pixel dummy reference so downstream presence rules can still run.
            first_mask = next(iter(masks_by_name.values()))
            fallback = np.zeros_like(first_mask, dtype=bool)
            fallback[0, 0] = True
        ref_mask = fallback
    return extract_part_features_with_reference_mask(
        masks_by_name=masks_by_name,
        reference_mask=ref_mask,
        reference_name="__scene__",
    )
