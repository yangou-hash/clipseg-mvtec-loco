"""Logical-anomaly rule building and evaluation for MVTec LOCO classes."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from mvtec_logic.common import dump_json, resolve_repo_path, to_serializable
from mvtec_logic.components import bbox_contains, connected_components
from mvtec_logic.loco_utils import (
    DEFAULT_LOCO_SPLITS,
    DEFAULT_RULE_QUANTILES,
    collect_mask_paths,
    dataset_key_from_config_path,
    extract_dataset_part_features,
    get_color_map,
    get_parts_by_name,
    label_from_rgb,
    load_rgb,
    masks_from_label,
    quantile_range,
)


GOOD_SPLITS_FOR_LOOKUP = ("train/good", "validation/good", "test/good")

BREAKFAST_EFFECTIVE_COUNT_SPECS = {
    "nectarine": {"nominal": 1.0, "min": 1.0, "max": 1.0, "tolerance": 0.55},
    "tangerine": {"nominal": 2.0, "min": 2.0, "max": 2.0, "tolerance": 0.55},
    "cereals": {"nominal": 1.0, "min": 1.0, "max": 1.0, "tolerance": 0.55},
    "banana_chips": {"nominal": 5.0, "min": 3.0, "max": 7.0, "tolerance": 0.55},
    "almonds": {"nominal": 5.0, "min": 2.0, "max": 9.0, "tolerance": 0.55},
    "white_plastic_breakfast_box": {"nominal": 1.0, "min": 1.0, "max": 1.0, "tolerance": 0.55},
}


def _safe_quantile_range(
    values: Sequence[float],
    low_q: float,
    high_q: float,
    default_min: float = 0.0,
    default_max: float = 0.0,
) -> Dict[str, float]:
    if values:
        return quantile_range(values, low_q, high_q)
    return {
        "min": float(default_min),
        "max": float(default_max),
        "median": float((default_min + default_max) / 2.0),
        "mean": float((default_min + default_max) / 2.0),
        "std": 0.0,
        "count": 0,
    }


def _expand_range(rule_range: Mapping[str, float], margin: float) -> Dict[str, float]:
    expanded = dict(rule_range)
    expanded["min"] = float(rule_range["min"]) - float(margin)
    expanded["max"] = float(rule_range["max"]) + float(margin)
    return expanded


def _bbox_as_tuple(part: Mapping[str, object], key: str = "bbox_norm_xyxy") -> Tuple[float, float, float, float] | None:
    bbox = part.get(key)
    if bbox is None:
        return None
    return tuple(float(v) for v in bbox)  # type: ignore[arg-type]


def _bbox_width_height(bbox: Sequence[float]) -> Tuple[float, float]:
    return max(0.0, float(bbox[2]) - float(bbox[0])), max(0.0, float(bbox[3]) - float(bbox[1]))


def _bbox_aspect(bbox: Sequence[float]) -> float:
    width, height = _bbox_width_height(bbox)
    return width / max(height, 1e-6)


def _components_over_area(part: Mapping[str, object], min_area: int) -> List[Dict]:
    return [
        component
        for component in part.get("components", [])  # type: ignore[union-attr]
        if int(component["area"]) >= int(min_area)
    ]


def _part_image_area(part: Mapping[str, object]) -> int:
    shape = part.get("image_shape_hw")
    if isinstance(shape, Sequence) and len(shape) >= 2:
        return max(1, int(shape[0]) * int(shape[1]))  # type: ignore[index]
    return 512 * 512


def _component_min_area_pixels(
    part: Mapping[str, object],
    meta_rules: Mapping[str, object],
    part_name: str,
    *,
    legacy_key: str = "effective_component_min_area",
    ratio_key: str = "effective_component_min_area_ratio",
    default: float = 0.0,
) -> int:
    """Convert component thresholds to pixels for the current mask size.

    Rules are learned on 512x512 masks, but CLIPSeg predicts 352x352 masks in
    the current checkpoints. Store and prefer relative image-area thresholds,
    while scaling legacy pixel thresholds for backward compatibility.
    """

    image_area = _part_image_area(part)
    ratio_rules = meta_rules.get(ratio_key, {})
    if isinstance(ratio_rules, Mapping) and part_name in ratio_rules:
        return max(1, int(round(float(ratio_rules[part_name]) * image_area)))
    if not isinstance(ratio_rules, Mapping) and ratio_rules not in ({}, None):
        return max(1, int(round(float(ratio_rules) * image_area)))

    legacy_rules = meta_rules.get(legacy_key, default)
    if isinstance(legacy_rules, Mapping):
        raw_value = float(legacy_rules.get(part_name, default))
    else:
        raw_value = float(legacy_rules)
    if raw_value <= 0.0:
        return 0
    base_area = float(meta_rules.get("component_area_base_image_area", 512 * 512))
    return max(1, int(round(raw_value * image_area / max(base_area, 1.0))))


def _component_centroid_norm(component: Mapping[str, object]) -> Tuple[float, float]:
    centroid = component.get("centroid_norm_xy")
    if centroid is None:
        centroid = component.get("centroid_relative_to_reference_xy")
    return float(centroid[0]), float(centroid[1])  # type: ignore[index]


def _assign_to_anchors(
    x: float,
    y: float,
    row_anchors: Sequence[float],
    col_anchors: Sequence[float],
    row_tolerance: float,
    col_tolerance: float,
) -> Tuple[int, int] | None:
    rows = np.asarray(row_anchors, dtype=np.float32)
    cols = np.asarray(col_anchors, dtype=np.float32)
    row_idx = int(np.argmin(np.abs(rows - float(y))))
    col_idx = int(np.argmin(np.abs(cols - float(x))))
    if abs(float(rows[row_idx]) - float(y)) > float(row_tolerance):
        return None
    if abs(float(cols[col_idx]) - float(x)) > float(col_tolerance):
        return None
    return row_idx, col_idx


def _cluster_1d(values: Sequence[float], k: int, iterations: int = 30) -> List[float]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size < k:
        if arr.size == 0:
            return [0.0 for _ in range(k)]
        return sorted(np.pad(arr, (0, k - arr.size), mode="edge").astype(float).tolist())
    centers = np.quantile(arr, np.linspace(0.0, 1.0, k + 2)[1:-1]).astype(np.float32)
    for _ in range(iterations):
        idx = np.argmin(np.abs(arr[:, None] - centers[None, :]), axis=1)
        updated = centers.copy()
        for center_idx in range(k):
            assigned = arr[idx == center_idx]
            if assigned.size:
                updated[center_idx] = float(assigned.mean())
        if np.allclose(updated, centers):
            break
        centers = updated
    return sorted(float(v) for v in centers)


def _anchor_edges(anchors: Sequence[float]) -> List[float]:
    arr = np.asarray(sorted(float(v) for v in anchors), dtype=np.float32)
    if arr.size == 0:
        return [0.0, 1.0]
    if arr.size == 1:
        span = 0.1
        return [max(0.0, float(arr[0] - span)), min(1.0, float(arr[0] + span))]
    mids = ((arr[:-1] + arr[1:]) * 0.5).astype(np.float32)
    first = max(0.0, float(arr[0] - 0.5 * (arr[1] - arr[0])))
    last = min(1.0, float(arr[-1] + 0.5 * (arr[-1] - arr[-2])))
    edges = [first]
    edges.extend(float(v) for v in mids)
    edges.append(last)
    edges[0] = max(0.0, edges[0])
    edges[-1] = min(1.0, edges[-1])
    return edges


def _grid_fill_ratios(mask: np.ndarray, row_edges: Sequence[float], col_edges: Sequence[float]) -> np.ndarray:
    mask_bool = mask.astype(bool)
    h, w = mask_bool.shape
    grid = np.zeros((max(0, len(row_edges) - 1), max(0, len(col_edges) - 1)), dtype=np.float32)
    for row_idx in range(grid.shape[0]):
        y0 = int(np.floor(float(row_edges[row_idx]) * h))
        y1 = int(np.ceil(float(row_edges[row_idx + 1]) * h))
        y0 = max(0, min(h - 1, y0))
        y1 = max(y0 + 1, min(h, y1))
        for col_idx in range(grid.shape[1]):
            x0 = int(np.floor(float(col_edges[col_idx]) * w))
            x1 = int(np.ceil(float(col_edges[col_idx + 1]) * w))
            x0 = max(0, min(w - 1, x0))
            x1 = max(x0 + 1, min(w, x1))
            cell = mask_bool[y0:y1, x0:x1]
            grid[row_idx, col_idx] = float(cell.mean()) if cell.size else 0.0
    return grid


def _infer_image_path(mask_path: str | Path, dataset_key: str) -> Path | None:
    path = Path(mask_path)
    parts = path.parts
    if "MVTec_LOCO_AD_seg_all" in parts:
        idx = parts.index("MVTec_LOCO_AD_seg_all")
        rel = Path(*parts[idx + 2 :])
    else:
        rel = Path(*path.parts[-3:])
    candidates = [
        resolve_repo_path(Path("orig_512") / dataset_key / rel),
        resolve_repo_path(Path("MVTec_LOCO_AD_512size") / "orig_512" / dataset_key / rel),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _matching_image_paths(mask_paths: Sequence[Path], dataset_key: str) -> List[Path | None]:
    return [_infer_image_path(mask_path, dataset_key) for mask_path in mask_paths]


def _active_group_from_features(part_features: Mapping[str, Dict], groups: Mapping[str, Sequence[str]]) -> str | None:
    active = []
    for group_name, part_names in groups.items():
        if all(part_features.get(part_name, {}).get("present") for part_name in part_names):
            active.append(group_name)
    return active[0] if len(active) == 1 else None


def _wire_terminal_contact(
    terminal_mask: np.ndarray,
    wire_mask: np.ndarray,
    side: str,
    search_margin: int = 6,
) -> Dict[str, float] | None:
    terminal = terminal_mask.astype(bool)
    wire = wire_mask.astype(bool)
    term_ys, term_xs = np.where(terminal)
    wire_ys, wire_xs = np.where(wire)
    if term_xs.size == 0 or wire_xs.size == 0:
        return None

    top = int(term_ys.min())
    bottom = int(term_ys.max())
    best = None
    for y in range(max(0, top - search_margin), min(terminal.shape[0] - 1, bottom + search_margin) + 1):
        terminal_xs = np.where(terminal[y])[0]
        row_wire_xs = np.where(wire[y])[0]
        if terminal_xs.size == 0 or row_wire_xs.size == 0:
            continue
        if side == "left":
            terminal_edge = int(terminal_xs.max())
            wire_edge = int(row_wire_xs.min())
            gap = wire_edge - terminal_edge
        else:
            terminal_edge = int(terminal_xs.min())
            wire_edge = int(row_wire_xs.max())
            gap = terminal_edge - wire_edge
        candidate = (abs(gap), gap, y)
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        return None
    _, gap, y = best
    ratio = (float(y) - float(top)) / max(float(bottom - top), 1.0)
    return {"gap_px": float(gap), "ratio": float(ratio), "y": float(y), "top": float(top), "bottom": float(bottom)}


def _vector_feature(features: Mapping[str, Dict], part_name: str, key: str) -> List[float]:
    value = features[part_name][key]
    if value is None:
        raise ValueError(f"Feature '{key}' for part '{part_name}' is missing.")
    return [float(v) for v in value]


def _rgb_gray(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def _align_rgb_to_mask(image_rgb: np.ndarray, mask_shape: Sequence[int]) -> np.ndarray:
    if image_rgb.shape[:2] == tuple(mask_shape[:2]):
        return image_rgb
    from PIL import Image

    target_h = int(mask_shape[0])
    target_w = int(mask_shape[1])
    pil = Image.fromarray(image_rgb.astype(np.uint8), mode="RGB")
    return np.asarray(pil.resize((target_w, target_h), resample=Image.BILINEAR), dtype=np.uint8)


def _range_violation(value: float, expected_range: Mapping[str, float]) -> float:
    vmin = float(expected_range["min"])
    vmax = float(expected_range["max"])
    if vmin <= value <= vmax:
        return 0.0
    denom = max(abs(vmax - vmin), 1e-6)
    if value < vmin:
        return float(min(1.0, (vmin - value) / denom))
    return float(min(1.0, (value - vmax) / denom))


def _add_rule_result(
    results: Dict[str, Dict],
    name: str,
    category: str,
    observed,
    expected,
    score: float,
    hard: bool = False,
    message: str | None = None,
) -> None:
    results[name] = {
        "category": category,
        "passed": bool(score <= 0.0),
        "score": float(max(0.0, min(1.0, score))),
        "hard_failure": bool(hard),
        "observed": observed,
        "expected": expected,
        "message": message,
    }


def _components_over_reference_area(part: Mapping[str, object], min_area: float) -> int:
    return sum(
        1
        for component in part.get("components", [])  # type: ignore[union-attr]
        if float(component.get("relative_area_to_reference", 0.0)) >= float(min_area)
    )


def _effective_count_violation(part: Mapping[str, object], count_rule: Mapping[str, float]) -> Tuple[Dict, Dict, float]:
    total_area = float(part["relative_area_to_reference"])
    unit_area = max(float(count_rule.get("unit_area_to_reference", 0.0)), 1e-6)
    count_float = total_area / unit_area
    estimated_count = int(max(0, round(count_float)))
    tolerance = float(count_rule.get("tolerance", 0.5))
    expected = {
        "min": float(count_rule["min"]),
        "max": float(count_rule["max"]),
        "tolerance": tolerance,
        "score_min": float(count_rule["min"]) - tolerance,
        "score_max": float(count_rule["max"]) + tolerance,
        "unit_area_to_reference": unit_area,
        "method": count_rule.get("method", "area_to_nominal_instance_area"),
    }
    component_min_area = count_rule.get("component_min_area_to_reference")
    large_component_count = (
        _components_over_reference_area(part, float(component_min_area))
        if component_min_area is not None
        else None
    )
    observed = {
        "estimated_count": estimated_count,
        "area_based_count": float(count_float),
        "total_area_to_reference": total_area,
        "raw_component_count": int(part["component_count"]),
        "large_component_count": large_component_count,
    }
    score_range = {"min": expected["score_min"], "max": expected["score_max"]}
    return observed, expected, _range_violation(count_float, score_range)


def _sample_masks_and_features(mask_path: Path, dataset_key: str) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:
    rgb = load_rgb(mask_path)
    label, class_names = label_from_rgb(rgb, dataset_key=dataset_key)
    masks = masks_from_label(label, class_names)
    features = extract_dataset_part_features(dataset_key=dataset_key, masks_by_name=masks)
    return masks, features


def _base_rules_dict(dataset_key: str, dataset_config_path: str | Path, q: Mapping[str, float]) -> Dict:
    parts_by_name = get_parts_by_name(dataset_config_path)
    color_map = get_color_map(dataset_config_path)
    return {
        "schema": f"{dataset_key}_logic_rules_v1",
        "dataset_key": dataset_key,
        "dataset_config_path": str(Path(dataset_config_path)),
        "quantiles": dict(q),
        "part_prompts": {name: part.prompt for name, part in parts_by_name.items()},
        "part_colors": {name: list(color_map[name]) for name in color_map},
        "part_rules": {},
        "layout_rules": {},
        "relation_rules": {},
        "appearance_rules": {},
        "meta_rules": {},
        "scoring": {
            "weights": {
                "presence": 3.0,
                "count": 2.5,
                "area": 1.5,
                "layout": 2.0,
                "relation": 2.0,
                "appearance": 2.0,
                "meta": 3.0,
            },
            "hard_failure_prefixes": ["presence::", "meta::"],
            "score_threshold": 0.28,
        },
    }


def _build_breakfast_rules(mask_roots, output_path, dataset_config_path, q):
    dataset_key = "breakfast_box"
    parts_by_name = get_parts_by_name(dataset_config_path)
    mask_paths = collect_mask_paths(mask_roots, DEFAULT_LOCO_SPLITS)

    per_part_features: Dict[str, Dict[str, List[float]]] = {}
    derived_features: Dict[str, List[float]] = {
        "left_fruit_max_right": [],
        "left_fruit_max_centroid_x": [],
        "left_fruits_total_relative_area_to_box": [],
        "cereals_above_banana_gap": [],
        "banana_greater_than_almonds_area_margin": [],
        "tangerine_greater_than_nectarine_area_margin": [],
    }

    for part_name in parts_by_name:
        per_part_features[part_name] = {
            "component_count": [],
            "relative_area_to_reference": [],
            "centroid_relative_x": [],
            "centroid_relative_y": [],
            "bbox_relative_left": [],
            "bbox_relative_top": [],
            "bbox_relative_right": [],
            "bbox_relative_bottom": [],
        }

    sample_count = 0
    for mask_path in mask_paths:
        _, features = _sample_masks_and_features(mask_path, dataset_key)
        sample_count += 1

        for part_name in parts_by_name:
            part = features[part_name]
            per_part_features[part_name]["component_count"].append(float(part["component_count"]))
            per_part_features[part_name]["relative_area_to_reference"].append(float(part["relative_area_to_reference"]))
            centroid_ref = _vector_feature(features, part_name, "centroid_relative_to_reference_xy")
            bbox_ref = _vector_feature(features, part_name, "bbox_relative_to_reference_xyxy")
            per_part_features[part_name]["centroid_relative_x"].append(centroid_ref[0])
            per_part_features[part_name]["centroid_relative_y"].append(centroid_ref[1])
            per_part_features[part_name]["bbox_relative_left"].append(bbox_ref[0])
            per_part_features[part_name]["bbox_relative_top"].append(bbox_ref[1])
            per_part_features[part_name]["bbox_relative_right"].append(bbox_ref[2])
            per_part_features[part_name]["bbox_relative_bottom"].append(bbox_ref[3])

        nectarine_right = _vector_feature(features, "nectarine", "bbox_relative_to_reference_xyxy")[2]
        tangerine_right = _vector_feature(features, "tangerine", "bbox_relative_to_reference_xyxy")[2]
        nectarine_cx = _vector_feature(features, "nectarine", "centroid_relative_to_reference_xy")[0]
        tangerine_cx = _vector_feature(features, "tangerine", "centroid_relative_to_reference_xy")[0]
        derived_features["left_fruit_max_right"].append(max(nectarine_right, tangerine_right))
        derived_features["left_fruit_max_centroid_x"].append(max(nectarine_cx, tangerine_cx))
        derived_features["left_fruits_total_relative_area_to_box"].append(
            float(features["nectarine"]["relative_area_to_reference"])
            + float(features["tangerine"]["relative_area_to_reference"])
        )
        derived_features["cereals_above_banana_gap"].append(
            float(
                _vector_feature(features, "banana_chips", "bbox_relative_to_reference_xyxy")[1]
                - _vector_feature(features, "cereals", "bbox_relative_to_reference_xyxy")[3]
            )
        )
        derived_features["banana_greater_than_almonds_area_margin"].append(
            float(features["banana_chips"]["relative_area_to_reference"])
            - float(features["almonds"]["relative_area_to_reference"])
        )
        derived_features["tangerine_greater_than_nectarine_area_margin"].append(
            float(features["tangerine"]["relative_area_to_reference"])
            - float(features["nectarine"]["relative_area_to_reference"])
        )

    rules = _base_rules_dict(dataset_key, dataset_config_path, q)
    rules["reference_part"] = "white_plastic_breakfast_box"
    rules["sample_count"] = sample_count
    rules["scoring"] = {
        "weights": {
            "presence": 3.0,
            "count": 2.0,
            "layout": 2.0,
            "area": 1.5,
            "relation": 2.0,
        },
        "hard_failure_prefixes": [
            "presence::",
            "count::nectarine",
            "count::tangerine",
            "count::cereals",
            "layout::fruit_in_left_zone",
            "layout::foods_inside_box",
        ],
        "score_threshold": 0.08,
    }

    for part_name in parts_by_name:
        stats = per_part_features[part_name]
        rules["part_rules"][part_name] = {
            "required": True,
            "component_count_range": quantile_range(stats["component_count"], q["component_low"], q["component_high"]),
            "relative_area_to_reference_range": quantile_range(
                stats["relative_area_to_reference"], q["area_low"], q["area_high"]
            ),
            "centroid_relative_x_range": quantile_range(stats["centroid_relative_x"], q["position_low"], q["position_high"]),
            "centroid_relative_y_range": quantile_range(stats["centroid_relative_y"], q["position_low"], q["position_high"]),
            "bbox_relative_left_range": quantile_range(stats["bbox_relative_left"], q["position_low"], q["position_high"]),
            "bbox_relative_top_range": quantile_range(stats["bbox_relative_top"], q["position_low"], q["position_high"]),
            "bbox_relative_right_range": quantile_range(stats["bbox_relative_right"], q["position_low"], q["position_high"]),
            "bbox_relative_bottom_range": quantile_range(stats["bbox_relative_bottom"], q["position_low"], q["position_high"]),
        }

    effective_count_rules: Dict[str, Dict[str, float]] = {}
    for part_name, spec in BREAKFAST_EFFECTIVE_COUNT_SPECS.items():
        if part_name not in rules["part_rules"]:
            continue
        median_area = float(rules["part_rules"][part_name]["relative_area_to_reference_range"]["median"])
        nominal = float(spec["nominal"])
        effective_count_rules[part_name] = {
            "method": "area_to_nominal_instance_area",
            "nominal_count": nominal,
            "min": float(spec["min"]),
            "max": float(spec["max"]),
            "tolerance": float(spec["tolerance"]),
            "unit_area_to_reference": float(median_area / max(nominal, 1e-6)),
            "description": (
                "Estimate semantic object count from total part area divided by "
                "the normal single-instance area. This is robust to fragmented "
                "or merged CLIPSeg connected components."
            ),
        }
    rules["meta_rules"]["effective_count_rules"] = effective_count_rules

    rules["layout_rules"] = {
        "fruit_in_left_zone": {
            "description": "The left-side fruits may shuffle vertically, but all fruit masks must stay in the left zone.",
            "max_right_relative_to_box": quantile_range(
                derived_features["left_fruit_max_right"], q["position_low"], q["position_high"]
            ),
            "max_centroid_x_relative_to_box": quantile_range(
                derived_features["left_fruit_max_centroid_x"], q["position_low"], q["position_high"]
            ),
        },
        "cereals_in_upper_right_zone": {
            "centroid_x_relative_to_box_range": rules["part_rules"]["cereals"]["centroid_relative_x_range"],
            "centroid_y_relative_to_box_range": rules["part_rules"]["cereals"]["centroid_relative_y_range"],
        },
        "banana_in_lower_right_zone": {
            "centroid_x_relative_to_box_range": rules["part_rules"]["banana_chips"]["centroid_relative_x_range"],
            "centroid_y_relative_to_box_range": rules["part_rules"]["banana_chips"]["centroid_relative_y_range"],
        },
        "almonds_inside_banana": {
            "description": "Almond blobs should remain within the banana-chip region.",
        },
        "foods_inside_box": {
            "foods": [
                "nectarine",
                "tangerine",
                "cereals",
                "banana_chips",
                "almonds",
            ]
        },
    }
    rules["relation_rules"] = {
        "left_fruits_total_relative_area_to_box_range": quantile_range(
            derived_features["left_fruits_total_relative_area_to_box"], q["area_low"], q["area_high"]
        ),
        "cereals_above_banana_gap_range": quantile_range(
            derived_features["cereals_above_banana_gap"], q["position_low"], q["position_high"]
        ),
        "banana_greater_than_almonds_area_margin_range": quantile_range(
            derived_features["banana_greater_than_almonds_area_margin"], q["area_low"], q["area_high"]
        ),
        "tangerine_greater_than_nectarine_area_margin_range": quantile_range(
            derived_features["tangerine_greater_than_nectarine_area_margin"], q["area_low"], q["area_high"]
        ),
    }

    dump_json(to_serializable(rules), output_path)
    return to_serializable(rules)


def _build_juice_rules(mask_roots, output_path, dataset_config_path, q):
    dataset_key = "juice_bottle"
    parts_by_name = get_parts_by_name(dataset_config_path)
    mask_paths = collect_mask_paths(mask_roots, DEFAULT_LOCO_SPLITS)

    per_part: Dict[str, Dict[str, List[float]]] = {}
    for part_name in parts_by_name:
        per_part[part_name] = {
            "component_count": [],
            "relative_area_to_reference": [],
            "centroid_relative_x": [],
            "centroid_relative_y": [],
            "bbox_relative_left": [],
            "bbox_relative_top": [],
            "bbox_relative_right": [],
            "bbox_relative_bottom": [],
        }

    flavor_pairs = {
        "lemon_upper_label": "lemon_juice_liquid",
        "banana_upper_label": "banana_juice_liquid",
        "cherry_upper_label": "cherry_juice_liquid",
    }
    upper_centers_y: List[float] = []
    lower_centers_y: List[float] = []
    cap_centers_y: List[float] = []
    liquid_top: List[float] = []
    liquid_bottom: List[float] = []
    upper_vs_lower_gap: List[float] = []
    upper_label_area_ratios: List[float] = []
    upper_bbox_aspects: List[float] = []
    lower_bbox_aspects: List[float] = []
    upper_over_lower_width_ratio: List[float] = []
    absolute_upper_top: List[float] = []
    absolute_upper_bottom: List[float] = []
    absolute_lower_top: List[float] = []
    absolute_lower_bottom: List[float] = []
    flavor_signature_counts: Dict[str, int] = {name: 0 for name in flavor_pairs}
    mask_paths_with_images = _matching_image_paths(mask_paths, dataset_key)
    flavor_icon_gray_diff: Dict[str, List[float]] = {name: [] for name in flavor_pairs}
    label_gray_diff: List[float] = []

    sample_count = 0
    for mask_path, image_path in zip(mask_paths, mask_paths_with_images):
        masks, features = _sample_masks_and_features(mask_path, dataset_key)
        sample_count += 1
        for part_name in parts_by_name:
            part = features[part_name]
            if not part["present"]:
                continue
            per_part[part_name]["component_count"].append(float(part["component_count"]))
            per_part[part_name]["relative_area_to_reference"].append(float(part["relative_area_to_reference"]))
            centroid = part["centroid_relative_to_reference_xy"]
            bbox = part["bbox_relative_to_reference_xyxy"]
            if centroid is not None:
                per_part[part_name]["centroid_relative_x"].append(float(centroid[0]))
                per_part[part_name]["centroid_relative_y"].append(float(centroid[1]))
            if bbox is not None:
                per_part[part_name]["bbox_relative_left"].append(float(bbox[0]))
                per_part[part_name]["bbox_relative_top"].append(float(bbox[1]))
                per_part[part_name]["bbox_relative_right"].append(float(bbox[2]))
                per_part[part_name]["bbox_relative_bottom"].append(float(bbox[3]))

        # Some masks contain tiny flavor-colored specks from icons/text. They are
        # useful to keep for segmentation training, but not for logical presence.
        active_upper = [
            name
            for name in flavor_pairs
            if features[name]["present"] and float(features[name]["relative_area_to_reference"]) > 0.02
        ]
        active_liquid = [
            name
            for name in flavor_pairs.values()
            if features[name]["present"] and float(features[name]["relative_area_to_reference"]) > 0.05
        ]
        if len(active_upper) == 1:
            flavor_signature_counts[active_upper[0]] += 1
            upper = features[active_upper[0]]
            liquid = features[flavor_pairs[active_upper[0]]]
            lower = features["lower_label"]
            cap = features["bottle_cap"]
            upper_bbox = upper["bbox_relative_to_reference_xyxy"]
            lower_bbox = lower["bbox_relative_to_reference_xyxy"]
            liquid_bbox = liquid["bbox_relative_to_reference_xyxy"] if liquid["present"] else None
            upper_centers_y.append(float(upper["centroid_relative_to_reference_xy"][1]))
            lower_centers_y.append(float(lower["centroid_relative_to_reference_xy"][1]))
            cap_centers_y.append(float(cap["centroid_relative_to_reference_xy"][1]))
            upper_label_area_ratios.append(float(upper["relative_area_to_reference"]))
            if upper_bbox is not None and lower_bbox is not None:
                upper_vs_lower_gap.append(float(lower_bbox[1]) - float(upper_bbox[3]))
                upper_bbox_aspects.append(_bbox_aspect(upper_bbox))
                lower_bbox_aspects.append(_bbox_aspect(lower_bbox))
                upper_width, _ = _bbox_width_height(upper_bbox)
                lower_width, _ = _bbox_width_height(lower_bbox)
                upper_over_lower_width_ratio.append(float(upper_width / max(lower_width, 1e-6)))
            if liquid_bbox is not None:
                liquid_top.append(float(liquid_bbox[1]))
                liquid_bottom.append(float(liquid_bbox[3]))
            upper_abs_bbox = _bbox_as_tuple(upper, key="bbox_norm_xyxy")
            lower_abs_bbox = _bbox_as_tuple(lower, key="bbox_norm_xyxy")
            if upper_abs_bbox is not None:
                absolute_upper_top.append(float(upper_abs_bbox[1]))
                absolute_upper_bottom.append(float(upper_abs_bbox[3]))
            if lower_abs_bbox is not None:
                absolute_lower_top.append(float(lower_abs_bbox[1]))
                absolute_lower_bottom.append(float(lower_abs_bbox[3]))

            if image_path is not None and image_path.exists():
                image_rgb = load_rgb(image_path)
                gray = _rgb_gray(image_rgb)
                upper_mask = masks[active_upper[0]].astype(bool)
                lower_mask = masks["lower_label"].astype(bool)
                if upper_mask.any() and lower_mask.any():
                    upper_gray = float(gray[upper_mask].mean())
                    lower_gray = float(gray[lower_mask].mean())
                    label_gray_diff.append(abs(upper_gray - lower_gray))
                    icon_mask = np.zeros_like(upper_mask, dtype=bool)
                    for other_name in flavor_pairs:
                        if other_name == active_upper[0]:
                            continue
                        icon_mask |= masks[other_name].astype(bool)
                    if icon_mask.any() and np.any(icon_mask & upper_mask):
                        diff = abs(float(gray[icon_mask & upper_mask].mean()) - upper_gray)
                        flavor_icon_gray_diff[active_upper[0]].append(diff)

    rules = _base_rules_dict(dataset_key, dataset_config_path, q)
    rules["sample_count"] = sample_count
    rules["meta_rules"] = {
        "required_always": ["bottle_cap", "lower_label"],
        "exclusive_upper_labels": list(flavor_pairs.keys()),
        "exclusive_liquids": list(flavor_pairs.values()),
        "matching_pairs": flavor_pairs,
        "min_active_relative_area": {},
        "foreign_upper_noise_max_area": 0.005,
    }
    for part_name in list(flavor_pairs.keys()) + list(flavor_pairs.values()):
        areas = per_part[part_name]["relative_area_to_reference"]
        if areas:
            rules["meta_rules"]["min_active_relative_area"][part_name] = max(
                0.005,
                float(np.median(np.asarray(areas, dtype=np.float32)) * 0.25),
            )
    for part_name, stats in per_part.items():
        if not stats["component_count"]:
            continue
        active_threshold = rules["meta_rules"]["min_active_relative_area"].get(part_name)
        if active_threshold is not None:
            keep = [
                idx
                for idx, area in enumerate(stats["relative_area_to_reference"])
                if float(area) >= float(active_threshold)
            ]
            stats = {
                key: [values[idx] for idx in keep]
                for key, values in stats.items()
            }
            if not stats["component_count"]:
                continue
        rules["part_rules"][part_name] = {
            "required": part_name in {"bottle_cap", "lower_label"},
            "component_count_range": quantile_range(stats["component_count"], q["component_low"], q["component_high"]),
            "relative_area_to_reference_range": quantile_range(stats["relative_area_to_reference"], q["area_low"], q["area_high"]),
            "centroid_relative_x_range": quantile_range(stats["centroid_relative_x"], q["position_low"], q["position_high"]),
            "centroid_relative_y_range": quantile_range(stats["centroid_relative_y"], q["position_low"], q["position_high"]),
            "bbox_relative_left_range": quantile_range(stats["bbox_relative_left"], q["position_low"], q["position_high"]),
            "bbox_relative_top_range": quantile_range(stats["bbox_relative_top"], q["position_low"], q["position_high"]),
            "bbox_relative_right_range": quantile_range(stats["bbox_relative_right"], q["position_low"], q["position_high"]),
            "bbox_relative_bottom_range": quantile_range(stats["bbox_relative_bottom"], q["position_low"], q["position_high"]),
        }
    rules["layout_rules"] = {
        "cap_above_upper_label": {
            "max_cap_center_y": quantile_range(cap_centers_y, q["position_low"], q["position_high"]),
            "upper_label_center_y": quantile_range(upper_centers_y, q["position_low"], q["position_high"]),
        },
        "lower_label_below_upper_label": {
            "gap_range": quantile_range(upper_vs_lower_gap, q["position_low"], q["position_high"]),
            "lower_label_center_y": quantile_range(lower_centers_y, q["position_low"], q["position_high"]),
        },
        "liquid_fill_range": {
            "top_range": quantile_range(liquid_top, q["position_low"], q["position_high"]),
            "bottom_range": quantile_range(liquid_bottom, q["position_low"], q["position_high"]),
        },
        "upper_label_absolute_vertical_zone": {
            "top_range": _safe_quantile_range(absolute_upper_top, q["position_low"], q["position_high"]),
            "bottom_range": _safe_quantile_range(absolute_upper_bottom, q["position_low"], q["position_high"]),
        },
        "lower_label_absolute_vertical_zone": {
            "top_range": _safe_quantile_range(absolute_lower_top, q["position_low"], q["position_high"]),
            "bottom_range": _safe_quantile_range(absolute_lower_bottom, q["position_low"], q["position_high"]),
        },
    }
    rules["relation_rules"] = {
        "upper_label_area_range": quantile_range(upper_label_area_ratios, q["area_low"], q["area_high"]),
        "upper_label_aspect_range": _safe_quantile_range(upper_bbox_aspects, q["area_low"], q["area_high"]),
        "lower_label_aspect_range": _safe_quantile_range(lower_bbox_aspects, q["area_low"], q["area_high"]),
        "upper_over_lower_width_ratio_range": _safe_quantile_range(upper_over_lower_width_ratio, q["area_low"], q["area_high"]),
    }
    rules["appearance_rules"] = {
        "juice_label_icon_contrast": {
            "label_gray_diff_range": _safe_quantile_range(label_gray_diff, q["area_low"], q["area_high"]),
            "icon_gray_diff_by_flavor": {
                name: _safe_quantile_range(values, q["area_low"], q["area_high"])
                for name, values in flavor_icon_gray_diff.items()
                if values
            },
        }
    }
    rules["scoring"]["score_threshold"] = 0.22
    dump_json(to_serializable(rules), output_path)
    return to_serializable(rules)


def _build_pushpins_rules(mask_roots, output_path, dataset_config_path, q):
    dataset_key = "pushpins"
    parts_by_name = get_parts_by_name(dataset_config_path)
    mask_paths = collect_mask_paths(mask_roots, DEFAULT_LOCO_SPLITS)
    pin_centers_x: List[float] = []
    pin_centers_y: List[float] = []
    divider_centers_x: List[float] = []
    divider_centers_y: List[float] = []
    pin_cell_fill_values: List[float] = []
    sample_count = 0
    for mask_path in mask_paths:
        _, features = _sample_masks_and_features(mask_path, dataset_key)
        sample_count += 1
        pin = features["pushpin"]
        divider = features["vertical_divider"]
        for component in _components_over_area(pin, 400):
            cx, cy = _component_centroid_norm(component)
            pin_centers_x.append(cx)
            pin_centers_y.append(cy)
        for component in _components_over_area(divider, 250):
            cx, cy = _component_centroid_norm(component)
            divider_centers_x.append(cx)
            divider_centers_y.append(cy)

    row_anchors = _cluster_1d(pin_centers_y, 3)
    col_anchors = _cluster_1d(pin_centers_x, 5)
    divider_col_anchors = _cluster_1d(divider_centers_x, 4)
    divider_row_anchors = _cluster_1d(divider_centers_y, 3)

    for mask_path in mask_paths:
        masks, features = _sample_masks_and_features(mask_path, dataset_key)
        pin_fill_grid = _grid_fill_ratios(masks["pushpin"], _anchor_edges(row_anchors), _anchor_edges(col_anchors))
        pin_cell_fill_values.extend(float(v) for v in pin_fill_grid.reshape(-1))

    rules = _base_rules_dict(dataset_key, dataset_config_path, q)
    rules["sample_count"] = sample_count
    rules["meta_rules"] = {
        "required_always": ["pushpin"],
        "grid_anchors": {
            "pushpin_rows": row_anchors,
            "pushpin_cols": col_anchors,
            "divider_rows": divider_row_anchors,
            "divider_cols": divider_col_anchors,
        },
        "grid_tolerances": {
            "pushpin_row": 0.09,
            "pushpin_col": 0.09,
            "divider_row": 0.10,
            "divider_col": 0.06,
        },
        "grid_fill_rules": {
            "pushpin_low_cell_fill_threshold": 0.06,
            "pushpin_high_cell_fill_threshold": max(
                0.16,
                float(np.quantile(np.asarray(pin_cell_fill_values, dtype=np.float32), 0.95) + 0.05),
            ),
            "pushpin_cell_fill_ratio_range": _expand_range(
                _safe_quantile_range(pin_cell_fill_values, q["area_low"], q["area_high"]),
                0.03,
            ),
            "allowed_low_cell_count": 0,
            "allowed_high_cell_count": 0,
        },
    }
    rules["part_rules"]["pushpin"] = {
        "required": True,
    }
    rules["part_rules"]["vertical_divider"] = {
        "required": False,
    }
    rules["relation_rules"] = {}
    rules["scoring"]["hard_failure_prefixes"] = [
        "presence::pushpin",
        "meta::pushpin_grid_complete",
    ]
    rules["scoring"]["score_threshold"] = 0.5
    dump_json(to_serializable(rules), output_path)
    return to_serializable(rules)


def _build_screw_bag_rules(mask_roots, output_path, dataset_config_path, q):
    dataset_key = "screw_bag"
    parts_by_name = get_parts_by_name(dataset_config_path)
    mask_paths = collect_mask_paths(mask_roots, DEFAULT_LOCO_SPLITS)
    per_part: Dict[str, Dict[str, List[float]]] = {}
    for part_name in parts_by_name:
        per_part[part_name] = {
            "component_count": [],
            "relative_area_to_reference": [],
        }
    derived = {
        "shaft_area_margin": [],
        "head_to_long_area_ratio": [],
        "short_presence_flag": [],
        "long_presence_flag": [],
        "head_effective_count": [],
        "short_effective_count": [],
        "long_effective_count": [],
        "round_effective_count": [],
        "hex_effective_count": [],
        "long_maxdiag": [],
        "short_maxdiag": [],
        "round_maxdiag": [],
        "hex_maxdiag": [],
    }
    sample_count = 0
    for mask_path in mask_paths:
        _, features = _sample_masks_and_features(mask_path, dataset_key)
        sample_count += 1
        for part_name in parts_by_name:
            part = features[part_name]
            if not part["present"]:
                continue
            per_part[part_name]["component_count"].append(float(part["component_count"]))
            per_part[part_name]["relative_area_to_reference"].append(float(part["relative_area_to_reference"]))
        derived["shaft_area_margin"].append(
            float(features["long_screw_shaft"]["relative_area_to_reference"])
            - float(features["short_screw_shaft"]["relative_area_to_reference"])
        )
        derived["head_to_long_area_ratio"].append(
            float(features["screw_head"]["relative_area_to_reference"])
            / max(float(features["long_screw_shaft"]["relative_area_to_reference"]), 1e-6)
        )
        derived["short_presence_flag"].append(float(features["short_screw_shaft"]["present"]))
        derived["long_presence_flag"].append(float(features["long_screw_shaft"]["present"]))
        for part_name, area_threshold, count_key, diag_key in (
            ("screw_head", 100, "head_effective_count", None),
            ("short_screw_shaft", 150, "short_effective_count", "short_maxdiag"),
            ("long_screw_shaft", 150, "long_effective_count", "long_maxdiag"),
            ("round_nut", 150, "round_effective_count", "round_maxdiag"),
            ("hex_nut", 150, "hex_effective_count", "hex_maxdiag"),
        ):
            components = _components_over_area(features[part_name], area_threshold)
            derived[count_key].append(float(len(components)))
            if diag_key is not None and components:
                bbox = components[0]["bbox_norm_xyxy"]
                width, height = _bbox_width_height(bbox)
                derived[diag_key].append(float((width ** 2 + height ** 2) ** 0.5))

    rules = _base_rules_dict(dataset_key, dataset_config_path, q)
    rules["sample_count"] = sample_count
    rules["meta_rules"] = {
        "required_always": list(parts_by_name.keys()),
    }
    for part_name, stats in per_part.items():
        rules["part_rules"][part_name] = {
            "required": True,
            "component_count_range": quantile_range(stats["component_count"], q["component_low"], q["component_high"]),
            "relative_area_to_reference_range": quantile_range(stats["relative_area_to_reference"], q["area_low"], q["area_high"]),
        }
    rules["relation_rules"] = {
        "shaft_area_margin_range": quantile_range(derived["shaft_area_margin"], q["area_low"], q["area_high"]),
        "head_to_long_area_ratio_range": quantile_range(derived["head_to_long_area_ratio"], q["area_low"], q["area_high"]),
        "long_maxdiag_range": _safe_quantile_range(derived["long_maxdiag"], q["area_low"], q["area_high"]),
        "short_maxdiag_range": _safe_quantile_range(derived["short_maxdiag"], q["area_low"], q["area_high"]),
    }
    rules["meta_rules"]["hard_area_bounds"] = {
        "short_screw_shaft": {
            "min": float(rules["part_rules"]["short_screw_shaft"]["relative_area_to_reference_range"]["min"] * 0.35),
            "max": float(rules["part_rules"]["short_screw_shaft"]["relative_area_to_reference_range"]["max"] * 1.6),
        },
        "long_screw_shaft": {
            "min": float(rules["part_rules"]["long_screw_shaft"]["relative_area_to_reference_range"]["min"] * 0.55),
            "max": float(rules["part_rules"]["long_screw_shaft"]["relative_area_to_reference_range"]["max"] * 1.6),
        },
        "round_nut": {
            "min": float(rules["part_rules"]["round_nut"]["relative_area_to_reference_range"]["min"] * 0.55),
            "max": float(rules["part_rules"]["round_nut"]["relative_area_to_reference_range"]["max"] * 1.6),
        },
        "hex_nut": {
            "min": float(rules["part_rules"]["hex_nut"]["relative_area_to_reference_range"]["min"] * 0.55),
            "max": float(rules["part_rules"]["hex_nut"]["relative_area_to_reference_range"]["max"] * 1.6),
        },
    }
    rules["meta_rules"]["effective_component_min_area"] = {
        "screw_head": 100,
        "short_screw_shaft": 150,
        "long_screw_shaft": 150,
        "round_nut": 150,
        "hex_nut": 150,
    }
    rules["meta_rules"]["effective_component_min_area_ratio"] = {
        "screw_head": float(100.0 / (512.0 * 512.0)),
        "short_screw_shaft": float(150.0 / (512.0 * 512.0)),
        "long_screw_shaft": float(150.0 / (512.0 * 512.0)),
        "round_nut": float(150.0 / (512.0 * 512.0)),
        "hex_nut": float(150.0 / (512.0 * 512.0)),
    }
    rules["meta_rules"]["component_area_base_image_area"] = 512 * 512
    rules["meta_rules"]["effective_component_count_bounds"] = {
        "screw_head": {"min": 2, "max": 2},
        "round_nut": {"min": 1, "max": 2},
        "hex_nut": {"min": 1, "max": 2},
    }
    rules["scoring"]["hard_failure_prefixes"].extend(
        [
            "presence::short_screw_shaft",
            "presence::long_screw_shaft",
            "presence::round_nut",
            "presence::hex_nut",
            "meta::hard_area_bound",
            "meta::effective_component_count",
        ]
    )
    dump_json(to_serializable(rules), output_path)
    return to_serializable(rules)


def _build_connectors_rules(mask_roots, output_path, dataset_config_path, q):
    dataset_key = "splicing_connectors"
    parts_by_name = get_parts_by_name(dataset_config_path)
    mask_paths = collect_mask_paths(mask_roots, DEFAULT_LOCO_SPLITS)
    groups = {
        "two": ("two_clamp_left_terminal", "two_clamp_right_terminal", "two_clamp_wire"),
        "three": ("three_clamp_left_terminal", "three_clamp_right_terminal", "three_clamp_wire"),
        "five": ("five_clamp_left_terminal", "five_clamp_right_terminal", "five_clamp_wire"),
    }
    group_counts = {key: 0 for key in groups}
    left_area = {key: [] for key in groups}
    right_area = {key: [] for key in groups}
    wire_area = {key: [] for key in groups}
    wire_gap = {key: [] for key in groups}
    wire_span_x = {key: [] for key in groups}
    wire_span_y = {key: [] for key in groups}
    wire_component_count = {key: [] for key in groups}
    wire_left_contact_ratio = {key: [] for key in groups}
    wire_right_contact_ratio = {key: [] for key in groups}
    wire_contact_ratio_diff = {key: [] for key in groups}
    wire_center_rgb = {key: [] for key in groups}
    mask_paths_with_images = _matching_image_paths(mask_paths, dataset_key)
    sample_count = 0
    for mask_path, image_path in zip(mask_paths, mask_paths_with_images):
        masks, features = _sample_masks_and_features(mask_path, dataset_key)
        sample_count += 1
        for key, (left_name, right_name, wire_name) in groups.items():
            left = features[left_name]
            right = features[right_name]
            wire = features[wire_name]
            if left["present"] and right["present"] and wire["present"]:
                group_counts[key] += 1
                left_area[key].append(float(left["relative_area_to_reference"]))
                right_area[key].append(float(right["relative_area_to_reference"]))
                wire_area[key].append(float(wire["relative_area_to_reference"]))
                left_bbox = left["bbox_relative_to_reference_xyxy"]
                right_bbox = right["bbox_relative_to_reference_xyxy"]
                wire_bbox = wire["bbox_relative_to_reference_xyxy"]
                if left_bbox is not None and right_bbox is not None and wire_bbox is not None:
                    wire_gap[key].append(float(wire_bbox[0]) - float(left_bbox[2]))
                    wire_gap[key].append(float(right_bbox[0]) - float(wire_bbox[2]))
                    width, height = _bbox_width_height(wire["bbox_norm_xyxy"])
                    wire_span_x[key].append(width)
                    wire_span_y[key].append(height)
                wire_components = _components_over_area(
                    wire,
                    _component_min_area_pixels(
                        wire,
                        {
                            "effective_component_min_area": 128,
                            "effective_component_min_area_ratio": float(128.0 / (512.0 * 512.0)),
                            "component_area_base_image_area": 512 * 512,
                        },
                        wire_name,
                    ),
                )
                wire_component_count[key].append(float(len(wire_components)))
                left_contact = _wire_terminal_contact(masks[left_name], masks[wire_name], side="left")
                right_contact = _wire_terminal_contact(masks[right_name], masks[wire_name], side="right")
                if left_contact is not None and right_contact is not None:
                    wire_left_contact_ratio[key].append(float(left_contact["ratio"]))
                    wire_right_contact_ratio[key].append(float(right_contact["ratio"]))
                    wire_contact_ratio_diff[key].append(abs(float(left_contact["ratio"]) - float(right_contact["ratio"])))
                if image_path is not None and image_path.exists():
                    image_rgb = load_rgb(image_path)
                    wire_mask = masks[wire_name].astype(bool)
                    if wire_mask.any():
                        ys, xs = np.where(wire_mask)
                        lo = int(max(0, np.quantile(xs, 0.25)))
                        hi = int(min(wire_mask.shape[1] - 1, np.quantile(xs, 0.75)))
                        center_mask = wire_mask.copy()
                        center_mask[:, :lo] = False
                        center_mask[:, hi + 1 :] = False
                        if center_mask.any():
                            wire_center_rgb[key].append(image_rgb[center_mask].mean(axis=0).astype(float).tolist())

    rules = _base_rules_dict(dataset_key, dataset_config_path, q)
    rules["sample_count"] = sample_count
    rules["meta_rules"] = {
        "connector_groups": {key: list(value) for key, value in groups.items()},
        "exactly_one_group_active": True,
    }
    for key, (left_name, right_name, wire_name) in groups.items():
        rules["part_rules"][left_name] = {
            "required": False,
            "relative_area_to_reference_range": quantile_range(left_area[key], q["area_low"], q["area_high"]),
        }
        rules["part_rules"][right_name] = {
            "required": False,
            "relative_area_to_reference_range": quantile_range(right_area[key], q["area_low"], q["area_high"]),
        }
        rules["part_rules"][wire_name] = {
            "required": False,
            "relative_area_to_reference_range": quantile_range(wire_area[key], q["area_low"], q["area_high"]),
        }
        rules["relation_rules"][f"{key}_wire_gap_range"] = quantile_range(wire_gap[key], q["position_low"], q["position_high"])
        rules["relation_rules"][f"{key}_wire_span_x_range"] = _safe_quantile_range(wire_span_x[key], q["position_low"], q["position_high"])
        rules["relation_rules"][f"{key}_wire_span_y_range"] = _safe_quantile_range(wire_span_y[key], q["position_low"], q["position_high"])
        rules["relation_rules"][f"{key}_wire_component_count_range"] = _safe_quantile_range(
            wire_component_count[key], q["component_low"], q["component_high"]
        )
        rules["relation_rules"][f"{key}_wire_left_contact_ratio_range"] = _safe_quantile_range(
            wire_left_contact_ratio[key], q["position_low"], q["position_high"]
        )
        rules["relation_rules"][f"{key}_wire_right_contact_ratio_range"] = _safe_quantile_range(
            wire_right_contact_ratio[key], q["position_low"], q["position_high"]
        )
        rules["relation_rules"][f"{key}_wire_contact_ratio_diff_range"] = _safe_quantile_range(
            wire_contact_ratio_diff[key], q["position_low"], q["position_high"]
        )
        if wire_center_rgb[key]:
            arr = np.asarray(wire_center_rgb[key], dtype=np.float32)
            mean = arr.mean(axis=0)
            distances = np.linalg.norm(arr - mean[None, :], axis=1)
            rules["appearance_rules"][f"{key}_wire_center_rgb"] = {
                "mean_rgb": mean.tolist(),
                "distance_range": _safe_quantile_range(distances.tolist(), q["area_low"], q["area_high"]),
            }
    rules["meta_rules"]["wire_effective_component_min_area"] = 128
    rules["meta_rules"]["wire_effective_component_min_area_ratio"] = float(128.0 / (512.0 * 512.0))
    rules["meta_rules"]["component_area_base_image_area"] = 512 * 512
    rules["scoring"]["score_threshold"] = 0.20
    dump_json(to_serializable(rules), output_path)
    return to_serializable(rules)


def build_loco_logic_rules(
    dataset_key: str,
    mask_roots: Iterable[str | Path],
    output_path: str | Path,
    dataset_config_path: str | Path,
    quantiles: Mapping[str, float] | None = None,
) -> Dict:
    q = {**DEFAULT_RULE_QUANTILES, **(dict(quantiles) if quantiles is not None else {})}
    if dataset_key == "breakfast_box":
        return _build_breakfast_rules(mask_roots, output_path, dataset_config_path, q)
    if dataset_key == "juice_bottle":
        return _build_juice_rules(mask_roots, output_path, dataset_config_path, q)
    if dataset_key == "pushpins":
        return _build_pushpins_rules(mask_roots, output_path, dataset_config_path, q)
    if dataset_key == "screw_bag":
        return _build_screw_bag_rules(mask_roots, output_path, dataset_config_path, q)
    if dataset_key == "splicing_connectors":
        return _build_connectors_rules(mask_roots, output_path, dataset_config_path, q)
    raise KeyError(f"Unsupported dataset key: {dataset_key}")


def evaluate_loco_logic_rules(
    part_features: Mapping[str, Dict],
    rules: Mapping[str, Dict],
    image_rgb: np.ndarray | None = None,
    masks_by_name: Mapping[str, np.ndarray] | None = None,
) -> Dict[str, Dict]:
    dataset_key = str(rules["dataset_key"])
    results: Dict[str, Dict] = {}
    part_rules = rules["part_rules"]

    def present(part_name: str) -> bool:
        return bool(part_features.get(part_name) and part_features[part_name].get("present"))

    required_always = set(rules.get("meta_rules", {}).get("required_always", []))
    for part_name, part_rule in part_rules.items():
        part = part_features.get(part_name)
        required = bool(part_name in required_always or part_rule.get("required"))
        if part is None:
            _add_rule_result(
                results, f"presence::{part_name}", "presence", False, required, 1.0 if required else 0.0, hard=required,
                message=f"Missing extracted features for '{part_name}'."
            )
            continue
        if required:
            _add_rule_result(
                results, f"presence::{part_name}", "presence", bool(part["present"]), True, 0.0 if part["present"] else 1.0, hard=True,
                message=f"Part '{part_name}' must be present."
            )
        if not part["present"]:
            continue
        if "component_count_range" in part_rule:
            _add_rule_result(
                results, f"count::{part_name}", "count", int(part["component_count"]), part_rule["component_count_range"],
                _range_violation(float(part["component_count"]), part_rule["component_count_range"]),
                message=f"Unexpected component count for '{part_name}'."
            )
        if "relative_area_to_reference_range" in part_rule:
            _add_rule_result(
                results, f"area::{part_name}", "area", float(part["relative_area_to_reference"]), part_rule["relative_area_to_reference_range"],
                _range_violation(float(part["relative_area_to_reference"]), part_rule["relative_area_to_reference_range"]),
                message=f"Unexpected area for '{part_name}'."
            )

    if dataset_key == "breakfast_box":
        effective_count_rules = rules.get("meta_rules", {}).get("effective_count_rules", {})
        for part_name, part_rule in part_rules.items():
            part = part_features.get(part_name)
            if part is None or not part["present"]:
                continue
            if part_name in effective_count_rules:
                count_observed, count_expected, count_score = _effective_count_violation(
                    part, effective_count_rules[part_name]
                )
                _add_rule_result(
                    results,
                    f"count::{part_name}",
                    "count",
                    observed=count_observed,
                    expected=count_expected,
                    score=count_score,
                    message=f"Unexpected effective object count for '{part_name}'.",
                )

        box = part_features["white_plastic_breakfast_box"]
        foods = rules["layout_rules"]["foods_inside_box"]["foods"]
        box_bbox = tuple(box["bbox_relative_to_reference_xyxy"])
        inside_failures = []
        for food_name in foods:
            if not present(food_name):
                inside_failures.append(food_name)
                continue
            food_bbox = part_features[food_name]["bbox_relative_to_reference_xyxy"]
            if food_bbox is None or not bbox_contains(tuple(food_bbox), box_bbox):
                inside_failures.append(food_name)
        _add_rule_result(
            results,
            "layout::foods_inside_box",
            "layout",
            observed={"violations": inside_failures},
            expected={"violations": []},
            score=1.0 if inside_failures else 0.0,
            hard=True,
            message="All food parts should stay inside the breakfast box.",
        )

        fruit_rule = rules["layout_rules"]["fruit_in_left_zone"]
        if present("nectarine") and present("tangerine"):
            fruit_max_right = max(
                float(part_features["nectarine"]["bbox_relative_to_reference_xyxy"][2]),
                float(part_features["tangerine"]["bbox_relative_to_reference_xyxy"][2]),
            )
            fruit_max_cx = max(
                float(part_features["nectarine"]["centroid_relative_to_reference_xy"][0]),
                float(part_features["tangerine"]["centroid_relative_to_reference_xy"][0]),
            )
            fruit_right_score = _range_violation(fruit_max_right, fruit_rule["max_right_relative_to_box"])
            fruit_cx_score = _range_violation(fruit_max_cx, fruit_rule["max_centroid_x_relative_to_box"])
        else:
            fruit_max_right = None
            fruit_max_cx = None
            fruit_right_score = 1.0
            fruit_cx_score = 1.0
        _add_rule_result(
            results,
            "layout::fruit_in_left_zone",
            "layout",
            observed={
                "max_right_relative_to_box": fruit_max_right,
                "max_centroid_x_relative_to_box": fruit_max_cx,
            },
            expected=fruit_rule,
            score=max(fruit_right_score, fruit_cx_score),
            hard=True,
            message="Left-side fruits may shuffle internally but must remain in the left zone.",
        )

        for layout_name, part_name in (
            ("layout::cereals_in_upper_right_zone", "cereals"),
            ("layout::banana_in_lower_right_zone", "banana_chips"),
        ):
            layout_rule = rules["layout_rules"][layout_name.split("::", 1)[1]]
            centroid = part_features[part_name]["centroid_relative_to_reference_xy"]
            if centroid is None:
                score_x = 1.0
                score_y = 1.0
                observed = {"centroid_x_relative_to_box": None, "centroid_y_relative_to_box": None}
            else:
                score_x = _range_violation(float(centroid[0]), layout_rule["centroid_x_relative_to_box_range"])
                score_y = _range_violation(float(centroid[1]), layout_rule["centroid_y_relative_to_box_range"])
                observed = {
                    "centroid_x_relative_to_box": float(centroid[0]),
                    "centroid_y_relative_to_box": float(centroid[1]),
                }
            _add_rule_result(
                results,
                layout_name,
                "layout",
                observed=observed,
                expected=layout_rule,
                score=max(score_x, score_y),
                message=f"Part '{part_name}' is outside its usual zone.",
            )

        almonds_bbox_raw = part_features["almonds"]["bbox_relative_to_reference_xyxy"]
        banana_bbox_raw = part_features["banana_chips"]["bbox_relative_to_reference_xyxy"]
        almonds_inside_banana = bool(
            almonds_bbox_raw is not None
            and banana_bbox_raw is not None
            and bbox_contains(tuple(almonds_bbox_raw), tuple(banana_bbox_raw))
        )
        _add_rule_result(
            results,
            "layout::almonds_inside_banana",
            "layout",
            observed={"inside": almonds_inside_banana},
            expected={"inside": True},
            score=0.0 if almonds_inside_banana else 1.0,
            message="Almond blobs should remain inside the banana-chip region.",
        )

        fruits_total_area = float(part_features["nectarine"]["relative_area_to_reference"]) + float(
            part_features["tangerine"]["relative_area_to_reference"]
        )
        _add_rule_result(
            results,
            "relation::left_fruits_total_area",
            "relation",
            observed=fruits_total_area,
            expected=rules["relation_rules"]["left_fruits_total_relative_area_to_box_range"],
            score=_range_violation(fruits_total_area, rules["relation_rules"]["left_fruits_total_relative_area_to_box_range"]),
            message="Unexpected total fruit area on the left side.",
        )

        banana_bbox = part_features["banana_chips"]["bbox_relative_to_reference_xyxy"]
        cereals_bbox = part_features["cereals"]["bbox_relative_to_reference_xyxy"]
        if banana_bbox is None or cereals_bbox is None:
            cereals_above_banana_gap = None
            cereals_gap_score = 1.0
        else:
            cereals_above_banana_gap = float(banana_bbox[1]) - float(cereals_bbox[3])
            cereals_gap_score = _range_violation(
                cereals_above_banana_gap,
                rules["relation_rules"]["cereals_above_banana_gap_range"],
            )
        _add_rule_result(
            results,
            "relation::cereals_above_banana",
            "relation",
            observed=cereals_above_banana_gap,
            expected=rules["relation_rules"]["cereals_above_banana_gap_range"],
            score=cereals_gap_score,
            message="Cereals should stay above the banana-chip region.",
        )

        banana_minus_almonds = float(part_features["banana_chips"]["relative_area_to_reference"]) - float(
            part_features["almonds"]["relative_area_to_reference"]
        )
        _add_rule_result(
            results,
            "relation::banana_area_gt_almonds",
            "relation",
            observed=banana_minus_almonds,
            expected=rules["relation_rules"]["banana_greater_than_almonds_area_margin_range"],
            score=_range_violation(
                banana_minus_almonds,
                rules["relation_rules"]["banana_greater_than_almonds_area_margin_range"],
            ),
            message="Banana chips should cover more area than almonds.",
        )

        tangerine_minus_nectarine = float(part_features["tangerine"]["relative_area_to_reference"]) - float(
            part_features["nectarine"]["relative_area_to_reference"]
        )
        _add_rule_result(
            results,
            "relation::tangerine_area_gt_nectarine",
            "relation",
            observed=tangerine_minus_nectarine,
            expected=rules["relation_rules"]["tangerine_greater_than_nectarine_area_margin_range"],
            score=_range_violation(
                tangerine_minus_nectarine,
                rules["relation_rules"]["tangerine_greater_than_nectarine_area_margin_range"],
            ),
            message="The two tangerine pieces together should cover more area than the nectarine.",
        )

    elif dataset_key == "juice_bottle":
        meta = rules["meta_rules"]
        uppers = meta["exclusive_upper_labels"]
        liquids = meta["exclusive_liquids"]
        min_active = meta.get("min_active_relative_area", {})
        active_uppers = [
            name
            for name in uppers
            if present(name) and float(part_features[name]["relative_area_to_reference"]) >= float(min_active.get(name, 0.0))
        ]
        active_liquids = [
            name
            for name in liquids
            if present(name) and float(part_features[name]["relative_area_to_reference"]) >= float(min_active.get(name, 0.0))
        ]
        _add_rule_result(
            results, "meta::exclusive_upper_labels", "meta", active_uppers, {"exactly_one": uppers},
            0.0 if len(active_uppers) == 1 else 1.0, hard=True,
            message="Exactly one upper label flavor must be present."
        )
        _add_rule_result(
            results, "meta::exclusive_liquids", "meta", active_liquids, {"exactly_one": liquids},
            0.0 if len(active_liquids) == 1 else 1.0, hard=True,
            message="Exactly one liquid flavor must be present."
        )
        if len(active_uppers) == 1 and len(active_liquids) == 1:
            expected_liquid = meta["matching_pairs"][active_uppers[0]]
            score = 0.0 if active_liquids[0] == expected_liquid else 1.0
        else:
            expected_liquid = None
            score = 1.0
        _add_rule_result(
            results, "meta::label_liquid_match", "meta",
            {"upper_labels": active_uppers, "liquids": active_liquids},
            {"matching_pairs": meta["matching_pairs"]},
            score, hard=True,
            message="Upper flavor label must match the liquid flavor."
        )
        upper_areas = {
            name: float(part_features[name]["relative_area_to_reference"]) if present(name) else 0.0
            for name in uppers
        }
        dominant_upper = max(upper_areas, key=upper_areas.get) if upper_areas else None
        foreign_upper_area = sum(
            area for name, area in upper_areas.items()
            if name != dominant_upper and area > 0.0
        )
        _add_rule_result(
            results, "meta::foreign_upper_label_area", "meta",
            {
                "dominant_upper_label": dominant_upper,
                "foreign_upper_area": foreign_upper_area,
                "upper_areas": upper_areas,
            },
            {"max": float(meta.get("foreign_upper_noise_max_area", 0.005))},
            0.0 if foreign_upper_area <= float(meta.get("foreign_upper_noise_max_area", 0.005)) else 1.0,
            hard=True,
            message="Only tiny icon/text fragments from non-dominant upper-label colors are allowed."
        )
        if len(active_uppers) == 1:
            upper = part_features[active_uppers[0]]
            lower = part_features["lower_label"]
            cap = part_features["bottle_cap"]
            liquid = part_features[meta["matching_pairs"][active_uppers[0]]] if expected_liquid else None
            cap_y = float(cap["centroid_relative_to_reference_xy"][1]) if cap["centroid_relative_to_reference_xy"] else None
            upper_y = float(upper["centroid_relative_to_reference_xy"][1]) if upper["centroid_relative_to_reference_xy"] else None
            lower_y = float(lower["centroid_relative_to_reference_xy"][1]) if lower["centroid_relative_to_reference_xy"] else None
            _add_rule_result(
                results, "layout::cap_above_upper_label", "layout",
                {"cap_center_y": cap_y, "upper_label_center_y": upper_y},
                rules["layout_rules"]["cap_above_upper_label"],
                max(
                    _range_violation(cap_y, rules["layout_rules"]["cap_above_upper_label"]["max_cap_center_y"]) if cap_y is not None else 1.0,
                    _range_violation(upper_y, rules["layout_rules"]["cap_above_upper_label"]["upper_label_center_y"]) if upper_y is not None else 1.0,
                ),
                hard=True,
                message="Cap and upper label must stay in their normal vertical zones."
            )
            upper_bbox = upper["bbox_relative_to_reference_xyxy"]
            lower_bbox = lower["bbox_relative_to_reference_xyxy"]
            gap = float(lower_bbox[1]) - float(upper_bbox[3]) if upper_bbox is not None and lower_bbox is not None else None
            _add_rule_result(
                results, "layout::lower_label_below_upper_label", "layout",
                {"gap": gap, "lower_label_center_y": lower_y},
                rules["layout_rules"]["lower_label_below_upper_label"],
                max(
                    _range_violation(gap, rules["layout_rules"]["lower_label_below_upper_label"]["gap_range"]) if gap is not None else 1.0,
                    _range_violation(lower_y, rules["layout_rules"]["lower_label_below_upper_label"]["lower_label_center_y"]) if lower_y is not None else 1.0,
                ),
                hard=False,
                message="Lower label must remain below the square flavor label."
            )
            if liquid and liquid["bbox_relative_to_reference_xyxy"] is not None:
                liquid_bbox = liquid["bbox_relative_to_reference_xyxy"]
                score = max(
                    _range_violation(float(liquid_bbox[1]), rules["layout_rules"]["liquid_fill_range"]["top_range"]),
                    _range_violation(float(liquid_bbox[3]), rules["layout_rules"]["liquid_fill_range"]["bottom_range"]),
                )
                observed = {"top": float(liquid_bbox[1]), "bottom": float(liquid_bbox[3])}
            else:
                score = 1.0
                observed = {"top": None, "bottom": None}
            _add_rule_result(
                results, "relation::liquid_fill_range", "relation",
                observed, rules["layout_rules"]["liquid_fill_range"], score,
                message="Liquid amount must stay within the normal fill range."
            )
            upper_abs_bbox = _bbox_as_tuple(upper, key="bbox_norm_xyxy")
            lower_abs_bbox = _bbox_as_tuple(lower, key="bbox_norm_xyxy")
            upper_aspect_score = _range_violation(
                _bbox_aspect(upper_bbox), rules["relation_rules"]["upper_label_aspect_range"]
            ) if upper_bbox is not None else 1.0
            lower_aspect_score = _range_violation(
                _bbox_aspect(lower_bbox), rules["relation_rules"]["lower_label_aspect_range"]
            ) if lower_bbox is not None else 1.0
            width_ratio = None
            if upper_bbox is not None and lower_bbox is not None:
                upper_width, _ = _bbox_width_height(upper_bbox)
                lower_width, _ = _bbox_width_height(lower_bbox)
                width_ratio = float(upper_width / max(lower_width, 1e-6))
            _add_rule_result(
                results, "relation::upper_label_shape", "relation",
                _bbox_aspect(upper_bbox) if upper_bbox is not None else None,
                rules["relation_rules"]["upper_label_aspect_range"],
                upper_aspect_score,
                message="The square upper label should preserve its normal aspect ratio."
            )
            _add_rule_result(
                results, "relation::lower_label_shape", "relation",
                _bbox_aspect(lower_bbox) if lower_bbox is not None else None,
                rules["relation_rules"]["lower_label_aspect_range"],
                lower_aspect_score,
                message="The strip lower label should preserve its normal aspect ratio."
            )
            _add_rule_result(
                results, "relation::upper_lower_width_ratio", "relation",
                width_ratio,
                rules["relation_rules"]["upper_over_lower_width_ratio_range"],
                _range_violation(width_ratio, rules["relation_rules"]["upper_over_lower_width_ratio_range"]) if width_ratio is not None else 1.0,
                message="Upper square label and lower strip label should keep their relative widths."
            )
            if upper_abs_bbox is not None:
                upper_zone_score = max(
                    _range_violation(float(upper_abs_bbox[1]), rules["layout_rules"]["upper_label_absolute_vertical_zone"]["top_range"]),
                    _range_violation(float(upper_abs_bbox[3]), rules["layout_rules"]["upper_label_absolute_vertical_zone"]["bottom_range"]),
                )
            else:
                upper_zone_score = 1.0
            _add_rule_result(
                results, "layout::upper_label_absolute_zone", "layout",
                {
                    "top": float(upper_abs_bbox[1]) if upper_abs_bbox is not None else None,
                    "bottom": float(upper_abs_bbox[3]) if upper_abs_bbox is not None else None,
                },
                rules["layout_rules"]["upper_label_absolute_vertical_zone"],
                upper_zone_score,
                hard=False,
                message="Upper square label must stay in the bottle's middle band."
            )
            if lower_abs_bbox is not None:
                lower_zone_score = max(
                    _range_violation(float(lower_abs_bbox[1]), rules["layout_rules"]["lower_label_absolute_vertical_zone"]["top_range"]),
                    _range_violation(float(lower_abs_bbox[3]), rules["layout_rules"]["lower_label_absolute_vertical_zone"]["bottom_range"]),
                )
            else:
                lower_zone_score = 1.0
            _add_rule_result(
                results, "layout::lower_label_absolute_zone", "layout",
                {
                    "top": float(lower_abs_bbox[1]) if lower_abs_bbox is not None else None,
                    "bottom": float(lower_abs_bbox[3]) if lower_abs_bbox is not None else None,
                },
                rules["layout_rules"]["lower_label_absolute_vertical_zone"],
                lower_zone_score,
                hard=False,
                message="Lower strip label must stay near the bottle bottom."
            )
            swapped_score = 0.0
            if upper_abs_bbox is None or lower_abs_bbox is None:
                swapped_score = 1.0
            else:
                upper_center = (float(upper_abs_bbox[1]) + float(upper_abs_bbox[3])) * 0.5
                lower_center = (float(lower_abs_bbox[1]) + float(lower_abs_bbox[3])) * 0.5
                if upper_center >= lower_center:
                    swapped_score = 1.0
            _add_rule_result(
                results, "meta::swapped_label_positions", "meta",
                {
                    "upper_center_y": (float(upper_abs_bbox[1]) + float(upper_abs_bbox[3])) * 0.5 if upper_abs_bbox is not None else None,
                    "lower_center_y": (float(lower_abs_bbox[1]) + float(lower_abs_bbox[3])) * 0.5 if lower_abs_bbox is not None else None,
                },
                {"upper_center_y_lt_lower_center_y": True},
                swapped_score,
                hard=True,
                message="Square flavor label and lower strip label must not be swapped."
            )
            if image_rgb is not None and masks_by_name is not None:
                upper_mask = masks_by_name[active_uppers[0]].astype(bool)
                lower_mask = masks_by_name["lower_label"].astype(bool)
                aligned_rgb = _align_rgb_to_mask(image_rgb, upper_mask.shape)
                gray = _rgb_gray(aligned_rgb)
                if upper_mask.any() and lower_mask.any():
                    gray_diff = abs(float(gray[upper_mask].mean()) - float(gray[lower_mask].mean()))
                    gray_rule = rules.get("appearance_rules", {}).get("juice_label_icon_contrast", {}).get("label_gray_diff_range")
                    gray_score = _range_violation(gray_diff, gray_rule) if gray_rule is not None else 0.0
                    _add_rule_result(
                        results, "appearance::label_gray_difference", "appearance",
                        gray_diff, gray_rule, gray_score,
                        message="Upper and lower labels should preserve their normal brightness contrast."
                    )

    elif dataset_key == "pushpins":
        anchors = rules["meta_rules"].get("grid_anchors", {})
        pin_grid = np.zeros((3, 5), dtype=np.int32)
        pin_fill_grid = None
        grid_fill_rules = rules["meta_rules"].get("grid_fill_rules", {})
        if masks_by_name is not None and "pushpin" in masks_by_name:
            row_edges = _anchor_edges(anchors.get("pushpin_rows", []))
            col_edges = _anchor_edges(anchors.get("pushpin_cols", []))
            pin_fill_grid = _grid_fill_ratios(masks_by_name["pushpin"], row_edges, col_edges)
            low_threshold = float(grid_fill_rules.get("pushpin_low_cell_fill_threshold", 0.06))
            pin_grid = (pin_fill_grid >= low_threshold).astype(np.int32)
        pin_missing = int(np.sum(pin_grid == 0))
        pin_duplicates = 0
        row_counts = np.sum(pin_grid > 0, axis=1).astype(int).tolist()
        col_counts = np.sum(pin_grid > 0, axis=0).astype(int).tolist()
        occupied_cells = int(np.sum(pin_grid > 0))
        cell_fill_range = grid_fill_rules.get(
            "pushpin_cell_fill_ratio_range",
            {"min": 0.03, "max": 0.16},
        )
        if pin_fill_grid is not None:
            occupied_fill = pin_fill_grid[pin_grid > 0]
            low_threshold = float(grid_fill_rules.get("pushpin_low_cell_fill_threshold", 0.06))
            high_threshold = float(grid_fill_rules.get("pushpin_high_cell_fill_threshold", 0.16))
            low_cell_count = int(np.sum(pin_fill_grid < low_threshold))
            high_cell_count = int(np.sum(pin_fill_grid > high_threshold))
        else:
            low_cell_count = 15
            high_cell_count = 0
        allowed_low = int(grid_fill_rules.get("allowed_low_cell_count", 0))
        allowed_high = int(grid_fill_rules.get("allowed_high_cell_count", 0))
        grid_score = 0.0 if low_cell_count <= allowed_low and high_cell_count <= allowed_high else 1.0
        _add_rule_result(
            results, "meta::pushpin_grid_complete", "meta",
            {
                "missing_cells": pin_missing,
                "duplicate_cells": pin_duplicates,
                "grid": pin_grid.tolist(),
                "fill_grid": pin_fill_grid.tolist() if pin_fill_grid is not None else None,
                "occupied_cells": occupied_cells,
                "row_counts": row_counts,
                "col_counts": col_counts,
                "low_cell_count": low_cell_count,
                "high_cell_count": high_cell_count,
            },
            {
                "low_cell_fill_threshold": float(grid_fill_rules.get("pushpin_low_cell_fill_threshold", 0.06)),
                "high_cell_fill_threshold": float(grid_fill_rules.get("pushpin_high_cell_fill_threshold", 0.16)),
                "allowed_low_cell_count": allowed_low,
                "allowed_high_cell_count": allowed_high,
                "cell_fill_ratio_range": cell_fill_range,
            },
            grid_score,
            hard=True,
            message="Normal pushpins should occupy a full 5x3 grid, five per row and three per column."
        )

    elif dataset_key == "splicing_connectors":
        groups = rules["meta_rules"]["connector_groups"]
        active_groups = []
        for group_name, part_names in groups.items():
            if all(present(name) for name in part_names):
                active_groups.append(group_name)
        _add_rule_result(
            results, "meta::exactly_one_group_active", "meta",
            active_groups, {"exactly_one_group_active": list(groups.keys())},
            0.0 if len(active_groups) == 1 else 1.0, hard=True,
            message="Exactly one connector type should be active."
        )
        if len(active_groups) == 1:
            group_name = active_groups[0]
            left_name, right_name, wire_name = groups[group_name]
            left_bbox = part_features[left_name]["bbox_relative_to_reference_xyxy"]
            right_bbox = part_features[right_name]["bbox_relative_to_reference_xyxy"]
            wire_bbox = part_features[wire_name]["bbox_relative_to_reference_xyxy"]
            if left_bbox is not None and right_bbox is not None and wire_bbox is not None:
                left_gap = float(wire_bbox[0]) - float(left_bbox[2])
                right_gap = float(right_bbox[0]) - float(wire_bbox[2])
                gap_range = rules["relation_rules"][f"{group_name}_wire_gap_range"]
                score = max(_range_violation(left_gap, gap_range), _range_violation(right_gap, gap_range))
                observed = {"left_gap": left_gap, "right_gap": right_gap}
            else:
                score = 1.0
                observed = {"left_gap": None, "right_gap": None}
            _add_rule_result(
                results, "relation::wire_terminal_alignment", "relation",
                observed, rules["relation_rules"][f"{group_name}_wire_gap_range"], score,
                message="Wire endpoints should align with the two terminal bodies."
            )
            wire_part = part_features[wire_name]
            wire_components = _components_over_area(
                wire_part,
                _component_min_area_pixels(
                    wire_part,
                    rules.get("meta_rules", {}),
                    wire_name,
                    legacy_key="wire_effective_component_min_area",
                    ratio_key="wire_effective_component_min_area_ratio",
                    default=128.0,
                ),
            )
            wire_count = float(len(wire_components))
            _add_rule_result(
                results, "meta::wire_component_count", "meta",
                wire_count,
                rules["relation_rules"][f"{group_name}_wire_component_count_range"],
                _range_violation(wire_count, rules["relation_rules"][f"{group_name}_wire_component_count_range"]),
                hard=True,
                message="A normal connector should have a single connected wire."
            )
            wire_bbox_norm = _bbox_as_tuple(wire_part, key="bbox_norm_xyxy")
            if wire_bbox_norm is not None:
                span_x, span_y = _bbox_width_height(wire_bbox_norm)
                span_x_score = _range_violation(span_x, rules["relation_rules"][f"{group_name}_wire_span_x_range"])
                span_y_score = _range_violation(span_y, rules["relation_rules"][f"{group_name}_wire_span_y_range"])
            else:
                span_x = None
                span_y = None
                span_x_score = 1.0
                span_y_score = 1.0
            _add_rule_result(
                results, "relation::wire_span_x", "relation",
                span_x, rules["relation_rules"][f"{group_name}_wire_span_x_range"], span_x_score,
                message="Wire horizontal span should match the connector type."
            )
            _add_rule_result(
                results, "relation::wire_span_y", "relation",
                span_y, rules["relation_rules"][f"{group_name}_wire_span_y_range"], span_y_score,
                message="Wire thickness / vertical span should stay normal."
            )
            if masks_by_name is not None:
                left_contact = _wire_terminal_contact(masks_by_name[left_name], masks_by_name[wire_name], side="left")
                right_contact = _wire_terminal_contact(masks_by_name[right_name], masks_by_name[wire_name], side="right")
            else:
                left_contact = None
                right_contact = None
            if left_contact is not None and right_contact is not None:
                ratio_diff = abs(float(left_contact["ratio"]) - float(right_contact["ratio"]))
                left_ratio_score = _range_violation(
                    float(left_contact["ratio"]), rules["relation_rules"][f"{group_name}_wire_left_contact_ratio_range"]
                )
                right_ratio_score = _range_violation(
                    float(right_contact["ratio"]), rules["relation_rules"][f"{group_name}_wire_right_contact_ratio_range"]
                )
                diff_score = _range_violation(
                    ratio_diff, rules["relation_rules"][f"{group_name}_wire_contact_ratio_diff_range"]
                )
            else:
                ratio_diff = None
                left_ratio_score = 1.0
                right_ratio_score = 1.0
                diff_score = 1.0
            _add_rule_result(
                results, "relation::wire_contact_position", "relation",
                {
                    "left_ratio": float(left_contact["ratio"]) if left_contact is not None else None,
                    "right_ratio": float(right_contact["ratio"]) if right_contact is not None else None,
                },
                {
                    "left": rules["relation_rules"][f"{group_name}_wire_left_contact_ratio_range"],
                    "right": rules["relation_rules"][f"{group_name}_wire_right_contact_ratio_range"],
                },
                max(left_ratio_score, right_ratio_score),
                message="Wire should enter both terminals at valid clamp heights."
            )
            _add_rule_result(
                results, "relation::wire_contact_position_match", "relation",
                ratio_diff,
                rules["relation_rules"][f"{group_name}_wire_contact_ratio_diff_range"],
                diff_score,
                hard=True,
                message="Left and right wire entry positions should correspond to the same clamp index."
            )
            if image_rgb is not None and masks_by_name is not None:
                appearance_rule = rules.get("appearance_rules", {}).get(f"{group_name}_wire_center_rgb")
                if appearance_rule is not None:
                    wire_mask = masks_by_name[wire_name].astype(bool)
                    aligned_rgb = _align_rgb_to_mask(image_rgb, wire_mask.shape)
                    if wire_mask.any():
                        ys, xs = np.where(wire_mask)
                        lo = int(max(0, np.quantile(xs, 0.25)))
                        hi = int(min(wire_mask.shape[1] - 1, np.quantile(xs, 0.75)))
                        center_mask = wire_mask.copy()
                        center_mask[:, :lo] = False
                        center_mask[:, hi + 1 :] = False
                        if center_mask.any():
                            center_rgb = aligned_rgb[center_mask].mean(axis=0)
                            mean_rgb = np.asarray(appearance_rule["mean_rgb"], dtype=np.float32)
                            distance = float(np.linalg.norm(center_rgb.astype(np.float32) - mean_rgb))
                            color_score = _range_violation(distance, appearance_rule["distance_range"])
                        else:
                            distance = None
                            color_score = 1.0
                    else:
                        distance = None
                        color_score = 1.0
                    _add_rule_result(
                        results, "appearance::wire_color_signature", "appearance",
                        distance, appearance_rule["distance_range"], color_score,
                        message="Wire center color should match the connector type."
                    )
    elif dataset_key == "screw_bag":
        long_area = float(part_features["long_screw_shaft"]["relative_area_to_reference"]) if present("long_screw_shaft") else 0.0
        short_area = float(part_features["short_screw_shaft"]["relative_area_to_reference"]) if present("short_screw_shaft") else 0.0
        shaft_margin = long_area - short_area
        _add_rule_result(
            results, "relation::shaft_area_margin", "relation",
            shaft_margin, rules["relation_rules"]["shaft_area_margin_range"],
            _range_violation(shaft_margin, rules["relation_rules"]["shaft_area_margin_range"]),
            message="The long shaft should stay noticeably larger than the short shaft."
        )
        if long_area > 0.0:
            head_ratio = float(part_features["screw_head"]["relative_area_to_reference"]) / max(long_area, 1e-6)
        else:
            head_ratio = None
        _add_rule_result(
            results, "relation::head_to_long_area_ratio", "relation",
            head_ratio, rules["relation_rules"]["head_to_long_area_ratio_range"],
            _range_violation(head_ratio, rules["relation_rules"]["head_to_long_area_ratio_range"]) if head_ratio is not None else 1.0,
            message="Screw head size should stay consistent with the long screw shaft."
        )
        hard_area_bounds = rules.get("meta_rules", {}).get("hard_area_bounds", {})
        for part_name, bounds in hard_area_bounds.items():
            observed = float(part_features[part_name]["relative_area_to_reference"]) if present(part_name) else None
            score = 0.0
            if observed is None or observed < float(bounds["min"]) or observed > float(bounds["max"]):
                score = 1.0
            _add_rule_result(
                results, f"meta::hard_area_bound::{part_name}", "meta",
                observed, bounds, score, hard=True,
                message=f"Part '{part_name}' area is far outside the normal range."
            )
        count_bounds = rules.get("meta_rules", {}).get("effective_component_count_bounds", {})
        for part_name, bounds in count_bounds.items():
            threshold = _component_min_area_pixels(part_features[part_name], rules.get("meta_rules", {}), part_name)
            observed = float(len(_components_over_area(part_features[part_name], threshold))) if present(part_name) else None
            count_score = 0.0
            if observed is None or observed < float(bounds["min"]) or observed > float(bounds["max"]):
                count_score = 1.0
            _add_rule_result(
                results, f"meta::effective_component_count::{part_name}", "meta",
                observed, bounds, count_score, hard=True,
                message=f"Part '{part_name}' effective component count is outside the normal range."
            )
        for part_name, relation_name in (
            ("long_screw_shaft", "long_maxdiag_range"),
            ("short_screw_shaft", "short_maxdiag_range"),
        ):
            threshold = _component_min_area_pixels(part_features[part_name], rules.get("meta_rules", {}), part_name)
            components = _components_over_area(part_features[part_name], threshold)
            if components:
                bbox = components[0]["bbox_norm_xyxy"]
                width, height = _bbox_width_height(bbox)
                diag = float((width ** 2 + height ** 2) ** 0.5)
                diag_score = _range_violation(diag, rules["relation_rules"][relation_name])
            else:
                diag = None
                diag_score = 1.0
            _add_rule_result(
                results, f"relation::{part_name}_maxdiag", "relation",
                diag, rules["relation_rules"][relation_name], diag_score,
                message=f"Part '{part_name}' longest component length should stay within the normal range."
            )

    return results


def summarize_rule_results(
    rule_results: Mapping[str, Dict],
    rules: Mapping[str, Dict],
) -> Dict[str, object]:
    weights = rules["scoring"]["weights"]
    hard_prefixes = tuple(rules["scoring"]["hard_failure_prefixes"])
    weighted_sum = 0.0
    total_weight = 0.0
    hard_failure = False
    failed_rules = []
    for name, result in rule_results.items():
        category = str(result["category"])
        weight = float(weights.get(category, 1.0))
        score = float(result["score"])
        weighted_sum += weight * score
        total_weight += weight
        if score > 0.0:
            failed_rules.append(name)
        if result.get("hard_failure") and score > 0.0:
            hard_failure = True
        elif any(name.startswith(prefix) for prefix in hard_prefixes) and score > 0.0:
            hard_failure = True
    anomaly_score = weighted_sum / total_weight if total_weight > 0 else 0.0
    is_logical_anomaly = hard_failure or anomaly_score >= float(rules["scoring"]["score_threshold"])
    return {
        "logical_anomaly_score": float(anomaly_score),
        "score_threshold": float(rules["scoring"]["score_threshold"]),
        "hard_failure": bool(hard_failure),
        "num_failed_rules": int(len(failed_rules)),
        "failed_rules": failed_rules,
        "is_logical_anomaly": bool(is_logical_anomaly),
    }


def build_loco_logic_rules_from_config(
    dataset_config_path: str | Path,
    output_path: str | Path,
    mask_roots: Iterable[str | Path] | None = None,
    quantiles: Mapping[str, float] | None = None,
) -> Dict:
    dataset_key = dataset_key_from_config_path(dataset_config_path)
    if mask_roots is None:
        root_map = {
            "breakfast_box": ["MVTec_LOCO_AD_seg_all/breakfast_box"],
            "juice_bottle": ["MVTec_LOCO_AD_seg_all/juice_bottle"],
            "pushpins": ["MVTec_LOCO_AD_seg_all/pushpins"],
            "screw_bag": ["MVTec_LOCO_AD_seg_all/screw_bag"],
            "splicing_connectors": ["MVTec_LOCO_AD_seg_all/splicing_connectors"],
        }
        mask_roots = root_map[dataset_key]
    return build_loco_logic_rules(
        dataset_key=dataset_key,
        mask_roots=mask_roots,
        output_path=output_path,
        dataset_config_path=dataset_config_path,
        quantiles=quantiles,
    )
