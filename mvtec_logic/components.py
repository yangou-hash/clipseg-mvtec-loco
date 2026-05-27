"""Connected-component and geometric feature extraction."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - optional fast path
    cv2 = None


@dataclass
class ConnectedComponent:
    area: int
    bbox_xyxy: Tuple[int, int, int, int]
    bbox_norm_xyxy: Tuple[float, float, float, float]
    centroid_xy: Tuple[float, float]
    centroid_norm_xy: Tuple[float, float]


def _iter_neighbors(y: int, x: int, h: int, w: int) -> Iterable[Tuple[int, int]]:
    y0 = max(0, y - 1)
    y1 = min(h, y + 2)
    x0 = max(0, x - 1)
    x1 = min(w, x + 2)
    for ny in range(y0, y1):
        for nx in range(x0, x1):
            if ny == y and nx == x:
                continue
            yield ny, nx


def connected_components(mask: np.ndarray) -> List[ConnectedComponent]:
    """Return 8-connected components sorted by descending area."""

    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}")

    mask_bool = mask.astype(bool)
    h, w = mask_bool.shape

    if cv2 is not None:
        mask_uint8 = mask_bool.astype(np.uint8)
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask_uint8, connectivity=8)
        components: List[ConnectedComponent] = []
        for label_idx in range(1, num_labels):
            left = int(stats[label_idx, cv2.CC_STAT_LEFT])
            top = int(stats[label_idx, cv2.CC_STAT_TOP])
            width = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            height = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            cx, cy = centroids[label_idx]
            right = left + width - 1
            bottom = top + height - 1
            components.append(
                ConnectedComponent(
                    area=area,
                    bbox_xyxy=(left, top, right, bottom),
                    bbox_norm_xyxy=(
                        left / float(w),
                        top / float(h),
                        right / float(w),
                        bottom / float(h),
                    ),
                    centroid_xy=(float(cx), float(cy)),
                    centroid_norm_xy=(
                        float(cx / float(w)),
                        float(cy / float(h)),
                    ),
                )
            )
        components.sort(key=lambda c: c.area, reverse=True)
        return components

    seen = np.zeros((h, w), dtype=np.uint8)
    components: List[ConnectedComponent] = []

    for y in range(h):
        for x in range(w):
            if not mask_bool[y, x] or seen[y, x]:
                continue

            q = deque([(y, x)])
            seen[y, x] = 1
            ys: List[int] = []
            xs: List[int] = []

            while q:
                cy, cx = q.popleft()
                ys.append(cy)
                xs.append(cx)
                for ny, nx in _iter_neighbors(cy, cx, h, w):
                    if mask_bool[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = 1
                        q.append((ny, nx))

            ys_arr = np.asarray(ys, dtype=np.float32)
            xs_arr = np.asarray(xs, dtype=np.float32)
            left = int(xs_arr.min())
            right = int(xs_arr.max())
            top = int(ys_arr.min())
            bottom = int(ys_arr.max())
            components.append(
                ConnectedComponent(
                    area=len(xs),
                    bbox_xyxy=(left, top, right, bottom),
                    bbox_norm_xyxy=(
                        left / float(w),
                        top / float(h),
                        right / float(w),
                        bottom / float(h),
                    ),
                    centroid_xy=(float(xs_arr.mean()), float(ys_arr.mean())),
                    centroid_norm_xy=(
                        float(xs_arr.mean() / float(w)),
                        float(ys_arr.mean() / float(h)),
                    ),
                )
            )

    components.sort(key=lambda c: c.area, reverse=True)
    return components


def bbox_contains(inner: Tuple[float, float, float, float], outer: Tuple[float, float, float, float]) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and inner[2] <= outer[2]
        and inner[3] <= outer[3]
    )


def bbox_from_mask(mask: np.ndarray) -> Tuple[int, int, int, int] | None:
    ys, xs = np.where(mask.astype(bool))
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _normalize_bbox_to_reference(
    bbox_xyxy: Tuple[int, int, int, int],
    ref_bbox_xyxy: Tuple[int, int, int, int],
) -> Tuple[float, float, float, float]:
    ref_left, ref_top, ref_right, ref_bottom = ref_bbox_xyxy
    ref_w = max(1, ref_right - ref_left + 1)
    ref_h = max(1, ref_bottom - ref_top + 1)
    left, top, right, bottom = bbox_xyxy
    return (
        (left - ref_left) / float(ref_w),
        (top - ref_top) / float(ref_h),
        (right - ref_left) / float(ref_w),
        (bottom - ref_top) / float(ref_h),
    )


def _normalize_point_to_reference(
    point_xy: Tuple[float, float],
    ref_bbox_xyxy: Tuple[int, int, int, int],
) -> Tuple[float, float]:
    ref_left, ref_top, ref_right, ref_bottom = ref_bbox_xyxy
    ref_w = max(1, ref_right - ref_left + 1)
    ref_h = max(1, ref_bottom - ref_top + 1)
    return (
        (point_xy[0] - ref_left) / float(ref_w),
        (point_xy[1] - ref_top) / float(ref_h),
    )


def extract_part_features(
    masks_by_name: Mapping[str, np.ndarray],
    reference_part: str,
) -> Dict[str, Dict]:
    """Extract area, component, and reference-normalized geometry for each part."""

    if reference_part not in masks_by_name:
        raise KeyError(f"Reference part '{reference_part}' was not provided.")

    ref_mask = masks_by_name[reference_part].astype(bool)
    ref_bbox = bbox_from_mask(ref_mask)
    if ref_bbox is None:
        raise ValueError(f"Reference part '{reference_part}' mask is empty.")

    ref_area = int(ref_mask.sum())
    h, w = ref_mask.shape

    features: Dict[str, Dict] = {}
    for name, mask in masks_by_name.items():
        mask_bool = mask.astype(bool)
        total_area = int(mask_bool.sum())
        bbox = bbox_from_mask(mask_bool)
        components = connected_components(mask_bool)
        feature = {
            "present": bool(total_area > 0),
            "image_shape_hw": [int(h), int(w)],
            "total_area": total_area,
            "relative_area_to_image": float(total_area / float(h * w)),
            "relative_area_to_reference": float(total_area / float(ref_area)) if ref_area > 0 else 0.0,
            "component_count": len(components),
            "component_areas": [int(c.area) for c in components],
            "bbox_xyxy": list(bbox) if bbox is not None else None,
            "bbox_norm_xyxy": [
                bbox[0] / float(w),
                bbox[1] / float(h),
                bbox[2] / float(w),
                bbox[3] / float(h),
            ]
            if bbox is not None
            else None,
            "bbox_relative_to_reference_xyxy": list(_normalize_bbox_to_reference(bbox, ref_bbox))
            if bbox is not None
            else None,
            "centroid_xy": None,
            "centroid_norm_xy": None,
            "centroid_relative_to_reference_xy": None,
            "components": [],
        }

        if total_area > 0:
            ys, xs = np.where(mask_bool)
            centroid_xy = (float(xs.mean()), float(ys.mean()))
            feature["centroid_xy"] = [centroid_xy[0], centroid_xy[1]]
            feature["centroid_norm_xy"] = [centroid_xy[0] / float(w), centroid_xy[1] / float(h)]
            feature["centroid_relative_to_reference_xy"] = list(
                _normalize_point_to_reference(centroid_xy, ref_bbox)
            )

        for component in components:
            feature["components"].append(
                {
                    "area": int(component.area),
                    "relative_area_to_reference": float(component.area / float(ref_area)) if ref_area > 0 else 0.0,
                    "bbox_xyxy": list(component.bbox_xyxy),
                    "bbox_norm_xyxy": list(component.bbox_norm_xyxy),
                    "bbox_relative_to_reference_xyxy": list(
                        _normalize_bbox_to_reference(component.bbox_xyxy, ref_bbox)
                    ),
                    "centroid_xy": list(component.centroid_xy),
                    "centroid_norm_xy": list(component.centroid_norm_xy),
                    "centroid_relative_to_reference_xy": list(
                        _normalize_point_to_reference(component.centroid_xy, ref_bbox)
                    ),
                }
            )

        features[name] = feature

    return features


def extract_part_features_with_reference_mask(
    masks_by_name: Mapping[str, np.ndarray],
    reference_mask: np.ndarray,
    reference_name: str = "__reference__",
) -> Dict[str, Dict]:
    """Extract features using an explicit reference mask instead of a named part."""

    if reference_name in masks_by_name:
        raise KeyError(f"Reference name '{reference_name}' collides with an existing part name.")

    augmented_masks = dict(masks_by_name)
    augmented_masks[reference_name] = reference_mask.astype(bool)
    features = extract_part_features(augmented_masks, reference_part=reference_name)
    features.pop(reference_name, None)
    return features


def color_mask(rgb: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image, got shape {rgb.shape}")
    return np.all(rgb == np.asarray(color, dtype=np.uint8), axis=-1)
