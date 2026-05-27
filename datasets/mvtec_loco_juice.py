"""MVTec LOCO juice_bottle prompt-conditioned dataset."""

from __future__ import annotations

from typing import Dict, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from datasets.mvtec_loco_base import MVTecLocoPromptDatasetBase


class MVTecLocoJuicePromptDataset(MVTecLocoPromptDatasetBase):
    """CLIPSeg dataset for juice_bottle parts and flavor variants.

    The GT masks use one color per semantic part.  Tiny fragments and components
    outside the expected vertical band are ignored to avoid training on annotation
    noise in anomaly masks.
    """

    default_dataset_config = "configs/mvtec_loco_juice/dataset_config.yaml"

    def __init__(self, *args, min_component_area=64, **kwargs):
        self.min_component_area = int(min_component_area)
        super().__init__(*args, **kwargs)

    def _after_config_loaded(self) -> None:
        self.color_to_class: Dict[Tuple[int, int, int], int] = {}
        self.cap_color: Optional[Tuple[int, int, int]] = None
        self.lower_label_color: Optional[Tuple[int, int, int]] = None
        self.upper_label_colors: Set[Tuple[int, int, int]] = set()
        self.liquid_colors: Set[Tuple[int, int, int]] = set()

        for class_idx, cls in enumerate(self.classes):
            class_id = int(cls["class_id"])
            if class_id != class_idx + 1:
                raise ValueError(f"class_id should be contiguous from 1, got {class_id} at index={class_idx}")

            color = tuple(int(v) for v in cls["color"])
            if color in self.color_to_class:
                raise ValueError(f"Color {color} appears in multiple classes.")
            self.color_to_class[color] = class_id

            role = str(cls.get("role", "")).strip().lower()
            if role == "cap":
                self.cap_color = color
            elif role == "lower_label":
                self.lower_label_color = color
            elif role == "upper_label":
                self.upper_label_colors.add(color)
            elif role == "liquid":
                self.liquid_colors.add(color)

        if self.cap_color is None or self.lower_label_color is None:
            raise ValueError("dataset_config classes must include one cap role and one lower_label role")
        if not self.upper_label_colors or not self.liquid_colors:
            raise ValueError("dataset_config classes must include upper_label and liquid role colors")

    def _assign_class_from_color(self, color: Tuple[int, int, int], y_center: float) -> Optional[int]:
        class_id = self.color_to_class.get(color)
        if class_id is None:
            return None

        role = self.classes[class_id - 1].get("role", "")
        if role == "upper_label" and not (0.35 <= y_center <= 0.70):
            return None
        if role == "liquid" and not (0.35 <= y_center <= 0.80):
            return None
        if role == "cap" and y_center > 0.35:
            return None
        if role == "lower_label" and y_center < 0.65:
            return None
        return class_id

    def _rgb_to_label(self, rgb: np.ndarray) -> torch.Tensor:
        label = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for color in self.color_to_class:
            color_mask = np.all(rgb == np.array(color, dtype=np.uint8), axis=-1).astype(np.uint8)
            if color_mask.sum() == 0:
                continue

            n, comp, stats, _ = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
            for idx in range(1, n):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if area < self.min_component_area:
                    continue
                ys, _ = np.where(comp == idx)
                y_center = float(ys.mean() / rgb.shape[0])
                class_id = self._assign_class_from_color(color=color, y_center=y_center)
                if class_id is not None:
                    label[comp == idx] = class_id
        return torch.from_numpy(label).long()

    def _load_label(self, rel_path: str) -> torch.Tensor:
        cached = self._label_cache.get(rel_path)
        if cached is not None:
            return cached

        label_orig = self._rgb_to_label(self._read_mask_rgb(rel_path))
        label = F.interpolate(
            label_orig[None, None].float(),
            size=(self.image_size, self.image_size),
            mode="nearest",
        )[0, 0].long()
        self._label_cache[rel_path] = label
        return label
