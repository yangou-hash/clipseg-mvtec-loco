"""MVTec LOCO splicing_connectors prompt-conditioned dataset."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from datasets.mvtec_loco_base import MVTecLocoPromptDatasetBase


class MVTecLocoSplicingConnectorsPromptDataset(MVTecLocoPromptDatasetBase):
    """CLIPSeg dataset for upper connector terminals and wires.

    Lower large colored blocks and tiny red dots are intentionally ignored; the
    task focuses on the upper logical connector parts used by the rule engine.
    """

    default_dataset_config = "configs/mvtec_loco_splicing_connectors/dataset_config.yaml"

    def __init__(self, *args, min_component_area=64, upper_region_max_y=0.45, **kwargs):
        self.min_component_area = int(min_component_area)
        self.upper_region_max_y = float(upper_region_max_y)
        super().__init__(*args, **kwargs)

    def _after_config_loaded(self) -> None:
        self.color_to_class: Dict[Tuple[int, int, int], int] = {}
        self.color_roles: Dict[Tuple[int, int, int], str] = {}
        for class_idx, cls in enumerate(self.classes):
            class_id = int(cls["class_id"])
            if class_id != class_idx + 1:
                raise ValueError(f"class_id should be contiguous from 1, got {class_id} at index={class_idx}")

            color = tuple(int(v) for v in cls["color"])
            if color in self.color_to_class:
                raise ValueError(f"Color {color} appears in multiple classes.")
            self.color_to_class[color] = class_id
            self.color_roles[color] = str(cls.get("role", "")).strip().lower()

    def _is_valid_component(self, color: Tuple[int, int, int], area: int, y_center: float) -> bool:
        role = self.color_roles[color]
        if y_center >= self.upper_region_max_y:
            return False
        if area < self.min_component_area:
            return False
        if role.endswith("_wire"):
            return area >= 512
        return True

    def _rgb_to_label(self, rgb: np.ndarray) -> torch.Tensor:
        label = np.zeros(rgb.shape[:2], dtype=np.uint8)
        for color, class_id in self.color_to_class.items():
            color_mask = np.all(rgb == np.array(color, dtype=np.uint8), axis=-1).astype(np.uint8)
            if color_mask.sum() == 0:
                continue

            n, comp, stats, _ = cv2.connectedComponentsWithStats(color_mask, connectivity=8)
            for idx in range(1, n):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                ys, _ = np.where(comp == idx)
                if len(ys) == 0:
                    continue

                y_center = float(ys.mean() / rgb.shape[0])
                if self._is_valid_component(color=color, area=area, y_center=y_center):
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
