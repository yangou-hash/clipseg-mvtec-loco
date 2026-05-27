"""MVTec LOCO pushpins prompt-conditioned dataset."""

from __future__ import annotations

from typing import List, Optional, Set, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from datasets.mvtec_loco_base import MVTecLocoPromptDatasetBase


class MVTecLocoPushpinsPromptDataset(MVTecLocoPromptDatasetBase):
    """CLIPSeg dataset for pushpin and vertical-divider masks."""

    default_dataset_config = "configs/mvtec_loco_pushpins/dataset_config.yaml"

    def __init__(self, *args, use_color_prior=True, **kwargs):
        self.use_color_prior = bool(use_color_prior)
        super().__init__(*args, **kwargs)

    def _after_config_loaded(self) -> None:
        self.pin_palette = self._to_color_set(self.dataset_config.get("pushpin_palette", []))
        self.divider_palette = self._to_color_set(self.dataset_config.get("vertical_divider_palette", []))
        rule = self.dataset_config.get("vertical_rule", {})
        self.vrule_max_width = int(rule.get("max_width", 8))
        self.vrule_min_height = int(rule.get("min_height", 40))
        self.vrule_min_aspect_ratio = float(rule.get("min_aspect_ratio", 6.0))
        self.vrule_min_area = int(rule.get("min_area", 120))

    @staticmethod
    def _to_color_set(color_list: List[List[int]]) -> Set[Tuple[int, int, int]]:
        return {tuple(int(x) for x in color) for color in color_list}

    def _is_vertical_component(self, w: int, h: int, area: int) -> bool:
        if w <= 0 or h <= 0:
            return False
        aspect = float(h) / float(max(w, 1))
        return (
            w <= self.vrule_max_width
            and h >= self.vrule_min_height
            and aspect >= self.vrule_min_aspect_ratio
            and area >= self.vrule_min_area
        )

    def _prior_class_for_color(self, color: Tuple[int, int, int]) -> Optional[int]:
        if not self.use_color_prior:
            return None
        if color in self.divider_palette:
            return 2
        if color in self.pin_palette:
            return 1
        return None

    def _rgb_to_label(self, rgb: np.ndarray) -> torch.Tensor:
        label = np.zeros(rgb.shape[:2], dtype=np.uint8)
        fg_mask = np.any(rgb != np.array(self.background_color, dtype=np.uint8), axis=-1).astype(np.uint8)
        n, comp_map, stats, _ = cv2.connectedComponentsWithStats(fg_mask, connectivity=8)

        for idx in range(1, n):
            x, y, w, h, area = [int(v) for v in stats[idx]]
            patch = comp_map[y : y + h, x : x + w]
            ys, xs = np.where(patch == idx)
            if len(ys) == 0:
                continue

            color = tuple(rgb[y + ys[0], x + xs[0]].tolist())
            prior = self._prior_class_for_color(color)
            is_vertical = self._is_vertical_component(w=w, h=h, area=area)

            # Geometry is primary; color only rescues broken/thin divider pieces.
            if not is_vertical and prior == 2:
                aspect = float(h) / float(max(w, 1))
                is_vertical = (
                    w <= self.vrule_max_width + 2
                    and h >= self.vrule_min_height // 2
                    and aspect >= max(3.0, self.vrule_min_aspect_ratio / 2.0)
                )

            label[comp_map == idx] = 2 if is_vertical else 1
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
