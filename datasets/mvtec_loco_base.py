"""Shared dataset machinery for MVTec LOCO prompt-conditioned segmentation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from datasets.utils import blend_image_segmentation


REQUIRED_DATASET_CONFIG_KEYS = {"image_root", "mask_root", "split_file", "background", "classes"}


def load_mvtec_loco_config(dataset_config: str | Path) -> Dict:
    """Load and validate a MVTec LOCO dataset config."""

    with Path(dataset_config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    missing = REQUIRED_DATASET_CONFIG_KEYS - set(config.keys())
    if missing:
        raise KeyError(f"Missing keys in dataset config {dataset_config}: {sorted(missing)}")
    return config


def resolve_image_root(image_root: str | Path) -> Path:
    """Resolve the configured image root, accepting the compact local `orig_512` layout.

    Some local runs store images at `orig_512/<dataset>` while configs reference
    `MVTec_LOCO_AD_512size/orig_512/<dataset>`.  This compatibility path is
    explicit so the published configs remain portable without hard-coding an
    absolute machine path.
    """

    root = Path(image_root)
    if root.exists():
        return root

    root_parts = root.parts
    if "orig_512" in root_parts:
        suffix = root_parts[root_parts.index("orig_512") + 1 :]
        fallback_root = Path("orig_512").joinpath(*suffix)
    else:
        fallback_root = Path("orig_512") / root.name

    return fallback_root if fallback_root.exists() else root


class MVTecLocoPromptDatasetBase(object):
    """Common CLIPSeg dataset contract for MVTec LOCO part segmentation.

    Subclasses only implement `_rgb_to_label` and optional class-specific config
    parsing.  The base handles split loading, image/mask caching, support-pool
    sampling, and CLIPSeg's text / visual / mixed prompt return formats.
    """

    default_dataset_config: str | None = None

    def __init__(
        self,
        split,
        image_size=352,
        mask="text_and_separate",
        with_visual=True,
        dataset_config=None,
        split_file=None,
        image_root=None,
        mask_root=None,
        include_empty=True,
        aug=None,
        seed=None,
    ):
        del aug  # Kept for compatibility with training.py dataset construction.
        del seed

        self.split = split
        self.image_size = int(image_size)
        self.mask = mask
        self.with_visual = bool(with_visual)
        self.include_empty = bool(include_empty)

        config_path = dataset_config or self.default_dataset_config
        if config_path is None:
            raise ValueError("dataset_config must be provided")

        self.dataset_config = load_mvtec_loco_config(config_path)
        self.split_file = Path(split_file) if split_file is not None else Path(self.dataset_config["split_file"])
        configured_image_root = image_root if image_root is not None else self.dataset_config["image_root"]
        self.image_root = resolve_image_root(configured_image_root)
        self.mask_root = Path(mask_root) if mask_root is not None else Path(self.dataset_config["mask_root"])

        self.background_color = tuple(self.dataset_config["background"]["color"])
        self.dataset_name = str(self.dataset_config.get("dataset_name", self.__class__.__name__))
        self.classes = self.dataset_config["classes"]
        self.prompts = [c["prompt"] for c in self.classes]
        self.class_names = [c["name"] for c in self.classes]
        self.class_count = len(self.classes)
        self._after_config_loaded()

        self.normalize = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        self.img_transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                self.normalize,
            ]
        )
        self.mask_resize = transforms.Resize((self.image_size, self.image_size), interpolation=InterpolationMode.NEAREST)

        self._label_cache: Dict[str, torch.Tensor] = {}
        self._image_cache: Dict[str, torch.Tensor] = {}
        self._presence_by_image: Dict[str, List[bool]] = {}

        self._load_split_manifest()
        self._build_presence_tables()
        self._build_samples()

    def _after_config_loaded(self) -> None:
        """Hook for subclasses to build class-specific lookup tables."""

    def _load_split_manifest(self) -> None:
        with self.split_file.open("r", encoding="utf-8") as f:
            manifest = json.load(f)

        if self.split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got: {self.split}")

        split_entries = manifest.get(self.split)
        if split_entries is None:
            raise KeyError(f"Split '{self.split}' not found in manifest: {self.split_file.as_posix()}")

        self.base_entries = list(split_entries)
        self.base_paths = [entry["path"] for entry in self.base_entries]
        if not self.base_paths:
            raise RuntimeError(f"No samples found for split '{self.split}' in {self.split_file.as_posix()}")

    def _read_mask_rgb(self, rel_path: str, resize: bool = False) -> np.ndarray:
        mask_path = self.mask_root / rel_path
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask not found: {mask_path.as_posix()}")

        mask_image = Image.open(mask_path).convert("RGB")
        if resize:
            mask_image = self.mask_resize(mask_image)
        return np.array(mask_image, dtype=np.uint8)

    def _rgb_to_label(self, rgb: np.ndarray) -> torch.Tensor:  # pragma: no cover - subclass contract
        raise NotImplementedError

    def _load_label(self, rel_path: str) -> torch.Tensor:
        cached = self._label_cache.get(rel_path)
        if cached is not None:
            return cached

        label = self._rgb_to_label(self._read_mask_rgb(rel_path, resize=True))
        self._label_cache[rel_path] = label
        return label

    def _load_image(self, rel_path: str) -> torch.Tensor:
        cached = self._image_cache.get(rel_path)
        if cached is not None:
            return cached

        img_path = self.image_root / rel_path
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found: {img_path.as_posix()}")

        image = Image.open(img_path).convert("RGB")
        image_tensor = self.img_transform(image)
        self._image_cache[rel_path] = image_tensor
        return image_tensor

    def _build_presence_tables(self) -> None:
        for rel_path in self.base_paths:
            label = self._load_label(rel_path)
            self._presence_by_image[rel_path] = [
                bool((label == (class_idx + 1)).any()) for class_idx in range(self.class_count)
            ]

        self.support_pool: Dict[int, List[str]] = {i: [] for i in range(self.class_count)}
        for rel_path, present_flags in self._presence_by_image.items():
            for class_idx, is_present in enumerate(present_flags):
                if is_present:
                    self.support_pool[class_idx].append(rel_path)

        for class_idx, pool in self.support_pool.items():
            if not pool:
                raise RuntimeError(f"No support images contain class '{self.class_names[class_idx]}'.")

    def _build_samples(self) -> None:
        self.samples: List[Tuple[str, int]] = []
        for rel_path in self.base_paths:
            present_flags = self._presence_by_image[rel_path]
            for class_idx in range(self.class_count):
                if self.include_empty or present_flags[class_idx]:
                    self.samples.append((rel_path, class_idx))

    def _sample_support_path(self, class_idx: int, query_path: str) -> Tuple[str, bool]:
        pool = self.support_pool[class_idx]
        if len(pool) == 1:
            return pool[0], True

        candidate = random.choice(pool)
        if candidate != query_path:
            return candidate, True

        for _ in range(10):
            candidate = random.choice(pool)
            if candidate != query_path:
                return candidate, True
        return candidate, True

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        rel_path, class_idx = self.samples[index]

        query_image = self._load_image(rel_path)
        query_label = self._load_label(rel_path)
        query_target = (query_label == (class_idx + 1)).float()
        prompt = self.prompts[class_idx]

        class_id = torch.tensor(class_idx, dtype=torch.long)
        empty_mask = torch.zeros(0)
        target = (query_target.unsqueeze(0), empty_mask, class_id)

        if self.mask == "text":
            return (query_image, prompt), target

        if not self.with_visual:
            raise ValueError("with_visual=False is incompatible with mask modes requiring support images.")

        support_rel_path, support_valid = self._sample_support_path(class_idx, rel_path)
        support_image = self._load_image(support_rel_path)
        support_label = self._load_label(support_rel_path)
        support_mask = (support_label == (class_idx + 1)).to(torch.uint8)

        if self.mask == "separate":
            return (query_image, support_image, support_mask), target

        if self.mask == "text_and_separate":
            valid_flag = torch.tensor(support_valid, dtype=torch.bool)
            return (query_image, prompt, support_image, support_mask, valid_flag), target

        if self.mask.startswith("text_and_"):
            mode = self.mask[9:]
            blended = blend_image_segmentation(
                support_image,
                support_mask.float(),
                mode=mode,
                image_size=self.image_size,
            )[0]
            if isinstance(blended, np.ndarray):
                blended = torch.from_numpy(blended)
            return (query_image, prompt, blended), target

        raise ValueError(f"Unsupported mask mode: {self.mask}")


class OneToOneColorMVTecLocoPromptDataset(MVTecLocoPromptDatasetBase):
    """Base for datasets where each configured RGB color maps to one class."""

    def _after_config_loaded(self) -> None:
        self.class_colors = [tuple(c["color"]) for c in self.classes]

    def _rgb_to_label(self, rgb: np.ndarray) -> torch.Tensor:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB mask, got shape {rgb.shape}")

        label = np.zeros(rgb.shape[:2], dtype=np.uint8)
        consumed = np.zeros(rgb.shape[:2], dtype=bool)

        bg_mask = np.all(rgb == self.background_color, axis=-1)
        consumed |= bg_mask

        for class_idx, color in enumerate(self.class_colors, start=1):
            class_mask = np.all(rgb == color, axis=-1)
            label[class_mask] = class_idx
            consumed |= class_mask

        if not consumed.all():
            unknown = np.unique(rgb[~consumed].reshape(-1, 3), axis=0)
            raise ValueError(f"Unknown mask colors: {unknown.tolist()}")

        return torch.from_numpy(label).long()
