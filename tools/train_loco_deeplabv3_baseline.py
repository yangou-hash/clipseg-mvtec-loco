#!/usr/bin/env python3
"""Train/evaluate a classic DeepLabV3-ResNet50 baseline for MVTec LOCO part segmentation."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os

for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _value = os.environ.get(_key)
    try:
        _valid = _value is not None and int(_value) > 0
    except (TypeError, ValueError):
        _valid = False
    if not _valid:
        os.environ[_key] = "1"

from torchvision.models import ResNet50_Weights
from torchvision.models.segmentation import deeplabv3_resnet50

from loco_semantic_baseline_common import parse_common_args, run_baseline


def build_deeplabv3_resnet50(num_classes: int, pretrained_backbone: bool):
    weights_backbone = ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    return deeplabv3_resnet50(weights=None, weights_backbone=weights_backbone, num_classes=num_classes)


def main() -> None:
    args = parse_common_args(__doc__ or "DeepLabV3-ResNet50 MVTec LOCO baseline")
    run_baseline(args, "deeplabv3_resnet50", build_deeplabv3_resnet50)


if __name__ == "__main__":
    main()
