#!/usr/bin/env python3
"""Build a reproducible train/val split for MVTec LOCO datasets.

Included image subsets:
  - train/good
  - validation/good
  - test/good
  - test/logical_anomalies

Excluded image subset:
  - test/structural_anomalies
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple


INCLUDED_DIRS: Tuple[str, ...] = (
    "train/good",
    "validation/good",
    "test/good",
    "test/logical_anomalies",
)
EXCLUDED_DIRS: Tuple[str, ...] = ("test/structural_anomalies",)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("MVTec_LOCO_AD_512size/orig_512/breakfast_box"),
        help="Path to dataset RGB images.",
    )
    parser.add_argument(
        "--mask-root",
        type=Path,
        default=Path("MVTec_LOCO_AD_seg_all/breakfast_box"),
        help="Path to dataset segmentation masks.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation split ratio in (0, 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=3407,
        help="Random seed used for shuffling.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("configs/mvtec_loco_breakfast/split_seed3407_val20.json"),
        help="Output manifest path.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset id written in manifest. Default: inferred from image-root folder name.",
    )
    return parser.parse_args()


def collect_samples(image_root: Path, mask_root: Path) -> List[Dict[str, str]]:
    samples: List[Dict[str, str]] = []
    missing_masks: List[str] = []

    for rel_dir in INCLUDED_DIRS:
        source = "good" if rel_dir.endswith("good") else "logical_anomalies"
        full_dir = image_root / rel_dir
        if not full_dir.is_dir():
            raise FileNotFoundError(f"Image folder does not exist: {full_dir}")

        for img_path in sorted(full_dir.glob("*.png")):
            rel_path = f"{rel_dir}/{img_path.name}"
            if not (mask_root / rel_path).is_file():
                missing_masks.append(rel_path)
                continue
            samples.append({"path": rel_path, "source": source})

    if missing_masks:
        preview = ", ".join(missing_masks[:5])
        raise FileNotFoundError(
            f"Missing {len(missing_masks)} mask files. Examples: {preview}"
        )

    return samples


def split_samples(
    samples: List[Dict[str, str]], val_ratio: float, seed: int
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)

    n_val = max(1, int(round(len(shuffled) * val_ratio)))
    val_samples = shuffled[:n_val]
    train_samples = shuffled[n_val:]
    return train_samples, val_samples


def count_sources(samples: List[Dict[str, str]]) -> Dict[str, int]:
    counter = Counter(sample["source"] for sample in samples)
    return dict(counter)


def main() -> None:
    args = parse_args()
    image_root = args.image_root
    mask_root = args.mask_root
    output = args.output

    samples = collect_samples(image_root=image_root, mask_root=mask_root)
    train_samples, val_samples = split_samples(
        samples=samples, val_ratio=args.val_ratio, seed=args.seed
    )

    dataset_name = (
        args.dataset_name
        if args.dataset_name is not None
        else f"MVTec_LOCO_AD_512size/{image_root.name}"
    )

    payload = {
        "dataset": dataset_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "image_root": image_root.as_posix(),
        "mask_root": mask_root.as_posix(),
        "included_dirs": list(INCLUDED_DIRS),
        "excluded_dirs": list(EXCLUDED_DIRS),
        "num_total": len(samples),
        "num_train": len(train_samples),
        "num_val": len(val_samples),
        "source_count_total": count_sources(samples),
        "source_count_train": count_sources(train_samples),
        "source_count_val": count_sources(val_samples),
        "train": train_samples,
        "val": val_samples,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Wrote split manifest: {output}")
    print(f"Total: {len(samples)} | Train: {len(train_samples)} | Val: {len(val_samples)}")
    print(f"Total sources: {payload['source_count_total']}")
    print(f"Train sources: {payload['source_count_train']}")
    print(f"Val sources: {payload['source_count_val']}")


if __name__ == "__main__":
    main()
