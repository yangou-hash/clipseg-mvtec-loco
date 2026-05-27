#!/usr/bin/env python3
"""Build or run logical-anomaly inference for MVTec LOCO classes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mvtec_logic import build_loco_logic_rules_from_config, infer_loco_logical_anomaly


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build-rules", help="Build LOCO logic rules from normal masks.")
    build_parser.add_argument("--dataset-config", required=True, help="Dataset config YAML.")
    build_parser.add_argument("--output", required=True, help="Rule JSON output path.")
    build_parser.add_argument("--mask-root", action="append", default=None, help="Optional mask root. Repeat to add multiple roots.")

    infer_parser = subparsers.add_parser("infer", help="Run CLIPSeg logical-anomaly inference.")
    infer_parser.add_argument("--image", required=True, help="Input RGB image path.")
    infer_parser.add_argument("--checkpoint-id", required=True, help="Checkpoint folder under logs/.")
    infer_parser.add_argument("--rules", required=True, help="Rule JSON path.")
    infer_parser.add_argument("--dataset-config", required=True, help="Dataset config YAML.")
    infer_parser.add_argument("--weights-file", default="weights.pth", help="Weights file inside checkpoint dir.")
    infer_parser.add_argument("--device", default="cuda", help="Target device, e.g. cuda or cpu.")
    infer_parser.add_argument("--text-weight", type=float, default=0.5, help="Text vs support-image mixing weight.")
    infer_parser.add_argument("--threshold", type=float, default=0.5, help="Probability threshold.")
    infer_parser.add_argument("--output", default=None, help="Optional output JSON path.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build-rules":
        rules = build_loco_logic_rules_from_config(
            dataset_config_path=args.dataset_config,
            output_path=args.output,
            mask_roots=args.mask_root,
        )
        print(json.dumps(rules, indent=2, ensure_ascii=False))
        return

    result = infer_loco_logical_anomaly(
        image_path=args.image,
        checkpoint_id=args.checkpoint_id,
        rules_path=args.rules,
        dataset_config_path=args.dataset_config,
        weights_file=args.weights_file,
        device=args.device,
        text_weight=args.text_weight,
        threshold=args.threshold,
    )
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
