#!/usr/bin/env python3
"""Batch CLIPSeg + logic inference for MVTec LOCO split manifests."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import sys
from typing import Dict, List, Mapping, Tuple

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from general_utils import build_model_from_config, filter_args, get_attribute
from mvtec_logic.common import load_json, resolve_repo_path, to_serializable
from mvtec_logic.loco_inference import (
    _build_support_dataset,
    _fixed_support_lookup,
    _infer_conditional,
    _load_image_tensor,
    _semantic_from_probs,
)
from mvtec_logic.loco_rule_builder import evaluate_loco_logic_rules, summarize_rule_results
from mvtec_logic.loco_utils import dataset_key_from_config_path, extract_dataset_part_features, get_parts_by_name


CHECKPOINTS = {
    "breakfast_box": "mvtec-breakfast-rd64-maskedmix-352",
    "juice_bottle": "mvtec-juice-rd64-maskedmix-352",
    "pushpins": "mvtec-pushpins-rd64-maskedmix-352",
    "screw_bag": "mvtec-screw-bag-rd64-maskedmix-352",
    "splicing_connectors": "mvtec-splicing-connectors-rd64-maskedmix-352",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--rules", required=True)
    parser.add_argument("--checkpoint-id", default=None)
    parser.add_argument("--split-manifest", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--text-weight", type=float, default=0.5)
    parser.add_argument("--weights-file", default="weights.pth")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--detailed-output-dir",
        default=None,
        help="Optional directory for per-image detailed inference JSON files.",
    )
    return parser.parse_args()


def _load_model_from_checkpoint(checkpoint_id: str, weights_file: str, device: str):
    config_path = resolve_repo_path(Path("logs") / checkpoint_id / "config.json")
    train_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    state = torch.load(resolve_repo_path(Path("logs") / checkpoint_id / weights_file), map_location="cpu")
    model = build_model_from_config(
        train_cfg,
        state_dict=state,
        strict=False,
        checkpoint_label=f"{checkpoint_id}/{weights_file}",
    )
    model.to(device)
    model.eval()
    return model, train_cfg


def _load_rgb(image_path: str | Path) -> np.ndarray:
    return np.array(Image.open(resolve_repo_path(image_path)).convert("RGB"), dtype=np.uint8)


def _image_root_from_config(dataset_config_path: str | Path, dataset_key: str) -> Path:
    import yaml

    config = yaml.safe_load(resolve_repo_path(dataset_config_path).read_text(encoding="utf-8"))
    image_root = resolve_repo_path(config["image_root"])
    if image_root.exists():
        return image_root
    fallback = resolve_repo_path(Path("orig_512") / dataset_key)
    if fallback.exists():
        return fallback
    return image_root


def _prepare_conditionals(model, train_cfg: Mapping[str, object], parts_by_name: Mapping[str, object], text_weight: float, device: str):
    support_dataset = _build_support_dataset(train_cfg)
    supports = _fixed_support_lookup(support_dataset)
    conds = {}
    support_meta = {}
    for part_name, part in parts_by_name.items():
        support_info = supports[part_name]
        conds[part_name] = _infer_conditional(
            model=model,
            prompt=part.prompt,
            support_image=support_info["support_image"],
            support_mask=support_info["support_mask"],
            text_weight=text_weight,
            device=device,
        )
        support_meta[part_name] = {
            "prompt": part.prompt,
            "support_rel_path": support_info["support_rel_path"],
            "class_id": int(part.class_id),
        }
    return conds, support_meta


def _infer_one(
    image_path: Path,
    model,
    train_cfg: Mapping[str, object],
    conds: Mapping[str, torch.Tensor],
    rules: Mapping[str, object],
    dataset_key: str,
    parts_by_name: Mapping[str, object],
    threshold: float,
    device: str,
    *,
    image_rel_path: Path | None = None,
    checkpoint_id: str | None = None,
    rules_path: str | Path | None = None,
    dataset_config_path: str | Path | None = None,
    text_weight: float | None = None,
    include_detail: bool = False,
) -> Tuple[Dict, Dict | None]:
    image_tensor = _load_image_tensor(image_path, int(train_cfg["image_size"]))
    query = image_tensor.unsqueeze(0).to(device)
    probs_by_name: Dict[str, np.ndarray] = {}
    for part_name, cond in conds.items():
        with torch.no_grad():
            pred, _, _, _ = model(query, cond, return_features=True)
            probs_by_name[part_name] = torch.sigmoid(pred)[0, 0].detach().cpu().numpy()

    class_id_by_name = {name: int(part.class_id) for name, part in parts_by_name.items()}
    semantic_label, _ = _semantic_from_probs(probs_by_name, threshold, class_id_by_name)
    masks_by_name = {name: semantic_label == class_id for name, class_id in class_id_by_name.items()}
    part_features = extract_dataset_part_features(dataset_key=dataset_key, masks_by_name=masks_by_name)
    image_rgb = _load_rgb(image_path)
    rule_results = evaluate_loco_logic_rules(part_features, rules, image_rgb=image_rgb, masks_by_name=masks_by_name)
    summary = summarize_rule_results(rule_results, rules)
    record = {
        "image_path": str(image_path),
        "summary": to_serializable(summary),
        "failed_rules": list(summary["failed_rules"]),
    }
    if not include_detail:
        return record, None

    detail = {
        "image_path": str(image_path),
        "image_rel_path": str(image_rel_path) if image_rel_path is not None else None,
        "checkpoint_id": checkpoint_id,
        "weights_file": str(train_cfg.get("weights_file", "weights.pth")),
        "threshold": float(threshold),
        "text_weight": float(text_weight) if text_weight is not None else None,
        "dataset_key": dataset_key,
        "dataset_config": str(resolve_repo_path(dataset_config_path)) if dataset_config_path is not None else None,
        "rules_path": str(resolve_repo_path(rules_path)) if rules_path is not None else None,
        "parts": {
            part_name: {
                **to_serializable(features),
                "prompt": parts_by_name[part_name].prompt,
                "class_id": int(parts_by_name[part_name].class_id),
            }
            for part_name, features in part_features.items()
        },
        "rule_results": to_serializable(rule_results),
        "summary": to_serializable(summary),
        "semantic_segmentation": {
            "class_id_map": class_id_by_name,
            "label_map": semantic_label.tolist(),
        },
    }
    return record, detail


def _summarize_records(records: List[Dict]) -> Dict:
    anomaly_count = sum(1 for record in records if record["summary"]["is_logical_anomaly"])
    return {
        "num_samples": len(records),
        "num_predicted_anomalies": anomaly_count,
        "anomaly_rate": float(anomaly_count / len(records)) if records else 0.0,
        "records": records,
    }


def main() -> None:
    args = parse_args()
    dataset_key = dataset_key_from_config_path(args.dataset_config)
    checkpoint_id = args.checkpoint_id or CHECKPOINTS[dataset_key]
    rules = load_json(args.rules)
    parts_by_name = get_parts_by_name(args.dataset_config)
    image_root = _image_root_from_config(args.dataset_config, dataset_key)
    manifest_path = resolve_repo_path(
        args.split_manifest or Path(args.dataset_config).with_name("split_seed3407_val20.json")
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    model, train_cfg = _load_model_from_checkpoint(checkpoint_id, args.weights_file, args.device)
    conds, _ = _prepare_conditionals(model, train_cfg, parts_by_name, args.text_weight, args.device)

    payload = {
        "dataset_key": dataset_key,
        "checkpoint_id": checkpoint_id,
        "rules_path": str(resolve_repo_path(args.rules)),
        "dataset_config": str(resolve_repo_path(args.dataset_config)),
        "threshold": float(args.threshold),
        "text_weight": float(args.text_weight),
        "splits": {},
    }
    detailed_output_dir = resolve_repo_path(args.detailed_output_dir) if args.detailed_output_dir else None

    for split_name in ("train", "val"):
        entries = list(manifest.get(split_name, []))
        if args.max_samples is not None:
            entries = entries[: args.max_samples]
        by_source: Dict[str, List[Dict]] = {}
        for idx, entry in enumerate(entries, start=1):
            source = str(entry.get("source", "unknown"))
            rel_path = Path(entry["path"])
            image_path = image_root / rel_path
            record, detail = _infer_one(
                image_path=image_path,
                model=model,
                train_cfg=train_cfg,
                conds=conds,
                rules=rules,
                dataset_key=dataset_key,
                parts_by_name=parts_by_name,
                threshold=args.threshold,
                device=args.device,
                image_rel_path=rel_path,
                checkpoint_id=checkpoint_id,
                rules_path=args.rules,
                dataset_config_path=args.dataset_config,
                text_weight=args.text_weight,
                include_detail=detailed_output_dir is not None,
            )
            if detail is not None and detailed_output_dir is not None:
                detail["manifest_split"] = split_name
                detail["expected_source"] = source
                detail_path = detailed_output_dir / rel_path.with_suffix(".json")
                detail_path.parent.mkdir(parents=True, exist_ok=True)
                detail_path.write_text(
                    json.dumps(detail, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                record["detail_path"] = str(detail_path)
            by_source.setdefault(source, []).append(record)
            if idx % 25 == 0:
                print(f"{dataset_key} {split_name}: processed {idx}/{len(entries)}", flush=True)
        payload["splits"][split_name] = {
            source: _summarize_records(records)
            for source, records in by_source.items()
        }

    output_path = resolve_repo_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
