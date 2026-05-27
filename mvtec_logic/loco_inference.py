"""CLIPSeg inference plus logic-rule evaluation for MVTec LOCO classes."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np
import torch
from PIL import Image

from general_utils import build_model_from_config, filter_args, get_attribute
from mvtec_logic.common import load_json, resolve_repo_path, to_serializable
from mvtec_logic.loco_rule_builder import evaluate_loco_logic_rules, summarize_rule_results
from mvtec_logic.loco_utils import (
    dataset_key_from_config_path,
    extract_dataset_part_features,
    get_parts_by_name,
)


def _load_image_tensor(image_path: str | Path, image_size: int) -> torch.Tensor:
    from torchvision import transforms
    from torchvision.transforms import InterpolationMode

    image = Image.open(resolve_repo_path(image_path)).convert("RGB")
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    return transform(image)


def _load_image_rgb(image_path: str | Path) -> np.ndarray:
    return np.array(Image.open(resolve_repo_path(image_path)).convert("RGB"), dtype=np.uint8)


def _load_model_from_checkpoint(checkpoint_id: str, weights_file: str = "weights.pth", device: str = "cuda"):
    import json

    config_path = resolve_repo_path(Path("logs") / checkpoint_id / "config.json")
    with config_path.open("r", encoding="utf-8") as f:
        train_cfg = json.load(f)

    weights_path = resolve_repo_path(Path("logs") / checkpoint_id / weights_file)
    state = torch.load(weights_path, map_location="cpu")
    model = build_model_from_config(
        train_cfg,
        state_dict=state,
        strict=False,
        checkpoint_label=f"{checkpoint_id}/{weights_file}",
    )
    model.to(device)
    model.eval()
    return model, train_cfg


def _build_support_dataset(train_cfg: Mapping[str, object]):
    dataset_cls = get_attribute(str(train_cfg["dataset"]))
    _, dataset_args, _ = filter_args(train_cfg, inspect.signature(dataset_cls).parameters)
    dataset_args = {**dataset_args, "split": "train", "aug": None}

    def _fallback_image_root(path_like: str | Path) -> str | None:
        image_root = Path(str(path_like))
        root_parts = image_root.parts
        fallback_root = None
        if "orig_512" in root_parts:
            suffix = root_parts[root_parts.index("orig_512") + 1 :]
            fallback_root = Path("orig_512").joinpath(*suffix)
        if fallback_root is None:
            fallback_root = Path("orig_512") / image_root.name
        return str(fallback_root) if fallback_root.exists() else None

    image_root = Path(str(dataset_args.get("image_root", "")))
    if not image_root.exists():
        fallback_root = _fallback_image_root(image_root)
        if fallback_root is not None:
            dataset_args["image_root"] = fallback_root

    dataset = dataset_cls(**dataset_args)
    current_image_root = Path(str(getattr(dataset, "image_root", "")))
    if not current_image_root.exists():
        fallback_root = _fallback_image_root(current_image_root)
        if fallback_root is not None:
            dataset.image_root = Path(fallback_root)
    return dataset


def _fixed_support_lookup(dataset) -> Dict[str, Dict]:
    support_lookup: Dict[str, Dict] = {}
    for class_idx, class_name in enumerate(dataset.class_names):
        support_rel_path = sorted(dataset.support_pool[class_idx])[0]
        support_image = dataset._load_image(support_rel_path)
        support_label = dataset._load_label(support_rel_path)
        support_mask = (support_label == (class_idx + 1)).to(torch.uint8)
        support_lookup[class_name] = {
            "class_idx": class_idx,
            "prompt": dataset.prompts[class_idx],
            "support_rel_path": support_rel_path,
            "support_image": support_image,
            "support_mask": support_mask,
        }
    return support_lookup


def _infer_conditional(model, prompt: str, support_image: torch.Tensor, support_mask: torch.Tensor, text_weight: float, device: str):
    with torch.no_grad():
        support_image_b = support_image.unsqueeze(0).to(device)
        support_mask_b = support_mask.unsqueeze(0).float().to(device)
        visual_cond, _, _ = model.visual_forward_masked(support_image_b, support_mask_b)
        text_cond = model.compute_conditional([prompt])
        return text_weight * text_cond + (1.0 - text_weight) * visual_cond


def _semantic_from_probs(
    probs_by_name: Mapping[str, np.ndarray],
    threshold: float,
    class_id_by_name: Mapping[str, int],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    names = list(probs_by_name.keys())
    prob_stack = np.stack([probs_by_name[name] for name in names], axis=0)
    best_indices = np.argmax(prob_stack, axis=0)
    best_values = np.max(prob_stack, axis=0)
    semantic = np.zeros(best_indices.shape, dtype=np.uint8)

    binary_masks: Dict[str, np.ndarray] = {}
    for idx, name in enumerate(names):
        binary = prob_stack[idx] >= threshold
        binary_masks[name] = binary.astype(np.uint8)
        semantic[(best_indices == idx) & (best_values >= threshold)] = class_id_by_name[name]
    return semantic, binary_masks


def infer_loco_logical_anomaly(
    image_path: str | Path,
    checkpoint_id: str,
    rules_path: str | Path,
    dataset_config_path: str | Path,
    support_strategy: str = "fixed",
    text_weight: float = 0.5,
    threshold: float = 0.5,
    weights_file: str = "weights.pth",
    device: str = "cuda",
) -> Dict:
    if support_strategy != "fixed":
        raise ValueError(f"Unsupported support_strategy: {support_strategy}")
    if not 0.0 <= text_weight <= 1.0:
        raise ValueError(f"text_weight must be in [0, 1], got {text_weight}")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")

    rules = load_json(rules_path)
    parts_by_name = get_parts_by_name(dataset_config_path)
    dataset_key = dataset_key_from_config_path(dataset_config_path)

    model, train_cfg = _load_model_from_checkpoint(checkpoint_id=checkpoint_id, weights_file=weights_file, device=device)
    image_tensor = _load_image_tensor(image_path, int(train_cfg["image_size"]))
    image_rgb = _load_image_rgb(image_path)
    support_dataset = _build_support_dataset(train_cfg)
    supports = _fixed_support_lookup(support_dataset)

    query = image_tensor.unsqueeze(0).to(device)
    probs_by_name: Dict[str, np.ndarray] = {}
    support_meta: Dict[str, Dict] = {}
    for part_name, part in parts_by_name.items():
        support_info = supports[part_name]
        cond = _infer_conditional(
            model=model,
            prompt=part.prompt,
            support_image=support_info["support_image"],
            support_mask=support_info["support_mask"],
            text_weight=text_weight,
            device=device,
        )
        with torch.no_grad():
            pred, _, _, _ = model(query, cond, return_features=True)
            prob = torch.sigmoid(pred)[0, 0].detach().cpu().numpy()
        probs_by_name[part_name] = prob
        support_meta[part_name] = {
            "prompt": part.prompt,
            "support_rel_path": support_info["support_rel_path"],
            "class_id": int(part.class_id),
            "text_weight": float(text_weight),
        }

    class_id_by_name = {name: int(part.class_id) for name, part in parts_by_name.items()}
    semantic_label, binary_masks = _semantic_from_probs(probs_by_name, threshold, class_id_by_name)
    masks_by_name = {name: semantic_label == class_id for name, class_id in class_id_by_name.items()}
    part_features = extract_dataset_part_features(dataset_key=dataset_key, masks_by_name=masks_by_name)
    rule_results = evaluate_loco_logic_rules(part_features, rules, image_rgb=image_rgb, masks_by_name=masks_by_name)
    summary = summarize_rule_results(rule_results, rules)

    result = {
        "image_path": str(resolve_repo_path(image_path)),
        "checkpoint_id": checkpoint_id,
        "weights_file": weights_file,
        "device": device,
        "threshold": float(threshold),
        "support_strategy": support_strategy,
        "text_weight": float(text_weight),
        "dataset_key": dataset_key,
        "parts": {},
        "rule_results": to_serializable(rule_results),
        "summary": to_serializable(summary),
        "semantic_segmentation": {
            "class_id_map": class_id_by_name,
            "label_map": semantic_label.tolist(),
        },
    }

    for part_name, features in part_features.items():
        result["parts"][part_name] = {
            **to_serializable(features),
            "prompt": parts_by_name[part_name].prompt,
            "class_id": int(parts_by_name[part_name].class_id),
            "support": support_meta.get(part_name),
            "probability_map": probs_by_name[part_name].tolist(),
            "binary_mask": binary_masks.get(part_name, np.zeros_like(semantic_label)).tolist(),
        }

    return result
