#!/usr/bin/env python3
"""Visual validation for MVTec LOCO CLIPSeg experiments."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from general_utils import build_model_from_config, filter_args, get_attribute


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint-id",
        required=True,
        help="Checkpoint folder name under logs/, e.g. mvtec-breakfast-rd64-maskedmix-352",
    )
    parser.add_argument(
        "--weights-file",
        default="weights.pth",
        help="Weights filename inside logs/<checkpoint-id>/",
    )
    parser.add_argument(
        "--output-dir",
        default="logs_visualization/mvtec_loco",
        help="Directory to store rendered images and metrics summary.",
    )
    parser.add_argument(
        "--split",
        default="val",
        choices=["train", "val"],
        help="Dataset split to visualize.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=60,
        help="Maximum number of samples to render.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Start index within selected split.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for binary prediction view and IoU.",
    )
    parser.add_argument(
        "--cond-mode",
        default="mixed",
        choices=["text", "visual", "mixed"],
        help="Conditioning mode for inference.",
    )
    parser.add_argument(
        "--text-weight",
        type=float,
        default=0.5,
        help="Used only when cond-mode=mixed. cond=text_weight*text + (1-text_weight)*visual.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda or cpu",
    )
    return parser.parse_args()


def _safe_name(text: str) -> str:
    text = text.strip().lower().replace(" ", "_")
    text = re.sub(r"[^a-z0-9_]+", "", text)
    return text or "class"


def denorm_img(img: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=img.dtype, device=img.device)[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], dtype=img.dtype, device=img.device)[:, None, None]
    out = (img * std) + mean
    out = torch.clamp(out, 0.0, 1.0)
    return out.permute(1, 2, 0).cpu().numpy()


def overlay_mask(
    base: np.ndarray, mask: np.ndarray, color: Tuple[int, int, int], alpha: float = 0.45
) -> np.ndarray:
    out = base.copy()
    color_f = np.array(color, dtype=np.float32) / 255.0
    mask_3 = mask[..., None].astype(np.float32)
    out = out * (1.0 - alpha * mask_3) + color_f[None, None, :] * (alpha * mask_3)
    return np.clip(out, 0.0, 1.0)


def binary_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    inter = float(np.logical_and(pred_mask, gt_mask).sum())
    union = float(np.logical_or(pred_mask, gt_mask).sum())
    if union <= 0:
        return 1.0
    return inter / union


def load_model_and_dataset(checkpoint_id: str, weights_file: str, split: str, device: str):
    config_path = Path("logs") / checkpoint_id / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path.as_posix()}")

    with config_path.open("r", encoding="utf-8") as f:
        train_cfg: Dict = json.load(f)

    weights_path = Path("logs") / checkpoint_id / weights_file
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path.as_posix()}")
    state = torch.load(weights_path, map_location="cpu")
    model = build_model_from_config(
        train_cfg,
        state_dict=state,
        strict=False,
        checkpoint_label=f"{checkpoint_id}/{weights_file}",
    )
    model.to(device)
    model.eval()

    dataset_cls = get_attribute(train_cfg["dataset"])
    _, dataset_args, _ = filter_args(train_cfg, inspect.signature(dataset_cls).parameters)
    dataset_args = {**dataset_args, "split": split, "aug": None}
    dataset = dataset_cls(**dataset_args)

    return model, dataset


def infer_condition(model, data_x, cond_mode: str, text_weight: float, device: str):
    prompt = data_x[1]
    if cond_mode == "text":
        return prompt

    if len(data_x) < 4:
        raise ValueError(
            f"cond-mode={cond_mode} requires support image+mask from dataset, but got data_x length={len(data_x)}"
        )

    support_img = data_x[2].unsqueeze(0).to(device)
    support_mask = data_x[3].unsqueeze(0).float().to(device)

    with torch.no_grad():
        visual_cond, _, _ = model.visual_forward_masked(support_img, support_mask)

        if cond_mode == "visual":
            return visual_cond

        text_cond = model.compute_conditional([prompt])
        return text_weight * text_cond + (1.0 - text_weight) * visual_cond


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.text_weight <= 1.0:
        raise ValueError(f"text-weight must be in [0,1], got {args.text_weight}")

    device = torch.device(args.device)
    model, dataset = load_model_and_dataset(
        checkpoint_id=args.checkpoint_id,
        weights_file=args.weights_file,
        split=args.split,
        device=str(device),
    )

    out_dir = Path(args.output_dir) / args.checkpoint_id / f"{args.split}_{args.cond_mode}"
    out_dir.mkdir(parents=True, exist_ok=True)

    end_index = min(len(dataset), args.start_index + args.num_samples)
    if args.start_index >= end_index:
        raise ValueError(
            f"Invalid sample range: start-index={args.start_index}, dataset size={len(dataset)}"
        )

    ious = []
    records = []
    for i in range(args.start_index, end_index):
        data_x, data_y = dataset[i]

        query = data_x[0].unsqueeze(0).to(device)
        prompt = data_x[1]
        class_id = int(data_y[2].item()) if torch.is_tensor(data_y[2]) else int(data_y[2])
        class_name = (
            dataset.class_names[class_id]
            if hasattr(dataset, "class_names")
            else f"class_{class_id}"
        )

        cond = infer_condition(
            model=model,
            data_x=data_x,
            cond_mode=args.cond_mode,
            text_weight=args.text_weight,
            device=str(device),
        )

        with torch.no_grad():
            pred, _, _, _ = model(query, cond, return_features=True)
            prob = torch.sigmoid(pred)[0, 0].detach().cpu().numpy()

        gt = data_y[0][0].detach().cpu().numpy().astype(bool)
        pred_bin = prob >= args.threshold
        iou = binary_iou(pred_bin, gt)
        ious.append(iou)

        img_np = denorm_img(data_x[0])
        gt_overlay = overlay_mask(img_np, gt, color=(255, 0, 0), alpha=0.45)
        pred_overlay = overlay_mask(img_np, pred_bin, color=(0, 255, 0), alpha=0.45)

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(img_np)
        axes[0].set_title("Image")
        axes[1].imshow(gt_overlay)
        axes[1].set_title("GT Overlay")
        im = axes[2].imshow(prob, cmap="magma", vmin=0.0, vmax=1.0)
        axes[2].set_title("Pred Prob")
        axes[3].imshow(pred_overlay)
        axes[3].set_title(f"Pred@{args.threshold:.2f} IoU={iou:.3f}")

        for ax in axes:
            ax.axis("off")

        cbar = fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
        cbar.ax.set_ylabel("prob", rotation=270, labelpad=15)
        fig.suptitle(
            f"idx={i} | class={class_name} | prompt='{prompt}' | cond={args.cond_mode}",
            fontsize=11,
        )
        fig.tight_layout()

        stem = f"{i:05d}_{_safe_name(class_name)}"
        fig_path = out_dir / f"{stem}.png"
        fig.savefig(fig_path, dpi=150)
        plt.close(fig)

        records.append(
            {
                "index": i,
                "class_id": class_id,
                "class_name": class_name,
                "prompt": prompt,
                "iou": iou,
                "figure": fig_path.as_posix(),
            }
        )

    summary = {
        "checkpoint_id": args.checkpoint_id,
        "weights_file": args.weights_file,
        "split": args.split,
        "cond_mode": args.cond_mode,
        "text_weight": args.text_weight,
        "threshold": args.threshold,
        "num_samples": len(records),
        "mean_iou": float(np.mean(ious)) if ious else math.nan,
        "records": records,
    }
    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(records)} visualizations to: {out_dir.as_posix()}")
    print(f"Mean IoU@{args.threshold:.2f}: {summary['mean_iou']:.4f}")
    print(f"Summary: {summary_path.as_posix()}")


if __name__ == "__main__":
    main()
