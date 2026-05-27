#!/usr/bin/env python3
"""Shared utilities for classic MVTec LOCO semantic part-segmentation baselines."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import csv
import importlib
import json
import os


def _sanitize_thread_env() -> None:
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        value = os.environ.get(key)
        try:
            valid = value is not None and int(value) > 0
        except (TypeError, ValueError):
            valid = False
        if not valid:
            os.environ[key] = "1"


_sanitize_thread_env()

import random
import time
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Dataset

from metrics import FixedIntervalMetrics


DATASET_REGISTRY: Dict[str, Dict[str, str]] = {
    "breakfast_box": {
        "dataset": "datasets.mvtec_loco_breakfast.MVTecLocoBreakfastPromptDataset",
        "dataset_config": "configs/mvtec_loco_breakfast/dataset_config.yaml",
        "split_file": "configs/mvtec_loco_breakfast/split_seed3407_val20.json",
    },
    "juice_bottle": {
        "dataset": "datasets.mvtec_loco_juice.MVTecLocoJuicePromptDataset",
        "dataset_config": "configs/mvtec_loco_juice/dataset_config.yaml",
        "split_file": "configs/mvtec_loco_juice/split_seed3407_val20.json",
    },
    "pushpins": {
        "dataset": "datasets.mvtec_loco_pushpins.MVTecLocoPushpinsPromptDataset",
        "dataset_config": "configs/mvtec_loco_pushpins/dataset_config.yaml",
        "split_file": "configs/mvtec_loco_pushpins/split_seed3407_val20.json",
    },
    "screw_bag": {
        "dataset": "datasets.mvtec_loco_screw_bag.MVTecLocoScrewBagPromptDataset",
        "dataset_config": "configs/mvtec_loco_screw_bag/dataset_config.yaml",
        "split_file": "configs/mvtec_loco_screw_bag/split_seed3407_val20.json",
    },
    "splicing_connectors": {
        "dataset": "datasets.mvtec_loco_splicing_connectors.MVTecLocoSplicingConnectorsPromptDataset",
        "dataset_config": "configs/mvtec_loco_splicing_connectors/dataset_config.yaml",
        "split_file": "configs/mvtec_loco_splicing_connectors/split_seed3407_val20.json",
    },
}


SUMMARY_COLUMNS = [
    "dataset_key",
    "model",
    "checkpoint_dir",
    "best_iteration",
    "best_fgiou",
    "final_fgiou_best",
    "final_fgiou_0.5",
    "final_fgiou_best_t",
    "final_miou_best",
    "final_miou_0.5",
    "argmax_miou",
    "argmax_pixel_accuracy",
    "max_iterations",
    "image_size",
    "batch_size",
    "lr",
    "pretrained_backbone",
    "date",
]


class LocoSemanticPartDataset(Dataset):
    """Adapt prompt-conditioned MVTec LOCO datasets to multiclass masks.

    Existing dataset classes already implement category-specific color-mask parsing.
    This adapter reuses that implementation but returns one RGB image and one
    multiclass label map per sample, which is what classic semantic segmentation
    models such as FCN and DeepLabV3 expect.
    """

    def __init__(
        self,
        dataset_key: str,
        split: str,
        image_size: int = 352,
        dataset_config: str | None = None,
        split_file: str | None = None,
    ) -> None:
        if dataset_key not in DATASET_REGISTRY:
            raise KeyError(f"Unknown dataset_key={dataset_key!r}. Choices: {sorted(DATASET_REGISTRY)}")

        spec = DATASET_REGISTRY[dataset_key]
        dataset_cls = import_object(spec["dataset"])
        self.base = dataset_cls(
            split=split,
            image_size=image_size,
            mask="text",
            with_visual=False,
            include_empty=False,
            dataset_config=dataset_config or spec["dataset_config"],
            split_file=split_file or spec["split_file"],
        )
        self.dataset_key = dataset_key
        self.split = split
        self.image_size = image_size
        self.base_paths = list(self.base.base_paths)
        self.class_names = list(self.base.class_names)
        self.class_count = int(self.base.class_count)

    def __len__(self) -> int:
        return len(self.base_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        rel_path = self.base_paths[index]
        image = self.base._load_image(rel_path)
        label = self.base._load_label(rel_path).long()
        return image, label


def import_object(path: str):
    module_name, object_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, object_name)


def parse_common_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dataset-key",
        default="pushpins",
        choices=["all", *DATASET_REGISTRY.keys()],
        help="MVTec LOCO category to run; use 'all' for all five categories.",
    )
    parser.add_argument("--image-size", type=int, default=352)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=None,
        help=(
            "Override training iterations for every selected category. "
            "Default policy: pushpins=12000, all other MVTec LOCO categories=500."
        ),
    )
    parser.add_argument(
        "--default-iterations",
        type=int,
        default=500,
        help="Default iterations for categories other than pushpins when --max-iterations is not set.",
    )
    parser.add_argument(
        "--pushpins-iterations",
        type=int,
        default=12000,
        help="Iterations for pushpins when --max-iterations is not set.",
    )
    parser.add_argument("--val-interval", type=int, default=400)
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", default="logs/loco_part_baselines")
    parser.add_argument("--summary-csv", default="logs_logic/loco_part_baseline_summary.csv")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP on CUDA.")
    parser.add_argument(
        "--no-pretrained-backbone",
        action="store_true",
        help="Use a randomly initialized ResNet-50 backbone instead of ImageNet initialization.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing run directory for the selected dataset/model.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and evaluate an existing weights_best.pth/weights_final.pth checkpoint.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="When a run directory already exists, skip it instead of stopping.",
    )
    return parser.parse_args()


def dataset_keys_from_arg(dataset_key: str) -> List[str]:
    return list(DATASET_REGISTRY.keys()) if dataset_key == "all" else [dataset_key]


def iterations_for_dataset(args: argparse.Namespace, dataset_key: str) -> int:
    if args.max_iterations is not None:
        return int(args.max_iterations)
    if dataset_key == "pushpins":
        return int(args.pushpins_iterations)
    return int(args.default_iterations)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_thread_env() -> None:
    # Avoid libgomp failures caused by invalid inherited OMP_NUM_THREADS values.
    _sanitize_thread_env()


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def model_output(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    output = model(images)
    if isinstance(output, dict):
        return output["out"]
    return output


def update_binary_metrics(
    metrics_by_name: Dict[str, FixedIntervalMetrics],
    probs: torch.Tensor,
    labels: torch.Tensor,
    class_names: List[str],
) -> None:
    labels_cpu = labels.detach().cpu()
    probs_cpu = probs.detach().cpu()
    batch_size = labels_cpu.shape[0]

    for class_idx, class_name in enumerate(class_names):
        class_id = class_idx + 1
        pred = probs_cpu[:, class_id : class_id + 1]
        target = (labels_cpu == class_id).float().unsqueeze(1)
        class_ids = torch.full((batch_size,), class_idx, dtype=torch.long)
        gt_tuple = (target, torch.empty(0), class_ids)
        metrics_by_name["global"].add([pred], gt_tuple)
        metrics_by_name[class_name].add([pred], gt_tuple)


def compute_argmax_stats(
    pred_labels: Iterable[torch.Tensor],
    gt_labels: Iterable[torch.Tensor],
    num_classes_with_bg: int,
) -> Dict[str, float]:
    intersections = np.zeros(num_classes_with_bg, dtype=np.float64)
    unions = np.zeros(num_classes_with_bg, dtype=np.float64)
    correct = 0
    total = 0

    for pred, gt in zip(pred_labels, gt_labels):
        pred_np = pred.detach().cpu().numpy()
        gt_np = gt.detach().cpu().numpy()
        correct += int((pred_np == gt_np).sum())
        total += int(gt_np.size)
        for class_id in range(num_classes_with_bg):
            pred_mask = pred_np == class_id
            gt_mask = gt_np == class_id
            intersections[class_id] += np.logical_and(pred_mask, gt_mask).sum()
            unions[class_id] += np.logical_or(pred_mask, gt_mask).sum()

    valid_fg = unions[1:] > 0
    fg_ious = intersections[1:][valid_fg] / np.maximum(unions[1:][valid_fg], 1.0)
    return {
        "pixel_accuracy": float(correct / max(total, 1)),
        "foreground_miou": float(fg_ious.mean()) if len(fg_ious) else 0.0,
    }


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: List[str],
) -> Dict:
    model.eval()
    metric_names = ["global", *class_names]
    metrics_by_name = {name: FixedIntervalMetrics(sigmoid=False) for name in metric_names}
    pred_argmax_batches: List[torch.Tensor] = []
    gt_batches: List[torch.Tensor] = []
    losses: List[float] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model_output(model, images)
        loss = F.cross_entropy(logits, labels)
        probs = torch.softmax(logits, dim=1)
        update_binary_metrics(metrics_by_name, probs, labels, class_names)
        pred_argmax_batches.append(probs.argmax(dim=1).cpu())
        gt_batches.append(labels.cpu())
        losses.append(float(loss.detach().cpu()))

    global_scores = metrics_by_name["global"].scores()
    per_class = {class_name: metrics_by_name[class_name].scores() for class_name in class_names}
    argmax = compute_argmax_stats(
        pred_argmax_batches,
        gt_batches,
        num_classes_with_bg=len(class_names) + 1,
    )
    return {
        "loss": float(np.mean(losses)) if losses else None,
        "global": json_sanitize(global_scores),
        "per_class": json_sanitize(per_class),
        "argmax": json_sanitize(argmax),
    }


def json_sanitize(value):
    if isinstance(value, dict):
        return {k: json_sanitize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_sanitize(v) for v in value]
    if isinstance(value, tuple):
        return [json_sanitize(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def append_summary_csv(path: Path, row: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = [dict(r) for r in reader]

    key = (str(row["dataset_key"]), str(row["model"]))
    rows = [r for r in rows if (r.get("dataset_key"), r.get("model")) != key]
    rows.append({col: row.get(col, "") for col in SUMMARY_COLUMNS})

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_run_config(path: Path, payload: Dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    write_json(path / "config.json", payload)


def load_checkpoint_if_available(model: nn.Module, run_dir: Path, device: torch.device) -> Path:
    candidates = [run_dir / "weights_best.pth", run_dir / "weights_final.pth"]
    for checkpoint in candidates:
        if checkpoint.exists():
            model.load_state_dict(torch.load(checkpoint, map_location=device))
            return checkpoint
    raise FileNotFoundError(f"No checkpoint found in {run_dir}; expected weights_best.pth or weights_final.pth")


def run_baseline(
    args: argparse.Namespace,
    model_name: str,
    build_model: Callable[[int, bool], nn.Module],
) -> None:
    ensure_thread_env()
    seed_everything(args.seed)
    device = torch.device(args.device)
    use_amp = device.type == "cuda" and not args.no_amp
    pretrained_backbone = not args.no_pretrained_backbone

    for dataset_key in dataset_keys_from_arg(args.dataset_key):
        train_ds = LocoSemanticPartDataset(dataset_key, "train", image_size=args.image_size)
        val_ds = LocoSemanticPartDataset(dataset_key, "val", image_size=args.image_size)
        train_loader = make_loader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers)
        val_loader = make_loader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers)

        run_name = f"{model_name}-{dataset_key}-{args.image_size}"
        run_dir = Path(args.output_root) / run_name
        if run_dir.exists() and args.skip_existing and not (args.force or args.eval_only):
            print(f"[skip existing] {dataset_key} {model_name} dir={run_dir}", flush=True)
            continue
        if run_dir.exists() and not (args.force or args.eval_only):
            raise FileExistsError(
                f"Run directory exists: {run_dir}. Use --skip-existing, --force, or --eval-only."
            )
        run_dir.mkdir(parents=True, exist_ok=True)

        max_iterations = iterations_for_dataset(args, dataset_key)

        model = build_model(train_ds.class_count + 1, pretrained_backbone).to(device)
        run_config = {
            "dataset_key": dataset_key,
            "model": model_name,
            "class_names": train_ds.class_names,
            "num_classes_with_background": train_ds.class_count + 1,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "max_iterations": max_iterations,
            "iteration_policy": {
                "max_iterations_override": args.max_iterations,
                "default_iterations": args.default_iterations,
                "pushpins_iterations": args.pushpins_iterations,
            },
            "val_interval": args.val_interval,
            "seed": args.seed,
            "pretrained_backbone": pretrained_backbone,
            "train_size": len(train_ds),
            "val_size": len(val_ds),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_run_config(run_dir, run_config)

        if args.eval_only:
            checkpoint = load_checkpoint_if_available(model, run_dir, device)
            final_metrics = evaluate_model(model, val_loader, device, train_ds.class_names)
            write_json(run_dir / "metrics_val.json", {"checkpoint": str(checkpoint), **final_metrics})
            write_summary(args, run_dir, model_name, dataset_key, run_config, final_metrics, None, None)
            print(f"[eval] {dataset_key} {model_name} fgiou_best={final_metrics['global']['fgiou_best']:.4f}")
            continue

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        history_path = run_dir / "history.jsonl"
        best_fgiou = -1.0
        best_iteration = None
        train_iter = iter(train_loader)
        start = time.time()

        model.train()
        for iteration in range(1, max_iterations + 1):
            try:
                images, labels = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                images, labels = next(train_iter)

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model_output(model, images)
                loss = F.cross_entropy(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if iteration % args.log_interval == 0 or iteration == 1:
                record = {
                    "iteration": iteration,
                    "train_loss": float(loss.detach().cpu()),
                    "elapsed_sec": time.time() - start,
                }
                with history_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"[{dataset_key} {model_name}] iter={iteration} loss={record['train_loss']:.4f}", flush=True)

            if iteration % args.val_interval == 0 or iteration == max_iterations:
                metrics = evaluate_model(model, val_loader, device, train_ds.class_names)
                current_fgiou = float(metrics["global"]["fgiou_best"])
                write_json(run_dir / "metrics_val_latest.json", {"iteration": iteration, **metrics})
                print(
                    f"[{dataset_key} {model_name}] val iter={iteration} "
                    f"fgiou_best={current_fgiou:.4f} fgiou_0.5={metrics['global']['fgiou_0.5']:.4f}",
                    flush=True,
                )
                if current_fgiou > best_fgiou:
                    best_fgiou = current_fgiou
                    best_iteration = iteration
                    torch.save(model.state_dict(), run_dir / "weights_best.pth")
                    write_json(run_dir / "metrics_val_best.json", {"iteration": iteration, **metrics})
                model.train()

        torch.save(model.state_dict(), run_dir / "weights_final.pth")
        final_metrics = evaluate_model(model, val_loader, device, train_ds.class_names)
        write_json(run_dir / "metrics_val.json", {"iteration": max_iterations, **final_metrics})
        write_summary(args, run_dir, model_name, dataset_key, run_config, final_metrics, best_iteration, best_fgiou)
        print(
            f"[done] {dataset_key} {model_name} "
            f"best_fgiou={best_fgiou:.4f} final_fgiou={final_metrics['global']['fgiou_best']:.4f} "
            f"dir={run_dir}",
            flush=True,
        )


def write_summary(
    args: argparse.Namespace,
    run_dir: Path,
    model_name: str,
    dataset_key: str,
    run_config: Dict,
    final_metrics: Dict,
    best_iteration: int | None,
    best_fgiou: float | None,
) -> None:
    global_scores = final_metrics["global"]
    argmax_scores = final_metrics["argmax"]
    row = {
        "dataset_key": dataset_key,
        "model": model_name,
        "checkpoint_dir": str(run_dir),
        "best_iteration": best_iteration,
        "best_fgiou": best_fgiou,
        "final_fgiou_best": global_scores.get("fgiou_best"),
        "final_fgiou_0.5": global_scores.get("fgiou_0.5"),
        "final_fgiou_best_t": global_scores.get("fgiou_best_t"),
        "final_miou_best": global_scores.get("miou_best"),
        "final_miou_0.5": global_scores.get("miou_0.5"),
        "argmax_miou": argmax_scores.get("foreground_miou"),
        "argmax_pixel_accuracy": argmax_scores.get("pixel_accuracy"),
        "max_iterations": run_config["max_iterations"],
        "image_size": run_config["image_size"],
        "batch_size": run_config["batch_size"],
        "lr": run_config["lr"],
        "pretrained_backbone": run_config["pretrained_backbone"],
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_summary_csv(Path(args.summary_csv), json_sanitize(row))
