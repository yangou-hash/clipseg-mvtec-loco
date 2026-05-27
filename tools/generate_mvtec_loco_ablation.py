#!/usr/bin/env python3
"""Generate CLIPSeg network-structure ablation experiments for MVTec LOCO."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Dict, List

import yaml


DEFAULT_STUDY_CONFIG = Path("configs/mvtec_loco_seg_ablation.yaml")
DEFAULT_OUTPUT_EXPERIMENT = Path("experiments/mvtec_loco_ablation.yaml")
DEFAULT_OUTPUT_PLAN = Path("logs_logic/mvtec_loco_ablation_plan.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-config", default=str(DEFAULT_STUDY_CONFIG))
    parser.add_argument("--output-experiment", default=str(DEFAULT_OUTPUT_EXPERIMENT))
    parser.add_argument("--output-plan", default=str(DEFAULT_OUTPUT_PLAN))
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Subset of classes to expand. Default uses study.default_classes. Use 'all' for all classes.",
    )
    return parser.parse_args()


def deep_update(base: Dict, updates: Dict) -> Dict:
    merged = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def resolve_classes(study: Dict, class_names: List[str] | None) -> List[str]:
    if not class_names:
        return list(study["study"]["default_classes"])
    if len(class_names) == 1 and class_names[0] == "all":
        return list(study["study"]["all_classes"])
    return class_names


def build_test_configurations(study: Dict) -> List[Dict]:
    test_cfgs = []
    for cond in study["test_conditions"]:
        cfg = copy.deepcopy(cond)
        suffix = cfg.pop("suffix")
        cfg["name"] = f"val_{suffix}"
        test_cfgs.append(cfg)
    return test_cfgs


def build_columns() -> List[str]:
    columns = ["name", "class_key", "ablation_id", "ablation_group"]
    for suffix in ("text", "visual", "mixed"):
        columns.extend(
            [
                f"val_{suffix}_fgiou_best",
                f"val_{suffix}_miou_best",
                f"val_{suffix}_fgiou_0.5",
            ]
        )
    columns.extend(["duration", "date"])
    return columns


def build_experiment_yaml(study: Dict, selected_classes: List[str]) -> Dict:
    experiment = {
        "configuration": copy.deepcopy(study["base_configuration"]),
        "test_configuration_common": copy.deepcopy(study["test_configuration_common"]),
        "test_configuration": build_test_configurations(study),
        "columns": build_columns(),
        "individual_configurations": [],
    }

    for class_key in selected_classes:
        class_cfg = study["classes"][class_key]
        for ablation in study["ablations"]:
            entry = {
                "name": f"ablate-{class_cfg['experiment_stem']}-{ablation['id']}",
                "class_key": class_key,
                "experiment_stem": class_cfg["experiment_stem"],
                "dataset": class_cfg["dataset"],
                "dataset_config": class_cfg["dataset_config"],
                "split_file": class_cfg["split_file"],
                "ablation_id": ablation["id"],
                "ablation_group": ablation["group"],
                "ablation_title": ablation["title"],
                "ablation_hypothesis": ablation["hypothesis"],
                **class_cfg.get("extra_config", {}),
                **ablation.get("overrides", {}),
            }
            experiment["individual_configurations"].append(entry)

    return experiment


def build_plan_markdown(study: Dict, selected_classes: List[str], experiment_path: Path, plan_path: Path) -> str:
    lines = [
        "# MVTec LOCO CLIPSeg Network Ablation Plan",
        "",
        f"Study config: `{DEFAULT_STUDY_CONFIG}`",
        f"Generated experiment YAML: `{experiment_path}`",
        "",
        "## Scope",
        "",
        "- Focus only on CLIPSeg core structural motivations from the paper.",
        "- Exclude data-pipeline and loss-function ablations.",
        "- Keep three conditioning evaluations for every trained model: text, visual, mixed.",
        "",
        "## Selected Classes",
        "",
    ]
    for class_key in selected_classes:
        lines.append(f"- `{class_key}`")

    lines.extend(["", "## Ablations", ""])
    for ablation in study["ablations"]:
        lines.append(f"### `{ablation['id']}`")
        lines.append(f"- Group: `{ablation['group']}`")
        lines.append(f"- Title: {ablation['title']}")
        lines.append(f"- Hypothesis: {ablation['hypothesis']}")
        lines.append(f"- Overrides: `{ablation.get('overrides', {})}`")
        lines.append("")

    lines.extend(["## Training Commands", ""])
    lines.append("Run the following template for every generated experiment id:")
    lines.append("")
    lines.append("```bash")
    lines.append(f"python training.py {experiment_path.name} <experiment_id>")
    lines.append("python score.py {0} <experiment_id> 0".format(experiment_path.name))
    lines.append("python score.py {0} <experiment_id> 1".format(experiment_path.name))
    lines.append("python score.py {0} <experiment_id> 2".format(experiment_path.name))
    lines.append("```")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- `test_configuration[0]`: text-only evaluation.")
    lines.append("- `test_configuration[1]`: visual-only evaluation.")
    lines.append("- `test_configuration[2]`: mixed text/visual evaluation with `eval_text_weight=0.5`.")
    lines.append("- `text_only_train`, `visual_only_train`, `mixed_fixed_05` are the only non-purely-structural additions because you explicitly requested the conditioning ablation.")
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    study_path = Path(args.study_config)
    output_experiment = Path(args.output_experiment)
    output_plan = Path(args.output_plan)

    study = yaml.safe_load(study_path.read_text(encoding="utf-8"))
    selected_classes = resolve_classes(study, args.classes)
    experiment = build_experiment_yaml(study, selected_classes)

    output_experiment.parent.mkdir(parents=True, exist_ok=True)
    output_experiment.write_text(yaml.safe_dump(experiment, sort_keys=False), encoding="utf-8")

    plan_text = build_plan_markdown(study, selected_classes, output_experiment, output_plan)
    output_plan.parent.mkdir(parents=True, exist_ok=True)
    output_plan.write_text(plan_text, encoding="utf-8")

    print(f"Wrote experiment YAML: {output_experiment}")
    print(f"Wrote plan markdown: {output_plan}")
    print(f"Generated {len(experiment['individual_configurations'])} experiment entries.")


if __name__ == "__main__":
    main()
