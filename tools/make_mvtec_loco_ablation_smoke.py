#!/usr/bin/env python3
"""Create a tiny smoke-test experiment file from the main MVTec LOCO ablation study."""

from __future__ import annotations

from pathlib import Path
import yaml


SRC = Path("experiments/mvtec_loco_ablation.yaml")
DST = Path("experiments/mvtec_loco_ablation_smoke.yaml")


def main() -> None:
    exp = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    exp["configuration"]["max_iterations"] = 2
    exp["configuration"]["val_interval"] = None
    exp["configuration"]["checkpoint_iterations"] = None
    exp["test_configuration_common"]["max_iterations"] = 2
    exp["individual_configurations"] = exp["individual_configurations"][:3]
    for entry in exp["individual_configurations"]:
        entry["name"] = f"{entry['name']}-smoke"
    DST.write_text(yaml.safe_dump(exp, sort_keys=False), encoding="utf-8")
    print(f"Wrote smoke experiment file: {DST}")


if __name__ == "__main__":
    main()
