# CLIPSeg + MVTec LOCO Logical Anomaly Toolkit

This repository contains the original CLIPSeg implementation for **Image Segmentation Using Text and Image Prompts** plus local extensions for MVTec LOCO prompt-conditioned part segmentation and rule-based logical-anomaly inference.

The project is kept lean: source code, experiment/config files, and this README are versioned; datasets, checkpoints, logs, reports, and generated JSON/CSV/MD artifacts are local outputs and are ignored by Git.

<p align="center"><img src="overview.png" alt="CLIPSeg overview" height="200"></p>

## What is included

- Original CLIPSeg training, scoring, and notebooks.
- Prompt-conditioned MVTec LOCO dataset wrappers for `breakfast_box`, `juice_bottle`, `pushpins`, `screw_bag`, and `splicing_connectors`.
- Hybrid sparse-part segmentation loss (`BCE + focal BCE + soft Dice`).
- Logic-rule extraction from normal segmentation masks.
- GT-mask rule validation and RGB-image inference (`segment -> extract features -> evaluate rules`).
- Ablation and classic semantic-segmentation baseline utilities.

## Repository layout

```text
models/              CLIPSeg model definitions
datasets/            Original datasets plus MVTec LOCO prompt datasets
losses/              MVTec LOCO segmentation losses
mvtec_logic/         Rule building, feature extraction, and logic inference
configs/             MVTec LOCO dataset configs, splits, and logic rules
experiments/         Training/evaluation YAML configs
tools/               Data split, validation, inference, ablation, visualization CLIs
training.py          Training entry point
score.py             Evaluation entry point
README.md            Consolidated project documentation
```

Large local paths such as `orig_512/`, `MVTec_LOCO_AD_seg_all/`, `weights/`, `logs/`, `logs_logic/`, and `logs_visualization/` are intentionally not tracked.

## Environment

```bash
conda env create -f environment.yml
conda activate clipseg
```

The project uses PyTorch, torchvision, OpenAI CLIP, numpy, scipy, pillow, pyyaml, and OpenCV for the MVTec LOCO utilities. If OpenCV is missing in an existing environment:

```bash
pip install opencv-python pyyaml pillow matplotlib
```

## Original CLIPSeg quick start

Download the public CLIPSeg weights:

```bash
wget https://owncloud.gwdg.de/index.php/s/ioHbRzFx6th32hn/download -O weights.zip
unzip -d weights -j weights.zip
```

Use `Quickstart.ipynb` for interactive inference, or load the refined model in Python:

```python
import torch
from models.clipseg import CLIPDensePredT

model = CLIPDensePredT(version="ViT-B/16", reduce_dim=64, complex_trans_conv=True)
model.load_state_dict(torch.load("weights/rd64-uni-refined.pth", map_location="cpu"), strict=False)
model.eval()
```

Original training and scoring examples:

```bash
python training.py phrasecut.yaml 0
python score.py phrasecut.yaml 0 0
```

Experiment YAML files are resolved from `experiments/`.

## MVTec LOCO data layout

Expected local data layout:

```text
MVTec_LOCO_AD_512size/orig_512/<dataset>/...
MVTec_LOCO_AD_seg_all/<dataset>/...
```

For compact local runs, image roots under `orig_512/<dataset>/...` are also accepted by the dataset wrappers.

| Config folder | Data folder |
| --- | --- |
| `configs/mvtec_loco_breakfast` | `breakfast_box` |
| `configs/mvtec_loco_juice` | `juice_bottle` |
| `configs/mvtec_loco_pushpins` | `pushpins` |
| `configs/mvtec_loco_screw_bag` | `screw_bag` |
| `configs/mvtec_loco_splicing_connectors` | `splicing_connectors` |

## MVTec LOCO training workflow

### 1. Build train/val splits

Example for pushpins:

```bash
python tools/build_mvtec_loco_split.py   --image-root MVTec_LOCO_AD_512size/orig_512/pushpins   --mask-root MVTec_LOCO_AD_seg_all/pushpins   --dataset-name MVTec_LOCO_AD_512size/pushpins   --seed 3407   --val-ratio 0.2   --output configs/mvtec_loco_pushpins/split_seed3407_val20.json
```

The split builder includes `train/good`, `validation/good`, `test/good`, and `test/logical_anomalies`, and excludes `test/structural_anomalies`. Segmentation learns parts; anomaly classification is handled by the logic layer.

### 2. Train part segmentation

```bash
python training.py mvtec_loco_breakfast.yaml 0
python training.py mvtec_loco_juice.yaml 0
python training.py mvtec_loco_pushpins.yaml 0
python training.py mvtec_loco_screw_bag.yaml 0
python training.py mvtec_loco_splicing_connectors.yaml 0
```

Default MVTec LOCO configs use `CLIPDensePredTMasked`, `ViT-B/16`, `extract_layers=[3,7,9]`, `reduce_dim=64`, `complex_trans_conv=True`, `image_size=352`, `mask=text_and_separate`, mixed text/support-mask conditioning, and the hybrid sparse-part loss.

### 3. Evaluate segmentation

```bash
python score.py mvtec_loco_pushpins.yaml 0 0
```

For validation visualization:

```bash
python tools/visualize_mvtec_loco_val.py   --checkpoint-id mvtec-pushpins-rd64-maskedmix-352   --split val   --num-samples 80   --cond-mode mixed
```

## Logic-rule pipeline

The logic pipeline has two stages:

1. **GT-mask stage:** learn rules from normal masks and validate the rules on GT masks.
2. **RGB stage:** run CLIPSeg on RGB images, convert predictions to part features, then evaluate the learned rules.

Build rules from normal masks:

```bash
python tools/loco_logic_cli.py build-rules   --dataset-config configs/mvtec_loco_pushpins/dataset_config.yaml   --mask-root MVTec_LOCO_AD_seg_all/pushpins   --output configs/mvtec_loco_pushpins/logic_rules.json
```

Validate rules directly on GT masks:

```bash
python tools/validate_loco_logic_rules.py   --dataset-key pushpins   --rules configs/mvtec_loco_pushpins/logic_rules.json   --mask-root MVTec_LOCO_AD_seg_all/pushpins   --output logs_logic/pushpins_gt_validation.json
```

Run RGB segmentation + logic inference:

```bash
python tools/batch_loco_logic_infer.py   --dataset-config configs/mvtec_loco_pushpins/dataset_config.yaml   --rules configs/mvtec_loco_pushpins/logic_rules.json   --output logs_logic/pushpins_rgb_batch.json   --device cuda
```

The RGB inference path loads a trained checkpoint, predicts each configured part with text/support conditioning, creates a semantic label map by argmax plus thresholding, extracts geometric features, and evaluates the rule JSON. A sample is anomalous when a hard rule fails or the weighted logical-anomaly score crosses the configured threshold.

## Ablations and baselines

Generate CLIPSeg structural ablations:

```bash
python tools/generate_mvtec_loco_ablation.py
python tools/run_mvtec_loco_ablation.py --experiment mvtec_loco_ablation.yaml --device cuda
python tools/summarize_mvtec_loco_ablation.py
```

Classic semantic-segmentation baselines:

```bash
python tools/train_loco_fcn_baseline.py --dataset-key all --device cuda --skip-existing
python tools/train_loco_deeplabv3_baseline.py --dataset-key all --device cuda --skip-existing
```

Baseline outputs are written under `logs/` and summaries under `logs_logic/`; both are generated artifacts and should not be committed.

## Development and verification

Before committing code changes, run at least:

```bash
python -m py_compile   clipseg_conditioning.py training.py score.py general_utils.py metrics.py   models/clipseg.py models/vitseg.py   datasets/mvtec_loco_base.py datasets/mvtec_loco_breakfast.py   datasets/mvtec_loco_juice.py datasets/mvtec_loco_pushpins.py   datasets/mvtec_loco_screw_bag.py datasets/mvtec_loco_splicing_connectors.py   mvtec_logic/*.py tools/*.py
```

For logic changes, also run a GT validation command and a small RGB inference smoke test with `--max-samples` when available.

## Git hygiene

Do not commit datasets, model weights/checkpoints, training logs, generated reports, notebook checkpoints, `__pycache__`, or local thesis/paper drafts. Keep committed files focused on source code, reusable configs/rules/splits, environment/setup files, examples, and this README.

## License and citation

Source code is released under the MIT license, excluding model weights and external datasets.

If you use the original CLIPSeg code, cite:

```bibtex
@InProceedings{lueddecke22_cvpr,
    author    = {L"uddecke, Timo and Ecker, Alexander},
    title     = {Image Segmentation Using Text and Image Prompts},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2022},
    pages     = {7086-7096}
}
```
