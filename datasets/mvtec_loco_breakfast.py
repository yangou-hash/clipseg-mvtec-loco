"""MVTec LOCO breakfast_box prompt-conditioned dataset."""

from datasets.mvtec_loco_base import OneToOneColorMVTecLocoPromptDataset


class MVTecLocoBreakfastPromptDataset(OneToOneColorMVTecLocoPromptDataset):
    """CLIPSeg dataset for breakfast_box part prompts."""

    default_dataset_config = "configs/mvtec_loco_breakfast/dataset_config.yaml"
