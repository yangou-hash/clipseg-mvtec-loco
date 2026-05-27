"""MVTec LOCO screw_bag prompt-conditioned dataset."""

from datasets.mvtec_loco_base import OneToOneColorMVTecLocoPromptDataset


class MVTecLocoScrewBagPromptDataset(OneToOneColorMVTecLocoPromptDataset):
    """CLIPSeg dataset for screw_bag part prompts."""

    default_dataset_config = "configs/mvtec_loco_screw_bag/dataset_config.yaml"
