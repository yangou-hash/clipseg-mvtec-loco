"""Logic-anomaly tooling for prompt-segmented MVTec LOCO datasets."""

__all__ = [
    "build_loco_logic_rules_from_config",
    "infer_loco_logical_anomaly",
]


def build_loco_logic_rules_from_config(*args, **kwargs):
    from mvtec_logic.loco_rule_builder import build_loco_logic_rules_from_config as _impl

    return _impl(*args, **kwargs)


def infer_loco_logical_anomaly(*args, **kwargs):
    from mvtec_logic.loco_inference import infer_loco_logical_anomaly as _impl

    return _impl(*args, **kwargs)
