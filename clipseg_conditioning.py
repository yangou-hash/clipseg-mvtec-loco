"""Shared conditioning helpers for CLIPSeg training and evaluation."""

from __future__ import annotations

from typing import Sequence

import torch


def compute_text_condition(model, prompt_words, prompt_mode: str = "sampled") -> torch.Tensor:
    if prompt_mode == "raw":
        prompts = prompt_words
    elif prompt_mode == "sampled":
        prompts = model.sample_prompts(prompt_words)
    elif prompt_mode == "fixed":
        prompts = model.sample_prompts(prompt_words, prompt_list=("a photo of a {}.",))
    else:
        raise ValueError(f"Unsupported prompt_mode: {prompt_mode}")

    return model.compute_conditional(prompts)


def compute_visual_condition(model, support_image: torch.Tensor, support_mask: torch.Tensor | None = None) -> torch.Tensor:
    device = next(model.parameters()).device
    support_image = support_image.to(device=device)

    if model.__class__.__name__ == "CLIPDensePredTMasked":
        if support_mask is None:
            raise ValueError("support_mask is required for CLIPDensePredTMasked visual conditioning.")
        support_mask = support_mask.to(device=device)
        cond, _, _ = model.visual_forward_masked(support_image, support_mask)
        return cond

    cond, _, _ = model.visual_forward(support_image)
    return cond


def _expand_text_weights(value: float | torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
    if value is None:
        value = 0.5
    if isinstance(value, torch.Tensor):
        weights = value.to(device=device, dtype=torch.float32)
        if weights.ndim == 1:
            weights = weights[:, None]
        return weights
    return torch.full((batch_size, 1), float(value), device=device, dtype=torch.float32)


def build_training_conditional(model, data_x: Sequence, config) -> torch.Tensor:
    mask = str(config.mask)

    if mask == "text":
        return compute_text_condition(model, data_x[1], prompt_mode="sampled")

    if mask == "separate":
        return compute_visual_condition(model, data_x[1], data_x[2])

    if mask.startswith("text_and"):
        text_cond = compute_text_condition(model, data_x[1], prompt_mode="sampled")
        visual_cond = compute_visual_condition(model, data_x[2], data_x[3])

        if bool(config.mix):
            max_txt = config.mix_text_max if config.mix_text_max is not None else 1.0
            batch_size = text_cond.shape[0]
            text_weights = torch.distributions.Uniform(config.mix_text_min, max_txt).sample((batch_size,))[:, None]
            text_weights = text_weights.to(text_cond.device)
        else:
            text_weight = getattr(config, "text_weight", 0.5)
            if text_weight is None:
                text_weight = 0.5
            text_weights = _expand_text_weights(text_weight, text_cond.shape[0], text_cond.device)

        return text_cond * text_weights + visual_cond * (1.0 - text_weights)

    raise ValueError(f"Unsupported training mask mode: {mask}")


def build_eval_conditional(
    model,
    data_x: Sequence,
    config,
    *,
    prompt_mode: str = "raw",
) -> torch.Tensor:
    mask = str(config.mask)

    if mask == "text":
        return compute_text_condition(model, data_x[1], prompt_mode=prompt_mode)

    if mask == "separate":
        return compute_visual_condition(model, data_x[1], data_x[2])

    if mask.startswith("text_and"):
        conditioning = getattr(config, "eval_conditioning", None) or "mixed"

        if conditioning == "text":
            return compute_text_condition(model, data_x[1], prompt_mode=prompt_mode)

        if conditioning == "visual":
            return compute_visual_condition(model, data_x[2], data_x[3])

        if conditioning == "mixed":
            text_cond = compute_text_condition(model, data_x[1], prompt_mode=prompt_mode)
            visual_cond = compute_visual_condition(model, data_x[2], data_x[3])
            text_weight = getattr(config, "eval_text_weight", getattr(config, "text_weight", 0.5))
            if text_weight is None:
                text_weight = 0.5
            text_weights = _expand_text_weights(text_weight, text_cond.shape[0], text_cond.device)
            return text_cond * text_weights + visual_cond * (1.0 - text_weights)

        raise ValueError(f"Unsupported eval_conditioning: {conditioning}")

    raise ValueError(f"Unsupported evaluation mask mode: {mask}")
