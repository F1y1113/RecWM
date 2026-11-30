"""Forward, reverse and joint masking with region-normalized reconstruction loss."""

import math
from dataclasses import dataclass

from torch.nn import functional as F


@dataclass
class Masked:
    ids: list
    labels: list
    regions: list


def mask_transition(layout, mode, mask_id, rng, beta_min=0.3, *, rho=None, beta=None):
    if mode not in ("forward", "reverse", "joint"):
        raise ValueError(f"Unknown mode {mode}")
    rho = math.cos(math.pi * rng.random() / 2) if rho is None else rho
    beta = rng.uniform(beta_min, 1) if beta is None else beta
    if not (0 <= rho <= 1 and 0 <= beta_min <= beta <= 1):
        raise ValueError("Invalid masking ratio")
    ids = layout.input_ids.copy()
    labels, regions = [-100] * len(ids), [0] * len(ids)

    def mask(positions, ratio, region, supervise=True):
        for p in rng.sample(positions, math.ceil(len(positions) * ratio)):
            ids[p] = mask_id
            if supervise:
                labels[p], regions[p] = layout.input_ids[p], region

    for slot, positions in layout.reasoning.items():
        ratio = beta * rho
        if mode == "reverse":
            ratio = 1.0 if slot in ("next_step", "prediction") else rho
        mask(positions, ratio, 1)
    if mode == "reverse" or (mode == "joint" and rng.random() < rho):
        mask(layout.action, 1, 2)
    mask(
        layout.image,
        beta * rho if mode == "reverse" else rho,
        3,
        supervise=mode != "reverse",
    )
    return Masked(ids, labels, regions)


def region_loss(logits, labels, regions):
    """One transition per rank. Average CE within each supervised region."""
    selected = labels.ne(-100)
    if not selected.any():
        return logits[..., :1].sum() * 0
    ce = F.cross_entropy(logits[selected].float(), labels[selected], reduction="none")
    codes = regions[selected]
    loss = ce.new_zeros(())
    for region in (1, 2, 3):
        values = ce[codes == region]
        if values.numel():
            loss = loss + values.mean()
    return loss
