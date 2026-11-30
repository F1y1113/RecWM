"""Reciprocal decoding (RecD) with the action check and imagine check."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from scripts.prompt_builder import GOAL, allowed_actions, parse_motion

__all__ = ["DecodeConfig", "DecodeResult", "decode"]

# These native Lumina controls are registered as non-special added tokens.
_UNMARKED_CONTROLS = {
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<uncondition>",
    "<IMAGE>",
    "</IMAGE>",
    "<answer>",
    "</answer>",
}


@dataclass(frozen=True)
class DecodeConfig:
    steps: int = 128
    warmup_ratio: float = 0.25
    tau_c: float = 0.4
    tau_a: float = 0.5
    tau_o: float = 0.3
    action_check: bool = True
    imagine_check: bool = True

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        for name in ("warmup_ratio", "tau_c", "tau_a", "tau_o"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")
        for name in ("action_check", "imagine_check"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be a boolean")

    @property
    def check_rounds(self):
        return tuple(sorted({self.steps // 2, 3 * self.steps // 4} - {0}))


@dataclass
class DecodeResult:
    ids: list[int]
    events: list[dict]
    action_status: str

    @property
    def terminal(self):
        return self.action_status == "terminal"


def _action_description(slot, vocab, tokenizer, navigation):
    body = list(slot)
    while body and body[-1] == vocab.pad:
        body.pop()
    if not body:
        return "", "empty"
    text = tokenizer.decode(body, skip_special_tokens=False)
    goal_id = vocab.action_ids.get(GOAL)
    if goal_id in body or GOAL in text:
        atomic = (
            body == [goal_id]
            and text == GOAL
            and list(tokenizer.encode(GOAL, add_special_tokens=False)) == body
        )
        return text, "terminal" if atomic else "invalid_terminal"
    if not text.strip():
        return text, "empty"
    if vocab.pad in body:
        return text, "invalid_padding"
    if navigation:
        try:
            parse_motion(text.strip())
        except ValueError:
            return text, "invalid_motion"
        return text, "motion"
    return text, "discrete"


def _vocabularies(vocab, tokenizer, task, device):
    first, end = vocab.image_start, vocab.image_start + vocab.image_count
    if not 0 < vocab.text_end <= first or vocab.image_count <= 0:
        raise ValueError("expected disjoint text and VQ vocabulary ranges")
    special = [vocab.mask, vocab.pad, *vocab.action_ids.values()]
    if len(set(special)) != len(special) or any(
        i < 0 or first <= i < end for i in special
    ):
        raise ValueError(
            "mask, content PAD and actions must be distinct and outside VQ"
        )
    legal = {vocab.action_ids[name] for name in allowed_actions(task)}
    if not legal:
        raise ValueError(f"empty action vocabulary for {task}")
    controls = set(special).union(getattr(tokenizer, "all_special_ids", ()))
    controls.update(
        getattr(vocab, name)
        for name in (
            "newline",
            "image_begin",
            "image_end",
            "answer_begin",
            "answer_end",
        )
        if hasattr(vocab, name)
    )
    controls.update(
        token_id
        for token_id, entry in getattr(tokenizer, "added_tokens_decoder", {}).items()
        if token_id < vocab.text_end
        and (entry.special or entry.content in _UNMARKED_CONTROLS)
    )
    action_text_ids = (set(range(vocab.text_end)) - controls) | {vocab.pad}
    action_ids = action_text_ids | legal if task == "navigation" else legal
    text_ids = set(range(vocab.text_end)) - set(vocab.action_ids.values())
    text = torch.tensor(sorted(text_ids), dtype=torch.long, device=device)
    action = torch.tensor(sorted(action_ids), dtype=torch.long, device=device)
    image = torch.arange(first, end, dtype=torch.long, device=device)
    return text, action, image, max(end, max(special) + 1)


def _regions(layout, navigation, device):
    names = ("scene", "progress", "next_step", "prediction")
    if set(layout.reasoning) != set(names):
        raise ValueError(
            "layout must declare scene, progress, next_step and prediction"
        )
    reasoning = [p for name in names for p in layout.reasoning[name]]
    action, image = list(layout.action), list(layout.image)
    if not action or (not navigation and len(action) != 1):
        raise ValueError(
            "expected a nonempty navigation action or one gaming action token"
        )
    editable = reasoning + action + image
    prefix = getattr(layout, "prefix_length", 0)
    if len(set(editable)) != len(editable) or any(
        not prefix <= p < len(layout.input_ids) for p in editable
    ):
        raise ValueError(
            "editable positions must be disjoint, in bounds and outside the prefix"
        )
    reverse = (
        action
        + list(layout.reasoning["next_step"])
        + list(layout.reasoning["prediction"])
    )
    return tuple(
        torch.tensor(v, device=device, dtype=torch.long)
        for v in (reasoning, action, image, reverse)
    )


def _token_scores(logits, positions, domain, original=None, *, dtype=torch.float32):
    """Score tokens within a region in blocks."""
    values, scores = [], []
    for offset in range(0, len(positions), 64):
        rows = positions[offset : offset + 64]
        local = logits[0, rows[:, None], domain].softmax(-1, dtype=dtype)
        if original is None:
            score, index = local.max(-1)
            token = domain[index]
        else:
            token = original[offset : offset + len(rows)]
            index = torch.searchsorted(domain, token)
            score = local.gather(1, index[:, None]).squeeze(1)
        values.append(token)
        scores.append(score)
    scores = torch.cat(scores)
    if torch.isnan(scores).any().item():
        raise ValueError(
            "predict returned an undefined probability distribution in an editable region"
        )
    return torch.cat(values), scores


def _text_transfers(total, steps):
    remaining = total
    transfers = []
    for d in range(1, steps + 1):
        target = int(total * (1 - d / steps))
        transfers.append(max(0, remaining - target))
        remaining = target
    return transfers


def _image_remaining(total, unknown, d, steps, first, device):
    """Cosine masking over the image decoding rounds."""
    if d < first:
        return unknown
    if d == steps:
        return 0
    ratio = torch.tensor(
        (d - first + 1) / (steps - first + 1), dtype=torch.float32, device=device
    )
    remaining = int((total * torch.cos(ratio * math.pi / 2)).floor().item())
    return max(1, min(unknown - 1, remaining))


def _image_proposal(x, conditional, positions, keep, vocab, guide_image):
    visual = (
        conditional if guide_image is None else guide_image(x, conditional, positions)
    )
    if (
        not isinstance(visual, torch.Tensor)
        or visual.shape != conditional.shape
        or visual.device != x.device
        or not visual.is_floating_point()
    ):
        raise ValueError(
            "guide_image must return floating VQ logits [N, image_count] on the input device"
        )
    confidence, codes = visual.softmax(-1).max(-1)
    if torch.isnan(confidence).any().item():
        raise ValueError("undefined VQ probability distribution in an image proposal")
    unknown = x[0, positions] == vocab.mask
    confidence = torch.where(unknown, confidence, torch.finfo(confidence.dtype).max)
    order = (confidence + 1e-10).log().argsort()
    reveal = unknown.clone()
    reveal[order[:keep]] = False
    return positions[reveal], codes[reveal] + vocab.image_start


@torch.inference_mode()
def decode(
    predict,
    layout,
    *,
    vocab,
    task,
    tokenizer,
    config: DecodeConfig,
    device,
    guide_image=None,
):
    """Generate reasoning, action and image tokens for one step.

    `predict` maps token IDs [1, L] to logits [1, L, V]. An optional
    `guide_image(ids, vq_logits, positions)` returns guided logits of the same
    shape [N, image_count] for the image positions.
    """
    navigation = task == "navigation"
    reasoning, action, image, reverse = _regions(layout, navigation, device)
    text_vocab, action_vocab, image_vocab, width = _vocabularies(
        vocab, tokenizer, task, device
    )
    x = torch.tensor(layout.input_ids, dtype=torch.long, device=device).unsqueeze(0)
    x[0, torch.cat((reasoning, action, image))] = vocab.mask

    def forward(context):
        raw = predict(context)
        if (
            not isinstance(raw, torch.Tensor)
            or raw.ndim != 3
            or raw.shape[:2] != x.shape
            or raw.shape[2] < width
            or not raw.is_floating_point()
            or raw.device != x.device
        ):
            raise ValueError(
                "predict must return floating logits [1, L, V] on the input device"
            )
        return raw

    steps = config.steps
    first_image_round = max(1, min(steps, math.floor(config.warmup_ratio * steps)))
    checkpoints = config.check_rounds
    action_deadline = first_image_round
    deadline_reason = "warmup_deadline"
    if config.warmup_ratio == 0:
        action_deadline = checkpoints[0] if checkpoints else steps
        deadline_reason = "first_check_deadline" if checkpoints else "final_round"
    events = []
    action_status = None
    pending = False
    text_positions = torch.cat((reasoning, action))
    text_transfers = _text_transfers(len(text_positions), steps)

    for d in range(1, steps + 1):
        logits = forward(x)
        committed_this_round = False
        if action_status is None:
            candidate, probabilities = _token_scores(logits, action, action_vocab)
            content = probabilities[candidate != vocab.pad]
            confidence = content.log().mean().exp().item() if len(content) else None
            ready = confidence is not None and confidence >= config.tau_c
            if ready or pending or d >= action_deadline:
                x[0, action] = candidate
                committed_this_round = True
                ids = candidate.tolist()
                text, action_status = _action_description(
                    ids, vocab, tokenizer, navigation
                )
                reason = (
                    "regeneration"
                    if pending
                    else ("confidence" if ready else deadline_reason)
                )
                events.append(
                    dict(
                        event="action_commit",
                        round=d,
                        reason=reason,
                        confidence=confidence,
                        threshold=config.tau_c,
                        action_ids=ids,
                        scored_tokens=len(content),
                        action_text=text,
                        action_status=action_status,
                    )
                )
                pending = False

        unknown_text = reasoning[x[0, reasoning] == vocab.mask]
        text_count = min(len(unknown_text), text_transfers[d - 1])
        if text_count:
            tokens, scores = _token_scores(
                logits, unknown_text, text_vocab, dtype=torch.float64
            )
            selected = scores.topk(text_count).indices
            text_rows, text_values = unknown_text[selected], tokens[selected]

        unknown_image = image[x[0, image] == vocab.mask]
        keep = _image_remaining(
            len(image), len(unknown_image), d, steps, first_image_round, x.device
        )
        image_count = max(0, len(unknown_image) - keep)
        image_forward_after_commit = committed_this_round and image_count > 0
        if image_forward_after_commit:
            del logits
            logits = forward(x)
        if image_count:
            first = vocab.image_start
            conditional = logits[0, image, first : first + vocab.image_count]
        # Free the full logits tensor before the guidance forward.
        del logits
        if text_count:
            x[0, text_rows] = text_values
        if image_count:
            image_rows, image_values = _image_proposal(
                x,
                conditional,
                image,
                keep,
                vocab,
                guide_image,
            )
            del conditional
        if image_count:
            x[0, image_rows] = image_values
        reasoning_left = int((x[0, reasoning] == vocab.mask).sum().item())
        image_left = len(unknown_image) - image_count
        events.append(
            dict(
                event="normal",
                round=d,
                action_committed=action_status is not None,
                image_forward_after_commit=image_forward_after_commit,
                reasoning_visible=len(reasoning) - reasoning_left,
                image_visible=len(image) - image_left,
            )
        )

        if d not in checkpoints:
            continue
        if config.action_check:
            current = x[0, action]
            content = (current != vocab.pad) & (current != vocab.mask)
            positions = action[content]
            score = None
            remasked = []
            if len(positions):
                probe = x.clone()
                probe[0, reverse] = vocab.mask
                _, probabilities = _token_scores(
                    forward(probe), positions, action_vocab, current[content]
                )
                score = probabilities.log().mean().exp().item()
            if action_status is None:
                decision = "uncommitted"
            elif score is None or score < config.tau_a:
                decision = "remasked"
                remasked = reverse[x[0, reverse] != vocab.mask].tolist()
                x[0, reverse] = vocab.mask
                action_status, pending = None, True
                if remasked and d < steps:
                    remaining = int((x[0, text_positions] == vocab.mask).sum().item())
                    text_transfers[d:] = _text_transfers(remaining, steps - d)
            else:
                decision = "retained"
            events.append(
                dict(
                    event="action_check",
                    round=d,
                    decision=decision,
                    score=score,
                    threshold=config.tau_a,
                    action_ids=current.tolist(),
                    scored_tokens=len(positions),
                    model_called=bool(len(positions)),
                    probe_positions=reverse.tolist() if len(positions) else [],
                    remasked_positions=remasked,
                    image_visible=len(image) - image_left,
                )
            )

        if config.imagine_check:
            known = image[x[0, image] != vocab.mask]
            scores, remasked = [], []
            if len(known):
                probe = x.clone()
                probe[0, image] = vocab.mask
                _, probabilities = _token_scores(
                    forward(probe), known, image_vocab, x[0, known]
                )
                rejected = known[probabilities < config.tau_o]
                x[0, rejected] = vocab.mask
                scores, remasked = probabilities.tolist(), rejected.tolist()
            events.append(
                dict(
                    event="imagine_check",
                    round=d,
                    model_called=bool(len(known)),
                    action_committed=action_status is not None,
                    threshold=config.tau_o,
                    checked_positions=known.tolist(),
                    scores=scores,
                    remasked_positions=remasked,
                )
            )

    return DecodeResult(x[0].tolist(), events, action_status)
