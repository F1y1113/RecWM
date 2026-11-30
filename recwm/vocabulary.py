"""Bind named actions to unused text slots without moving the VQ codebook."""

import json
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

ACTION_NAMES = (
    "go_up",
    "go_down",
    "go_left",
    "go_right",
    "goal_reached",
    "turn_left",
    "turn_right",
    "forward",
    "pickup_0",
    "pickup_1",
    "pickup_2",
    "drop_0",
    "drop_1",
    "drop_2",
    "drop_in",
    "toggle",
    "open",
)
ACTION_TOKENS = tuple(f"<|{name}|>" for name in ACTION_NAMES)
FIRST_RESERVED = 116


@dataclass(frozen=True)
class Vocabulary:
    mask: int
    pad: int
    image_start: int
    image_count: int
    newline: int
    image_begin: int
    image_end: int
    answer_begin: int
    answer_end: int
    action_ids: dict

    @property
    def text_end(self):
        return self.image_start


def native_tokenizer(directory, image_count):
    source = Path(directory) / "tokenizer.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    entries = {item["content"]: item for item in data["added_tokens"]}
    if image_count <= 0:
        raise ValueError("The VQ vocabulary must contain at least one code.")

    def bind(previous, token):
        if (previous in entries) == (token in entries):
            raise ValueError(
                f"Expected exactly one of {previous} and {token} in {source.name}"
            )
        item = entries.get(token) or entries[previous]
        item.update(content=token, special=True, normalized=False)
        return item["id"]

    spellings = {
        token: bind(f"<|reserved_token_{index}|>", token)
        for index, token in enumerate(ACTION_TOKENS, FIRST_RESERVED)
    }

    backend = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, additional_special_tokens=list(ACTION_TOKENS)
    )

    def atomic_id(token):
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.convert_ids_to_tokens(ids[0]) != token:
            raise ValueError(f"Expected a registered token for {token}")
        return ids[0]

    start = atomic_id("<IMAGE0>")
    for i in range(image_count):
        if backend.token_to_id(f"<IMAGE{i}>") != start + i:
            raise ValueError("VQ tokens do not form the expected contiguous range")
    controls = [
        atomic_id(s)
        for s in (
            "<|mdm_mask|>",
            "<padding>",
            "<|reserved_token_0|>",
            "<IMAGE>",
            "</IMAGE>",
            "<answer>",
            "</answer>",
        )
    ]
    ids = list(spellings.values()) + controls
    if len(set(ids)) != len(ids) or any(x >= start for x in ids):
        raise ValueError(
            "A control or action overlaps another token or the image codebook"
        )
    if any(atomic_id(t) != i for t, i in spellings.items()):
        raise ValueError("Token spelling changed its embedding row")
    return tokenizer, Vocabulary(
        controls[0], controls[1], start, image_count, *controls[2:], spellings
    )
