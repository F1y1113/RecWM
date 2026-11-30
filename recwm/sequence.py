"""Construct the conditioning prefix and the four reasoning / action / image spans."""

from dataclasses import dataclass

from scripts.prompt_builder import TASK_HEADER, allowed_actions, task_prompt

FIELDS = ("scene", "progress", "next_step", "prediction")
HEADERS = ("SCENE", "PROGRESS", "NEXT STEP", "PREDICTION")


@dataclass
class Layout:
    input_ids: list
    reasoning: dict
    action: list
    image: list
    prefix_length: int
    textless_prefix: tuple = ()
    imageless_prefix: tuple = ()


@dataclass(frozen=True)
class Grid:
    rows: int
    cols: int
    codes: tuple  # local VQ indices, row-major


def build_layout(
    task,
    instruction,
    context,
    tokenizer,
    vocab,
    config,
    *,
    source=None,
    reasoning=None,
    action=None,
    next_image=None,
):
    if not context:
        raise ValueError("At least the current observation is required")
    supervised = (reasoning is not None, action is not None, next_image is not None)
    if any(supervised) and not all(supervised):
        raise ValueError("Training requires reasoning, action and next image together")
    rows, cols = context[-1].rows, context[-1].cols
    ids = []

    def text(value):
        return tokenizer.encode(value, add_special_tokens=False)

    def image_block(grid):
        if grid is not None and (
            (grid.rows, grid.cols) != (rows, cols)
            or len(grid.codes) != rows * cols
            or any(not 0 <= c < vocab.image_count for c in grid.codes)
        ):
            raise ValueError("Image grid shape or VQ index is invalid")
        ids.append(vocab.image_begin)
        positions = []
        for row in range(rows):
            positions.extend(range(len(ids), len(ids) + cols))
            if grid is None:
                ids.extend([vocab.mask] * cols)
            else:
                ids.extend(
                    vocab.image_start + c
                    for c in grid.codes[row * cols : (row + 1) * cols]
                )
            ids.append(vocab.newline)
        ids.append(vocab.image_end)
        return positions

    def span(content, capacity, label):
        if len(content) > capacity or capacity <= 0:
            raise ValueError(
                f"{label} needs {len(content)} token positions, capacity is {capacity}"
            )
        positions = list(range(len(ids), len(ids) + capacity))
        ids.extend(content)
        ids.extend(
            [vocab.pad if all(supervised) else vocab.mask] * (capacity - len(content))
        )
        return positions

    heading = (
        "<system>"
        + task_prompt(task, source=source, step_ranges=config.get("navigation_step_ranges_m"))
        + "</system><user>"
        + "Instruction: "
    )
    ids.extend(text(heading + instruction + "\n"))
    images_begin = len(ids)
    for grid in context:
        image_block(grid)
    images_end = len(ids)
    ids.extend(text(TASK_HEADER + "</user>"))
    prefix = len(ids)
    ids.append(vocab.answer_begin)
    ids.extend(text("<think>"))
    sections = {}
    capacities = config["reasoning_slots"]
    capacities = capacities[task] if task in capacities else capacities
    for field, header in zip(FIELDS, HEADERS):
        ids.extend(text(header + ": "))
        body = text(reasoning[field]) if reasoning is not None else []
        sections[field] = span(body, capacities[field], header)
        ids.extend(text("\n"))
    ids.extend(text("</think>"))
    if action is not None:
        if task != "navigation" and action not in allowed_actions(task):
            raise ValueError(f"Illegal action {action} for {task}")
        if task == "navigation" and action != "<|goal_reached|>":
            from scripts.prompt_builder import parse_motion

            parse_motion(action)
        action_ids = text(action)
    else:
        action_ids = []
    width = config["navigation_action_slots"] if task == "navigation" else 1
    actions = span(action_ids, width, "action")
    images = image_block(next_image)
    ids.append(vocab.answer_end)
    if len(ids) > config["max_length"]:
        raise ValueError(
            f"Sequence length {len(ids)} exceeds configured limit {config['max_length']}"
        )
    textless = imageless = ()
    if not all(supervised):
        textless = tuple(text(heading + "<uncondition>\n") + ids[images_begin:prefix])
        imageless = tuple(ids[:images_begin] + ids[images_end:prefix])
    return Layout(ids, sections, actions, images, prefix, textless, imageless)


def answers(layout, ids, vocab, tokenizer):
    def read(positions):
        values = [ids[p] for p in positions]
        while values and values[-1] == vocab.pad:
            values.pop()
        return tokenizer.decode(
            values, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ).strip()

    return {k: read(v) for k, v in layout.reasoning.items()}, read(layout.action)
