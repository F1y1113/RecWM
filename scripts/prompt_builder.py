"""Task prompts, observation history and the public action grammar."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

DOMAINS = json.loads(
    (Path(__file__).resolve().parents[1] / "cfg" / "domains.json").read_text(
        encoding="utf-8"
    )
)
TASK_HEADER = (
    "Complete the reasoning, action, and next observation for the current step."
)
GOAL = "<|goal_reached|>"


def task_prompt(task: str, *, source=None, step_ranges=None) -> str:
    prompt = DOMAINS[task]["system_prompt"]
    if task == "navigation" and source in (step_ranges or {}):
        low, high = step_ranges[source]
        if not (math.isfinite(low) and math.isfinite(high) and 0 <= low <= high):
            raise ValueError(f"Invalid training step range for {source}")
        prompt += (
            f" In {source}, typical planar displacement per step is about "
            f"{low:.3f} to {high:.3f} meters (training-set 5th to 95th percentiles)."
        )
    return prompt


def allowed_actions(task: str) -> tuple[str, ...]:
    """Return the special action tokens. Navigation motion uses ordinary text."""
    return tuple(DOMAINS[task]["actions"])


def context_indices(
    current: int, *, recent: int = 4, include_initial: bool = True
) -> list[int]:
    if type(current) is not int or current < 0:
        raise ValueError("current must be a nonnegative integer")
    if type(recent) is not int or recent < 1 or type(include_initial) is not bool:
        raise ValueError(
            "recent must be a positive integer and include_initial must be a boolean"
        )
    first = max(0, current - recent + 1)
    indices = list(range(first, current + 1))
    if include_initial and first > 0:
        indices.insert(0, 0)
    return indices


def _clause(value: float, positive: str, negative: str, unit: str, zero: str) -> str:
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError("motion components must be finite numbers")
    magnitude = f"{abs(value):.3f}"
    if magnitude == "0.000":
        return zero
    return f"{positive if value > 0 else negative} {magnitude} {unit}"


def format_motion(forward_m: float, left_m: float, left_yaw_rad: float) -> str:
    """Format a local pose increment. Positive yaw turns left."""
    return (
        "; ".join(
            (
                _clause(
                    forward_m,
                    "Move forward",
                    "Move backward",
                    "meters",
                    "Do not move forward or backward",
                ),
                _clause(
                    left_m,
                    "shift left",
                    "shift right",
                    "meters",
                    "do not shift sideways",
                ),
                _clause(
                    left_yaw_rad, "turn left", "turn right", "radians", "do not turn"
                ),
            )
        )
        + "."
    )


_MAGNITUDE = r"((?:0|[1-9][0-9]*)\.[0-9]{3})"
_MOTION = re.compile(
    rf"(?:Move (forward|backward) {_MAGNITUDE} meters|Do not move forward or backward); "
    rf"(?:shift (left|right) {_MAGNITUDE} meters|do not shift sideways); "
    rf"(?:turn (left|right) {_MAGNITUDE} radians|do not turn)\."
)


def parse_motion(text: str) -> tuple[float, float, float]:
    """Parse canonical motion text into (forward meters, left meters, left yaw radians)."""
    match = _MOTION.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise ValueError("expected a three-clause, three-decimal navigation action")

    def signed(direction: str | None, magnitude: str | None) -> float:
        if magnitude is None:
            return 0.0
        value = float(magnitude)
        if not math.isfinite(value) or value == 0:
            raise ValueError(
                "use the zero phrase for a zero component and finite magnitudes otherwise"
            )
        return -value if direction in ("backward", "right") else value

    move, meters, shift, sideways, turn, radians = match.groups()
    return signed(move, meters), signed(shift, sideways), signed(turn, radians)
