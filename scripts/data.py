"""Load frame-aligned RecWM episodes from JSON and numbered image files."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops

from .prompt_builder import DOMAINS, GOAL, allowed_actions, format_motion, parse_motion


REASONING_KEYS = ("scene", "progress", "next_step", "prediction")
MOTION_KEYS = ("forward_m", "left_m", "left_yaw_rad")
GAMING_IDENTITIES = {
    "maze": ("global_gaming", "maze"),
    "frozenlake": ("global_gaming", "frozenlake"),
    **{
        f"{activity}_{view}": (f"{view}_gaming", f"minibehavior_{activity}")
        for activity in ("hamburger", "printer", "packages")
        for view in ("global", "ego")
    },
}
GAMING_TASKS = {identity: task for task, identity in GAMING_IDENTITIES.items()}


@dataclass
class Transition:
    current_index: int
    action: str
    reasoning: dict[str, str]
    next_index: int


@dataclass
class Episode:
    id: str
    task: str
    instruction: str
    frames: list[Path]
    transitions: list[Transition]
    source: str | None = None
    layout: str | None = None

    @property
    def scenario(self) -> str:
        return _scenario(self.task)


def _scenario(task: str) -> str:
    return "navigation" if task == "navigation" else GAMING_IDENTITIES[task][0]


def public_identity(task: str, source: str | None = None) -> tuple[str, str]:
    """Return the public (scenario, source) for an internal prompt/action task."""
    if task == "navigation":
        return task, _string(source, "navigation source")
    return GAMING_IDENTITIES[task]


def _string(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _items(record: dict, field: str) -> list:
    value = record.get(field)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a nonempty list")
    return value


def _read_manifest(path: Path, *, standalone: bool = False) -> dict:
    with path.open(encoding="utf-8") as stream:
        try:
            data = json.load(stream)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: episode.json must contain an object")
    directory = path.parent.parent.name
    if "scenario" in data:
        scenario = _string(data["scenario"], f"{path}: scenario")
        if not standalone and scenario != directory:
            raise ValueError(f"{path}: scenario must match its episode directory")
        source = _string(data.get("source"), f"{path}: source")
        task = (
            "navigation" if scenario == "navigation"
            else GAMING_TASKS.get((scenario, source))
        )
        if task is None:
            raise ValueError(f"{path}: unknown scenario/source pair: {scenario!r}, {source!r}")
        if "task" in data and data["task"] != task:
            raise ValueError(f"{path}: task disagrees with scenario and source")
        data["task"] = task
    elif data.get("task") not in DOMAINS or (not standalone and data["task"] != directory):
        raise ValueError(f"{path}: task must match its public task directory")
    name = _string(data.get("id"), f"{path}: id")
    if name in (".", "..") or Path(name).name != name:
        raise ValueError(f"{path}: id must be a single directory name")
    if not standalone and name != path.parent.name:
        raise ValueError(f"{path}: id must match its episode directory")
    for field in ("source", "layout"):
        if field in data:
            _string(data[field], f"{path}: {field}")
    return data


def _split_directory(root: Path, split: str) -> Path:
    if (
        not isinstance(split, str)
        or not split
        or Path(split).name != split
        or split in (".", "..")
    ):
        raise ValueError("split must be a single directory name")
    directory = root / split
    if split == "val" and not directory.exists():
        test = root / "test"
        if any((test / name).is_dir() for name in ("global_gaming", "ego_gaming")):
            return test
        first = next((test / "navigation").glob("*/episode.json"), None)
        if first is not None:
            if not first.resolve().is_relative_to(root):
                raise ValueError(f"manifest outside the dataset: {first}")
            if "scenario" in _read_manifest(first):
                return test
    if not directory.is_dir():
        raise FileNotFoundError(f"split directory does not exist: {directory}")
    return directory


def _manifest_paths(
    root: Path, split: str, *, task: str | None = None, episode_id: str | None = None
) -> list[Path]:
    directory = _split_directory(root, split)
    directories = {task}
    if task in GAMING_IDENTITIES:
        directories.add(_scenario(task))
    directories.update(t for t, (s, _) in GAMING_IDENTITIES.items() if s == task)
    paths = sorted(
        path
        for path in directory.glob("*/*/episode.json")
        if (task is None or path.parent.parent.name in directories)
        and (episode_id is None or path.parent.name == episode_id)
    )
    for path in paths:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"manifest outside the dataset: {path}")
    return paths


def _frame(directory: Path, name: str, index: int) -> Path:
    relative = Path(_string(name, f"frames[{index}]"))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"frame {index} must be relative to its episode")
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError(f"frame {index} is outside its episode")
    if (
        not relative.stem.isascii()
        or not relative.stem.isdecimal()
        or int(relative.stem) != index
    ):
        raise ValueError(
            f"frame {index} must have a matching numbered filename: {name}"
        )
    signatures = {
        ".png": b"\x89PNG\r\n\x1a\n",
        ".jpg": b"\xff\xd8\xff",
        ".jpeg": b"\xff\xd8\xff",
    }
    signature = signatures.get(relative.suffix.lower())
    if signature is None:
        raise ValueError(f"expected a PNG or JPEG frame: {name}")
    if not path.is_file():
        raise FileNotFoundError(f"missing episode frame: {path}")
    with path.open("rb") as stream:
        if stream.read(len(signature)) != signature:
            raise ValueError(f"frame has an invalid image signature: {name}")
    return path


def _action(task: str, row: dict) -> str:
    action = row.get("action")
    if task == "navigation" and action == "goal reached":
        action = GOAL
    if "motion" in row:
        motion = row["motion"]
        if (
            task != "navigation"
            or not isinstance(motion, dict)
            or set(motion) != set(MOTION_KEYS)
        ):
            raise ValueError(f"navigation motion must contain {MOTION_KEYS}")
        if any(type(motion[k]) not in (int, float) for k in MOTION_KEYS):
            raise ValueError("motion components must be JSON numbers")
        canonical = format_motion(*(motion[k] for k in MOTION_KEYS))
        if action is not None and action != canonical:
            raise ValueError("action text disagrees with the supplied motion")
        return canonical
    if action in allowed_actions(task):
        return action
    if task == "navigation":
        parse_motion(action)
        return action
    raise ValueError(f"invalid action for {task}: {action!r}")


def _transition(task: str, row: dict, count: int) -> Transition:
    if not isinstance(row, dict):
        raise ValueError("transition must be an object")
    current, target = row.get("current_index"), row.get("next_index")
    if any(type(i) is not int or not 0 <= i < count for i in (current, target)):
        raise ValueError("current_index and next_index must index available frames")
    action = _action(task, row)
    if target != current + 1 and not (action == GOAL and target == current):
        raise ValueError(
            "next_index must follow current_index or repeat it for a terminal action"
        )
    reasoning = row.get("reasoning")
    if not isinstance(reasoning, dict) or set(reasoning) != set(REASONING_KEYS):
        raise ValueError(f"reasoning must contain exactly {REASONING_KEYS}")
    return Transition(
        current, action, {k: _string(reasoning[k], k) for k in REASONING_KEYS}, target
    )


def initial_frame_count(task: str) -> int:
    return 4 if task == "navigation" else 1


def _episode(
    path: Path,
    data: dict | None = None,
    *,
    require_terminal: bool = False,
    observations_only: bool = False,
    allow_unannotated: bool = False,
) -> Episode:
    if data is None:
        data = _read_manifest(path)
    task = data["task"]
    instruction = _string(data.get("instruction"), "instruction")
    names = _items(data, "frames")
    if observations_only:
        if require_terminal:
            raise ValueError("A terminal reference requires annotated transitions")
        names = names[:initial_frame_count(task)]
    frames = [_frame(path.parent, name, i) for i, name in enumerate(names)]
    transitions = []
    unannotated = allow_unannotated and not require_terminal and data.get("transitions", []) == []
    rows = () if observations_only or unannotated else _items(data, "transitions")
    for j, row in enumerate(rows):
        try:
            step = _transition(task, row, len(frames))
            if transitions:
                previous = transitions[-1]
                if previous.action == GOAL or previous.next_index != step.current_index:
                    raise ValueError(
                        "transitions must form a contiguous path and end at any terminal action"
                    )
        except ValueError as exc:
            raise ValueError(f"transitions[{j}]: {exc}") from exc
        transitions.append(step)
    if require_terminal:
        last = transitions[-1]
        if data["transitions"][-1].get("action") != GOAL:
            raise ValueError(f"A complete reference must end with the special token {GOAL}")
        if last.next_index != len(frames) - 1:
            raise ValueError("The terminal transition must end at the final observation")
        if last.current_index != last.next_index:
            with (
                Image.open(frames[last.current_index]) as current,
                Image.open(frames[last.next_index]) as target,
            ):
                if current.size != target.size or ImageChops.difference(
                    current.convert("RGB"), target.convert("RGB")
                ).getbbox():
                    raise ValueError("The terminal transition must reuse the final observation")
    return Episode(
        data["id"],
        task,
        instruction,
        frames,
        transitions,
        data.get("source"),
        data.get("layout"),
    )


def load_episodes(
    root: str | Path,
    split: str,
    *,
    require_terminal: bool = False,
    observations_only: bool = False,
    task: str | None = None,
    episode_id: str | None = None,
) -> list[Episode]:
    """Read annotated episodes or initial observations. Filter by internal task or scenario."""
    episodes = []
    paths = _manifest_paths(Path(root).resolve(), split, task=task, episode_id=episode_id)
    for path in paths:
        data = _read_manifest(path)
        if task is not None and task not in (data["task"], _scenario(data["task"])):
            continue
        try:
            episodes.append(
                _episode(
                    path,
                    data,
                    require_terminal=require_terminal,
                    observations_only=observations_only,
                )
            )
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    return sorted(episodes, key=lambda ep: (ep.task, ep.id))
