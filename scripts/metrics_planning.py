"""Planning metrics for gaming and navigation. Grid coordinates are [row, col]."""

from __future__ import annotations

import json
import math
import os
import random
import re
import sys
from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

from PIL import Image, ImageChops

from scripts.prompt_builder import GOAL, allowed_actions, parse_motion

MOVES = {
    "<|go_up|>": (-1, 0),
    "<|go_down|>": (1, 0),
    "<|go_left|>": (0, -1),
    "<|go_right|>": (0, 1),
}
MOTION = ("forward_m", "left_m", "left_yaw_rad")


def terminal(action):
    return action in (GOAL, "goal reached")


def same_rgb(first, second):
    with Image.open(first) as a, Image.open(second) as b:
        return (
            a.size == b.size
            and not ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox()
        )


@dataclass
class Reference:
    endpoint: int | None
    steps: list
    reason: str | None = None


def reference_window(ep, start, load_error=None):
    if load_error or not ep.transitions:
        return Reference(
            None, [], load_error or "Missing annotated reference transitions"
        )
    last = ep.transitions[-1]
    if not terminal(last.action) or last.next_index != len(ep.frames) - 1:
        return Reference(None, [], "Missing verified terminal reference observation")
    end = last.current_index
    if end != last.next_index:
        try:
            if not same_rgb(ep.frames[end], ep.frames[last.next_index]):
                return Reference(
                    None,
                    [],
                    "Terminal reference copy differs from the final observation",
                )
        except OSError as exc:
            return Reference(None, [], f"Unreadable terminal reference image: {exc}")
    if end < start:
        return Reference(
            None, [], "Reference trajectory ends before the rollout starts"
        )
    return Reference(end, [t for t in ep.transitions[:-1] if t.current_index >= start])


def episode_directory(ep):
    path = Path(ep.frames[0]).parent
    return next(
        (p for p in (path, *path.parents) if (p / "episode.json").is_file()), path
    )


def evaluation_metadata(ep, start, root):
    parent = root / ep.task / ep.id if root else episode_directory(ep)
    path = parent / "evaluation.json"
    if (
        root is None
        and not path.is_file()
        and len(parent.parents) >= 3
        and parent.parent.name in {"global_gaming", "ego_gaming", "navigation", ep.task}
        and parent.parents[1].name in {"train", "test", "val"}
    ):
        data_dir = parent.parents[2]
        path = data_dir.parent / "evaluation" / ep.task / ep.id / "evaluation.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or data.get("task") != ep.task
        or data.get("episode") != ep.id
        or type(data.get("start_frame")) is not int
        or data["start_frame"] != start
    ):
        raise ValueError(
            "evaluation.json does not match the task, episode and start frame"
        )
    return data


def numbers(values, size):
    if (
        not isinstance(values, (tuple, list))
        or len(values) != size
        or any(type(v) not in (float, int) or not math.isfinite(v) for v in values)
    ):
        raise ValueError(
            "Reference pose or motion has missing or non-finite components"
        )
    return values


def integrate(motions, initial=(0.0, 0.0, 0.0)):
    x, y, yaw = initial
    length = 0.0
    for forward, left, turn_left in motions:
        c, s = math.cos(yaw), math.sin(yaw)
        x += c * forward - s * left
        y += s * forward + c * left
        yaw = math.remainder(yaw + turn_left, math.tau)
        length += math.hypot(forward, left)
    if not all(map(math.isfinite, (x, y, length))):
        raise ValueError("Non-finite integrated trajectory")
    return (x, y), length


def reference_motions(ep, ref):
    motions = [getattr(t, "motion", None) for t in ref.steps]
    if any(m is None for m in motions):
        path = episode_directory(ep) / "episode.json"
        rows = (
            json.loads(path.read_text(encoding="utf-8")).get("transitions", [])
            if path.is_file()
            else []
        )
        indexed = {r.get("current_index"): r for r in rows}
        motions = []
        for step in ref.steps:
            row = indexed.get(step.current_index, {})
            if row.get("next_index") != step.next_index:
                raise ValueError(
                    "Missing frame-aligned, full-precision reference motion or poses"
                )
            if "motion" not in row:
                raise ValueError(
                    "Missing full-precision reference motion or recorded world poses"
                )
            motions.append(row["motion"])
    return [
        numbers([m.get(k) for k in MOTION] if isinstance(m, dict) else m, 3)
        for m in motions
    ]


def navigation_end(ref, meta, start):
    end = ref.endpoint
    if "end_frame" in meta:
        declared = meta["end_frame"]
        if (
            type(declared) is not int
            or declared < start
            or (end is not None and end != declared)
        ):
            raise ValueError("Pose endpoint does not match the reference window")
        if "positions" not in meta or len(meta["positions"]) <= declared:
            raise ValueError("Missing positions for the declared pose endpoint")
        end = declared
    return end


def navigation(ep, start, ref, records, meta, stop):
    end_frame = navigation_end(ref, meta, start)
    if end_frame is None:
        raise ValueError(ref.reason)
    horizon = end_frame - start
    if horizon <= 0:
        raise ValueError("No future reference motion for the mean-step threshold")
    if "positions" in meta:
        positions = meta["positions"][start : end_frame + 1]
        yaws = meta.get("yaws", [])
        if len(positions) != horizon + 1 or len(yaws) <= start:
            raise ValueError("Incomplete world positions or missing initial heading")
        positions = [numbers(p, 2) for p in positions]
        initial = (*positions[0], numbers([yaws[start]], 1)[0])
        end = positions[-1]
        length = math.fsum(math.dist(a, b) for a, b in zip(positions, positions[1:]))
        source = "recorded world poses"
    else:
        if [s.current_index for s in ref.steps] != list(range(start, ref.endpoint)):
            raise ValueError(
                "Reference actions do not cover the complete prediction window"
            )
        initial = (0.0, 0.0, 0.0)
        end, length = integrate(reference_motions(ep, ref))
        source = "recorded local motions in the initial robot frame"
    if not math.isfinite(length):
        raise ValueError("Non-finite reference path length")
    threshold = length / horizon
    row = dict(
        reference=source,
        horizon=horizon,
        reference_length_m=length,
        threshold_m=threshold,
    )
    predicted = []
    for r in records:
        if r["action_status"] != "motion":
            break
        try:
            predicted.append(parse_motion(r["action"]))
        except ValueError:
            break
    point, travelled = integrate(predicted, initial)
    error = math.dist(end, point)
    success = int(error < threshold)
    return dict(
        row,
        SR=success,
        SPL=success * length / max(length, travelled) if success else 0.0,
        predicted_length_m=travelled,
        endpoint_error_m=error,
    )


def cell(value, n):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(type(i) is not int or not 0 <= i < n for i in value)
    ):
        raise ValueError("Invalid grid coordinates")
    return tuple(value)


def grid_geometry(ep, start, ref, meta):
    geo = meta.get("geometry")
    if geo is not None:
        if ep.task == "frozenlake":
            n, cells = geo["grid_size"], geo["env_desc"]
            if cells.count("S") != 1 or cells.count("G") != 1:
                raise ValueError("FrozenLake geometry requires one start and one gift")
            if type(n) is not int or n <= 0:
                raise ValueError("Invalid grid size")
            origin, goal = divmod(cells.index("S"), n), divmod(cells.index("G"), n)
        else:
            n, cells, origin = geo["grid_num"], geo["maze_info"], geo["start_pos"]
            letter = geo["goal_letter"]
            if letter not in ("A", "B", "C", "D") or len(geo["candidate_locs"]) != 4:
                raise ValueError("Invalid maze destination")
            instruction_goal = re.search(
                r"\bdestination ([A-D])\b", ep.instruction, re.I
            )
            if instruction_goal and instruction_goal[1].upper() != letter:
                raise ValueError("Maze destination disagrees with the instruction")
            goal = geo["candidate_locs"][ord(letter) - ord("A")]
    else:
        layout = (ep.layout or "").split(":")
        if (
            len(layout) != 3
            or layout[0] != ep.task
            or not ref.steps
            or ref.steps[0].current_index != start
        ):
            raise ValueError(
                "Missing recorded grid geometry and start/goal coordinates"
            )
        n, cells = int(layout[1]), layout[2]
        scene = ref.steps[0].reasoning["scene"]
        coord = r"\[(\d+), (\d+)\]"
        if ep.task == "maze":
            origin_match = re.search(
                r"(?:starting cell at |red dot at |red dot marks the start at )"
                + coord,
                scene,
                re.I,
            )
            letter = re.search(r"\bdestination ([A-D])\b", ep.instruction, re.I)
            goal_match = letter and re.search(
                r"(?:letter|destination) " + letter[1] + " is at " + coord, scene, re.I
            )
            if start != 0:
                origin_match = re.search(r"marks my position at " + coord, scene, re.I)
        else:
            origin_match = re.search(r"The elf is at " + coord, scene)
            goal_match = re.search(
                r"(?:The orange gift|The gift) is at " + coord, scene
            )
        if not origin_match or not goal_match:
            raise ValueError(
                "Missing recorded start or destination coordinates for grid replay"
            )
        origin, goal = (tuple(map(int, m.groups())) for m in (origin_match, goal_match))
    if (
        type(n) is not int
        or n < 1
        or not isinstance(cells, str)
        or len(cells) != n * n * (2 if ep.task == "maze" else 1)
        or set(cells) - set("TF" if ep.task == "maze" else "SFHG")
    ):
        raise ValueError("Incomplete or invalid grid geometry")
    if ep.layout and ep.layout.startswith(ep.task + ":"):
        normalized = cells.replace("S", "F").replace("G", "F")
        if ep.layout != f"{ep.task}:{n}:{normalized}":
            raise ValueError("Replay geometry disagrees with the released layout")
    return n, cells, cell(origin, n), cell(goal, n)


def grid_planning(ep, start, ref, records, meta):
    n, cells, origin, goal = grid_geometry(ep, start, ref, meta)

    def hole(p):
        return ep.task == "frozenlake" and cells[p[0] * n + p[1]] == "H"

    def move(p, delta):
        r, c = p
        dr, dc = delta
        nr, nc = r + dr, c + dc
        if not (0 <= nr < n and 0 <= nc < n) or hole(p):
            return p
        wall = min(r, nr) * n + min(c, nc) + (n * n if dc else 0)
        if ep.task == "maze" and cells[wall] == "F":
            return p
        return nr, nc

    if hole(origin) or hole(goal):
        raise ValueError("Start or goal is a hole")
    if ref.endpoint is not None and [t.current_index for t in ref.steps] == list(
        range(start, ref.endpoint)
    ):
        pos = origin
        for t in ref.steps:
            pos = move(pos, MOVES[t.action])
        if pos != goal:
            raise ValueError(
                "Recorded expert actions do not reach the declared grid goal"
            )
    distance = {origin: 0}
    queue = deque([origin])
    while queue and goal not in distance:
        pos = queue.popleft()
        for delta in MOVES.values():
            nxt = move(pos, delta)
            if nxt not in distance and not hole(nxt):
                distance[nxt] = distance[pos] + 1
                queue.append(nxt)
    if goal not in distance:
        raise ValueError("Declared grid goal is unreachable")
    pos, executed = origin, 0
    for r in records:
        if (
            hole(pos)
            or r["action"] not in MOVES
            or r["action_status"] != "discrete"
        ):
            break
        pos = move(pos, MOVES[r["action"]])
        executed += 1
    return gaming_result(
        pos == goal,
        executed,
        distance[goal],
        "deterministic grid replay",
        "unit-action BFS on the recorded map",
    )


def gaming_result(
    success,
    executed,
    optimal,
    source,
    optimal_source="supplied evaluation.json optimal_action_count",
):
    row = dict(
        SR=int(success),
        SPL=None,
        executed_actions=executed,
        optimal_actions=optimal,
        reference=source,
    )
    if type(optimal) is not int or optimal < 0 or (success and optimal > executed):
        row.update(
            optimal_actions=None,
            SPL_reason="Missing or inconsistent optimal physical action count",
        )
    else:
        row["optimal_reference"] = optimal_source
        row["SPL"] = (
            optimal / max(optimal, executed) if success and executed else float(success)
        )
    return row


def plate_constraint(text):
    text = text.lower()
    if "plate" not in text:
        return None
    if "do not discard the plates" in text:
        return "outside_ashcan"
    if re.search(r"leave (?:each|every|all|its|the) plates? on the countertop", text):
        return "on_countertop"
    if "leave the plate where it is" in text:
        return "in_place"
    raise ValueError("Unverified hamburger plate instruction")


def recorded_minibehavior(ep, start, records, trace):
    view = ep.task.rsplit("_", 1)[1]
    if "states" in trace:
        states, actions = trace["states"], trace["actions"]
        stamp = trace["png"][0][view]
        field = "goal"
    else:
        states = [trace["initial_state"]]
        actions = []
        for t in trace["transitions"]:
            if t["before"] != states[-1]:
                raise ValueError("Discontinuous native simulator state trace")
            actions.append(t["action"]["name"])
            states.append(t["after"])
        frame = trace["frames"][0]
        if trace.get("schema") == "leftovers.centered_full_map.v2":
            if frame["visibility"]["view_styles"] != {
                "ego": "no_highlight",
                "non_ego": "local_highlight",
            }:
                raise ValueError("Unknown recorded MiniBehavior view assignment")
            stamp = frame["images"]["ego" if view == "global" else "non_ego"]["sha256"]
        else:
            stamp = frame["sha256"]
        field = "goal_success"
    if (
        len(states) != len(actions) + 1
        or not states
        or sha256(ep.frames[start].read_bytes()).hexdigest() != stamp
    ):
        raise ValueError(
            "Recorded simulator trace does not match the initial episode frame"
        )
    executed = 0
    for r in records:
        if states[executed][field] is True or r["action_status"] != "discrete":
            break
        if executed >= len(actions):
            raise ValueError(
                "Generated trajectory exceeds the recorded simulator evidence"
            )
        act = actions[executed]
        token = {"left": "turn_left", "right": "turn_right"}.get(act, act)
        if r["action"] != f"<|{token}|>":
            raise ValueError(
                f"Generated action {executed + 1} diverges from the recorded simulator trajectory"
            )
        executed += 1
    success = states[executed][field]
    if type(success) is not bool:
        raise ValueError("Missing simulator goal verdict at the reached state")
    rule = (
        plate_constraint(ep.instruction)
        if success and ep.task.startswith("hamburger")
        else None
    )
    if rule:
        initial, final = states[0]["objects"], states[executed]["objects"]
        if field != "goal_success":
            raise ValueError(
                "Recording lacks plate relations required by the instruction"
            )
        plates = [k for k, v in final.items() if v["type"] == "plate"]
        container = "ashcan" if rule == "outside_ashcan" else "countertop"
        relation = "inside" if rule == "outside_ashcan" else "onTop"
        targets = [k for k, v in final.items() if v["type"] == container]
        if not plates or not targets:
            raise ValueError(
                "Missing plate or container state for the hamburger instruction"
            )
        for p in plates:
            values = [final[p]["relations"][k][relation] for k in targets]
            if any(type(v) is not bool for v in values):
                raise ValueError("Incomplete plate relation in simulator recording")
            success &= not any(values) if rule == "outside_ashcan" else any(values)
            if rule == "in_place":
                success &= initial[p]["position"] == final[p]["position"]
    return success, executed


def minibehavior_factory(family, reset):
    module, name = {
        "printer": ("installing_a_printer", "InstallingAPrinterEnv"),
        "packages": ("opening_packages", "OpeningPackagesEnv"),
        "hamburger": ("throwing_away_leftovers", "ThrowingAwayLeftoversEnv"),
    }[family]
    spec = find_spec("mini_behavior")
    if spec is None:
        raise ImportError("Mini-BEHAVIOR is required for simulator replay")
    root = str(Path(spec.origin).resolve().parents[1])
    previous = Path.cwd()
    sys.path.insert(0, root)
    try:
        os.chdir(root)
        factory = getattr(import_module("mini_behavior.envs." + module), name)
    finally:
        sys.path.remove(root)
        os.chdir(previous)
    if family != "printer" or "printer_rc" not in reset:
        return factory

    import numpy as np

    class FixedPrinter(factory):
        def _gen_objs(self):
            for kind in ("table", "printer"):
                obj = self.objs[kind][0]
                row, col = reset[kind + "_rc"]
                self.put_obj(obj, col, row)
                self.get_room(0, 0).objs.append(obj)

        def place_agent(self, *args, **kwargs):
            self.agent_pos = np.array(reset["agent_rc"][::-1])
            self.agent_dir = reset["direction"]
            return self.agent_pos

    return FixedPrinter


def native_minibehavior(ep, records, reset):
    import numpy as np

    family, view = ep.task.split("_")
    factory = minibehavior_factory(family, reset)
    seed, size = reset["seed"], reset["room_size"]
    if type(seed) is not int or type(size) is not int or size <= 0:
        raise ValueError("Invalid MiniBehavior reset specification")
    kwargs = {"num_objs": reset["num_objs"]} if "num_objs" in reset else {}
    py_state, np_state = random.getstate(), np.random.get_state()
    env = None
    try:
        env = factory(
            room_size=size, max_steps=500 if family == "hamburger" else 1000, **kwargs
        )
        random.seed(seed)
        np.random.seed(seed)
        env.reset(seed=seed)
        if env.mode != "primitive":
            raise ValueError(
                "MiniBehavior replay requires the original primitive action mode"
            )
        env.set_render_mode("rgb_array")
        env.highlight = view == "ego"
        image = env.render()
        if ep.task == "hamburger_ego" and reset.get("border_normalized"):
            env.highlight = False
            plain = env.render().copy()
            env.highlight = True
            tile = image.shape[0] // size
            plain[tile:-tile, tile:-tile] = image[tile:-tile, tile:-tile]
            image = plain
        with Image.open(ep.frames[0]) as original:
            if not np.array_equal(np.asarray(original.convert("RGB")), image):
                raise ValueError(
                    "Native reset does not reproduce the released initial RGB"
                )
        plate_positions = {p.name: tuple(p.cur_pos) for p in env.objs.get("plate", [])}
        executed = 0
        for r in records:
            if (
                r["action_status"] != "discrete"
                or r["action"] not in allowed_actions(ep.task)
                or terminal(r["action"])
            ):
                break
            name = r["action"][2:-2]
            action = {"turn_left": "left", "turn_right": "right"}.get(name, name)
            _, _, done, truncated, _ = env.step(int(env.actions[action]))
            executed += 1
            if done or truncated:
                break
        success = bool(env._end_conditions())
        rule = (
            plate_constraint(ep.instruction)
            if success and family == "hamburger"
            else None
        )
        if rule:
            if not plate_positions:
                raise ValueError(
                    "Native simulator has no plates for the hamburger instruction"
                )
            for p in env.objs["plate"]:
                if rule == "outside_ashcan":
                    success &= not any(
                        p.check_rel_state(env, can, "inside")
                        for can in env.objs["ashcan"]
                    )
                else:
                    success &= any(
                        p.check_rel_state(env, table, "onTop")
                        for table in env.objs["countertop"]
                    )
                if rule == "in_place":
                    success &= tuple(p.cur_pos) == plate_positions[p.name]
        return success, executed
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)


def planning(ep, start, ref, records, meta, stop):
    try:
        if ep.task == "navigation":
            return navigation(ep, start, ref, records, meta, stop)
        if ep.task in ("maze", "frozenlake"):
            return grid_planning(ep, start, ref, records, meta)
        if "replay" in meta:
            try:
                success, executed = recorded_minibehavior(
                    ep, start, records, meta["replay"]
                )
            except ValueError:
                if "reset" not in meta:
                    raise
            else:
                return gaming_result(
                    success,
                    executed,
                    meta.get("optimal_action_count"),
                    "frame-bound native simulator recording",
                )
        if "reset" in meta:
            if start != 0:
                raise ValueError("MiniBehavior reset requires rollout from frame zero")
            success, executed = native_minibehavior(ep, records, meta["reset"])
            return gaming_result(
                success,
                executed,
                meta.get("optimal_action_count"),
                "native MiniBehavior replay",
            )
        raise ValueError(
            "Missing verified MiniBehavior reset or frame-bound simulator recording"
        )
    except (
        ImportError,
        OSError,
        RuntimeError,
        OverflowError,
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        AttributeError,
    ) as exc:
        return dict(SR=None, SPL=None, reason=str(exc))
