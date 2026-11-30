"""Evaluate RecWM planning and imagination, or visualize a custom episode."""

import argparse
import json
import shutil
import tempfile
from contextlib import ExitStack
from importlib import import_module
from itertools import groupby
from pathlib import Path
from statistics import fmean

import torch
from PIL import Image

from recwm.imaging import geometry
from recwm.reciprocal_decoding import DecodeConfig, decode
from recwm.runtime import backend, config_from, inference_config
from recwm.sequence import Grid, answers, build_layout
from scripts import data as dataset
from scripts.data import initial_frame_count
from scripts.metrics_judge import GPTJudge
from scripts.metrics_planning import (
    evaluation_metadata,
    navigation_end,
    planning,
    reference_window,
)
from scripts.metrics_vision import VisionMetrics
from scripts.prompt_builder import context_indices


def image_guidance(predict, layout, vocab, text_scale, image_scale):
    """Replace equal-length prefixes while preserving absolute answer positions."""
    if text_scale == image_scale == 0:
        return None

    def guide(x, conditional, positions):
        base = conditional
        out = base
        for prefix, scale in (
            (layout.textless_prefix, text_scale),
            (layout.imageless_prefix, image_scale),
        ):
            if scale == 0:
                continue
            prefix = (list(prefix) + [vocab.mask] * layout.prefix_length)[
                : layout.prefix_length
            ]
            probe = x.clone()
            probe[:, : layout.prefix_length] = x.new_tensor([prefix])
            logits = predict(probe)
            other = logits[
                0, positions, vocab.image_start : vocab.image_start + vocab.image_count
            ]
            out = out + scale * (base - other)
            del logits
        return out

    return guide


def start_frame(ep, mode):
    if mode == "first-annotation":
        if not ep.transitions:
            raise ValueError("--start first-annotation requires annotated transitions")
        return ep.transitions[0].current_index
    return min(initial_frame_count(ep.task), len(ep.frames)) - 1


@torch.inference_mode()
def rollout(
    ep,
    directory,
    model,
    tok,
    vocab,
    codec,
    cfg,
    decoding,
    args,
    device,
    *,
    records=None,
    horizon=None,
    save_sequence=True,
):
    h, w = geometry(ep.task, cfg)
    start = start_frame(ep, args.start)
    history_options = {"recent": 4, "include_initial": True, **cfg.get("history", {})}
    ctx_indices = context_indices(start, **history_options)
    history = {i: codec.encode_file(ep.frames[i], h, w) for i in ctx_indices}
    contexts, images = directory / "context", directory / "observations"
    contexts.mkdir()
    images.mkdir()
    for i in ctx_indices:
        with Image.open(ep.frames[i]) as source:
            picture = source.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
            picture.save(contexts / f"{i:04d}.png")
            if i == start:
                picture.save(images / "0000.png")

    def predict(x):
        return model(input_ids=x, use_cache=False).logits

    text_scale = (
        cfg["image_guidance"]["text"]
        if args.text_guidance is None
        else args.text_guidance
    )
    image_scale = (
        cfg["image_guidance"]["image"]
        if args.image_guidance is None
        else args.image_guidance
    )
    if any(not 0 <= s < float("inf") for s in (text_scale, image_scale)):
        raise ValueError("Guidance scales must be finite and nonnegative")
    stop = "step_budget"
    budget = args.max_steps
    if budget is None:
        budget = 2 * horizon if ep.task == "navigation" and horizon else 128
    with ExitStack() as outputs:
        if save_sequence:
            steps = outputs.enter_context(
                (directory / "steps.jsonl").open("x", encoding="utf-8")
            )
            checks = outputs.enter_context(
                (directory / "checks.jsonl").open("x", encoding="utf-8")
            )
        for step in range(1, budget + 1):
            current = start + step - 1
            indices = context_indices(current, **history_options)
            ctx = [history[i] for i in indices]
            layout = build_layout(
                ep.task, ep.instruction, ctx, tok, vocab, cfg, source=ep.source
            )
            guide = image_guidance(predict, layout, vocab, text_scale, image_scale)
            result = decode(
                predict,
                layout,
                task=ep.task,
                tokenizer=tok,
                vocab=vocab,
                config=decoding,
                device=device,
                guide_image=guide,
            )
            reasoning, action = answers(layout, result.ids, vocab, tok)
            grid = Grid(
                ctx[-1].rows,
                ctx[-1].cols,
                tuple(result.ids[i] - vocab.image_start for i in layout.image),
            )
            frame = f"observations/{step:04d}.png"
            codec.render(grid).save(directory / frame)
            history[current + 1] = grid
            history = {
                i: history[i] for i in context_indices(current + 1, **history_options)
            }
            record = dict(
                step=step,
                context_indices=indices,
                action=action,
                action_status=result.action_status,
                reasoning=reasoning,
                observation=frame,
            )
            if records is not None:
                records.append(record)
            if save_sequence:
                steps.write(json.dumps(record, ensure_ascii=False) + "\n")
                checks.write(
                    json.dumps(
                        dict(step=step, events=result.events), ensure_ascii=False
                    )
                    + "\n"
                )
            if result.terminal:
                stop = "model_goal_reached"
                break
            if result.action_status not in ("motion", "discrete"):
                stop = "invalid_action"
                break
    summary = dict(
        task=ep.task,
        episode=ep.id,
        source=ep.source,
        instruction=ep.instruction,
        start_frame=start,
        initial_context=ctx_indices,
        history=history_options,
        steps=step,
        stop_reason=stop,
        max_steps=budget,
        height=h,
        width=w,
        decoding=vars(decoding),
        text_guidance=text_scale,
        image_guidance=image_scale,
    )
    if save_sequence:
        write_json(directory / "rollout.json", summary)
    return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-model", default="weights/Lumina-DiMOO")
    p.add_argument("--weights", default="weights/stage2/final")
    p.add_argument(
        "--inference-config",
        type=Path,
        help="Override the exported decoding and image guidance settings",
    )
    p.add_argument("--data", default="data/recwm")
    p.add_argument("--split", default="test")
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--task")
    p.add_argument(
        "--episode",
        help="Visualize one episode ID or a custom episode directory/episode.json",
    )
    p.add_argument(
        "--visualize",
        action="store_true",
        help="Keep the context, generated observations, actions and reasoning",
    )
    p.add_argument(
        "--reference-root",
        type=Path,
        help="Optional <task>/<episode>/evaluation.json geometry, reset or pose data",
    )
    p.add_argument(
        "--fid-weights",
        type=Path,
        help="Use this local Inception checkpoint. By default, check weights/metrics "
        "and the Torch Hub cache, then download the official weights when online.",
    )
    p.add_argument(
        "--dreamsim-cache",
        type=Path,
        help="Use this complete local DreamSim ensemble cache, including DINO. "
        "By default, DreamSim populates weights/metrics/dreamsim when online.",
    )
    p.add_argument(
        "--gpt-judge",
        action="store_true",
        help="Score Cons. and RG using OPENAI_API_KEY or a custom client",
    )
    p.add_argument(
        "--judge-client",
        metavar="MODULE:OBJECT",
        help="Optional configured Chat Completions client, e.g. my_judge:client",
    )
    p.add_argument(
        "--judge-model", help="Exact deployed GPT model name for --gpt-judge"
    )
    p.add_argument(
        "--start", choices=("protocol", "first-annotation"), default="protocol"
    )
    p.add_argument(
        "--max-steps", type=int,
        help="Maximum rollout steps (default: twice the reference steps for Navigation, otherwise 128)",
    )
    p.add_argument(
        "--denoising-steps", type=int, help="Denoising iterations per environment step"
    )
    p.add_argument(
        "--action-check", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument(
        "--imagine-check", action=argparse.BooleanOptionalAction, default=None
    )
    p.add_argument("--text-guidance", type=float)
    p.add_argument("--image-guidance", type=float)
    p.add_argument("--tau-o", type=float, help="Imagine Check threshold")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return p


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def load_inputs(args):
    explicit = Path(args.episode) if args.episode else None
    direct = explicit is not None and (explicit.is_dir() or explicit.is_file())
    if direct:
        path = (explicit / "episode.json" if explicit.is_dir() else explicit).resolve()
        if path.name != "episode.json" or not path.is_file():
            raise ValueError("--episode path must identify an episode.json manifest")
        paths = [path]
        split = "custom"
    else:
        paths = dataset._manifest_paths(
            Path(args.data).resolve(), args.split, task=args.task, episode_id=args.episode
        )
        split = paths[0].parents[2].name if paths else args.split
    episodes, errors = [], {}
    for path in paths:
        in_split = (
            path.parent.parent.parent.name in {"train", "test", "val", args.split}
            and path.parent.parent.name in {*dataset.DOMAINS, "global_gaming", "ego_gaming"}
        )
        doc = dataset._read_manifest(path, standalone=direct and not in_split)
        if args.task and args.task not in (doc["task"], dataset._scenario(doc["task"])):
            continue
        try:
            ep = dataset._episode(path, doc, allow_unannotated=True)
        except (ValueError, FileNotFoundError) as exc:
            ep = dataset._episode(path, doc, observations_only=True)
            errors[(ep.task, ep.id)] = str(exc)
        episodes.append(ep)
    if not episodes:
        raise ValueError("No evaluation episodes match the requested split and filters")
    if args.episode and len(episodes) > 1:
        matches = ", ".join(ep.task for ep in episodes)
        raise ValueError(
            f"Episode ID {args.episode!r} matches {matches}. "
            "Pass its episode.json path or select one with --task."
        )
    return episodes, errors, split


def setting_key(ep):
    return (
        ("Navigation", ep.source or "")
        if ep.task == "navigation"
        else ("Gaming", ep.task)
    )


def mean_report(values):
    available = [v for v in values if v is not None]
    average = fmean(available) if available else None
    return dict(
        value=average if len(available) == len(values) else None,
        available_mean=average,
        scored=len(available),
        total=len(values),
    )


def summarize(rows, settings, judging):
    metrics = {
        "SR": "planning",
        "SPL": "planning",
        "final_DreamSim": "imagination",
        "rollout_DreamSim": "imagination",
    }
    if judging:
        metrics.update({"Cons.": "judge", "RG": "judge"})
    domains = {}
    for domain in settings:
        selected = [r for r in rows if r["domain"] == domain]
        scores = {
            key: mean_report([r[section][key] for r in selected])
            for key, section in metrics.items()
        }
        if judging:
            for key in ("Cons.", "RG"):
                models = sorted(
                    {m for r in selected for m in r["judge"][key + "_models"]}
                )
                scores[key]["returned_models"] = models
                if len(models) > 1:
                    scores[key].update(
                        value=None,
                        available_mean=None,
                        reason="Different returned judge models",
                    )
        for name in ("final_FID", "rollout_FID"):
            scores[name] = mean_report(
                [v[name]["value"] for v in settings[domain].values()]
            )
        domains[domain] = scores
    overall = None
    if set(domains) == {"Gaming", "Navigation"}:
        overall = {
            key: mean_report([v[key]["value"] for v in domains.values()])
            for key in domains["Gaming"]
        }
        if judging:
            for key in ("Cons.", "RG"):
                if (
                    len(
                        {m for d in domains.values() for m in d[key]["returned_models"]}
                    )
                    > 1
                ):
                    overall[key].update(
                        value=None,
                        available_mean=None,
                        reason="Different returned judge models",
                    )
    return domains, overall


def main(argv=None, *, judge_client=None):
    p = parser()
    args = p.parse_args(argv)
    if args.max_steps is not None and args.max_steps < 1:
        p.error("--max-steps must be positive")
    if args.gpt_judge and not args.judge_model:
        p.error("--gpt-judge requires --judge-model")
    judge = None
    if args.gpt_judge:
        if judge_client is None and args.judge_client is not None:
            module, sep, name = args.judge_client.partition(":")
            if not sep or not module or not name:
                p.error("--judge-client must be MODULE:OBJECT")
            judge_client = getattr(import_module(module), name)
        elif judge_client is None:
            try:
                from openai import OpenAI
            except ImportError:
                p.error("Install openai to use --gpt-judge with OPENAI_API_KEY")
            judge_client = OpenAI()
        judge = GPTJudge(judge_client, args.judge_model)
    cfg = config_from(Path(args.weights) / "recwm.json")["config"]
    cfg = cfg | inference_config(cfg, args.inference_config)
    params = dict(cfg["decoding"])
    if args.denoising_steps is not None:
        params["steps"] = args.denoising_steps
    for key in ("action_check", "imagine_check", "tau_o"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)
    decoding = DecodeConfig(**params)
    episodes, reference_errors, split = load_inputs(args)
    visualize = bool(args.episode) or args.visualize
    report_dir = (
        args.output / "custom" / episodes[0].id if args.episode else args.output
    )
    report_path = report_dir / "metrics.json"
    if report_path.exists():
        raise FileExistsError(
            f"Metrics already exist: {report_path}. Choose a fresh --output directory"
        )
    if visualize:
        for ep in episodes:
            dest = args.output / ep.task / ep.id
            if dest.exists():
                raise FileExistsError(f"Episode output already exists: {dest}")
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    torch.manual_seed(cfg["seed"])
    model, tok, vocab, codec = backend(
        args.base_model,
        args.weights,
        device,
        torch.bfloat16 if device.type == "cuda" else torch.float32,
    )
    model.to(device).eval()
    vision = VisionMetrics(args.fid_weights, args.dreamsim_cache)
    rows, settings = [], {}
    with tempfile.TemporaryDirectory(dir=args.output, prefix=".evaluation-") as work:
        work = Path(work)
        for (domain, setting), group in groupby(
            sorted(episodes, key=setting_key), key=setting_key
        ):
            count = 0
            for ep in group:
                tmp = work / ep.task / ep.id
                tmp.mkdir(parents=True)
                start = start_frame(ep, args.start)
                ref = reference_window(
                    ep, start, reference_errors.get((ep.task, ep.id))
                )
                end = ref.endpoint
                metadata_error = None
                try:
                    meta = evaluation_metadata(ep, start, args.reference_root)
                    if ep.task == "navigation":
                        end = navigation_end(ref, meta, start)
                except (OSError, TypeError, ValueError) as exc:
                    metadata_error = str(exc)
                horizon = (
                    end - start if ep.task == "navigation" and end is not None else None
                )
                records = []
                summary = rollout(
                    ep,
                    tmp,
                    model,
                    tok,
                    vocab,
                    codec,
                    cfg,
                    decoding,
                    args,
                    device,
                    records=records,
                    horizon=horizon,
                    save_sequence=visualize,
                )
                plan = (
                    dict(SR=None, SPL=None, reason=metadata_error)
                    if metadata_error
                    else planning(ep, start, ref, records, meta, summary["stop_reason"])
                )
                generated = [tmp / record["observation"] for record in records]
                image_scores = vision.episode(ep, start, ref, generated)
                row = dict(
                    task=ep.task,
                    episode=ep.id,
                    domain=domain,
                    setting=setting or None,
                    start_frame=start,
                    steps=summary["steps"],
                    stop_reason=summary["stop_reason"],
                    planning=plan,
                    imagination=image_scores,
                )
                if judge:
                    row["judge"] = judge.episode(ep, start, records, tmp)
                rows.append(row)
                count += 1
                if not visualize:
                    shutil.rmtree(tmp)
                print(
                    f"{ep.task}/{ep.id}: {summary['steps']} steps, {summary['stop_reason']}",
                    flush=True,
                )
            settings.setdefault(domain, {})[setting or "(missing source)"] = (
                vision.finish(count, bool(setting))
            )
        domains, overall = summarize(rows, settings, bool(judge))
        report = dict(
            split=split,
            task_filter=args.task,
            weights=str(args.weights),
            base_model=str(args.base_model),
            seed=cfg["seed"],
            inference_config=str(args.inference_config)
            if args.inference_config
            else None,
            decoding=vars(decoding),
            image_guidance={
                "text": summary["text_guidance"],
                "image": summary["image_guidance"],
            },
            max_steps=args.max_steps,
            start=args.start,
            visualize=visualize,
            judge_model=args.judge_model if judge else None,
            image_backends={
                "FID": vision.fid_error or "Inception-v3 2048",
                "DreamSim": vision.ds_error or "DreamSim ensemble",
            },
            frame_protocol="Exclude initial context and reference terminal duplicates. Pair actual successor indices for rollout DreamSim. Use each sequence's own endpoint for final metrics. Pool all actual successors separately for rollout FID.",
            aggregation="SR, SPL, DreamSim and judge scores are episode means. FID is averaged equally over settings. Overall weights both domains equally. A missing member leaves value null. available_mean describes the scored subset.",
            domains=domains,
            settings=settings,
            overall=overall,
            episodes=rows,
        )
        staged = work / "metrics.json"
        write_json(staged, report)
        with ExitStack() as rollback:
            if visualize:
                for ep in episodes:
                    dest = args.output / ep.task / ep.id
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    episode_stage = work / ep.task / ep.id
                    episode_stage.rename(dest)
                    rollback.callback(dest.rename, episode_stage)
            report_dir.mkdir(parents=True, exist_ok=True)
            report_path.hardlink_to(staged)
            rollback.pop_all()
    for domain, scores in domains.items():
        fields = [
            f"{metric}={s['value']:.5g}"
            if s["value"] is not None
            else f"{metric}=unavailable({s['scored']}/{s['total']})"
            for metric, s in scores.items()
        ]
        print(domain, " ".join(fields), flush=True)
    for name, reason in (("FID", vision.fid_error), ("DreamSim", vision.ds_error)):
        if reason:
            print(f"{name}: {reason}", flush=True)
    print(f"Metrics: {report_path}", flush=True)


if __name__ == "__main__":
    main()
