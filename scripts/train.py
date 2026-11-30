"""Two-stage RecWM training on image trajectories."""

import argparse
import fcntl
import hashlib
import math
import os
import random
import tempfile
import warnings
from contextlib import nullcontext
from functools import partial
from itertools import chain
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullOptimStateDictConfig,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel

from recwm.imaging import geometry
from recwm.lumina.configuration_llada import ActivationCheckpointingStrategy
from recwm.lumina.modeling_llada import LLaDABlock
from recwm.masking import mask_transition, region_loss
from recwm.runtime import (
    VQ_FINGERPRINT_VERSION,
    backend,
    config_from,
    file_digest,
    legacy_vq_extras,
    prompt_fingerprint,
    signature,
    training_config,
    verify_vq_fingerprint,
    vq_fingerprint_version,
    vq_fingerprints,
)
from recwm.sequence import build_layout
from scripts.data import load_episodes
from scripts.prompt_builder import TASK_HEADER, context_indices, task_prompt


def stage1_weights(cfg):
    mix = cfg.get("stage1_mix", {"forward": 1, "reverse": 1})
    if not isinstance(mix, dict) or set(mix) != {"forward", "reverse"}:
        raise ValueError("stage1_mix must specify forward and reverse weights")
    forward, reverse = mix["forward"], mix["reverse"]
    if any(type(w) is not int or w < 0 for w in (forward, reverse)):
        raise ValueError("stage1_mix weights must be nonnegative integers")
    divisor = math.gcd(forward, reverse)
    if divisor == 0:
        raise ValueError("At least one stage1_mix weight must be positive")
    return forward // divisor, reverse // divisor


def schedule(count, stage, epoch, seed, mix=(1, 1), *, cumulative_mix=True, world=1):
    order = list(range(count))
    if stage != 1:
        scheduled = [(i, "joint") for i in order]
    else:
        forward, reverse = mix
        total = forward + reverse
        prior_slots = 2 * count * epoch if cumulative_mix else 0
        remainder = (total // 2 + prior_slots * forward) % total
        scheduled = []
        for i in order:
            for _ in range(2):
                take_forward, remainder = divmod(remainder + forward, total)
                scheduled.append((i, "forward" if take_forward else "reverse"))
    if scheduled:
        scheduled += [
            scheduled[i % len(scheduled)] for i in range((-len(scheduled)) % world)
        ]
    random.Random(seed + epoch + stage - 1).shuffle(scheduled)
    return scheduled


def mask_seed(seed, stage, index, mode, epoch=0):
    item = 2 * index + (mode == "reverse") if stage == 1 else index
    key = f"{seed}:stage{stage}:{item}"
    if epoch > 0:
        key += f":epoch{epoch}"
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:8], "little")


def state_context(model, saving):
    if not isinstance(model, FSDP):
        return nullcontext()
    offload = model.compute_device.type != "cpu"
    return FSDP.state_dict_type(
        model,
        StateDictType.FULL_STATE_DICT,
        FullStateDictConfig(offload_to_cpu=offload, rank0_only=saving),
        FullOptimStateDictConfig(offload_to_cpu=offload, rank0_only=saving),
    )


def bare(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def model_inputs(base, weights):
    files = [weights / "config.json", weights / "tokenizer.json"]
    for name in ("recwm.json", "model.safetensors.index.json"):
        if (weights / name).is_file():
            files.append(weights / name)
    digests, vq_digest = vq_fingerprints(base)
    digests.update({path.name: file_digest(path).hex() for path in files})
    return digests, vq_digest


def _uses_legacy_history(*, recent=4, include_initial=True):
    return type(recent) is int and recent == 4 and include_initial is True


def _run_components(episodes, cfg, stage, epochs, world):
    corpus = []
    frame_bytes = hashlib.sha256()
    ranges = cfg.get("navigation_step_ranges_m", {})
    navigation_sources = set()
    for ep in episodes:
        corpus.append(
            (
                ep.task,
                ep.id,
                ep.instruction,
                [p.name for p in ep.frames],
                [
                    (t.current_index, t.next_index, t.action, t.reasoning)
                    for t in ep.transitions
                ],
            )
        )
        if ep.task == "navigation" and ep.source in ranges:
            corpus[-1] += (ep.source,)
            navigation_sources.add(ep.source)
        for frame in ep.frames:
            frame_bytes.update(file_digest(frame))
    stage_cfg = dict(cfg)
    stage_cfg.pop("stage1_mix", None)
    if stage == 1:
        forward, reverse = stage1_weights(cfg)
        if forward != reverse:
            stage_cfg["stage1_mix"] = {"forward": forward, "reverse": reverse}
    setup = dict(
        config=stage_cfg, stage=stage, epochs=epochs, world=world,
        data=signature(corpus),
    )
    mix = stage_cfg.get("stage1_mix")
    if mix and epochs > 1:
        slots_per_epoch = 2 * sum(len(ep.transitions) for ep in episodes)
        if slots_per_epoch % sum(mix.values()):
            setup["stage1_mix_schedule"] = "cumulative"
    prompts = {task: task_prompt(task) for task in {ep.task for ep in episodes}}
    if navigation_sources:
        prompts["navigation_sources"] = {
            source: task_prompt("navigation", source=source, step_ranges=ranges)
            for source in sorted(navigation_sources)
        }
    return setup, dict(frames=frame_bytes.hexdigest(), header=TASK_HEADER, prompts=prompts)


def _fingerprints_for_inputs(setup, evidence, inputs):
    setup = dict(setup, model_inputs=inputs)
    setup_digest = signature(setup)
    current = signature(dict(evidence, setup=setup_digest))
    cfg = setup["config"]
    legacy = ()
    if _uses_legacy_history(**cfg.get("history", {})):
        legacy = (setup_digest,)
        if "history" in cfg:
            old_cfg = {k: v for k, v in cfg.items() if k != "history"}
            legacy += (signature({**setup, "config": old_cfg}),)
    return current, legacy


def run_fingerprints(episodes, inputs, cfg, stage, epochs, world):
    setup, evidence = _run_components(episodes, cfg, stage, epochs, world)
    return _fingerprints_for_inputs(setup, evidence, inputs)


def verify_fingerprint(stored, current, legacy=None, *, legacy_vq=()):
    for strong, weak in chain([(current, legacy)], legacy_vq):
        if stored == strong:
            return
        if isinstance(weak, str):
            weak = (weak,)
        if weak and stored in weak:
            warnings.warn(
                "Legacy checkpoint: original frame bytes and prompts cannot be verified.",
                RuntimeWarning, stacklevel=2,
            )
            return
    raise ValueError(
        "The checkpoint was created with different data, configuration, VQ files or world size. "
        "For a legacy resume, restore the original VQ directory including its unused variants."
    )


def write_resume(path, model, optimizer, update, fingerprint, rank):
    with state_context(model, True):
        state = bare(model).state_dict()
        optim = (
            FSDP.optim_state_dict(model, optimizer)
            if isinstance(model, FSDP)
            else optimizer.state_dict()
        )
        if rank == 0:
            temp = path.with_name(".resume.pending")
            try:
                with temp.open("wb") as stream:
                    torch.save(
                        dict(
                            model=state,
                            optimizer=optim,
                            updates=update,
                            fingerprint=fingerprint,
                            vq_fingerprint_version=VQ_FINGERPRINT_VERSION,
                        ),
                        stream,
                    )
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp, path)
                directory = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory)
                finally:
                    os.close(directory)
            finally:
                temp.unlink(missing_ok=True)
    if dist.is_initialized():
        dist.barrier()


def load_optimizer(model, optimizer, state):
    if isinstance(model, FSDP):
        state = FSDP.optim_state_dict_to_load(model, optimizer, state)
    optimizer.load_state_dict(state)


def _read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def _verify_resume(metadata, fingerprint, legacy_fingerprint, legacy_vq):
    if vq_fingerprint_version(metadata) == VQ_FINGERPRINT_VERSION:
        verify_fingerprint(metadata["fingerprint"], fingerprint)
    else:
        verify_fingerprint(metadata["fingerprint"], fingerprint, legacy_fingerprint, legacy_vq=legacy_vq)


def restore(path, model, optimizer, fingerprint, legacy_fingerprint=None, *, legacy_vq=()):
    checkpoint = _read_checkpoint(path)
    _verify_resume(checkpoint, fingerprint, legacy_fingerprint, legacy_vq)
    with state_context(model, False):
        bare(model).load_state_dict(checkpoint["model"])
        load_optimizer(model, optimizer, checkpoint["optimizer"])
    return int(checkpoint["updates"])


def carry_stage1_optimizer(path, export_metadata, model, optimizer):
    """Continue AdamW from the last Stage 1 update while using Stage 2 hyperparameters."""
    if not path.is_file():
        raise FileNotFoundError(f"Stage 1 optimizer state is required at {path}")
    checkpoint = _read_checkpoint(path)
    expected = export_metadata.get("optimizer_fingerprint", export_metadata["fingerprint"])
    if checkpoint["fingerprint"] != expected or checkpoint["updates"] != export_metadata["updates"]:
        raise ValueError("Stage 1 optimizer state does not match the completed Stage 1 export")
    settings = [
        {k: v for k, v in group.items() if k != "params"} for group in optimizer.param_groups
    ]
    with state_context(model, False):
        load_optimizer(model, optimizer, checkpoint["optimizer"])
    for group, values in zip(optimizer.param_groups, settings, strict=True):
        group.update(values)


def export(directory, model, tokenizer, metadata, rank):
    import json
    import shutil

    with state_context(model, True):
        state = bare(model).state_dict()
        if rank == 0:
            tmp = Path(tempfile.mkdtemp(prefix=".export-", dir=directory.parent))
            try:
                native = (
                    model.module
                    if isinstance(model, (FSDP, DistributedDataParallel))
                    else model
                )
                native.config._name_or_path = ""
                if hasattr(native.config, "auto_map"):
                    del native.config.auto_map
                native.save_pretrained(tmp, state_dict=state, safe_serialization=True)
                tokenizer.save_pretrained(tmp)
                (tmp / "recwm.json").write_text(json.dumps(metadata, indent=2) + "\n")
                tmp.rename(directory)
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp)
    if dist.is_initialized():
        dist.barrier()


def train(args):
    cfg = training_config(args.config)
    rank = int(os.environ.get("RANK", 0))
    size = int(os.environ.get("WORLD_SIZE", 1))
    use_cuda = args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    )
    device = (
        torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
        if use_cuda
        else torch.device("cpu")
    )
    if use_cuda:
        torch.cuda.set_device(device)
    if size > 1:
        dist.init_process_group("nccl" if use_cuda else "gloo")
    run = Path(args.output or f"weights/stage{args.stage}")
    run.mkdir(parents=True, exist_ok=True)
    lock = None
    try:
        if rank == 0:
            lock = (run / ".train.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if size > 1:
            dist.barrier()
        train_locked(args, cfg, device, rank, size, run)
    finally:
        if lock is not None:
            lock.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def train_locked(args, cfg, device, rank, world, run):
    mix = stage1_weights(cfg) if args.stage == 1 else (1, 1)
    carry = getattr(args, "carry_stage1_optimizer", False)
    if carry and args.stage != 2:
        raise ValueError("--carry-stage1-optimizer applies only to Stage 2")
    epochs = cfg["epochs"] if args.epochs is None else args.epochs
    period = cfg["save_every_updates"] if args.save_every is None else args.save_every
    if (
        epochs < 1
        or period < 1
        or (args.pause_after is not None and args.pause_after < 1)
    ):
        raise ValueError("Epochs, save interval and pause point must be positive")
    weights = (
        Path(args.base_model)
        if args.stage == 1
        else Path(args.init or "weights/stage1/final")
    )
    if args.stage == 2:
        stage1 = config_from(weights / "recwm.json")
        if stage1["stage"] != 1:
            raise ValueError("Stage 2 requires a completed Stage 1 export")
    episodes = load_episodes(args.data, args.split, require_terminal=True)
    rows = [(ep, tr) for ep in episodes for tr in ep.transitions]
    if not rows:
        raise ValueError("The training split contains no annotated transitions")
    updates_per_epoch = math.ceil(len(rows) * (2 if args.stage == 1 else 1) / world)
    total = epochs * updates_per_epoch
    shared = [None]
    if rank == 0:
        inputs, codec_fingerprint = model_inputs(Path(args.base_model), weights)
        if carry:
            inputs["optimizer_init"] = "stage1"
        shared[0] = inputs, codec_fingerprint, _run_components(episodes, cfg, args.stage, epochs, world)
    if world > 1:
        dist.broadcast_object_list(shared, src=0, device=device)
    inputs, codec_fingerprint, (setup, evidence) = shared[0]
    fingerprint, legacy_fingerprint = _fingerprints_for_inputs(setup, evidence, inputs)

    def legacy_vq_runs():
        selected = {k: v for k, v in inputs.items() if k.startswith(("vqvae/", "./"))}
        for extras in legacy_vq_extras(args.base_model, selected):
            yield _fingerprints_for_inputs(setup, evidence, inputs | extras)

    statefile, final = run / "resume.pt", run / "final"
    if args.resume and "stage1_mix_schedule" in setup and (final.exists() or statefile.is_file()):
        saved_fingerprint = (
            config_from(final / "recwm.json")["fingerprint"]
            if final.exists() else _read_checkpoint(statefile)["fingerprint"]
        )
        if saved_fingerprint != fingerprint:
            # Older weighted runs restarted their rounding at every epoch.
            setup.pop("stage1_mix_schedule")
            fingerprint, legacy_fingerprint = _fingerprints_for_inputs(setup, evidence, inputs)
    if final.exists():
        if args.resume:
            if args.stage == 2:
                verify_vq_fingerprint(args.base_model, stage1, codec_fingerprint)
            metadata = config_from(final / "recwm.json")
            if "vq_fingerprint" in metadata or "vq_fingerprint_version" in metadata:
                verify_vq_fingerprint(args.base_model, metadata, codec_fingerprint)
            _verify_resume(metadata, fingerprint, legacy_fingerprint, legacy_vq_runs())
            if rank == 0:
                print(f"Stage {args.stage} is complete: {final}")
            return
        raise FileExistsError(f"Output already contains a final export: {final}")
    if statefile.exists() != args.resume:
        raise ValueError(
            "Use --resume for an existing checkpoint and a fresh directory for a fresh run"
        )
    torch.manual_seed(cfg["seed"])
    native, tok, vocab, codec = backend(
        args.base_model, weights, device, torch.float32, vq_digest=codec_fingerprint
    )
    native.model.set_activation_checkpointing(
        ActivationCheckpointingStrategy.whole_layer
    )
    if device.type == "cuda" and world > 1:
        model = FSDP(
            native,
            device_id=device,
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            ),
            auto_wrap_policy=partial(
                transformer_auto_wrap_policy, transformer_layer_cls={LLaDABlock}
            ),
            use_orig_params=True,
        )
    elif world > 1:
        model = DistributedDataParallel(native.to(device))
    else:
        model = native.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        betas=tuple(cfg["betas"]),
        weight_decay=cfg["weight_decay"],
    )
    done = 0
    optimizer_link = {}
    if args.resume:
        done = restore(
            statefile, model, optimizer, fingerprint, legacy_fingerprint, legacy_vq=legacy_vq_runs()
        )
        if done == total:
            restored_fingerprint = _read_checkpoint(statefile)["fingerprint"]
            if restored_fingerprint != fingerprint:
                optimizer_link["optimizer_fingerprint"] = restored_fingerprint
    if carry and not args.resume:
        carry_stage1_optimizer(weights.parent / "resume.pt", stage1, model, optimizer)
    if not 0 <= done <= total:
        raise ValueError("Checkpoint cursor is outside the schedule")
    if args.pause_after is not None and args.pause_after <= done < total:
        return
    for epoch in range(done // updates_per_epoch, epochs):
        order = schedule(
            len(rows), args.stage, epoch, cfg["seed"], mix,
            cumulative_mix="stage1_mix_schedule" in setup,
            world=world,
        )
        for batch in range(done % updates_per_epoch, updates_per_epoch):
            start = batch * world
            active = min(world, len(order) - start)
            index, mode = order[start + min(rank, active - 1)]
            episode, transition = rows[index]
            seed = mask_seed(cfg["seed"], args.stage, index, mode, epoch=epoch)
            h, w = geometry(episode.task, cfg)
            indices = context_indices(transition.current_index, **cfg.get("history", {}))
            history = [
                codec.encode_file(episode.frames[i], h, w) for i in indices
            ]
            layout = build_layout(
                episode.task,
                episode.instruction,
                history,
                tok,
                vocab,
                cfg,
                source=episode.source,
                reasoning=transition.reasoning,
                action=transition.action,
                next_image=codec.encode_file(
                    episode.frames[transition.next_index], h, w
                ),
            )
            masked = mask_transition(
                layout, mode, vocab.mask, random.Random(seed), cfg["beta_min"]
            )
            ids, labels, regions = [
                torch.tensor([v], device=device)
                for v in (masked.ids, masked.labels, masked.regions)
            ]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(input_ids=ids, use_cache=False).logits
                loss = region_loss(logits, labels, regions)
                loss = loss * (world / active if rank < active else 0.0)
            loss.backward()
            norm = (
                model.clip_grad_norm_(4.0)
                if isinstance(model, FSDP)
                else torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            )
            if not torch.isfinite(norm) or not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Nonfinite loss or gradient at update {done + 1}"
                )
            optimizer.step()
            done += 1
            if done == 1 or done % 25 == 0 or done == total:
                reported = loss.detach()
                if world > 1:
                    reported = reported.clone()
                    dist.reduce(reported, dst=0)
                if rank == 0:
                    print(
                        f"stage={args.stage} update={done}/{total} loss={reported.item() / world:.5f}",
                        flush=True,
                    )
            pause = (
                args.pause_after is not None
                and done >= args.pause_after
                and done < total
            )
            if done % period == 0 or done == total or pause:
                write_resume(statefile, model, optimizer, done, fingerprint, rank)
            if pause:
                return
    export(
        final,
        model,
        tok,
        dict(
            stage=args.stage,
            updates=done,
            fingerprint=fingerprint,
            vq_fingerprint=codec_fingerprint,
            vq_fingerprint_version=VQ_FINGERPRINT_VERSION,
            prompt_fingerprint=prompt_fingerprint(),
            optimizer_init="stage1" if carry else "fresh",
            config=setup["config"],
            action_ids=vocab.action_ids,
            **optimizer_link,
        ),
        rank,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--base-model", default="weights/Lumina-DiMOO")
    p.add_argument("--init", help="Stage 1 final export for Stage 2")
    p.add_argument("--carry-stage1-optimizer", action="store_true",
                   help="Start Stage 2 with AdamW moments from the matching Stage 1 resume.pt")
    p.add_argument("--data", default="data/recwm")
    p.add_argument("--split", default="train")
    p.add_argument("--config", default="cfg/train.json")
    p.add_argument("--output")
    p.add_argument("--epochs", type=int)
    p.add_argument(
        "--save-every", type=int, help="Optimizer updates between recovery saves"
    )
    p.add_argument(
        "--pause-after", type=int, help="Save and pause at this absolute update"
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train(p.parse_args())


if __name__ == "__main__":
    main()
