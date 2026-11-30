"""Final and rollout metrics against original recorded successor observations.

FID pools all examples per environment/view or navigation source. DreamSim
uses existing same-time pairs and separately compares the two endpoints.
"""

import math
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from huggingface_hub.constants import HF_HUB_OFFLINE
from PIL import Image

METRICS_DIR = Path("weights/metrics")
FID_FILENAME = "weights-inception-2015-12-05-6726825d.pth"
FID_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
DREAMSIM_FILES = (
    "dino_vitb16_pretrain.pth",
    "open_clip_vitb16_pretrain.pth.tar",
    "clip_vitb16_pretrain.pth.tar",
    "ensemble_lora/adapter_config.json",
    "facebookresearch_dino_main/hubconf.py",
    "checkpoints/dino_vitbase16_pretrain.pth",
)


def load_inception(path):
    if not find_spec("torchmetrics") or not find_spec("torch_fidelity"):
        raise ImportError(
            "Install torchmetrics and torch-fidelity from requirements.txt"
        )
    from torchmetrics.image.fid import NoTrainInceptionV3

    inception = None
    if path is None:
        path = METRICS_DIR / FID_FILENAME
        if not path.is_file():
            path = Path(torch.hub.get_dir()) / "checkpoints" / FID_FILENAME
            if not path.is_file() and not HF_HUB_OFFLINE:
                # torch-fidelity fills this Torch Hub checkpoint on first use.
                inception = NoTrainInceptionV3("inception-v3-compat", ["2048"], None)
    if not path.is_file():
        raise FileNotFoundError(f"Missing local Inception weights: {path}")

    digest = sha256()
    with path.open("rb") as weights:
        for block in iter(lambda: weights.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != FID_SHA256:
        raise ValueError(
            "Inception checkpoint differs from the torch-fidelity reference weights"
        )
    if inception is None:
        inception = NoTrainInceptionV3("inception-v3-compat", ["2048"], str(path))
    return inception.eval()


def load_dreamsim(path):
    if not find_spec("dreamsim"):
        raise ImportError("Install DreamSim from requirements.txt")
    local_only = path is not None or HF_HUB_OFFLINE
    if path is None:
        path = METRICS_DIR / "dreamsim"
    missing = [name for name in DREAMSIM_FILES if not (path / name).is_file()]
    if not any(
        (path / "ensemble_lora" / name).is_file()
        for name in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        missing.append("ensemble_lora/adapter_model.safetensors or adapter_model.bin")
    if missing and local_only:
        raise FileNotFoundError(
            f"Incomplete local DreamSim ensemble cache {path}: {', '.join(missing)}"
        )
    from dreamsim import dreamsim

    hub_dir = torch.hub.get_dir()
    try:
        return dreamsim(
            pretrained=True,
            device="cpu",
            cache_dir=str(path.resolve()),
            dreamsim_type="ensemble",
        )
    finally:
        # DreamSim redirects Torch Hub to its DINO cache during construction.
        torch.hub.set_dir(hub_dir)


def optional_model(load, path):
    try:
        with torch.random.fork_rng(devices=[]):
            return load(path), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def fid_distance(generated, real):
    """Exact sample-covariance FID, including singular small-cohort covariances."""
    x, y = torch.cat(generated).double(), torch.cat(real).double()
    if min(len(x), len(y)) < 2:
        raise ValueError(
            "FID requires at least two generated and two reference observations"
        )
    mx, my = x.mean(0), y.mean(0)
    if max(len(x), len(y)) <= 256:
        # tr(sqrt(Cx Cy)) is the nuclear norm of the centered sample cross
        # product. This avoids a 2048-square eigensystem on small test sets.
        a = (x - mx) / math.sqrt(len(x) - 1)
        b = (y - my) / math.sqrt(len(y) - 1)
        result = (mx - my).square().sum() + a.square().sum() + b.square().sum()
        result -= 2 * torch.linalg.svdvals(a @ b.T).sum()
    else:
        from torchmetrics.image.fid import _compute_fid

        result = _compute_fid(mx, torch.cov(x.T), my, torch.cov(y.T))
    value = float(result)
    if not math.isfinite(value):
        raise ValueError("Non-finite FID")
    if value < -1e-5:
        raise ValueError("Invalid negative FID from covariance calculation")
    return max(0.0, value)


class VisionMetrics:
    def __init__(self, fid_weights, dreamsim_cache, batch_size=4):
        self.fid_weights, self.dreamsim_cache = fid_weights, dreamsim_cache
        self.inception = self.dreamsim = None
        self.fid_error = self.ds_error = "No verified reference images evaluated"
        self.initialized = False
        self.batch_size = batch_size
        self.reset()

    def reset(self):
        # Only the current setting's features survive between episodes.
        self.pools = {name: ([], []) for name in ("final_FID", "rollout_FID")}

    @torch.inference_mode()
    def features(self, paths, *, dream):
        chunks = []
        for i in range(0, len(paths), self.batch_size):
            batch = []
            for path in paths[i : i + self.batch_size]:
                with Image.open(path) as source:
                    rgb = source.convert("RGB")
                    if dream:
                        batch.append(self.dreamsim[1](rgb))
                    else:
                        pixels = np.array(
                            rgb.resize((299, 299), Image.Resampling.BICUBIC)
                        )
                        batch.append(torch.from_numpy(pixels).permute(2, 0, 1))
            feats = (
                self.dreamsim[0].embed(torch.cat(batch))
                if dream
                else self.inception(torch.stack(batch))
            )
            if (
                feats.ndim != 2
                or len(feats) != len(batch)
                or not torch.isfinite(feats).all()
            ):
                raise ValueError("Invalid perceptual features")
            chunks.append(feats.cpu())
        return torch.cat(chunks)

    def episode(self, ep, start, ref, generated):
        row = dict(
            generated_frames=len(generated),
            reference_frames=None,
            matched_frames=0,
            final_DreamSim=None,
            rollout_DreamSim=None,
        )
        if ref.endpoint is None or not generated:
            row["reason"] = ref.reason or "No generated successor observation"
            return row
        if not self.initialized:
            self.inception, self.fid_error = optional_model(
                load_inception, self.fid_weights
            )
            self.dreamsim, self.ds_error = optional_model(
                load_dreamsim, self.dreamsim_cache
            )
            self.initialized = True
        real = ep.frames[start + 1 : ref.endpoint + 1]
        paired = min(len(generated), len(real))
        row.update(
            reference_frames=len(real),
            matched_frames=paired,
            final_generated_index=start + len(generated),
            final_reference_index=ref.endpoint,
        )
        if self.inception is not None:
            try:
                fake = self.features(generated, dream=False)
                true = self.features(real or [ep.frames[ref.endpoint]], dream=False)
                self.pools["final_FID"][0].append(fake[-1:])
                self.pools["final_FID"][1].append(true[-1:])
                if real:
                    self.pools["rollout_FID"][0].append(fake)
                    self.pools["rollout_FID"][1].append(true)
            except (OSError, ValueError, RuntimeError) as exc:
                row["FID_reason"] = str(exc)
        if self.dreamsim is not None:
            try:
                pred_paths = list(dict.fromkeys([*generated[:paired], generated[-1]]))
                real_paths = list(
                    dict.fromkeys([*real[:paired], ep.frames[ref.endpoint]])
                )
                pred = dict(zip(pred_paths, self.features(pred_paths, dream=True)))
                gt = dict(zip(real_paths, self.features(real_paths, dream=True)))

                def distance(a, b):
                    return float(
                        1
                        - torch.cosine_similarity(
                            pred[a].double(), gt[b].double(), dim=0
                        )
                    )

                row["final_DreamSim"] = distance(generated[-1], ep.frames[ref.endpoint])
                if paired:
                    row["rollout_DreamSim"] = fmean(
                        distance(a, b) for a, b in zip(generated, real)
                    )
                else:
                    row["rollout_DreamSim_reason"] = "No aligned reference successors"
            except (OSError, ValueError, RuntimeError) as exc:
                row["DreamSim_reason"] = str(exc)
        return row

    def finish(self, total, setting_known=True):
        result = {}
        for name, (generated, real) in self.pools.items():
            scored = len(real)
            counts = dict(
                episodes_with_features=scored,
                episodes=total,
                generated_frames=sum(map(len, generated)),
                reference_frames=sum(map(len, real)),
            )
            reason = self.fid_error
            if not setting_known:
                reason = "Missing navigation source for setting-level FID"
            elif not reason and not scored:
                reason = "No eligible generated/reference frame sets"
            value = None
            if not reason:
                try:
                    value = fid_distance(generated, real)
                except (ValueError, RuntimeError) as exc:
                    reason = str(exc)
            if not reason and scored < total:
                reason = (
                    "Incomplete generated/reference frame sets for the selected cohort"
                )
            result[name] = dict(
                counts,
                value=value if scored == total else None,
                available_value=value,
                reason=reason,
            )
        self.reset()
        return result
