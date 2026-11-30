from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from diffusers import VQModel
from diffusers.utils import (
    SAFE_WEIGHTS_INDEX_NAME,
    SAFETENSORS_WEIGHTS_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
)
from PIL import Image

from .sequence import Grid


def vq_checkpoint(base_model):
    """Resolve the local checkpoint in Diffusers 0.32's default loading order."""
    base = Path(base_model)
    folder = base / "vqvae"
    candidates = (
        folder / SAFE_WEIGHTS_INDEX_NAME,
        base / SAFETENSORS_WEIGHTS_NAME,
        folder / SAFETENSORS_WEIGHTS_NAME,
        base / WEIGHTS_NAME,
        folder / WEIGHTS_NAME,
        folder / WEIGHTS_INDEX_NAME,
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"No default VQ checkpoint found in {base} or {folder}")


class ImageCodec:
    def __init__(self, base_model, device):
        checkpoint = vq_checkpoint(base_model)
        # Diffusers needs an explicit binary loader for sharded .bin weights.
        use_safetensors = {WEIGHTS_NAME: None, WEIGHTS_INDEX_NAME: False}.get(checkpoint.name, True)
        self.model = (
            VQModel.from_pretrained(
                str(base_model), subfolder="vqvae", local_files_only=True,
                use_safetensors=use_safetensors,
            )
            .to(device)
            .eval()
        )
        self.model.requires_grad_(False)
        self.device = device
        self.stride = 2 ** (len(self.model.config.block_out_channels) - 1)
        self.count = self.model.config.num_vq_embeddings

    @lru_cache(maxsize=64)
    def encode_file(self, path, height, width):
        with Image.open(Path(path)) as image:
            return self.encode(image, height, width)

    @torch.no_grad()
    def encode(self, image, height, width):
        if height % self.stride or width % self.stride:
            raise ValueError("Image dimensions must be multiples of the VQ stride")
        picture = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
        tensor = (
            torch.from_numpy(np.array(picture))
            .permute(2, 0, 1)[None]
            .to(device=self.device, dtype=torch.float32)
            / 255
        )
        latent = self.model.encode(tensor).latents
        codes = self.model.quantize(latent)[2][2].reshape(-1).cpu().tolist()
        return Grid(latent.shape[-2], latent.shape[-1], tuple(codes))

    @torch.no_grad()
    def render(self, grid):
        codes = torch.tensor(grid.codes, device=self.device).reshape(
            1, grid.rows, grid.cols
        )
        recon = self.model.decode(
            codes,
            force_not_quantize=True,
            shape=(1, grid.rows, grid.cols, self.model.config.latent_channels),
        ).sample
        pixels = (
            (recon[0].clamp(0, 1).permute(1, 2, 0) * 255).round().byte().cpu().numpy()
        )
        return Image.fromarray(pixels)


def geometry(task, cfg):
    key = task if task in ("maze", "frozenlake", "navigation") else "minibehavior"
    return tuple(cfg["geometry"][key])
