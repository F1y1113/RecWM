import hashlib
import json
import re
import warnings
from pathlib import Path

from diffusers.utils import SAFE_WEIGHTS_INDEX_NAME, SAFETENSORS_WEIGHTS_NAME, WEIGHTS_NAME

from scripts.prompt_builder import DOMAINS, TASK_HEADER

from .imaging import ImageCodec, vq_checkpoint
from .lumina.modeling_llada import LLaDAModelLM
from .vocabulary import native_tokenizer


VQ_FINGERPRINT_VERSION = 2
# Alpha-VLLM/Lumina-DiMOO, revision f014549e17679e41b119959754cdd9320af9bdc8.
# The weight digests are the Hub's SHA-256 LFS object IDs.
_OFFICIAL_VQ = {
    "vqvae/config.json": "f543c65e38300b098436a93d7b2c9e8246b47b3e9be8e0e6e37a5a5c6a050161",
    "vqvae/diffusion_pytorch_model.safetensors": "1241a5c88b635af4f8cfb268e388ccaa70f55a458a473d68943e5c28d7b7f762",
}
_OFFICIAL_FP16_SHA256 = "62ac839c4caebd5221d3c69a26ae76c057a2bb5b34ac59acec2e48ce4b9ae0a8"


def config_from(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inference_config(exported_config, override=None):
    defaults = config_from(Path(__file__).resolve().parents[1] / "cfg" / "inference.json")
    changes = config_from(override) if override is not None else {}
    if not isinstance(changes, dict) or set(changes) - set(defaults):
        raise ValueError("Expected decoding or image_guidance in the inference configuration")
    return {
        group: values | exported_config.get(group, {}) | changes.get(group, {})
        for group, values in defaults.items()
    }


def training_config(path):
    cfg = config_from(path)
    sibling = Path(path).with_name("inference.json")
    if sibling.is_file() and not any(k in cfg for k in ("decoding", "image_guidance")):
        settings = inference_config(cfg, sibling)
    else:
        settings = inference_config(cfg)
    return cfg | settings


def signature(data):
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def prompt_fingerprint():
    return signature({"task_header": TASK_HEADER, "domains": DOMAINS})


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.digest()


def _vq_files(base):
    config = base / "vqvae/config.json"
    if not config.is_file():
        config = base / "config.json"
    checkpoint = vq_checkpoint(base)
    files = {config, checkpoint}
    if checkpoint.name.endswith(".index.json"):
        weight_map = config_from(checkpoint).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Missing or empty weight_map in {checkpoint}")
        for name in weight_map.values():
            if not isinstance(name, str) or not name:
                raise ValueError(f"Invalid shard path in {checkpoint}")
            shard = Path(name)
            if shard.is_absolute() or ".." in shard.parts:
                raise ValueError(f"Invalid shard path in {checkpoint}")
            files.add(checkpoint.parent / shard)
    return files


def vq_fingerprints(base_dir):
    """Hash the config, selected checkpoint and every shard named by its index."""
    base = Path(base_dir)
    digests = {}
    for path in sorted(_vq_files(base)):
        name = path.relative_to(base).as_posix()
        # Unprefixed root filenames already identify backbone inputs in resume hashes.
        key = f"./{name}" if path.parent == base else name
        digests[key] = file_digest(path).hex()
    return digests, signature(digests)


def legacy_vq_extras(base_dir, selected):
    if selected == _OFFICIAL_VQ:
        yield {"vqvae/diffusion_pytorch_model.fp16.safetensors": _OFFICIAL_FP16_SHA256}

    base = Path(base_dir)
    directory = base / "vqvae"
    old = {f"vqvae/{p.name}" for p in directory.glob("*.safetensors")}
    old.add("vqvae/config.json")
    index = directory / SAFE_WEIGHTS_INDEX_NAME
    if index.is_file():
        old.add(f"vqvae/{index.name}")
    elif not (directory / SAFETENSORS_WEIGHTS_NAME).is_file():
        old.add(f"vqvae/{WEIGHTS_NAME}")
    # Old hashes omitted root overrides and shards outside the top-level glob.
    if selected.keys() < old:
        yield {name: file_digest(base / name).hex() for name in sorted(old - selected.keys())}


def vq_fingerprint_version(metadata):
    version = metadata.get("vq_fingerprint_version", 1)
    if type(version) is not int or version not in (1, VQ_FINGERPRINT_VERSION):
        raise ValueError(f"Unsupported VQ fingerprint version: {version}")
    return version


def verify_vq_fingerprint(base_dir, metadata, computed=None):
    if "vq_fingerprint" not in metadata and "vq_fingerprint_version" not in metadata:
        warnings.warn(
            "Legacy export: the original VQ codec cannot be verified.",
            RuntimeWarning,
            stacklevel=2,
        )
        return
    expected = metadata.get("vq_fingerprint")
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("The checkpoint has a missing or invalid SHA-256 VQ fingerprint.")
    version = vq_fingerprint_version(metadata)
    message = "The checkpoint requires the same frozen VQ codec used in training."
    selected, actual = vq_fingerprints(base_dir)
    if computed is not None and computed != actual:
        raise ValueError(message + " The precomputed digest differs from the local files.")
    if actual == expected:
        return
    if version == 1:
        for extras in legacy_vq_extras(base_dir, selected):
            if signature(selected | extras) == expected:
                return
        message += (
            " Restore the original VQ directory, including its unused variants, to verify the legacy digest."
        )
    raise ValueError(message)


def backend(base_dir, model_dir, device, dtype, *, vq_digest=None):
    base, weights = Path(base_dir), Path(model_dir)
    for path in (base, weights):
        if not path.is_dir():
            raise FileNotFoundError(f"Missing model directory: {path}")
    manifest = weights / "recwm.json"
    metadata = config_from(manifest) if manifest.is_file() else None
    if metadata is not None:
        expected = metadata.get("prompt_fingerprint")
        if expected is not None and expected != prompt_fingerprint():
            raise ValueError("The checkpoint uses different system prompts or action spaces")
        verify_vq_fingerprint(base, metadata, vq_digest)
    elif vq_digest is not None and vq_fingerprints(base)[1] != vq_digest:
        raise ValueError("The local VQ files differ from the frozen codec in the run fingerprint.")
    codec = ImageCodec(base, device)
    tokenizer, vocab = native_tokenizer(weights, codec.count)
    if metadata is not None and metadata["action_ids"] != vocab.action_ids:
        raise ValueError(
            "The checkpoint's action vocabulary differs from its tokenizer"
        )
    model, info = LLaDAModelLM.from_pretrained(
        str(weights),
        torch_dtype=dtype,
        use_safetensors=True,
        local_files_only=True,
        output_loading_info=True,
        low_cpu_mem_usage=True,
    )
    for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(k):
            raise ValueError(
                f"Backbone weights do not match the architecture ({k}): {info[k][:3]}"
            )
    if model.config.vocab_size != vocab.image_start + vocab.image_count:
        raise ValueError(
            "Tokenizer, backbone and image codebook have different vocabulary sizes"
        )
    return model, tokenizer, vocab, codec
