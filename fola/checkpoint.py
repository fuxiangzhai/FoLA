"""Compact adapter checkpoint saving, loading, and integrity verification for FoLA.

Trainable delta parameters (GEN LoRA and ``latent_policy.*``) are stored in FP32.
The fixed ``latent_reasoning_end_embed`` vector is stored in BF16 alongside the
adapter so standalone FoLA checkpoints reproduce results bit-for-bit on top of
official BAGEL-7B-MoT weights.
"""
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.distributed as dist
from safetensors.torch import load_file, save_file

END_EMBED_KEY = "latent_reasoning_end_embed"


def canonical(name: str) -> str:
    return name.replace("_fsdp_wrapped_module.", "").replace("_checkpoint_wrapped_module.", "")


def is_gen_adapter(name: str) -> bool:
    return "_moe_gen" in name and name.endswith((".lora_A", ".lora_B"))


def is_policy_parameter(name: str) -> bool:
    return name.startswith("latent_policy.")


def is_delta_parameter(name: str) -> bool:
    return is_gen_adapter(name) or is_policy_parameter(name)


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tensor_digest(values) -> str:
    h = hashlib.sha256()
    for name, value in sorted(values):
        value = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str((tuple(value.shape), value.dtype)).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def frozen_digest(model: torch.nn.Module) -> str:
    values = [(canonical(n), p) for n, p in model.named_parameters() if not p.requires_grad]
    for module_name, module in model.named_modules():
        for name, value in module._buffers.items():
            if value is not None and name not in module._non_persistent_buffers_set:
                values.append((canonical(f"{module_name}.{name}"), value))
    return tensor_digest(values)


def collect_adapter_state(
    model: torch.nn.Module,
    include_policy: bool = True,
    include_end_embed: bool = False,
) -> Dict[str, torch.Tensor]:
    """Collect FP32 GEN LoRA (+ optional FP32 policy + optional BF16 end_embed)."""
    state: Dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        key = canonical(name)
        if is_gen_adapter(key):
            if param.dtype != torch.float32 or param.ndim != 2:
                raise ValueError(f"Expected FP32 2-D GEN LoRA parameter: {key}")
            state[key] = param.detach().cpu().contiguous().clone()
        elif include_policy and is_policy_parameter(key):
            if param.dtype != torch.float32:
                raise ValueError(f"Expected FP32 latent_policy parameter: {key}")
            state[key] = param.detach().cpu().contiguous().clone()
        elif include_end_embed and key == END_EMBED_KEY:
            state[key] = param.detach().cpu().to(torch.bfloat16).contiguous().clone()
    if not state:
        raise ValueError("No FoLA adapter parameters found to save")
    for name, value in state.items():
        if not torch.isfinite(value.float()).all():
            raise ValueError(f"Non-finite parameter in adapter checkpoint: {name}")
    return state


def resolve_adapter_file(path: Path) -> Path:
    """Accept an adapter .safetensors file, a checkpoint.json / compact_checkpoint.json, or a folder."""
    path = Path(path)
    if path.is_dir():
        for candidate in ("fola_adapter.safetensors", "adapter.safetensors"):
            if (path / candidate).is_file():
                return path / candidate
        raise FileNotFoundError(f"No adapter .safetensors file found in {path}")
    if path.suffix == ".safetensors":
        return path
    if path.suffix == ".json":
        record = json.loads(path.read_text())
        if "adapter_file" not in record:
            raise ValueError(f"Checkpoint metadata missing 'adapter_file': {path}")
        adapter = path.parent / record["adapter_file"]
        if not adapter.is_file():
            raise FileNotFoundError(f"Adapter file missing: {adapter}")
        if "adapter_sha256" in record and digest_file(adapter) != record["adapter_sha256"]:
            raise ValueError(f"Adapter checksum mismatch: {adapter}")
        return adapter
    raise ValueError(f"Unrecognized adapter checkpoint path: {path}")


def load_adapter_weights(
    model: torch.nn.Module,
    checkpoint: Path,
    require_policy: bool = False,
    require_end_embed: bool = False,
) -> Dict[str, str]:
    """Load FoLA (or FoLA-SFT) adapter tensors into ``model`` in-place.

    GEN LoRA and ``latent_policy.*`` tensors are kept in FP32; ``latent_reasoning_end_embed``
    is loaded in BF16.
    """
    adapter_path = resolve_adapter_file(Path(checkpoint))
    state = load_file(str(adapter_path), device="cpu")
    params = {canonical(n): p for n, p in model.named_parameters()}

    has_policy = any(is_policy_parameter(k) for k in state)
    has_end = END_EMBED_KEY in state
    if require_policy and not has_policy:
        raise ValueError(f"Adapter checkpoint does not contain latent_policy weights: {adapter_path}")
    if require_end_embed and not has_end:
        raise ValueError(f"Adapter checkpoint does not contain {END_EMBED_KEY}: {adapter_path}")

    expected_gen = {n for n in params if is_gen_adapter(n)}
    loaded_gen = {k for k in state if is_gen_adapter(k)}
    if loaded_gen != expected_gen:
        missing = sorted(expected_gen - loaded_gen)[:3]
        extra = sorted(loaded_gen - expected_gen)[:3]
        raise ValueError(f"GEN LoRA key mismatch (missing={missing}, unexpected={extra})")

    if has_policy:
        expected_policy = {n for n in params if is_policy_parameter(n)}
        loaded_policy = {k for k in state if is_policy_parameter(k)}
        if loaded_policy != expected_policy:
            raise ValueError("latent_policy key mismatch in adapter checkpoint")

    allowed = expected_gen | ({n for n in params if is_policy_parameter(n)} if has_policy else set())
    if has_end and END_EMBED_KEY in params:
        allowed.add(END_EMBED_KEY)
    unexpected = sorted(set(state) - allowed)
    if unexpected:
        raise ValueError(f"Unexpected tensors in adapter checkpoint: {unexpected[:5]}")

    with torch.no_grad():
        for name, value in state.items():
            param = params[name]
            if tuple(param.shape) != tuple(value.shape):
                raise ValueError(f"Shape mismatch for {name}: model {tuple(param.shape)} vs ckpt {tuple(value.shape)}")
            if is_delta_parameter(name):
                if param.dtype != torch.float32:
                    param.data = param.data.float()
                param.copy_(value.to(device=param.device, dtype=torch.float32))
            else:
                param.copy_(value.to(device=param.device, dtype=param.dtype))

    return dict(
        adapter_path=str(adapter_path),
        adapter_sha256=digest_file(adapter_path),
        tensors=len(state),
        has_policy=has_policy,
        has_end_embed=has_end,
    )


def save_adapter_checkpoint(
    model: torch.nn.Module,
    folder: Path,
    include_policy: bool = True,
    include_end_embed: bool = False,
    expected_frozen_digest: Optional[str] = None,
) -> Optional[Dict]:
    """Save a verified adapter checkpoint across all distributed ranks."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1

    state = None
    packet = {}
    try:
        frozen = frozen_digest(model)
        if expected_frozen_digest is not None and frozen != expected_frozen_digest:
            raise ValueError("Frozen parameters changed during training")
        state = collect_adapter_state(
            model,
            include_policy=include_policy,
            include_end_embed=include_end_embed,
        )
        packet = dict(frozen=frozen, adapter=tensor_digest(state.items()))
    except Exception as error:
        packet = dict(error=str(error))

    packets = [None] * world
    if dist.is_initialized():
        dist.all_gather_object(packets, packet)
    else:
        packets = [packet]

    if any("error" in p for p in packets):
        raise RuntimeError(f"Adapter checkpoint validation failed: {packets}")
    if len({p["adapter"] for p in packets}) != 1:
        raise RuntimeError("Adapter replicas diverged across ranks")

    if rank == 0:
        adapter_file = folder / "adapter.safetensors"
        tmp = folder / "adapter.safetensors.tmp"
        save_file(state, str(tmp))
        tmp.replace(adapter_file)
        record = dict(
            format="fola_adapter_v1",
            adapter_file="adapter.safetensors",
            adapter_sha256=digest_file(adapter_file),
            adapter_bytes=adapter_file.stat().st_size,
            tensor_shapes={k: list(v.shape) for k, v in state.items()},
            has_policy=include_policy,
            has_end_embed=include_end_embed,
            world_size=world,
            frozen_rank_digests=[p["frozen"] for p in packets],
            adapter_tensor_digest=packets[0]["adapter"],
        )
        meta_tmp = folder / "checkpoint.json.tmp"
        meta_tmp.write_text(json.dumps(record, indent=2))
        meta_tmp.replace(folder / "checkpoint.json")
        return record
    return None
