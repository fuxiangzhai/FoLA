"""Shared training utilities for FoLA-SFT (Stage 1) and FoLA OPSD (Stage 2)."""
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.distributed as dist

from fola.modeling.bagel.qwen2_navit import NaiveCache

FLOW_KEYS = (
    "packed_vae_token_indexes",
    "packed_vae_position_ids",
    "packed_text_ids",
    "packed_text_indexes",
    "packed_seqlens",
)


def stream_seed(seed: int, index: int, stream: str) -> int:
    payload = json.dumps([int(seed), int(index), stream])
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") % (2**63 - 1)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def move(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def bf16():
    return torch.autocast("cuda", dtype=torch.bfloat16)


def row_for(rows: Sequence[dict], seed: int, global_index: int) -> dict:
    """Epoch-wise deterministic permutation indexed by ``global_index``."""
    epoch, offset = divmod(global_index, len(rows))
    order = np.random.RandomState(stream_seed(seed, epoch, "epoch") % 2**32).permutation(len(rows))
    return rows[int(order[offset])]


def patchify_latent(z: torch.Tensor, p: int = 2) -> torch.Tensor:
    """VAE latent ``(1, c, H, W)`` -> packed tokens ``(h*w, p*p*c)``."""
    _, c, height, width = z.shape
    z = z[0].reshape(c, height // p, p, width // p, p)
    return torch.einsum("chpwq->hwpqc", z).reshape(-1, p * p * c)


@torch.no_grad()
def encode_target_image(vae, path: str | Path, resolution: int, device: torch.device) -> torch.Tensor:
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        image = ImageOps.fit(im.convert("RGB"), (resolution, resolution), getattr(Image, "Resampling", Image).BICUBIC)
    x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div(127.5).sub(1)
    return patchify_latent(vae.encode(x.unsqueeze(0).to(device)).float())


def checkpoint_flow_layers(model) -> None:
    """Enable activation checkpointing only on non-cache-updating flow passes."""
    from torch.utils.checkpoint import checkpoint

    for layer in model.language_model.model.layers:
        inner = layer.forward

        def forward(*args, _inner=inner, **kwargs):
            if torch.is_grad_enabled() and kwargs.get("update_past_key_values") is False:
                return checkpoint(_inner, *args, use_reentrant=False, **kwargs)
            return _inner(*args, **kwargs)

        layer.forward = forward


def leafify(cache: NaiveCache, keep_grad: bool):
    """Detach prefix KV cache into gradient leaves so multiple flow passes can backward sequentially."""
    leaf, pairs = NaiveCache(cache.num_layers), []
    for i in range(cache.num_layers):
        for src, dst in ((cache.key_cache, leaf.key_cache), (cache.value_cache, leaf.value_cache)):
            root = src[i]
            node = root.detach()
            if keep_grad and root.requires_grad:
                node.requires_grad_(True)
                pairs.append((root, node))
            dst[i] = node
    return leaf, pairs


def backward_through_prefix(pairs) -> None:
    roots = [(root, node.grad) for root, node in pairs if node.grad is not None]
    if roots:
        torch.autograd.backward([r for r, _ in roots], [g for _, g in roots])


def flow_inputs(model, special: dict, kv_len: int, rope: int, resolution: int, device: torch.device) -> dict:
    gen = move(model.prepare_vae_latent([kv_len], [rope], [(resolution, resolution)], special), device)
    gen.pop("packed_init_noises", None)
    return gen


def velocity(
    model,
    x: torch.Tensor,
    t: float,
    gen: dict,
    cache: NaiveCache | None,
    *,
    empty: dict | None = None,
    cfg: dict | None = None,
    guidance: float = 1.0,
) -> torch.Tensor:
    """Predict flow velocity at state ``x`` and timestep ``t``."""
    layers = model.config.llm_config.num_hidden_layers
    if empty is not None:
        branch = dict(
            packed_indexes=empty["cfg_packed_query_indexes"],
            packed_position_ids=empty["cfg_packed_position_ids"],
            key_values_lens=empty["cfg_key_values_lens"],
            past_key_values=NaiveCache(layers),
            packed_key_value_indexes=empty["cfg_packed_key_value_indexes"],
        )
    else:
        branch = dict(
            packed_indexes=gen["packed_indexes"],
            packed_position_ids=gen["packed_position_ids"],
            key_values_lens=gen["key_values_lens"],
            past_key_values=cache,
            packed_key_value_indexes=gen["packed_key_value_indexes"],
        )
    extra = {}
    if guidance > 1.0:
        extra = dict(
            cfg_text_scale=guidance,
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
            cfg_text_past_key_values=NaiveCache(layers),
            cfg_text_packed_position_ids=cfg["cfg_packed_position_ids"],
            cfg_text_key_values_lens=cfg["cfg_key_values_lens"],
            cfg_text_packed_query_indexes=cfg["cfg_packed_query_indexes"],
            cfg_text_packed_key_value_indexes=cfg["cfg_packed_key_value_indexes"],
        )
    timestep = torch.full((x.shape[0],), float(t), device=x.device)
    with bf16():
        return model._forward_flow(x_t=x, timestep=timestep, **{k: gen[k] for k in FLOW_KEYS}, **branch, **extra)


def setup_distributed():
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if "RANK" in os.environ:
        dist.init_process_group("nccl", timeout=timedelta(minutes=60), device_id=torch.device("cuda", local))
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    return rank, world, torch.device("cuda", local)


def mean_across_ranks(values: Dict[str, float], device: torch.device) -> Dict[str, float]:
    keys = sorted(values)
    if not dist.is_initialized() or not keys:
        return dict(values)
    t = torch.tensor([float(values[k]) for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(t)
    return dict(zip(keys, (t / dist.get_world_size()).tolist()))


def average_gradients(params: List[torch.nn.Parameter]) -> None:
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    if not dist.is_initialized():
        return
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    dist.all_reduce(flat)
    flat.div_(dist.get_world_size())
    offset = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[offset : offset + n].view_as(p.grad))
        offset += n


def grad_norm(params: List[torch.nn.Parameter]) -> float:
    norms = [p.grad.float().norm() for p in params if p.grad is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def lr_lambda(warmup_steps: int, total_steps: int, lr_schedule: str = "cosine", min_lr_ratio: float = 0.1):
    def f(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        if lr_schedule == "constant":
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return f


def checklist_sentences(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    out = [str(v).strip() for v in value if str(v).strip()]
    return [v if v[-1] in ".!?" else v + "." for v in out]
