"""Latent forethought rollout, KV-cache operations, and Euler CFG flow sampling for FoLA.

At inference, the understanding expert reads a short cue holding the prompt, the latent
policy autoregressively writes K latent tokens ``z_1 .. z_K`` (policy mean, scaled by
``latent_scale = 0.02``), and ``[z_1 .. z_K][end]`` is appended to the generation KV cache
after the prompt: ``[prompt][z_1 .. z_K][end] -> image``.
"""
import hashlib
import json
import math
import time
from typing import List, Optional, Tuple

import torch

from fola.modeling.bagel.qwen2_navit import NaiveCache

FLOW_STEPS = 50  # 49 Euler steps
FLOW_SHIFT = 3.0
CFG_SCALE = 4.0
FORETHOUGHT_CUE = (
    'An image is being generated for the prompt: "{prompt}". '
    "Decide what the finished image must get right to match the prompt exactly."
)


def paired_seed(seed: int, prompt: str, sample: int, stream: str) -> int:
    """Deterministic per-(prompt, sample, stream) 63-bit seed."""
    payload = json.dumps([int(seed), prompt, int(sample), stream], ensure_ascii=False)
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "little") % (2**63 - 1)


def move(batch: dict, device: Optional[torch.device] = None) -> dict:
    if device is None:
        return {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def clone_cache(cache: NaiveCache) -> NaiveCache:
    """Shallow copy of a NaiveCache: cache updates rebind tensors without mutating inputs."""
    out = NaiveCache(cache.num_layers)
    for layer in range(cache.num_layers):
        out.key_cache[layer] = cache.key_cache[layer]
        out.value_cache[layer] = cache.value_cache[layer]
    return out


def concat_caches(caches: List[NaiveCache]) -> NaiveCache:
    out = NaiveCache(caches[0].num_layers)
    for layer in range(out.num_layers):
        out.key_cache[layer] = torch.cat([c.key_cache[layer] for c in caches], dim=0)
        out.value_cache[layer] = torch.cat([c.value_cache[layer] for c in caches], dim=0)
    return out


def schedule(device: torch.device, flow_steps: int = FLOW_STEPS, flow_shift: float = FLOW_SHIFT):
    """Rectified-flow timesteps (shifted) and Euler step sizes."""
    t = torch.linspace(1, 0, flow_steps, device=device)
    t = flow_shift * t / (1 + (flow_shift - 1) * t)
    return t[:-1], t[:-1] - t[1:]


def decode_latents(vae, tokens: torch.Tensor, resolution: int):
    """Packed latent tokens ``(h*w, 64)`` -> ``(PIL.Image, pixel_std)``."""
    from PIL import Image

    latent = tokens.float().reshape(1, resolution // 16, resolution // 16, 2, 2, 16)
    latent = torch.einsum("nhwpqc->nchpwq", latent).reshape(1, 16, resolution // 8, resolution // 8)
    with torch.no_grad():
        decoded = vae.decode(latent)
    assert torch.isfinite(decoded).all()
    pixels = ((decoded * 0.5 + 0.5).clamp(0, 1)[0].permute(1, 2, 0) * 255).to(torch.uint8).cpu().numpy()
    return Image.fromarray(pixels), float(pixels.std())


def read_prompt_cue(model, tokenizer, special: dict, prompt: str, device: Optional[torch.device] = None) -> dict:
    """Encode the forethought cue in a fresh reader KV cache (no gradient)."""
    cache = NaiveCache(model.config.llm_config.num_hidden_layers)
    cue = FORETHOUGHT_CUE.format(prompt=prompt)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        inp, lens, rope = model.prepare_prompts([0], [0], [cue], tokenizer, special)
        out = model.forward_cache_update_text(cache, return_last_hidden=True, **move(inp, device))
    return dict(
        cache=out["past_key_values"],
        kv_len=lens[0],
        rope=rope[0],
        hidden=out["packed_text_hidden"][-1:],
    )


def append_embeds(model, cache: NaiveCache, kv_len: int, rope: int, embeds: torch.Tensor):
    """Append embeddings ``(n, hidden)`` to a single-sample cache as a causal understanding segment."""
    n, device = embeds.shape[0], embeds.device
    out = model.language_model.forward_inference(
        packed_query_sequence=embeds,
        query_lens=torch.tensor([n], dtype=torch.int, device=device),
        packed_query_position_ids=torch.arange(rope, rope + n, dtype=torch.long, device=device),
        packed_query_indexes=torch.arange(kv_len, kv_len + n, dtype=torch.long, device=device),
        past_key_values=cache,
        key_values_lens=torch.tensor([kv_len], dtype=torch.int, device=device),
        packed_key_value_indexes=torch.arange(kv_len, dtype=torch.long, device=device),
        update_past_key_values=True,
        is_causal=True,
        mode="und",
    )
    return out.past_key_values, kv_len + n, rope + n, out.packed_query_sequence


def rollout_latents(model, reader_state: dict, num_latents: int = 8, temperature: float = 0.0) -> torch.Tensor:
    """Autoregressively roll out ``K`` latent tokens in the reader cache.

    With ``temperature == 0`` (FoLA default), takes the policy mean ``z_k = sigma * mu(h_{k-1})``.
    """
    scale = model.config.latent_reasoning_embeds_std
    cache = clone_cache(reader_state["cache"])
    kv_len, rope, hidden = reader_state["kv_len"], reader_state["rope"], reader_state["hidden"]
    embeds = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for j in range(num_latents):
            policy = model.latent_policy(hidden, temperature if temperature > 0 else 1.0)
            z = (policy.mean if temperature == 0 else policy.rsample()) * scale
            embeds.append(z)
            if j + 1 < num_latents:
                cache, kv_len, rope, hidden = append_embeds(model, cache, kv_len, rope, z)
    return torch.cat(embeds, dim=0)


def append_text(
    model,
    tokenizer,
    special: dict,
    cache: NaiveCache,
    kv_len: int,
    rope: int,
    text: str,
    device: Optional[torch.device] = None,
):
    """Append one text segment to a single-sample cache without modifying the input cache."""
    inp, lens, ropes = model.prepare_prompts([kv_len], [rope], [text], tokenizer, special)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        cache = model.forward_cache_update_text(clone_cache(cache), **move(inp, device))
    return cache, lens[0], ropes[0]


def append_latents(model, cache: NaiveCache, kv_len: int, rope: int, embeds: torch.Tensor):
    """Append ``[z_1 .. z_K][end]`` to the generation context without modifying the prompt cache."""
    end = model.latent_reasoning_end_embed.to(embeds.dtype).unsqueeze(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cache, kv_len, rope, _ = append_embeds(model, clone_cache(cache), kv_len, rope, torch.cat([embeds, end]))
    return cache, kv_len, rope


def encode_prompt_cache(model, tokenizer, special: dict, prompt: str, device: Optional[torch.device] = None):
    """Build the prompt-only KV cache ``[prompt]``."""
    cache = NaiveCache(model.config.llm_config.num_hidden_layers)
    inp, lens, rope = model.prepare_prompts([0], [0], [prompt], tokenizer, special)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        cache = model.forward_cache_update_text(cache, return_last_hidden=False, **move(inp, device))
    return cache, lens[0], rope[0]


def sample_flow(
    model,
    special: dict,
    caches: List[NaiveCache],
    lens: List[int],
    rope: List[int],
    x: torch.Tensor,
    resolution: int,
    flow_steps: int = FLOW_STEPS,
    flow_shift: float = FLOW_SHIFT,
    cfg_scale: float = CFG_SCALE,
) -> Tuple[torch.Tensor, List[int]]:
    """Run Euler flow sampling with text CFG (global renorm) over all ``flow_steps - 1`` steps."""
    n = len(caches)
    sizes = [(resolution, resolution)] * n
    cache = caches[0] if n == 1 else concat_caches(caches)
    gen = move(model.prepare_vae_latent(lens, rope, sizes, special), x.device)
    cfg = move(model.prepare_vae_latent_cfg([0] * n, [0] * n, sizes), x.device)
    empty = NaiveCache(model.config.llm_config.num_hidden_layers)
    model.language_model.model.enable_taylorseer = False
    timesteps, dts = schedule(x.device, flow_steps=flow_steps, flow_shift=flow_shift)
    for i in range(flow_steps - 1):
        timestep = torch.tensor([timesteps[i]] * x.shape[0], device=x.device)
        v = model._forward_flow(
            x_t=x,
            timestep=timestep,
            packed_vae_token_indexes=gen["packed_vae_token_indexes"],
            packed_vae_position_ids=gen["packed_vae_position_ids"],
            packed_text_ids=gen["packed_text_ids"],
            packed_text_indexes=gen["packed_text_indexes"],
            packed_position_ids=gen["packed_position_ids"],
            packed_indexes=gen["packed_indexes"],
            packed_seqlens=gen["packed_seqlens"],
            key_values_lens=gen["key_values_lens"],
            past_key_values=cache,
            packed_key_value_indexes=gen["packed_key_value_indexes"],
            cfg_renorm_min=0.0,
            cfg_renorm_type="global",
            cfg_text_scale=cfg_scale,
            cfg_text_packed_position_ids=cfg["cfg_packed_position_ids"],
            cfg_text_packed_query_indexes=cfg["cfg_packed_query_indexes"],
            cfg_text_key_values_lens=cfg["cfg_key_values_lens"],
            cfg_text_past_key_values=empty,
            cfg_text_packed_key_value_indexes=cfg["cfg_packed_key_value_indexes"],
            cfg_img_scale=1.0,
            cfg_type="parallel",
        )
        x = x - v.to(x.device) * dts[i]
    return x, (gen["packed_seqlens"] - 2).tolist()


def generate_batch(
    model,
    vae,
    tokenizer,
    special: dict,
    entries: List[Tuple[int, dict, int]],
    seed: int = 20261013,
    resolution: int = 1024,
    num_latents: int = 8,
    use_forethought: bool = True,
    flow_steps: int = FLOW_STEPS,
    flow_shift: float = FLOW_SHIFT,
    cfg_scale: float = CFG_SCALE,
    device: Optional[torch.device] = None,
):
    """Generate a batch of images with deterministic per-(prompt, sample) noise.

    ``entries`` is a list of ``(prompt_index, metadata_row, sample_index)``.
    When ``use_forethought=True``, runs FoLA ``[prompt][z_1..z_K][end] -> image``;
    when ``False``, runs prompt-only generation (for BAGEL or FoLA-SFT baselines).
    """
    if device is None:
        device = next(model.parameters()).device
    start = time.perf_counter()
    count = len(entries)
    tokens = (resolution // model.latent_downsample) ** 2

    caches, lens, ropes, traces = [], [], [], []
    with torch.inference_mode():
        for _, row, sample in entries:
            prompt = row["prompt"]
            image_seed = paired_seed(seed, prompt, sample, "image")
            latent_seed = paired_seed(seed, prompt, sample, "latent")
            cache, kv_len, rope = encode_prompt_cache(model, tokenizer, special, prompt, device=device)
            caches.append(cache)
            lens.append(kv_len)
            ropes.append(rope)
            traces.append(dict(image_seed=image_seed, latent_seed=latent_seed))

    noises = []
    for trace in traces:
        noise = torch.randn(
            (tokens, model.patch_latent_dim),
            dtype=torch.float32,
            generator=torch.Generator(device="cpu").manual_seed(trace["image_seed"]),
        )
        trace["noise_sha256"] = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
        noises.append(noise)
    x = torch.cat(noises, dim=0).to(device)
    torch.cuda.synchronize()
    prefix_seconds = time.perf_counter() - start

    action_start = time.perf_counter()
    if use_forethought:
        acted_caches, acted_lens, acted_ropes = [], [], []
        with torch.inference_mode():
            for idx_in_batch, (_, row, _) in enumerate(entries):
                action_seed = int.from_bytes(
                    hashlib.sha256(f'{traces[idx_in_batch]["latent_seed"]}:action'.encode()).digest()[:8],
                    "little",
                ) % (2**63 - 1)
                torch.manual_seed(action_seed)
                torch.cuda.manual_seed(action_seed)
                state = read_prompt_cue(model, tokenizer, special, row["prompt"], device=device)
                z = rollout_latents(model, state, num_latents=num_latents, temperature=0.0)
                assert torch.isfinite(z).all()
                c_z, l_z, r_z = append_latents(model, caches[idx_in_batch], lens[idx_in_batch], ropes[idx_in_batch], z)
                acted_caches.append(c_z)
                acted_lens.append(l_z)
                acted_ropes.append(r_z)
                traces[idx_in_batch].update(
                    num_latents=num_latents,
                    action_seed=action_seed,
                    action_norm=float(z.float().norm(dim=-1).mean()),
                )
        gen_caches, gen_lens, gen_ropes = acted_caches, acted_lens, acted_ropes
    else:
        gen_caches, gen_lens, gen_ropes = caches, lens, ropes
        for trace in traces:
            trace.update(num_latents=0, action_norm=0.0)
    action_seconds = time.perf_counter() - action_start

    flow_start = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        x, counts = sample_flow(
            model,
            special,
            gen_caches,
            gen_lens,
            gen_ropes,
            x,
            resolution=resolution,
            flow_steps=flow_steps,
            flow_shift=flow_shift,
            cfg_scale=cfg_scale,
        )
    torch.cuda.synchronize()
    flow_seconds = time.perf_counter() - flow_start

    latents = x.split(counts)
    assert len(latents) == count and all(torch.isfinite(t).all() for t in latents)
    del caches, gen_caches, x
    torch.cuda.empty_cache()

    images = []
    decode_start = time.perf_counter()
    for latent, trace in zip(latents, traces):
        image, std = decode_latents(vae, latent, resolution)
        trace["pixel_std"] = std
        images.append(image)
    torch.cuda.synchronize()
    decode_seconds = time.perf_counter() - decode_start

    for trace in traces:
        assert all(math.isfinite(v) for v in (trace["pixel_std"], trace["action_norm"]))
        trace.update(
            prefix_seconds=prefix_seconds,
            action_seconds=action_seconds,
            flow_seconds=flow_seconds,
            decode_seconds=decode_seconds,
        )
    return images, traces
