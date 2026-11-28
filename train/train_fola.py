#!/usr/bin/env python3
"""Stage 2 (FoLA): On-Policy Self-Distillation (OPSD) of latent forethought and generation LoRA.

Given a fixed FoLA-SFT teacher (Stage 1 EMA GEN LoRA), FoLA jointly trains the latent policy
and generation LoRA on states sampled from the student's own CFG trajectory:
  1. The understanding expert reads the forethought cue holding the prompt; the latent policy
     rolls out K=8 latent tokens ``z_1 .. z_K`` (policy mean, scaled by 0.02).
  2. The student's generation context is ``[prompt][z_1 .. z_K][end]``.
  3. Along a coarse Euler grid over the 49 denoising steps (stride 3, 17 grid points), the
     student samples 4 stratified states (always including step 0) under CFG=4.
  4. On each sampled state, the fixed FoLA-SFT teacher predicts conditional velocities without
     (``v_o``) and with (``v_T``) the prompt's checklist appended; the student minimizes
     ``|| v_student(x_t | prompt, z) - sg(v_T + lambda * (v_T - v_o)) ||^2``.
  5. Gradients flow into both the GEN LoRA and the latent policy (through the KV cache).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fola.checkpoint import (
    canonical,
    digest_file,
    frozen_digest,
    is_gen_adapter,
    is_policy_parameter,
    load_adapter_weights,
    resolve_adapter_file,
    save_adapter_checkpoint,
)
from fola.forethought import (
    CFG_SCALE,
    FLOW_STEPS,
    append_latents,
    append_text,
    decode_latents,
    encode_prompt_cache,
    read_prompt_cue,
    rollout_latents,
    schedule,
)
from fola.model import load_fola_bundle
from fola.train_utils import (
    average_gradients,
    backward_through_prefix,
    checkpoint_flow_layers,
    checklist_sentences,
    file_hash,
    flow_inputs,
    grad_norm,
    leafify,
    lr_lambda,
    mean_across_ranks,
    move,
    row_for,
    setup_distributed,
    stream_seed,
    velocity,
)


class FrozenTeacherLoRA:
    """Holds the fixed FoLA-SFT GEN LoRA weights and swaps them in by pointer for teacher passes."""

    def __init__(self, model: torch.nn.Module, sft_adapter: Path):
        self.params = {canonical(n): p for n, p in model.named_parameters() if is_gen_adapter(canonical(n))}
        adapter_file = resolve_adapter_file(Path(sft_adapter))
        state = load_file(str(adapter_file), device="cpu")
        gen = {k: v for k, v in state.items() if is_gen_adapter(k)}
        if set(gen) != set(self.params):
            raise ValueError(f"FoLA-SFT teacher LoRA key mismatch in {adapter_file}")
        self.weights = {}
        for name, param in self.params.items():
            value = gen[name]
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(f"FoLA-SFT teacher shape mismatch for {name}")
            self.weights[name] = value.to(device=param.device, dtype=param.dtype)
        self.sha256 = digest_file(adapter_file)

    @contextmanager
    def active(self):
        saved = {n: p.data for n, p in self.params.items()}
        try:
            for n, p in self.params.items():
                p.data = self.weights[n]
            yield
        finally:
            for n, p in self.params.items():
                p.data = saved[n]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bagel-path", type=Path, required=True, help="Directory of ByteDance-Seed/BAGEL-7B-MoT")
    p.add_argument("--sft-adapter", type=Path, required=True,
                   help="Stage 1 FoLA-SFT EMA adapter (used as fixed teacher and student GEN LoRA init)")
    p.add_argument("--config", type=Path, default=None, help="Optional FoLA config.json")
    p.add_argument("--data", type=Path, required=True, help="FoLA-14K JSONL (id, prompt, checks / check_text)")
    p.add_argument("--exclude", type=Path, nargs="*", default=[], help="Optional JSONL files of prompts to exclude")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-items", type=int, default=0)

    p.add_argument("--num-latents", type=int, default=8)
    p.add_argument("--target-lambda", type=float, default=1.0, help="Velocity amplification factor lambda")
    p.add_argument("--rollout-stride", type=int, default=3, help="Coarse Euler grid stride over 49 steps")
    p.add_argument("--distill-states", type=int, default=4, help="Stratified trajectory states per sample")
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--cfg-scale", type=float, default=CFG_SCALE)

    p.add_argument("--policy-lr", type=float, default=1e-4)
    p.add_argument("--lora-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    p.add_argument("--micro-batches", type=int, default=1)
    p.add_argument("--total-steps", type=int, default=1016, help="Optimizer updates (~1 epoch at 14 GPUs)")
    p.add_argument("--save-every", type=int, default=254)
    p.add_argument("--dump-every", type=int, default=50, help="Rank-0 sample image every N updates (0 = off)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--init-seed", type=int, default=20261111, help="Seed for fresh latent_policy & fixed end_embed")
    p.add_argument("--resume-from", type=Path, default=None, help="Checkpoint directory to resume from")
    p.add_argument("--no-activation-checkpointing", action="store_true")
    args = p.parse_args(argv)

    grid = len(range(0, FLOW_STEPS - 1, args.rollout_stride))
    if not 1 <= args.distill_states <= grid:
        p.error(f"--distill-states must be in [1, {grid}] for stride {args.rollout_stride}")
    if args.num_latents < 1 or args.micro_batches < 1 or args.total_steps < 1:
        p.error("--num-latents, --micro-batches, and --total-steps must be positive")
    return args


def _read_jsonl(path: Path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()] if Path(path).exists() else []


def load_items(args):
    banned = {r["prompt"] for path in args.exclude for r in _read_jsonl(path) if "prompt" in r}
    items, dropped = [], 0
    for idx, r in enumerate(_read_jsonl(args.data)):
        if r["prompt"] in banned:
            dropped += 1
            continue
        teacher = r.get("teacher")
        if teacher and (teacher.get("texts") or teacher.get("text")):
            text = (teacher.get("texts") or [teacher["text"]])[0]
        elif r.get("check_text"):
            text = r["check_text"]
        elif r.get("checks"):
            text = " ".join(checklist_sentences(r["checks"]))
        else:
            continue
        items.append(dict(id=r.get("id", str(idx)), prompt=r["prompt"], checklist_text=text))
    if args.max_items:
        items = items[: args.max_items]
    return items, dropped


def grid_of(args):
    return list(range(0, FLOW_STEPS - 1, args.rollout_stride))


def train_sample(ctx: dict, item: dict, global_index: int, dump: bool = False):
    model, args, device = ctx["model"], ctx["args"], ctx["device"]
    tok, special, teacher = ctx["tokenizer"], ctx["special"], ctx["teacher"]
    res, scale = args.resolution, 1.0 / args.micro_batches
    rng = random.Random(stream_seed(args.seed, global_index, "states"))

    t0 = time.perf_counter()
    c_p, p_len, p_rope = encode_prompt_cache(model, tok, special, item["prompt"], device=device)
    tokens = (res // model.latent_downsample) ** 2
    noise_seed = stream_seed(args.seed, global_index, "noise")
    x_0 = torch.randn(
        (tokens, model.patch_latent_dim),
        dtype=torch.float32,
        generator=torch.Generator(device="cpu").manual_seed(noise_seed),
    ).to(device)
    timesteps, _ = schedule(device)
    empty = move(model.prepare_vae_latent_cfg([0], [0], [(res, res)]), device)
    t_prefix = time.perf_counter() - t0

    t1 = time.perf_counter()
    state = read_prompt_cue(model, tok, special, item["prompt"], device=device)
    z = rollout_latents(model, state, num_latents=args.num_latents, temperature=0.0)
    c_z, z_len, z_rope = append_latents(model, c_p, p_len, p_rope, z)
    leaf, pairs = leafify(c_z, keep_grad=True)
    action_norm = float(z.detach().float().norm(dim=-1).mean())
    del c_z, state

    gen_z = flow_inputs(model, special, z_len, z_rope, res, device)
    gen_o = flow_inputs(model, special, p_len, p_rope, res, device)
    c_t, t_len, t_rope = append_text(model, tok, special, c_p, p_len, p_rope, item["checklist_text"], device=device)
    gen_t = flow_inputs(model, special, t_len, t_rope, res, device)
    t_action = time.perf_counter() - t1

    # On-policy student rollout along the coarse Euler grid (CFG=4)
    t2 = time.perf_counter()
    grid = grid_of(args)
    strata = np.array_split(np.arange(1, len(grid)), args.distill_states - 1) if args.distill_states > 1 else []
    keep = sorted({0} | {int(rng.choice(list(s))) for s in strata if len(s)})
    last = len(grid) if dump else max(keep)
    states, x, final = [], x_0, None
    with torch.no_grad():
        for m, step in enumerate(grid):
            if m in keep:
                states.append((step, x.clone()))
            if m >= last:
                break
            t_next = timesteps[grid[m + 1]] if m + 1 < len(grid) else torch.zeros_like(timesteps[step])
            v = velocity(model, x, timesteps[step], gen_z, leaf, cfg=empty, guidance=args.cfg_scale)
            x = x - v * (timesteps[step] - t_next)
        if dump:
            final = x
    t_rollout = time.perf_counter() - t2

    # OPSD loss on sampled states
    t3 = time.perf_counter()
    per = []
    for step, x_t in states:
        t = timesteps[step]
        with torch.no_grad(), teacher.active():
            v_o = velocity(model, x_t, t, gen_o, c_p).float()
            v_t = velocity(model, x_t, t, gen_t, c_t).float()
            target = v_t + args.target_lambda * (v_t - v_o)
            del v_t
        v_z = velocity(model, x_t, t, gen_z, leaf).float()
        loss = F.mse_loss(v_z, target)
        (scale / len(states) * loss).backward()
        with torch.no_grad():
            act, corr, base = v_z.detach() - v_o, target - v_o, v_o.pow(2).mean()
            per.append(
                dict(
                    loss=float(loss),
                    act_rel=float(act.pow(2).mean() / base),
                    corr_rel=float(corr.pow(2).mean() / base),
                    explained=1.0 - float(loss) / max(float(corr.pow(2).mean()), 1e-12),
                    cos=float((act * corr).sum() / (act.norm() * corr.norm() + 1e-12)),
                )
            )
        del v_o, v_z, target, act, corr
    backward_through_prefix(pairs)
    t_distill = time.perf_counter() - t3

    mean = lambda key: float(np.mean([r[key] for r in per]))
    stats = dict(
        loss=mean("loss"),
        explained=mean("explained"),
        cos=mean("cos"),
        corr_rel=mean("corr_rel"),
        act_rel=mean("act_rel"),
        action_norm=action_norm,
        states=float(len(states)),
        t_prefix=t_prefix,
        t_action=t_action,
        t_rollout=t_rollout,
        t_distill=t_distill,
    )
    sample = dict(id=item["id"], prompt=item["prompt"], checklist=item["checklist_text"], states=[s for s, _ in states])
    return stats, sample, final


def main(argv=None):
    args = parse_args(argv)
    rank, world, device = setup_distributed()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    out = args.output_dir
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    (out / "samples").mkdir(exist_ok=True)
    log = (lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)) if rank == 0 else (lambda *a: None)

    model, vae, tokenizer, special, _, _ = load_fola_bundle(
        model_path=args.bagel_path,
        config_path=args.config,
        enable_lora=True,
        enable_forethought=True,
        lora_dropout=0.0,
        init_seed=args.init_seed,
        device=device,
    )

    head = model.language_model.lm_head
    if head.weight.data_ptr() != model.language_model.model.embed_tokens.weight.data_ptr():
        head.to("cpu")

    policy_params, lora_params = [], []
    for name, param in model.named_parameters():
        key = canonical(name)
        if is_gen_adapter(key):
            param.requires_grad_(True)
            lora_params.append(param)
        elif is_policy_parameter(key):
            param.requires_grad_(True)
            policy_params.append(param)
        else:
            param.requires_grad_(False)
    for param in policy_params + lora_params:
        assert param.dtype == torch.float32, "Trainable parameters must keep FP32 masters"

    if not args.no_activation_checkpointing:
        checkpoint_flow_layers(model)

    items, dropped = load_items(args)
    log(
        f"world={world} items={len(items)} dropped_eval_prompts={dropped} "
        f"policy_params={sum(p.numel() for p in policy_params)/1e6:.1f}M "
        f"lora_params={sum(p.numel() for p in lora_params)/1e6:.1f}M "
        f"num_latents={args.num_latents} lambda={args.target_lambda}"
    )

    start = 0
    if args.resume_from:
        load_adapter_weights(model, args.resume_from)
    else:
        info = load_adapter_weights(model, args.sft_adapter)
        log("initialized student GEN LoRA from", args.sft_adapter, info["adapter_sha256"][:12])

    expected_frozen = frozen_digest(model)
    teacher = FrozenTeacherLoRA(model, args.sft_adapter)
    log("fixed FoLA-SFT teacher GEN LoRA", teacher.sha256[:12])

    optimizer = torch.optim.AdamW(
        [
            {"params": policy_params, "lr": args.policy_lr},
            {"params": lora_params, "lr": args.lora_lr},
        ],
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(args.warmup_steps, args.total_steps, args.lr_schedule, args.min_lr_ratio)
    )

    if args.resume_from:
        state = torch.load(args.resume_from / "trainer_state.pt", map_location="cpu", weights_only=False)
        if state["world_size"] != world or state["micro_batches"] != args.micro_batches:
            raise ValueError("Resume must preserve world_size and micro_batches")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start = int(state["step"])
        log("resumed from", args.resume_from, "at step", start)

    params = policy_params + lora_params
    if rank == 0:
        manifest = dict(
            args={k: str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) else v for k, v in vars(args).items()},
            world_size=world,
            items=len(items),
            dropped_eval_prompts=dropped,
            data_sha256=file_hash(args.data),
            teacher_adapter_sha256=teacher.sha256,
            grid=grid_of(args),
            torch=torch.__version__,
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        (out / f"run_config.{start:07d}.json").write_text(json.dumps(manifest, indent=2))

    ctx = dict(model=model, args=args, device=device, tokenizer=tokenizer, special=special, teacher=teacher)
    metrics_file = out / "metrics.jsonl"

    for step in range(start, args.total_steps):
        clock = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        totals, sample_log, final = {}, None, None
        dump = rank == 0 and args.dump_every > 0 and ((step + 1) % args.dump_every == 0 or step == start)

        for micro in range(args.micro_batches):
            global_index = (step * args.micro_batches + micro) * world + rank
            item = row_for(items, args.seed, global_index)
            stats, sample, image = train_sample(ctx, item, global_index, dump=dump and micro == 0)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.0) + v / args.micro_batches
            if micro == 0:
                sample_log, final = sample, image

        average_gradients(params)
        norms = dict(grad_norm_policy=grad_norm(policy_params), grad_norm_lora=grad_norm(lora_params))
        norms["grad_norm"] = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        totals["t_update"] = time.perf_counter() - clock
        totals["mem_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        reduced = mean_across_ranks(totals, device)
        reduced.update(norms, step=step + 1, lr=scheduler.get_last_lr()[0])

        if rank == 0:
            with metrics_file.open("a") as f:
                f.write(json.dumps(reduced) + "\n")
            log(
                f"update {step + 1}/{args.total_steps} loss {reduced['loss']:.5f} "
                f"explained {reduced['explained']:+.3f} cos {reduced['cos']:+.3f} "
                f"corr {reduced['corr_rel']:.4f} act {reduced['act_rel']:.4f} | "
                f"gn {norms['grad_norm']:.3f} |z| {reduced['action_norm']:.3f} "
                f"{reduced['t_update']:.0f}s {reduced['mem_peak_gib']:.1f}GiB"
            )
            if dump and final is not None:
                name = f"{step + 1:07d}"
                decode_latents(vae, final, args.resolution)[0].save(out / "samples" / f"{name}.png")
                with (out / "samples" / "samples.jsonl").open("a") as f:
                    f.write(json.dumps(dict(update=step + 1, image=f"{name}.png", **sample_log)) + "\n")
        del final

        if (step + 1) % args.save_every == 0 or step + 1 == args.total_steps:
            folder = out / "checkpoints" / f"{step + 1:07d}"
            save_adapter_checkpoint(
                model,
                folder,
                include_policy=True,
                include_end_embed=True,
                expected_frozen_digest=expected_frozen,
            )
            if rank == 0:
                torch.save(
                    dict(
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),
                        step=step + 1,
                        world_size=world,
                        micro_batches=args.micro_batches,
                    ),
                    folder / "trainer_state.pt",
                )
                log("saved", folder)
            if dist.is_initialized():
                dist.barrier()

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
