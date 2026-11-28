#!/usr/bin/env python3
"""Stage 1 (FoLA-SFT): flow-matching fine-tuning of BAGEL-7B-MoT's generation LoRA.

Trains a rank-32 generation LoRA on BAGEL-7B-MoT so the generator responds reliably to
both plain prompts ``[prompt]`` and checklist-augmented prompts ``[prompt][checklist]``.
Each training sample draws:
  - condition: empty context with probability ``--cond-dropout`` (default 0.05),
    otherwise checklist-appended with probability ``--checklist-prob`` (default 0.7),
    else prompt-only;
  - timestep ``t = sigmoid(n)`` with ``n ~ N(0, 1)``, shifted by ``--fm-timestep-shift``;
  - rectified-flow loss ``||v(x_t | c) - (eps - x_0)||^2``.

Every rank holds a full BF16 backbone replica with FP32 LoRA masters; gradients are
averaged via a single all-reduce per optimizer update. An EMA copy of the GEN LoRA
(``--lora-ema 0.999``) is saved under ``checkpoints/<step>/ema/``.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fola.checkpoint import (
    canonical,
    frozen_digest,
    is_gen_adapter,
    load_adapter_weights,
    save_adapter_checkpoint,
)
from fola.forethought import append_text, encode_prompt_cache
from fola.lora import LoRALinear
from fola.model import load_fola_bundle
from fola.train_utils import (
    average_gradients,
    checkpoint_flow_layers,
    encode_target_image,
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

KINDS = ("none", "check", "drop")


class LoRAEMA:
    """Maintains an exponential moving average of the FP32 GEN LoRA parameters."""

    def __init__(self, model: torch.nn.Module, decay: float, lora_dropout_active: bool):
        self.params = {canonical(n): p for n, p in model.named_parameters() if is_gen_adapter(canonical(n))}
        if not self.params:
            raise ValueError("No GEN LoRA parameters found")
        self.decay = decay
        self.ema = {n: p.detach().clone() for n, p in self.params.items()} if decay > 0 else None
        if lora_dropout_active:
            count = 0
            for module in model.modules():
                if isinstance(module, LoRALinear):
                    module.lora_dropout.train()
                    count += int(isinstance(module.lora_dropout, torch.nn.Dropout))
            if count == 0:
                raise ValueError("--lora-dropout-active set, but LoRA dropout is 0")

    @contextmanager
    def ema_active(self):
        saved = {n: p.data for n, p in self.params.items()}
        try:
            for n, w in self.ema.items():
                self.params[n].data = w
            yield
        finally:
            for n, d in saved.items():
                self.params[n].data = d

    @torch.no_grad()
    def update(self):
        if self.ema is not None:
            for n, p in self.params.items():
                self.ema[n].lerp_(p.detach(), 1.0 - self.decay)

    def state_dict(self):
        return None if self.ema is None else {"ema": {n: w.detach().cpu() for n, w in self.ema.items()}}

    def load_state_dict(self, state):
        if self.ema is not None:
            if not state or "ema" not in state:
                raise ValueError("LoRA EMA state missing from resume checkpoint")
            for n, w in self.ema.items():
                w.copy_(state["ema"][n].to(w.device))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bagel-path", type=Path, required=True, help="Directory of ByteDance-Seed/BAGEL-7B-MoT")
    p.add_argument("--config", type=Path, default=None, help="Optional FoLA config.json")
    p.add_argument("--data", type=Path, required=True, help="Training JSONL (id, prompt, image_path, check_text)")
    p.add_argument("--exclude-data", type=Path, default=None, help="Optional JSONL of prompts/ids to exclude")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-rows", type=int, default=0)

    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--checklist-prob", type=float, default=0.7, help="P(checklist appended | not dropped)")
    p.add_argument("--cond-dropout", type=float, default=0.05, help="P(empty context) per sample")
    p.add_argument("--fm-timestep-shift", type=float, default=1.0)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-dropout-active", action="store_true", default=True)
    p.add_argument("--no-lora-dropout-active", dest="lora_dropout_active", action="store_false")
    p.add_argument("--lora-ema", type=float, default=0.999)

    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="cosine")
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--adam-eps", type=float, default=1e-8)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    p.add_argument("--micro-batches", type=int, default=2, help="Samples per rank per optimizer update")
    p.add_argument("--total-steps", type=int, default=3054, help="Optimizer updates (6 epochs at 14 GPUs x micro 2)")
    p.add_argument("--save-every", type=int, default=509)
    p.add_argument("--seed", type=int, default=20261111)
    p.add_argument("--init-seed", type=int, default=20261111, help="Seed for fresh GEN LoRA A initialization")
    p.add_argument("--resume-from", type=Path, default=None, help="Checkpoint directory to resume from")
    p.add_argument("--no-activation-checkpointing", action="store_true")
    args = p.parse_args(argv)

    if not 0.0 <= args.checklist_prob <= 1.0:
        p.error("--checklist-prob must be in [0, 1]")
    if not 0.0 <= args.cond_dropout < 1.0:
        p.error("--cond-dropout must be in [0, 1)")
    if not 0.0 <= args.lora_ema < 1.0:
        p.error("--lora-ema must be in [0, 1)")
    return args


def load_rows(args):
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.exclude_data and args.exclude_data.exists():
        held = [json.loads(line) for line in args.exclude_data.read_text().splitlines() if line.strip()]
        ids, prompts = {r.get("id") for r in held}, {r.get("prompt") for r in held}
        rows = [r for r in rows if r.get("id") not in ids and r.get("prompt") not in prompts]
    for r in rows:
        if not (r.get("prompt") and r.get("image_path") and r.get("check_text")):
            raise ValueError(f"{r.get('id')}: missing prompt, image_path, or check_text")
    if args.max_rows:
        rows = rows[: args.max_rows]
    return rows


def draw_condition(args, seed_fn) -> str:
    if args.cond_dropout > 0 and random.Random(seed_fn("cond")).random() < args.cond_dropout:
        return "drop"
    u = random.Random(seed_fn("format")).random()
    return "none" if u < (1.0 - args.checklist_prob) else "check"


def train_sample(ctx: dict, row: dict, global_index: int) -> dict:
    model, vae, args, device = ctx["model"], ctx["vae"], ctx["args"], ctx["device"]
    tok, special = ctx["tokenizer"], ctx["special"]
    seed_fn = lambda stream: stream_seed(args.seed, global_index, stream)

    stats = {}
    t0 = time.perf_counter()
    kind = draw_condition(args, seed_fn)
    hint = row["check_text"] if kind == "check" else ""

    cache, s_len, s_rope = encode_prompt_cache(model, tok, special, row["prompt"], device=device)
    base_tokens = s_len
    if hint:
        cache, s_len, s_rope = append_text(model, tok, special, cache, s_len, s_rope, hint, device=device)
    leaf, _ = leafify(cache, keep_grad=False)
    del cache

    res = args.resolution
    s_gen = flow_inputs(model, special, s_len, s_rope, res, device)
    empty = move(model.prepare_vae_latent_cfg([0], [0], [(res, res)]), device) if kind == "drop" else None
    x0 = encode_target_image(vae, row["image_path"], res, device)
    stats["t_prefix"] = time.perf_counter() - t0

    t1 = time.perf_counter()
    gen = torch.Generator(device="cpu").manual_seed(seed_fn("fm"))
    t = torch.sigmoid(torch.randn((), generator=gen)).item()
    t = args.fm_timestep_shift * t / (1.0 + (args.fm_timestep_shift - 1.0) * t)
    noise = torch.randn(x0.shape, generator=gen).to(device)
    x_t = (1.0 - t) * x0 + t * noise

    v = velocity(model, x_t, t, s_gen, None if empty is not None else leaf, empty=empty).float()
    loss = F.mse_loss(v, noise - x0)
    (loss / args.micro_batches).backward()

    for k in KINDS:
        stats[f"n_{k}"] = float(k == kind)
        stats[f"fm_{k}"] = float(loss) if k == kind else 0.0
    stats.update(
        loss=float(loss),
        fm_mse=float(loss),
        has_hint=float(bool(hint)),
        hint_tokens=float(s_len - base_tokens),
        fm_t=t,
        prefix_tokens=float(s_len),
        t_fm=time.perf_counter() - t1,
    )
    return stats


def main(argv=None):
    args = parse_args(argv)
    rank, world, device = setup_distributed()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    out = args.output_dir
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    log = (lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)) if rank == 0 else (lambda *a: None)

    model, vae, tokenizer, special, _, _ = load_fola_bundle(
        model_path=args.bagel_path,
        config_path=args.config,
        enable_lora=True,
        enable_forethought=False,
        lora_dropout=args.lora_dropout,
        init_seed=args.init_seed,
        device=device,
    )

    head = model.language_model.lm_head
    if head.weight.data_ptr() != model.language_model.model.embed_tokens.weight.data_ptr():
        head.to("cpu")

    lora_params = []
    for name, param in model.named_parameters():
        if is_gen_adapter(canonical(name)):
            param.requires_grad_(True)
            assert param.dtype == torch.float32, f"Expected FP32 LoRA master: {name}"
            lora_params.append(param)

    if not args.no_activation_checkpointing:
        checkpoint_flow_layers(model)

    ema = LoRAEMA(model, decay=args.lora_ema, lora_dropout_active=args.lora_dropout_active)
    rows = load_rows(args)
    log(f"world={world} rows={len(rows)} lora_params={sum(p.numel() for p in lora_params)/1e6:.1f}M")

    start = 0
    if args.resume_from:
        load_adapter_weights(model, args.resume_from)
    expected_frozen = frozen_digest(model)

    optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": args.lr}],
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
            raise ValueError("Resume must preserve world_size and micro_batches (data order depends on them)")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        ema.load_state_dict(state["ema"])
        start = int(state["step"])
        log("resumed from", args.resume_from, "at step", start)

    if rank == 0:
        manifest = dict(
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            world_size=world,
            rows=len(rows),
            data_sha256=file_hash(args.data),
            torch=torch.__version__,
            started=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        (out / f"run_config.{start:07d}.json").write_text(json.dumps(manifest, indent=2))

    ctx = dict(model=model, vae=vae, args=args, device=device, tokenizer=tokenizer, special=special)
    metrics_file = out / "metrics.jsonl"

    for step in range(start, args.total_steps):
        clock = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        totals = {}
        for micro in range(args.micro_batches):
            global_index = (step * args.micro_batches + micro) * world + rank
            row = row_for(rows, args.seed, global_index)
            stats = train_sample(ctx, row, global_index)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.0) + v / args.micro_batches

        average_gradients(lora_params)
        gn = torch.nn.utils.clip_grad_norm_(lora_params, args.max_grad_norm).item()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        ema.update()

        totals["t_update"] = time.perf_counter() - clock
        totals["mem_peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
        reduced = mean_across_ranks(totals, device)
        reduced.update(grad_norm=gn, step=step + 1, lr=scheduler.get_last_lr()[0])

        if rank == 0:
            with metrics_file.open("a") as f:
                f.write(json.dumps(reduced) + "\n")
            log(
                f"update {step + 1}/{args.total_steps} fm {reduced['fm_mse']:.4f} "
                f"gn {gn:.3f} lr {reduced['lr']:.2e} {reduced['t_update']:.1f}s {reduced['mem_peak_gib']:.1f}GiB"
            )

        if (step + 1) % args.save_every == 0 or step + 1 == args.total_steps:
            folder = out / "checkpoints" / f"{step + 1:07d}"
            save_adapter_checkpoint(
                model,
                folder,
                include_policy=False,
                include_end_embed=False,
                expected_frozen_digest=expected_frozen,
            )
            if ema.ema is not None:
                with ema.ema_active():
                    save_adapter_checkpoint(
                        model,
                        folder / "ema",
                        include_policy=False,
                        include_end_embed=False,
                        expected_frozen_digest=expected_frozen,
                    )
            if rank == 0:
                torch.save(
                    dict(
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),
                        ema=ema.state_dict(),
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
