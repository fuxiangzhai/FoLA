#!/usr/bin/env python3
"""Image generation with FoLA (single-prompt or batched benchmark evaluation).

Examples:
  # Single prompt from a full Hugging Face download (FuxiangZhai/FoLA)
  python inference/generate.py --model-path /path/to/FoLA \
      --prompt "a photo of three red apples on a wooden table" --out apple.png

  # Single prompt using official BAGEL-7B-MoT + FoLA adapter
  python inference/generate.py --model-path /path/to/BAGEL-7B-MoT \
      --adapter /path/to/fola_adapter.safetensors \
      --prompt "a photo of three red apples on a wooden table" --out apple.png

  # Batched benchmark generation (resumable, multi-GPU via --workers / --worker-index)
  python inference/generate.py --model-path /path/to/FoLA \
      --metadata geneval_metadata.jsonl --batch-plan batches2.json \
      --num-images 2 --seed 2026110501 --batch-size 2 --output outputs/geneval
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from fola.forethought import CFG_SCALE, FLOW_SHIFT, FLOW_STEPS, generate_batch
from fola.model import load_fola_bundle


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def plan_batches(metadata, num_images: int, worker_index: int, workers: int, batch_size: int, batch_plan=None):
    if batch_plan is not None:
        plan = json.loads(Path(batch_plan).read_text())
        if "frozen_batches" in plan:
            batches = plan["frozen_batches"]
            assigned = [b for i, b in enumerate(batches) if i % workers == worker_index]
            for batch in assigned:
                yield [(idx, metadata[idx], sample) for idx, sample in batch]
            return
        single = set(int(i) for i in plan.get("single_prompt_indices", []))
    else:
        single = set()

    pending = []
    for idx, row in enumerate(metadata):
        if idx % workers != worker_index:
            continue
        for sample in range(num_images):
            item = (idx, row, sample)
            if idx in single:
                if pending:
                    yield pending
                    pending = []
                yield [item]
            else:
                pending.append(item)
                if len(pending) == batch_size:
                    yield pending
                    pending = []
    if pending:
        yield pending


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-path", type=Path, required=True,
                   help="Directory of FuxiangZhai/FoLA (full model) or ByteDance-Seed/BAGEL-7B-MoT")
    p.add_argument("--adapter", type=Path, default=None,
                   help="Optional FoLA / FoLA-SFT adapter (.safetensors, checkpoint.json, or directory)")
    p.add_argument("--config", type=Path, default=None, help="Optional FoLA config.json override")
    p.add_argument("--no-forethought", action="store_true",
                   help="Disable latent forethought (prompt-only generation for BAGEL or FoLA-SFT)")
    p.add_argument("--base-only", action="store_true",
                   help="Load plain BAGEL-7B-MoT without LoRA or latent policy (implies --no-forethought)")

    # Single-prompt mode
    p.add_argument("--prompt", type=str, default=None, help="Single prompt to generate")
    p.add_argument("--out", type=Path, default=None, help="Output PNG path for --prompt")

    # Benchmark / batch mode
    p.add_argument("--metadata", type=Path, default=None, help="JSONL file with a 'prompt' field per line")
    p.add_argument("--output", type=Path, default=None, help="Output directory for --metadata mode")
    p.add_argument("--batch-plan", type=Path, default=None, help="Optional frozen batch plan JSON")
    p.add_argument("--num-images", type=int, default=1, help="Images per prompt in --metadata mode")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--worker-index", type=int, default=0)
    p.add_argument("--workers", type=int, default=1)

    # Sampling parameters
    p.add_argument("--seed", type=int, default=20261013)
    p.add_argument("--resolution", type=int, default=1024)
    p.add_argument("--num-latents", type=int, default=8)
    p.add_argument("--flow-steps", type=int, default=FLOW_STEPS)
    p.add_argument("--flow-shift", type=float, default=FLOW_SHIFT)
    p.add_argument("--cfg-scale", type=float, default=CFG_SCALE)
    args = p.parse_args(argv)

    if args.base_only:
        args.no_forethought = True
    if bool(args.prompt) == bool(args.metadata):
        p.error("Specify exactly one of --prompt or --metadata")
    if args.prompt and args.out is None:
        args.out = Path("output.png")
    if args.metadata and args.output is None:
        p.error("--metadata requires --output")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    import fola.modeling.bagel.bagel as bagel_module
    bagel_module.tqdm = lambda iterable, **kwargs: iterable

    model, vae, tokenizer, special, cfg, adapter_info = load_fola_bundle(
        model_path=args.model_path,
        adapter_path=args.adapter,
        config_path=args.config,
        enable_lora=not args.base_only,
        enable_forethought=not args.no_forethought,
        device="cuda",
    )

    if args.prompt:
        images, traces = generate_batch(
            model,
            vae,
            tokenizer,
            special,
            entries=[(0, {"prompt": args.prompt}, 0)],
            seed=args.seed,
            resolution=args.resolution,
            num_latents=args.num_latents,
            use_forethought=not args.no_forethought,
            flow_steps=args.flow_steps,
            flow_shift=args.flow_shift,
            cfg_scale=args.cfg_scale,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(args.out, format="PNG")
        print(json.dumps({"out": str(args.out), **traces[0]}, indent=2))
        return

    metadata = [json.loads(line) for line in args.metadata.read_text().splitlines() if line.strip()]
    args.output.mkdir(parents=True, exist_ok=True)

    protocol = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    protocol.update(
        metadata_sha256=file_hash(args.metadata),
        adapter_info=adapter_info,
        torch=torch.__version__,
        precision="BF16 backbone/activations, FP32 LoRA and latent policy masters, FP32 VAE",
    )
    if args.batch_plan:
        protocol["batch_plan_sha256"] = file_hash(args.batch_plan)
    manifest_file = args.output / f"generation_manifest.rank{args.worker_index:02d}.json"
    manifest_file.write_text(json.dumps(protocol, indent=2))
    manifest_sha256 = file_hash(manifest_file)

    trace_file = args.output / f"trace.rank{args.worker_index:02d}.jsonl"
    completed = {}
    if trace_file.exists():
        completed = {
            (r["prompt_index"], r["sample"]): r
            for r in map(json.loads, trace_file.read_text().splitlines())
            if r
        }

    # Prepare per-prompt folders
    planned = list(
        plan_batches(metadata, args.num_images, args.worker_index, args.workers, args.batch_size, args.batch_plan)
    )
    for entries in planned:
        for idx, row, _ in entries:
            folder = args.output / "images" / f"{idx:05d}"
            (folder / "samples").mkdir(parents=True, exist_ok=True)
            meta_out = folder / "metadata.jsonl"
            if not meta_out.exists():
                tmp = folder / f"metadata.rank{args.worker_index:02d}.tmp"
                tmp.write_text(json.dumps(row, ensure_ascii=False))
                tmp.replace(meta_out)

    count = 0
    for entries in planned:
        targets = [args.output / "images" / f"{idx:05d}" / "samples" / f"{sample:05d}.png" for idx, _, sample in entries]
        done = []
        for (idx, _, sample), target in zip(entries, targets):
            exists = (idx, sample) in completed and target.is_file()
            done.append(exists)
            if exists:
                assert file_hash(target) == completed[idx, sample]["image_sha256"]
        if all(done):
            continue

        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        images, traces = generate_batch(
            model,
            vae,
            tokenizer,
            special,
            entries=entries,
            seed=args.seed,
            resolution=args.resolution,
            num_latents=args.num_latents,
            use_forethought=not args.no_forethought,
            flow_steps=args.flow_steps,
            flow_shift=args.flow_shift,
            cfg_scale=args.cfg_scale,
        )
        torch.cuda.synchronize()
        elapsed = time.time() - t0

        members = [[idx, sample] for idx, _, sample in entries]
        for (idx, row, sample), target, im, trace, exists in zip(entries, targets, images, traces, done):
            if exists:
                continue
            tmp = target.with_suffix(".tmp")
            im.save(tmp, format="PNG")
            tmp.replace(target)
            trace.update(
                prompt_index=idx,
                id=row.get("id", str(idx)),
                sample=sample,
                prompt=row["prompt"],
                image=str(target),
                image_sha256=file_hash(target),
                seconds=elapsed / len(entries),
                batch_seconds=elapsed,
                batch_size=len(entries),
                batch_members=members,
                generation_manifest_sha256=manifest_sha256,
                max_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
            )
            with trace_file.open("a") as f:
                f.write(json.dumps(trace, allow_nan=False) + "\n")
            count += 1
        print(
            json.dumps(
                {
                    "batch_members": members,
                    "batch_seconds": round(elapsed, 2),
                    "seconds_per_image": round(elapsed / len(entries), 2),
                    "max_allocated_MiB": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                }
            ),
            flush=True,
        )

    (args.output / f"complete.rank{args.worker_index:02d}.json").write_text(
        json.dumps({"generated_this_invocation": count, "worker": args.worker_index})
    )


if __name__ == "__main__":
    main()
