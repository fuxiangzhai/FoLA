#!/usr/bin/env bash
# Stage 2: FoLA OPSD joint training launch script (single-node or multi-node via torchrun).
# Paper setting: 14 GPUs x micro-batch 1 = 14 prompts/step, 1016 updates (~1 epoch on 14,250 rows).
set -euo pipefail

BAGEL_PATH=${BAGEL_PATH:?Set BAGEL_PATH to ByteDance-Seed/BAGEL-7B-MoT directory}
SFT_ADAPTER=${SFT_ADAPTER:?Set SFT_ADAPTER to Stage 1 EMA adapter (e.g. outputs/fola_sft/checkpoints/0003054/ema)}
DATA_PATH=${DATA_PATH:?Set DATA_PATH to FoLA-14K checklist jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/fola_opsd"}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29502}

torchrun \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC_PER_NODE" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  train/train_fola.py \
  --bagel-path "$BAGEL_PATH" \
  --sft-adapter "$SFT_ADAPTER" \
  --data "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --num-latents 8 \
  --target-lambda 1.0 \
  --distill-states 4 \
  --rollout-stride 3 \
  --policy-lr 1e-4 \
  --lora-lr 3e-5 \
  --warmup-steps 20 \
  --lr-schedule cosine \
  --min-lr-ratio 0.1 \
  --beta1 0.9 --beta2 0.95 \
  --micro-batches 1 \
  --total-steps 1016 \
  --save-every 254 \
  --dump-every 50 \
  --seed 42 \
  "$@"
