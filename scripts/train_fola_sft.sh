#!/usr/bin/env bash
# Stage 1: FoLA-SFT training launch script (single-node or multi-node via torchrun).
# Paper setting: 14 GPUs x micro-batch 2 = 28 samples/step, 3054 updates (6 epochs on 14,250 rows).
set -euo pipefail

BAGEL_PATH=${BAGEL_PATH:?Set BAGEL_PATH to ByteDance-Seed/BAGEL-7B-MoT directory}
DATA_PATH=${DATA_PATH:?Set DATA_PATH to FoLA-14K SFT jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-"outputs/fola_sft"}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-29501}

torchrun \
  --nnodes="$NNODES" \
  --node_rank="$NODE_RANK" \
  --nproc_per_node="$NPROC_PER_NODE" \
  --master_addr="$MASTER_ADDR" \
  --master_port="$MASTER_PORT" \
  train/train_fola_sft.py \
  --bagel-path "$BAGEL_PATH" \
  --data "$DATA_PATH" \
  --output-dir "$OUTPUT_DIR" \
  --checklist-prob 0.7 \
  --cond-dropout 0.05 \
  --lora-ema 0.999 \
  --lora-dropout 0.05 \
  --lora-dropout-active \
  --lr 3e-5 \
  --warmup-steps 50 \
  --lr-schedule cosine \
  --min-lr-ratio 0.1 \
  --beta1 0.9 --beta2 0.95 \
  --micro-batches 2 \
  --total-steps 3054 \
  --save-every 509 \
  --seed 20261111 \
  "$@"
