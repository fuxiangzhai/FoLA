#!/usr/bin/env bash
# Single-prompt FoLA inference demo.
set -euo pipefail

MODEL_PATH=${1:?Usage: bash scripts/infer_demo.sh <MODEL_PATH> [PROMPT] [OUT_PNG]}
PROMPT=${2:-"a photo of three red apples next to a blue ceramic mug on a wooden table"}
OUT_PNG=${3:-"demo.png"}

python inference/generate.py \
  --model-path "$MODEL_PATH" \
  --prompt "$PROMPT" \
  --out "$OUT_PNG"
