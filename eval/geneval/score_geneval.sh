#!/usr/bin/env bash
# Score a FoLA GenEval generation directory with the official GenEval Mask2Former detector.
# Usage:
#   GENEVAL_REPO=/path/to/geneval \
#   MASK2FORMER_CONFIG=/path/to/mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py \
#   DETECTOR_DIR=/path/to/geneval/model \
#   bash eval/geneval/score_geneval.sh <GEN_DIR/images> <OUT_JSONL>
set -euo pipefail

IMAGE_DIR=${1:?Usage: bash eval/geneval/score_geneval.sh <IMAGE_DIR> <OUT_JSONL>}
OUT_JSONL=${2:?Usage: bash eval/geneval/score_geneval.sh <IMAGE_DIR> <OUT_JSONL>}

GENEVAL_REPO=${GENEVAL_REPO:?Set GENEVAL_REPO to the official GenEval repository}
MASK2FORMER_CONFIG=${MASK2FORMER_CONFIG:?Set MASK2FORMER_CONFIG to the Mask2Former config .py}
DETECTOR_DIR=${DETECTOR_DIR:?Set DETECTOR_DIR to the GenEval object detector directory}
PYTHON=${GENEVAL_PYTHON:-python}
GPUS=${SCORE_GPUS:-0}

mkdir -p "$(dirname "$OUT_JSONL")"
CUDA_VISIBLE_DEVICES="$GPUS" "$PYTHON" "$GENEVAL_REPO/evaluation/evaluate_images.py" \
  "$IMAGE_DIR" \
  --outfile "$OUT_JSONL" \
  --model-path "$DETECTOR_DIR" \
  --options "model=$MASK2FORMER_CONFIG"
