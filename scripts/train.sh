#!/bin/bash
# Training wrapper with WandB logging
# Usage: bash scripts/train.sh <config> [num_gpus] [extra_args...]
# Example: bash scripts/train.sh configs/scrfd/scrfd_2.5g.py 1
set -e

CONFIG=${1:?"Usage: bash scripts/train.sh <config> [num_gpus] [extra_args...]"}
NUM_GPUS=${2:-1}
shift 2 2>/dev/null || shift 1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

# WandB configuration
export WANDB_PROJECT="DLFD"
export WANDB_ENTITY="zaminvo-hcmut"

CONFIG_NAME=$(basename "$CONFIG" .py)
echo "=== Training ${CONFIG_NAME} with ${NUM_GPUS} GPU(s) ==="
echo "WandB Project: ${WANDB_ENTITY}/${WANDB_PROJECT}"

if [ "$NUM_GPUS" -gt 1 ]; then
    PORT=${PORT:-29701}
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    bash tools/dist_train.sh "$CONFIG" "$NUM_GPUS" "$@"
else
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    python tools/train.py "$CONFIG" "$@"
fi
