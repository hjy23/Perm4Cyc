#!/bin/bash

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
GPU_ID="${1:-0}"
if (($# > 0)); then
    shift
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
#export HF_MODULES_CACHE=mcperm_transformers_modules
cd "${PROJECT_DIR}"

exec python script/train.py \
    --config config.yaml \
    --device cuda:0 \
    "$@"
