#!/bin/bash
# Usage: GPU=0 ./run.sh <script.py> [args...]   (vLLM 0.33 env, this worktree's nnsight)
E=/disk/u/zikai/anaconda3/envs/nnsight-vllm033
HERE=$(cd "$(dirname "$0")" && pwd)
export LD_LIBRARY_PATH=$E/cuda-compat:$LD_LIBRARY_PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
export PYTHONPATH=$HERE/../../../src:$HERE
export HF_HUB_CACHE=${HF_HUB_CACHE_OVERRIDE:-/disk/u/models} HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export PYTHONUNBUFFERED=1
exec timeout ${TIMEOUT:-900} $E/bin/python -X faulthandler "$@"
