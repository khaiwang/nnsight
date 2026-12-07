#!/bin/bash
# $1 = GPU, $2 = reuse (0/1)
cd "$(dirname "$0")/.."
for fuse in "" "--fuse"; do
  NNSIGHT_VLLM_PAYLOAD_REUSE=$2 GPU=$1 TIMEOUT=2400 ./run.sh bench_baseline.py --model Qwen/Qwen3-8B --B 256 \
    --workloads none read steer lens condw --gpu-mem 0.7 $fuse --tag "byref-reuse$2${fuse:+-fused}" \
    --out results/byref_qwen3_8b.jsonl > logs/byref_reuse$2${fuse:+_fused}.log 2>&1
done
