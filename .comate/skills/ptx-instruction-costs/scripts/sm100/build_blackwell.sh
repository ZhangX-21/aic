#!/usr/bin/env bash
# Compile the four SM100a microbenchmarks in a new directory.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=$1
mkdir -- "$out"
python3 "$src/gen_tmem_ops.py" > "$out/tmem_ops.inc"
for bench in blackwell_bench tma_bench cluster_bench mma_sync_throughput; do
    nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a \
        -I"$out" "$src/$bench.cu" -lcuda -o "$out/$bench"
done
