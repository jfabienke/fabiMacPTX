#!/bin/sh
# Print normalized PTX on stdout. Run from the repository root.
set -eu
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT
nvcc -ptx -std=c++17 -arch=sm_80 -O3 --fmad=false benchmarks/cuda/workloads/pointwise.cu -o "$tmp"
sed 's/[[:space:]]*$//' "$tmp" | awk 'NF { print pending $0; pending=""; next } { pending="\n" }'
