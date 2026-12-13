#!/bin/bash
# Mount the pinned NVIDIA sources read-only at /src/cuda-samples.
set -euo pipefail
export LC_ALL=C
build_sample() {
    local src="/src/cuda-samples/$1" stem="cuda-samples_${1%.cu}"
    nvcc -ptx -arch=sm_89 -std=c++17 -O3 -w -I/src/cuda-samples/Common \
        -I"$(dirname "$src")" "$src" -o "/out/${stem//\//_}.ptx"
}
export -f build_sample
xargs -d '\n' -P 4 -n 1 bash -ec 'build_sample "$1"' _ < /benchmarks/cuda/samples.txt
