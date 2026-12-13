#!/bin/bash
# Run from the repository root with the pinned cuda-samples checkout.
set -euo pipefail
src=${1:-target/cuda-samples}
test "$(git -C "$src" rev-parse HEAD)" = 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878
mkdir -p target/cuda-corpus
docker run --rm --network none --entrypoint bash \
    -v "$(cd "$src" && pwd):/src/cuda-samples:ro" \
    -v "$PWD/benchmarks/cuda:/benchmarks/cuda:ro" \
    -v "$PWD/target/cuda-corpus:/out" \
    nvcr.io/nvidia/cuda:13.1.0-devel-ubuntu24.04 \
    -ec 'bash /benchmarks/cuda/check_toolchain.sh && bash /benchmarks/cuda/build_samples.sh'
