#!/bin/bash
# Runs inside the pinned toolkit image, without a GPU or a network.
set -euo pipefail
cd /
bash benchmarks/cuda/compile_ptx.sh > /tmp/pointwise.ptx
cmp benchmarks/cuda/workloads/pointwise.ptx /tmp/pointwise.ptx
ptxas -arch=sm_80 /tmp/pointwise.ptx -o /tmp/pointwise.cubin
g++ -std=c++17 -Wall -Wextra -Werror -I/usr/local/cuda/include \
    benchmarks/cuda/cuda_runner/main.cpp -L/usr/local/cuda/lib64/stubs -lcuda -o /tmp/cuda-runner
g++ -std=c++17 -Wall -Wextra -Werror benchmarks/cuda/cuda_runner/test_reference.cpp \
    -o /tmp/test-reference
/tmp/test-reference
