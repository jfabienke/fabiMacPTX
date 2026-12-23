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

# NVCC 13.1 embeds a variable hex tag and process ID in unused private globals in
# two files. Restore their original spelling for reproducible M23 case IDs.
# Only accept the result if the entire module matches the pinned corpus.
prefix=/out/cuda-samples_cpp_2_Concepts_and_Techniques
reduction=${prefix}_reduction_reduction_kernel.ptx
bisect=${prefix}_eigenvalues_bisect_util.ptx
sed -E -i '/^\.global \.align 1 \.b8 _ZN[0-9]+_INTERNAL_/ {
    s/[0-9]+_INTERNAL_042f602d_19_reduction_kernel_cu_[[:xdigit:]]{8}_[0-9]+4cuda/54_INTERNAL_042f602d_19_reduction_kernel_cu_7165c08c_6154cuda/
    s/__4[0-9]+_GLOBAL__N__042f602d_19_reduction_kernel_cu_[[:xdigit:]]{8}_[0-9]+6ignore/__456_GLOBAL__N__042f602d_19_reduction_kernel_cu_7165c08c_6156ignore/
}' "$reduction"
sed -E -i '/^\.global \.align 1 \.b8 _ZN[0-9]+_INTERNAL_/ {
    s/[0-9]+_INTERNAL_03a8473c_14_bisect_util_cu_[[:xdigit:]]{8}_[0-9]+4cuda/49_INTERNAL_03a8473c_14_bisect_util_cu_7165c08c_5174cuda/
}' "$bisect"
sha256sum --check <<EOF
dc9c2633b344486b1d26de0c69dfc6ffc67d5f4d82b614aee6f3e4e1707f5ebb  $reduction
ab994bfbeac86d882fb535e0f66b5cba460683ed7e879db050c42625f7a54d66  $bisect
EOF

for module in "$reduction" "${prefix}_scan_scan.ptx" \
    /out/cuda-samples_cpp_0_Introduction_{matrixMul_matrixMul,simpleAtomicIntrinsics_simpleAtomicIntrinsics}.ptx; do
    ptxas -arch=sm_89 "$module" -o /tmp/reference.cubin
done
