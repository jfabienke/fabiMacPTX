#!/bin/bash
# Build the opt-in benchmark clients and run the offline API checks on macOS.
set -euo pipefail
out=target/metal-adapter
features=o3-immediates
frameworks=(-framework Foundation)
if [[ $# == 1 && $1 == --live-iogpu ]]; then
    out="$out/hardware"
    features=live-iogpu
    frameworks+=(-framework IOKit)
elif [[ $# != 0 ]]; then
    echo "usage: bash benchmarks/metal/build_adapter.sh [--live-iogpu]" >&2
    exit 2
fi
cargo build --offline --release -p kir-metal --features "$features" --target-dir "$out"
objc=crates/kir-metal/objc
build_client() {
    xcrun clang -O2 -Wall -Wextra -Werror -fobjc-arc -DKIR_ADAPTER -I"$objc" \
        "${frameworks[@]}" "$objc/KIRCompute.m" "$1" "$out/release/libkir_metal.a" -o "$out/$2"
}
build_client "$objc/test_compute.m" test-compute
build_client benchmarks/metal/metal.m work
build_client benchmarks/cuda/scaling_metal.m scale
"$out/test-compute"
