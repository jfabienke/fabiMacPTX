#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Keep the optional AMDA experiment and all derived binaries outside Cargo workspace resolution.
set -eo pipefail
cd "$(dirname "$0")/../../../.."
src=benchmarks/amd/mi300x/direct
out="$PWD/target/amd08-direct"
pin=735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea
: "${AMDA:?Set AMDA to an unmodified cleett/amda checkout at $pin}"
[[ $(git -C "$AMDA" rev-parse HEAD) == "$pin" ]] || { echo "AMDA revision mismatch" >&2; exit 1; }
mkdir -p "$out/native" "$out/package"
# Export the pinned source only, even when the checkout has local edits.
snapshot=$(mktemp -d "$out/source.XXXXXX")
git -C "$AMDA" archive "$pin" crates LICENSE NOTICE | tar -xf - -C "$snapshot"
cargo run -q --offline -p amd-codegen --example dump_hsaco -- "$out/native" --target gfx950 --block-x 128 --manifest --pointwise --vectorized
export KIR_NATIVE="$out/native"
cp crates/kir-runtime/src/amd/client.rs "$KIR_NATIVE/client.rs"
build() {
    local dir=$1
    shift
    mkdir -p "$dir"
    local deps=()
    local name
    for name in elf compiler hal; do
        rustc --edition 2021 "$@" --crate-type rlib --crate-name amda_"$name" \
            "$snapshot/crates/amda-$name/src/lib.rs" -L "$dir" "${deps[@]}" -o "$dir/libamda_$name.rlib"
        deps+=(--extern "amda_$name=$dir/libamda_$name.rlib")
    done
    if [[ $dir == "$out/test" ]]; then
        rustc --edition 2021 --test -D warnings "$src/main.rs" -L "$dir" "${deps[@]}" -o "$dir/tests"
        "$dir/tests"
    else
        rustc --edition 2021 "$@" -D warnings -C strip=symbols \
            "$src/main.rs" -L "$dir" "${deps[@]}" -o "$out/package/dispatch"
    fi
}
build "$out/test"
target=x86_64-unknown-linux-gnu
link=()
if ! rustc -vV | grep -q "^host: $target$"; then
    export ZIG_GLOBAL_CACHE_DIR="$out/zig-cache" ZIG_LOCAL_CACHE_DIR="$out/zig-local"
    printf '%s\n' '#!/bin/sh' 'exec zig cc -target x86_64-linux-gnu.2.31 "$@"' > "$out/zig-link"
    chmod +x "$out/zig-link"
    link=(-C linker-flavor=gcc -C linker="$out/zig-link")
fi
build "$out" --target "$target" -C opt-level=2 -C panic=abort "${link[@]}"
cp "$snapshot/LICENSE" "$snapshot/NOTICE" "$src/run.py" "$src/../hip_probe.cpp" "$out/package/"
python3 -B "$src/run.py" --package "$out" "$pin"
