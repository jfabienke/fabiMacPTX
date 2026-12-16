# Apple AIR to KIR

The experimental [Rust frontend](../crates/kir/src/air/mod.rs) imports compute
kernels from Apple AIR into the same verified KIR used by PTX and Native KIR.
It consumes compiler output. Producing AIR from Metal source still requires
Apple's compiler.

## Try it offline

The repository includes two disassemblies. No Xcode, LLVM installation or GPU
is required for these commands.

```sh
cargo build --offline --release -p fabimacptx-cli --features o3-cooperative
cli=target/release/fabimacptx
$cli check examples/air/pointwise.ll
$cli lower examples/air/pointwise.ll > target/pointwise.kir
$cli eval examples/air/pointwise.ll --kernel saxpy \
  --case examples/air/saxpy.case.json --g13 --O3 --fp strict
$cli diff examples/air/pointwise.ll examples/kir/vec_add.kir \
  --case examples/kir/vec_add.case.json --g13 --O3
```

`check` reports the detected format, kernel names and parameter offsets.
`lower` translates the entire module. `eval` selects the named kernel after
verification. The SAXPY case launches 16 lanes across two groups and checks
that only the first 12 elements changed. `diff` compares the first entry in
each input.

Rust callers can use `kir::air::lower(text)` directly or
`kir_eval::Compiler::parse(text)` for cached, format-detecting import. Each
returns a verified module. No changes to the KIR interchange format are needed.

## Import a Metal compute kernel

With Xcode's Metal toolchain available, emit human-readable AIR directly.

```sh
xcrun -sdk macosx metal -fno-fast-math -S -emit-llvm \
  examples/air/pointwise.metal -o target/pointwise.ll
$cli lower target/pointwise.ll
```

For binary LLVM bitcode, the CLI runs `llvm-dis` from `PATH` on a named
`.air` file. Use a compatible LLVM release and trusted inputs. Standard
input accepts text. Pre-disassemble once when reusing an object across processes.

```sh
xcrun -sdk macosx metal -fno-fast-math -c \
  examples/air/pointwise.metal -o target/pointwise.air
$cli check target/pointwise.air
llvm-dis target/pointwise.air -o - | $cli lower -
```

The [pointwise fixture](../examples/air/pointwise.ll) was disassembled with
LLVM 23.1.5. The [scaling fixture](../benchmarks/cuda/workloads/scaling.ll)
came directly from `metal -S -emit-llvm`. Both use Apple metal 32023.864,
AIR 2.8 and repository-relative source paths.

## Bindings and semantics

- `!air.kernel` determines entry order. Argument indices bind LLVM values.
  Supply case parameters in ascending `[[buffer(i)]]` order, starting at
  zero with no gaps. Unused buffers retain their positions.
- Device pointers become 8-byte KIR buffer addresses. A read-only
  `constant float&`, `int&` or `uint&` becomes a 4-byte scalar value.
  An unsized `constant float *` retains indexed, read-only access. The importer
  checks element type, address space and read/write permissions.
- Use one-dimensional grids of uniform threadgroups. The grid index is
  `ctaid.x * ntid.x + tid.x`. The reduction uses 32-lane SIMD groups.
- Branches and loop phi nodes become KIR edges and block arguments.
  The subset includes scalar FP32 and integer operations, FMA, static
  threadgroup arrays, a threadgroup-memory barrier and FP32 XOR shuffles.
  `--g13 --fp strict` uses G13 arithmetic and keeps explicit FMA operations.
  The importer does not infer extra optimization permissions from `fast`.

Only canonical single-line LLVM instructions and metadata records are
supported. An unsupported operation in any kernel rejects the module. The CLI
accepts AIR directly. The [Objective-C adapter](metal-compute-adapter.md)
also extracts AIR from a limited compute-only `.metallib` format and can
specialize one source constant. General vectors, textures, argument buffers,
atomics and calls to user functions remain outside the importer.
Verification checks KIR structure. The caller still supplies valid buffer
extents, launch dimensions and synchronization.

## Reproduce the scaling checks

```sh
python3 -B benchmarks/cuda/air_scaling.py "$cli" benchmarks/cuda/workloads/scaling.ll
```

Use `--smoke` for the smallest case per workload. For the independent public
Metal control on an M1 Ultra, build the existing runner and add `--metal-dir`.

```sh
mkdir -p target/air
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/air/metal
python3 -B benchmarks/cuda/air_scaling.py "$cli" benchmarks/cuda/workloads/scaling.ll \
  --metal-dir target/air
```

On 16 December 2026 the [six compute entries](../benchmarks/cuda/workloads/scaling.metal)
passed [23 of 23 cases](../benchmarks/cuda/results/air-scaling.jsonl).
The suite reuses `row_sum` for batched reductions. For each case the CPU
interpreter, Tier-1 simulator and the public Metal control matched the
independently constructed memory image, including inputs, unused elements
and guards. Both AIR input paths emitted identical G13 shader bytes per case.
The [follow-up hardware benchmark](../benchmarks/cuda/air-metal.md)
verified all 23 AIR-derived launch configurations on Direct
IOGPU and compared GPU execution and compilation against both Metal paths.
The generic build emitted the same shader at each size of a given kernel.

## Optimized O3 path

The [O3 comparison](../benchmarks/cuda/air-parity.md) repeats the 23 hardware
cases with loop expansion, indexed addresses and launch specialization.
KIR led both Apple paths by 1.92× on geometric mean GPU time. Reproduce
the optimized lowering offline with the following command.

```sh
mkdir -p target/air
PYTHONPATH=benchmarks/cuda python3 -B -c \
  'import json, scaling; print(json.dumps(scaling.fixture("row_sum", 256)[0]))' \
  > target/air/row_sum-256.case.json
cargo run --offline --release -p fabimacptx-cli --features o3-immediates -- \
  eval benchmarks/cuda/workloads/scaling.ll --kernel row_sum \
  --case target/air/row_sum-256.case.json --g13 --O3 --fp strict --sb batch0
```

`launch_specialized: true` binds the generated shader to the scalar arguments
and threadgroup dimensions. The compiler cache includes the launch binding.
Changing the row width can produce a different shader. Incomplete steps
or unproven bounds retain generic lowering.
