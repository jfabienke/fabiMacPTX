# PTX compilation and shared KIR optimization

On the M1 Ultra, the six-entry PTX frontend ran **1.82× faster**. The
complete uncached build ran **1.53× faster**. With `o3-canonical` enabled,
PTX, AIR and Native KIR emitted the same 90-byte vector-add shader.
Its median GPU time improved **1.17× for AIR**. PTX and KIR stayed within
1% of their prior times.

## Compilation across 23 cases

Times in µs compare the [original runs](results/frontend-build.csv) with
the [optimized runs](results/frontend-canonical-build.csv). Each column
uses the geometric mean of 23 case medians. A first build starts with
an empty compiler. Repeats bypass its cache. A hit includes source lookup,
binding and retrieving the artifact.

| Six-entry source | First build | Uncached repeat | Parse, lower and verify | Cache hit |
|---|---:|---:|---:|---:|
| PTX | 1,775 → 1,225 | 1,297 → 846 | 874 → 479 | 2.77 → 2.84 |
| AIR | 809 → 699 | 485 → 409 | 202 → 167 | 2.87 → 2.86 |
| Native KIR | 765 → 644 | 496 → 404 | 193 → 138 | 3.36 → 3.33 |

The original one- and four-entry PTX files took 466 µs per uncached
build, down from 670 µs. Matched six-entry PTX still takes **2.09×**
as long as KIR for a complete uncached build. Most of the remaining
difference appears before code generation. Cache hits changed little.

### Cumulative PTX measurements

A separate run rotated seven release executables through the smallest
case of each of the six kernels. Each row uses the same combined PTX
source and checks the expected shader, descriptor and uniforms.
The [stage measurements](results/frontend-canonical-steps.csv) record
the median of 21 uncached requests after one warm-up per process.
We took the median over seven rotations per kernel, then the geometric
mean over kernels. Small differences between stages can reflect noise.

| Cumulative step | Parse and lower, µs | Complete build, µs |
|---|---:|---:|
| Original compiler | 853 | 1,203 |
| Keep module checks and verify each PTX entry once | 805 | 1,152 |
| Table-based lexer, streamed operands and cheaper root scope | 681 | 1,018 |
| Borrow register names and reuse type storage during SSA construction | 625 | 964 |
| Shared verifier with bounded dense indexing and sparse fallback | 523 | 827 |
| Probe optional modifiers without constructing error strings | 480 | 782 |
| Shared pointwise canonicalization | 475 | 780 |

Instruments Time Profiler identified allocator, string scanning and
hashing costs during repeated PTX lowering. A separate comparison of compiler output
found byte-identical KIR text for 634 entries in 136 local
CUDA PTX files. This checks translation stability. Hardware testing
covers only the explicitly qualified fixtures below.

## Shared pointwise lowering

The [pass](../../crates/kir-eval/src/canonical.rs) matches verified KIR
independently of frontend or kernel name. It recognizes a one-dimensional
global index, a scalar bound and relaxed accesses to indexed words. It
normalizes the guard direction, integer MAD factors and independent read
order while preserving floating-point operand order. The grid, block and
packed scalar values are part of the compilation cache key.

A signed comparison is valid only when both the largest possible index
and the bound fit in nonnegative i32. A full launch inside the bound
can omit the guard. All four benchmark sizes leave 11 inactive lanes
and retain it. Unsupported shapes use the existing lowering path.

The generated VecAdd programs now use 16 instructions and two register
groups. AIR previously used 57 instructions and five groups. The
resident-buffer analyzer counts every lane even when an early return
would mask some accesses. It requires the branch to land on the final
stop. At this stage the static proof succeeded on 12 of 23 PTX cases,
up from eight, and on all 23 AIR and KIR cases. The
[resident-buffer follow-up](frontend-access.md) covers the remaining
11 PTX reductions and matrix multiplies.

## Direct IOGPU timings

Each cell gives the geometric mean of four vector-add sizes from 1,024
to 1,048,576 elements, in µs. Ratios divide the old time by the new
time. The runs used the same dedicated Mac13,2, build 26B131, strict
O3 arithmetic and the `--sb batch0` scoreboard policy. Three rounds rotated the
frontends through all positions, with 101 timed launches per sample.
The [before](results/frontend-canonical-pointwise-before.csv) and
[after](results/frontend-canonical-pointwise-after.csv) runs were
sequential. The small differences between identical shaders reflect
measurement variation. Tail latency was noisy.

| Source | Before p50 | After p50 | Speedup |
|---|---:|---:|---:|
| PTX | 10.534 | 10.588 | 0.995× |
| AIR | 12.352 | 10.530 | 1.173× |
| Native KIR | 10.554 | 10.639 | 0.992× |

All 69 source and case combinations passed offline replay. The
[Objective-C adapter](../../docs/metal-compute-adapter.md#opt-in-pointwise-canonicalization)
qualified all 23 AIR launches offline. The target
inventory uses the previously reviewed Native KIR VecAdd image and
bindings with each frontend's original source hash. The other 57
combinations retain their original evidence. All 21 live smoke checks
and 72 before/after timing samples passed complete readback and guard
checks. GPU recovery count stayed at 1 with unchanged recovery time.
Only VecAdd was retimed on hardware. The comparison excludes Apple Metal.

## Reproduce

Use the [original source fixtures](frontends.md#reproduce). The PTX
and verifier improvements are enabled by default. To reproduce the
opt-in O3 measurements offline, run these commands from the repository root.

```sh
d=target/frontend-canonical
cargo build --offline --release -p kir-metal --features o3-canonical,live-iogpu \
  --example frontends --target-dir "$d"
cargo build --offline --release -p fabimacptx-cli \
  --features o3-canonical,live-iogpu --target-dir "$d"
python3 -B benchmarks/cuda/frontends.py prepare --canonical
python3 -B benchmarks/cuda/frontends.py build "$d/new.jsonl" --canonical --run
```

To summarize the stored measurements offline, run

```sh
b=benchmarks/cuda/frontends.py
r=benchmarks/cuda/results/frontend-canonical
python3 -B "$b" build "$r-build.jsonl" --canonical
python3 -B "$b" pointwise "$r-pointwise-before.jsonl"
python3 -B "$b" pointwise "$r-pointwise-after.jsonl" --canonical
```

For live reproduction use the [dedicated-host gates](../../README.md).
Run `smoke` with `--canonical --run` and check recovery counters before
using `pointwise` with the same flags and a fresh output path.
