# Resident buffers for PTX reductions and matrix multiplication

The [G13 access analyzer](../../crates/agx-codegen/src/access.rs) now proves
the buffer bounds of all **69 reviewed launches** across PTX, AIR and
Native KIR. The 11 newly covered PTX cases ran on the M1 Ultra with shared
inputs and separate guarded outputs. Their warm throughput was **1.40×**
Apple Metal's across the 11 sizes. This change enables resident batches
without changing any shader, descriptor or uniform bytes.

## Proof coverage and cost

These [measurements](results/frontend-access.csv) start from the
[pointwise canonicalization](frontend-optimization.md) build. Every row uses
strict O3, the batch-zero scoreboard and 256 threads per group.

| Cumulative step | PTX | AIR | KIR | Total | PTX proof, µs |
|---|---:|---:|---:|---:|---:|
| Pointwise canonicalization | 12/23 | 23/23 | 23/23 | 58/69 (84.1%) | 1.825 |
| Track both words of copied buffer addresses | 20/23 | 23/23 | 23/23 | 66/69 (95.7%) | 2.276 |
| Recognize scaled row and column expressions | 23/23 | 23/23 | 23/23 | 69/69 (100%) | 2.813 |

Only matching, unchanged halves of the same relocation qualify. Loads must
use X or Y and stores must use Z. This covers five reductions and three
single-row matrix launches. For the three four-row kernels, the analyzer
proves that the scaled index and masked column use the same group and
thread coefficients. It rejects ambiguous or overflowing arithmetic.
A reduction reads zero bytes from Y.

Proof time includes decoding the scheduled instructions and checking the
native re-encoding. It runs during resident setup, outside compilation and
warm dispatch. Earlier stages returned early on unsupported accesses.
Each time is a geometric mean across 23 cases. Each case takes the median
of three process medians, with 21 samples of 16 checks per process.

## M1 Ultra comparison

Warm wall time and GPU interval in µs per dispatch, each averaged across
the same 11 cases using a geometric mean. Speedups divide Metal's time
by the corresponding frontend's time.

| Path | Wall | Wall speedup | GPU interval | GPU speedup |
|---|---:|---:|---:|---:|
| Metal, linked library | 81.88 | 1.00× | 29.53 | 1.00× |
| PTX → KIR → G13 | 58.60 | 1.40× | 17.91 | 1.65× |
| AIR → KIR → G13 | 58.01 | 1.41× | 17.33 | 1.70× |
| Native KIR → G13 | 56.94 | 1.44× | 16.78 | 1.76× |

| Workload | Sizes | PTX wall | Metal wall | PTX GPU | Metal GPU |
|---|---|---:|---:|---:|---:|
| Single-row sum | 256, 16384, 32768 | 44.85 | 81.67 | 9.19 | 28.05 |
| Batched sums | 16384, 262144 | 51.96 | 57.69 | 11.22 | 8.21 |
| GEMM | 32, 64, 128 | 57.00 | 90.63 | 18.82 | 44.26 |
| Four-row GEMM | 32, 64, 128 | 85.30 | 93.66 | 45.36 | 48.72 |

PTX had lower median wall and GPU times on 10 of 11 inputs. For 262,144
elements reduced in rows of 256, Metal took 65.53 µs wall and 11.57 µs
GPU versus PTX's 69.70 and 22.88 µs. The [row planning follow-up](row-plan.md)
retested this input with a common warp reduction across the three frontends.

The [runner](resident_frontends.py) rotates all four paths through each
position. Each trial discards the first group and times 15 groups of
eight dispatches. Each case uses the median of four trial medians divided
by eight. Both paths restore outputs, submit a single command, wait and
verify the complete inputs, outputs and guards. Wall time includes that
work. Direct IOGPU uses the Rust resident API. Metal uses an Objective-C
client with shared storage. Their GPU intervals come from separate
command timestamp APIs. These are throughput measurements with setup
excluded. They cannot establish a change in single-dispatch latency or
compiler speed.

On Mac13,2 build 26B131, all [33 offline qualifications](results/resident-frontends-qualify.jsonl),
[16 smoke trials](results/resident-frontends-smoke.jsonl) and
[176 timed trials](results/resident-frontends.jsonl) passed.
Recovery count stayed at 1 and the last recovery timestamp was unchanged.
The benchmark checks [fixed launch identities](results/resident-frontends.sha256)
separately from the bounds proof. The Objective-C adapter allowlist is unchanged.

## Reproduce

Use the [source fixtures](frontends.md#reproduce) and fresh output paths.
The following commands run offline. The qualification executable uses
the macOS live feature for linking and performs no submissions in this mode.

```sh
d=target/frontend-proof
cargo build --offline --release -p kir-metal --features o3-canonical,live-iogpu \
  --example frontends --target-dir "$d/build"
python3 -B benchmarks/cuda/frontend_access.py "$d/check.csv" "$d/build/release/examples/frontends"
b=benchmarks/cuda/resident_frontends.py
python3 -B "$b" qualify "$d/qualify-new.jsonl" --run
python3 -B "$b" bench benchmarks/cuda/results/resident-frontends.jsonl
```

For live comparisons, follow the [dedicated Mac gates](../../README.md)
and [build the linked Metal control](../../docs/metal-compute-adapter.md#reproduce-the-controls).
Pass its paths with `--metal` and `--library`. Run `smoke` with a fresh
JSONL path and `--run` first. Use `bench` with another fresh path and
`--run` only after all checks pass and recovery telemetry stays unchanged.
