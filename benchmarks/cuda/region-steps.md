# O3 reductions and matrix multiplication on the M1 Ultra

The optimized Direct G13 kernels improved median GPU time in all 11
cases, with a **1.28× geometric mean speedup** over default O3. They
won 32 of 33 individual round comparisons. All 9,999 timed launches
passed exact output and guard checks. The recovery counter stayed at 1.

The [native Metal comparison](region-metal.md) reruns these optimized
variants and the unchanged vector and FMA kernels against hand-written MSL.

## GPU time by step

Times are p50 in microseconds. The final column of timings adds butterfly
shuffles for reductions or paired loads for matrix multiplication.

| Work per launch | Default O3 | Indexed | Final | Speedup |
|---|---:|---:|---:|---:|
| Sum 256 values | 13.917 | 13.041 | 8.833 | 1.58× |
| Sum 16,384 values | 73.250 | 69.834 | 68.084 | 1.08× |
| Sum 32,768 values | 134.125 | 126.833 | 124.750 | 1.08× |
| Sum 64 rows of 256 | 12.208 | 12.750 | 11.625 | 1.05× |
| Sum 1,024 rows of 256 | 58.875 | 56.833 | 47.458 | 1.24× |
| GEMM 32², one output | 55.625 | 47.125 | 40.958 | 1.36× |
| GEMM 64², one output | 90.125 | 73.375 | 64.792 | 1.39× |
| GEMM 128², one output | 158.500 | 137.042 | 120.875 | 1.31× |
| GEMM 32², four outputs | 79.958 | 62.708 | 60.083 | 1.33× |
| GEMM 64², four outputs | 135.083 | 105.334 | 100.417 | 1.35× |
| GEMM 128², four outputs | 268.083 | 197.042 | 187.917 | 1.43× |

Indexed addressing alone increased the 64-row time by 4.4%. The shorter
shuffle sequence recovered that loss. The 32,768-value sum was slower
in round two, and its median per-round p99 rose from 342 to 1,850 µs.
Three rounds give limited evidence about small gains and tail behavior.

## Choosing the matrix tile

The benchmark compares two existing CUDA kernels. When computing four
outputs per thread reduces the number of cores that can receive a block,
the selector requires that variant to win both calibration rounds. The
[held-out third round](results/region-tiles.csv) confirmed one output per
thread at every size. At 128², that choice took 120.625 µs versus
168.042 µs. Four outputs saved 37.5% of input loads but exposed only 16
blocks versus 64 on the 48-core GPU. Larger grids remain untested. This
rule applies only to the benchmark and leaves application launch shapes
unchanged.

## Compiler changes

The [scaling comparison](scaling.md) identified 11 cases where hand-written
Metal was faster. This follow-up compares Direct G13 with itself on those
same inputs. The default build stays unchanged so the original 634 hardware
qualifications remain reproducible. These opt-in shaders have separate
[reviewed evidence](results/region-steps-pins.json).

| Static G13 instructions | Default O3 | Indexed | Final |
|---|---:|---:|---:|
| Row and batch sum | 430 | 391 | 287 |
| GEMM, one output per thread | 190 | 129 | 128 |
| GEMM, four outputs per thread | 390 | 210 | 209 |

- **Indexed addressing** folds a private, single-use `base + 4 * zext(index)`
  into a 32-bit global load or store. The index is unsigned. Signed offsets,
  shared expressions and other widths keep their existing lowering.
- **Butterfly shuffles** finish the reduction variants. Full-width immediate
  XOR exchanges with clamp 31 can skip segment calculations. The ballot and
  member mask still decide whether the source lane participates.
- **Paired loads** finish the matrix variants. With `--sb batch0`, two
  independent word loads can retire on one wait. The pass admits only
  the two address moves between them and retains the final wait.

The counts describe the decoded shader, including control flow, before
expanding loops. Memory operation counts, barriers, expected bytes and
launch shape match the baseline at each step.

## Measurement protocol

The 48-core M1 Ultra (Mac13,2, AGXG13X, macOS build 26B131) ran the
[same PTX and FP32 cases](scaling.md#measurement-protocol) through KIR
with `--g13 --O3 --fp strict`. Each stage ran once per round for three
rounds. The starting stage rotated each round and round two reversed
the case order. Each trial used one verification dispatch followed by
101 timed launches. GPU time excludes compilation, simulation, input
reset and readback. The host was busy during testing.

Each time in the [full table](results/region-steps.csv) is the median
of three per-round percentiles. Speedups divide the previous stage's
or baseline's p50 by the current p50. Metal and CUDA on NVIDIA hardware
were outside this run.

## Instruments and tail latency

A separate Metal System Trace captured the paired 32×32 Direct IOGPU
kernel. After excluding its verification dispatch, the 101 compute
intervals matched the CLI's p50, p90 and p99 of 40.750, 108.833 and
780.459 µs. Median submit-to-start latency was another 83.584 µs.

| Fragment work active at compute start | Launches | Median duration | Over 100 µs |
|---|---:|---:|---:|
| Yes | 23 | 106.458 µs | 13 |
| No | 78 | 40.688 µs | 0 |

All 13 slow launches coincided with fragment activity at the start.
This association warrants an idle-display control before attributing the
spikes to graphics contention. The [filtered trace](results/region-gemm32-trace.csv)
omits process identities. None of these launches enter the speedup table.

## Reproduction

Regenerate both tables offline from the [recorded rounds](results/region-steps.jsonl).

```sh
python3 -B benchmarks/cuda/region_steps.py --summary benchmarks/cuda/results/region-steps.jsonl
python3 -B benchmarks/cuda/region_steps.py --tiles benchmarks/cuda/results/region-steps.jsonl
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_region_steps.py'
```

For a new run, prepare the [pinned corpus](scaling.md#reproduction) and
build the three variants separately. The offline checks compare the CPU
interpreter, Tier-1 simulator and independent replay of the GPU bytes.

```sh
cargo build --release -p fabimacptx-cli --features live-iogpu
cargo build --release -p fabimacptx-cli --target-dir target/scale-opt/build \
  --features live-iogpu,agx-codegen/o3-indexed
cargo build --release -p fabimacptx-cli --target-dir target/scale-opt/both \
  --features live-iogpu,agx-codegen/o3-indexed,agx-codegen/o3-butterfly
python3 -B benchmarks/cuda/scaling.py
python3 -B benchmarks/cuda/region_steps.py
```

Direct IOGPU can reset the GPU or panic macOS. On the dedicated Mac13,2
only, follow the [four hardware opt-ins](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Stop if a check fails or the recovery counter increases.

```sh
python3 -B benchmarks/cuda/region_steps.py --live --smoke
python3 -B benchmarks/cuda/region_steps.py --live > target/scale-opt/steps.jsonl
```

To profile the same small matrix under those gates, use full Xcode and
a fresh output directory. Set `PID` to the fabimacptx process ID from
the recording. Keep the system trace and XML local.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
out=target/scale-opt/profile
python3 -B benchmarks/cuda/region_trace.py live-record "$out"
xcrun xctrace export --input "$out/matrix.trace" \
  --xpath '/trace-toc/run[@number="1"]/data/table[@schema="metal-gpu-intervals"]' \
  --output "$out/intervals.xml"
python3 -B benchmarks/cuda/region_trace.py extract "$out/intervals.xml" "$PID" "$out/profile.json"
```
