# Resident replay on the M1 Ultra

The [follow-up comparison](adapter-compact.md) tests compact output snapshots
against the full snapshots measured here.

On 16 December 2026, keeping the Direct IOGPU arena resident cut warm
logical copy volume **76.7%** across the 23 approved cases. Textual AIR
dispatch improved **1.17×** over [full staging](adapter-latency.md), with
lower warm times in 21 cases. The five arenas of at least 2 MiB improved
**1.71×**. Metal still led warm end-to-end execution by **1.08×** overall.

## Matched timings

The [four rotating rounds](results/m1-ultra-26B131-adapter-resident.jsonl)
ran on Mac13,2, 48-core AGXG13X, OS build 26B131. All 8,096 commands passed
full output checks. The recovery count held at 1. KIR used O3, strict FP
and batch-slot-zero scoreboarding. Both clients used the same six entry
points, fixtures and output references. Each KIR launch required exact
qualification. These results do not cover variable inputs or arbitrary shaders.

| Path | Build | First result | Warm dispatch | GPU |
|---|---:|---:|---:|---:|
| Apple Metal, linked library | 1.198 ms | 3.892 ms | 309.38 µs | 32.33 µs |
| KIR, textual AIR | 0.894 ms | 2.996 ms | 295.73 µs | 21.46 µs |
| KIR, linked library | 102.652 ms | 105.530 ms | 301.52 µs | 21.63 µs |
| KIR, linked library with AIR pack | 1.114 ms | 3.086 ms | 309.63 µs | 21.08 µs |

| Apple time / KIR time | Build | First result | Warm dispatch | GPU |
|---|---:|---:|---:|---:|
| Textual AIR | 1.317× | 1.004× | 0.930× | 1.699× |
| Linked library | 0.012× | 0.035× | 0.935× | 1.654× |
| Linked library with AIR pack | 1.059× | 0.949× | 0.930× | 1.678× |

Times are medians across cases. Ratios are geometric means of paired case
times. Above 1× favors KIR. The large arrays explain why Metal wins paired
warm latency despite KIR's lower median. Textual AIR won 21 builds, 17 first
results, 12 warm dispatches and 22 GPU intervals. The exception on GPU time
was batch sum at 262,144 elements, 31.02 µs for KIR versus 27.12 µs for Metal.

Each run used a fresh process, one first result and 21 warm repeats.
We took the median per run, then per case across four rounds. Warm timing
covers command creation through synchronized completion, including KIR
checks. Both clients reset inputs before timing and compare every output
byte afterwards. Build includes KIR's deferred compilation. The optional
AIR pack is built offline. See [timing definitions](adapter-latency.md#what-the-timer-includes).

## Where the savings came from

| Warm dispatch | Earlier KIR | Resident KIR | Metal | KIR improvement |
|---|---:|---:|---:|---:|
| Vector add, 1,048,576 | 2,372.65 µs | 929.44 µs | 463.50 µs | 2.55× |
| Vector add, 262,144 | 832.73 µs | 558.35 µs | 372.23 µs | 1.49× |
| Four FMA chains, 262,144 | 852.48 µs | 537.25 µs | 377.10 µs | 1.59× |
| Serial FMA, 262,144 | 870.19 µs | 565.71 µs | 378.42 µs | 1.54× |
| Batch sum, 262,144 | 658.60 µs | 412.62 µs | 321.83 µs | 1.60× |
| GEMM, 128 × 128 | 338.71 µs | 315.00 µs | 377.90 µs | 1.08× |

The earlier KIR column uses the [prior four rounds](results/m1-ultra-26B131-adapter-latency.jsonl).
Both KIR columns use textual AIR. The campaigns ran separately. Apple's own
warm times improved 1.024× between them. The resident run's KIR GPU intervals
were **1.26× longer** than in the earlier campaign despite identical pinned
code. The measurements do not identify the cause. The end-to-end gain came
from the host path. The largest vector add still took 929.44 µs through
completion with only 58.71 µs in the GPU interval. Full comparisons and
synchronous queue waits remain costs.

For one warm dispatch of each fixture, the old path copied 72,944,688 bytes.
That count reconstructs one full upload and readback plus two copies of the
span covering changed chunks. The new counters total 16,967,192 bytes,
8,483,596 each way. For the largest vector add, copies fell from 33,560,576
to 8,391,680 bytes. These are logical payload copies. The totals exclude
read-only scans, command data, guards, fixture resets and external checks.
They do not measure physical DRAM traffic.

## What changed

The [replay worker](../../crates/agx-iogpu/src/resident.rs) uploads the input
once and keeps the GPU allocation, uniforms and command stream. The first
completed result must match the pinned output digest. The worker remembers
which 4 KiB chunks differ from the input. Adjacent chunks form a run.

The next invocation checks the whole host input. The worker can restore the
runs concurrently, but it must wait for confirmation before submitting.
After completion it verifies every byte in the mapping, including gaps and
padding, against the immutable result. The host then receives the changed
runs from that verified snapshot. A failed gate, guard, comparison or health
check prevents publication. Every successful request includes a new GPU job.

Large scans use synchronous Grand Central Dispatch with 384 KiB chunks.
Input comparisons switch at 2 MiB and copies at 4 MiB. From 640 KiB the
post-dispatch health check and readback scan can run concurrently. Smaller
operations avoid the scheduling cost. These thresholds were measured on
this M1 Ultra.

## Incremental measurements

Each [step](results/m1-ultra-26B131-adapter-memory-steps.jsonl) is one
textual AIR sweep over the 23 cases with 21 warm runs per case. Speedups
are geometric means of paired warm times relative to the saved staging
executable. Use the four-round comparison above for conclusions.

| Cumulative step | Median warm | 1M vector add | Speedup |
|---|---:|---:|---:|
| Full staging | 363.92 µs | 2,251.38 µs | 1.000× |
| Resident mapping and changed runs | 331.25 µs | 1,653.8 µs | 1.051× |
| Parallel scans and copies from 512 KiB | 312.88 µs | 1,302.2 µs | 1.044× |
| Prepare during input comparison and raise thresholds | 339.17 µs | 1,015.6 µs | 1.080× |
| Tune chunk size and thresholds | 297.50 µs | 1,113.5 µs | 1.146× |
| Overlap the health check and scan, parallel copies from 4 MiB | 297.00 µs | 929.7 µs | 1.193× |

## Reproduce

Follow the [hardware qualification and build instructions](../../docs/metal-compute-adapter.md#hardware-qualification)
and [comparison procedure](adapter-latency.md#reproduce) with a fresh results
path. The client checks every upload and publication count. The fixture
runner independently computes the changed chunks from the input and reference.
Recompute the reported summaries offline with

```sh
r=benchmarks/metal/results/m1-ultra-26B131-adapter
python3 -B benchmarks/metal/adapter_latency.py "$r-resident.jsonl"
python3 -B benchmarks/metal/adapter_latency.py "$r-memory-steps.jsonl" --memory-steps
```
