# Mapped output and grouped dispatch on the M1 Ultra

[Resident buffers](../../docs/metal-compute-adapter.md#read-a-resident-buffer-in-place)
eliminated the extra full-output copy needed by [snapshot capture](adapter-warm.md).
Warm latency was effectively unchanged from capture. The first result was
**1.030× faster**. When the application only needed the last result of eight
commands, one worker request improved throughput **1.041×** over eight calls.

## Single-command latency

On 17 December 2026, the 48-core M1 Ultra (Mac13,2, AGXG13X, OS build 26B131)
completed [four rotating rounds](results/m1-ultra-26B131-adapter-mapped.jsonl)
of 23 fixtures with four clients. All 8,096 commands passed the independent
full-buffer comparison. The recovery count held at 1.

| Apple time / KIR time | Build | First result | Warm dispatch | GPU interval |
|---|---:|---:|---:|---:|
| Mutable replay | 1.272× | 1.104× | 0.926× | 1.624× |
| Immutable capture | 1.276× | 1.085× | 1.001× | 1.564× |
| Mapped output | 1.280× | 1.117× | 1.001× | 1.570× |

Above 1× favors KIR. The mapped path led Metal in 21 builds, 15 first results,
15 warm dispatches and all 23 GPU intervals. The four warm ratios ranged
from 0.987× to 1.024×. Across the eight arenas of at least 512 KiB, Metal
was **1.136× faster** through completion. Its lead on the largest vector
add persisted despite KIR's shorter GPU interval of 70.15 versus 88.04 µs.

| Warm dispatch in µs | Mutable | Capture | Mapped | Metal |
|---|---:|---:|---:|---:|
| Vector add, 1,048,576 | 936.81 | 742.54 | 743.96 | 469.88 |
| Vector add, 262,144 | 545.96 | 465.96 | 452.31 | 383.73 |
| Serial FMA, 262,144 | 552.73 | 468.31 | 457.23 | 414.02 |
| Four FMA chains, 262,144 | 528.31 | 469.23 | 465.98 | 378.92 |
| Batch sum, 262,144 | 443.87 | 404.63 | 386.25 | 334.23 |
| GEMM, 128 × 128 | 322.15 | 297.62 | 306.25 | 387.69 |

All KIR clients used [textual AIR](../cuda/workloads/scaling.ll), O3, strict
FP and batch-slot-zero scoreboarding. Apple used the linked Metal library.
Each case ran in a fresh process with one initial result and 21 warm samples.
We took the median per process, then per case across four rounds. Ratios
are geometric means of paired case times. Build includes deferred codegen.

The [timer boundaries](adapter-latency.md#what-the-timer-includes) include
synchronization and internal checks. Apple and mutable KIR encode each
command after resetting the fixture outside the timer. Capture and mapped
KIR reuse a fixed launch and time the entire repeat call. Each external
reference comparison runs afterwards. The mapped client reads the actual
verified GPU arena and checks its address is stable. It also checks that
the original host buffer is unchanged, then overwrites and releases it.

## Memory traffic

Mapped buffers still require an initial upload, a retained input and a
compact verification snapshot. They avoid the extra immutable output copy
of 27,988,748 bytes summed across these cases. No result is copied back to
the original buffer. The application borrows the mapped result for a scoped
read. Every completion still requires checking every byte.

All 23 fixtures initialized their output with a repeated word. The worker
proved the word pattern for each affected span before reusing it. Across one
warm call per case, this replaced 8,483,596 bytes of host-to-mapping copies
with **8,446,044 bytes of in-place CPU fills**, skipping unchanged edges.
The counters describe logical writes. They exclude scans and control data.
Arbitrary initial data may require copies. The tests cover this fallback.

## Eight commands per sample

A [separate four-round comparison](results/m1-ultra-26B131-adapter-groups.jsonl)
alternated eight individual calls with a single request for eight commands.
Both paths restored identical inputs and ran all preflight, completion,
interval, guard, full-output and health checks **on every command**. The
client read and independently checked only the final mapping of each sample.

The worker executed 31,096 commands including initial launches. The recovery
count stayed at 1. The grouped path improved 21 of 23 cases. Round-level
speedups were 1.041×, 1.044×, 1.039× and 1.031×. Median time per command
across cases fell from 293.44 to 285.94 µs. The separate loop also reads
counters after each call. These numbers measure throughput for repeated
identical launches. Use the single-command table for comparisons with Metal.

## Implementation sweeps

The [initial sweeps](results/m1-ultra-26B131-adapter-mapped-steps.jsonl)
ran once per step with 31 repeats per case. Speedups compare the previous
capture executable with each step. The rotating comparisons above are more
representative of sustained performance.

| Step | First | Warm | Decision |
|---|---:|---:|---|
| Scoped read of verified GPU memory | 0.914× | 0.890× | Removes the extra snapshot |
| Add exact in-place restoration | 1.034× | 1.025× | Keep |
| Cache registry keys while reading fresh health | 0.948× | 1.019× | Drop |
| Final mapped API, one command | 1.028× | 1.026× | Measure groups separately |

All 23 altered inputs failed before submission. Withdrawing the live opt-in
after successful groups on the seven smoke cases retired the buffers and
prevented stale reads. Mock tests inject mid-group guard, output, timestamp
and health failures and require the worker to stop without a partial result.

## Reproduce

Recompute the saved results offline with

```sh
r=benchmarks/metal/results/m1-ultra-26B131-adapter
python3 -B benchmarks/metal/adapter_latency.py "$r-mapped.jsonl" --mapped
python3 -B benchmarks/metal/adapter_latency.py "$r-groups.jsonl" --groups
python3 -B benchmarks/metal/adapter_latency.py "$r-mapped-steps.jsonl" --mapped-steps
```

For live comparisons, first follow the [dedicated Mac requirements](../../docs/metal-compute-adapter.md#hardware-qualification).
Build the Apple control, library and gated KIR client. With both live
opt-ins set and fresh output paths, run

```sh
d=target/metal-adapter
bash benchmarks/metal/adapter_latency.sh --mapped "$d/stock-scale" "$d/hardware/scale" \
  "$d/scaling.metallib" "$d/mapped.jsonl"
bash benchmarks/metal/adapter_latency.sh --groups "$d/hardware/scale" "$d/groups.jsonl"
```
