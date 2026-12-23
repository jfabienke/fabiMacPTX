# Native multi-dispatch on the M1 Ultra

For eight independent repetitions of the same approved launch, native
KIR delivered **2.744× the verified throughput of two-queue KIR** and
**1.219× the throughput of Metal with shared inputs**. KIR retained a
**1.263× build advantage** over that Metal control. The five large
cases were effectively tied on verified throughput. Metal's GPU
interval was shorter on four of those five.

## Final comparison

Times in µs. Build and first group are per process. Warm and GPU times
are per dispatch within a group of eight.

| Client | Build | First group | Warm | GPU | Large warm | Large GPU |
|---|---:|---:|---:|---:|---:|---:|
| KIR host | 972 | 7,105 | 167.41 | 23.26 | 249.44 | 67.89 |
| KIR native | 971 | 3,842 | 61.01 | 14.64 | 99.34 | 28.28 |
| Metal independent | 1,222 | 4,854 | 85.42 | 24.28 | 131.77 | 34.33 |
| Metal shared | 1,226 | 4,439 | 74.35 | 18.71 | 100.64 | 21.60 |

Against shared-input Metal, KIR won 21 of 23 builds, 20 first groups,
21 warm throughput comparisons and 16 GPU intervals. The warm speedup
ranged from 1.205× to 1.246× across rounds. The GPU interval ratio was
1.278× overall. The largest warm gains were 2.628× for row sum at
32,768 and 1.806× for GEMM at width 128.

The Metal client also timed encoding through completion alone. Removing
restoration and verification reduced its shared-input cost to 63.06 µs
overall and 66.19 µs for the large cases. KIR's reported times include
both operations. Neither timing measures a sequence of changing inputs.

### Large cases

The large subset has at least 2 MiB per original guarded arena. Ratios
divide Metal shared time by KIR native time. Above 1× favors KIR.

| Workload | KIR warm | Metal warm | Warm ratio | KIR GPU | Metal GPU |
|---|---:|---:|---:|---:|---:|
| VecAdd 262,144 | 87.1 | 92.5 | 1.062× | 17.9 | 18.2 |
| VecAdd 1,048,576 | 151.9 | 175.5 | 1.156× | 37.0 | 33.5 |
| FMA serial 262,144 | 109.2 | 98.8 | 0.905× | 39.1 | 24.6 |
| FMA four 262,144 | 99.6 | 101.3 | 1.017× | 31.0 | 24.5 |
| Batch sum 262,144 | 67.2 | 63.5 | 0.945× | 22.5 | 12.8 |

The large-case warm ratio ranged from 0.993× to 1.039× across the
four rounds. Metal retained a 1.31× GPU throughput lead on this subset.
Profile serial FMA and batched reduction first. Both still trail on
verified throughput as well as GPU time.

### Implementation steps

| Step | First group | Large first group | Warm | Large warm | Warm vs host | Warm vs shared Metal |
|---|---:|---:|---:|---:|---:|---:|
| L06.1 native command | 3,871 | 7,404 | 60.39 | 101.42 | 2.740× | 1.230× |
| L06.2 parallel qualification | 3,842 | 7,119 | 61.01 | 99.34 | 2.744× | 1.219× |

L06.1 checked the other outputs one at a time against the first.
L06.2 schedules the full input scan, peer comparisons and health check
together for large groups. The first large group took 3.8% less time
in the second run. These are successive runs with separately measured
controls. The small warm differences are within round-to-round variation.

## What the group does

The [Objective-C API](../../docs/metal-compute-adapter.md#submit-a-native-batch)
commits one reviewed split launch N times. On Mac13,2 with macOS build
26B131, our own stock Metal VecAdd client emitted N consecutive 36-byte
launch and barrier packets followed by one terminator. For N = 2 and 8,
the end pointer was 72 and 288 bytes from the start, respectively.
The native path uses the same packet boundaries, a separate pipeline
descriptor and uniform block per dispatch, and a single completion token.
The existing single-launch verifier remains strict.

The worker shares proven read-only X/Y, restores each Z separately,
and checks the complete input prefix and all guarded outputs. It can
publish only the final Z after every result passes. Budget for N outputs.
In the largest VecAdd case, eight 4 MiB payloads plus the shared inputs
use about 40 MiB of logical storage. Two-queue replay uses about 24 MiB.
These figures exclude allocation rounding, control buffers and references.

## Measurement protocol

Both runs used the 48-core AGXG13X on 17 December 2026. Each run covered
23 pinned cases, four variants and four rotating rounds. Each process ran
one initial group of eight and 15 warm groups of eight. Each run therefore
covered 47,104 logical dispatches. Recovery count stayed at 1 and the
last recovery timestamp stayed unchanged. A separate live check covered all
seven widths from 2 through 8 on the seven small cases. Only width 8
was benchmarked on all 23 cases.

- **KIR host** uses the [two-queue batch policy](adapter-pipeline.md).
  Its first group includes both qualifications. Subsequent groups submit
  four commands per queue. Its GPU column sums potentially overlapping
  command intervals, so use wall time for throughput comparisons.
- **KIR native** submits one command with eight outputs. Both KIR paths
  start from [textual AIR](../cuda/workloads/scaling.ll), O3, strict FP
  and batch-slot-zero scoreboarding. Build includes the compiler's access
  proof. Approval and full byte checks remain enabled.
- **Metal shared** starts from the linked Metal library. It binds the same
  inputs to each dispatch and uses a separate output stride per launch.
  **Metal independent** uses one complete input and output region per
  launch. Both use a single compute encoder and command buffer. The Metal
  clients restore Z and verify all data and guards in parallel.

Build excludes producing the input artifacts. First group includes setup,
build, allocation, execution and validation. Warm time covers restoring
output data, submitting, waiting and checking results. KIR checks its
retained reference within that timer. The client also reads and compares
the final scoped view outside the timer. Metal resets the whole Z payload.
KIR restores only the changed range derived from the verified snapshot.
Neither client copies a fresh input arena on each warm group.

The [runner](adapter_pipeline.py) takes medians within each process,
then medians across the four rounds per case, then geometric means across
cases. The GPU column measures command intervals divided by eight.
These are throughput measurements for independent repetitions of the
same pinned input. They exclude dependencies and per-launch readback.

## Reproduce

Summarize the [initial run](results/m1-ultra-26B131-adapter-native-initial.jsonl)
and [final run](results/m1-ultra-26B131-adapter-native.jsonl) offline.

```sh
python3 -B benchmarks/metal/adapter_pipeline.py --native \
  benchmarks/metal/results/m1-ultra-26B131-adapter-native-initial.jsonl
python3 -B benchmarks/metal/adapter_pipeline.py --native \
  benchmarks/metal/results/m1-ultra-26B131-adapter-native.jsonl
```

For hardware runs, follow the [dedicated Mac gates](../../docs/metal-compute-adapter.md#hardware-qualification)
and [build the controls](../../docs/metal-compute-adapter.md#reproduce-the-controls).
Use fresh paths. Check the smoke run and recovery counters before scaling up.

```sh
bash benchmarks/metal/build_adapter.sh --live-iogpu
d=target/metal-adapter
python3 -B benchmarks/metal/adapter_pipeline.py "$d/native-smoke.jsonl" \
  --run --smoke native --group 2 --reps 3
python3 -B benchmarks/metal/adapter_pipeline.py "$d/native.jsonl" \
  --run --native --group 8 --reps 15
```
