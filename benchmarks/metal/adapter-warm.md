# Warm dispatch with immutable inputs on the M1 Ultra

The [mapped buffer study](adapter-mapped.md) compares this snapshot API
with scoped GPU reads and measures grouped dispatch throughput.

[Captured replay](../../docs/metal-compute-adapter.md#capture-an-immutable-dispatch)
reduced warm dispatch time in **22 of 23** cases compared with ordinary KIR
replay. The geometric mean speedup was **1.100×**. Against Apple Metal,
captured KIR was **near parity** overall. The four round-level Metal/KIR
ratios were 1.035×, 1.008×, 1.008× and 0.996×. Large buffers still favor Metal.

Capture is opt-in. The application gives up changing inputs and getting a
new writable output on every call. Each repeat submits a fresh GPU job and
verifies the entire result before returning the same immutable `NSData`.
Ordinary replay continues to check the caller's input and update its buffer.

## Paired measurements

[Four rotating rounds](results/m1-ultra-26B131-adapter-warm.jsonl) ran on
17 December 2026 on Mac13,2, 48-core AGXG13X, OS build 26B131. All **8,096**
commands passed full-buffer checks. The recovery count held at 1.
The KIR paths used the same [textual AIR](../cuda/workloads/scaling.ll),
O3, strict FP, batch-slot-zero scoreboarding and 23 pinned launches across
six entry points. Apple loaded the linked `scaling.metallib`.

| Apple time / KIR time | Build | First result | Warm dispatch | GPU interval |
|---|---:|---:|---:|---:|
| [Previous compact client](adapter-compact.md) | 1.319× | 1.097× | 0.926× | 1.595× |
| Current mutable replay | 1.315× | 1.106× | 0.923× | 1.593× |
| Current captured replay | 1.332× | 1.081× | 1.016× | 1.556× |

Above 1× favors KIR. Capture led Metal on 21 builds, 17 first results,
14 warm dispatches and 21 GPU intervals. Mutable warm time was within 0.4%
of the previous client. Capture added 2.3% to first-result latency versus
mutable KIR. The benefit came from host work. In the million-element case,
the GPU interval actually rose from 54.19 to 92.40 µs with capture.

| Warm dispatch in µs | Prior KIR | Mutable KIR | Captured KIR | Metal |
|---|---:|---:|---:|---:|
| Vector add, 1,048,576 | 949.17 | 927.29 | 710.60 | 481.98 |
| Vector add, 262,144 | 529.19 | 564.42 | 469.90 | 398.56 |
| Serial FMA, 262,144 | 564.67 | 576.88 | 495.31 | 401.85 |
| Four FMA chains, 262,144 | 574.40 | 565.96 | 461.65 | 408.71 |
| Batch sum, 262,144 | 427.62 | 424.42 | 377.08 | 351.21 |
| GEMM, 128 × 128 | 335.50 | 333.65 | 308.73 | 397.69 |

Capture sped up all eight arenas of at least 512 KiB by **1.176×** as a
group over mutable KIR. Metal led seven of the eight, by **1.129×**
across the group. For the other 15 cases, capture led Metal by **1.093×**.

## Measurement boundaries

Each case and client ran in a fresh process with one first dispatch and
21 warm repeats. We took medians within each run and then across rounds per
case. Ratios are geometric means of paired case times. The
[build and first-result timers](adapter-latency.md#what-the-timer-includes)
include deferred G13 compilation and charge the first dispatch for capture.

- Metal and mutable KIR reset the fixture before the warm timer, then create
  and encode a command, submit it and wait synchronously.
- Captured KIR times the entire `replayWithError:` call. There is no new
  encoding or mutable input. Restoring device memory, both health checks,
  submission, synchronization and full readback verification are included.
- Every path checks all reference bytes again outside the timer. The capture
  client overwrites and releases its original buffer after the first command.
  It requires an advancing completion timestamp on every repeat.

Across one repeat of each case, capture removes 8,483,596 bytes of host
publication and the input scans. It still restores 8,483,596 bytes to the
resident mapping. Capture keeps an additional 27,988,748 bytes of immutable
output across those cases. These are logical payload totals, excluding
metadata and control data. The cases run separately.

## Implementation steps

A separate [instrumented sweep](results/m1-ultra-26B131-adapter-warm-phases.csv)
of the previous client measured 41 repeats per case. For the largest vector
add, median input matching took 242.5 µs, overlapping 117 µs of preflight
and 130.5 µs of restoration. The completion wait after scheduling took
225.5 µs, including GPU execution. Verification with the
postflight check took 212 µs and host publication took 109 µs. Overlapping
phases and separate medians prevent adding these values to get wall time.

[Exploratory sweeps](results/m1-ultra-26B131-adapter-warm-steps.jsonl)
used 31 repeats per case. Speedups compare each variant with the saved
compact client. Use the paired rounds above for the final comparison.

| Experiment | Warm speedup | 1M vector add | Decision |
|---|---:|---:|---|
| Previous client | 1.000× | 945 µs | Control |
| Poll worker requests for 32 µs | 0.925× | 916 µs | Drop |
| Capture the approved dispatch | 1.078× | 814 µs | Keep opt-in |
| Also overlap large restoration with preflight | 1.079× | 732 µs | Keep for capture |
| Apply that overlap to mutable replay | 0.968× | 957 µs | Keep ordinary input preparation |
| Mutable replay with vectorized equality | 0.994× | 963 µs | Keep standard byte equality |

The worker can restore disjoint changed ranges during preflight if at least
640 KiB changed and no input check is already running. A failed preflight
blocks submission. In separate checks, all 23 modified inputs failed before
submission. Withdrawing the live opt-in after successful repeats on the seven
small cases retired every plan and cleared the last timing.

## Reproduce

For offline summaries, run

```sh
r=benchmarks/metal/results/m1-ultra-26B131-adapter
python3 -B benchmarks/metal/adapter_latency.py "$r-warm.jsonl" --warm-replay
python3 -B benchmarks/metal/adapter_latency.py "$r-warm-steps.jsonl" --warm-steps
```

For live measurement, follow the [dedicated Mac instructions](../../docs/metal-compute-adapter.md#hardware-qualification)
and build the Apple control and the gated client. With both live opt-ins set
and the previous compact executable saved as `$d/prior-compact`, run

```sh
d=target/metal-adapter
bash benchmarks/metal/adapter_latency.sh "$d/stock-scale" "$d/hardware/scale" \
  "$d/scaling.metallib" - "$d/warm.jsonl" "$d/prior-compact" --capture
```

The dash occupies the unused AIR pack argument. To measure capture alone
without a previous executable, run

```sh
python3 -B benchmarks/metal/adapter_cases.py "$d/hardware/scale" --mode replay \
  --air benchmarks/cuda/workloads/scaling.ll --capture --latency --full --reps 21
```
