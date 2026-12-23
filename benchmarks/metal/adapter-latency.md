# Objective-C adapter latency on the M1 Ultra

This report records the full-staging baseline. See the [resident replay study](adapter-memory.md)
and [compact snapshot comparison](adapter-compact.md) for subsequent measurements.

Measured on 16 December 2026 on the 48-core M1 Ultra (Mac13,2, macOS build
26B131, AGXG13X). This test uses six compute entry points and 23 input sizes
and layouts. The adapter compiles with O3, strict FP and batch-slot-zero
scoreboarding. Both clients use the same guarded buffers and reference bytes.
See [how replay works](../../docs/metal-compute-adapter.md#replay-an-already-qualified-launch)
for the exact-input restriction.

**KIR preserved a compilation advantage and led on GPU time in all 23
cases. Apple still led repeated end-to-end execution.** All 8,096 commands
in the final comparison passed their complete buffer checks. The host
recovery count stayed at 1.

## Results

| Path | Build | First result | Warm dispatch | GPU |
|---|---:|---:|---:|---:|
| Apple Metal, linked library | 1.219 ms | 3.907 ms | 319.02 µs | 31.35 µs |
| KIR, textual AIR | 0.959 ms | 3.137 ms | 321.96 µs | 13.85 µs |
| KIR, linked library | 106.504 ms | 109.122 ms | 306.21 µs | 13.75 µs |
| KIR, linked library with AIR pack | 1.174 ms | 3.335 ms | 313.31 µs | 13.81 µs |

| Apple time / KIR time | Build | First result | Warm dispatch | GPU |
|---|---:|---:|---:|---:|
| Textual AIR | 1.277× | 0.974× | 0.817× | 2.070× |
| Linked library | 0.011× | 0.035× | 0.831× | 2.063× |
| Linked library with AIR pack | 1.046× | 0.927× | 0.815× | 2.066× |

Textual AIR won 21 builds, 15 first results and 10 warm dispatches.
For the same linked library, preimporting the AIR improved runtime build
latency by **91.13×** over spawning `llvm-dis` for six entries. The
preimported path won 17 builds, 13 first results and 9 warm dispatches.

**The largest gap in this baseline was moving and checking large buffers.**
With 1,048,576 vector elements, KIR took 30.58 µs on the GPU and 2,372.65 µs
through completion. Apple took 84.31 µs and 479.04 µs. This version uploaded
and read back the whole arena. With 128 × 128 GEMM the KIR measurements were
35.00 µs and 338.71 µs, versus 115.77 µs and 389.15 µs for Apple. These two
examples use textual AIR.

## What the timer includes

- **Build** sums library import, function lookup, pipeline creation and KIR's
  deferred launch binding and G13 compilation. Queue creation, pin matching
  and GPU work are excluded. The client checks that warm repeats compile nothing.
- **First result** starts with the library input in host memory and the device
  already created. It includes build, queue and buffer setup, initialization,
  encoding, submission, synchronization and KIR's internal readback checks.
  File I/O, process startup, final teardown and the benchmark's independent
  comparison are outside this interval. OS and compiler caches were left intact.
- **Warm dispatch** runs from command-buffer creation through completion.
  Each repeat resets the entire input just before timing. The KIR time
  includes full input matching, transfers, guards, health and output checks.
  Apple uses shared storage. Both paths synchronize on every command.
- **GPU** uses the completion interval reported for that specific dispatch.
  No wall-clock interval is substituted for GPU timestamps. Each replay
  performs fresh GPU work and returns its verified readback.

[Raw trials](results/m1-ultra-26B131-adapter-latency.jsonl) cover four rounds
in rotating path order, with a new process per case and path. Each run has
one first dispatch and 21 measured repeats. We take the median within each
run, then the median across rounds per case. Times below are medians across
cases. Ratios are geometric means of the 23 paired Apple times divided by
the corresponding KIR times. Above 1× favors KIR. A ratio of aggregate
medians can give a different ranking when large buffers dominate some cases.

Apple and both linked KIR modes load the same `scaling.metallib`.
The textual AIR path consumes [scaling.ll](../cuda/workloads/scaling.ll)
from the same source. The optional trusted companion moved 120.40 ms of
disassembly and validation to one offline build and occupied 36,284 bytes.
This build cost is excluded from runtime measurements. All three KIR
paths require the same approved shader and bindings.

## Incremental measurements

Instruments Time Profiler sampled the offline `batch_sum` case (16,384
elements) for three seconds. Of 3,199 sampled stacks, 2,912 included the
interpreter and 283 included the G13 simulator. This estimates CPU work.
It does not include time spent waiting for subprocesses. A separate host
check took 229 ms with `kmutil` and 0.13–0.27 ms for the targeted SDK query.
The two returned identical driver UUIDs.

[Step measurements](results/m1-ultra-26B131-adapter-steps.jsonl) cover the
same 23 textual AIR cases once per step. The original live path used three
repeats and each subsequent step used 21. The final row uses round one
of the balanced comparison. Treat small differences between steps as noisy.

| Cumulative step | First result | Warm dispatch |
|---|---:|---:|
| Original live adapter at `6a1a633` with timers | 536.36 ms | 533.54 ms |
| Keep the queue, recheck identical inputs, validate once | 505.92 ms | 0.316 ms |
| Query the host through the SDK | 205.25 ms | 0.327 ms |
| Reuse staging and skip redundant copies | 205.82 ms | 0.319 ms |
| Match the reviewed output digest before launch and verify readback | 3.55 ms | 0.339 ms |
| Restrict host copies to the changed span | 3.04 ms | 0.309 ms |
| Bind using the arena length and transfer ownership of the initial staging buffer | 3.65 ms | 0.342 ms |

These improvements apply to **exactly qualified replays**. The baseline
runs the CPU interpreter and simulator and submits an additional checked
GPU replay every time. The new mode uses existing differential evidence
and submits one GPU job per request. Its benefit cannot be extrapolated
to workloads with different inputs, arbitrary kernels or a different GPU.

## Reproduce

On the qualified test Mac, follow the [build and host instructions](../../docs/metal-compute-adapter.md#hardware-qualification).
Build both clients, the linked library and the optional companion first.
The live runner requires the two environment opt-ins and a new results path.

```sh
d=target/metal-adapter
bash benchmarks/metal/adapter_latency.sh "$d/stock-scale" "$d/hardware/scale" \
  "$d/scaling.metallib" "$d/scaling.airpack" "$d/latency.jsonl"
```

Recompute the checked-in summaries offline on any host.

```sh
r=benchmarks/metal/results/m1-ultra-26B131-adapter
python3 -B benchmarks/metal/adapter_latency.py "$r-latency.jsonl"
python3 -B benchmarks/metal/adapter_latency.py "$r-steps.jsonl" --steps
```
