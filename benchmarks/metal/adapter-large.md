# Large buffers on the M1 Ultra

On 17 December 2026 the optional split output view improved warm dispatch
**1.068× over the previous mapped KIR client** across the five arenas of
at least 2 MiB. Metal still completed those calls **1.152× faster**.
The largest remaining gap was 1M VecAdd, at 664.1 µs for split KIR and
456.8 µs for Metal. Across all 23 cases split KIR was effectively tied
on warm latency and retained a **1.239× build advantage**.

## Release comparison

The [four rotating rounds](results/m1-ultra-26B131-adapter-large.jsonl)
completed 8,096 commands. Each client passed its reference checks.
The recovery count stayed at 1 and the last recovery timestamp was unchanged.
A separate grouped smoke test also passed all 23 split cases with two
eight-command repeat requests per case.

| Apple time / KIR time | Build | First result | Warm dispatch | GPU interval |
|---|---:|---:|---:|---:|
| Previous mapped, all 23 | 1.259× | 1.117× | 0.987× | 1.548× |
| Current mapped, all 23 | 1.231× | 1.113× | 0.992× | 1.531× |
| Split, all 23 | 1.239× | 1.120× | 1.002× | 1.534× |
| Current mapped, five large | 1.420× | 0.922× | 0.818× | 1.091× |
| Split, five large | 1.450× | 0.949× | 0.868× | 1.111× |

Above 1× favors KIR. Split KIR won 21 builds, 19 first results, 12 warm
dispatches and 22 GPU intervals. The four all-case warm ratios ranged
from 0.953× to 1.032×. Metal won all five large warm comparisons.

| Warm dispatch in µs | Metal | Prior mapped | Current mapped | Split |
|---|---:|---:|---:|---:|
| VecAdd 262,144 | 390.9 | 446.2 | 452.6 | 407.5 |
| VecAdd 1,048,576 | 456.8 | 716.7 | 667.4 | 664.1 |
| FMA serial 262,144 | 399.0 | 478.8 | 486.7 | 423.6 |
| FMA four 262,144 | 379.2 | 450.4 | 454.0 | 420.3 |
| Batch sum 262,144 | 332.5 | 366.9 | 366.6 | 377.3 |

Split improved four of five large warm times over prior KIR, with
1.040–1.070× aggregate speedups in the individual rounds. Batch sum
regressed 2.8%. The largest VecAdd also showed a GPU interval regression
from 59.8 to 85.4 µs, even with faster end-to-end execution. Its current
contiguous GPU interval was 56.5 µs. The default contiguous path improved
large warm latency only 1.007× in aggregate. The split API stays opt-in.

## What changed

[The API guide](../../docs/metal-compute-adapter.md#read-only-the-resident-output)
shows how to request a standalone output. Existing clients can keep
`commitResidentWithError:` and the full contiguous arena. The new
`commitResidentOutputWithError:` returns Z alone. Neither API copies
the result back into the caller's original buffer.

- **L01** uses 1 MiB comparison tasks on mapped arenas of at least 2 MiB.
  The final version chooses restore chunks separately, keeping 384 KiB
  when less than 2 MiB needs rewriting.
- **L02** binds X/Y and Z to separate GPU allocations. It preserves the
  original guard bytes, adds a transport guard to each allocation and
  verifies both after every command. The first digest resumes from the
  last fully verified input checkpoint. Repeats retain reference runs
  only for the output allocation.
- **L03** decodes the selected Tier-1 program, re-encodes it and requires
  byte equality with the approved native code. An integer range analysis
  checks every reachable device access against the launch and the three
  payload extents. It rejects ambiguous addresses, writes to inputs and
  reads from Z. A read-only resource declaration does not prove hardware
  write isolation. **Full input verification remains enabled.**
- **L04** lets the worker sleep once after observing scheduling on an
  empty ring. It reserves 80 µs from the previous wait for active polling
  and caps the requested sleep at 140 µs. This only applies to repeated
  mapped launches of at least 2 MiB. The completion token, acquire fence,
  timeout, health checks and output checks remain mandatory.

## Incremental measurements

Each experiment in the [step measurements](results/m1-ultra-26B131-adapter-large-steps.csv)
used six rounds over the five large cases, alternating two clients or
running all six permutations of three clients. Each row represents one
process, a first command and the medians of 41 warm commands. Times below
are geometric means of the five per-case medians across rounds.

| Experiment | Warm time before → after | Speedup |
|---|---:|---:|
| L01, 384 KiB → 1 MiB for both operations | 466.3 → 452.2 µs | 1.031× |
| L02, L01 → separate input and output | 470.4 → 442.1 µs | 1.064× |
| L03, L02 → require compiler bounds | 442.1 → 435.5 µs | 1.015× |
| L04, continuous polling → bounded sleep | 451.8 → 460.1 µs | 0.982× |
| L04, continuous polling → bounded sleep and smaller restores | 451.8 → 453.1 µs | 0.997× |

The proof runs once, before the first command. Its warm difference is
noise. L02 and L03 used the same independently reviewed launches. Build
times were 848.3 and 841.7 µs respectively. Separate experiments have
different controls, so multiplying their speedups would be misleading.

### Completion latency

The instrumented contiguous client recorded host uptime before and after
submission, when the scheduled token was observed and after completion.
It also sampled the worker's thread CPU clock around the wait. Samples
were buffered until teardown. GPU durations come from the two timestamps
in each completion record. There is no subtraction across clock domains.

| Five large cases | Continuous polling | Final policy |
|---|---:|---:|
| Submission trap | 28.0 µs | 28.3 µs |
| Return from trap to observing scheduled token | 0.8 µs | 0.7 µs |
| Return from trap to completion | 242.6 µs | 247.0 µs |
| Worker CPU time during wait | 241.5 µs | 71.5 µs |
| GPU interval | 51.8 µs | 52.8 µs |

On the largest VecAdd, the worker used 268.7 → 82.4 µs of CPU time during
a 269.2 → 266.2 µs wait. The original worker was already awake and polling
for almost the entire wait. The measurements cannot divide the residual
between queueing, firmware and driver delivery. Fixed 80 and 140 µs sleeps
and user-initiated worker priority did not consistently reduce completion
latency. We kept the bounded sleep for its **70% reduction in polling CPU
time** across the five cases. No worker priority change shipped.

## Method and reproduction

The release comparison ran on the 48-core M1 Ultra, Mac13,2, AGXG13X,
macOS build 26B131. Four rotating rounds each ran the same 23 fixtures
with four clients, one first result and 21 warm commands per process.
The KIR clients used textual AIR, O3, strict FP and batch-slot-zero
scoreboarding. Metal used a linked library. Build time includes deferred
binding, compilation and the split proof. It excludes offline library
generation. Per-case times are medians of the four process medians.
Speedups are geometric means of paired case ratios.

The [timer boundaries](adapter-latency.md#what-the-timer-includes) include
internal verification and synchronization. Metal resets inputs outside the
timer and encodes a fresh command. KIR times the complete fixed-launch
request including restoration. After timing, the client checks the entire
exposed view against independent fixture bytes. The split client reads
only Z at that point, which may affect the next command's cache state.
All KIR modes check the full arena internally. These results apply to the
exact pinned launches.

Summarize the saved measurements offline with

```sh
python3 -B benchmarks/metal/adapter_latency.py --large \
  benchmarks/metal/results/m1-ultra-26B131-adapter-large.jsonl
```

For a live comparison, follow the [dedicated Mac requirements](../../docs/metal-compute-adapter.md#hardware-qualification).
Use the saved pre-L01 mapped executable for the baseline, the new gated
build for the other KIR paths and a fresh results path.

```sh
d=target/metal-adapter
bash benchmarks/metal/adapter_latency.sh --large "$d/stock-scale" \
  "$d/perf/large-buffers/before" "$d/hardware/scale" \
  "$d/scaling.metallib" "$d/large.jsonl"
```
