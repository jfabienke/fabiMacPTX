# Two-queue replay on the M1 Ultra

The [native batch follow-up](adapter-native.md) measures the subsequent
single-command KIR path against Metal with shared and independent inputs.

KIR's opt-in worker batching reached **1.844× serial KIR throughput** and
**1.159× two-queue Metal throughput** for groups of eight. Metal with all
eight dispatches in one command buffer was **1.94× faster than KIR**.
All three comparisons held in every one of the 23 cases. Choose the KIR
pipeline for sustained, independent work. The extra queue adds startup
cost and did not improve single-command latency over serial KIR.

## End-to-end results

Measured on 17 December 2026. Times are in microseconds. The last two
columns report elapsed group time per command, including restoration and
verification. The five large cases have at least 2 MiB of guarded data.

| Client | Build | First result | Two-command prime | Single | Group of 8 | Large group of 8 |
|---|---:|---:|---:|---:|---:|---:|
| Serial KIR | 955 | 3,458 | 694 | 303.3 | 303.6 | 436.3 |
| L05.1 prefetch | 961 | 3,463 | 1,805 | 301.6 | 306.1 | 409.9 |
| L05.2 overlap | 964 | 3,477 | 1,807 | 303.5 | 173.3 | 260.8 |
| L05.3 batch | 962 | 3,491 | 1,798 | 304.5 | 164.6 | 247.4 |
| Metal pair | 1,187 | 3,829 | 1,947 | 345.0 | 190.7 | 307.6 |
| Metal batch | 1,201 | 3,857 | 1,252 | 372.0 | 84.9 | 135.2 |

The split KIR pipeline kept a 1.233–1.248× build advantage over the
Metal controls. On large cases, the first KIR result took 6.09 ms versus
5.44 ms for Metal pair. Setting up the second KIR queue cost another
2.35 ms relative to serial KIR during the two-command prime on large cases.

| Throughput comparison | All cases | Large cases | All-case range across rounds |
|---|---:|---:|---:|
| Prefetch vs serial | 0.992× | 1.065× | 0.974–1.002× |
| Overlap vs prefetch | 1.767× | 1.572× | 1.736–1.794× |
| Batch vs overlap | 1.052× | 1.054× | 1.037–1.078× |
| Batch vs serial | 1.844× | 1.763× | 1.813–1.876× |
| Batch vs Metal pair | 1.159× | 1.243× | 1.143–1.163× |
| Batch vs Metal batch | 0.516× | 0.547× | 0.504–0.521× |

Above 1× favors the first named client. Prefetch helped all five large
cases but only eight of 23 overall. Overlap provided the largest gain.
For 1,048,576-element VecAdd, the per-command times were 668.6 µs for
serial KIR, 384.0 µs for KIR batch, 585.2 µs for Metal pair and 261.7 µs
for Metal batch.

### Timing boundaries

This comparison charges both clients for restoring Z and checking all
bytes. The [previous comparison](adapter-large.md) placed Metal's reset
and reference check outside the command timer. To make the difference
visible, the raw rows also report Metal's encode-through-completion time
alone. On the five large cases, the Metal pair client's single-command time
fell from 530.5 to 378.1 µs when excluding that work, versus 446.0 µs for
KIR batch with verification. For Metal batch, the eight-command cost fell
from 135.2 to 78.8 µs per command. Do not infer a general single-command
speedup from the verified group results.

## Comparing equivalent work

The 48-core M1 Ultra (Mac13,2, AGXG13X, macOS build 26B131) ran six
rotating rounds across the 23 approved scaling launches. Each client
compiled once, ran one initial command, primed with two commands, then
alternated a warm single command and a group of eight for 15 samples.
This gives 138 GPU dispatches per process. Every output had its own
restoration and full byte check. The recovery count held at 1 and the
last recovery timestamp stayed unchanged.

KIR used textual AIR, O3, strict FP and batch-slot-zero scoreboarding.
Build includes deferred G13 code generation and the compiler access
proof. Metal used a linked library. Both exclude creation of the input
library artifact. The first result includes setup and a single launch.
Priming time includes activating the additional queues or allocations.
The benchmarks use fixed inputs with a repeated initial output word.
All runs check full buffers within the warm measurement. The KIR client
also checks the final scoped Z view independently after timing.

The [runner](adapter_pipeline.py) records all samples. It takes medians
within each process and then across the six rounds per case. The tables
use geometric means across cases. Throughput divides the measured time
for eight commands by eight. Single-command times are separate measurements.
GPU intervals can overlap on different queues and cannot be summed to
obtain elapsed time.

## Scheduling

- **Serial** uses the existing split output API. One host request runs
  all eight commands in sequence.
- **L05.1 prefetch** uses two resident arenas and queues. Each worker
  restores its arena and checks health while its peer runs. GPU submissions
  remain serial.
- **L05.2 overlap** submits pairs independently. Each worker waits for
  its own completion and checks its own mapping before the pair joins.
- **L05.3 batch** gives each worker four commands at once. The faster
  worker can start its next command without waiting for its peer. There
  are two worker requests and replies per group, down from eight in L05.2.
  Each command retains its own IOGPU submission, completion token, health,
  guard and byte checks. This is host-side batching.
- **Metal pair** uses two independent queues and buffers with four
  single-dispatch command buffers per queue. Each queue restores and
  verifies each command independently.
- **Metal batch** uses one command buffer with eight dispatches and
  eight independent arenas. It resets and verifies those arenas in
  parallel. The extra storage lets Metal use one completion for all eight.
  Its recorded GPU interval spans the entire command buffer.

Only the last logical KIR output is exposed after both workers finish.
The API cannot be used for a dependency from one dispatch to the next.
See the [API and failure semantics](../../docs/metal-compute-adapter.md#pipeline-independent-repetitions).

## Reproduce

Summarize the [raw measurements](results/m1-ultra-26B131-adapter-pipeline.jsonl)
offline from the repository root.

```sh
python3 -B benchmarks/metal/adapter_pipeline.py \
  benchmarks/metal/results/m1-ultra-26B131-adapter-pipeline.jsonl
```

For live testing, follow the [dedicated Mac instructions](../../docs/metal-compute-adapter.md#hardware-qualification).
Build both current scaling clients and the linked Metal library. With
the live opt-ins set, use new paths for every measurement.

```sh
d=target/metal-adapter
python3 -B benchmarks/metal/adapter_pipeline.py "$d/pipeline-smoke.jsonl" \
  --run --smoke prefetch --group 3 --reps 2
python3 -B benchmarks/metal/adapter_pipeline.py "$d/pipeline.jsonl" \
  --run --group 8 --reps 15
```
