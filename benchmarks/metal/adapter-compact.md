# Compact snapshots and first-result latency on the M1 Ultra

The [follow-up study](adapter-warm.md) compares mutable dispatch with
immutable command capture on the same fixtures.

KIR reached the first result **1.10× faster** than the previous resident
adapter and **1.13× faster** than Apple Metal across the 23 approved cases.
All eight arenas of at least 512 KiB improved over the previous adapter,
by **1.29×** as a group. The main gains were in first use and retained
memory. Apple still led warm dispatch by **1.07×**.

## Paired results

The [raw comparison](results/m1-ultra-26B131-adapter-compact.jsonl) covers four
rotating rounds on Mac13,2, AGXG13X, OS build 26B131, 16 December 2026.
Each client ran once per case per round in a fresh process, with one first
dispatch and 21 warm repeats. All 8,096 commands passed the independent
full-buffer check. The recovery count held at 1.

| Reference time / updated textual AIR time | Build | First result | Warm dispatch | GPU |
|---|---:|---:|---:|---:|
| Previous resident adapter, textual AIR | 0.990× | 1.098× | 1.023× | 0.999× |
| Apple Metal, linked library | 1.300× | 1.133× | 0.931× | 1.558× |

Above 1× favors updated KIR. We compare per-case medians using the geometric
mean of paired ratios. The GPU timings of both KIR versions were essentially
equal. KIR led Apple on GPU time in 22 cases, build time in 21, first result
in 17 and warm dispatch in 11. For the same linked library with a trusted
prebuilt AIR pack, Apple time divided by KIR time was 1.045× for build,
1.054× for first result, 0.900× for warm dispatch and 1.600× on the GPU.
The pack's offline generation cost is excluded.

| Case | Prior first | New first | Metal first | Prior warm | New warm | Metal warm |
|---|---:|---:|---:|---:|---:|---:|
| Vector add, 1,048,576 | 21.41 ms | 15.72 ms | 6.49 ms | 937 µs | 939 µs | 458 µs |
| Vector add, 262,144 | 6.46 ms | 5.03 ms | 4.93 ms | 566 µs | 538 µs | 396 µs |
| Four FMA chains, 262,144 | 6.99 ms | 5.15 ms | 4.98 ms | 555 µs | 537 µs | 381 µs |
| Serial FMA, 262,144 | 6.71 ms | 5.08 ms | 4.79 ms | 538 µs | 543 µs | 373 µs |
| Batch sum, 262,144 | 5.38 ms | 3.73 ms | 6.25 ms | 445 µs | 423 µs | 331 µs |

Both textual AIR clients used the same [input](../cuda/workloads/scaling.ll),
O3, strict FP, batch-slot-zero scoreboarding, launch pins and fixtures.
Build includes deferred G13 compilation. First result includes that work
and all host checks through completion. Warm dispatch excludes the common
fixture reset and the benchmark's independent check. See the [timer
definitions](adapter-latency.md#what-the-timer-includes).

## Memory accounting and validation

The [previous worker](adapter-memory.md) saved a full copy of the first
verified output. The updated worker retains only runs of changed 4 KiB
chunks. It checks all unchanged bytes against the original input on every
completion. Across one snapshot per case, retained output data fell from
27,988,748 to 8,483,596 bytes, **69.7% less**. Including the immutable
inputs, the two reference payloads shrank **34.8%**. These sums exclude
metadata, device allocations and temporary digest state. Each case runs
in its own process, so these figures do not represent peak process memory.

First use computes SHA-256 checkpoints every 64 KiB. Exact byte equality
allows the output hash to resume after the matching prefix. It hashes the
entire suffix, even if later chunks match again. The worker checks the same
approved digest and drops the checkpoints before saving the changed runs.
On inputs of at least 512 KiB, hashing can overlap compilation and allocation.
See the [replay contract](../../docs/metal-compute-adapter.md#replay-an-already-qualified-launch).

## Other experiments

[Single sweeps](results/m1-ultra-26B131-adapter-compact-steps.jsonl) cover 23
cases and 21 warm repeats per step. The table shows prior resident time
divided by each experiment's time. Use the rotating comparison above for
the final performance claims.

| Experiment | First | Warm | Decision |
|---|---:|---:|---|
| Balanced chunks up to 896 KiB | 0.949× | 0.997× | Keep original 384 KiB chunks |
| Compact snapshots | 0.993× | 0.993× | Retain for smaller memory footprint |
| Compact snapshots with user-initiated worker priority | 0.966× | 0.988× | Keep default scheduling |
| Compact snapshots and SHA-256 checkpoints | 1.004× | 0.947× | Test with concurrent hashing |
| Add concurrent hashing | 1.036× | 0.995× | Confirmed in paired rounds |
| Also restore immediately after verification | 1.100× | 1.019× | Drop extra final reset. Million-element warm latency rose to 1,014 µs |

A separate [read experiment](results/m1-ultra-26B131-adapter-reads.jsonl)
tested the five large cases in the table above. We ran six permutations
of three modes with 31 repeats, checking all 2,880 commands. Each mode
allocated an extra host copy. Just before submission, the control skipped
the extra comparison, the host mode compared the input with the host copy,
and the mapped mode compared the input with the restored GPU mapping.
The same normal checks ran in all modes. Compared with the control, host
reads increased warm time by 23% and mapped reads by 25%. Mapped reads
also increased GPU intervals by 38%. The data do not establish why earlier
GPU timings varied. Neither extra comparison ships in the adapter.

## Reproduce

For the paired run, save the previous full-snapshot client before rebuilding.
Follow the [dedicated Mac instructions](../../docs/metal-compute-adapter.md#hardware-qualification)
and build the Metal control and AIR pack. With both live opt-ins set, run

```sh
d=target/metal-adapter
bash benchmarks/metal/adapter_latency.sh "$d/stock-scale" "$d/hardware/scale" \
  "$d/scaling.metallib" "$d/scaling.airpack" "$d/paired.jsonl" "$d/prior-resident"
```

Omit the last argument to run the usual four library paths instead.
Recompute the saved summaries offline with

```sh
r=benchmarks/metal/results/m1-ultra-26B131-adapter
python3 -B benchmarks/metal/adapter_latency.py "$r-compact.jsonl" --paired-replay
python3 -B benchmarks/metal/adapter_latency.py "$r-compact-steps.jsonl" --compact-steps
```
