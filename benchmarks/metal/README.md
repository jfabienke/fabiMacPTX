# Native Metal and KIR on Apple M1 Ultra

For the opt-in Objective-C clients, see the [compute adapter guide and validation matrix](../../docs/metal-compute-adapter.md), [native multi-dispatch comparison](adapter-native.md), [two-queue pipeline](adapter-pipeline.md), [large-buffer comparison](adapter-large.md), [mapped buffers and grouped dispatch](adapter-mapped.md), [warm dispatch comparison](adapter-warm.md), [compact snapshots](adapter-compact.md), [initial resident measurements](adapter-memory.md) and [earlier staging baseline](adapter-latency.md).

**Current results** are in the [three-way Direct IOGPU comparison and recovery report](g13-recovery.md). The [tier and fusion comparison](tiers.md) measures O1–O3 builds and two Metal shader paths. The original measurements below predate the compute-state correction.

Measured on 2026-12-12, Mac13,2, macOS 27.2.1 build 26B131, AGXG13X. These are individual FP32 kernels from application workloads. They do not measure a complete training step, model or image pipeline.

**KIR had lower first-build latency in all four cases.** Repeated requests favored Metal in three. A direct GPU write fault stopped the paired execution experiment after one complete workload. The results do not establish an overall GPU speed advantage.

## Compiler and Metal measurements

Times are in microseconds. The [five-round data](results/m1-ultra-26B131.jsonl) cover 20 fresh Rust processes and 20 fresh Metal processes. Each row below reports medians across the five rounds. Workload order rotates each round.

| Kernel | Elements | Metal first | KIR first | Metal repeat | KIR repeat | Metal GPU p50 | Metal GPU p90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer residual add | 8 × 4,096 | 1,647.54 | 107.54 | 32.58 | 26.96 | 9.17 | 45.08 |
| RGB to Rec.709 luminance | 1,920 × 1,080 | 1,577.04 | 143.04 | 34.96 | 43.67 | 40.96 | 108.33 |
| Momentum SGD update | 1,048,576 | 1,374.92 | 140.67 | 35.50 | 39.79 | 40.00 | 140.42 |
| Squared distance to a 3D point | 1,048,576 | 1,920.04 | 152.25 | 35.54 | 44.71 | 26.50 | 79.17 |

- **First** measures the first compiler request in a new process after device setup. KIR builds typed SSA, verifies, optimizes and emits Tier-1 and silicon binaries. Metal starts from prepared MSL source and creates a library, function and compute pipeline. Earlier trial runs may have populated Apple's disk cache. These are process startup effects and compiler work together, with no claim of a cold system cache.
- **Repeat** is the median of 21 further requests per process. KIR clears its executable cache before each request. Metal can reuse internal compiler caches. This measures the cost of each API under these conditions. It does not measure reuse of a retained executable.
- **GPU** uses 65 synchronous one-dispatch command buffers per round after one verification dispatch. Metal uses command-buffer GPU timestamps. Each reported percentile is the median of the five corresponding per-round percentiles. GPU clocks and other system activity were uncontrolled.

## Five-round rerun

The [rerun](results/m1-ultra-26B131-rerun.jsonl) used the same host, build and protocol with Rust sources at `c937433`, rustc 1.100.0 and Apple Clang 21.0.0. All 20 workload rounds passed the full-arena checks. The recovery count stayed at 1 across 1,300 timed Metal dispatches. KIR ran on the CPU and Tier-1 simulator. Only Metal has new GPU timings. All columns below are in microseconds.

| Kernel | Metal first | KIR first | Metal repeat | KIR repeat | Metal GPU p50 | Metal GPU p90 |
|---|---:|---:|---:|---:|---:|---:|
| Residual add | 1,870.12 | 111.75 | 32.58 | 28.25 | 9.38 | 51.42 |
| HD luminance | 1,788.29 | 149.88 | 35.71 | 41.42 | 41.42 | 177.25 |
| Momentum SGD | 1,536.54 | 145.71 | 36.25 | 42.29 | 38.33 | 149.71 |
| Squared distance | 1,889.38 | 159.62 | 35.75 | 45.71 | 33.25 | 118.00 |

Both runs gave the same ordering for first and repeat builds. Metal GPU p90 increased on all four workloads. These runs do not isolate the cause of the timing variation.

## Paired GPU execution

Only one [residual-add pair](results/m1-ultra-residual-pair.jsonl) completed in a separate six-round attempt. Metal ran first. Both used 128 groups of 256 lanes, identical input bytes and 65 timed dispatches after verification. Keep these measurements separate from both five-round runs.

| Path | GPU p50 (µs) | GPU p90 (µs) | Submit to completion p50 (µs) |
|---|---:|---:|---:|
| Native Metal | 6.50 | 8.88 | 259.50 |
| Native KIR → G13 → IOGPU | 6.25 | 47.08 | 154.00 |

The 0.25 µs median GPU gap is small relative to the variability. IOGPU had a longer tail and a shorter median host wait. The paths use different timestamp sources. IOGPU reports completion-event timestamps and its host measurement includes segment preparation. Metal host timing starts at commit after command encoding. Both omit compilation, resource setup, fixture generation and readback. The KIR driver uses the existing batch transport to time dispatches, so these numbers do not include the native runtime's per-launch CPU and simulator checks.

## Direct execution incident

The allow-list and read-only preflight passed. The residual smoke run and paired residual run both passed with intact guards and recovery count 0. During the first HD luminance run, direct dispatch 34 returned status `0xb`. macOS recorded a **BIF0 page fault** for `compare_metal` with `is_read=false`. The GPU recovery counter rose from 0 to 1. The host report was `gpuEvent-compare_metal-2026-12-12-155312.ips`.

The harness stopped and suspended direct compute on Mac13,2. No direct luminance timing was accepted. Momentum SGD and distance did not run through IOGPU in this attempt. [Allocation reconstruction and hardware validation](g13-recovery.md) later identified the undersized compute state and qualified the corrected path.

Run `cargo test -p kir-runtime --example compare_metal` for the offline HD fixture. It checks four contiguous FP32 planes in a 33,177,600-byte arena, their rebased addresses and the encoded launch of 8,100 groups of 256 threads. It uses synthetic addresses. The actual arena address for dispatch 34 was never recorded. A passing layout test cannot explain the fault.

### Comparing the fault with Asahi's findings

The incident report records a write to `0x1501fc7f80` from requestor `0xa3`. With [16 KiB UAT pages](https://asahilinux.org/docs/hw/soc/agx/), this is 128 bytes before the next page. Page alignment alone cannot identify the allocation. Asahi's [G13 fault decoder](https://github.com/AsahiLinux/linux/blob/201be96df5654336bdcbe1da2103f193d7a0b940/drivers/gpu/drm/asahi/regs.rs#L396-L398) labels this unit `dCDM_KS(1)`. If macOS preserves that numbering, investigate compute data manager state alongside shader writes.

Asahi's [T6002 configuration](https://github.com/AsahiLinux/linux/blob/201be96df5654336bdcbe1da2103f193d7a0b940/drivers/gpu/drm/asahi/hw/t600x.rs#L46-L64) and [compute allocation](https://github.com/AsahiLinux/linux/blob/201be96df5654336bdcbe1da2103f193d7a0b940/drivers/gpu/drm/asahi/queue/compute.rs#L80-L89) reserve `0x3bd20` bytes for preemption state. Our original transport supplied only `0x4000` writable bytes at command offset `0x58`. The current allocation covers the full range.

Use the [offline reader](fault.py) on a local GPU event. Add one `--mapping NAME GPU_VA BYTES` per recorded range from the **same submission**, using GPU addresses and byte lengths in decimal or hex. Omit mappings when unknown. Keep host reports local.

```sh
python3 benchmarks/metal/fault.py /path/to/gpuEvent.ips
python3 -B -m unittest discover -s benchmarks/metal
```

Compare faults against the logical output, backing allocation, auxiliary buffer, uniforms and CDM stream. A match locates the reported address but cannot prove residency at the time of the write. Keep reconstructed layouts separate from addresses captured during an incident.

## Reproduce the Metal and offline KIR comparison

From the repository root on a Mac with Metal and the macOS SDK, run the following. The commands leave direct IOGPU disabled.

```sh
cargo build --release -p kir-runtime --example compare_metal
xcrun clang -O3 -fobjc-arc -Wall -Werror -framework Foundation -framework Metal \
  benchmarks/metal/metal.m -o target/metal-bench
python3 benchmarks/metal/run.py --rounds 5 --iters 65 > target/metal-results.jsonl
python3 benchmarks/metal/summarize.py < target/metal-results.jsonl
```

Use `--workload residual`, `luma`, `momentum` or `distance` for one workload. The [Rust driver](../../crates/kir-runtime/examples/compare_metal.rs) also runs without Metal on an offline host via `cargo run --release -p kir-runtime --example compare_metal`.

The Rust driver generates deterministic planar FP32 inputs, scalars and an independent scalar reference. Output planes start with a NaN sentinel. The driver validates every byte of the arena using the KIR G13 interpreter and Tier-1 simulator, then sends identical data to a [standalone Metal process](metal.m). Metal uses safe math and explicit FMA. It checks the complete arena after warmup and the final dispatch. The historical direct residual pair predates the current replay checks. Direct batches now validate the first output against the scalar reference, restore the original inputs before every replay and compare every result and trailing guard word after completion. Reset and readback fall outside the timer but can change cache state and dispatch spacing. Collect fresh paired measurements before comparing performance.

The residual kernel adds two tensors. Luminance uses coefficients 0.2126, 0.7152 and 0.0722. SGD writes both the new velocity and weights using momentum 0.9 and learning rate 0.001. Distance sums squared coordinate differences from (0.25, −0.5, 0.125).
