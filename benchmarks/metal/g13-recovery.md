# G13 compute state and the M1 Ultra recovery

On Mac13,2 with macOS 27.2.1 (26B131), direct HD luminance dispatch 34 returned status `0xb`. The GPU recovery count went from 0 to 1. **The transport allocated one 16 KiB page for compute state. The GPU writes far beyond that page when it saves state.** The same sizing mistake affected the single-dispatch, D1, D2 and batch paths.

## Evidence

1. The local GPU event recorded a BIF0 write at `0x1501fc7f80` from requestor `0xa3`. The system log shows the restart on channel 38. [Asahi's G13 decoder](https://github.com/AsahiLinux/linux/blob/201be96df5654336bdcbe1da2103f193d7a0b940/drivers/gpu/drm/asahi/regs.rs#L396-L398) identifies that requestor as `dCDM_KS(1)`. The event contains no resource map.
2. Five independent allocation-only runs on the same host reproduced the layout below. They used the original queue, four segment mappings, command mapping, guarded HD allocation and resource order. The S2b binary contained no submission trap. These are reconstructed addresses. The original process had already exited.
3. In every reconstruction, the fault was at **state + `0x7f80`**, or `0x3f80` bytes past the exclusive end of the old mapping. The HD output ends at `0x1501fa4000`. The old verifier checked only four bytes at the state base.
4. After the fix, the GPU left nonzero bytes in the previously unmapped 128-byte region starting at that same offset. The batch probe clears state once before use and reads it after completion. It reports one past the last nonzero byte and a boolean for that region. A zero result cannot rule out zero-valued writes. No state contents are exported.

| Pool 5 object | Reconstructed start | Old mapped bytes | Corrected bytes |
|---|---:|---:|---:|
| HD arena with guards | `0x1500000000` | `0x1fa8000` | unchanged |
| Shader uniform data | `0x1501fb0000` | `0x4000` | unchanged |
| CDM stream | `0x1501fb8000` | `0x4000` | unchanged |
| Compute state | `0x1501fc0000` | `0x4000` | `0x44000` |

## Layout and correction

Same-build Metal observations (local AG7 trace §2.4, AG8 A2 §2.3 and the M1 Pro capture comparison §3.5) place command fields `+0x58` and `+0x70` in the same writable object. Their separation is `0x3bd00` on M1 Ultra and `0xf600` on M1 Pro. Four consecutive 64-bit slots start at that offset. Shader uniforms have their own USC pointer. The direct transport had incorrectly pointed `+0x70` at the shader's read-only data and left three pointers zero.

The [T6002 configuration](https://github.com/AsahiLinux/linux/blob/201be96df5654336bdcbe1da2103f193d7a0b940/drivers/gpu/drm/asahi/hw/t600x.rs#L46-L64) and [compute state allocation](https://github.com/AsahiLinux/linux/blob/201be96df5654336bdcbe1da2103f193d7a0b940/drivers/gpu/drm/asahi/queue/compute.rs#L80-L89) agree with the Ultra offset and four slots. For another cross-check, `0x900 + clusters × 0x7680` fits the [one-cluster M1 value](https://github.com/AsahiLinux/linux/blob/201be96df5654336bdcbe1da2103f193d7a0b940/drivers/gpu/drm/asahi/hw/t8103.rs#L16-L26) of `0x7f80` and both macOS offsets. This arithmetic is an inference. The implementation uses explicit per-model offsets.

The [transport](../../crates/agx-iogpu/src/transport.rs) conservatively reserves the larger observed mapping on both machines. It checks mapped and resident lengths and clears the whole area. The [verifier](../../crates/agx-iogpu/src/builder.rs) requires the full writable range and matching tail slots. Batch runs also reject nonzero bytes beyond the four slots. The [regression](../../crates/agx-iogpu/tests/iogpu_wire.rs) failed against the original verifier. The M1 Pro layout has offline checks only in this rerun.

## Dedicated-host validation

The corrected allocation-only probe returned `0x44000` mapped and resident at the same state base. The single-write probe, five residual replays, one HD replay and 65 HD replays passed in sequence. The original one-page layout was never submitted again.

The [original-tier HD check](results/m1-ultra-hd-state-26B131.jsonl) then passed 128 timed O2 replays. The GPU changed the 128-byte region starting at `+0x7f80`. The last nonzero byte was at `+0x3545c`, well beyond the old allocation and within the new prefix. This is strong evidence for the cause even though the historical mapping was lost. The O2 and O3 HD code hashes matched.

D1 passed vector addition, multiplication, instruction cache invalidation and 16 soak dispatches (5.79 µs median). D2 passed PTX SAXPY with 24 inactive lanes and shared reverse across two SIMD groups. The 32 small SAXPY measurements had a 5.08 µs median and a 663.38 µs maximum. The 65,536-element case reached 105.43 GB/s effective throughput from logical bytes. All guards held. The host recovery count stayed at 1 and the last recovery time was unchanged.

## Three-way comparison

[M1 Ultra results](results/m1-ultra-direct-26B131.jsonl) cover six rounds, eight cases, 65 timed replays per case and one verification dispatch before timing. Each path completed 3,120 timed dispatches. Native G13 ran O3. All 48 direct batches passed. Eight left nonzero compute state beyond 16 KiB, including six with changes at the old fault region.

GPU times are medians of the six round medians in µs. The last columns give medians of per-round p90s. Ratios divide hand-written Metal by direct G13 time. The range uses each round's paired medians.

| Workload | Lanes | Metal | KIR via Metal | Native G13 | Metal / G13 | Paired range | Metal p90 | G13 p90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual add | 32,768 | 15.35 | 16.00 | 6.35 | 2.42× | 2.25–3.84× | 64.98 | 78.90 |
| HD luminance | 2,073,600 | 76.56 | 81.42 | 54.62 | 1.40× | 1.19–1.59× | 360.23 | 350.21 |
| Momentum SGD | 1,048,576 | 66.92 | 63.35 | 37.75 | 1.77× | 1.25–1.98× | 363.88 | 145.25 |
| Squared distance | 1,048,576 | 68.42 | 68.50 | 29.96 | 2.28× | 1.47–2.86× | 345.48 | 382.77 |
| Repeated read | 1,024 | 8.98 | 8.98 | 5.81 | 1.54× | 1.38–1.63× | 63.88 | 52.92 |
| Read after write | 1,024 | 9.02 | 9.04 | 5.77 | 1.56× | 1.28–1.67× | 38.38 | 19.75 |
| Fused chain | 1,024 | 8.98 | 9.00 | 5.77 | 1.56× | 1.11–1.71× | 31.00 | 7.92 |
| Fused chain | 262,144 | 38.54 | 38.31 | 11.67 | 3.30× | 2.61–3.92× | 234.56 | 81.77 |

The [runner](direct.py) rotates case order and alternates direct first and last. Every path restores the input and checks the full arena on each replay outside timing. The direct path also checks guard words. Both Metal paths use command-buffer GPU timestamps. Direct uses IOGPU completion-event timestamps. Differences include driver scheduling and timestamp boundaries, so the ratios describe this execution protocol. They cannot isolate shader throughput or compiler quality. The [earlier Metal comparison](tiers.md) only reset in-place cases. Avoid mixing times across protocols. Four separate dependent dispatches cannot be timed by the current single-dispatch direct replay API, so only the fused chain is included here.

## Reproduce

Follow the [four live opt-ins](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only) on a dedicated, qualified Mac. Direct submissions can reset the GPU or panic macOS. Run each stage only after its predecessor passes with no recovery. The legacy layout is available exclusively for allocation-only inspection.

```sh
cargo test -p agx-iogpu --test iogpu_wire
cargo build --release -p agx-iogpu --features live-iogpu-s2b --bin agx-iogpu-probe --target-dir target/fault-s2
target/fault-s2/release/agx-iogpu-probe s2b-hd-legacy
target/fault-s2/release/agx-iogpu-probe s2b-hd
cargo build --release -p agx-iogpu --features live-iogpu --bin agx-iogpu-probe
target/release/agx-iogpu-probe s3
cargo build --release -p kir-runtime --features live-iogpu --example compare_metal
xcrun clang -O3 -fobjc-arc -Wall -Werror -framework Foundation -framework Metal \
  benchmarks/metal/metal.m -o target/metal-bench
target/release/examples/compare_metal --live --O3 --workload residual --iters 5
target/release/examples/compare_metal --live --O3 --workload luma --iters 1
target/release/examples/compare_metal --live --O3 --workload luma --iters 65
target/release/examples/compare_metal --live --O2 --workload luma --iters 128
target/release/agx-iogpu-probe d1
target/release/agx-iogpu-probe d2
python3 benchmarks/metal/direct.py --live --rounds 6 --iters 65 > target/direct.jsonl
python3 benchmarks/metal/direct.py --summarize < target/direct.jsonl
```
