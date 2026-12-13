# KIR optimization tiers and Metal on M1 Ultra

Measured 2026-12-12 on Mac13,2 with macOS 27.2.1 (26B131), rustc 1.100.0 and Apple Clang 21.0.0. The [raw records](results/m1-ultra-tiers-26B131.jsonl) cover six rounds of ten FP32 cases.

**Fusion was the clearest GPU win.** KIR-generated shaders completed the four-stage calculation 2.63× faster at 1,024 lanes and 1.72× faster at 262,144 lanes after fusion. Hand-written Metal benefited similarly. All 300 records passed verification. The GPU recovery counter stayed at 1 across 7,800 timed command buffers.

## What ran

- **Hand-written Metal** uses the [reference MSL](metal.m) for each case.
- **KIR via Metal** takes the portable program from the O3 executable. A [benchmark adapter](../../crates/kir-runtime/examples/common/msl.rs) reuses the pointwise OpenCL emitter's body, maps the builtins to MSL and binds the same planar buffers and coefficients. Apple compiles both shaders with safe math. This exercises explicit KIR fusion. Apple's compiler controls instruction selection, scheduling and memory optimizations on both GPU paths.
- **Native G13** measures O1, O2 and O3 builds. The [Rust driver](../../crates/kir-runtime/examples/compare_metal.rs) checks each with the KIR interpreter and Tier-1 simulator against an independent scalar reference. Direct submission was suspended during this measurement. See the [subsequent three-way comparison](g13-recovery.md#three-way-comparison) for hardware results after the fix.

## GPU time

The [runner](tiers.py) alternates which shader runs first for each case. Each shader runs in a fresh process with one warmup and 65 timed command buffers per round. Each value is the median of six per-round percentiles from Metal GPU timestamps, in microseconds. The ratio divides hand-written p50 by generated p50. Above 1× favors generated MSL. The range shows the smallest and largest paired p50 ratios across rounds.

| Workload | Lanes | Metal p50 | KIR via Metal p50 | Ratio | Round range | Metal p90 | KIR via Metal p90 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Residual add | 32,768 | 9.42 | 10.06 | 0.936× | 0.91–0.96× | 44.52 | 12.56 |
| HD luminance | 2,073,600 | 41.04 | 41.15 | 0.997× | 0.99–1.01× | 77.10 | 46.44 |
| Momentum SGD | 1,048,576 | 40.17 | 35.65 | 1.127× | 0.97–1.65× | 53.25 | 65.50 |
| Squared distance | 1,048,576 | 33.35 | 33.31 | 1.001× | 0.76–1.02× | 39.38 | 35.69 |
| Repeated read | 1,024 | 8.98 | 9.17 | 0.980× | 0.88–1.07× | 17.54 | 12.12 |
| Read after write | 1,024 | 9.04 | 9.23 | 0.980× | 0.95–1.03× | 12.38 | 11.04 |
| Separate | 1,024 | 21.58 | 24.21 | 0.892× | 0.68–0.98× | 39.46 | 29.69 |
| Fused | 1,024 | 8.90 | 9.21 | 0.966× | 0.77–1.09× | 26.73 | 11.12 |
| Separate | 262,144 | 76.48 | 77.12 | 0.992× | 0.98–1.01× | 117.69 | 100.19 |
| Fused | 262,144 | 44.62 | 44.73 | 0.998× | 0.98–1.03× | 63.48 | 56.98 |

Hand-written residual add had a lower median in every round. Luminance and squared distance were within 0.3% at the median. Momentum favored generated MSL by 1.13× overall, but the paired ratios crossed 1× and generated MSL had a higher p90. The two memory cases differed by about 2% at the median. These GPU times cannot isolate G13 load elimination or scoreboard policy.

The four application fixtures check the entire arena after warmup and the final dispatch. The guarded cases reuse the [optimization fixtures](../optimization/README.md#memory-and-pointwise-fusion), restore the initial arena before every replay and verify both planes including 11 inactive lanes after every replay. These copies and checks fall outside GPU timing. Clocks and other host activity varied.

## Four-stage fusion

Separate uses four serial compute encoders in one command buffer with one retained pipeline. Fused updates the same output in one dispatch. KIR uses `then_many` and the hand-written version holds intermediate values in the shader. Both expose only the final output.

| Lanes | Metal separate / fused | KIR via Metal separate / fused |
|---|---:|---:|
| 1,024 | 2.43× | 2.63× |
| 262,144 | 1.71× | 1.72× |

## Build latency

Each row reports median microseconds across six fresh processes per path. The first request starts after device setup. Repeat is the per-process median of 21 further requests. Native G13 includes typed construction, verification, optimization and both encodings, with the executable cache cleared. Metal starts with prepared hand-written MSL and builds a library, function and pipeline. Internal Apple caches remain enabled. These intervals exclude fixture generation, execution and validation. They measure different compiler products. The generated-MSL records also time Apple's compiler starting from prepared source and exclude translation.

| Workload | Metal first | O1 | O2 | O3 | Metal / O3 | Metal repeat | O1 | O2 | O3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Residual add | 1529.56 | 80.75 | 97.73 | 111.83 | 13.68× | 31.04 | 14.29 | 24.50 | 27.12 |
| HD luminance | 1445.02 | 93.29 | 139.31 | 149.44 | 9.67× | 34.00 | 22.67 | 38.38 | 43.38 |
| Momentum SGD | 1268.02 | 91.98 | 139.10 | 151.73 | 8.36× | 33.33 | 22.27 | 40.06 | 43.50 |
| Squared distance | 1350.00 | 101.50 | 142.54 | 166.75 | 8.10× | 33.10 | 24.92 | 41.71 | 49.69 |
| Repeated read | 1367.40 | 88.56 | 116.02 | 111.65 | 12.25× | 32.38 | 19.00 | 31.54 | 31.65 |
| Read after write | 1318.71 | 92.67 | 121.54 | 129.02 | 10.22× | 32.02 | 22.25 | 36.29 | 38.65 |
| Separate (1,024) | 1343.19 | 70.92 | 103.46 | 115.19 | 11.66× | 32.56 | 15.52 | 26.67 | 29.58 |
| Fused (1,024) | 1374.62 | 143.63 | 154.60 | 154.94 | 8.87× | 32.67 | 45.23 | 54.48 | 57.42 |
| Separate (262,144) | 1450.15 | 78.92 | 113.25 | 111.12 | 13.05× | 32.52 | 16.19 | 26.71 | 28.44 |
| Fused (262,144) | 1392.19 | 133.52 | 155.65 | 181.71 | 7.66× | 33.27 | 45.02 | 54.27 | 56.27 |

On the four application cases, O1 had the lowest first and repeat build latency. O3 beat Metal on all four first requests and only residual add on repeats. O2 and O3 emitted identical G13 code hashes for these four cases. For the guarded cases, separate builds one reusable stage and fused includes composition. The two sizes compile the same code. Their timing differences illustrate run-to-run variation.

## Reproduce

Run from the repository root on a Mac with Metal. The summarizer also runs offline against the saved records.

```sh
cargo build --release -p kir-runtime --example compare_metal
xcrun clang -O3 -fobjc-arc -Wall -Werror -framework Foundation -framework Metal \
  benchmarks/metal/metal.m -o target/metal-bench
env -u FABIMACPTX_LIVE_GO python3 benchmarks/metal/tiers.py --rounds 6 --iters 65 > target/tiers.jsonl
python3 benchmarks/metal/tiers.py --summarize < target/tiers.jsonl
```
