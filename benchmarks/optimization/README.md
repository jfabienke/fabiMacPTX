# G13 optimization benchmarks

Measured offline on 2026-12-12 with an Apple M1 Ultra (Mac13,2), macOS 26B131, rustc 1.100.0 and release builds. The starting revision was `8ed6e32`. The [tier design](../../docs/optimization-tiers.md) defines the pass selection and correctness requirements.

For measured GPU times, see the [Metal shader comparison](../metal/tiers.md). It exercises the portable fusion pass through Apple’s compiler and reports native G13 build times separately.

## O3.1 matched comparison

Times are median warm compilation latency in microseconds. The ratio divides O2 time by O1 time. The last column gives estimated cycles per thread in O1, O2 and O3 order.

| Workload | O1 | O2 | O3 | O1 build speedup | Estimated cycles |
|---|---:|---:|---:|---:|---|
| Residual add | 9.71 | 19.17 | 21.12 | 1.97× | 74 / 74 / 74 |
| HD luminance | 16.92 | 32.83 | 36.83 | 1.94× | 83 / 83 / 83 |
| Momentum SGD | 16.75 | 33.17 | 37.00 | 1.98× | 81 / 80 / 80 |
| Squared distance | 19.21 | 36.08 | 41.67 | 1.88× | 91 / 88 / 88 |

O3 produced the same silicon code hashes as O2 for all four workloads. Its extra scheduling work increased build time by 10–16%. O1 changed instruction order while retaining code size, register count and wait count. All 12 combinations passed [full-arena checks](verified.jsonl) against the independent scalar reference in the KIR CPU interpreter and Tier-1 simulator. These measurements establish no GPU execution speedup.

## Implementation checkpoints

Each cell gives the median of five round medians in µs. Each round uses 21 cache-cleared builds after a first build. The [checkpoint data](checkpoints.jsonl) retain every round median, code hash, byte count, GPR count, waits and cycle estimate. Early runs measured tiers sequentially with uncontrolled CPU clocks. Use the interleaved comparison above for ratios.

| Step | Tier | Residual | Luma | Momentum | Distance |
|---|---|---:|---:|---:|---:|
| 00 Initial compiler | O2 | 27.29 | 51.04 | 46.00 | 52.12 |
| 01 Physical wait groups and bounded pending operations | O2 | 33.96 | 58.29 | 58.92 | 64.54 |
| 02 Native tiers and cache separation | O1 | 9.71 | 16.88 | 17.00 | 18.88 |
| 02 Native tiers and cache separation | O2 | 18.79 | 33.17 | 33.12 | 36.00 |
| 03 Bounded schedule selection | O3 | 21.58 | 37.21 | 36.50 | 40.17 |
| 04 Native builds after CLI integration | O3 | 22.67 | 38.79 | 41.25 | 41.88 |
| 05 Last-use pressure estimate and shared decoding | O3 | 22.38 | 37.79 | 37.83 | 42.92 |

The O2 silicon hashes remained unchanged throughout. Step 01 changed estimated cycles from 81 to 83 for luminance, 78 to 80 for momentum and 86 to 88 for distance. The estimator now waits for the slowest completion in each encoded group. This calculation runs outside the benchmark timer for O2.

## CLI and scoreboard checks

The [synthetic products kernel](products.kir) computes `a*b + b*b`. It was selected specifically to exercise an O3 schedule change. With strict arithmetic, the minimum-pressure schedule reduced the estimate from 80 to 79 cycles at the same two register groups and 74 bytes. The [CLI measurements](cli.jsonl) include 11 fresh processes per setting for products and SAXPY. Each invocation checked the supplied case and simulator at zero ULP.

With the critical-path schedule fixed, `batch0` reduced waits from three to two for both kernels. The estimate fell by one cycle for products and stayed at 76 for SAXPY. Keep `rr8` as the default pending hardware evidence. CLI `cmp_us` excludes KIR construction and measures a different interval from the native benchmark.

## Memory and pointwise fusion

The [O3.2 and O3.3 driver](../../crates/kir-runtime/examples/optimization_steps.rs) runs 1,013 active lanes in a 1,024-lane launch. Each case checks every output against independent scalar arithmetic, all 11 inactive elements and the read-only input. The [50 records](memory-fusion.jsonl) cover five rotating rounds, five cases and two tiers. Build time is the median of five round medians, each with 21 uncached builds after warmup. Checked time is the median of five complete offline executions. It includes host packing, KIR interpretation, Tier-1 simulation and output checks. No GPU was used.

| Case | Tier | Build µs | Checked µs | Loads / stores | Waits | Est. cycles |
|---|---|---:|---:|---:|---:|---:|
| Repeated input read | O2 | 24.33 | 908.96 | 3 / 1 | 4 | 82 |
| Repeated input read | O3 | 26.67 | 865.46 | 2 / 1 | 3 | 80 |
| Read after write | O2 | 29.83 | 1,014.00 | 4 / 2 | 6 | 125 |
| Read after write | O3 | 30.54 | 927.00 | 2 / 1 | 3 | 80 |
| Four launches of one retained executable | O3 | 23.08 | 2,915.96 | 8 / 4 | 12 | 304 |
| Four stages fused pairwise | O3 | 69.21 | 1,049.92 | 2 / 1 | 3 | 88 |
| Four stages fused in one pass | O3 | 48.62 | 1,048.96 | 2 / 1 | 3 | 88 |

Instruction counts and static estimates are per active lane summed over launches. One-pass fusion built **1.42× faster** than three pairwise compositions. Both produced the same instruction counts. The one-pass version completed the offline checks **2.78× faster** than four separate launches, with an extra 25.54 µs of compilation. Both fusion approaches require explicit caller consent to discard intermediate outputs.

### Measurements by change

The [step records](memory-checkpoints.jsonl) preserve the five build medians and code metrics per case. Steps 07–10 included the first build in each 21-build set. Step 11 added an untimed warmup. Compare ratios within the final run.

| Step | O3 case | Build µs | Code bytes | Loads / stores | Est. cycles |
|---|---|---:|---:|---:|---:|
| 07 Before memory optimization | Read after write | 33.00 | 128 | 4 / 2 | 125 |
| 08 Reuse loads and forward stores | Read after write | 30.83 | 108 | 2 / 2 | 80 |
| 09 Remove overwritten pointwise stores | Read after write | 29.17 | 98 | 2 / 1 | 80 |
| 10 Compose four stages pairwise | Pairwise | 66.54 | 110 | 2 / 1 | 88 |
| 10 Compose four stages in one pass | Chain | 46.04 | 110 | 2 / 1 | 88 |
| 11 Final warm builds | Chain | 48.62 | 110 | 2 / 1 | 88 |

The [four application fixtures](post-fusion-builds.jsonl) retained the O3.1 code hashes for every tier. All [12 checks](post-fusion-verified.jsonl) passed again. These kernels lack the redundant operations in the targeted cases.

## Reproduce

Run from the repository root. The [driver](../../crates/kir-runtime/examples/compare_metal.rs) rotates tier and workload order across five rounds. Each first build uses a fresh device in the same process. Timed builds include typed construction, verification, optimization and both encodings. Cache clearing, reference checks and simulation are outside the timer.

```sh
cargo build --release -p kir-runtime --example compare_metal
cargo run --release -p kir-runtime --example optimization_steps > target/memory-fusion.jsonl
driver=target/release/examples/compare_metal
"$driver" --bench-builds > target/builds.jsonl
for tier in O1 O2 O3; do
  "$driver" "--$tier" > "target/verified-$tier.jsonl" || exit 1
done
python3 benchmarks/optimization/summarize.py target/verified-O{1,2,3}.jsonl < target/builds.jsonl

cargo run --release -p fabimacptx-cli -- eval benchmarks/optimization/products.kir \
  --case benchmarks/optimization/products.case.json --g13 --fp strict --O3
```

For a fixed policy append `--sched crit --sb rr8`, then repeat with `dual2` and `batch0`. Run the summarizer against [saved builds](builds.jsonl) and [verification records](verified.jsonl) to inspect first-build medians, p50, p90 and code metrics.
