# Cooperative Native KIR on G13

On 16 December 2026, the 48-core M1 Ultra (Mac13,2, AGXG13X, build
26B131) ran the nine [fixed-width cases](native-optimization.md#fixed-width-metal-control)
again. The previous KIR build had won two. With `o3-cooperative` and
explicit Native KIR kernels, **KIR led on all nine median GPU times**.
The geometric mean speedup was **1.16× over fixed-width Metal** and
**1.44× over the previous KIR build**. KIR won 25 of 27 rounds against
each control.

## GPU time

Each cell reports microseconds. Ratios divide the control time by the
new KIR time. Each case has equal weight. The [raw rounds](results/cooperative-metal.jsonl)
and [summary](results/cooperative-metal.csv) include tails and compiler timings.

| Work per launch | Previous KIR | New KIR | Fixed Metal | vs previous | vs Metal |
|---|---:|---:|---:|---:|---:|
| Sum 256 | 6.791 | 6.833 | 9.000 | 0.99× | 1.32× |
| Sum 16,384 | 14.167 | 12.209 | 14.208 | 1.16× | 1.16× |
| Sum 32,768 | 21.833 | 17.958 | 18.292 | 1.22× | 1.02× |
| GEMM 32², one output | 14.292 | 11.500 | 12.917 | 1.24× | 1.12× |
| GEMM 64², one output | 19.542 | 16.458 | 17.417 | 1.19× | 1.06× |
| GEMM 128², one output | 33.500 | 23.792 | 26.500 | 1.41× | 1.11× |
| GEMM 32², four outputs | 25.459 | 13.458 | 16.875 | 1.89× | 1.25× |
| GEMM 64², four outputs | 42.417 | 20.666 | 24.250 | 2.05× | 1.17× |
| GEMM 128², four outputs | 78.291 | 33.167 | 40.167 | 2.36× | 1.21× |

One output per thread remains fastest at every matrix size. The four-output
kernel gained the most from sharing data. The 256-value case retained
the original reduction and changed by just 0.042 µs against previous KIR.

**Tail latency remains variable.** KIR led fixed Metal on three of nine
p90 values and all nine p99 values. Both paths had millisecond outliers.
The 32K median lead was only 0.334 µs. Treat small margins as near parity.

**Compilation costs more.** The geometric mean of the KIR compilation
time ratios was 1.98×. For four-output GEMM 128², compilation rose from
394 to 1,421 µs. The 45.124 µs saved per dispatch covers that cost in
about 23 launches. The corresponding 32K sum estimate is 73 launches.
These estimates use three compilations per case and assume shader reuse.
The [compiler comparison](compile-scaling.md) measures the separate
question of how long KIR and Metal take to build the same algorithms.

## Same algorithms in Metal

Two separate runs rotated the final KIR shaders, the original fixed-width
Metal controls and Metal versions of the new algorithms. Both Metal paths
used a function constant for width and safe math. KIR led by **1.13×**
across the eight cases against the matching implementations, winning
20 of 24 rounds. The 32² one-output result was effectively tied.

| Work | KIR µs | Matching Metal µs | Speedup | KIR rounds won |
|---|---:|---:|---:|---:|
| Sum 16,384 | 12.458 | 15.083 | 1.211× | 2/3 |
| Sum 32,768 | 17.791 | 19.750 | 1.110× | 3/3 |
| GEMM 32², one output | 11.500 | 11.542 | 1.004× | 1/3 |
| GEMM 64², one output | 16.583 | 17.583 | 1.060× | 3/3 |
| GEMM 128², one output | 23.916 | 26.125 | 1.092× | 3/3 |
| GEMM 32², four outputs | 13.500 | 16.750 | 1.241× | 3/3 |
| GEMM 64², four outputs | 20.667 | 21.125 | 1.022× | 2/3 |
| GEMM 128², four outputs | 33.334 | 45.083 | 1.352× | 3/3 |

The [matrix results](results/retile-metal.csv) and [reduction results](results/paired-metal.csv)
also report the original Metal controls. Those controls were faster than
the new Metal implementations on both sums and four-output GEMM 128².

## Matrix tiles

The [Rust generator](../../crates/kir/examples/native_scaling.rs) produces
[tiled KIR](workloads/tile.kir). Each 32-lane group computes adjacent
columns. Each lane loads one left-hand element per row and broadcasts it
to the group. The right-hand loads run eight at a time. Every output keeps
its original FMA order. At 128² the replay counted 4,194,304 → 2,162,688
FP32 reads for one output per thread and 2,621,440 → 589,824 for four.
These are logical reads. Hardware cache traffic can differ.

The [first tiles](results/tile-metal.csv) beat fixed Metal in 17 of 18
rounds. Against [tiled Metal](workloads/tile.metal), the
[first 32² one-output shader](results/matched-metal.csv) lost all three
rounds at 12.250 vs 11.375 µs. Removing the loop for a single tile brought
it to 11.500 µs in the final run. G13 emits direct broadcasts only when
it can prove full participation, a full mask and a constant source lane.

## Paired reads

The [paired KIR](workloads/pairs.kir) and [matching Metal](workloads/pairs.metal)
read adjacent floats together. Neighboring lanes exchange one word so
each lane still adds columns `t, t+256, t+512, …` in order. The G13
scheduler tracks both destination registers and permits eight pending
messages per scoreboard slot. The [independent replay](silicon.py)
checks each aligned pair is read exactly once.

| Experiment | 32K KIR µs | Fixed Metal µs |
|---|---:|---:|
| [Prefetch and reuse stride constants](results/prefetch-metal.csv) | 20.500 | 19.000 |
| [Interleave reads with additions](results/interleave-metal.csv) | 20.292 | 18.375 |
| [Split address dependency chains](results/stride-metal.csv) | 20.291 | 18.875 |
| [Load two words per message](results/pair-metal.csv) | 20.250 | 18.875 |
| [Group eight reads and remove unused predicates](results/packet-metal.csv) | 18.000 | 18.875 |

The final step reduced the 32K shader from 676 to 606 instructions.
The combined build leaves the experimental stride split disabled.

## Protocol and limits

Across the ten experiments on this page, 39,996 timed dispatches passed.
The [runner](native_steps.py) rotates three implementations over three
rounds and reverses the case order in round two. Each path gets one
verification launch and 101 timed launches per round. Results use the
median of the three per-round percentiles. Each dispatch restores the
input and checks all bytes, including guards. The GPU recovery counter
stayed at 1. The [shader inventory](results/cooperative-pins.json) binds
each launch to its source, parameters, generated bytes and expected result.

Hardware fixtures use exactly representable FP32 inputs. Additional
interpreter tests use cancellation-sensitive inputs. G13 uses Direct
IOGPU with `--g13 --O3 --fp strict --sb batch0`. Its completion timestamps
and Metal command-buffer GPU intervals can have different fixed costs.
Timings exclude compilation, reset, host verification and readback.
Results apply to these programs and sizes on this host. They do not
establish performance for MPS, PTX translation or complete applications.

## Reproduction

From the repository root, verify the sources and recorded trials offline.

```sh
cargo test --offline -p kir --example native_scaling
cargo test --offline --workspace --features fabimacptx-cli/o3-cooperative
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_native_steps.py'
python3 -B benchmarks/cuda/native_steps.py cooperative --summary benchmarks/cuda/results/cooperative-metal.jsonl
```

Generate the explicit variants with `cargo run -p kir --example native_scaling -- --tile`
or `--pairs`. The caller selects the algorithm. Use 256 threads per group,
square matrices of width 32, 64 or 128, and `n²/256` or `n²/1024` groups for
one or four outputs respectively. The paired trials use one group and
an aligned row of 16,384 or 32,768 elements. Recompile for changed scalar
parameters or block geometry.

Build both CLIs and the Metal runner on Apple Silicon. Preparation runs offline.

```sh
mkdir -p target/scale-opt/native
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/scale-opt/native/metal
cargo build --offline --release -p fabimacptx-cli --target-dir target/scale-opt/tuned --features live-iogpu,o3-native
cargo build --offline --release -p fabimacptx-cli --target-dir target/scale-opt/cooperative --features live-iogpu,o3-cooperative
python3 -B benchmarks/cuda/native_steps.py tuned --prepare
python3 -B benchmarks/cuda/native_steps.py cooperative --prepare
```

Direct IOGPU can reset the GPU or panic macOS. On the dedicated Mac13,2
only, follow the [four hardware opt-ins](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Stop on a failed check or an increased recovery counter.

```sh
python3 -B benchmarks/cuda/native_steps.py cooperative --live --smoke
python3 -B benchmarks/cuda/native_steps.py cooperative --live > target/scale-opt/cooperative/live.jsonl
```

Use `retile` and `paired` in the same commands with distinct output
files for the matching controls. Both reuse the cooperative build.
For intermediate stages use the stage name as the target directory under
`target/scale-opt` and as the runner argument. Build `tile` with
`live-iogpu,o3-tile`. The `matched` control reuses that build. For
`prefetch`, `interleave`, `stride`, `pair` or `packet`, add
`agx-codegen/o3-<stage>` to the tile feature list.
