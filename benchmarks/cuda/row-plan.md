# Batched FP32 reductions across PTX, AIR and Native KIR

The [resident comparison](frontend-access.md) found one input where Metal
led all three frontends. For 1,024 rows of 256 values, the new PTX plan
took **10.59 µs per dispatch on the GPU**, down from 22.82 µs. Metal took
11.90 µs. The same source-level operation from all three frontends now
selects one identical G13 shader.

## Results on the M1 Ultra

[Final comparison](results/row-plan-final.jsonl) on Mac13,2, build 26B131.
Times are µs per dispatch in groups of eight. Each speedup divides the
comparison time by the planned time. Wall time includes output reset,
submission, synchronization and verification of inputs, outputs and guards.

| Frontend | Original GPU | Planned GPU | GPU vs original | GPU vs Metal | Original wall | Planned wall | Wall vs Metal |
|---|---:|---:|---:|---:|---:|---:|---:|
| PTX | 22.82 | 10.59 | 2.15× | 1.12× | 66.69 | 54.52 | 1.16× |
| AIR | 22.84 | 10.31 | 2.22× | 1.15× | 65.66 | 51.94 | 1.22× |
| Native KIR | 23.07 | 10.00 | 2.31× | 1.19× | 64.55 | 55.06 | 1.15× |
| Apple Metal | 11.90 | — | — | — | 63.28 | — | — |

The [first comparison](results/row-plan-initial.jsonl) measured 9.87 µs
for planned PTX and 11.55 µs for Metal. Across both runs, planned PTX
had a shorter GPU interval in 13 of 14 rounds and lower wall time in all
14. The three planned variants emit identical bytes, so their timing
differences reflect run variability.

For 64 rows (16,384 elements), the final GPU times were 5.51 → 5.58 µs
for PTX, 5.48 → 5.60 for AIR and 5.45 → 5.60 for KIR. Metal took
6.66 µs. Both comparisons favored the original GPU interval at this size.
The opt-in Objective-C adapter keeps grids of 64 groups or fewer unchanged.
We tested [explicit regrouping](results/row-plan-adapter.jsonl) and the
[final automatic choice](results/row-plan-adapter-auto.jsonl) separately.
The latter measured 5.48 µs for 64 rows and 10.66 µs for 1,024 rows.

## What changes

With `o3-canonical`, Rust callers can opt in with `Compiler::plan_arena`.
Use the returned `ArenaPlan.launch`, `metrics` and `bindings` together.
The existing `compile_arena` keeps the supplied grid. The CLI evaluation
path and default builds retain the original behavior.

The [matcher](../../crates/kir-eval/src/canonical/rows.rs) follows verified
KIR including block arguments and constant loop control. Four paths cover
all combinations of first warp and warp leader. It checks each load,
shuffle, partial store, barrier and final write. It requires strict O3,
the batch-zero scoreboard, a one-dimensional 256-thread block, width 256,
a whole number of eight-row groups and disjoint in-bounds X and Z ranges.
An unrecognized pattern falls back to the original launch.

The [implementation](../../crates/kir-eval/src/canonical/warp_rows.kir)
assigns one warp to each row. Each lane loads eight inputs. It computes
the first three levels of the original FP32 addition tree in registers
and the other five with shuffles. This eliminates the shared partial sums
and threadgroup barrier while preserving addition order, including the
initial addition of positive zero. The 1,024 logical groups become 128
physical groups. The [regressions](../../crates/kir-eval/tests/row_plan.rs)
compare complete arenas on cancellation-sensitive and exceptional inputs.

## Compile time

For the larger input, the [initial planner](results/row-plan-build-initial.csv)
increased PTX cache hits from 2.96 to 3.81 µs. Retaining the immutable
kernel by identity avoids cloning and comparing the entire body. The
[final measurements](results/row-plan-build-final.csv) cover the full
source request, with first use in a fresh process, 21 uncached requests
after warm-up and 21 cache hits. Each cell is the median across six
rotations, in µs. PTX uses the original four-entry module.

| Source | First build, original → planned | Uncached | Cache hit |
|---|---:|---:|---:|
| PTX | 906 → 887 | 549 → 538 | 2.88 → 2.83 |
| AIR | 658 → 635 | 357 → 333 | 3.00 → 3.15 |
| Native KIR | 523 → 555 | 257 → 296 | 3.46 → 3.56 |

Native KIR paid about 39 µs extra per uncached build. These runs
compare compilation within our stack. The Metal control loads a
previously linked library.

## Protocol and reproduction

Each run rotates all seven paths through every position for each size.
After a cold group, each trial times 15 groups of eight. The results
use the median of seven trial medians divided by eight. Direct IOGPU and
Metal report command intervals through different timestamp APIs.
The Metal control uses the [original runtime-width shader](workloads/scaling.metal).
All 196 trials across both runs verified successfully, with recovery
count 1 and unchanged last recovery time.

Build and check both [physical launches](results/row-plan-pins.json) offline.

```sh
d=target/frontend-proof/build
cargo build --offline --release -p kir-metal --example frontends \
  --features o3-canonical,live-iogpu --target-dir "$d"
cargo build --offline --release -p fabimacptx-cli \
  --features o3-canonical,live-iogpu --target-dir "$d"
python3 -B benchmarks/cuda/row_plan.py --verify "$d/release/fabimacptx" \
  --build "$d/release/examples/frontends" --csv "$d/row-build.csv"
b=benchmarks/cuda/resident_frontends.py
python3 -B "$b" qualify --row-plan "$d/row-offline.jsonl" --run
python3 -B "$b" bench --row-plan benchmarks/cuda/results/row-plan-final.jsonl
```

For hardware runs follow the [resident protocol](frontend-access.md#reproduce)
and all [dedicated Mac gates](../../README.md). Add `--row-plan` to both
`smoke` and `bench`. Check [offline qualification](results/row-plan-qualify.jsonl),
[smoke results](results/row-plan-smoke.jsonl) and recovery counters before
timing. The [pins](results/row-plan.sha256) bind each original source,
both grids, initial and expected arenas, shader, descriptor and uniforms.
