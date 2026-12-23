# Shared integer comparison and measurement trial

23 December 2026 · Mac13,2 · Rust 1.100.0 · release builds · offline

## Decision

Share only the result of comparing two known 32-bit words. Keep the
proof of each operand, diagnostics, control flow and all rewrites local.
The [observation test](../../../crates/kir/tests/known_cmp.rs) checked
81 boundary pairs and 4,096 deterministic pairs across 14 predicates and
both signedness choices. Both previous algorithms agreed on all 116,956
cases, including refusals. The interpreter retains its own implementation.

The [catalogue](../catalogue.md) records the reasons for keeping load
reuse and shift folding local. No new rewrite qualified on both targets.

## Host cost

[Paired medians and build identities](comparisons.json) cover three
steps. `before` is the original driver with local comparison logic,
`proof` uses that driver with shared comparison logic, and `new` adds
the cache probes, eligibility checks and contract fingerprints.
`old` rebuilds the original compiler with the new driver for a matched
ten-case comparison. The production compiler uses no benchmark hooks.

Changes below are percentages of elapsed time. Each cell gives
**uncached compilation / checked replay**, followed by **cache hit**
where both drivers support it. Positive values mean slower.

| Comparison | Cases per target | G13 O3 strict | gfx942 reusable | gfx950 reusable |
|---|---:|---:|---:|---:|
| before → proof | 9 | −1.00 / +0.56 | −0.08 / −0.15 | −0.03 / −0.08 |
| proof → new | 9 | +0.06 / −0.75 | +0.52 / −0.29 | −0.24 / −0.81 |
| before → new | 9 | −0.95 / −0.19 | +0.44 / −0.45 | −0.27 / −0.89 |
| old → new | 10 | −0.25 / −0.70 / 0.00 | −0.13 / −0.50 / +0.14 | −0.25 / −0.60 / −0.21 |

An initial sequential 101-trial sample showed G13 compile and replay
increases of roughly 6% and 10%. They did not repeat in either balanced
run. For the final comparison we rotated the four executables through
all starting positions and ran each order forward and backward. Only
`old` and `new` support aliased SAXPY. Each invocation sampled 501
iterations on G13 and 121 on CDNA. Pool samples per case and executable,
sum the case medians per target, then divide by the matched baseline
sum. An earlier balanced run with fewer ABI fields also stayed within
1% on the matched ten cases. Host load varied during corpus replay.
These small differences do not establish a performance improvement.

## Correctness

The [51-trial records](evidence.jsonl) cover 30 successful executions.
Both new-driver builds matched on code, descriptor, decoded image,
candidate objects and launch contract for every case. Three invalid
reads failed and three SM ID probes reported the expected unsupported
operation. All hardware checks were skipped.

| Experiment | Recognized | Eligible | Control replay | Additional replay |
|---|---:|---:|---:|---:|
| G13 O3 schedule search | 9 | 0 | 10/10 | 0 |
| gfx942 composition | 2 | 0 | 10/10 | 0 |
| gfx950 composition | 2 | 1 | 10/10 | 2 |

G13 found no second distinct scored schedule. Both AMD targets
recognized the two SAXPY bindings. Only gfx950 emitted alternatives,
and only the disjoint binding passed its guards. Both alternatives
reproduced the entire expected image. The original program handled
both bindings. See the [measurement definitions](../README.md).

The full CUDA replay logs matched the pre-change logs byte for byte,
including every shader or HSACO fingerprint and recorded launch setting.
Each target passed 744 distinct cases covering 634 entries. AMD includes
100 explicit zero-fill entries per target. To reproduce with the pinned
corpus installed, run the following from the repository root.

```sh
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/amd/general.py target/cuda-corpus --results target/amd.jsonl
python3 -B benchmarks/cuda/check_samples.py target/cuda-corpus --results target/g13.jsonl
cargo test --offline -p kir -p agx-codegen -p amd-codegen known_cmp
cargo test --offline -p kir-runtime --example shared_bench
```
