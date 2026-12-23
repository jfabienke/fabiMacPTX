# Persistent AMD schedule selection

23 December 2026 · M1 Ultra · release Rust builds · [Usage and invalidation](../../../../docs/amd-auto-composition.md#persistent-decisions)

This experiment measures host overhead with synthetic training and
confirmation times. No GPU ran. Both builds use the reusable gfx950
SAXPY kernel from `examples/kir/saxpy.kir`, with 12 active elements,
two groups of eight threads and the same control and two alternatives.

## Warm Rust calls

Median of five process medians in [rust.jsonl](rust.jsonl). Each process
times 31 batches after warming up. Each batch contains 25 file reads,
5,000 key lookups or 1,000 binds, depending on the operation.

| Operation | Median |
|---|---:|
| Load one profile, warm filesystem | 27,721 ns |
| Look up a prebuilt workload key | 316 ns |
| Bind with no profiles | 63 ns |
| Bind with full key construction and selection | 1,504 ns |
| Rebind a prepared selection | 105 ns |

Preparing once removes repeated object copies and domain formatting.
Warm selection is **14.3× faster** than rebuilding the selection on
every bind. Revalidation costs 42 ns above the no-profile path here.
The prepared result excludes the first selection. All bind times exclude
kernel compilation, command submission and execution.

## CLI processes

Pooled medians of 155 samples per policy. Each of five runs rotates
policy order, discards one warmup per policy and measures 31 fresh
processes. Times include process startup, compilation, KIR reference
execution, decoded simulation and output capture. Raw and saved modes
both selected and simulated the packed program. The raw report contains
synthetic paired medians of 1,200 / 1,100 / 1,000 ns.

| Mode | Previous CLI | Current CLI | Change |
|---|---:|---:|---:|
| Composition off | 6.464 ms | 6.489 ms | +0.39% |
| Compare | 6.709 ms | 6.716 ms | +0.10% |
| Parse raw evidence | 6.871 ms | 7.009 ms | +2.01% |
| Load saved choice | — | 6.780 ms | −3.27% vs current raw |

Small differences include startup noise. Individual runs are
[1](process.csv), [2](process-2.csv), [3](process-3.csv),
[4](process-4.csv) and [5](process-5.csv). The intermediate
[budget](budget.csv), [storage](store.csv) and [CLI](cli.csv)
checkpoints compare against the original CLI without a supplied
profile. Compare timings within runs.

## Reproduction

Run in the repository root. The fixture feature only exports files.
The Python harness discards all synthetic evidence and snapshots.
Use a fresh output filename for each repetition. Add
`--baseline path/to/previous/fabimacptx` to include the older modes.

```sh
cargo run --offline --release -p amd-codegen --example profile_lookup
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
cp target/release/fabimacptx target/profile-exporter
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/amd/profile_selection.py \
  --exporter target/profile-exporter --output target/profile-process.csv
```

The full default and comparison replay matched the
[previous results](../../mi300x/results/gfx950-votes-clocks-2026-12-23/README.md)
byte for byte across 1,488 cases. The campaign still needs hardware
evidence before any real device selection can be qualified.
