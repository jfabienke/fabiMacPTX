# Warp votes and virtual clocks on gfx950

23 December 2026 · [Previous results](../gfx950-routes-2026-12-23/README.md) · [Per-profile measurements](steps.csv) · [All alternatives](alternatives.csv)

## Offline coverage

Both gfx942 and gfx950 compiled **634/634** pinned CUDA Samples entries
and passed **744/744** decoded launches each. Every control fingerprint
matched the previous replay. Only eight gfx950 comparison records changed.

Alternatives cover **643/653 profiles (98.47%)**, up from 638. This
represents 624 entries, 734 launches and 742 decoded comparisons because
eight launches each have two map alternatives. The [ten remaining
profiles](exits.csv) each emit a single four-byte `s_endpgm`. Keep them
in the denominator and use their original program for timing.

## Measured changes

Static totals count each entry, block shape and shuffle mode once.
Each column includes unchanged controls where the policy has no candidate.

| Step | Vote instructions | Vote bytes | Clock instructions | Clock bytes |
|---|---:|---:|---:|---:|
| Original | 63 | 300 | 16,779 | 67,792 |
| Parallel operand selection | 50 | 240 | 16,779 | 67,792 |
| Direct clock thread ID | 50 | 240 | 16,776 | 67,780 |
| Combine clock integer operations | 50 | 240 | 15,210 | 67,780 |

* **Votes** use the existing general operand selector and argument loads.
  Preserve the parallel schedule, full logical warp participation, grid
  limit and disjoint arrays. The two 96-thread cases use 20.63% fewer
  instructions. Tests place a decisive lane on both sides of each warp
  boundary and check all 96 outputs against KIR and independent results.
* **Clocks** keep the same predicated graph, including clock updates,
  fault handling and convergence checks. The final candidate combines
  integer operations into wider instructions. Instruction count drops
  9.35% with only 12 bytes saved. All six launches passed. The CLI
  compares decoded issue counts with the incumbent and the KIR reference
  in addition to checking memory. Tests vary the loop limit and require
  exhaustion to fail. The clock path remains comparison-only.

## Host cost

Release CLI on M1 Ultra, one process per compile, one warmup and 11
measured trials per policy and profile in rotating order. Sum the
per-profile median wall times including startup. The [final interleaved
recheck](recheck.csv) compares the original and final builds.

| Profiles | Default before → after | Comparison before → after |
|---|---:|---:|
| Two votes | 9.326 → 9.109 ms | 9.525 → 9.512 ms |
| Three clocks | 36.893 → 36.840 ms | 36.659 → 51.629 ms |

Clock comparison adds about 41% host time for a second verified program.
Small differences in default timing are inconclusive. The [baseline](base-timing.csv),
[vote](votes-timing.csv), [direct ID](direct-timing.csv) and [combined](combine-timing.csv)
runs record the intermediate experiments. Compare policies within each
run to limit host-load effects.

## Reproduction and limits

Follow the [pinned corpus procedure](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For a focused measurement, split the entry in `steps.csv` at the colon,
use comma-separated block dimensions and add `--reusable` for clocks.

```sh
cargo build --release --offline -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --entry "$symbol" \
  --target gfx950 --block "$block" --compose compare
cargo test --offline -p amd-codegen --test compose --test reusable
```

The [MI350X campaign](../../campaign.md) rehearsed all 4,748 records
offline. Virtual ticks measure KIR issues. GPU latency and throughput
remain unmeasured for these alternatives.
