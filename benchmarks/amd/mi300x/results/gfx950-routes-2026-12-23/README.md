# General arrays and large kernel comparisons on gfx950

23 December 2026 · [Previous results](../gfx950-words-2026-12-23/README.md) · [Changed profiles](profiles.csv) · [All alternatives](alternatives.csv) · [Experiment data](steps.csv)

## Offline replay

Both gfx942 and gfx950 compile **634/634** pinned CUDA Samples PTX entries
and pass **744/744** decoded launches each. All default binary fingerprints
and previously verified comparison records stayed unchanged. Compilation
uses the entry, block shape and shuffle mode. Case inputs are for replay.

On gfx950, alternatives now cover **638/653 profiles (97.70%)**, up from
620. These represent 619 distinct entries and 726 launches. Eight launches
have two map choices, bringing the total to **734** decoded comparisons.
The [15 remaining profiles](remaining.csv) comprise ten minimal exits,
three clock readers and two parallel schedules. They retain the incumbent.

## General array kernels

The general path retains the disjoint-array ABI, grid limit and tail guard.
Every bind checks aligned buffer origins and rejects aliasing. Select
inline and scalar operands, reduce power-of-two multiplies to shifts,
combine eligible instructions, then use the hardware thread ID and group
kernarg loads. All three steps passed all 13 launches.

| Policy | Instructions | Code bytes | Sum of VGPR counts | Waits | Host ms |
|---|---:|---:|---:|---:|---:|
| Previous compare | 258 | 1,292 | 103 | 35 | 60.636 |
| Operand selection | 225 | 1,104 | 86 | 35 | 63.100 |
| Add combined operations | 213 | 1,104 | 86 | 35 | 60.943 |
| Add thread ID and grouped loads | 188 | 960 | 79 | 35 | 62.006 |

The final schedule removes 27.13% of instructions and 25.70% of bytes.
The measured comparison cost increased 2.26% across these short processes.

## Large kernels

For controls above 512 KiB and up to 1 MiB, comparison mode can emit one
alternate from the original lowered body. Keep the 512 KiB limit for
re-lowering and measured selection. Reject code growth and any increase
in spills, waits, VGPRs or instructions. Require an instruction or VGPR
reduction. Each row counts the incumbent wherever the candidate failed
admission. All rows total 43,557 waits across the five profiles.

| Reuse window and policy | Accepted profiles | Compared launches | Instructions | Code bytes | Sum of VGPR counts | Host ms |
|---|---:|---:|---:|---:|---:|---:|
| Previous compare | 0 | 0 | 709,302 | 3,534,480 | 240 | 2,792.975 |
| 48 steps | 5 | 13 | 708,348 | 3,529,632 | 238 | 3,505.275 |
| 192 steps | 2 | 8 | 704,354 | 3,506,192 | 240 | 3,572.740 |
| 96 steps | 4 | 12 | 701,384 | 3,482,892 | 240 | 3,536.700 |
| 96 and direct thread ID | 4 | 12 | 701,381 | 3,482,880 | 237 | 3,576.916 |
| Keep 48 for FMA, otherwise 96, direct thread ID | 5 | 13 | 701,377 | 3,482,860 | 237 | 3,576.773 |

The final policy removes 1.12% of instructions and 1.46% of bytes at
28.06% extra host time in comparison mode. The three FunctionPointers
profiles account for 7,861 of the 7,925 instructions saved. Interval
saves 60 and binomial options saves four. Keep these experimental pending
timings from the [MI350X campaign](../../campaign.md). Static counts
cannot establish a GPU speedup.

## Host timing and reproduction

On an M1 Ultra, run each release CLI policy in a fresh process, serially.
Rotate order by profile and trial. Discard one warmup, then sum per-profile
medians across [five general trials](compile-small.csv) or
[three large trials](compile-large.csv). Times include process startup
and output capture. Check the control and candidate identities on each
run. The previous compiler with comparison disabled (`base_off`) took
60.953 ms and 2,826.247 ms respectively. The tables compare against its
`base` comparison mode. Intermediate policies record development runs.

### Final release recheck

A separate interleaved run compared the original and final CLIs with
comparison disabled and enabled. Both retained the same control hashes.
Treat sub-percent differences as inconclusive on this host.

| Profiles | Default before → after (ms) | Default change | Compare before → after (ms) |
|---|---:|---:|---:|
| [13 general](final-small.csv) | 73.497 → 73.305 | −0.26% | 71.959 → 73.026 |
| [5 large](final-large.csv) | 2,935.154 → 2,948.986 | +0.47% | 2,940.602 → 3,736.447 |

Follow the [pinned corpus procedure](../gfx950-eligibility-2026-12-23/README.md#reproduce).
For the final policies use the PTX filename, entry and comma-separated
block dimensions from `profiles.csv`. Add `--reusable` for `large_bounds`.

```sh
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile "$ptx" --entry "$symbol" \
  --target gfx950 --block "$block" --compose compare
cargo test --offline -p amd-codegen --test compose
cargo test --offline -p amd-codegen --lib
```
