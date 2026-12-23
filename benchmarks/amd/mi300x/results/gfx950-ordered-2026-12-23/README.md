# Ordered and module-bound alternatives on gfx950

23 December 2026 · [Prior comparison](../gfx950-eligibility-2026-12-23/README.md) · [Per-profile results](alternatives.csv) · [Remaining profiles](remaining.csv)

The pinned CUDA Samples replay passed 634/634 PTX entries and 744/744
decoded cases on **each** of gfx942 and gfx950. Every default fingerprint
matched the prior run. The new alternatives target gfx950 only. Compilation
takes the entry, block, target and explicit shuffle policy. The harness
compiled each case in a fresh process without a launch case and checked
the objects against those used for evaluation.

## Coverage by change

| gfx950 policy | Profiles offered | Profiles replayed | Launches replayed with alternatives | Extra decoded comparisons |
|---|---:|---:|---:|---:|
| Previous checked operands | 446 | 446 | 483 | 491 |
| Ordered and volatile bounds | 510 | 509 | 558 | 566 |
| Full loader for comparison | 591 | 591 | 668 | 676 |

The intermediate run failed the completeness gate. One conjugate-gradient
profile needed grid bindings that the flat replay could not supply.
The final run passed the unchanged gate. All prior variants were retained.
The 591 profiles cover 574 distinct entries. The 668 launches include
114 full-loader comparisons that provide no evidence for flat dispatch
selection. Of the 676 comparisons, 660 use checked operands and 16 use
two vector schedules on eight launches.

1. For serial kernels, shorten the aligned bounds expression only. Preserve
   individual waits, disable operand forwarding and retain ordered group
   submission where required. Reject a changed wait count. A three-group
   regression tests a store between aliased reads with volatile and
   release/acquire access, including the group ID and final bytes.
2. Allow comparisons with declared globals and constants. Restore initial
   module images for the alternative. Use the incumbent loader to relocate
   pointers and bind grid services. Compare the dynamic arena to the
   interpreter and incumbent, and the complete global image to the
   interpreter-checked incumbent image. Reject module bindings in flat
   eligibility and measured selection. The [fixture](../../../../shared/fixtures/module_bounds.kir)
   starts from a case override of 91, copies it to a relocated output and
   writes 7 back to global storage.

## Static and timing evidence

Using [matching control fingerprints](../gfx950-p10-2026-12-21/profiles.csv),
the 583 checked profiles total 3,012,098 → 2,942,935 instructions (−2.30%),
14,185,836 → 13,908,100 code bytes (−1.96%) and 132,178 waits unchanged.
The 145 additions alone save 21,723 instructions. Counts weight each
profile once and exclude the eight maps with different physical geometry.

[Host timings](compile.csv) on Mac13,2 with release Rust 1.100.0 cover
six newly replayable profiles. For each step sort newly passing profiles
by control code size then fixture ID and take the floor indices at 10%,
50% and 90%. Rotate the six executable/mode combinations each round,
discard one warmup and sum seven-trial medians. Each fresh process runs
`amd compile --reusable --target gfx950` with that profile's source,
entry, block and shuffle policy. Verify the default object on every call.

| Executable label | Default (_off), ms | --compose compare, ms |
|---|---:|---:|
| release | 1,686.394 | 3,236.283 |
| serial | 1,690.113 | 3,313.621 |
| module | 1,707.930 | 3,334.257 |

The default total rose 1.28% and comparison rose 3.03%. The 180,464-byte
segmentation profile dominates both. For the other five combined, default
went from 85.810 to 85.669 ms and comparison from 85.673 to 138.171 ms.
Opt-in generation of an additional binary has a real cost. These figures
include process startup and exclude GPU time.

## Remaining work

Of the 62 profiles without alternatives, 25 use other schedules (13
general, ten minimal exits and two parallel). Among the reusable profiles,
five exceed the 512 KiB budget and three read the clock. The other 29
fall into general (17), matrix (nine) and subgroup (three) by inspection.
Those labels describe source families, not a proof of the reason each
alternative was rejected. Prioritize shared-panel matrix multiplication
and register pressure before spending effort on minimal exits.

Reproduce with the [existing corpus commands](../gfx950-eligibility-2026-12-23/README.md#reproduce).
Run `cargo test --offline -p amd-codegen --test compose` and
`cargo test --offline -p fabimacptx-cli --test amd_cli` for focused checks.
The [next hardware campaign](../../campaign.md) tests all 676 alternatives
in both orders. No GPU performance or hardware qualification is implied.
