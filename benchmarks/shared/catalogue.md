# Optimization catalogue

Each entry names the proof a backend needs, a case that breaks it, and
the experiment that would change the decision. Reproduce the shared
cases with the [offline driver](README.md). Historical measurements below
are static counts for their own controls. They imply no GPU speedup.

## Redundant load elimination

**Hypothesis.** A second load can cost more than keeping the first result
live. Require the same address, width, mask and memory semantics. Invalidate
the fact at possible interfering writes, observable faults, synchronization
or control changes. Volatile reads remain observable.

**Counterexample.** [The shared kernel](fixtures/load_store_load.kir)
reads X, writes 7 to Y, reads X again and adds both reads modulo 2³².
With X initially all ones at the read position, the disjoint result is
`0xfffffffe`. Both an identical view and a single overlapping word must
give 6. Distinct arguments alone prove nothing. An invalid read must fail.

**Evidence.** [G13 memory facts](../../crates/agx-codegen/src/lower_kir.rs)
can use [builder guarantees](../../crates/kir-runtime/tests/optimization.rs)
for independent views. The raw entry has no such proof.
[CDNA scheduling](../../crates/amd-codegen/src/general/schedule.rs)
invalidates reads on writes. [P2.5](../amd/mi300x/results/gfx950-p2-2026-12-21/README.md)
changed zero pinned profiles even after widening the window.
The [shared run](results/README.md) retains identical objects across the
three bindings on each target.

**Next experiment.** Count provably redundant reads on real workloads
before trying an ahead-of-time disjoint variant. Recheck full active ranges
on every binding. Compare spills and resident time against the local control.

## Integer range analysis

**Hypothesis.** Known zero bits can eliminate alignment checks and high-word
arithmetic. [CDNA](../../crates/amd-codegen/src/general/opt.rs) propagates
possible set bits, treating runtime parameters and loop-carried values
conservatively. A pointer aligned in a single launch can change next time.

**Evidence.** [P1.5](../amd/mi300x/results/gfx950-p1-2026-12-21/README.md)
removed 350,651 instructions and 3,827 waits across 653 gfx950 profiles.
Reproduce the boundary check with
`cargo test -p amd-codegen range_proofs_never_assume_alignment_of_runtime_parameters`.

**Next experiment.** Count G13 address operations with provably zero
high bits. Compare facts on wrapping shifts and loop backedges before
considering any shared analysis.

## Aligned global bounds

For a naturally aligned power-of-two access of width W, the inclusive
last byte is `offset | (W - 1)`. Compare that unsigned value with the
exclusive arena length. Retain the high-word check, alignment test, mask
and fault path. Without alignment, a four-byte access at 13 in a 16-byte
arena would appear valid. [Boundary tests](../../crates/amd-codegen/tests/compose.rs)
include short tails and offsets near 2³². [AMD results](../amd/mi300x/results/gfx950-eligibility-2026-12-23/README.md)
justify measuring this route on hardware. Check throughput and fault
behavior before considering a default change.

## Subgroup participation

**Hypothesis.** A full-wave reduction can replace memory exchanges with
register permutations. Prove complete participating lanes, the requested
logical width and the broadcast result. A partial mask or a lane-specific
result breaks that equivalence. Keep logical halves independent at width 32.

**Counterexample.** The shared `partial_self` and `partial_down`
fixtures have identical inputs but require 13 and 0 respectively at
the last active lane. `logical_warps` tests lane numbering and ballots
across a 16×4 block. `shared_reverse` requires cross-warp visibility.

**Evidence.** [Recognition](../../crates/amd-codegen/src/compose/reduction.rs)
and [scheduling](../../crates/amd-codegen/src/lower.rs) are separate.
[P9](../amd/mi300x/results/gfx950-p9-2026-12-21/README.md) reduced the
width-64 butterfly from 41 to 26 instructions but increased NOPs from one
to six. Run `cargo test -p amd-codegen --test compose full_mask_broadcast_reductions_only`.

**Next experiment.** Compare resident latency at both widths with the
butterfly control. Count eligibility separately from measured wins.

## Matrix layout

**Hypothesis.** Grouping workgroups and permuting LDS chunks can improve
locality. Prove input layout, accumulation order, fragment mapping and
matching producer and consumer permutations. Swizzling only the write
changes the product.

**Counterexample.** In `wmma_layout`, D[0,4] must be 3. Transposing
the second operand gives 4 and omitting the accumulator gives 2.

**Evidence.** [Composition](../../crates/amd-codegen/src/compose/matrix.rs)
selects among [local schedules](../../crates/amd-codegen/src/matrix.rs).
[P11](../amd/mi300x/results/gfx950-p11-2026-12-21/README.md) increased
distinct A starts modulo 128 bytes from two to eight, at a cost of 24
extra code bytes over row-major. Run
`cargo test -p amd-codegen --test matrix k32_rejects_unpaired_xor`.

**Next experiment.** Compare row-major, grouped and grouped XOR on the
same device, dimensions and precision. Measure bank conflicts and time
before promoting an alternative.

## Comparing known integer words

**Accepted analysis.** Two known i32 operands and an explicit signedness
bit determine the six integer comparisons. For example, `0x80000000`
is below one in signed order and above it in unsigned order. No floating
predicate can be inferred. The [observation test](../../crates/kir/tests/known_cmp.rs)
compares both incumbent algorithms with the shared KIR fact.

[G13](../../crates/agx-codegen/src/regions/launch.rs) excludes addresses,
wide constants and unknowns. [CDNA](../../crates/amd-codegen/src/general.rs)
requires constant i32 inputs and retains its own diagnostic. Neither backend
uses this fact to infer an unknown scalar from a benchmark binding. See the
[measured trial](results/analysis.md). Each caller can revert independently.

**Rewrite decision.** Keep shifts local. At a count of 32, shifting one
right gives zero in [G13 loop analysis](../../crates/agx-codegen/src/regions/loops.rs)
and one in [CDNA machine folding](../../crates/amd-codegen/src/general/opt.rs),
where the shift count wraps. These are different levels of representation.
A common rewrite would first need an identical count domain.

Keep load reuse local too. The disjoint SAXPY alternatives pass on gfx950,
but the same cached package must reject an aliased binding. G13 has no
matching composition candidate in this experiment. Revisit when both
targets have the same proven preconditions and a measured benefit over
each local control.
