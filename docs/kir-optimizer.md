# KIR optimization across independent backends

**Revised design · 21 December 2026.** Keep optimization pipelines in
each backend. Share the [KIR semantics](kir-spec.md), conformance cases,
benchmark methodology and a catalogue of optimization results. Defer the
proposed `kir-opt` crate. NVIDIA work can proceed immediately.

This revision replaces the K0–K9 migration plan. It leaves the KIR grammar,
compiler defaults and existing builder optimizations unchanged.

## Why this design

An agent working on AMD load scheduling should be able to read the AMD
implementation, reproduce a workload and replace the pass without learning
G13 scoreboarding. Independent implementations let agents experiment in
parallel, measure target-specific trade-offs and revert one change in
isolation. Similar code in two backends is acceptable when the surrounding
invariants differ.

The risk is semantic drift. When an agent finds a correctness bug, preserve
the smallest reproducer and the expected behavior where every backend can
use them. Check which other targets admit that operation. Each affected
backend can fix the bug in its own representation. Agreement between two
compilers is useful evidence, but they can share the same misunderstanding.

## Architecture

```text
             PTX            AIR          Native KIR
               \             |              /
                 Verified KIR + requirements
                             |
           +-----------------+-----------------+
           |                 |                 |
       Apple AGX          AMD CDNA       NVIDIA (planned)
       local passes       local passes   local passes
       native checks      native checks  target checks
           |                 |                 |
           +-----------------+-----------------+
               Common fixtures and measurements
```

The bottom row belongs to testing and benchmarking. Compilation never
requires another backend or a hardware run. Each backend can depend
directly on `kir`. The diagram describes the intended boundary, with
coverage tracked separately for each frontend and target.

| Owner | Responsibility |
|---|---|
| KIR Core | Types, SSA, verification, numerical permissions, memory and subgroup semantics, requirements and reference execution |
| Shared test infrastructure | Fixture identities, independent expected results, allowed outcomes, negative cases and comparable measurement fields |
| Each backend | Analysis, recognition, legality proofs, rewrites, pass ordering, budgets, cost models, lowering, allocation, scheduling, hazard checks and encoding |
| Runtime for each target | ABI validation, launch-dependent checks, measured selection and dispatch |
| Optional shared helpers | Narrow analyses or rewrites that meet the extraction criteria below |

Preserve the [builder's](../crates/kir/src/builder.rs) existing
[expression elimination, opt-in contraction and fusion](../crates/kir/src/opt.rs).
Builder guarantees apply only to programs that establish those guarantees.
A raw import must independently prove any assumptions it needs. Keep
[optimization tiers](optimization-tiers.md) separate from numerical policy.
More compiler effort never grants permission to contract, reassociate or
approximate.

## How to transfer an optimization

1. **Start on one target.** Record the workload, bottleneck, compiler
   revision, baseline object and expected result. Change one pass at a
   time and retain a way to run its control.
2. **Prove the local change.** State the necessary facts, counterexamples
   and behavior when a fact is unknown. Reverify rewritten KIR and emitted
   objects. Invalidate analyses after changing their input. A failed
   verification is a compiler error.
3. **Publish the experiment.** Add a catalogue entry with links to the
   implementation, reproducer, tests and measurements. Include regressions,
   rejected approaches and the cases where the optimization loses.
4. **Evaluate another target independently.** Check whether the same
   bottleneck exists. Adapt the algorithm to that backend's IR and cost
   model, or record why it offers no benefit. Benchmark against that
   target's own control.
5. **Decide whether to share code.** Apply the criteria below. Keeping
   separate implementations is a valid outcome. Enable and roll back
   each backend independently.

Keep general compilation independent of launch cases, observed scalar
values, addresses, allocation layout, buffer contents and interpreter
results. A guarded alternative must be compiled ahead of binding. Recheck
its preconditions on every launch, including cache hits. Preserve the
original native path when the alternative is ineligible. An invalid
original binding remains an error.

## Optimization catalogue

Use one entry per technique. Record its hypothesis, required proof,
counterexample, target-specific choices, evidence and next experiment.
Link to benchmark reports so a later agent can reproduce the decision.

### First entry — redundant load elimination

```text
a = load X[i]
store Y[i], v
b = load X[i]
```

**Hypothesis.** Reusing `a` for `b` can save a load when keeping `a`
live costs less than reading memory again.

**Proof.** Establish identical read addresses, widths, predicates and
memory semantics. Exclude interference from other invocations, observable
faults, volatile accesses and intervening synchronization. Distinct
parameter slots give no disjointness guarantee.

**Counterexample.** If X and Y are the same view, the second load must
observe the store. A valid aliasing launch must retain that behavior.
If a candidate relies on disjoint views, check the complete active byte
ranges with checked arithmetic at binding. Even a one-word overlap fails
that condition.

**Local implementations.** [G13](../crates/agx-codegen/src/lower_kir.rs)
tracks relaxed word accesses during lowering and can forward stores.
[CDNA](../crates/amd-codegen/src/general/schedule.rs) tracks loads on
lowered steps. Their representations, invalidation boundaries and
register costs differ.

**Evidence and next experiment.** Use the [G13 benchmarks](../benchmarks/optimization/README.md)
and [AMD P2 study](../benchmarks/amd/mi300x/results/gfx950-p2-2026-12-21/README.md)
as starting points. The [shared suite](../benchmarks/shared/README.md) now checks disjoint
views, identical views and a one-word overlap. Compare correctness, load counts,
register pressure, spills and runtime on each target before considering
a common range helper. No cross-target speedup is assumed.

## When to extract shared code

| Candidate | Evidence required |
|---|---|
| Semantic rule or conformance case | A portable KIR requirement and a testable expected result or set of allowed outcomes. Capture it immediately. |
| Read-only analysis | At least two real consumers need the same fact with the same scope and failure behavior. Compare against both local implementations in observation mode. Explain every disagreement. |
| Rewrite | Both consumers agree on preconditions, effects and numerical behavior. Demonstrate a measurable advantage over the existing local implementations, such as lower compile cost or fewer repeated correctness fixes, within each target's performance budget. |
| Shared pipeline or new crate | Several accepted helpers need a stable boundary. Show that the dependency simplifies both consumers and preserves independent pass selection and rollback. |

Begin with the smallest pure Rust helper. Avoid a dependency from
`kir` to a backend. Keep the current standard-library and workspace-only
dependency policy. If the interface needs vendor-specific branches,
different notions of uniformity or a mandatory machine cost model, keep
the implementations local. Compare a proposed extraction against the
already optimized local paths, even when both beat an unoptimized build.

## Shared infrastructure

The [offline driver](../benchmarks/shared/README.md) implements priorities
1–3 for G13, gfx942 and gfx950. It records compiler and object identities,
checks equivalent frontend inputs and exercises aliasing and invalid reads.
See the [measured baseline](../benchmarks/shared/results/README.md) and
[optimization catalogue](../benchmarks/shared/catalogue.md). Hardware
qualification remains independent for each target.

The [comparison trial](../benchmarks/shared/results/analysis.md) covers
priority 5. G13 launch proofs and CDNA general lowering now use
[`Cmp::eval_i32`](../crates/kir/src/ir.rs) on two known words. Each
backend decides which facts it can prove and how to use them. The
interpreter remains an independent reference.

For priority 6, the [catalogue](../benchmarks/shared/catalogue.md)
records why shift folding and load reuse need separate implementations.
No proposed rewrite met both the semantic and performance requirements.
Priority 4 remains independent backend development.

## Delivery order

| Priority | Work | Completion criterion |
|---|---|---|
| 1 | Common benchmark records | Reproduce each backend's baseline with fixture, flags, device, compiler and object identities. Separate compile, resident GPU and checked replay time. |
| 2 | Differential conformance suite | Run the same positive and negative cases on applicable targets. Report unsupported operations and skipped hardware checks separately. |
| 3 | Optimization catalogue | Start with load reuse above. Add range analysis, subgroup participation and matrix layout when an experiment supplies evidence. |
| 4 | Independent backend work | Continue AGX and CDNA experiments and start NVIDIA bring-up without a common pass manager. |
| 5 | Selective analysis reuse | Trial a narrow helper with two consumers. Require unchanged incumbent binaries and launch contracts during observation. |
| 6 | Selective rewrite reuse | Adopt only qualifying transformations, with per-target measurements and independent rollback. |

The first three priorities improve infrastructure incrementally. They do
not block work on an individual backend. Priorities 5 and 6 are conditional.

## Measurement and release

Preserve the [G13 corpus](../benchmarks/cuda/README.md) and
[AMD replay](amd-general-coverage.md) as separate baselines. On gfx942
and gfx950 retain 634/634 pinned PTX entries and 744/744 decoded cases
per target, including the explicit zero-fill cases. Add equivalent AIR
and Native KIR fixtures where supported. Compare against independent
expected results, the KIR interpreter and decoded programs. For concurrent
operations, test forbidden observations as well as individual outputs.

The [AMD composition baseline](../benchmarks/amd/mi300x/results/gfx950-composition-2026-12-21/README.md)
found alternatives for 46 of 653 gfx950 profiles. The other 607 lacked
proof of dataflow (346), subgroup participation (246) or matrix layout
and accumulation (15). The [checked-operand trial](../benchmarks/amd/mi300x/results/gfx950-eligibility-2026-12-23/README.md)
raised coverage to 446/653 by optimizing existing arithmetic and bounds
checks without rewriting the surrounding algorithm. The subsequent
[ordered and module replay](../benchmarks/amd/mi300x/results/gfx950-ordered-2026-12-23/README.md)
reached 591/653. [Compact matrix panels](../benchmarks/amd/mi300x/results/gfx950-panels-2026-12-23/README.md)
raised this to 600/653 using the same staged memory proof for two
register layouts. [Private LDS retries and integer arithmetic](../benchmarks/amd/mi300x/results/gfx950-words-2026-12-23/README.md)
reached 620/653 while retaining the same resource limits.
[General arrays and large kernels](../benchmarks/amd/mi300x/results/gfx950-routes-2026-12-23/README.md)
reached 638/653 with 734 decoded comparisons.
[Warp votes and virtual clocks](../benchmarks/amd/mi300x/results/gfx950-votes-clocks-2026-12-23/README.md)
reached 643/653 with 742 comparisons. The ten remaining profiles
already consist of a single exit instruction. Each default
binary retained its original fingerprint.
A missing proof alone
establishes neither profitability nor demand from another backend.

Publish recognition, eligibility, decoded passes, hardware passes and
measured wins separately. Track cold compilation, cache hits, code size,
registers, spills and waits. For each change compare with its predecessor
and the original control on the same hardware. Divide total baseline time
by total selected time over the same workloads, including unchanged cases.
Requalify changed objects before enabling a new default. A shared change
must run every affected consumer's regression suite.
