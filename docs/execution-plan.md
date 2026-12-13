# G13 execution plan after M22

The first deliverable is a checked reduction that runs through the Rust CLI,
the Native KIR runtime and a small CUDA Driver API adapter. It should produce
the same partial sums and final result across two dependent launches. This
exercises synchronization, persistent buffers and dispatch overhead in one
workload. Start with integer inputs and add floating point after defining
the allowed reduction order and error budget.

## Scorecard and proposed targets

Keep the [M22 baseline](../benchmarks/cuda/results/mitigations.json) at
[abff6f1](https://github.com/jfabienke/fabiMacPTX/commit/abff6f19819a0f92fa96bf977d6312f1bafae8f5).
Count each pinned PTX file and entry pair once. Publish the numerator,
percentage, percentage-point change, regressions and skipped cases after
each step. Keep failures and unsupported launches in the denominator.

| Measure | M22 | Next checkpoint | Longer-term target |
| --- | ---: | ---: | ---: |
| G13 O2 emission and offline preflight | 634/634 (100%) | Preserve all 634 | Preserve all 634 |
| Interpreter and Tier-1 agreement | 204/634 (32.18%), 221 cases | 317/634 (50%) reached at M24f | 603/634 (95.11%) |
| Direct IOGPU on the qualified M1 Ultra | 5/634 (0.79%) | 16/634 (2.52%) across at least four workload families | 571/634 (90.06%) |
| Driver compatibility | No adapter baseline | Run the existing pointwise host runner | Run three multi-kernel programs with resident data |
| Performance | [Six matched rounds on eight cases](../benchmarks/metal/g13-recovery.md#three-way-comparison) | Reproduce all eight with raw timings | Cut warm end-to-end p50 by 10% on two profiled workloads without a p90 regression above 5% |

These are planning targets. Promote hardware cases individually. Report
independent reference coverage separately from simulation agreement and
record hardware results by machine, OS build, driver and shader hash.

## Progress since M22

| Step | Passing entries | Change | Cases | Sample directories |
| --- | ---: | ---: | ---: | ---: |
| M23 · Per-case replay and CI checks | 204/634 (32.18%) | +0.00 pp | 221 | 51 |
| M24a · Cooperative and thread-fence reductions | 240/634 (37.85%) | +5.68 pp | 267 | 51 |
| M24b · Aligned and misaligned copies | 252/634 (39.75%) | +1.89 pp | 279 | 52 |
| M24c · Tiled matrices, transposes and Sobol states | 270/634 (42.59%) | +2.84 pp | 298 | 57 |
| M24d · Vector arithmetic and memory | 295/634 (46.53%) | +3.94 pp | 325 | 74 |
| M24e · Votes, scans, traversal and compaction | 305/634 (48.11%) | +1.58 pp | 335 | 78 |
| M24f · Block reductions, histograms and images | 317/634 (50.00%) | +1.89 pp | 347 | 82 |

**M24 reached 50% with 113 additional passing entries.** The
[fixture record](../benchmarks/cuda/results/mitigations.json) preserves
all earlier cases. Of 317 simulated entries, 305 have at least one explicit
output, global or printf expectation. Twelve rely on differential agreement
alone. Add independent expectations to those twelve during M25.

### Remaining work at M24f

1. Compare the [100 failing shuffle probes](../benchmarks/cuda/README.md#partial-warp-reductions)
   on NVIDIA hardware. Separate invalid launch assumptions and inactive
   source reads from compiler errors. Keep the mathematical checks intact.
2. Of 217 entries without fixtures, start with segmentationTreeThrust (37)
   and radixSortThrust (21). Verify connectivity and stable key/value
   permutations, including duplicate keys and tails.
3. Prioritize large storage and synchronization cases within that backlog.
   Eighteen untested entries use per-lane scratch. Seventeen of those also
   use device-backed CTA storage, including nine tensor kernels. Check
   memory budgets and cross-warp visibility before considering hardware.

## 1. Establish execution correctness

**M23 — Reproducible failures.** The [fixture runner](../benchmarks/cuda/check_samples.py)
records launch geometry, hashes, numerical policy, reference source, failure
stage and replay command. CI rejects missing cases even when another input
for the same kernel passes. Preserve minimized failures as Rust regressions.

**M24 — Simulation coverage.** The suite now exercises private spill frames,
a four-warp TF32 multiplication and partial warps. The five largest gaps
at M22 accounted for 207 of 430 missing entries.

| CUDA Samples directory | Unchecked at M22 | Independent check |
| --- | ---: | --- |
| `reduction` | 106 | Per-block sums for valid block sizes, exact multiples and tails |
| `segmentationTreeThrust` | 38 | Small labeled graphs, connected components and sorted edge invariants |
| `threadFenceReduction` | 30 | Partial sums, final sum and counter reset across launches |
| `radixSortThrust` | 21 | Stable key/value ordering, duplicates, selected bit ranges and permutation checks |
| `alignedTypes` | 12 | Bytewise copies, field offsets, padding and sentinels |

**M25 — Test the reference itself.** Compare original PTX on NVIDIA hardware
with the same inputs on the KIR interpreter and G13 simulator. Extend the
[CUDA runner](../benchmarks/cuda/cuda_runner/main.cpp) beyond pointwise
parameters. Start with the reduction, a scan, a tiled GEMM and a contended
atomic. Preserve reference outputs and device metadata. Use exact bits for
integers and defined special values, declared tolerances for floating point,
and invariants for valid nondeterministic outcomes. Record unavailable
NVIDIA runs as pending. Compare O1, O2 and O3 against the original program,
including every writable buffer, untouched inputs, globals and guards.

**M26 — Qualify final code and hardware.** Address [G03–G05](open-issues.md)
by independently decoding final G13 instructions, checking branches, waits
and logical buffer bounds, and testing that corrupted encodings or guards
fail offline. Revalidate the five existing cases. Expand the [reviewed
allowlist](../benchmarks/cuda/qualify.py) through copies, transpose,
reductions and tiled kernels. Require offline agreement, a reviewed launch
and a matching driver profile before each new hardware case. Never submit
scanner output. Follow the [dedicated-host procedure](../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Check every replay. On a timeout, mismatch, guard change, failed completion
or recovery increase, stop the run, retain diagnostics and isolate the failing
case before retrying. Serial simulation cannot establish cross-workgroup progress.

## 2. Build runtime compatibility

Start offline after M23. Keep the Rust CLI, Rust callers and bindings on the
same [runtime](../crates/kir-runtime/src/lib.rs) and case semantics.

1. **Resident execution.** Support module storage, typed buffer views,
   reusable scratch, dynamic shared memory and multidimensional launches.
   Run the two-pass reduction without host copies between passes. Check
   resizing, overlapping views, stale handles, failed launches and teardown
   with mocks, then run 1,000 reuse cycles on qualified hardware with stable
   allocation counts and zero recoveries.
2. **CUDA Driver API subset.** Inventory the calls made by the existing
   runner. Implement device and context queries, PTX module loading from
   file and memory, function lookup, allocation, copies, argument packing,
   launch, synchronization, events and cleanup. Build the runner against
   the adapter without changing its workload logic. Compare output and
   error behavior with the NVIDIA run. Publish a supported, emulated or
   rejected status for each call. Reject unsupported binaries explicitly.
3. **Application compatibility.** Add ordered streams and event dependencies.
   Test reduction, scan and an image-processing pipeline with resident
   buffers and independent outputs. Exercise early free, module unload and
   errors crossing stream boundaries. Track persistent heap storage and
   cooperative grids separately under the [current ABI limits](kir-spec.md#61-standalone-g13-bindings).

## 3. Improve measured performance

Begin instrumentation alongside M23. Benchmark only verified configurations.

1. **Locate the cost.** Use Instruments Time Profiler and Allocations with
   signposts around compilation, cache lookup, packing, transfer, submission,
   waiting, verification and readback. Separate cold builds, warm cache hits
   and retained executables. Investigate residual and squared-distance p90
   first. Use uninstrumented runs for published timings.
2. **Remove repeated work.** Measure prepared bindings, persistent buffers,
   scratch reuse and fewer host round trips individually. Keep the checked
   path and report its validation cost separately. Compare against the same
   workload before each change.
3. **Optimize kernels.** Follow [O3.1–O3.3](optimization-tiers.md#o3-development-stages).
   Sweep scheduling and register pressure, then working-set size, stride,
   alignment and load reuse. Finally compare tiled GEMM, pipelining and
   fusion against unfused implementations. Record logical bytes moved,
   spills, occupancy, shader size and compilation cost. Confirm suspected
   cache effects with counters where available.
4. **Decide from paired runs.** Compare hand-written Metal, KIR via Metal
   and Native KIR on the same Mac with matched inputs, precision and work.
   Rotate order for at least six rounds. Save raw samples, p50, p90 and a
   95% confidence interval for paired speedups. Report speedup as baseline
   time divided by candidate time. Use matching host boundaries for
   end-to-end comparisons. Label device timestamp sources separately.
   Repeat inconclusive runs and reject incomplete or incorrect results.

## Review after each change

Run the [offline coverage checks](../benchmarks/cuda/README.md#reproduce-and-track-each-change)
and workspace tests. Publish the scorecard with each fixture or optimization
change. At 50% simulation coverage, rerank the remaining families using
observed failure causes. Prioritize cross-workgroup ordering, large scratch
allocations and unsupported launch contracts before expanding hardware runs.
