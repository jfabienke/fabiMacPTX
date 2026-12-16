# KIR optimization tiers

**G13 implementation and roadmap.** Use **O1** when a kernel may run only once, **O2** by default, and **O3** when many launches can repay extra compilation. The tier controls compiler effort. It never grants permission to change numerical results, relax memory ordering or submit work to hardware.

| Tier | Intended use | Initial G13 strategy | Target median build time |
|---|---|---|---:|
| O1 | Interactive JIT and short-lived kernels | One pass through the backend in program order | <25 µs |
| O2 | General application code | One latency-aware schedule with register coalescing | <100 µs |
| O3 | Repeated inference, simulation and training kernels | Compare up to three deterministic schedules | <1 ms |

These are engineering targets for the four [M1 Ultra pointwise fixtures](../benchmarks/metal/README.md#five-round-rerun). Measure warm, uncached native builds as defined below. Larger kernels and other backends need their own baselines. Never stop a pass because a wall-clock deadline elapsed. Identical inputs should produce identical artifacts under the same compiler and target profile.

## What exists today

Native [`CompileOptions`](../crates/kir-runtime/src/lib.rs) defaults to `optimize: true, contract: false`. It runs [portable optimization](../crates/kir/src/opt.rs) and a strict [G13 backend](../crates/agx-codegen/src/opt/mod.rs). The CLI supports `--O0` through `--O3`. Its optimized tiers allow contraction by default. Pass `--fp strict` to `eval` for comparison with native defaults. O0 retains simple register assignment. See the [benchmark report](../benchmarks/optimization/README.md) for all implementation steps.

For an FP32 `ex2.approx` whose error is amplified by subtraction, try
`eval --O3 --fp strict-exp2`. This opt-in G13 region lowering preserves
strict contraction rules and evaluates the exponential with range reduction
and explicit FMAs. It adds instructions and can increase register pressure.
It leaves native logarithm and reciprocal square root unchanged. The
[Black–Scholes control](../benchmarks/cuda/README.md#h86-blackscholes)
checks one sensitive pair. Correct rounding for every input remains unproven.

## Pass selection

### O1 — Minimize compilation latency

Lower once. Run local copy propagation, constant folding and dead-code elimination. Preserve instruction order with `SchedulePolicy::ProgramOrder` to skip the scheduler's pairwise dependency analysis. Use graph coloring without move coalescing and round-robin scoreboarding. Skip unrolling, optional expression analysis and variant generation. Honor explicitly requested floating-point transformations.

Start with the existing allocator. Profile allocation and liveness costs before adding a linear-scan allocator. Compare compile time, register usage and emitted waits against O2 on the same input.

### O2 — Balance compilation and execution

Preserve the current optimized path for each frontend during migration. Native programs use block-local common subexpression elimination. G13 applies bounded unrolling to eligible counted loops (factor four), peepholes, critical-path scheduling, graph coloring with move coalescing and round-robin scoreboarding. The current pointwise fixtures have no loops to unroll.

Add range and alias analysis incrementally. Reuse an earlier load only when the compiler can prove the address is unchanged and no intervening write or synchronization invalidates it. Preserve ordering when proof is unavailable. Cover imported KIR separately from builder programs, whose bindings provide stronger guarantees.

### O3 — Spend more time on reusable code

The [Native KIR experiments](../benchmarks/cuda/native-optimization.md)
measure load scheduling, bounded loop expansion and direct uniform addressing
on G13. Build the CLI with `--features o3-native` and use
`eval --g13 --O3 --fp strict --sb batch0` with a case. For a specialized
shader, changing scalar values or block dimensions requires recompilation.
The one-warp reduction is a separate kernel for full batches of eight rows.

The opt-in `o3-cooperative` CLI feature extends this path for
[tiled GEMM and paired sums](../benchmarks/cuda/cooperative.md).
The caller supplies the algorithm in KIR. G13 can lower a constant lane
shuffle to a broadcast when it proves full participation and a full mask.
It can also issue an indexed two-word load into an aligned register pair.
The scheduler tracks both results until the corresponding wait. The
backend keeps strict FP32 accumulation order. Reuse the compiled shader
to amortize specialization.

For [AIR compute kernels](../benchmarks/cuda/air-parity.md), `o3-loops`
recognizes a single-block recurrence with one incoming branch. It expands
at most 128 iterations and 1,024 copied instructions per arithmetic loop.
The pass evaluates unsigned integer control and preserves the exact order
of FP operations. The launch path accepts positive, exact trip counts
before grouping independent loads. `o3-immediates` includes those changes
and avoids materializing proven shuffle operands. Use the same `batch0`
and strict FP settings as above. Both features leave earlier builds available.

The initial implementation compares schedules while holding the arithmetic and scoreboard policy fixed. The [O3 development stages](#o3-development-stages) below extend this baseline. They share one public `--O3` flag.

1. Prepare and lower the program once through the O2 transformations preceding scheduling. Keep this intermediate program immutable.
2. Build the O2 schedule first. Also try `MinRegPressure` and `LoadHoist` in that order. Skip duplicate schedules before allocation. Keep the same floating-point and scoreboard policies across candidates.
3. Allocate, encode and verify each distinct schedule. Discard an optional candidate that exceeds register limits. Propagate malformed IR, unsupported operations and verification failures. Never mask a failed correctness check by selecting a different variant.
4. Keep the critical-path baseline on a tie. Eligible alternatives must reduce estimated cycles without increasing register groups or shared bytes relative to that baseline. Choose the lowest cycle estimate, then fewer register groups, smaller silicon code and finally fixed schedule order. Report the winning schedule and rejection reasons. Cache only the winner.

For example, given an O2 estimate of 100 cycles using two register groups, select a 94-cycle schedule using two groups over a 90-cycle schedule requiring three. The latter could reduce occupancy. If the baseline itself fails, return its error.

The estimate predicts performance. Publish a GPU speedup only after paired hardware measurements. For example, an extra 300 µs of compilation at a measured saving of 2 µs per launch breaks even after 150 launches.

## O3 development stages

All three stages have initial implementations. The tables identify further work. The following candidates are ordered by implementation priority within each stage. The references describe public techniques. Apple's published examples establish some Metal capabilities, but do not disclose the full pass sequence or which passes ran on our four kernels. Study the algorithms and build independent Rust tests. Keep the existing dependency-free compiler path.

### O3.1 — Instruction optimization

**Scoreboard accounting.** The [allocator](../crates/agx-codegen/src/opt/regalloc.rs) can assign eight logical slots. The [G13 encoder](../crates/agx-codegen/src/hw_g13.rs) retains only the low bit for device memory operations and waits. Logical slots 0 and 2 therefore share a hardware group. The cycle estimator tracks the latest completion in each of two physical groups. The allocator limits batched and alternating slots to eight outstanding messages each. The logical Tier-1 verifier remains independent. Pressure scheduling counts the final local use of each distinct operand. O3 holds the selected scoreboard policy constant.

| Candidate | Open-source reference | KIR experiment |
|---|---|---|
| Scoreboard optimization | [Mesa Asahi wait insertion](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-26.2.2/src/asahi/compiler/agx_insert_waits.c) tracks pending writes and operation counts per slot. | Model both encoded groups independently of the Tier-1 verifier. Test register reuse, group capacity and waits across block exits. Compare `rr8`, `batch0` and `dual2` on a fixed schedule before changing defaults. |
| Register pressure | [LLVM AMDGPU scheduler](https://llvm.org/docs/doxygen/GCNSchedStrategy_8cpp.html) revisits regions whose register use limits occupancy. | Record peak live values per block. Retry pressure-heavy blocks first and check whether allocated register groups actually decrease. Keep G13 occupancy thresholds target-specific. |
| Scheduling variants | Use the [existing G13 policies](../crates/agx-codegen/src/opt/schedule.rs) and the bounded comparison above. | Compare critical path, pressure reduction and load hoisting. Fix the best schedule before experimenting with wait policies to bound compilation cost. |

Apple describes [occupancy hints at pipeline creation](https://developer.apple.com/videos/play/wwdc2023/10127/?time=351). Our first O3 filter only prevents resource growth. Add launch-aware occupancy scoring once a known block size can be included in the cache key. Register spilling needs a separate design for scratch storage and its cost.

**Test first** with HD luminance, momentum SGD and a synthetic sequence of independent loads followed by dependent arithmetic. Include slots 0 and 2 outstanding together. Compare encoded waits, stalls, register groups and full outputs with O2. Require a verified model of physical group limits before enabling a new policy. Fewer waits alone cannot establish a speedup.

### O3.2 — Memory optimization

[The G13 lowerer](../crates/agx-codegen/src/lower_kir.rs) tracks up to 16 recently accessed 32-bit words in each basic block. It reuses a load or forwards a stored value when the base, index, shift and memory attributes match. Block boundaries and barriers clear the facts. Any store through a raw or imported kernel invalidates earlier facts because separate parameters may alias. An exact subsequent read can still use the stored value.

For native pointwise kernels the runtime provides disjoint writable planes. O3 preserves facts about other planes across a store and removes an overwritten store when all intervening reads have been forwarded. An uncertain index prevents that removal. These transformations also run with an explicit schedule. Inspect `loads_reused`, `stores_forwarded` and `stores_removed` in the optimization report. A CLI input has no native binding proof, so the final count stays zero for raw KIR.

| Candidate | Open-source reference | KIR experiment |
|---|---|---|
| Alias analysis and redundant load elimination | [LLVM MemorySSA](https://llvm.org/docs/MemorySSA.html) combines memory dependencies with alias queries. | Start within a block. Track binding, byte range and reaching write. Invalidate reuse at unknown writes, barriers and unsupported memory effects. Extend this O3 analysis across blocks only with dominance and path proofs. |
| Vectorization | [LLVM LoadStoreVectorizer](https://llvm.org/doxygen/LoadStoreVectorizer_8cpp_source.html) groups compatible memory operations and checks target legality. | Combine adjacent words accessed by **one lane** after adding wider G13 lowering and simulator support. Require alignment, contiguous ranges and a scalar tail. Never widen across a buffer boundary. |
| Coalescing | [Triton Coalesce](https://github.com/triton-lang/triton/blob/main/lib/Dialect/TritonGPU/Transforms/Coalesce.cpp) selects layouts for memory operations. | Arrange **neighboring lanes** to access adjacent words when the iteration space can be remapped safely. Preserve visible thread IDs and include layout conversion costs. |

Apple documents [load vectorization and preloading constant data into uniforms](https://developer.apple.com/videos/play/wwdc2020/10632/?time=1275). KIR already passes scalar parameters in uniforms. A further candidate is promoting proven invariant buffer reads when the uniform budget permits. For values explicitly fixed by the caller, study [Metal function constants](https://developer.apple.com/videos/play/wwdc2023/10127/) to extend builder constants into cached specializations that remove branches and loads.

**Test first** with repeated reads separated by disjoint and overlapping stores, then aligned, misaligned, strided and odd-length copies. Compare instruction counts, actual bytes transferred where counters permit, and elapsed time. The current luminance kernel reads separate planes. Its three per-lane loads are not adjacent.

### O3.3 — Algorithmic optimization

[`VerifiedKernel::then_many`](native-kir.md#composing-pointwise-kernels) composes a caller-selected sequence in one pass. This works independently of the tier and preserves the original arithmetic order. The [benchmarks](../benchmarks/optimization/README.md#memory-and-pointwise-fusion) compare separate launches, pairwise fusion and chain fusion. General loop, layout and tile transformations remain future work.

| Candidate | Open-source reference | KIR experiment |
|---|---|---|
| Loop transformations and tiling | [MLIR structured operations](https://mlir.llvm.org/docs/Tutorials/transform/Ch0/) retain iteration and indexing information. [Triton matmul](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) groups output tiles for L2 reuse. | Preserve shapes and strides before lowering. Compare loop-invariant code motion, bounded unroll factors and tile orders on transpose and matmul. Handle partial tiles without changing reduction order under strict math. |
| Software pipelining | [MLIR SCF loop pipelining](https://mlir.llvm.org/doxygen/LoopPipelining_8cpp_source.html) separates startup, steady-state work and completion. | Overlap next-iteration loads with current arithmetic. Check loop-carried dependencies, live ranges and waits. Fall back for short loops and unproved bounds. |
| Producer-consumer fusion | [MLIR tile-and-fuse](https://mlir.llvm.org/docs/Tutorials/transform/Ch0/#producerconsumer-fusion-and-rematerialization) limits producer work to the slice needed by a consumer. | Extend [explicit pointwise fusion](../crates/kir/src/builder.rs) to compatible tiles. Eliminate a temporary only when no other consumer can observe it. Require caller permission across launches. |

**Test first** with two explicitly composed pointwise kernels against separate launches. For tiled and pipelined kernels, first implement the required loop, grid, shared-memory and synchronization semantics. Exercise zero, short and nonmultiple trip counts. Measure combined application latency, temporary traffic and register pressure. Keep an unfused reference.

Keep the initial schedule comparison bounded as each stage lands. Add one transformation family at a time and isolate its effect against the preceding stage. Leave exhaustive combinations of layouts, tile sizes, scheduling and launch geometry to `kir-search`.

## API and compatibility

- **Rust.** Use [`Device::compile_with_tier`](native-kir.md#verification-and-numerical-behavior) with `OptimizationTier::{O1, O2, O3}` and `NumericalOptions`. Existing `Device::compile` maps `optimize: false` to O0 and `true` to O2. Keep G13 scheduling and scoreboard settings in `agx-codegen`.
- **CLI.** Share tier resolution across `eval`, `diff`, `batch` and archive compilation. Accept at most one distinct level from `--O0` through `--O3`, defaulting to O2. Resolve overrides after parsing. Preserve existing O0 restrictions. An explicit `--sched` on O3 bypasses schedule selection and compiles only the requested schedule. `eval` reports `tier`, `sched`, `fp` and `sb` for optimized builds. Automatic O3 selection also reports costs or skip reasons in `schedules`.
- **Numerics.** Preserve each entry point's defaults. Compare tiers under the same explicit policy. Strict preserves separate operations and explicit FMA. Contraction requires permission under the selected policy. Keep `--g13` arithmetic emulation separate from `--fp`. No tier implies fast math.
- **Other targets.** Report which tiers a backend supports. Reject unsupported requests explicitly. The current Clang adapter uses `-O0` or `-O2`. Qualify AMD and SPIR-V independently before adding new mappings.
- **Search.** Keep `kir-search` and `evolve` opt-in. They may explore many kernels, compiler settings and launch shapes. O3 performs bounded compilation with no profiling, mutation or hardware access. Store the resolved settings with archive winners for replay.

Key cached executables by verified program and bindings, target profile, tier, numerical policy, overrides and any specialization inputs. Include compiler and cost-model versions for persistent artifacts. Record cache hits separately from compilation.

The following command establishes today's strict O2 baseline. Substitute `--O1` or `--O3` while holding the case and floating-point policy fixed.

```sh
cargo run --release -p fabimacptx-cli -- eval examples/kir/saxpy.kir \
  --case examples/kir/saxpy.case.json --g13 --O2 --fp strict
```

## Validation and rollout

1. **Preserve O2.** Snapshot current O0/O2 outputs, code hashes and CLI defaults. Test flag order, cache separation, explicit FMA, rounding boundaries, aliasing, guarded tails and unsupported operations. Keep structural checks, target limits, hazard verification and launch checks at every tier.
2. **Qualify O1.** Compare strict builds against the original KIR interpreter and Tier-1 simulator over the full arena. Include untouched inputs and padding. Use an independently specified reference for permitted rounding changes.
3. **Qualify O3.** Test identical schedules, ties, register exhaustion, deterministic selection and rejection of invalid candidates. Compare each candidate with the reference before accepting the policy in regression tests. Retain the critical-path schedule when no candidate improves the score. O3 memory transformations apply before this comparison.
4. **Measure.** In release builds, rotate workload and tier order over five rounds. Time typed construction through both encodings, clearing the executable cache before each of 21 repeat builds. Report the median of per-round medians for each fixture, first-request latency, p90, code bytes, GPRs, waits and estimated cycles. CLI `compile_us` starts with an existing kernel and has a different scope.
5. **Validate hardware separately.** On qualified hosts, measure matched GPU p50/p90 and end-to-end time with the same inputs, launch and arithmetic. Require correct outputs, intact guards and zero recovery delta. Follow the [live execution restrictions](../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only). Extend coverage to reductions, transpose and matrix multiplication as lowering support lands.
