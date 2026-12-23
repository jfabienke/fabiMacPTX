# KIR open issues and closure tests

This review covers Native KIR, the Rust CLI and runtime at `c937433` and the [Metal rerun](../benchmarks/metal/README.md#five-round-rerun). Priorities describe release risk. The [roadmap](roadmap.md) ranks strategic investments separately.

## P0 — Direct execution and result integrity

| ID | Evidence and impact | Close when |
|---|---|---|
| G03 | **Partial.** The [final-byte checker](../benchmarks/cuda/silicon.py) replays 13 OrbStack cases and [625 additional CUDA entries](../benchmarks/cuda/README.md#guarded-hardware-qualification). The CLI checks reviewed bytes and bindings before dispatch with `--require-si` and `--require-bindings`. | Extend instruction and control-flow coverage and integrate checks into general [submission verification](../crates/agx-iogpu/src/builder.rs). |
| G04 | **Partial.** The scoped checker validates per-lane addresses, byte and halfword tails, independent lanes in partial SIMD groups, same-lane in-place writes, shared bounds simultaneous shared stores and cross-warp conflicts between barriers. H04 checks each reduction input word is read exactly once. The batch transport checks resource extents and records completion failure details. | Carry logical buffer extents through general dispatch, check indexed accesses across layouts and capture completion history. |
| G05 | **Partial.** The guarded CLI layout passed [two 128-replay rounds](../benchmarks/cuda/README.md#native-g13-via-the-orbstack-shim). The [transport](../crates/agx-iogpu/src/transport.rs) restores inputs before timing and checks the full arena and outer guards after timing. | Measure the effect of reset and readback on dispatch spacing and investigate the observed p99 latency. |

### Closed by regression tests and dedicated-host checks

- **G01.** The [HD recovery investigation](../benchmarks/metal/g13-recovery.md) reproduced the one-page allocation mismatch. The corrected buffer covered observed writes at the historical offset during 128 timed O2 HD replays. Output, guards and recovery checks passed.

- **G02.** [Driver profiles](../crates/agx-iogpu/src/gate.rs) restrict compute to MacBookPro18,3 and Mac13,2 on build 26B131 with exact driver UUIDs and a known state layout.
- **G06.** The [extra-store regression](../crates/fabimacptx-cli/tests/cli_loop.rs) adds a write to input `a` in vector addition. A named check on `c` now rejects the change in eval, diff, batch, evolve and archive ingest. Additional outputs declared in `check_buffers` require exact full-buffer checks. Undeclared writes to inputs and padding still fail. Without a named check, differential comparisons cover all declared buffers.
- **V01.** [Comparison tests](../crates/kir-eval/src/case.rs) cover integer mismatches at maximum tolerance, nonfinite floats, signed zero and explicit bitwise checks. A separate test checks direct agreement between reference and candidate when both meet the expected tolerance.
- **V03.** [Tier-1 simulation](../crates/agx-codegen/src/sim.rs) coordinates cooperative lanes and checks barrier participation. Serial threadgroup execution cannot prove forward progress between groups.

## P1 — Correctness, validation and reliability

| ID | Gap | Closure test |
|---|---|---|
| V02 | **Partial.** Raw G13 lowering now verifies structural KIR. Immutable native programs reuse their verification. Parameter validation covers complete array extents and rejects overlapping parameters. The CLI rejects ambiguous argument tags and incompatible buffer roles. | Prove buffer access ranges and pointer roles across public import paths. Keep unbounded imports off the native live path. |
| V04 | Semantic coverage needs independent checks beyond agreement between related implementations. | Compare original and optimized IR, Tier-1, decoded silicon and hardware on randomized valid cases. Cover nonfinite arithmetic, FMA contraction, cancellation, shifts, signed extension, address scaling and alignment. |
| V05 | [Native execution](../crates/kir-runtime/src/dispatch.rs) checks the transformed program against its own reference. [Chain tests](../crates/kir-runtime/tests/optimization.rs) compare separate and fused execution with two outputs, repeated writes and guarded tails. Extend independent equivalence coverage to specialization and more shapes. | Compare fused versus separate launches across mixed bindings, alias restrictions, repeated writes, guarded tails and several shapes. Require explicit permission for changed rounding. |
| V06 | Persistent [live sessions](../crates/agx-iogpu/src/session.rs) have mock tests. The Metal comparison used batch transport. | Exercise reuse, scalar and geometry changes, resizing, failures, explicit close and teardown on dedicated hardware after G01. Check resource stability and recovery counts. |
| V07 | **Partial.** [Offline search tests](../crates/kir-search/tests/search.rs) cover mixed and total measured failure, untested elites, separate Pareto units, rejected archive candidates and incomplete archive rounds. | Add failed timing baseline and out-of-order transport fixtures. Require held-out inputs before promoting a winner. Retain the existing archive integrity tests. |
| V08 | Two corpus tests require local inputs. New closures need repeatable CI evidence. | Run PTX and llama corpus jobs where fixtures exist. Add portable reduced fixtures for regressions, optimizer differentials, launch errors and cross-target artifacts. Record skipped coverage explicitly. |

## P1–P2 — Benchmark and performance work

| ID | Gap | Closure test |
|---|---|---|
| B01 | [Six rounds](../benchmarks/metal/g13-recovery.md#three-way-comparison) completed on all four application workloads and four pointwise cases. | Retain these results as the matched baseline. Extend to additional machines and sizes. |
| B02 | Direct residual and distance p90 exceeded Metal despite lower medians. | Correlate queue, scheduling, completion and clock behavior with Instruments. Report confidence intervals before claiming a winner. |
| B03 | First-process, repeated-build and execution timings use different cache and timing boundaries. | Separate compilation, cache lookup, pipeline creation, packing, uploads, command encoding, submission, device time, readback and end-to-end application latency. Compare cold, warm and retained executables independently. |
| B04 | CLI buffer capacity divided by time is a proxy for bandwidth. The benchmark uses four pointwise kernels. | Count actual logical reads and writes. Measure working sets across cache levels, reuse, strides, alignment, register pressure and occupancy. Add reductions, scan, transpose, tiled matrix multiply and a complete application pipeline. |
| B05 | The [native runtime](../crates/kir-runtime/src/lib.rs) repacks host arenas, copies buffers and runs a CPU reference on each checked launch. Cache lookups compare complete programs. | Profile allocations and copies, reuse prepared layouts and scratch storage, measure cache hit and eviction costs, and retain correctness checks when changing execution policy. |
| B06 | Benchmark records lack individual samples and complete failure metadata. The summary cannot detect all truncated runs. | Store planned rounds, ordering, compiler versions, flags, hashes, sample counts, raw timings, verification scope, recovery deltas and failure stage. Reject missing rounds and mixed hardware profiles. |

## P2 — Compiler, runtime and API coverage

- [ ] **C01. Control flow.** Qualify masked SSA edge copies, loops and wider comparisons on hardware. Extend multidimensional native launches. Test joins, backedges, inactive lanes and nonmultiple dimensions.
- [ ] **C02. Memory.** Extend register-backed private storage with spilling, extend the [single-lane module test](../benchmarks/cuda/results/qualification.json) to multi-lane indirect parameters and persistent native sessions, and specialize shared allocations. Run [shared reverse](../examples/kir/shared_reverse.kir) through KIR across multiple SIMD groups.
- [ ] **C03. Synchronization.** Qualify device fences, volatile accesses, serialized wide atomics, shuffles, votes and reductions on G13X. Implement system scope and counted barriers. Test partial masks and divergent lanes.
- [ ] **C04. Data types.** Extend checked conversions, packed operations, FP16, BF16 and wider integer and floating-point semantics. Declare unsupported or emulated operations per target.
- [ ] **C05. Optimization.** Extend the [local G13 memory and scheduling passes](optimization-tiers.md) with range analysis, loop transformations, tiling, vectorization and a high-pressure fallback. Integrate portable candidates into search and calibrate static estimates against measurements.
- [ ] **C06. Builder and runtime.** Extend the [pointwise builder](../crates/kir/src/builder.rs) with structured control flow, buffer views and explicit extents. Design asynchronous completion, batching, residency and ownership rules. Test invalid lifetimes and overlapping views.
- [ ] **C07. Bindings.** Extend [C and Python](../crates/kir-ffi) beyond same-thread float maps. Add typed arrays, multiple outputs, detailed errors, lifecycle tests and a versioning strategy. Defer a stable ABI until portability is demonstrated.
- [ ] **C08. Capabilities.** Expose native, emulated and rejected operations, subgroup width, numerical policy, memory limits, synchronization and matrix support. Distinguish successful emission, loading, simulation and physical execution.
- [ ] **C09. Apple coverage.** Qualify each OS, driver and GPU combination independently. Add G14, G15 and G16 only with matching conformance and reliability data.
- [ ] **G13 exponential accuracy.** The [Black–Scholes control](../benchmarks/cuda/README.md#h86-blackscholes) needs `--fp strict-exp2` for exact agreement. The default native exponential can differ from host math. Characterize error and cost across wider inputs before considering a default change.
- [ ] **C10. Frontends.** Extend the [634 simulated CUDA Samples entries](../benchmarks/cuda/README.md#execution-gaps) to broader inputs and grid shapes. Compare the 100 partial-warp reductions with NVIDIA reference runs. They pass on G13 with explicit zero-fill and fail the default mathematical checks. Qualify multi-CTA grid synchronization and persistent allocation separately. Extend [AIR import](air.md) to more resource bindings and function constants. Reduce [AIR compilation cost for long unrolled sums](../benchmarks/cuda/air-parity.md#compilation) and measure the same kernels with Metal function constants. Evaluate an optional MLIR bridge separately.

## Backend and release milestones

- [x] **T01a. AMD MI350X.** [Native KIR matrix multiplication](roadmap.md#native-kir-matrix-multiplication-on-mi350x) passed 414 hardware trials and met the FP64 performance target at all three tested sizes.
- [ ] **T01b. CUDA Tensor Core tiles.** [Four PTX variants](amd-backend.md#cuda-tensor-core-tiles) pass offline. Verify all 12 guarded MI350X launches and compare against NVIDIA before extending to shared-memory CUDA GEMMs.
- [ ] **T01. AMD portability.** Qualify MI300X and RDNA hardware separately. Compare wave32 and wave64 masked collectives with logical KIR warps.
- [ ] **T02. NVIDIA.** Emit PTX and execute original and regenerated programs on the same NVIDIA device with identical fixtures.
- [ ] **T03. SPIR-V.** Independently validate and execute OpenCL modules. Implement Vulkan compute separately with its own storage classes, resource bindings and structured control flow.
- [ ] **T04. Additional paths.** Evaluate native CPU SIMD, generated MSL, Intel Xe, WGSL, Adreno and Mali in [roadmap order](roadmap.md#planned-kir-backends). The current Metal benchmark uses hand-written MSL.
- [ ] **T05. Specification.** Keep KIR preliminary until at least one additional physical backend exercises its assumptions. Prefer two before freezing subgroup, argument, memory and numerical semantics. Publish a common conformance matrix.
- [x] **T06. Reproducibility.** A clean source export of `c937433` passed the locked offline workspace suite (105 passed, two external corpus tests ignored), HD layout test and C and Python binding checks. Repeat these checks at release time.

The previously fixed CR-01 through CR-08 cases remain regression requirements. G06 and V01 document different cases. No causal connection between those CLI findings and the GPU fault has been established.
