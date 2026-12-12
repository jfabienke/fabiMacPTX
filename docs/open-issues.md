# KIR open issues and closure tests

This review covers Native KIR, the Rust CLI and runtime at `c937433` and the [Metal rerun](../benchmarks/metal/README.md#five-round-rerun). Priorities describe release risk. The [roadmap](roadmap.md) ranks strategic investments separately.

## P0 — Direct execution and result integrity

| ID | Evidence and impact | Close when |
|---|---|---|
| G01 | **GPU recovery remains unexplained.** [HD luminance](../benchmarks/metal/README.md#direct-execution-incident) failed on Mac13,2 at dispatch 34 with status `0xb`, a BIF0 write fault and one recovery. The offline fixture checks binding and dispatch layout with synthetic addresses. | Identify the cause and add a failing regression. Require staged dedicated-host validation with correct outputs, intact guards and zero recovery delta before lifting the suspension. |
| G03 | **Incomplete final verification.** Tier-1 simulation operates on different bytes from the submitted program. [Submission checks](../crates/agx-iogpu/src/builder.rs) cover resources, descriptors, command structure and termination. | Independently decode and validate the final silicon stream, including control flow, register use, memory operations and waits. Test changed encodings and compare with Tier-1 semantics. |
| G04 | **Partial.** The batch path checks returned resource extents, command mapping lengths and logical relocation bases. A nonzero completion status includes the queue, segment, token, kernel hash, launch, mappings and relative pointer offsets. | Capture individual buffer extents and completion history across failure modes. Check indexed accesses against each logical range, including partial workgroups. Validate the new diagnostics on qualified hardware. |
| G05 | **Partial.** The [transport](../crates/agx-iogpu/src/transport.rs) checks the first dispatch before timing, restores inputs and compares the full arena and trailing guards after every replay. Mock tests inject early and late failures. | Add independent per-buffer guards and test on qualified hardware. Confirm that readback and input reset stay outside both reported intervals and measure their effect on dispatch spacing. |

### Closed by offline checks

- **G02.** [Driver profiles](../crates/agx-iogpu/src/gate.rs) now qualify hardware models separately for compute. Mac13,2 and unknown models are refused across all direct workloads. Only MacBookPro18,3 qualifies on the current build. This contains the incident while G01 remains open.
- **G06.** The [extra-store regression](../crates/fabimacptx-cli/tests/cli_loop.rs) adds a write to input `a` in vector addition. A named check on `c` now rejects the change in eval, diff, batch, evolve and archive ingest. Other buffers and padding must remain unchanged. Without a named check, differential comparisons cover all declared buffers.
- **V01.** [Comparison tests](../crates/kir-eval/src/case.rs) cover integer mismatches at maximum tolerance, nonfinite floats, signed zero and explicit bitwise checks. A separate test checks direct agreement between reference and candidate when both meet the expected tolerance.
- **V03.** [Tier-1 simulation](../crates/agx-codegen/src/sim.rs) returns `UnsupportedSynchronization` before any writes if the program contains a threadgroup or memory barrier. Full synchronization semantics remain future work.

## P1 — Correctness, validation and reliability

| ID | Gap | Closure test |
|---|---|---|
| V02 | **Partial.** Raw G13 lowering now verifies structural KIR. Immutable native programs reuse their verification. Parameter validation covers complete array extents and rejects overlapping parameters. The CLI rejects ambiguous argument tags and incompatible buffer roles. | Prove buffer access ranges and pointer roles across public import paths. Keep unbounded imports off the native live path. |
| V04 | Semantic coverage needs independent checks beyond agreement between related implementations. | Compare original and optimized IR, Tier-1, decoded silicon and hardware on randomized valid cases. Cover nonfinite arithmetic, FMA contraction, cancellation, shifts, signed extension, address scaling and alignment. |
| V05 | [Native execution](../crates/kir-runtime/src/dispatch.rs) checks the transformed program against its own reference. Fusion and specialization need independent equivalence coverage. | Compare fused versus separate launches across mixed bindings, alias restrictions, repeated writes, guarded tails and several shapes. Require explicit permission for changed rounding. |
| V06 | Persistent [live sessions](../crates/agx-iogpu/src/session.rs) have mock tests. The Metal comparison used batch transport. | Exercise reuse, scalar and geometry changes, resizing, failures, explicit close and teardown on dedicated hardware after G01. Check resource stability and recovery counts. |
| V07 | **Partial.** [Offline search tests](../crates/kir-search/tests/search.rs) cover mixed and total measured failure, untested elites, separate Pareto units, rejected archive candidates and incomplete archive rounds. | Add failed timing baseline and out-of-order transport fixtures. Require held-out inputs before promoting a winner. Retain the existing archive integrity tests. |
| V08 | Two corpus tests require local inputs. New closures need repeatable CI evidence. | Run PTX and llama corpus jobs where fixtures exist. Add portable reduced fixtures for regressions, optimizer differentials, launch errors and cross-target artifacts. Record skipped coverage explicitly. |

## P1–P2 — Benchmark and performance work

| ID | Gap | Closure test |
|---|---|---|
| B01 | Only one paired residual round completed. No direct timings exist for HD luminance, momentum SGD or 3D distance. | After G01, collect complete counterbalanced pairs, retain failed runs separately and publish per-round distributions with machine and build identity. |
| B02 | Residual GPU p50 was 6.25 µs direct versus 6.50 µs Metal. Direct p90 was 47.08 µs versus 8.88 µs. | Reproduce or bound the tail across runs and sizes. Correlate queue, scheduling, completion and clock behavior with Instruments. Report confidence intervals before claiming a winner. |
| B03 | First-process, repeated-build and execution timings use different cache and timing boundaries. | Separate compilation, cache lookup, pipeline creation, packing, uploads, command encoding, submission, device time, readback and end-to-end application latency. Compare cold, warm and retained executables independently. |
| B04 | CLI buffer capacity divided by time is a proxy for bandwidth. The benchmark uses four pointwise kernels. | Count actual logical reads and writes. Measure working sets across cache levels, reuse, strides, alignment, register pressure and occupancy. Add reductions, scan, transpose, tiled matrix multiply and a complete application pipeline. |
| B05 | The [native runtime](../crates/kir-runtime/src/lib.rs) repacks host arenas, copies buffers and runs a CPU reference on each checked launch. Cache lookups compare complete programs. | Profile allocations and copies, reuse prepared layouts and scratch storage, measure cache hit and eviction costs, and retain correctness checks when changing execution policy. |
| B06 | Benchmark records lack individual samples and complete failure metadata. The summary cannot detect all truncated runs. | Store planned rounds, ordering, compiler versions, flags, hashes, sample counts, raw timings, verification scope, recovery deltas and failure stage. Reject missing rounds and mixed hardware profiles. |

## P2 — Compiler, runtime and API coverage

- [ ] **C01. Control flow.** Implement SSA edge copies, general branches, loops, comparisons beyond signed `ge`, and multidimensional native launches. Test joins, backedges, inactive lanes and nonmultiple dimensions.
- [ ] **C02. Memory.** Implement generic KIR shared, local and constant memory, static data on G13, dynamic shared storage and richer address calculations. Run [shared reverse](../examples/kir/shared_reverse.kir) through KIR across multiple SIMD groups.
- [ ] **C03. Synchronization.** Implement supported scopes, stronger ordering, volatile access, fences, atomics, counted barriers, shuffles, votes and reductions. Test partial masks and divergent lanes.
- [ ] **C04. Data types.** Expand the G13 32-bit subset with checked conversions, packed and vector operations, narrow loads and stores, FP16, BF16 and wider integer semantics. Declare unsupported or emulated operations per target.
- [ ] **C05. Optimization.** Add range and alias analysis, loop transformations, tiling, vectorization, register-pressure management and a high-pressure fallback. Integrate portable candidates into search and calibrate static estimates against measurements.
- [ ] **C06. Builder and runtime.** Extend the [pointwise builder](../crates/kir/src/builder.rs) with structured control flow, buffer views and explicit extents. Design asynchronous completion, batching, residency and ownership rules. Test invalid lifetimes and overlapping views.
- [ ] **C07. Bindings.** Extend [C and Python](../crates/kir-ffi) beyond same-thread float maps. Add typed arrays, multiple outputs, detailed errors, lifecycle tests and a versioning strategy. Defer a stable ABI until portability is demonstrated.
- [ ] **C08. Capabilities.** Expose native, emulated and rejected operations, subgroup width, numerical policy, memory limits, synchronization and matrix support. Distinguish successful emission, loading, simulation and physical execution.
- [ ] **C09. Apple coverage.** Qualify each OS, driver and GPU combination independently. Add G14, G15 and G16 only with matching conformance and reliability data.
- [ ] **C10. Frontends.** Track unsupported PTX forms and opaque operations against real corpora. Evaluate AIR import, resource binding and specialization, and an optional MLIR bridge separately from the standalone Rust build.

## Backend and release milestones

- [ ] **T01. AMD.** Link and execute the existing RDNA and CDNA objects. Compare wave32 and wave64 masked collectives with logical KIR warps. Evaluate a direct encoder after establishing an LLVM baseline.
- [ ] **T02. NVIDIA.** Emit PTX and execute original and regenerated programs on the same NVIDIA device with identical fixtures.
- [ ] **T03. SPIR-V.** Independently validate and execute OpenCL modules. Implement Vulkan compute separately with its own storage classes, resource bindings and structured control flow.
- [ ] **T04. Additional paths.** Evaluate native CPU SIMD, generated MSL, Intel Xe, WGSL, Adreno and Mali in [roadmap order](roadmap.md#planned-kir-backends). The current Metal benchmark uses hand-written MSL.
- [ ] **T05. Specification.** Keep KIR preliminary until at least one additional physical backend exercises its assumptions. Prefer two before freezing subgroup, argument, memory and numerical semantics. Publish a common conformance matrix.
- [x] **T06. Reproducibility.** A clean source export of `c937433` passed the locked offline workspace suite (105 passed, two external corpus tests ignored), HD layout test and C and Python binding checks. Repeat these checks at release time.

The previously fixed CR-01 through CR-08 cases remain regression requirements. G06 and V01 document different cases. No causal connection between those CLI findings and the GPU fault has been established.
