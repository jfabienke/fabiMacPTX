# fabiMacPTX roadmap

The goal is to compile the same verified KIR kernel for GPUs from different vendors. The [KIR v1 specification](kir-spec.md) remains preliminary until at least one backend beyond Apple G13 has tested its assumptions. Experience with both planned backends may be needed before freezing the format.

See the [open issues and closure tests](open-issues.md) for current release risks, offline reproductions and validation criteria.

## Native KIR API

The [experimental Native KIR API](native-kir.md) supports typed pointwise Rust kernels, reusable verified programs, CPU and G13 differential execution, compilation caching, compatible kernel fusion and initial C and Python bindings. The CLI and Rust applications share [offline evaluation and search](native-kir.md#evaluation-and-search-from-rust) through `kir-eval` and `kir-search`. The current search uses the G13 cost model.

1. Validate repeated native launches, allocation reuse and teardown on a dedicated G13 test Mac. Profile cold and warm execution with Instruments.
2. Extend the builder to richer control flow, synchronization and multidimensional grids as backend support grows. Compare fused and independent kernels for numerical equivalence, register pressure and memory traffic.
3. Exercise the same binding and capability model on additional devices. Extend language bindings beyond float maps and integrate portable transformations into kernel search before considering API stability.

## Compiler optimization

The [three G13 optimization tiers](optimization-tiers.md) are available through Rust and the CLI. [Offline benchmarks](../benchmarks/optimization/README.md) compare O1, O2 and the first O3 implementation. Measure compilation latency and GPU execution independently. Keep empirical autotuning in `kir-search`.

The [O3 development stages](optimization-tiers.md#o3-development-stages) use Mesa Asahi, LLVM, MLIR and Triton as references.

1. **O3.1 — Instruction optimization.** The initial implementation compares schedules and accounts for two encoded wait groups. Confirm group capacity and calibrate the cost model on qualified hardware.
2. **O3.2 — Memory optimization.** G13 reuses matching loads and forwards stores within a block. Extend the analysis to ranges and test vectorization and coalescing.
3. **O3.3 — Algorithmic optimization.** Explicit one-pass pointwise fusion is available. Extend it to tiles after adding general loops, grid support and pipelined loads.

## Apple GPU milestones

### Full compiler coverage of the pinned CUDA Samples corpus

**Major milestone achieved 13 December 2026.** G13 O2 compilation rose from [28/634 entries (4.42%) to 634/634 (100%)](../benchmarks/cuda/results/coverage.json) across [136 pinned PTX modules](../benchmarks/cuda/samples.txt). Every entry lowered to verified KIR without opaque operations, emitted Tier-1 and native G13 code, and passed offline Direct IOGPU preflight.

[M21](../benchmarks/cuda/README.md#mitigation-results) closed the last four compilation gaps with device allocation and virtual dispatch. M22 added a single-workgroup grid synchronization binding. By M22, all 12 entries blocked at M17 had passed at least one differential simulation.

| Validation at M22 | Entries | Coverage |
| --- | ---: | ---: |
| G13 compilation and offline preflight | 634/634 | 100% |
| KIR interpreter and Tier-1 simulator agreement across 221 cases | 204/634 | 32.18% |
| Gated M1 Ultra execution | 5/634 | 0.79% |

The [per-step measurements](../benchmarks/cuda/results/mitigations.json) count each file and entry pair once. The result applies to this corpus. Hardware correctness and performance require separate measurements.

### Next Apple GPU priorities

Follow the [G13 execution plan](execution-plan.md) for the M23–M26 correctness checkpoints, CUDA Driver API subset and performance experiments. H95 reached 634/634 simulated entries (100%) across 119 sample directories. The [M25a reference suite](../benchmarks/cuda/README.md#cross-checking-original-ptx) checks four controls and 100 reduction probes across O1–O3 offline. The [OrbStack bridge](../benchmarks/cuda/README.md#native-g13-via-the-orbstack-shim) passed 13/13 cases on each of Metal, G13 simulation and native Direct IOGPU. The [H14–H95 hardware checks](../benchmarks/cuda/README.md#guarded-hardware-qualification) raised cumulative hardware coverage from 360/634 to 634/634 (100%) across the pinned corpus. The last nine [GEMMs](../benchmarks/cuda/README.md#h95-tensor-core-tiles) cover CTA zero and the entire reduction dimension. The simulation and hardware totals include ten return-only entries and 100 entries with explicit zero-fill for absent downward shuffle sources. NVIDIA execution remains pending.

- **Execution coverage.** Add fixtures for the [34 entries without passing simulation checks](../benchmarks/cuda/README.md#execution-gaps), prioritizing random number generation, numerical kernels and synchronization. Qualify multi-workgroup synchronization and persistent device storage separately. Record the percentage-point change after each step.
- **M1 Ultra reliability.** [Corrected compute state and verified six direct rounds](../benchmarks/metal/g13-recovery.md) on Mac13,2. Validate persistent sessions, extended concurrent workloads and the new layout on M1 Pro.
- **Shared memory.** Specialize the conservative shared allocation to the launch size. Verify [KIR shared reverse](../examples/kir/shared_reverse.kir), histograms and multi-warp reductions on hardware.
- **Control flow and grids.** Optimize masked SSA edge copies and loops, verify reconvergence on hardware and extend native dispatch to 2D and 3D grids. Use PTX-compiled tiled SGEMM to exercise these features together.
- **Instruction verification.** Independently verify the final silicon instruction stream. Keep this check separate from Tier-1 simulation and submission checks for resources, descriptors, command streams, and shader termination.
- **Hardware coverage.** Add G14, G15, and G16 targets and additional macOS build profiles. Record results separately for each tested configuration.

## Planned KIR backends

Prioritize **AMD for architectural diversity, NVIDIA PTX for differential testing, and Vulkan SPIR-V for reach**. Priority describes strategic value. Implementation order also accounts for the experimental Clang adapter, which already emits AMD relocatable objects and OpenCL SPIR-V for pointwise builder kernels.

| Rank | Target | Priority | First useful result |
|---|---|---|---|
| 1 | AMD RDNA and CDNA | P0 | Link and run vector add and SAXPY on `gfx1100`, then test masked collectives on `gfx90a`. Compare wave32 and wave64 against KIR's logical 32-lane warps. |
| 2 | NVIDIA PTX output | P0 | Run original PTX and regenerated PTX on the same NVIDIA device and compare both with KIR reference results. Track frontend and emitter failures separately. |
| 3 | Vulkan SPIR-V | P0 | Lower structured control flow, explicit resource bindings and memory scopes for Vulkan compute. Validate modules against the selected environment. |
| 4 | Native CPU SIMD | P1 | Start with ARM64 NEON for offline search and fallback. Keep the interpreter independent as the numerical reference. Evaluate SVE and x86 SIMD later. |
| 5 | Metal Shading Language | P1 | Maintain hand-written Metal comparisons on the same Apple device, then generate MSL as an optional second path. Keep Metal out of the native AGX runtime. |
| 6 | OpenCL SPIR-V | P1 | Validate and run the existing Clang-generated OpenCL modules. Keep their ABI separate from Vulkan. |
| 7 | Intel Xe | P2 | Establish subgroup and memory behavior through a portable runtime before investing in direct instruction generation. |
| 8 | WebGPU WGSL | P2 | Test a portable browser compute subset with explicit resource limits. |
| 9 | Qualcomm Adreno | P3 | Measure representative mobile workloads through Vulkan before considering a dedicated backend. |
| 10 | Arm Mali | P3 | Check mobile memory and workgroup constraints with the same Vulkan fixtures. |

### Implementation sequence

1. Complete OpenCL SPIR-V validation and execution. Bring up RDNA through LLVM and ROCm/HSA.
2. Add PTX emission and CUDA driver execution, then run CDNA wave64 conformance tests.
3. Implement a distinct Vulkan compute mapping, followed by ARM64 NEON and optional MSL emission.
4. Evaluate a direct AMD encoder against LLVM once the runtime and correctness baseline are established. Measure code quality, compilation time and maintenance cost.

For each operation, report native support, emulation or rejection. Describe execution width, numeric formats and rounding, memory spaces, synchronization, collectives, matrix operations and resource limits. Keep object emission, successful loading and verified execution as separate milestones.

## Before stabilizing KIR

The minimum remains one additional working GPU backend beyond Apple. The preferred validation set includes Apple AGX, AMD RDNA/CDNA, NVIDIA PTX and a working SPIR-V execution path. Exercise vector arithmetic, reductions, scans, shared-memory transpose, tiled matrix multiplication, divergence, atomics, warp collectives and floating-point boundaries.

1. Run shared [kernel and input fixtures](../examples/kir/) against the KIR CPU interpreter and each implemented backend. Record which results come from simulation and which come from hardware.
2. Extend coverage to partial workgroups, divergent lanes, synchronization, and floating-point edge cases. Declare numerical tolerances per case.
3. Document which operations each target implements directly, emulates, or rejects. Resolve assumptions about subgroup width, argument layout, and numeric behavior in the specification before freezing it.

## Additional frontends

The [Apple AIR importer](air.md) lowers six Metal scaling kernels through verified KIR to G13. All 23 cases passed [hardware checks on the M1 Ultra](../benchmarks/cuda/air-metal.md) with both Metal and Direct IOGPU. The [optimized O3 build](../benchmarks/cuda/air-parity.md) subsequently led both Apple paths on all 23 median GPU times and retained the fresh compilation advantage.

The [Metal driver discovery study](metal-driver-discovery.md) found no supported system-wide publication path for a third-party Metal accelerator. Keep AIR integration explicit. The [compute client inventory](metal-driver-discovery.md#how-much-metal-do-our-clients-use) identifies 25 protocol calls across the two benchmark clients.

The [Objective-C adapter](metal-compute-adapter.md) runs both clients offline. On Mac13,2, all 23 reviewed scaling cases passed Direct IOGPU through source, linked libraries and textual AIR. Next, measure cold import, first dispatch and steady-state latency separately. Expand independent buffer bindings and persistent command submission under differential tests before widening hardware eligibility.

1. Expand the corpus across compiler versions. Track rejected operations, argument layouts and floating-point edge cases by entry.
2. Add function constants, vector types and richer resource bindings with explicit validation of each ABI.
3. Specialize fixed reduction shuffles and simplify loop branches. Replay each changed binary before comparing GPU time and compilation latency on the same fixtures.

An optional MLIR bridge for a subset of the GPU dialect remains exploratory.
