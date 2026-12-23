# fabiMacPTX roadmap

The goal is to compile the same verified KIR kernel for GPUs from different vendors. The [KIR v1 specification](kir-spec.md) remains preliminary. Apple G13 and AMD MI350X now provide hardware evidence for different subsets of KIR. Shared conformance tests and experience with additional backends will guide stabilization.

See the [open issues and closure tests](open-issues.md) for current release risks, offline reproductions and validation criteria.

## KIR architecture and portability

The [architecture proposal](kir-architecture.md) starts with two experiments while `kir 1` remains preliminary.

1. [Per-entry requirements](kir-architecture.md#inspect-a-kernel) and [wave64 execution](kir-architecture.md#execute-on-wave64) are available offline in Rust and the CLI. The [W01–W04 and W09–W11 corpus results](../benchmarks/cuda/README.md#offline-wave64-comparison) and [W05–W08 AMD sum experiment](../benchmarks/amd/README.md) establish software results and linked objects. Run W07 on matching AMD devices before evaluating W08 timing. Follow with the two-warp fixture, partial waves, divergent synchronization and row reductions.
2. Prototype an ordered reduction in memory with a verified Core expansion. Compare it with the existing [PTX, AIR and Native KIR row plans](../benchmarks/cuda/row-plan.md). Measure compilation and execution separately before adding serialized syntax.

Use the [adoption criteria](kir-architecture.md#compatibility-and-adoption) to review each step alongside the backend milestones below.

## Native KIR API

The [experimental Native KIR API](native-kir.md) supports typed pointwise Rust kernels, reusable verified programs, CPU and G13 differential execution, compilation caching, compatible kernel fusion and initial C and Python bindings. The CLI and Rust applications share [offline evaluation and search](native-kir.md#evaluation-and-search-from-rust) through `kir-eval` and `kir-search`. The current search uses the G13 cost model.

1. Validate repeated native launches, allocation reuse and teardown on a dedicated G13 test Mac. Profile cold and warm execution with Instruments.
2. Extend the builder to richer control flow, synchronization and multidimensional grids as backend support grows. Compare fused and independent kernels for numerical equivalence, register pressure and memory traffic.
3. Exercise the same binding and capability model on additional devices. Extend language bindings beyond float maps and integrate portable transformations into kernel search before considering API stability.

## Compiler optimization

Follow the [independent backend optimization plan](kir-optimizer.md#delivery-order).
Use the [shared benchmarks and conformance suite](../benchmarks/shared/README.md)
and [optimization catalogue](../benchmarks/shared/catalogue.md) to compare
G13 and CDNA changes. Keep pass selection and rollback local. NVIDIA bring-up
can proceed without a shared optimizer. Revisit `kir-opt` only after
multiple consumers demonstrate a benefit.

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

## AMD GPU milestones

### Automatic optimization composition

[C0–C5](amd-auto-composition.md) are implemented offline. On gfx950,
46 of 653 profiles yielded alternatives and all 66 additional decoded
comparisons passed. The [qualification bundle](../benchmarks/amd/mi300x/results/gfx950-composition-2026-12-21/README.md)
covers vector addition and SAXPY. Confirm performance on MI350X before
promoting schedules. Qualify structured graph, reduction and matrix
profiles separately.

### Native KIR matrix multiplication on MI350X

**Major milestone achieved 20 December 2026.** The Rust backend compiled [structured KIR matrix plans](amd-backend.md#cooperative-matrix-api) directly to native CDNA4 instructions without LLVM code generation. HIP launched the resulting code objects on MI350X (`gfx950`). All **414 hardware trials** passed across four runs covering FP64, FP32, FP16 and BF16.

P3 added shared-memory tiles, workgroup barriers, matrix fused multiply-add (MFMA) instructions, software pipelining and automatic schedule selection. The selector exceeded the 90% rocBLAS throughput target at all three FP64 sizes in both validation runs.

| Square DGEMM | P3 TFLOP/s | Speedup over P2 | P3 / rocBLAS | Repeat P3 / rocBLAS |
|---|---:|---:|---:|---:|
| 512² | 14.34 | 3.80× | 1.282× | 1.149× |
| 1024² | 37.53 | 5.72× | 1.271× | 1.267× |
| 2048² | 58.55 | 2.96× | 1.012× | 0.995× |

The [validation run](../benchmarks/amd/mi300x/results/mi350x-p3-2026-12-20/holdout.json) and [repeat](../benchmarks/amd/mi300x/results/mi350x-p3-2026-12-20/panels.json) put 2048² at parity. Ratios compare resident kernels within each run. Packing, transfers and compilation are excluded. The [benchmark report](../benchmarks/amd/mi300x/results/mi350x-p3-2026-12-20/README.md) records each optimization and reproduction steps.

The tests used packed square matrices with exactly representable sums. General rectangular GEMM, floating-point conformance and lower-precision rocBLAS comparisons remain open.

### CUDA Tensor Core lowering

[Cooperative KIR](amd-backend.md#cuda-tensor-core-tiles) now maps one warp of FP16 or BF16 PTX `mma` or `wmma` to a native AMD MFMA with FP32 accumulation. All 24 single-tile cases passed decoded simulation on the two CDNA targets combined. Next, qualify these tiles on MI350X, then extend admission to shared-memory panels and multi-warp CUDA GEMMs.

## Planned KIR backends

Prioritize **AMD for architectural diversity, NVIDIA PTX for differential testing, and Vulkan SPIR-V for reach**. Priority describes strategic value. Implementation order also accounts for the experimental Clang adapter, which already emits AMD relocatable objects and OpenCL SPIR-V for pointwise builder kernels.

| Rank | Target | Priority | First useful result |
|---|---|---|---|
| 1 | AMD RDNA and CDNA | P0 | Follow the [native AMD backend design](amd-backend.md). Verify logical 32-lane and native 64-lane sums on `gfx942`, then qualify both physical widths on `gfx1201`. |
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

1. Extend [native AMD hardware qualification](amd-backend.md) from MI350X to MI300X, then qualify both wave sizes on RX 9070 XT. Keep Clang and LLVM as independent controls.
2. Complete OpenCL SPIR-V validation and execution. Add PTX emission and CUDA driver execution.
3. Implement a distinct Vulkan compute mapping, followed by ARM64 NEON and optional MSL emission.

For each operation, report native support, emulation or rejection. Describe execution width, numeric formats and rounding, memory spaces, synchronization, collectives, matrix operations and resource limits. Keep object emission, successful loading and verified execution as separate milestones.

## Before stabilizing KIR

The minimum remains one additional working GPU backend beyond Apple. The preferred validation set includes Apple AGX, AMD RDNA/CDNA, NVIDIA PTX and a working SPIR-V execution path. Exercise vector arithmetic, reductions, scans, shared-memory transpose, tiled matrix multiplication, divergence, atomics, warp collectives and floating-point boundaries.

1. Run shared [kernel and input fixtures](../examples/kir/) against the KIR CPU interpreter and each implemented backend. Record which results come from simulation and which come from hardware.
2. Extend coverage to partial workgroups, divergent lanes, synchronization, and floating-point edge cases. Declare numerical tolerances per case.
3. Document which operations each target implements directly, emulates, or rejects. Resolve assumptions about subgroup width, argument layout, and numeric behavior in the specification before freezing it.

## Additional frontends

The [Apple AIR importer](air.md) lowers six Metal scaling kernels through verified KIR to G13. All 23 cases passed [hardware checks on the M1 Ultra](../benchmarks/cuda/air-metal.md) with both Metal and Direct IOGPU. The [optimized O3 build](../benchmarks/cuda/air-parity.md) subsequently led both Apple paths on all 23 median GPU times and retained the fresh compilation advantage.

The [Metal driver discovery study](metal-driver-discovery.md) found no supported system-wide publication path for a third-party Metal accelerator. Keep AIR integration explicit. The [compute client inventory](metal-driver-discovery.md#how-much-metal-do-our-clients-use) identifies 25 protocol calls across the two benchmark clients.

The [Objective-C adapter](metal-compute-adapter.md) runs both clients offline. On Mac13,2, all 23 reviewed scaling cases passed Direct IOGPU through source, linked libraries and textual AIR. [Mapped buffers and grouped dispatch](../benchmarks/metal/adapter-mapped.md) support scoped reads, in-place restoration of repeated input words and one worker request for up to 128 individually verified launches. [Separate output storage](../benchmarks/metal/adapter-large.md) now supports compiler-checked X/Y reads and Z writes on these exact launches. [Two-queue replay](../benchmarks/metal/adapter-pipeline.md) overlaps restoration, submission and verification. It batches requests to each worker. [Native batches](../benchmarks/metal/adapter-native.md) now execute 2–8 repetitions of a pinned split launch with one submission, separately guarded outputs and full verification. Next, profile the remaining large FMA and reduction gaps against the shared-input Metal control. Preserve the existing gates and measure cold setup, warm throughput and GPU intervals separately.

1. Expand the corpus across compiler versions. Track rejected operations, argument layouts and floating-point edge cases by entry.
2. Add function constants, vector types and richer resource bindings with explicit validation of each ABI.
3. Specialize fixed reduction shuffles and simplify loop branches. Replay each changed binary before comparing GPU time and compilation latency on the same fixtures.

An optional MLIR bridge for a subset of the GPU dialect remains exploratory.
