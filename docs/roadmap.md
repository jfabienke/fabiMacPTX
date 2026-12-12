# fabiMacPTX roadmap

The goal is to compile the same verified KIR kernel for GPUs from different vendors. The [KIR v1 specification](kir-spec.md) remains preliminary until at least one backend beyond Apple G13 has tested its assumptions. Experience with both planned backends may be needed before freezing the format.

See the [open issues and closure tests](open-issues.md) for current release risks, offline reproductions and validation criteria.

## Native KIR API

The [experimental Native KIR API](native-kir.md) supports typed pointwise Rust kernels, reusable verified programs, CPU and G13 differential execution, compilation caching, compatible kernel fusion and initial C and Python bindings. The CLI and Rust applications share [offline evaluation and search](native-kir.md#evaluation-and-search-from-rust) through `kir-eval` and `kir-search`. The current search uses the G13 cost model.

1. Validate repeated native launches, allocation reuse and teardown on a dedicated G13 test Mac. Profile cold and warm execution with Instruments.
2. Extend the builder to richer control flow, synchronization and multidimensional grids as backend support grows. Compare fused and independent kernels for numerical equivalence, register pressure and memory traffic.
3. Exercise the same binding and capability model on additional devices. Extend language bindings beyond float maps and integrate portable transformations into kernel search before considering API stability.

## Apple GPU milestones

The [current G13 implementation](../README.md#current-scope--roadmap) supports a subset of 32-bit compute kernels. The shared-memory reverse demonstration uses hand-assembled instructions.

- **M1 Ultra reliability.** Direct compute is suspended on Mac13,2 across the transport. Investigate the [HD luminance GPU write fault](../benchmarks/metal/README.md#direct-execution-incident) offline before resuming the Mac13,2 direct benchmark. Capture the effective allocation ranges and decoded store addressing, then verify guard and recovery behavior on dedicated hardware.
- **Shared memory.** Lower `ptr.shared` loads, stores, and barriers from KIR. Use [shared reverse](../examples/kir/shared_reverse.kir) as the first end-to-end example, then test synchronization across multiple SIMD groups.
- **Control flow and grids.** Lower SSA block arguments to edge copies, support structured branches and counted loops, and extend dispatch to 2D and 3D grids. Use PTX-compiled tiled SGEMM to exercise these features together.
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

## Exploratory frontends

An Apple AIR importer could test KIR's resource bindings and function specialization against Metal compute kernels. An optional MLIR bridge could translate a subset of the GPU dialect while preserving the standalone Rust build. Both are exploratory and have no scheduled release.
