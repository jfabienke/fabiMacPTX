# fabiMacPTX roadmap

The goal is to compile the same verified KIR kernel for GPUs from different vendors. The [KIR v1 specification](kir-spec.md) remains preliminary until at least one backend beyond Apple G13 has tested its assumptions. Experience with both planned backends may be needed before freezing the format.

## Apple GPU milestones

The [current G13 implementation](../README.md#current-scope--roadmap) supports a subset of 32-bit compute kernels. The shared-memory reverse demonstration uses hand-assembled instructions.

- **Shared memory.** Lower `ptr.shared` loads, stores, and barriers from KIR. Use [shared reverse](../examples/kir/shared_reverse.kir) as the first end-to-end example, then test synchronization across multiple SIMD groups.
- **Control flow and grids.** Lower SSA block arguments to edge copies, support structured branches and counted loops, and extend dispatch to 2D and 3D grids. Use PTX-compiled tiled SGEMM to exercise these features together.
- **Instruction verification.** Independently verify the final silicon instruction stream. Keep this check separate from Tier-1 simulation and submission checks for resources, descriptors, command streams, and shader termination.
- **Hardware coverage.** Add G14, G15, and G16 targets and additional macOS build profiles. Record results separately for each tested configuration.

## Planned KIR backends

| Backend | First milestone | Portability question |
|---|---|---|
| Native AMD GPU (RDNA/CDNA) | Compile and run vector addition and SAXPY as AMD machine code. | How can 32-lane logical warps preserve masked collectives and barrier behavior on wave32 and wave64 hardware? |
| SPIR-V compute | Select a target environment, emit modules for the same kernels, and validate and execute them. | How should KIR control flow, address spaces, and memory scopes map to structured control flow and SPIR-V storage classes and scopes? |

## Before stabilizing KIR

1. Run shared [kernel and input fixtures](../examples/kir/) against the KIR CPU interpreter and each implemented backend. Record which results come from simulation and which come from hardware.
2. Extend coverage to partial workgroups, divergent lanes, synchronization, and floating-point edge cases. Declare numerical tolerances per case.
3. Document which operations each target implements directly, emulates, or rejects. Resolve assumptions about subgroup width, argument layout, and numeric behavior in the specification before freezing it.

## Exploratory frontends

An Apple AIR importer could test KIR's resource bindings and function specialization against Metal compute kernels. An optional MLIR bridge could translate a subset of the GPU dialect while preserving the standalone Rust build. Both are exploratory and have no scheduled release.
