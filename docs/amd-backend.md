# Native AMD backend for KIR

**Status — proposed design.** Build a Rust compiler from verified KIR to an
AMD HSA code object (HSACO). Use HIP to load and launch it. Generate instruction
tables for CDNA3 and RDNA4 together, bring up the MI300X first, then qualify
the RX 9070 XT independently. The native compiler must work offline without
Clang, LLVM, LLD, ROCm, Python or a GPU installed.

The first hardware milestone is a wrapping integer sum on one MI300X.
It must compute two independent logical 32-lane sums or one native 64-lane
sum per wave, according to the program. This tests the portability question
behind the [KIR architecture proposal](kir-architecture.md) with a small,
independently checkable workload.

**Reading guide** · [Components](#components-and-ownership) ·
[ISA generation](#instruction-database-and-codec) ·
[Lowering](#lowering-and-correctness) ·
[HSACO and HIP](#executable-format-and-dispatch) ·
[Benchmarks](#validation-and-performance) ·
[AMD01–AMD10](#implementation-sequence) ·
[Open-source reuse](#open-source-reuse-and-outstanding-decisions)

## Starting point and scope

The existing [CrossCompiler](../crates/kir-runtime/src/cross.rs) emits
OpenCL C and invokes Clang. The [sum experiment](../benchmarks/amd/README.md)
links six objects with LLD for `gfx1100` and `gfx90a`. Its HIP runner checks
one fixed launch. Those offline results establish a reference for the new
backend. Neither target binary can be reused on the proposed devices.

| Device | Target | Physical lanes | First responsibility |
|---|---|---|---|
| Instinct MI300X | `gfx942`, CDNA3 | 64 | Native execution and independent logical halves |
| Radeon RX 9070 XT | `gfx1201`, RDNA4 | 32, then explicit 64 | Recompile the same plans and compare physical widths |
| RX 7900 series and MI210/MI250 | `gfx1100` and `gfx90a` | Existing experiment uses 32 and 64 respectively | Preserve W05–W08 as separate Clang baselines |

Use the [AMD device table](https://rocm.docs.amd.com/en/docs-10.2.0/reference/gpu-specs.html)
for hardware capabilities. A supported wave size still needs a working
descriptor, runtime and hardware test. Never substitute a nearby ISA.

Keep `kir 1`, PTX and AIR semantics unchanged. Start with the Native KIR
builder subset and the typed sum plan. Defer arbitrary imported control
flow, device libraries, matrix instructions, direct kernel-driver access,
multi-GPU work and automatic fallback. A successful sum provides no CUDA
Samples coverage by itself.

## Components and ownership

```text
development only
  pinned AMD XML -> tools/amd-isa-gen -> checked-in Rust tables

offline
  VerifiedKernel or SubgroupSum
    -> requirements and launch contract
    -> AMD machine IR -> allocation -> waits and hazard checks
    -> amd-isa -> instruction bytes
    -> HSACO writer -> independent object verifier -> AmdArtifact

optional Linux execution
  AmdArtifact + device + bindings -> HIP module -> dispatch -> checked result
```

| Proposed location | Owns | Dependency boundary |
|---|---|---|
| `tools/amd-isa-gen/` | Explicit regeneration, input manifest, schema checks and change report | Development tool outside the Rust build |
| `crates/amd-isa/` | Target IDs, typed operands, encoding, decoding and disassembly | Safe Rust, no KIR or runtime dependency |
| `crates/amd-codegen/` | Legalization, machine IR, scheduling, register allocation, verification and HSACO | Depends on `kir` and `amd-isa` |
| `crates/amd-runtime/` | Optional Linux HIP bindings, device discovery, module and allocation lifetimes | Consumes validated codegen artifacts. No dependency back to `kir-runtime` |
| `crates/kir-runtime/` | Backend adapter, shared options, profile reporting and errors | Offline compiler plus optional `live-hip` integration |
| `benchmarks/amd/` | Independent host answers, Clang controls, HIP reference kernels and reports | External tools permitted only in explicit tests |

Preserve the workspace's zero external Rust dependencies. Keep all HIP
FFI in the runtime crate with documented safety invariants. A normal macOS
or Linux workspace build must neither probe a device nor link HIP.

### Public boundary

Add a local `AmdCompiler` adapter in `kir-runtime` implementing the existing
[`Backend` trait](../crates/kir-runtime/src/lib.rs) with
`Artifact = AmdArtifact`. Keep `CrossCompiler` selectable for comparison.
Provide an explicit `compile_sum(plan, strategy, options)` alongside
`compile(&VerifiedKernel, options)`, following the current experiment.
Do not infer a structured sum by matching kernel names or arbitrary barriers.

| Proposed type | Required contents |
|---|---|
| `AmdTarget` | Processor, physical wave width, ABI version and applicable target features such as XNACK and SRAM ECC |
| `LaunchContract` | Entry, workgroup shape, grid bounds, binding layout, alignment, access ranges and permitted overlap |
| `AmdArtifact` | Immutable verified HSACO bytes, target, launch contract and compile report. Construction is private to the verifier |
| `CompileReport` | Logical width policy, lowering decisions, schedule, code bytes, SGPR/VGPR use, LDS, scratch, waits, spills and phase timings |
| `LoadedKernel` | Context-owned module, function handle and retained artifact. Valid only on the creating device and context |

Report `hardware: false` for the offline adapter. Preserve
`Capabilities.logical_warp_size = 32`. Put physical width on the AMD
target. Add live integration only after the standalone runner passes.
The existing G13-specific `Executable::binary()` continues to expose G13
artifacts only. Expose AMD artifacts through a typed accessor.

## Instruction database and codec

Use [AMD's machine-readable ISA](https://gpuopen.com/machine-readable-isa/)
as the structural input. The following counts and SHA-256 digests were
measured on the uncompressed XML bytes from the
[AMD archive](https://gpuopen.com/download/machine-readable-isa/latest/).
Both documents declare MIT, release 2026-02-20, schema 1.1.1.

| XML file | Instruction names | Encoding definitions | Instruction encoding records |
|---|---:|---:|---:|
| `amdgpu_isa_cdna3.xml` | 1,150 | 32 | 2,465 |
| `amdgpu_isa_rdna4.xml` | 1,264 | 46 | 5,031 |

```text
af24feb95c9230a87f694c814b0035e7448a57f8503b059f0282dba1e5f20d9c  amdgpu_isa_cdna3.xml
f8a290c8471e26a1071b08b61a33e4d9efa46ec6cedcdb8e5ba57d7969b60692  amdgpu_isa_rdna4.xml
```

The [AMD reference collection](../refs/amd/README.md) contains the original
archive, notices and [checksum manifest](../refs/amd/manifest.json). Read
the pinned inputs from `refs/amd/isa/` and verify hashes before parsing.
An upgrade must review changes in both XML and generated output. No network
access or XML parsing during Cargo builds.

1. Parse both inputs with a development-only Python standard library tool.
   Resolve encoding, operand and format references. Fail on unknown schema,
   missing fields, inconsistent bit ranges or ambiguous forms.
2. Normalize each form by architecture, encoding, opcode, operand layout,
   modifiers and selector conditions. A mnemonic or opcode alone is
   insufficient. Preserve aliases and choose a deterministic display form.
3. Generate sorted Rust tables of fixed bits, masks, field slices, operand
   classes, lengths and decode candidates. Keep the permitted emitter subset
   explicit. Record unsupported forms and reasons, including literal extensions.
4. Handwrite legality checks for cross-field restrictions, register tuples,
   implicit operands, special registers, extra words and target hazards using
   the [MI300 ISA](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf)
   and [RDNA4 ISA](https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf).
   Reject invalid operands before emitting bytes. Never mask away overflow.
5. Decode bounded little-endian slices with checked lengths. Return the
   consumed byte count or an error with target and byte offset. Never skip
   unrecognized words in verification.

**Coverage accounting.** Report imported records, supported encoder forms,
independently checked forms and forms reachable from KIR separately. The
XML totals above measure input size only.

### Independent encoding checks

These are local LLVM MC 23.1.5 samples, in memory byte order. They are
initial test vectors for the future Rust encoder.

| Assembly | `gfx942` | `gfx1201` |
|---|---|---|
| `v_add_f32_e32 v0, v1, v2` | `01 05 00 02` | `01 05 00 06` |
| `ds_bpermute_b32 v0, v1, v2` | `00 00 7e d8 01 02 00 00` | `00 00 cc da 01 02 00 00` |
| `s_endpgm` | `00 00 81 bf` | `00 00 b0 bf` |

Reproduce the sample with an AMD-enabled LLVM installation.

```sh
for cpu in gfx942 gfx1201; do
  printf '%s\n' 'v_add_f32_e32 v0, v1, v2' 'ds_bpermute_b32 v0, v1, v2' 's_endpgm' |
    llvm-mc -triple=amdgcn-amd-amdhsa -mcpu="$cpu" -show-encoding
done
```

Test every admitted form against pinned external assembly bytes, including
register boundaries and immediates. Compare canonical decoded operands
where aliases exist. Round trips alone can hide a shared table error.
Keep negative fixtures for truncated words, conflicting literal operands,
reserved values and illegal target combinations.

## Lowering and correctness

### Admission before code generation

Use the [per-entry requirements](kir-architecture.md#inspect-a-kernel)
and [capability reporting](../crates/kir-runtime/src/capability.rs) to
classify every requested operation as native, emulated or unsupported.
Add hardware profiles distinct from `wave64-model` and `wave64-sim`.
Admission must also check operands, launch geometry and memory effects.
Repeat resource checks after allocation and binding checks on every launch.

| Feature | Initial contract | Subsequent extension |
|---|---|---|
| Geometry | 1D, 128 threads per group, positive group count, complete waves, no dynamic LDS | Other complete waves, then guarded tails on pointwise kernels |
| Inputs | Typed sum or builder-proven one-element-per-lane map, no raw imports | Verified Core entries after equivalent access proofs |
| Integers | 32-bit wrapping add, constants, index operations and bitwise operations required by the sum | Signed comparisons, conversions and richer ALU |
| Memory | Aligned global 32-bit loads/stores through 64-bit pointers, relaxed access, distinct bindings | Proven overlap, shared storage, atomics and scoped ordering |
| Control flow | Straight line, single exit, full participation | Guarded maps, structured divergence and loops |
| Collectives | Explicit full-wave `SubgroupSum` only | Ballot, broadcast, masked shuffle, partial participation |
| Floating point | Reject until an explicit numeric profile passes boundary tests | FP32 add, multiply and explicit FMA for SAXPY |

Fail closed on unknown operations, volatile accesses, unsupported order
or scope, opaque calls, barriers, nonzero module storage and missing
resource bounds. The specialized sum consumes a typed plan. Its ordinary
KIR expansion uses shared memory and a barrier for the 64-lane reference,
which does not imply support for arbitrary such instructions.

Compute `i = group_x * block_x + tid_x`. Prove the largest index fits
the builder's signed index range. Check `4 * i`, the final byte, buffer
extent and base addition in wide arithmetic. Select an addressing mode
only when its offset range and signedness suffice. Otherwise materialize
a full-width address or reject. Reject overlapping input/output ranges
for the sum. A pointwise in-place update must read and write the same
element through one declared `InOut` binding.

### Machine IR and passes

1. **Legalize.** Preserve source entry, block, instruction and value IDs
   for diagnostics. Keep memory width, ordering, alignment, address space,
   arithmetic flags and participation on operations until selection.
2. **Prove uniformity.** Seed constants, kernel arguments and workgroup IDs
   as wave-uniform. Treat lane IDs and ordinary buffer loads as varying.
   Propagate uniformity through pure operations when all operands and
   control dependencies permit it. Two different logical half sums are
   varying even if each is constant across 32 lanes.
3. **Select instructions.** Use virtual scalar registers (SGPRs) for
   uniform values where legal and vector registers (VGPRs) for varying
   values. Represent register pairs, fixed ABI inputs, implicit EXEC,
   VCC and SCC uses and definitions explicitly. Record read and write
   effects and asynchronous completion classes on each instruction.
4. **Schedule and allocate.** Begin in program order. Reserve ABI live-ins
   until last use, allocate separate scalar and vector intervals with
   tuple alignment, then check every physical use against its definition.
   Reject exhaustion with peak demand and limit. Disable spilling until
   scratch addressing, metadata and runtime allocation are tested together.
5. **Resolve hazards.** Start with conservative waits before dependent uses,
   register reuse and required completion boundaries. Track outstanding
   loads, stores, scalar memory and lane exchanges using per-ISA rules.
   Model issue hazards separately from completion counters. CDNA3 and RDNA4
   require separate wait instruction selection. A wait alone cannot supply
   arbitrary KIR memory ordering or inter-thread synchronization.
6. **Verify and encode.** Replay physical dependencies independently after
   scheduling, check special register state and terminal control flow,
   then encode. Decode the final bytes and check instruction boundaries,
   register high-water marks, permitted effects and termination against
   the launch contract. Reject mismatches before producing an artifact.

### Worked example — two logical warps on one physical wave

Use [`SubgroupSum::plan`](../crates/kir/src/builder/subgroup.rs) with
`Logical32` or `Native`. Obtain the reference from `plan.expand()`.
The original KIR warp width always remains 32. A width-neutral map needs
no partitioning.

| Physical | Requested | Input lanes contributing to each result |
|---:|---|---|
| 32 | Either | All 32 lanes in this wave |
| 64 | Logical32 | Lanes 0–31 for the lower half, 32–63 for the upper half |
| 64 | Native | All 64 lanes in this wave |

Keep two schedules. The baseline uses uniform lane reads to accumulate
each half independently, then selects the correct result. The butterfly
uses five rounds. Each round reads all peers from the previous round.

```text
lane = tid_x % physical_width
half_base = lane & ~31
v = input[i]
for distance in [1, 2, 4, 8, 16]
    peer = half_base + ((lane & 31) XOR distance)
    v = wrapping_add_u32(v, exchange_within_half(v, peer))
if requested_width == 64
    v = wrapping_add_u32(read_lane(v, 0), read_lane(v, 32))
output[i] = v
```

Translate the abstract peer into the ISA's lane index or byte address.
Verify that each exchange stays in its half and the final two uniform
reads can address both halves. Reject a schedule if the target cannot
implement either rule. Do not assume cross-half permutation behavior is
identical across architectures.

With input equal to lane ID, logical results must be 496 and 1,520,
while the native 64-lane result must be 2,016. Also test impulses on
lanes 0, 31, 32 and 63, overflow at `u32::MAX`, distinct workgroups and
seeded random data. Reject partial waves and divergent participants
before execution. Compare schedules only at equal logical width.

### Floating-point policy

Use the [KIR numeric contract](kir-spec.md#6-execution--numeric-semantics)
as the reference. Pin rounding, denormal handling, NaN and signed-zero
rules in each target profile and mirror required modes in the descriptor.
Validate subnormals, cancellation, infinities, NaNs, signed zero, ties
and explicit FMA against independent expected bits. Preserve separate
multiply and add unless contraction is authorized. Optimization effort
does not choose arithmetic semantics. Reject unrepresentable modes
instead of substituting Apple's G13 behavior.

## Executable format and dispatch

### One self-contained kernel

Implement a narrow writer for the [AMDGPU ELF and HSA ABI](https://llvm.org/docs/AMDGPUUsage.html).
Start with code object V5 and metadata 1.2, subject to loader qualification
on each ROCm release. Local Clang 23.1.5 probes with
`-mcode-object-version=5` emitted this metadata for both targets. A
relocatable probe alone cannot establish that the final shared object loads.

| Part | Writer and verifier invariant |
|---|---|
| Header | Little-endian ELF64, `EM_AMDGPU`, AMDHSA OS ABI, V5 ABI byte 3, `ET_DYN`, exact processor and compatible feature flags |
| Layout | Consistent program and section headers, checked offsets and sizes, executable text, read-only descriptor, loadable notes and discoverable dynamic symbols |
| Entry | `kir_main` at 256-byte alignment, 64-byte `kir_main.kd` descriptor at 64-byte alignment, signed entry displacement relative to the descriptor |
| Descriptor | Match enabled ABI inputs, work-item IDs, wave size, FP mode, rounded register allocations, group and private segment sizes to emitted code |
| Metadata | AMDGPU MessagePack note with target, kernel and descriptor names, wave size, argument records, segment sizes, register use and required workgroup shape |
| Linkage | All offsets resolved locally. No external calls, undefined dependencies, unresolved relocations or device library imports |

Derive register assignments at entry from the descriptor's enabled inputs.
For the first sum enable the kernel argument pointer, workgroup X and
work-item X inputs required by the index calculation. Use a single ABI
layout plan for lowering, descriptor construction and packing. Compare
its serialized form with independently decoded metadata.

| Sum binding | Offset | Size | Contract |
|---|---:|---:|---|
| `x` | 0 | 8 | Device pointer to input `u32` elements |
| `y` | 8 | 8 | Device pointer to output `u32` elements |

The explicit segment is 16 bytes with alignment 8. Both arrays contain
`grid_x * 128` words. The first profile uses zero LDS and scratch.
Exclude hidden arguments and services that would require them. For later
maps, derive offsets from ordered `Binding` values including aligned
four-byte scalars. Validate padding and final extent.

Compare against Clang + LLD control objects by decoded ABI and behavior.
Section order, instruction choices and binary size can legitimately differ.
Mutate one header, symbol, note, entry offset, register count or argument
at a time and require a specific verifier failure. This verifier checks
compiler output and is not a sandbox for arbitrary third-party binaries.

### HIP lifecycle

Extend the [Python HIP runner](../benchmarks/amd/hip_sum.py) first to
isolate object-format failures. Then implement the Rust path with the
[HIP module API](https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___module.html).

1. Select the requested device, record its architecture and runtime
   versions, and validate target features, geometry and resource limits.
   Query the actual module's constraints after loading.
2. Load the verified image, resolve `kir_main`, allocate guarded device
   buffers and initialize every byte. Reject foreign-context handles,
   invalid ranges and unsupported aliases before enqueueing.
3. Pass stable addresses of device-pointer values in argument order.
   Launch on one stream. Keep argument storage valid for the launch and
   all device allocations and modules alive until completion.
4. Synchronize and check asynchronous errors. Compare all output words,
   preserved inputs, inactive bytes and 256-byte guards on both sides
   of every allocation. A mismatch invalidates all timing for that case.
5. Release events, allocations and modules on success and failure.
   Exercise partial initialization failures and repeated load/unload.
   Report cleanup errors without hiding the original failure.

Keep compile caching separate from device ownership. Key immutable objects
by verified program or typed plan, binding layout, specialized geometry,
target features, both widths, tier, numeric policy, schedule, ABI and
compiler/table revision. Keep loaded handles per context. Revalidate
dynamic sizes and pointers on every launch. Never reuse a module after
context teardown or a failed device session.

## Validation and performance

### Independent checks

Record the last successful stage and the first failure for each case.
Use stable stage names such as `requirements`, `lower`, `allocate`,
`hazards`, `encode`, `hsaco`, `load`, `launch`, `compare` and `time`.
Include target, entry, operation or byte offset, expected and observed
values and the reproducer. An unavailable device means hardware pending.
Keep rejected, failed, skipped and passed counts separate.

| Layer | Independent evidence |
|---|---|
| Semantics | Host wrapping sums, KIR interpreter and software wave64 execution of the expanded plan. Retain the G13 simulation check where applicable |
| Instruction selection | Trace lowering to KIR IDs and simulate the admitted machine subset using decoded bytes, explicit lane state and memory bounds |
| Encoding | LLVM MC fixtures and independent disassembly, plus malformed and boundary operands |
| Object | Independent ELF inspection and metadata comparison with a version-matched Clang + LLD control |
| Runtime | Matching Clang control, native HSACO and separately written HIP kernel on the same GPU, each checked against the host answer |
| Portability | Repeat the same logical-width fixtures on a second physical width. Record observations per processor, wave mode and ROCm version |

Model asynchronous results as unavailable until a sufficient wait in
offline tests. Delete a required wait deliberately and verify rejection.
The model checks dependencies, not cycle timing. If a hardware failure
occurs, reduce the input, retry the control and preserve the object,
disassembly and execution log before changing the compiler.

### Required runs

Keep the existing offline baseline runnable from the repository root with
AMD-enabled Clang and LLVM tools on the path.

```sh
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/amd/check_sum.py
cargo test --offline -p kir-eval --test wave64
```

These commands cover the existing experiment only. Add new native
fixtures alongside it. Build native and control artifacts in separate
directories. Never silently substitute the Clang path on native failure.

| Run | Cases | Required result |
|---|---|---|
| Offline build | Both target databases and admitted forms, with LLVM absent from the native path | Reproducible tables and objects, deterministic rejection tests |
| MI300X bring-up | Minimal exit, guarded copy, then two widths × two sum schedules | Correct device writes and four passing sum variants for every input pattern |
| Scale | Two groups, then increasing complete groups through cache-resident and streaming sizes | Same answers and intact guards before and after timing |
| RDNA4 | Two schedules at physical 32, then four variants at physical 64 | Correct results per supported mode. Explicitly record any loader rejection |
| Later workloads | Vector add, SAXPY, STREAM Triad, dot product, scan, transpose and tiled GEMM | Add each only when its required operations and independent references pass |

For a rented MI300X, prepare the build, controls and version manifest
before the session. Capture device identity, ROCm, kernel driver and
tool versions. Run correctness first and collect timings only for passing
cases. Save machine-readable reports and failing fixtures outside the
instance before releasing it. Profiling counters are optional and must be
marked unavailable if access is restricted.

### Optimization tiers and benchmark policy

Follow the [workspace tier semantics](optimization-tiers.md). Keep O0 as
the unoptimized control. O1 selects instructions in program order with
mandatory correctness passes. O2 adds proven uniformity optimizations,
copy elimination, local scheduling and redundant wait removal. O3 explores
a bounded set of schedule and register-pressure tradeoffs. Enable each
new pass only after differential tests. Recheck final resources and waits
for every candidate. Keep empirical tuning outside compilation.

Compare native KIR, the Clang adapter and hand-written HIP using the same
device, arithmetic policy, logical operation, block size, buffers and
input distribution. Record the optimization flags for each compiler.
Report compiler-only time from equivalent prepared inputs and end-to-end
source-to-loadable-object time separately. Identify process startup,
cache state and module load time. Include native table initialization
in cold results.

* **Small launch.** Preserve the 256-element fixture and the existing
  21 batches of 100 launches. Report median and p95 of batch means.
  Submission cost can dominate this measurement.
* **Throughput.** Add a size sweep with resident buffers and warmed
  modules. Time dispatch batches using HIP events, measure host wall
  time separately and rotate implementation order. Restore mutable inputs
  outside timing. Report effective bytes per second from declared algorithmic
  reads and writes, not inferred DRAM traffic.
* **Ratios.** For equal work, report baseline time divided by native time.
  Values above 1× favor native. Publish absolute times, sample counts,
  variance, code size, register counts and spills beside each ratio.
  Never pool the two different sum widths into one speedup.

Initial engineering targets are at least 90% of equivalent HIP throughput
and 2× faster cold compilation on the agreed pointwise suite. Report per
kernel and size, including regressions. These targets await measurement.
Track compile-cost break-even when a slower compiler produces faster code.

## Implementation sequence

Each milestone produces a separate report with input revisions, commands,
pass counts, unsupported cases, failures, performance deltas where meaningful
and the next unresolved question. Subsequent stages depend on the previous
checks. Hardware work can wait until AMD08.

| Step | Deliverable | Exit condition |
|---|---|---|
| AMD01 | Pin XML and implement schema import | Both hashes and record counts match. Unknown references and schema changes fail tests |
| AMD02 | Generate typed Rust tables for both targets | Two regenerations are byte-identical. Every source form is accounted for |
| AMD03 | Encode and decode a minimal scalar, vector, memory, lane and wait subset | Round trips and negative cases pass per target. Publish unsupported forms |
| AMD04 | Compare with LLVM MC and external disassembly | Zero unexplained mismatches across all admitted forms and boundary fixtures |
| AMD05 | Write and verify standalone HSACO | Minimal exit and copy objects pass independent inspection. Corruptions fail offline |
| AMD06 | Lower typed copy and structured sums for `gfx942` | All four sum objects compile without LLVM. Emit resource reports and rejection reasons |
| AMD07 | Execute the admitted subset offline | Decoded execution agrees with host and KIR for every fixture. Missing waits and invalid addresses are detected |
| AMD08 | Qualify the MI300X through HIP | Control and native objects pass the guarded matrix. Repeat via Rust before enabling the live adapter |
| AMD09 | Optimize and benchmark | Measure each change against its preceding version and HIP. Disclose missed targets and regressions |
| AMD10 | Qualify `gfx1201` | Repeat object, resource, correctness and timing checks for wave32 and explicitly requested wave64 separately |

After AMD10, revisit the [KIR adoption criteria](kir-architecture.md#compatibility-and-adoption).
Keep ISA details local. Propose a portable semantic change only with a
reproducible case that the current contract cannot express. A working
typed sum alone is insufficient to freeze KIR.

## Open-source reuse and outstanding decisions

| Source | Intended use | Boundary |
|---|---|---|
| [AMD ISA Spec Manager](https://github.com/GPUOpen-Tools/isa_spec_manager) | Interpret XML fields and cross-check decoding | Retain AMD provenance and license notices. Keep C++ tooling optional |
| [Mesa ACO](https://docs.mesa3d.org/drivers/radv.html) and [validation switches](https://docs.mesa3d.org/envvars.html) | Study allocation validation, scheduling and conservative wait insertion | Check every rule against the target ISA and HSA compute ABI |
| [LLVM AMDGPU](https://llvm.org/docs/AMDGPUUsage.html) | External assembly fixtures, descriptor layout and ABI controls | Keep the reference toolchain outside the production compiler |
| [ROCm HIP](https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___module.html) | Load and launch verified executable objects | Retain the supported runtime and driver boundary |
| [AMD optimization guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html) | Later scheduling, cache and matrix experiments | Require measurements on each device |

Follow the repository's [clean-room attribution practice](../README.md#clean-room-attribution--legal-notice).
Record upstream revisions and notices for generated data and reference
fixtures. Review individual file licenses before incorporating any code.

Three decisions require hardware evidence. AMD08 determines the first
qualified ROCm and code object version pair. AMD09 determines whether
more aggressive scheduling repays its compile cost. AMD10 determines
which wave modes can ship on RDNA4. Keep each unqualified combination
disabled by default.
