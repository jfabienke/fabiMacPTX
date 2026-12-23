# KIR architecture proposal

**Design draft · 18 December 2026.** The [preliminary specification](kir-spec.md)
defines today's `kir 1`. This proposal changes no grammar, default launch,
arithmetic mode or public ABI. Names in the proposed interfaces below are
illustrative. KIR remains experimental through bring-up of another GPU backend.

**Keep the meaning of a kernel independent of the schedule chosen to run it.**
When a program observes lane numbers, addition order or a synchronization
event, a backend must preserve those observations. Where the program leaves
an implementation choice open, the compiler can exploit that freedom.

## What belongs where

| Layer | Responsibility | First implementation |
|---|---|---|
| Structured KIR, optional | Preserve an algorithm, its input domain, effects and legal rewrites | One ordered FP32 row reduction with a reference expansion |
| KIR Core | Typed SSA, block arguments, control flow, logical invocations, explicit memory and collective operations | Evolve the [existing IR](../crates/kir/src/ir.rs), [verifier](../crates/kir/src/verify.rs) and [interpreter](../crates/kir/src/interp.rs) |
| Target lowering | Select a legal physical schedule, instruction sequence, resource layout and ABI | G13 today, AMD and SPIR-V experiments next |

PTX and AIR can continue to lower directly to Core. Let the Native KIR
builder construct either form. Start Structured KIR as an in-memory representation with a
verified Core expansion. A backend may specialize that expansion when it
can establish equivalence. There is no need for another parser, a mandatory
pattern search or a dependency on LLVM in the G13 path.

Retain an operation in Core when it has a target-independent meaning, a
verifier rule and an executable reference or a precisely testable set of
allowed outcomes. Keep hardware register layouts, scoreboard slots, G13
descriptors and command submission in their backends. Preserve exact
source-specific behavior through explicit requirements or versioned
extensions. Give each extension an owner namespace, version, operand and
result types, effects, verification rules and fallback policy. An unsupported
required extension must produce a diagnostic before execution.

The [optimization design](kir-optimizer.md) keeps each backend's passes
independent. KIR defines observable behavior. Backends prove that their
rewrites preserve it and select schedules locally. Share conformance
cases and measurement methods across targets. Extract helpers only when
multiple backends demonstrate the same need.

## Contracts to settle first

### Logical execution and convergence

Use **grid**, **workgroup**, **subgroup** and **invocation** for portable
semantics. Existing CTA and warp spellings keep their meaning. Linearize a
local coordinate as `x + size_x * (y + size_y * z)`.

* **Existing programs** retain groups of 32 consecutive logical invocations
  inside a workgroup, with lane zero at each multiple of 32. A program that
  reads a warp register or uses a 32-bit ballot observes that partition.
* **Width-independent programs** may use any schedule that preserves their
  observable results. A pointwise map with no subgroup observations should
  run on a wave64 device without partitioning the wave.
* **Future collectives** specify the logical participants, mask width,
  active lanes, result recipients, treatment of missing sources and dynamic
  rendezvous. An explicit zero-fill shuffle and an ordinary shuffle remain
  distinct. A final partial subgroup cannot manufacture participating lanes.

Two logical groups may share one physical wave if broadcasts, ballots and
other exchanges stay within their logical group. The compiler must also prove
progress and convergence for the participating lanes. A divergent masked
rendezvous can require more than splitting a ballot into two words. Reject
an unsupported rendezvous even when its mask fits. Track uniformity with its
scope and active set. Equality within one subgroup gives no workgroup-wide
guarantee.

### Memory and bindings

Separate a kernel's signature from a particular launch. The signature
describes value types, address spaces, access modes, minimum alignment and
required byte ranges. A launch supplies allocation identities, offsets,
lengths and scalar values. The target packs those bindings into its ABI.
Keep existing parameter offsets available to imports that observe their
byte layout. An `i64` by itself gives no evidence that it holds a pointer.

Assume views may overlap. Prove disjointness from allocation identity or
checked half-open byte ranges within an allocation. Recheck launch-dependent
facts on reuse. For example, X at bytes `[0, 8192)` and Z at `[8188, 8220)`
overlap by one word. Regrouping independent rows is ineligible even if X
and Z have different argument names. If a valid fixed launch exists, keep it.

Carry address space, access width, ordering, scope and volatility through
lowering. Specify barrier participants separately from which accesses become
visible. A fence alone cannot implement a rendezvous. Treat unknown effects
as a reason to block motion, fusion and load elimination. For atomics, test
allowed outcomes and forbidden observations. A single interpreter schedule
cannot establish the full memory model.

### Arithmetic

Resolve each operation's result type, rounding, saturation, subnormal handling,
NaN policy and signed-zero behavior before choosing a backend. Preserve
the current PTX and G13 reference modes for existing callers. Record which
mode was requested and which implementation satisfies it. A G13 device
must reject or emulate requested gradual underflow if it cannot implement it
directly.

Keep FMA contraction, reassociation and approximation as separate permissions.
An explicit FMA has one rounding step. Permission to contract a multiply
and add grants no permission to rearrange a reduction. O3 changes search
effort. A test tolerance changes comparison criteria. Neither grants the
compiler numerical freedom.

## First structured operation

Use the [batched reduction](../benchmarks/cuda/row-plan.md) to test whether
the design captures useful intent. Start with independent rows of exactly
256 FP32 elements, one FP32 output per row, an initial positive zero and
the following ordered tree. This is reference pseudocode.

```text
for each row r
    for i in 0..255 inclusive
        s[i] = add_f32(+0, x[256*r + i])
    for d in [16, 8, 4, 2, 1, 128, 64, 32]
        next[i] = add_f32(s[i], s[i XOR d]) for every i simultaneously
        s = next
    z[r] = s[0]
```

Distances index **elements of a row**. A distance of 128 is legal here
even on a 32-lane machine. The recurrence specifies the live result's
operand order at every level. The target may omit unused intermediates.
It must preserve the initial addition and the selected FP32 semantics.

The [current matcher](../crates/kir-eval/src/canonical/rows.rs) reconstructs
this case from verified SSA. Its [G13 implementation](../crates/kir-eval/src/canonical/warp_rows.kir)
computes the first three levels in registers and maps the remaining five to
lane XOR distances `2, 1, 16, 8, 4`. Eight rows share a physical workgroup.
The [tests](../crates/kir-eval/tests/row_plan.rs) cover changed trees,
overlap, incorrect lengths and exceptional values.

The proposed builder should express the tree directly. Give the builder
and recognizer one shared description. Keep the existing fixed-grid path
for unrecognized imports. Only add scans, tiles or fusion once this first
operation has two independently checked lowerings. For a matrix tile,
specify shapes, element and accumulator types, logical layout and rounding.
Physical fragment packing remains a backend choice unless the source
explicitly observes it.

## Compiler and runtime boundary

Extend the [current backend capabilities](../crates/kir-runtime/src/lib.rs)
with a per-entry comparison. Keep these records separate.

| Record | Contents |
|---|---|
| Kernel requirements | Observable subgroup behavior, operation variants, numeric rules, memory effects, extension versions and symbolic resource needs |
| Target environment | Device, backend and ABI versions, physical widths, supported operations and emulations, memory scopes and resource limits |
| Launch facts | Logical geometry, bindings, specialization values, proven ranges and alignment |
| Execution plan | Physical geometry, code, physical bindings, required checks, scratch, selected lowering and reason |

1. Verify the module once. Infer requirements from the selected entry and
   reachable operations. Validate any declared assumptions.
2. Resolve each requirement as **native**, **emulated** or **unsupported**.
   Record a concrete emulation and its resource cost. Recheck the combined
   plan against device limits and fail before submission if it cannot fit.
3. Rank legal plans. Preserve the fixed launch when regrouping is unproven,
   disallowed by the caller or unprofitable. Report the operation, source
   location when available, unmet requirement and target on rejection.
4. Bind the executable and physical launch together, as in
   [`Compiler::plan_arena`](../crates/kir-eval/src/compiler.rs). Retain the
   logical request for validation. A code cache hit never authorizes replay.

Key compiled code by the verified program, entry, signature, semantics,
target environment, compilation options and facts baked into code. Check
dynamic assumptions again when rebinding. Keep input digests, driver gates
and exact submission identities in the runtime. Track first build, uncached
repeat, cache hit, setup, warm dispatch and GPU interval separately. Use the
[frontend](../benchmarks/cuda/frontend-optimization.md) and
[row planning](../benchmarks/cuda/row-plan.md) protocols for comparisons.

### Worked capability decisions

These are expected decisions for hypothetical target capabilities. Each
decision applies to one requirement. A launch still has to meet the rest.

| Program | Required observation | Decision |
|---|---|---|
| [SAXPY](../examples/kir/saxpy.kir) | An explicit FP32 FMA with one rounding | Native when the device supplies the requested arithmetic. Separate multiply and add would fail the contract. |
| [Two logical warps](../examples/kir/logical_warps.kir) | Two independent 32-bit ballots and two lane-zero broadcasts | Emulated on wave64 if a backend can partition the ballot and rebase lane and source indices independently. |
| [Split warp barrier](../crates/kir/tests/warp_barrier.rs) | Two distinct program points rendezvous and the reader sees 19 | Unsupported on a backend limited to same-site barriers unless it has a verified transformation preserving progress and visibility. |
| [Row sum](../benchmarks/cuda/row-plan.md) | The exact addition tree and one result per row | A launch with seven rows cannot use the eight-row plan. Keep the original legal launch. |

### Inspect a kernel

Step 1 is implemented as an opt-in comparison. The [inference pass](../crates/kir/src/requirements.rs)
reads one verified entry. The [runtime profiles](../crates/kir-runtime/src/capability.rs)
assess it against a target and optional launch. See the [Rust example](native-kir.md#check-a-target-profile)
or run these commands from the repository root.

```sh
cargo build --offline --release -p fabimacptx-cli
cli=target/release/fabimacptx
"$cli" requirements examples/kir/saxpy.kir --g13
"$cli" requirements examples/kir/logical_warps.kir --target wave64-model \
  --case examples/kir/logical_warps.case.json
"$cli" requirements benchmarks/cuda/workloads/scaling.ptx --kernel row_sum \
  --g13 --case-json '{"grid":[7,1,1],"block":[256,1,1]}'
```

Select an entry with `--kernel` for multi-entry modules. `--target` defaults to
`g13`. Arithmetic defaults to PTX independently of the target. Use `--g13`
to request G13 arithmetic. Omitting that flag for SAXPY exposes the FP32
mode mismatch. The same row check accepts `scaling.kir` and `scaling.ll`.
It retains the logical launch and makes no decision about the eight-row optimization.

The JSON groups equal typed operations in first-use order. Each `sites` pair
is a zero-based KIR block and instruction index. `op` uses KIR spelling
including FP controls, scope and ordering. Input literals are exact hexadecimal
bits. `logical_width: null` means no known operation observes a warp.
An unsupported operation or resource issue sets `ok` to false and returns a
nonzero exit code. A case supplies geometry and dynamic shared bytes only.
Without one, the report checks static resources and rejects emulations
that require launch evidence.

* **G13** models a subset of direct compute with 112 parameter bytes,
  32 KiB of shared storage and 1,024 threads per workgroup. Reading any
  `nctaid` axis reserves 12 bytes for all three grid dimensions, leaving
  100 bytes for parameters. Native means
  the profile supplies the semantics directly. Instruction selection, register
  allocation, binding validation and execution remain separate checks.
  Unmodeled operations, opaque imports and arena requirements fail closed.
* **wave64-model** is hypothetical. For the straight-line two-warp fixture
  it maps lane IDs modulo 32, selects the caller's half of a 64-bit ballot
  and adds the half-wave base to the source lane for a broadcast. Exchanges
  require complete waves and literal full masks. Broadcasts also require a
  literal lane and clamp 31. The model budgets two reusable temporary words
  per lane at peak. These estimates carry no hardware performance claim.
* **wave64-sim** describes the [software simulator](#execute-on-wave64).
  It accepts partial waves, dynamic masks and operations that need a runtime
  convergence check. A successful report still leaves those checks pending.

The [CUDA Samples audit](../benchmarks/cuda/README.md#core-profile-coverage)
tracks how much of the existing G13 backend the profile can describe.

The [split barrier](../examples/ptx/split_warp_barrier.ptx) illustrates why
static and launch checks are separate. The G13 profile flags branches that
can reach distinct next warp barriers. It assumes branches may vary and
masks may overlap. Uniform branches can therefore trigger a conservative
rejection. The default compiler does not impose this approximation on every
program. The simulator checks the actual program counters and masks.
Run the following separately. CPU interpretation produces 19. The profile
rejects the two sites, and the differential evaluation rejects the launch
at `sim_diff`.

```sh
src=examples/ptx/split_warp_barrier.ptx
case_file=examples/ptx/split_warp_barrier.case.json
"$cli" eval "$src" --case "$case_file" --interp-only
"$cli" requirements "$src" --case "$case_file" --g13
"$cli" eval "$src" --case "$case_file" --g13
```

### Execute on wave64

The [software scheduler](../crates/kir/src/interp/wave64.rs) issues instructions
under one 64-bit active mask. It executes divergent paths separately and
rejoins lanes at the immediate postdominator. KIR still observes groups of
32. Physical lane 35 sees lane ID 3, votes into bit 3 of the upper group's
ballot and reads physical lane 32 when broadcasting from logical lane 0.
Each workgroup starts a fresh wave, even if the previous one ended early.

```sh
cli=target/release/fabimacptx
"$cli" wave64 examples/kir/logical_warps.kir \
  --case examples/kir/logical_warps.case.json --g13 --compare-g13
for source in benchmarks/cuda/workloads/scaling.{kir,ptx,ll}; do
  "$cli" wave64 "$source" --kernel row_sum \
    --case examples/kir/row_sum.case.json --g13 --compare-g13
done
cargo test --offline -p kir-eval --test wave64
```

The [evaluator](../crates/kir-eval/src/wave64.rs) always compares with the
KIR interpreter. `--g13` selects G13 arithmetic in place of the PTX default.
`--compare-g13` adds strict O2 G13 simulation. Each engine starts with the
same input. Agreement must cover every byte of the dynamic arena, including
input buffers, padding and guards. Padding and guards must also match the
original image, even without a named output check. A case's tolerance applies
only to its expected output. Use `--output-hex` to inspect the whole image.

| Fixture | Observed result |
|---|---|
| Two logical warps | One physical vote and shuffle produce two distinct sets of results. |
| SAXPY | Two partial waves match the reference and G13. |
| Two-row sum via KIR, PTX and AIR | Each run issues 46 shuffles across eight waves and releases two workgroup barriers. The results are 32,640 and 98,176. |
| Split warp barrier | The launch fails at `wave64` when one lane names a live peer at another site. |

The software profile supports scalar and vector data, tagged generic
addresses, private memory and asynchronous copies. Specialized rendezvous
and unsupported operations fail at `wave64_requirements`.

* **W09.** Typed texture samples and surface addresses use the KIR
  buffer-backed implementation. In a case, the descriptor and payload must
  fit in the containing buffer, including any mip level the kernel reads.
  Handles may point inside a buffer. Opaque imports remain unsupported.
* **W10.** At CTA and GPU scopes the scheduler completes ordinary memory
  operations in program order and serializes conflicting accesses. Each
  volatile instruction executes on every issue. Acquire, release, acquire-release
  and fences are checked under this one ordering. A fence leaves outstanding
  asynchronous copies pending until an explicit wait. The requirements report
  labels these operations `serialized_memory`. A pass cannot establish race
  freedom or predict weak-memory outcomes. System and cluster scopes remain
  unsupported.
* **W11.** The simulator budgets 96 KiB per workgroup, covering the largest
  shared allocation in the pinned cases. `shared_bytes` includes static,
  dynamic and reserved storage. A read of `reserved_smem_offset_1` reserves
  the last KiB of a 32 KiB allocation for cooperative groups. The launch
  check uses the same allocation calculation as execution and rejects
  overflow or overlap with the reservation. G13 and `wave64-model` retain
  their 32 KiB profile limits.

The evaluator applies global and constant initializers and case overrides,
then aligns dynamic storage to 256 bytes. `--output-hex` separates the global
prefix (`globals_hex`) and dynamic buffers (`wave64_output_hex`). A direct G13
entry that leaves sibling globals unbound must preserve their initial bytes.
`wave64_diff` reports the first byte difference between completed runs.

Participating lanes must agree on the mask and arrive together. Masked
`match.any` and `match.all` compare keys inside each logical warp. Workgroup
sync, population counts, AND and OR require one site, a common barrier ID
from 0 through 15, and all live waves. Counted barriers and nonblocking
arrivals remain unsupported.

The scheduler and lane exchanges are separate from the reference interpreter.
Both use KIR's scalar arithmetic, memory and SSA edge copies. The counters
measure masked instruction issues, including terminators, and barrier releases.
The [structured sum experiment](../benchmarks/amd/README.md) separately
emits linked AMD objects. Hardware execution and GPU timing remain untested.
See the [CUDA Samples results](../benchmarks/cuda/README.md#offline-wave64-comparison)
for coverage and exclusions.

## Compatibility and adoption

Keep `kir 1` deterministic and round-trippable. Treat its version as a
format identifier. Before introducing a new encoding, distinguish the
semantic revision, serialization version and required extension versions.
An old reader must reject an unknown required feature. An importer may
preserve an opaque instruction for inspection, but cannot claim portable
execution without defined semantics. Retain the old reader and compare
converted fixtures against the original reference during migration.

| Step | Evidence required to proceed |
|---|---|
| 1. Describe current programs | Infer and explain requirements for SAXPY, the two-warp fixture and the row reduction. Include a target that must reject a divergent rendezvous. |
| 2. Prototype ordered reductions | Compare Native KIR construction, PTX and AIR recognition, the reference expansion and the planned shader on full buffers. Measure compile cost with the feature disabled and enabled. |
| 3. Check an independent execution environment | Validate and run the [existing OpenCL SPIR-V experiment](native-kir.md#cross-compilation). Qualify Vulkan separately against its own binding and memory rules. |
| 4. Exercise another architecture | Load and run on AMD. Test wave32 and wave64, partial groups, memory ordering, aliasing and numeric boundaries. Record native, emulated and rejected operations per target. |
| 5. Review stability | Apply the [roadmap criteria](roadmap.md#before-stabilizing-kir). Require at least one working non-Apple GPU backend. Prefer two before freezing any contract still shaped by a single implementation. |

Object emission, validation, loading, simulation and verified device results
are separate milestones. Open questions include how to represent masks wider
than 32 bits, which divergent rendezvous guarantees belong in Core, and which
resource layouts need a stable serialized form. Defer those decisions until
the corresponding backend experiments can distinguish the alternatives.

## First portability fixture

[`logical_warps.kir`](../examples/kir/logical_warps.kir) runs 64 invocations
in one workgroup. Only linear thread 35 votes. The two ballots must be 0 and
8. Each logical subgroup broadcasts its own lane-zero thread number, 0 or 32.
The output packs `(ballot << 8) | (leader << 1) | lane`. The two halves must
be 0–31 and 2112–2143. The [case](../examples/kir/logical_warps.case.json)
and [regression](../crates/kir-eval/tests/portability.rs) are runnable offline.

```sh
cargo test --offline -p kir-eval --test portability
cargo test --offline -p kir --test warp_barrier
cargo test --offline -p kir-eval --features o3-canonical --test row_plan
cargo run --offline --release -p fabimacptx-cli -- eval examples/kir/logical_warps.kir \
  --case examples/kir/logical_warps.case.json --g13 --O2
```

The regression checks three workgroup shapes with both interpreter modes and
the G13 simulator. A wave64 backend must reproduce both halves on device
before claiming support for this case. Masked divergence needs a separate
[rendezvous test](../crates/kir/tests/warp_barrier.rs).

## Design references

| Reference | Lesson for KIR |
|---|---|
| [MLIR GPU operations](https://mlir.llvm.org/docs/Dialects/GPU/) and [Triton reductions](https://triton-lang.org/main/dialects/TritonOps.html) | Preserve the reduction domain and combining operation. Add an explicit order when the source requires one. |
| [LLVM convergence semantics](https://llvm.org/docs/ConvergentOperations.html) | Model which dynamic executions communicate, especially inside loops and divergent control flow. |
| [Mesa NIR arithmetic](https://docs.mesa3d.org/nir/alu.html) | Distinguish pure value computations from instructions that observe execution state. |
| [AMD device specifications](https://rocm.docs.amd.com/en/latest/reference/gpu-arch-specs.html) and [LLVM AMDGPU](https://llvm.org/docs/AMDGPUUsage.html) | Exercise selectable wave sizes on gfx1100 and fixed wave64 on gfx90a. |
| [MLIR SPIR-V target environments](https://mlir.llvm.org/docs/Dialects/SPIR-V/) and [Vulkan subgroup rules](https://docs.vulkan.org/spec/latest/chapters/shaders.html) | Check the selected execution environment, subgroup size and full-participation guarantees before selecting a lowering. |
