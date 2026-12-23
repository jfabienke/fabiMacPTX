# Automatic optimization composition for AMD

**Opt-in implementation · 23 December 2026.** C0–C5 are available
for offline evaluation. [Replay results and reproduction](../benchmarks/amd/mi300x/results/gfx950-composition-2026-12-21/README.md)
cover both AMD targets. New hardware qualification is pending. No new
schedule is enabled by default. The [expanded offline comparison](../benchmarks/amd/mi300x/results/gfx950-votes-clocks-2026-12-23/README.md)
covers 643/653 gfx950 profiles. The other ten emit only `s_endpgm`. The [register pressure pass](../benchmarks/amd/mi300x/results/gfx950-pressure-2026-12-23/README.md)
changes 24 comparison profiles. [Global read scheduling](../benchmarks/amd/mi300x/results/gfx950-waits-2026-12-23/README.md)
then removes 608 waits across 181 profiles.
[Store scheduling](../benchmarks/amd/mi300x/results/gfx950-stores-2026-12-23/README.md)
saves another 1,940 waits. [Address checks](../benchmarks/amd/mi300x/results/gfx950-bounds-2026-12-23/README.md)
remove 41,397 instructions across the first alternatives.
[Register allocation](../benchmarks/amd/mi300x/results/gfx950-allocation-2026-12-23/README.md)
then removes 564 reloads and 1,229 instructions in total. All passes
preserve every control fingerprint.

## Available now

* C0 inspects verified whole entries. It reports the first unsupported
  family or missing proof. C1 recognizes guarded vector addition and
  emits two gfx950 programs, each with a masked scalar suffix.
* C2 checks evidence and bindings every time a package is used.
  The optional process-local LRU stores only compiled packages.
* C3 recognizes guarded SAXPY. Explicit graphs accept two to four
  builder stages with one visibility flag per edge. There is no implicit
  fusion across separate API calls.
* C4 matches the exact expanded wrapping sum with full participation.
  The reusable gfx950 route also tries `checked_operands` when no
  structured alternative exists. It can forward uniform parameter or
  immutable dispatch words and shorten naturally aligned global span
  checks. The transformations preserve collective and matrix operations.
  Inspect mode skips this emission-dependent decision.
  The general array path tries `general_operands` with inline values,
  combined operations, direct thread IDs and grouped argument loads.
  Check the same grid limit, aligned buffer origins and disjoint spans
  on every bind. Keep the original tail guard.
  `parallel_operands` requires the same parallel schedule. Warp votes
  keep the original ballot and lane masks, including a partial final wave.
  `clock_operands` shares the predicated issue graph with the control.
  Select integer instructions and use the thread ID directly without
  changing clock reads, waits, bounds or the visit budget. Run both
  programs through the full loader. Compare issue counts with KIR and
  check all output bytes. Exclude these candidates from measured selection.
  Speculative re-lowering stops at 512 KiB of incumbent code. Explicit
  offline comparison can emit one paired `large_bounds` alternative up
  to a 1 MiB incumbent using the same lowered body. Require no code
  growth. For eligible straight-line code, extend expression reuse
  from 48 to 96 steps unless the body contains an FMA. Keep the shorter
  window for accumulator chains. Large alternatives stay offline.
  Require a matching dispatch contract, no increase in spills, spill loads,
  spill stores, LDS, waits, VGPRs or instructions, and strictly fewer
  instructions or VGPRs.
  Dynamic shared memory must pass the same launch validation as the
  incumbent. The `amd-v2` evidence key includes its byte count.
  Serial kernels retain their original ordering and individual user memory
  waits. Count private spill drains separately so grouping private
  writes cannot hide a missing user wait.
  In comparison mode, module data, indirect links and grid services
  use the full loader. Rebuild initial images before each replay and
  check all global bytes. These launches cannot install a flat measured
  choice.
  Preserve the selected policy when retrying with private LDS. During
  paired compilation, record global span checks and rebuild their SSA
  inputs from the original lowering. Reject any escaping intermediate.
  Independently schedule, allocate and verify each resulting program.
  If the bounds alternative fails the static criteria, try `compact_words`
  with the original span check. It uses shifts for constant power-of-two
  products, combines alignment and high-address faults, reads immutable
  work-item IDs directly and shares repeated pure expressions. Latch
  destinations keep dedicated registers. Clock-reading kernels use
  their separate comparison policy. Regional polling uses logical KIR issue counts and can only
  try word compaction with unchanged dispatch reads.
  Runtime-scaled staged matrix jobs can compare a `compact_panel`
  alternative on gfx950. Compile both schedules from one staging proof.
  Require the same complete panel plan, including scale bindings and
  grid mapping. Reuse register lifetimes and panel addresses while
  retaining the original accumulation order. Verify each object and
  replay both through the full loader. This option is comparison-only.
* C5 accepts explicit grouped FP16 or BF16 square matrix plans. The
  caller chooses row-major or K8. The same layout is retained across a
  control and two K32 variants. Imported matrix operations with unknown
  grouping, accumulator or layout keep their original code.

The following design describes the implementation and wider release
criteria. Automatic discovery is deliberately limited to the proven
forms above. Graphs and matrix products use typed Rust entry points.
The CLI is an offline evaluator and fixture exporter. Only the map
benchmarks currently emit paired evidence for CLI import.

## Register pressure in reusable gfx950 alternatives

The CLI reports static spill words (`spills`), words read and written
(`spill_loads`, `spill_stores`), recreated values (`rematerialized`) and
global bytes per lane (`spill_frame`). LDS slots contribute to the LDS
reservation. Loop backedge copies count once per emitted instruction.

* When the control spills or recreates values, favor spilling cheap,
  rarely used words. If the weighted scan exceeds the control's spill
  count, retry with use counts only as a tie breaker. Allocate low LDS
  offsets first and reuse up to four reload registers by SSA identity.
* Keep the most recent spilled result in its dedicated register (v7)
  until overwritten or invalidated. Read the backing slot if the new
  instruction also needs v7 as its result. The spill store still executes.
* Scan spilled operands backwards through each straight-line region.
  On a reload miss prefer an empty slot, then the value used farthest
  in the future. Protect every input of the current instruction. For
  the final local use of a cheap value, a scalar-capable SRC0 can consume
  an inline source directly. Exclude extended literals, reversed operands
  and mutable loop initializers.
* A loop latch can read dedicated snapshots already in the reload
  registers or v7. Invalidate the v4 slot whenever a copy needs v4
  as scratch. Discard all cached values before the backedge. Execution
  mask transitions and synchronization boundaries also end reuse.
* During the pressure scan count a dying resident word and its replacement
  once at a copy or eligible single-instruction ALU operation. This follows
  the physical allocator's release order. Never transfer a pinned thread
  ID, a spilled input or a wide operand.
* For nonserial controls above 32 VGPRs and one or two registers over
  an eight-register boundary, try one more schedule on a spill-free
  alternative. Delay literal, scalar and thread ID materialization,
  read the immutable work-item ID directly and reuse dying scalar
  operands. Keep the trial only if it saves a full group without adding
  instructions, waits or spills. Preserve its own synchronization offsets.
  This is a register allocation heuristic. Actual occupancy and speed
  require hardware measurements.

## Global read scheduling in reusable gfx950 alternatives

Nonserial alternatives can combine up to four independent global reads
within a block, including loops and code with scoped barriers. The emitter
records branch source and target instruction indices. Each deleted
`vmcnt(0)` occupies one dword. Adjust the signed displacement by the
number removed before the source minus the number removed before the
target. Shift the simulator's barrier keys by their own preceding counts.
Never move a pending read across control flow or a barrier.

Two 32-bit reads under one EXEC mask may share a final wait when both
use the same base, their destinations differ and the second address does
not depend on the first result. The verifier checks the complete sequence
through EXEC restoration. Store grouping requires separate proofs below.

Choose the VGPR group using instruction and wait counts before this
additional grouping. This keeps small wait savings from displacing an
entire register group. Apply the final admission checks to the actual
scheduled artifact.

## Store scheduling in reusable gfx950 alternatives

* **Private spills.** Each physical lane owns a disjoint frame. Consecutive
  stores to distinct, aligned four-byte slots can share a wait for up to
  four words. End the group on any intervening instruction or overlap.
  Combine two adjacent words into `global_store_dwordx2` only with an
  even consecutive VGPR pair, an eight-byte aligned slot and a stride
  divisible by eight. The aligned scratch allocation and original frame
  size stay fixed. Clock workloads skip this path. A private vector write
  does not change the number of logical elements processed per lane.
* **User outputs.** Tag the upper word of one checked eight-byte write
  only when its two stores are adjacent and predicated. Nonserial
  alternatives with relaxed stores use the low address plus a four-byte
  immediate. Only a shared EXEC mask, identical base and offsets zero
  and four permit one final wait. Keep two scalar writes. Independent
  source stores and lane-serialized publications retain their own waits.

## Global address checks in reusable gfx950 alternatives

For a power-of-two access width `n`, an aligned unsigned offset fits if
`offset < (length & -n)`. The runtime length rounds down to the last
complete span. This avoids overflow at the top of the address space and
rejects short buffers without subtraction. Combine the nonzero high
address word, low alignment bits and out-of-range flag with bitwise OR.
Convert the result to a predicate **before** applying the lane mask.
If either address word is a literal, retain the independently foldable
high-word, final-byte and alignment comparisons.

Both compilation routes rebuild the checks from recorded private SSA
regions. Reuse the preceding predicate only for the same low word, high
word and width within 48 steps of its definition. End reuse at branches,
loops, fences and synchronization. Each access still applies its own
active mask and records its fault. This pass never merges memory
operations or depends on a launch value. Clock and timed-poll paths
keep their original checks.

## Decision

Let the compiler discover **what a kernel computes**, prove which schedules
preserve that computation and emit a small, deterministic set of native
programs. Let the runtime choose among those programs using checked launch
conditions and previously measured performance. Hardware tuning runs separately.

The first useful test is an ordinary CUDA vector addition. A user should be
able to load the original PTX, keep the original argument list and launch it
with different lengths. On a qualified device the same compiled package
should use packed operations for eligible launches and preserve the original
behavior on short, misaligned or overlapping views.

Three distinctions drive the design.

* **One entry versus a graph.** A compiler can recognize operations inside
  an entry. Only a caller that owns a sequence of launches can establish
  that intermediate writes are unobservable.
* **Compilation versus binding.** Compile from verified KIR, target, logical
  block and explicit semantic policy. Grid, scalar values, pointers,
  allocation layout and input data never enter general code generation.
* **Legality versus speed.** A proof admits a candidate. Paired timings
  decide whether to promote it. Fewer static instructions, requested bytes
  and waits can describe the same saving. Never multiply their ratios.

## Where this fits

```text
PTX / AIR / Native KIR                     Explicit graph or matrix contract
          |                                                |
          +-------- verified KIR and declared semantics ----+
                                   |
                    index, effect and value analysis
                                   |
                legal recipes and required launch checks
                                   |
               baseline + bounded native candidate emission
                                   |
                   verified immutable program package
                                   |
    bindings + device profile --> checked selection --> dispatch
                                   |
                       decision and evidence report
```

Keep the first analysis in `amd-codegen`. PTX and other frontends enter
through verified KIR wherever they already have a compatible AMD ABI.
No new KIR syntax or frontend-specific pattern names are needed. Move
analysis into `kir` when a second backend consumes the same facts.

| Component | Responsibility |
|---|---|
| `amd-codegen/src/compose/analysis.rs` | Derive canonical expressions, index domains, effects, live outputs and proof obligations from the original SSA graph. |
| [Planner](../crates/amd-codegen/src/compose.rs) | Analyze the entry, bound alternatives and check binding conditions. |
| [Schedule emitters](../crates/amd-codegen/src/compose/) | Emit guarded maps, graph chains, reductions and matrix plans. Validate each artifact. |
| [Runtime adapter](../crates/kir-runtime/src/amd.rs) | Own immutable packages, check bindings, resolve a measured choice and return a dispatch plan with its physical geometry. |
| [Rust CLI](../crates/fabimacptx-cli/src/amd.rs) | Expose the same planner, explanations, disassembly and decoded comparisons. |
| [Benchmark harness](../benchmarks/amd/mi300x/composition.py) | Run explicit candidate sweeps and export confirmed selections. Keep HIP and Python out of compilation. |

## Compile a reusable package

### 1. Preserve the existing route

Emit the incumbent first, using the requested general or reusable ABI.
Keep the [corpus runner's](../benchmarks/amd/general.py) original route
for each entry. A failed incumbent fails compilation. An optimization
cannot gain coverage by trying a different ABI, a fixed launch, a CPU
interpreter or a library implementation.

Store complete typed programs, including dispatch metadata. For example,
[ReusableProgram](../crates/amd-codegen/src/general/specialize/runtime.rs)
owns fault storage requirements, ordered dispatch and LDS auditing that
cannot be reconstructed from instruction bytes alone. Keep the existing
raw-export restrictions.

### 2. Establish equivalence

Build a use-def graph and identify every observable operation. Normalize
equivalent index expressions while retaining integer widths, signedness,
extension, wrap behavior and the controlling predicate. Trace each access
back to its argument or storage object. Represent ranges symbolically in
bytes. Distinct parameter slots alone establish no alias guarantee.

For each match, record the covered SSA instructions, external inputs,
observable outputs, iteration domain, access functions, memory order,
numeric attributes and logical lane mapping. Every effect must be accounted
for. Start with whole entries. Reject an unknown call, additional store,
unmodeled exit or observable use of an intermediate result. A later region
pass may replace a closed subgraph only after proving dominance, live-outs
and ordering at every boundary.

Separate facts established by KIR from conditions the runtime can check.
Only compiler-generated, typed predicates may inspect bindings. Examples
include alignment, disjoint byte ranges, equal views and bounded index
arithmetic. Unknown provenance disqualifies a candidate. A profile cannot
assert a missing proof. Recheck a match against the original graph before
emission, including all omitted instructions and exits.

### 3. Compose compatible schedules

Choose one operation family, then compose legal transformations within
that family. Each choice constrains the following choices. A larger tile
can exhaust LDS once double buffering is added. Recompute resource demand
after allocation and inspect the final decoded program.

| Family | Composable choices | Required evidence |
|---|---|---|
| General integer and address arithmetic | Existing P0–P3 passes, then the checked-operand policy where applicable | Uniform source, legal constant bus, unchanged predicates and memory ordering. Use a per-compilation policy. The legacy scalarized build already applies the pass and has no separate scalar challenger. |
| FP32 map | Scalar → four elements per lane → P8 packed operations → temporary reuse | Same-index relaxed global accesses, disjoint writable view, proven bounds, compatible rounding, FTZ, NaN and signed-zero behavior. Preserve explicit FMA and separate multiply/add. |
| Wrapping u32 reduction | Butterfly → P9 DPP → register exchanges | Complete participating rows, full physical EXEC, identical logical subgroup width, active mask, result recipients and shuffle semantics. A lane-zero result cannot become an observable broadcast. |
| Matrix product | P4 K32 and tile size → P5 cooperative LDS → P6 layout → P7 pipeline → P11 workgroup order and XOR layout | Exact operand layout, accumulator, K order or explicit grouping permission, complete tiles, output ownership, convergent barriers and target resource limits. |
| Pointwise chain | P13 ordered fusion → packed arithmetic → last-use register reuse | Explicit graph, matching domains and bindings, no intermediate observer or cross-index dependence. |

P12 low-precision matrix operations require the original input format,
scale policy and accumulator semantics. Never infer permission to quantize.
Keep strict ascending-K products on their original arithmetic path unless
equivalence is established. The [staged matrix compiler](../crates/amd-codegen/src/general/specialize/runtime/panel.rs)
can describe four planes, strides and scaling. A two-buffer `C = AB`
schedule cannot silently replace `D = αAB + βC`. Equal buffer lengths
also cannot distinguish K4, K8 and row-major storage.

### 4. Bound compilation

Use a stable recipe order and emit at most **two challengers plus the
incumbent** per entry in the initial online policy. For pointwise code the
challengers are wide and wide-plus-packed. For reductions they are DPP and
register exchange. For matrices enumerate compatible layout and tile
families offline. Pin a bounded shortlist in a versioned compiler policy
before building a deployment package. Changing a measured profile cannot
request new code at launch.

Prune unsupported target features, invalid geometry and excessive resource
requirements before emission. Initially exclude new spills. Keep trade-offs
such as more registers for fewer loads visible to measurement. Deduplicate
identical code only when ABI, checks and dispatch mapping also agree.
Use count limits and stable IDs, never elapsed compilation time, to decide
package contents. Report budget exclusions separately from proof failures.

Run the existing descriptor, resource, hazard and instruction verification
on each object. An ordinary unsupported match is a recorded exclusion.
A failed invariant or malformed emitted object is a compiler error.

## Worked example — three-buffer CUDA vector addition

The pinned `_Z6vecAddPfS_S_i` entry forms a signed 32-bit global index,
returns when `i >= n`, then stores `C[i] = A[i] + B[i]`. The existing
[P8 planner](../crates/amd-codegen/src/lower.rs) requires builder provenance
and two buffers. A separate [map emitter](../crates/amd-codegen/src/compose/map.rs) keeps raw imports outside the builder admission path.

For a logical block of 256, one physical wave of 64 lanes can cover the
same block. Lane `l` owns indices `256 * blockIdx.x + 4 * l + j` for
`j = 0..3`. Preserve the caller's grid. The four indices partition the
original domain exactly once. Require a one-dimensional launch, no other
observable use of thread identity and no signed index overflow.

1. Validate the original launch. For this match, with a non-overflowing
   domain, the active count is `min(max(n, 0), 256 * grid.x)`. Never
   manufacture work for an under-launched grid.
2. Check the three active byte spans with checked arithmetic against live
   bindings. Require 16-byte alignment and C disjoint from A and B. The two
   read-only views may overlap. Retain the incumbent for empty domains.
3. Use a vector load or store only when all four indices are active. For
   the last partial group use separately predicated scalar operations
   inside the same program. The first one to three physical lanes handle the suffix. Each access drains before EXEC is restored.
4. Preserve source operand order and each operation's FP attributes. Issue
   two packed adds per complete group only after arithmetic qualification.
   Keep the same fault behavior and original visible output ranges.

With two blocks and `n = 259`, the second block has three active elements.
A 16-byte read at index 256 would overrun an exactly sized allocation.
This fixture executes three guarded scalar accesses per buffer. Repeat with `n = 260`,
changed offsets and a shorter grid using identical package bytes.

Reproduce the existing controls with the pinned corpus and release CLI.

```sh
src=target/cuda-corpus/cuda-samples_cpp_0_Introduction_vectorAdd_vectorAdd.ptx
target/release/fabimacptx amd compile "$src" --entry _Z6vecAddPfS_S_i --block-x 256 --target gfx950
target/release/fabimacptx amd compile "$src" --entry _Z6vecAddPfS_S_i --block-x 256 --target gfx950 --reusable
```

The local release build emitted 23 instructions on the general route and
132 on the checked reusable route. Their contracts differ. Compare each
challenger only with its own incumbent. Neither count measures elapsed time.

## Graph ownership and fusion

Start with an explicitly submitted linear graph of two to four builder
stages sharing X and Y. Require identical views, launch domain, parameter
bindings and length guards at bind time. Only final Y may be observed.
Validate the entire graph before submitting any work. For a graph that
permits per-stage faults or partial results, keep separate dispatches
unless the fused program preserves those observations.

Use [`then_many`](../crates/kir/src/builder.rs) for compatible builder
stages. Cut the chain at an event, host read, callback, concurrent consumer,
alias uncertainty, cross-element access or synchronization. Never delay
independently submitted CUDA launches to speculate about future fusion.
For imported graphs, require the same raw-SSA proof used for a single
entry before introducing a separate graph rewrite. Compare fused execution
with the complete ordered sequence, including launch costs.

## Runtime and CLI contract

The existing `Backend::compile` ABI is unchanged. For ordinary flat
launches use the following Rust calls with a verified `kir::ir::Kernel`,
an `AmdCompiler` and an application-owned measurement table.

```rust
use kir_runtime::amd::compose::{Inputs, Route};
let package = compiler.compile_composed(&kernel, block, Route::Reusable)?;
let input = Inputs { launch, params, arena, ranges };
let dispatch = package.bind(input, device_stack, &profiles)?;
let output = dispatch.simulate()?;
```

`ranges` contains (offset, length) pairs into the initial arena.
`simulate` returns the complete new arena. Use `PackageCache::new(capacity)`
and `cache.compile(&kernel, target, block, route)` to retain immutable
packages. The cache matches the full kernel, target, block and route.
Build policies are fixed within one process. It never caches launch data.
For module images and grid services use the existing full runtime API.
Use `compose_graph`, `compose_sum` and `compose_matrix` for structured work.

```sh
cargo build --release -p fabimacptx-cli
target/release/fabimacptx amd eval examples/kir/saxpy.kir \
  --case examples/kir/saxpy.case.json --target gfx950 --reusable --compose compare
```

Accept a full logical block shape and validate its X dimension against
the compiler configuration. Keep a separate graph entry point. Binding
retains validated allocation identities and lifetimes through dispatch.
Revalidate each mutable binding before reusing a decision. Use the chosen program's
physical contract, never a caller-supplied physical grid override.

| CLI mode | Behavior |
|---|---|
| `--compose off` | Default. Preserve current output and fingerprints. |
| `--compose inspect` | Report structural matches and rejection reasons. Emit only the incumbent. |
| `--compose compare` | Emit the bounded set. During offline `amd eval`, run every eligible candidate from the same initial state. |
| `--compose measured` | Compile the same set. Bind a confirmed profile at dispatch or use the incumbent. Never benchmark automatically. |

Reject composition with launch specialization or interpreter-derived
profiles. Keep explicit schedule requests exact. A forced ineligible
schedule returns an error. The current report includes family, checks, candidate identity, code size, register counts, spills, LDS, waits and physical block size. Future diagnostics should include the source region,
recipe ID, required checks, artifact identity, registers, LDS, spills,
waits, compile time and reason codes such as `signed_index_wrap`,
`intermediate_observed`, `layout_mismatch` and `profile_stale`.
Case-free compilation reports unresolved conditions, never a launch win.

An invalid original binding remains an error. A valid binding without
an eligible measured challenger selects the original native program
before submission. Never retry after a fault or output mismatch.
Quarantine failed measurements and report the failure.

### Persistent decisions

Measured selection is opt-in. Import trusted schema-1 paired evidence
from the [MI350X campaign](../benchmarks/amd/mi300x/campaign.md) on the
build that will consume the decisions. Keep the report for audit. The
local snapshot contains equality keys, winning indices and conservative
savings, with a checksum for accidental damage. Never execute object
bytes from a profile. Recompile the current kernel and compare the entire
ordered HSACO sequences before selecting an artifact.

```sh
cli=target/release/fabimacptx
"$cli" amd profile import "$report" --out target/mi350x.profiles
"$cli" amd eval examples/kir/saxpy.kir --case "$case" --reusable \
  --target gfx950 --profiles target/mi350x.profiles \
  --device-stack "$stack" --expected-launches 1000
"$cli" amd profile recheck "$new_report" --out target/mi350x.profiles
```

Supply the current device stack ID from the hardware runner. The offline
CLI cannot discover the remote device. Use a matching case, including
the measured block, grid, input length and buffer ranges. The small
example case differs from the campaign's 1,013 and 65,536 element cases.
The CLI checks decisions by decoded execution and keeps the incumbent
as its top-level binary. See `composition.selected` and `profile_reason`.

* `--profiles` implies `--compose measured`. Missing, damaged, incompatible
  or unmatched snapshots keep the incumbent. Explicit imports reject
  malformed data, duplicate keys and existing destination files. Read
  snapshots once per process where possible. Serialize updates externally.
* The build stamp covers KIR, AMD ISA and AMD codegen sources, manifests,
  the scalarization and fixture flags and the optional pass limit. A
  changed stamp invalidates the snapshot. The stack, timing objective,
  domain and full object bytes must also match. Each file is limited to
  128 MiB. The checksum provides no authentication.
* `--expected-launches N` charges profile loading, alternative compilation
  and key construction once. Override the extra setup estimate with
  `--setup-ns N`, including zero for an already amortized package.
  Divide by the smallest saving across all four paired measurements,
  rounding up to at least one launch. Without a reuse estimate the
  selector uses the original resident-time rule. CLI wall time also
  includes reference and simulator work outside this estimate.
* Recheck accepts fresh pairs for existing keys. Any failed validation,
  lost margin or changed winner on a submitted pair retires that choice.
  A retired choice stays disabled. To promote another schedule, import
  new evidence into a fresh snapshot. A malformed report or unknown key
  aborts the update without publishing it. A changed device needs its
  own measurements. No automatic hardware probes run in the background.

For repeated dispatches, use the same immutable package and snapshot.
`Prepared` retains the selection and launch class, without borrowing
parameter values or buffers. Rebinding validates the original contract
and checks eligibility again. A changed class or device selects the
incumbent. Invalid original bindings still fail. Drop the prepared handle
and reload the snapshot after rechecking evidence.

```rust
use kir_runtime::amd::compose::{Budget, Profiles};
let profiles = Profiles::load(path).unwrap_or_default();
let budget = Budget { extra_setup_ns, expected_launches };
let prepared = package.prepare(&input, stack, &profiles, Some(budget))?;
let dispatch = prepared.bind(input, stack)?;
let decision = dispatch.decision();
```

[Host benchmark and reproduction](../benchmarks/amd/results/profile-selection-2026-12-23/README.md)
cover cold CLI and repeated Rust selection with synthetic timings.

## Measurement and caching

Maintain two separate identities.

* **Build key.** Canonical verified KIR including referenced module data,
  entry, target features, logical block, ABI route and version, numeric
  and shuffle policy, compiler revision and recipe configuration. For a
  graph include ordered stages and declared observation boundaries.
* **Measurement key.** Build key plus exact control and challenger HSACO
  digests, binding checks and geometry mapping, device and driver/runtime
  versions, workload class and timing objective. Use explicit size and
  layout classes. A class can select only a prebuilt candidate. Never key
  compilation on an observed parameter, address, buffer contents or case ID.

Extend [P14](../benchmarks/amd/mi300x/results/gfx950-p14-2026-12-21/README.md)
with a new profile schema for general and graph programs. Keep existing
matrix profiles scoped to their original API. Require unique records,
matching object bytes and a matching device stack. A changed control,
candidate, ABI or driver invalidates the choice. Never use a gfx950
measurement to select a gfx942 schedule.

1. Check all outputs, untouched bytes, input immutability and canaries
   before and after timing. Discard failed trials. Record warm-up count,
   samples, p50, p95 and the exact device and build configuration.
2. Rotate candidates forward and backward. Rank by the slower training
   median, break ties deterministically and freeze the choice. Confirm
   with a separate run and independent input data on the same stack.
3. Require control time divided by candidate time to reach **1.03× in
   each direction of both runs**. Preserve P14's threshold as an initial
   policy. Keep the incumbent on a tie, missing evidence or a failed
   confirmation. Do not select a runner-up using confirmation data.
4. Separate resident kernel time, full dispatch time and end-to-end time.
   Charge packing, copies, synchronization, graph construction and profile
   lookup to the relevant objective. Record cold and cached compilation.
   For positive per-launch savings, break-even reuse is the extra setup
   time divided by the per-launch saving, rounded up.

Measure each transformation against its predecessor **and** the entire
composition against the original control with identical work. For example,
measure scalar, wide, packed, fused packed and fused packed with reuse.
Include a fused wide control to isolate packing after fusion. Compare the
same number of logical stages in every row. Report paired per-workload
speedups and regressions. Use total baseline time divided by total selected
time for a declared workload mix, including unchanged launches.

## Delivery and release gates

| Step | Deliverable | Exit test |
|---|---|---|
| C0 | Read-only recognition and reasons on both targets | Inspect all 653 profiles per target. Incumbent fingerprints stay identical. Publish matches by family and first rejection reason. |
| C1 | Three-buffer vector add on gfx950, wide then packed | Reuse one package across lengths, grids and offsets. Test signed bounds, overlap, misalignment, short spans, partial groups, NaNs, infinities, signed zero and subnormals. |
| C2 | Measured selection and profile invalidation | Exercise stale, duplicate, corrupt and wrong-device evidence. Confirm positive and negative choices with paired MI350X runs before enabling automatic promotion. |
| C3 | Guarded SAXPY and explicit graph fusion | Preserve explicit FMA and untouched tails in [SAXPY](../examples/kir/saxpy.kir). Test visible intermediate reads, aliasing and a four-stage graph against separate launches. |
| C4 | Register reductions and per-program scalarization | Test impulses at lanes 0, 31, 32 and 63, overflow, masked participants, partial waves and scalar resource limits. |
| C5 | Matrix scheduling and layout-aware selection | Qualify structured row-major and K8 products separately. Require a complete layout and arithmetic proof before promoting any imported GEMM. |

At every step run the [existing offline replay](amd-general-coverage.md#reproduce)
unchanged. Require **634/634 entries and 744/744 decoded launches on each
target**, preserving the 534 default and 100 explicit zero-fill entries.
Add a companion comparison run that checks the entire ordered artifact
set against fresh case-free compilation, then compares every eligible
program with original KIR and independent fixture expectations. Include
the original schedule even when another wins. CPU execution is a test
oracle only.

Publish separate counts for recognized profiles, emitted candidates,
eligible launches, decoded passes, hardware-confirmed launches and
measured wins. A skipped challenger earns no optimization credit.
Requalify changed objects on hardware before enabling them by default.
Offline work on later families can continue while hardware evidence is
pending.
