# AMD CUDA coverage and offline execution

The Rust CLI lowers a PTX entry to verified KIR, selects CDNA instructions,
writes an HSACO V5 object and verifies the decoded program. Evaluation runs
those machine instructions in the simulator and compares the output with
the KIR interpreter. No device discovery or submission occurs.

The [reusable compilation report](amd-general-coverage.md) tracks the later
campaign from 33 to 634 entries on both CDNA targets. This page preserves
the earlier scan and its mixed-mode replay for comparison.

## Reproduce the measurement

Prepare the [CUDA Samples corpus](../benchmarks/cuda/README.md#reproduce-and-track-each-change)
once. Run the following from the repository root.

```sh
cargo build --release -p fabimacptx-cli
python3 -B benchmarks/amd/corpus.py target/cuda-corpus
python3 -B -m unittest discover -s benchmarks/amd -p 'test_corpus.py'
# Narrower general compilation and reduction controls
python3 -B benchmarks/amd/coverage.py target/cuda-corpus
target/release/fabimacptx amd coverage target/cuda-corpus --target gfx950 \
  --stage p6 > target/amd-coverage.jsonl
```

The full replay hashes each PTX module, entry, case, expected printout
and seed. The [supplemental checks](../benchmarks/amd/expectations.py)
supply independent expectations for 14 fixtures that previously relied
on backend agreement. They have separate hashes and cannot overwrite a
supplied expectation. The coverage tests check the recorded inventory and
verify that missing evidence or a failed second fixture cannot earn credit.

The narrower coverage.py driver checks the 634 file and entry pairs against the pinned
SHA-256, rejects lost entries and differential failures, and compares both
targets with the [recorded report](../benchmarks/amd/coverage.json).
Use `--record` after inspecting changes. The JSONL command emits one row per
entry. Check `stage`, `differential` and `reason` separately. A completed
scan can include rejected kernels.

## Results for gfx942 and gfx950

The [full replay](../benchmarks/amd/corpus.json) pins the PTX files and
744 launch fixtures. Both targets pass **634/634 entries (100.00%)** each.
Each target passed 744 launches. The totals include ten return-only entries.
The following categories are mutually exclusive. Each entry is classified
by the most restrictive mode required across all its launches.

| Compilation or execution requirement | Entries per target |
| --- | ---: |
| General compilation | 33 |
| Fixed launch and argument layout | 482 |
| Checked branch profile | 4 |
| Audited split barriers | 3 |
| Checked warp rendezvous | 12 |
| Explicit shuffle zero-fill | 100 |

General and ordinary fixed launches together cover
515/634 (81.23%).
Every category after the first requires a specific launch. Hardware
execution, performance and arbitrary CUDA programs remain unqualified
by this replay.

Each entry must pass every associated fixture. A counted launch requires
verified native machine code, decoded execution, agreement with KIR and
the fixture checks. An entry with one failed launch earns no credit.
The harness rejects fallback paths and records the first failure per entry.
It writes per-launch evidence to target/amd-corpus.jsonl. Use
`--record Axx-description` with corpus.py to append a step after reviewing
the changes. Both target summaries must agree and preserve all previous passes.

| Step | Added | Entries | Coverage | Passing launches |
| --- | ---: | ---: | ---: | ---: |
| A01-full-fixtures | 242 | 242 | 38.17% | 244 |
| A02-multidimensional | 11 | 253 | 39.91% | 255 |
| A03-argument-layout | 14 | 267 | 42.11% | 273 |
| A04-static-expressions | 13 | 280 | 44.16% | 286 |
| A05-exchange-and-copy | 18 | 298 | 47.00% | 304 |
| A06-vector-and-select | 12 | 310 | 48.90% | 318 |
| A07-static-and-local | 3 | 313 | 49.37% | 327 |
| A08-direct-lds | 12 | 325 | 51.26% | 340 |
| A09-shared-initialization | 10 | 335 | 52.84% | 350 |
| A10-typed-images | 20 | 355 | 55.99% | 378 |
| A11-numeric-conversions | 12 | 367 | 57.89% | 392 |
| A12-packed-subword | 9 | 376 | 59.31% | 401 |
| A13-ranged-comparisons | 8 | 384 | 60.57% | 410 |
| A14-predicated-stores | 4 | 388 | 61.20% | 417 |
| A15-serialized-ticket | 20 | 408 | 64.35% | 447 |
| A16-audited-rendezvous | 14 | 422 | 66.56% | 473 |
| A17-device-outputs | 17 | 439 | 69.24% | 497 |
| A18-independent-smoke-checks | 6 | 445 | 70.19% | 503 |
| A19-segmented-barriers | 1 | 446 | 70.35% | 504 |
| A20-fp32-division | 9 | 455 | 71.77% | 513 |
| A21-subword-not-and-fp64-sign | 1 | 456 | 71.92% | 515 |
| A22-checked-index-chains | 4 | 460 | 72.56% | 521 |
| A23-packed-parameters-and-narrow-select | 4 | 464 | 73.19% | 525 |
| A24-compressed-lane-state | 1 | 465 | 73.34% | 526 |
| A25-wave-weighted-unroll | 5 | 470 | 74.13% | 533 |
| A26-vector-and-subword-LDS | 7 | 477 | 75.24% | 540 |
| A27-shared-bound-propagation | 10 | 487 | 76.81% | 550 |
| A28-single-owner-atomics | 7 | 494 | 77.92% | 559 |
| A29-terminal-atomic-combining | 2 | 496 | 78.23% | 562 |
| A30-word-pairs-and-shifts | 1 | 497 | 78.39% | 563 |
| A31-integer-division | 1 | 498 | 78.55% | 564 |
| A32-binary64-comparisons | 2 | 500 | 78.86% | 566 |
| A33-native-LDS-histograms | 7 | 507 | 79.97% | 579 |
| A34-undef-and-nested-branches | 6 | 513 | 80.91% | 585 |
| A35-checked-traps-and-local-joins | 1 | 514 | 81.07% | 590 |
| A36-multipage-LDS | 2 | 516 | 81.39% | 592 |
| A37-affine-workgroups | 2 | 518 | 81.70% | 594 |
| A38-logical-warp-votes | 1 | 519 | 81.86% | 595 |
| A39-padded-cta-barriers | 1 | 520 | 82.02% | 596 |
| A40-packed-and-wide-arithmetic | 3 | 523 | 82.49% | 600 |
| A41-exclusive-read-modify-write | 3 | 526 | 82.97% | 603 |
| A42-checked-mipmap-handles | 1 | 527 | 83.12% | 607 |
| A43-single-thread-lds-counters | 1 | 528 | 83.28% | 608 |
| A44-binary64-division | 2 | 530 | 83.60% | 611 |
| A45-checked-private-arrays | 2 | 532 | 83.91% | 613 |
| A46-toward-zero-fp32-add | 1 | 533 | 84.07% | 615 |
| A47-audited-lds-indirection | 1 | 534 | 84.23% | 616 |
| A48-bounded-indirect-lds-budget | 6 | 540 | 85.17% | 626 |
| A49-warp-matrix-epilogues | 5 | 545 | 85.96% | 632 |
| A50-vector-pairs-log2-fp64 | 3 | 548 | 86.44% | 635 |
| A51-ftz-and-integral-fp64 | 2 | 550 | 86.75% | 637 |
| A52-packed-half-arithmetic | 2 | 552 | 87.07% | 639 |
| A53-directed-fma-preintegration | 1 | 553 | 87.22% | 641 |
| A54-separable-texture-addresses-bounded-replay | 3 | 556 | 87.70% | 644 |
| A55-bound-arena-pointer-equality | 1 | 557 | 87.85% | 645 |
| A56-paired-terminal-vote | 2 | 559 | 88.17% | 647 |
| A57-checked-gathers-and-masked-scatter | 3 | 562 | 88.64% | 651 |
| A58-checked-fp32-trigonometry | 2 | 564 | 88.96% | 653 |
| A59-proven-early-return-and-ready-poll | 3 | 567 | 89.43% | 657 |
| A60-checked-virtual-issue-time | 3 | 570 | 89.91% | 663 |
| A61-reconverge-loop-latches | 1 | 571 | 90.06% | 664 |
| A62-bounded-index-loops | 3 | 574 | 90.54% | 667 |
| A63-warp-scoped-indirect-lds | 2 | 576 | 90.85% | 669 |
| A64-recursive-interval-oracle | 1 | 577 | 91.01% | 672 |
| A65-guarded-static-loops | 3 | 580 | 91.48% | 675 |
| A66-runtime-texture-coordinates | 3 | 583 | 91.96% | 678 |
| A67-nested-masked-merge | 2 | 585 | 92.27% | 680 |
| A68-bounded-early-exit-rays | 4 | 589 | 92.90% | 684 |
| A69-checked-vector-scatter | 2 | 591 | 93.22% | 686 |
| A70-isolated-module-objects | 4 | 595 | 93.85% | 694 |
| A71-tagged-object-storage | 2 | 597 | 94.16% | 698 |
| A72-audited-warp-atomics | 6 | 603 | 95.11% | 704 |
| A73-dynamic-warp-partitions | 4 | 607 | 95.74% | 708 |
| A74-single-cta-grid-sync | 1 | 608 | 95.90% | 709 |
| A75-guarded-strided-copy-loops | 2 | 610 | 96.21% | 711 |
| A76-checked-snapshot-updates | 1 | 611 | 96.37% | 713 |
| A77-split-buffer-bitonic-exchange | 1 | 612 | 96.53% | 714 |
| A78-reconverged-register-tiles | 1 | 613 | 96.69% | 715 |
| A79-checked-module-publication | 1 | 614 | 96.85% | 718 |
| A80-segmented-LDS-and-constant-gathers | 1 | 615 | 97.00% | 719 |
| A81-guarded-convergence | 2 | 617 | 97.32% | 721 |
| A82-guarded-tiled-compaction | 1 | 618 | 97.48% | 725 |
| A83-checked-branch-profiles | 4 | 622 | 98.11% | 729 |
| A84-proven-staging-elimination | 9 | 631 | 99.53% | 738 |
| A85-audited-split-barriers | 2 | 633 | 99.84% | 743 |
| A86-bound-arena-addresses | 1 | 634 | 100.00% | 744 |

## General compilation and reduction controls

This report preserves the 33-entry baseline. The [general compilation campaign](amd-general-coverage.md) measures subsequent gains separately.

Both targets accepted the same entries. All 634 passed the PTX frontend.
Each row enables the preceding stages. The baseline reproduces the original
four-pointer tensor path. The earlier pointwise API required builder provenance
and could not compile imported PTX through that API.

| Enabled through | Verified HSACOs | Coverage | Computational | Return only | CPU and decoded output agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 0 | 0.00% | 0 | 0 | 0 |
| P4 general compiler | 30 | 4.73% | 20 | 10 | 30 |
| P5 parallel operations | 33 | 5.21% | 23 | 10 | 33 |
| P6 tensor tiles | 33 | 5.21% | 23 | 10 | 33 |
| Plus fixed launches, default KIR semantics | 174 | 27.44% | 164 | 10 | 174 |
| Plus checked rendezvous | 186 | 29.34% | 176 | 10 | 186 |
| Plus explicit zero-fill cases | 286 | 45.11% | 276 | 10 | 286 |

Coverage counts complete entries once per target. The first four rows
measure general compilation. The scanner uses 64 logical threads, up to two blocks
and two scalar settings to exercise bounds checks. It compares all bytes
of disjoint buffers. The Python replay additionally checks all 33 general
entries at the original fixture sizes with independent expected outputs.
The seven standalone tensor examples are separate from the denominator.
No row measures hardware correctness or speed.

### Fixed-launch reductions

The last three rows add named fixtures from
[check_samples.py](../benchmarks/cuda/check_samples.py). They require a
specific launch and scalar arguments. Each accepted entry must pass every
fixture for that entry, including checks against the independent sum and
the CPU interpreter. The driver reports overlaps and counts each entry once.

| Fixture family | Passing launches | New entries |
| --- | ---: | ---: |
| Standard reductions | 95/95 | 95 |
| Cooperative reductions | 18/18 | 18 |
| Fence reductions | 50/50 | 40 |
| Explicit zero-fill reductions | 100/100 | 100 |

The first three families contain 153 distinct entries across 163 launches.
All 153 entries pass. Ten fence entries have two fixtures each.

Twelve cooperative entries require an audited warp rendezvous. The full
replay checks both uniform and nonuniform inputs. Before compiling, the
CLI runs the original KIR and checks the election, partial writes, ownership
and release. The rewrite replaces the audited handshake with barriers.
It uses only block positions and SSA definitions. Re-audit for every new
input. The AMD instructions still calculate every partial and final sum.

Twenty entries require the `serialized_ticket` schedule on at least one
fixture. For an isolated two-CTA launch, one physical workgroup executes
both logical CTAs in order with separate LDS slices. The compiler checks
for a converged fence, one counter increment per CTA, publication through
a shared flag and a final reset. Only the last CTA may consume both partial
outputs. The private four-byte module counter must start at zero. This
schedule makes no claim about concurrent grid-wide atomics or performance.

The final family uses the existing [KIR shuffle policy](kir-spec.md#44-barriers-warp-collectives-and-opaque-intrinsics).
All 100 default controls agree with KIR and **fail** the independent sum.
KIR normally returns the caller's bits for a missing source. The opt-in
case sets `"inactive_shuffle_down": "zero"` for absent in-segment sources.
A source outside the segment still returns the caller's bits. These cases
measure an explicit algorithm choice. They cannot establish default CUDA
compatibility.

### Earlier verification

The offline verification pass also assembled all seven standalone PTX
fixtures with CUDA 13.1 `ptxas --gpu-name sm_80` in OrbStack. LLVM 23.1.5
read the ELF metadata and disassembled 44 objects per target without
warnings or unknown instructions. These were the 33 accepted CUDA entries,
seven standalone tiles, and the vector add, SAXPY, logical warp and shared
reverse KIR examples. The arithmetic tests use exactly representable inputs
and check unsigned wraparound. Hardware rounding remains unqualified.

## Compile, inspect and evaluate

```sh
bin=target/release/fabimacptx
"$bin" amd compile examples/kir/saxpy.kir --case examples/kir/saxpy.case.json \
  --target gfx942 --out target/saxpy.hsaco
"$bin" amd eval examples/kir/logical_warps.kir --case examples/kir/logical_warps.case.json
"$bin" amd disasm examples/ptx/tensor_mma_k32.ptx --entry tensor_mma
"$bin" amd coverage examples/ptx --target gfx950
"$bin" amd eval examples/kir/partial_down.kir --specialize \
  --case examples/kir/partial_down.case.json --target gfx942
```

The default target is `gfx950`. Use `--entry` for a named kernel and
`--block-x` for a logical width when no case is supplied. The general
path defaults to 64. Cases supply the logical shape. A tensor tile always
uses one logical warp of 32 threads on one physical wave of 64.
`compile` specializes the shape. Only `eval` checks the actual buffers and
outputs. Do not launch an object based on a scanner result alone.

### Opt-in branch profiling

Use `amd eval --profile-branches --case FILE` for one branching warp.
The four eigenvalue bisection fixtures select this mode before compilation.
A training run on private buffers records only per-lane block IDs and
taken edges. It supplies no computed outputs, operands or memory addresses
to code generation. The AMD program recomputes dynamic conditions and
checks the recorded path. A different edge rejects the launch without
writeback or a fallback. The reference run and independent fixture checks
remain mandatory for coverage. A regression changes payload values both
within the same path and across a path boundary. Profiled entries are
reported separately because training runs the interpreter.

### Audited split barriers

Use `amd eval --collective-split --case FILE` for the two asynchronous
matrix copies and the normalization kernel. This evaluation-only mode
audits the original KIR on private memory for each input. It checks the
arrival and poll sequence, participating lanes and shared counter accesses
before replacing the handshake with full barriers. The 288-thread pipeline
also checks the producer and consumer roles. The compiler serializes
known increments of one initialized shared counter in lane order and
retains a single physical writer. It preserves ownership checks across
the CTA fence.

The audit supplies no output data to code generation. Timeouts on the
verified path are dead. Timer values stay undefined in the rewritten
program, so a live dependency on them cannot produce a normal result.
The decoded AMD program recomputes the outputs. A separate reference
run still executes the original KIR. This measures the audited schedules
and says nothing about wall-clock progress on hardware.

### Launch specialization

Use `--specialize --case FILE` with `compile`, `disasm` or `eval`. Rust callers
can use `AmdCompiler::compile_general_for_launch` with verified KIR, launch
dimensions, packed arguments and buffer ranges. Bind case-specific KIR
semantics with `CaseSpec::bind_kernel` when using a JSON fixture.

The compiler evaluates indices and branch conditions per logical thread
and unrolls bounded loops. Short data-dependent branches can use masked
loads and stores with register selects at the join. The pass rejects
unresolved addressing, conflicting accesses, unsupported synchronization
and out-of-bounds transfers. It models up to 4,096 logical threads and
1,024 per block. Larger one-dimensional grids can use up to 65,536 threads
when the compiler proves the workgroup index only contributes to affine
addresses. It emits one workgroup body, derives offsets from the hardware
group ID and checks bounds and conflicts across every group.

Launches of at most 64 threads allow 512 visits
per basic block. Larger launches allow 128. The instruction budget accounts
for physical waves. Divide 33,554,432 lane steps by the physical thread
count and clamp the result to 16,384 through 196,608 emitted steps.
Identical values across lanes share storage with a separate mask tracking
which lanes actually defined the value. A straight-line loop latch completes
before the next iteration starts, preserving full participation at barriers.
Ordinary traversal allows 12 million lane operations in total. For
wide loop joins the compiler merges live FP32 columns into one VGPR each
and shares the selection predicates. This bounds register lifetime as
lanes retire from triangular computations such as binomial pricing.

For data-dependent loops, native predicates preserve each lane's exit
arguments and disable further memory operations for finished lanes. A
single-latch loop can run up to 32 iterations. Ray-marching loops can
run up to 64 rounds with several early exits per round. Unfinished lanes
fail the dispatch before the simulator publishes outputs. A runtime
guard can also enclose a loop with launch-known edges. In a single
converged warp, all preceding reads complete before guarded updates.
The Mandelbrot cases depend on this ordering and exclusive buffers.
Guarded strided copies can repeat up to 32 times inside an arm. The
compiler retains buffer provenance when adding displacements to wide
indices. An invalid tail address faults only if its lane executes that
transfer. No partial result is published after a fault.

Split-buffer accesses use a separate execution mask per allocation.
One physical wave can release global ownership after a complete CTA
barrier when all outstanding transfers have drained. A module publication
can elect one writer for a replicated 64-bit store after checking that
every lane agrees. Runtime constant-table gathers check address width,
alignment and extent. A conditional best-so-far result carries a validity
bit until a consumer requires its value.

For the conjugate-gradient fixtures the machine program tests both
entry and convergence after one pass. A zero-trip or multi-pass launch
fails validation. Tiled compaction checks entry into the synchronized
full-tile path and audits all output stores, including the direct tail.
Neither optimization reads the expected result.

Native LDS transfers cover bytes, halfwords, words and vectors split into
words. Direct transfers support up to 64 KiB per group, allocated in 8 KiB
pages. The compiler checks the extent of the entire initialization prologue,
including padded lanes. Async copies issue global loads and
publish to LDS at the matching wait. Reads before publication fail. A barrier
can cover a subset of whole blocks. Byte-level access tracking rejects
cross-lane conflicts, even between different transfer sizes. A shared bound
can drive control flow when an unconditional store proves every byte came
from launch constants. Volatile instructions still execute.
For segmented barriers within one physical wave, a decoded ownership
check propagates writes only to named participants. A subsequent store
can reuse storage once the whole published segment has drained its
reads. The check rejects an overwrite from a partial set of lanes.

Returning shared increments use DS_ADD_RTN_U32. The decoded LDS audit
rejects simultaneous claims on the same word within a wave and checks
visibility between waves. A masked warp can compute partitions with
match, ballot and active-mask operations. Each participant checks that
its named peers are present and agree on the same mask before using a
shuffle or integer reduction. Elected updates require disjoint addresses.

A scalar used as an absolute global address can refer to an interior word
of an already bound arena allocation when there is no static global image.
The binding retains the allocation identity, extent and exact arguments.
An out-of-range address cannot create another binding.

For single-CTA grid synchronization, bind the environment pointer to the
separate eight-byte sync allocation. Lane zero performs the release update
and acquire read with exclusive access. This does not implement grid-wide
synchronization between concurrently resident workgroups.

Keep the program with its launch case. `required_grid` gives the exact grid.
For a padded block with a barrier, the compiler masks individual memory
operations and restores all physical lanes before the barrier. Logical
votes use the participating bits from each 32-lane half of the wave.

Two independent 32-thread blocks can share a wave for a terminal
conditional update (`paired_terminal_vote`). Ballots count the participants
in each half. One elected lane combines integer increments or applies a
common byte value if any participant requested it. This requires an
isolated destination and exclusive buffer ownership.

`proven_no_effect` identifies three launches where scalar predicates bypass
the entire effectful path. These include two successful assertions and a
zero-trip increment. Four other fixtures execute the increment loop.
`checked_ready_poll` executes the volatile load and rejects an initially
unset flag. It cannot wait for another agent.

`checked_virtual_clock` counts KIR operations including terminators for one
converged warp. A native counter advances for every issued step. A mismatch
sets a lane fault. Evaluation checks the reference interpreter's issue count
and the corpus checks independent loop counts for six timer launches. The
timeout path requires an exclusive polling word that stays zero. These
three fixed-launch entries measure virtual time only.

Use `physical_grid_x` for the actual group count and check
`requires_zero_counter`. Workgroups round the block volume up to
a multiple of 64. The device ABI uses one pointer per distinct allocation
in pointer-field order followed by any static constant and global images.
Use `compile_with_relocations` for aggregate or aliased parameters and
`simulate_with_static` for read-only module data. The Rust simulator checks
packed arguments and buffer extents on reuse.

- For `requires_index_check`, run `Program::validate_indices` on the current
  arena before each dispatch. Keep index chains immutable. The check rejects
  overflowing or out-of-range word offsets and duplicate scatter destinations.
  The HSACO loads the indices itself. Evaluation validates automatically.
  A lane may update its own direct index after loading it. Pointer equality
  uses the bound KIR arena offsets before relocation.
- For computed or masked indices, device code checks the full unsigned
  index before scaling. Only active lanes can fault. When
  `requires_scatter_audit` is set, decoded execution checks the actual
  addresses of all active scatter stores across the grid. Repeated
  destinations fail except for an isolated single-warp snapshot update.
  That path requires every read before every write to the aliased array.
  Duplicate writes must come from separate instructions and store identical
  words. A conflict rejects the launch before publication. Vector scatters check
  alignment and the high address bits once, then validate each 32-bit
  transfer. A fault in any component discards the entire dispatch.
- For `requires_exclusive_buffers`, exclude other host and device accesses
  during execution. Single-owner atomics use regular loads and stores after
  proving no peer can race. This includes integer min, max, exchange,
  CAS, wrapping increment and decrement, and bitwise updates. A CAS retry can disappear only when its expected
  value is the current load and the retry predicate is provably false.
  A terminal relaxed addition with unused return can combine constant
  integer contributions by bin or accumulate a single wave of FP32 values
  in lane order. This does not qualify concurrent system-scope atomics.

- Dynamic private arrays can use disjoint per-thread LDS slices in
  single-wave groups. Runtime bounds and alignment checks precede address
  narrowing. Statically indexed local arrays keep their register layout.
- `requires_lds_audit` restricts runtime-indexed CTA arrays to the checked
  simulator. Decoded accesses must satisfy per-byte ownership across all
  waves until the next CTA barrier. A full logical warp barrier orders
  lanes within that warp only. When a branch selects whole workgroups,
  the simulator advances visibility only for those groups. Conflicts
  invalidate the dispatch.
- If `Program::fault_bytes()` is nonzero, a conditional trap can retire
  lanes. The last device argument points to per-lane fault words. The
  simulator checks every word before publishing any writes to the caller.
  Raw export is disabled for this ABI.
- For shared histograms the compiler bounds the bin addresses and emits
  native LDS atomic adds with unused return values. A block barrier separates
  the atomic phase from ordinary accesses.

Use `simulate_with_module` to retrieve global writes. The CLI compares the
entire module image and the decoded print records against KIR. For an
isolated launch with an empty log, each statically known print reservation
gets a distinct record slot in issue order. One lane writes the final count.
The corpus driver also compares messages with the sample's expected text.

For single-thread device objects, the CLI resolves module allocations
referenced indirectly through sibling entries. The simulator checks the
complete module image against KIR after execution. Native code distinguishes
tagged shared pointers from module offsets, checks alignment and extent and
rejects other address spaces. The object fixtures exercise allocation,
virtual calls, updates and deletion with exclusive ownership. They do
not qualify concurrent allocation.

[Additional expectations](../benchmarks/amd/expectations.py) cover two graph
counters, a sine wave, Monte Carlo points, three Fourier kernels, transfer
function preintegration and virtual timers whose original smoke tests
only compared backends. For interval Newton, a rational arithmetic
reference rounds interval bounds outward and checks the count, both
endpoints of every solution and unused words in the 4 MiB output.
The report pins these expectations separately from the original inputs.

For typed textures and surfaces, `compile_with_descriptors` also binds the
four-word image header. Coordinates derived from the launch can be resolved
before dispatch. For runtime coordinates the GPU computes offsets, applies
normalization and clamps each axis to the edge of the image. Nonfinite
floating-point coordinates trigger a lane fault. Pixel loads and linear
filtering run as AMD instructions.
A small FIFO reuses unguarded texture loads before any writes to the
allocation. Edge addressing can use separate row and column tables after
checking every coordinate. Changing a header requires recompilation. Pixel values can vary between runs.
A bindless level lookup supports one packed mipmap. The host checks its
level directory and headers, and device code checks the full 64-bit handle
against the expected arena offset. A mismatch fails the dispatch.
For FP32 division the compiler emits a binary64 reciprocal, a multiply and
two fused operations to correct the residual before conversion. Tests
cover 256 operand pairs including signed zeros, NaNs and subnormal values.
For FP64 division the straight-line compiler emits 54 steps of restoring
integer division, including a guard bit and the residual for rounding.
FP32 addition toward zero uses the residual of an ordered addition to
correct results rounded away from zero. Directed FP32 FMA uses an exact
binary64 product and a residual to decide whether to step down. Packed
half FMA preserves the residual with round-to-odd before narrowing.
Sine and cosine reduce FP32 arguments by multiples of π/2 and evaluate
polynomials in binary64. Finite magnitudes above 2²⁰ fault the launch.

A 512-pair binary64 test compares the decoded output against both KIR and host FP64,
including subnormal ties, signed zeros, infinities and canonical NaNs.
This prioritizes correctness and consumes a substantial instruction budget.

The decoder uses host arithmetic for reciprocal, square root, reciprocal
square root, logarithm and exponential instructions. Device rounding still needs
hardware validation.

A standalone HSACO lacks these host checks. Recompile for changed scalar
arguments, buffer layout or launch dimensions.

## Current compiler boundary

- **P4** tracks buffer provenance through SSA block arguments and converts
  scalar operations to virtual registers. Linear scan recycles registers
  after last use. The allocator reserves v0 through v3 and can use
  v4 through v255. It supports word arrays, wrapping integer operations,
  selected FP32 and FP64 arithmetic, guards, branch joins and statically bounded
  loops. General compilation rejects excessive register pressure and
  dynamic backedges. Fixed launches support the bounded cases above.
  Guarded global transfers save and restore EXEC around each word. FP64
  operations use aligned register pairs and eight-byte indexing.
  Use `AmdCompiler::compile_general` for the one-dimensional Rust API.
- **P5** maps logical warp operations to wave64 halves. Converged full warps
  support votes, segmented shuffles and integer reductions. A shared array
  written once per thread, synchronized and read by thread or reverse index
  uses lane exchange within a wave and padded LDS across full waves through
  512 threads. Divergent barriers and partial participation masks are rejected.
- **P6** proves the complete load, fragment, accumulator and store sequence
  for [standalone CUDA tiles](amd-backend.md#cuda-tensor-core-tiles).
  Up to eight matching panels can feed the same accumulator. Five complete CUDA
  Samples kernels pass with this direct tile schedule. The compiler tracks fragments
  from global loads through all panels and the scaled output store. One
  physical wave serializes independent tiles. FP16, BF16, TF32 and FP64
  use MFMA, and U8 uses packed dot products. Nine more kernels use the
  staged schedule below.

The general ABI treats 64-bit parameters as disjoint global pointers and
32-bit parameters as scalars. Use the reported physical block width and
grid bound. The simulator checks alignment, per-buffer bounds, read-only
inputs and guards. Physical padding lanes and returned lanes cannot write
memory. A local thread index restricts the grid to one workgroup.

### Staged matrix kernels

Nine GEMMs request 96 KiB of shared storage. The compiler tracks the
global source of every staged word, including vector components and
asynchronous copies. It rejects missing waits, reads before publication,
unordered writes, input and output aliasing, repeated output components
and inconsistent strides. Every fragment must fit the same 8 × 8 tile grid
and panel sequence. Only then can the compiler load panels directly from
global memory and omit the shared allocation.

The `direct_matrix_panels` schedule maps one 256-thread logical block to
64 workgroups of one wave64 each. Each group starts with scaled C, accumulates
the panels in order and applies the final scale. This path allows up to
128 million lane operations and 16 million stored cells during compilation.
The [independent fixtures](../benchmarks/cuda/tensor_gemm.py) check one
complete 128 × 128 output tile (64 × 64 for FP64), including row padding,
at the original K depth of 4,096 or 8,192. They do not execute the full grid.

## Beyond the pinned launches

The general scan records the first rejection for each kernel. With FP64
constants admitted, 163 entries reach a divergent join, 94 stop at one
unsigned 64-bit conversion, 81 at static storage or parameter size and 74
at argument types. These counts include entries that pass with fixed
launches. Prioritize reusable runtime loops, nested control flow, wider
address expressions and synchronization for the remaining reductions.
