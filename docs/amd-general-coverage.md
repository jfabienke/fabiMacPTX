# Reusable AMD compilation

Both gfx942 and gfx950 compile **634/634 pinned CUDA Samples entries**
and pass **744/744 decoded launches per target** offline. The
[original replay](amd-cuda-coverage.md) counted 33 entries in its general
compiler, including 10 minimal exits. The remaining 601 now compile through
the reusable ABI. Of all entries, 534 (84.23%) use default KIR semantics.
The other 100 explicitly zero-fill inactive shuffle-down sources.

The result covers this corpus and these launch contracts. It establishes
neither general CUDA compatibility nor hardware qualification.

The [corrected MI350X hardware replay](../benchmarks/amd/mi300x/results/mi350x-corpus-corrected-2026-12-20/README.md)
passed all 744 cases and 634 entries in two sweeps on gfx950. The 27
cases with discrepancies in the [original run](../benchmarks/amd/mi300x/results/mi350x-corpus-2026-12-20/README.md)
also passed 100 additional repetitions each.

The [per-pass compiler measurements](../benchmarks/amd/mi300x/results/gfx950-optimization-2026-12-21/README.md)
track static code size, register counts, waits and compilation time for nine
changes after that hardware run. The updated gfx950 binaries await replay
on an MI350X.

The [P1 comparison](../benchmarks/amd/mi300x/results/gfx950-p1-2026-12-21/README.md)
adds seven separately measured changes. It reduces static instruction count
by another 14.29% on gfx950 while retaining full offline coverage on both
targets. Physical validation of the P1 builds is pending.

The [P2 memory scheduling report](../benchmarks/amd/mi300x/results/gfx950-p2-2026-12-21/README.md)
tracks seven more steps on the same fixtures, including spill transfers
and independent arithmetic before VMEM waits. P2 removes 3.72% of static
waits from P1.7. Its MI350X replay is pending.

The [P3 report](../benchmarks/amd/mi300x/results/gfx950-p3-2026-12-21/README.md)
measures three-input logic, address arithmetic and load scheduling.
Static instructions fell 5.51% relative to P2.7. All 4,502 fewer waits
came from two LargeKernelParameter entries. MI350X timing is pending.

## Measurement

Each row applies separately to gfx942 and gfx950. An entry counts only when
all its pinned launches pass verified HSACO emission, decoding, execution,
KIR CPU comparison and the independent fixture checks. The CPU executes as
a reference after compilation. The fixtures include multiple launches for
some entries. Passing a fixture does not establish correctness for all inputs.

The runner also starts a fresh `amd compile` process with no case or input
stream for every launch. It passes only the source entry, target, compiler
route, block shape and shuffle policy. The complete HSACO's FNV-1a
fingerprint, code size and schedule must match the evaluation process.
Across 653 distinct entry, shape and policy combinations per target,
repeated combinations must retain one fingerprint. This is a reproducibility
check. The Rust reuse tests also exercise a single in-memory artifact with
changed arguments, grids, strides and allocation offsets.

| Step | Added | Entries / 634 | Coverage | Launches / 744 | Default | Shuffle zero-fill |
|---|---:|---:|---:|---:|---:|---:|
| G01 runtime arguments and addresses | 288 | 321 | 50.63% | 343 | 248 | 73 |
| G02 isolated runtime loops | 42 | 363 | 57.26% | 385 | 263 | 100 |
| G03 runtime grid coordinates | 12 | 375 | 59.15% | 398 | 275 | 100 |
| G04 runtime printf reservations | 14 | 389 | 61.36% | 417 | 289 | 100 |
| G05 runtime images and integer ops | 38 | 427 | 67.35% | 464 | 327 | 100 |
| G06 checked shared addresses | 3 | 430 | 67.82% | 467 | 330 | 100 |
| G07 global atomics and fences | 13 | 443 | 69.87% | 485 | 343 | 100 |
| G08 wide conversions and acquire | 6 | 449 | 70.82% | 492 | 349 | 100 |
| G09 statically counted inner loops and traps | 12 | 461 | 72.71% | 506 | 361 | 100 |
| G10 conditional barriers and reconvergence | 17 | 478 | 75.39% | 523 | 378 | 100 |
| G11 ordered dispatch and conditional warps | 22 | 500 | 78.86% | 555 | 400 | 100 |
| G12 partial warps and volatile memory | 8 | 508 | 80.13% | 563 | 408 | 100 |
| G13 topology checked warp elections | 12 | 520 | 82.02% | 587 | 420 | 100 |
| G14 runtime virtual clocks | 3 | 523 | 82.49% | 593 | 423 | 100 |
| G15 nested loops and budgeted unrolling | 11 | 534 | 84.23% | 611 | 434 | 100 |
| G16 grid service arguments | 1 | 535 | 84.38% | 612 | 435 | 100 |
| G17 predicated cyclic joins | 4 | 539 | 85.02% | 616 | 439 | 100 |
| G18 register controlled shuffles | 8 | 547 | 86.28% | 625 | 447 | 100 |
| G19 partitioned ballots and shuffles | 7 | 554 | 87.38% | 632 | 454 | 100 |
| G20 mip and cube samplers | 2 | 556 | 87.70% | 637 | 456 | 100 |
| G21 native countdowns | 8 | 564 | 88.96% | 645 | 464 | 100 |
| G22 wide atomics and loop invariants | 8 | 572 | 90.22% | 659 | 472 | 100 |
| G23 eager async transfers and wave ordering | 8 | 580 | 91.48% | 667 | 480 | 100 |
| G24 cyclic SSA regions | 13 | 593 | 93.53% | 687 | 493 | 100 |
| G25 tagged memory and module stores | 3 | 596 | 94.01% | 694 | 496 | 100 |
| G26 dense warp matrix | 5 | 601 | 94.79% | 700 | 501 | 100 |
| G27 overlaid loop parameters | 5 | 606 | 95.58% | 707 | 506 | 100 |
| G28 LDS atomics validity and register spills | 3 | 609 | 96.06% | 710 | 509 | 100 |
| G29 CTA votes and VMEM spills | 10 | 619 | 97.63% | 720 | 519 | 100 |
| G30 predicates, extended loops and split counters | 5 | 624 | 98.42% | 730 | 524 | 100 |
| G31 symbolic staged GEMM | 6 | 630 | 99.37% | 736 | 530 | 100 |
| G32 packed GEMM runtime ABI | 3 | 633 | 99.84% | 739 | 533 | 100 |
| G33 directed FP64 and uniform control flow | 1 | 634 | 100.00% | 744 | 534 | 100 |

The [ledger](../benchmarks/amd/general.json) lists each newly admitted entry
and the latest first error per remaining entry. Shuffle zero-fill is an
explicit change in the semantics of inactive shuffle-down sources. Its
column is included in the entry total. These are offline results only.

## Compiler contract

The original scan selects the existing general compiler for its supported
kernels. Other kernels use `amd_codegen::general::compile_reusable`. There
is no retry with specialized compilation. Both paths use a fixed logical
block shape. The reusable compiler accepts a verified kernel, target and
block shape. It has no case, allocation list, parameter values or execution
trace. The same object accepts new grid sizes, argument bytes and buffer
placements within its dispatch contract.

Each workgroup uses a flattened ID. The runtime supplies grid
dimensions, parameter and constant buffers, a linear global arena, and fault
storage. Decoded dispatch checks actual accesses against the bound regions
and rejects conflicting ordinary accesses. Faults prevent host writeback.
The arena must be exclusive to the dispatch. For strongly ordered global
accesses, the runtime submits one group at a time with a runtime group ID.
All submissions reuse one object. No throughput claim follows from this
serial schedule. The simulator tests one legal serialization of contending
atomics. It cannot certify hardware ordering. For one group consisting of
one physical wave, a decoded `vmcnt(0)` orders successive global transfers.
The audit still rejects conflicting stores in a single instruction.

## Native instruction paths

- Cyclic control flow uses per-lane masks and bounded scalar countdowns.
  A sweep processes forward edges in block order. Each lane can take at
  most one backedge per sweep, so mutually exclusive edge arguments can
  share registers. The verifier checks the branch displacement, nested
  counters and work bound. Exhaustion rejects the dispatch.
- Full-width async copies use eager completion. Generic pointer tags
  select guarded global, shared or private accesses for supported kernels.
  Private frames use workgroup LDS. Spills can use LDS or a separate
  dispatch allocation capped at 256 MiB.
- Split arrival counters use masked LDS atomics, wave synchronization
  and per-lane virtual issue counts for polling backoff. Physical timing
  and concurrent hardware progress remain untested.
- Large single-thread graphs store the current block and edge arguments
  in LDS. Native branches skip inactive blocks through a maximum of
  128 sweeps. The verifier checks forward skips, relay targets and the
  countdown. Directed FP64 add and multiply temporarily set the CDNA
  rounding field. Restoring division rounds from its guard and sticky bits.
  The interval-Newton kernel has 456 blocks and produces 1,140,772 bytes
  of machine code on each target. All five fixtures use one logical
  thread and the same selector value. Other selector paths are untested.
- Dense matrix instructions use logical 32-lane register exchanges and
  ascending-K arithmetic. This preserves the KIR accumulation order.
- Nine staged GEMMs use symbolic tile coordinates. The compiler checks
  the provenance of shared words and matches 64 output tiles to one
  wave program. Runtime dispatch rebases four matrix pointers
  for each logical panel. The output must be disjoint from all inputs.
  Native code computes the scale quotient.
  This schedule requires a 256-thread logical block, fixed pitches from
  KIR and a grid-stride loop with invariant inputs. The pinned cases
  cover one physical CTA and a larger logical grid stride. They do not
  measure full-matrix throughput or establish MFMA accuracy for all data.

Loops have work and iteration limits, and the compiler can reject excessive
register pressure. LDS, printf and image operations have additional bounds.
The CLI disables raw export for the checked ABI. Hardware execution and
HIP compatibility require separate qualification.

## Reproduce

```sh
cargo build --offline --release -p fabimacptx-cli
target/release/fabimacptx amd compile examples/kir/saxpy.kir --reusable --block-x 32 --target gfx950
cargo test --offline -p amd-codegen --test reusable --test warp_tiles
python3 -B benchmarks/amd/general.py target/cuda-corpus
python3 -B benchmarks/amd/check_panel_reuse.py target/cuda-corpus --target gfx942
python3 -B benchmarks/amd/check_panel_reuse.py target/cuda-corpus --target gfx950
python3 -B benchmarks/amd/corpus.py target/cuda-corpus
```

Use the pinned corpus from the original replay. The runner checks fixture
identity and supplemental expectations, requires target agreement, and
writes launch results to `target/amd-general.jsonl`. Use `--record STEP`
only for a measured increase with no lost entries. To compile without a
case, use `--block X,Y,Z` for multidimensional blocks and
`--zero-inactive-down` only when the explicit shuffle policy is intended.

The separate panel test shifts the input allocations by 512 bytes, changes
the grid stride, zeros A and sets alpha to 4 and beta to 8. It checks
the entire output against 8C with zero padding, compares with KIR and
checks the original HSACO fingerprint. These extra launches are excluded
from the 744-launch denominator.
