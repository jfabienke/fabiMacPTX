# CUDA workload coverage

**634 of 634 entries (100%)** lower to verified KIR without opaque
operations, emit Tier-1 and G13 binaries, and pass offline Direct IOGPU
preflight. The [execution measurements](#mitigation-results) cover 317
entries in simulation (50%) and five on hardware (0.79%).

The [history](results/coverage.json) tracks 634 entries in [136 PTX modules](samples.txt)
built from [NVIDIA CUDA Samples](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878).
Each percentage uses the same denominator. Each entry counts once per file,
including repeated samples and seven emitted entries named `EmptyKernel`.

<!-- coverage-table -->
| Step | Verified KIR | Without opaque ops | G13 O2 | Change (pp) |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 600 (94.64%) | 533 (84.07%) | 28 (4.42%) | — |
| Unsigned i32 GE guards | 600 (94.64%) | 533 (84.07%) | 32 (5.05%) | +0.63 |
| Wrapping i32 subtraction and negation | 600 (94.64%) | 533 (84.07%) | 33 (5.21%) | +0.16 |
| Constant i32 left shifts beyond 3 | 600 (94.64%) | 533 (84.07%) | 34 (5.36%) | +0.16 |
| Bit-exact f32 negation | 600 (94.64%) | 533 (84.07%) | 35 (5.52%) | +0.16 |
| Word logic, shifts, population count, bit reversal and min/max | 600 (94.64%) | 533 (84.07%) | 35 (5.52%) | +0.00 |
| Integer predicates, boolean logic and conditional select | 600 (94.64%) | 533 (84.07%) | 41 (6.47%) | +0.95 |
| Masked branches, parallel edge copies, loops and wide addresses | 600 (94.64%) | 533 (84.07%) | 52 (8.20%) | +1.74 |
| Launch grid dimensions in the uniform ABI | 600 (94.64%) | 533 (84.07%) | 52 (8.20%) | +0.00 |
| Shared memory and cooperative CTA barriers | 600 (94.64%) | 533 (84.07%) | 81 (12.78%) | +4.57 |
| SIMD shuffles, votes and masked integer reductions | 600 (94.64%) | 533 (84.07%) | 191 (30.13%) | +17.35 |
| Integer division, remainder, high multiply and 64-bit shifts and comparisons | 600 (94.64%) | 533 (84.07%) | 249 (39.27%) | +9.15 |
| Subword ALU, lane masks, leading zeros and 64-bit min/max | 600 (94.64%) | 533 (84.07%) | 279 (44.01%) | +4.73 |
| Software binary64 addition and subtraction with nearest-even rounding | 600 (94.64%) | 533 (84.07%) | 348 (54.89%) | +10.88 |
| Byte and halfword memory, packed vectors and narrow parameters | 600 (94.64%) | 533 (84.07%) | 371 (58.52%) | +3.63 |
| Integer-to-float conversions, binary32 widening, predicates and extrema | 600 (94.64%) | 533 (84.07%) | 380 (59.94%) | +1.42 |
| Crossing loop intervals with per-lane back edges | 600 (94.64%) | 533 (84.07%) | 382 (60.25%) | +0.32 |
| G13X relaxed global and shared 32-bit integer atomics | 600 (94.64%) | 533 (84.07%) | 389 (61.36%) | +1.10 |
| Module global and constant storage with independent arena bindings | 600 (94.64%) | 533 (84.07%) | 393 (61.99%) | +0.63 |
| CTA and G13X device fences with bounded atomic increment and decrement | 600 (94.64%) | 533 (84.07%) | 413 (65.14%) | +3.15 |
| Correctly rounded binary32 division and square root | 600 (94.64%) | 533 (84.07%) | 422 (66.56%) | +1.42 |
| Directed binary32 rounding and saturating integer conversions | 600 (94.64%) | 533 (84.07%) | 424 (66.88%) | +0.32 |
| Typed texture bindings and point or linear RGBA32 sampling in 1D through 3D | 600 (94.64%) | 581 (91.64%) | 451 (71.14%) | +4.26 |
| Wide multiply-add and negation, bitfield masks, inserts and bit search | 600 (94.64%) | 581 (91.64%) | 459 (72.40%) | +1.26 |
| G13 approximate binary32 exp2, log2 and reciprocal square root | 600 (94.64%) | 581 (91.64%) | 469 (73.97%) | +1.58 |
| Register-backed private arrays and 64-bit bitfield insertion | 600 (94.64%) | 581 (91.64%) | 469 (73.97%) | +0.00 |
| Exact binary64 products, signed and unsigned 64-bit inputs, and binary32 narrowing | 600 (94.64%) | 581 (91.64%) | 473 (74.61%) | +0.63 |
| Masked warp key matching, float saturation, FTZ division and bounded sleep hints | 600 (94.64%) | 581 (91.64%) | 492 (77.60%) | +3.00 |
| Cooperative-group scratch space, generic address tags and acquire/release accesses | 600 (94.64%) | 581 (91.64%) | 508 (80.13%) | +2.52 |
| Eager async copies with zero fill, unaligned sync and full address fallback | 600 (94.64%) | 581 (91.64%) | 515 (81.23%) | +1.10 |
| Device printf for static text and signed integer arguments with output verification | 610 (96.21%) | 591 (93.22%) | 524 (82.65%) | +1.42 |
| Warp synchronization and explicit device traps | 611 (96.37%) | 592 (93.38%) | 526 (82.97%) | +0.32 |
| Fenced volatile device transfers and generic global atomics | 611 (96.37%) | 592 (93.38%) | 528 (83.28%) | +0.32 |
| CTA barrier reductions with reserved shared scratch | 611 (96.37%) | 592 (93.38%) | 532 (83.91%) | +0.63 |
| Bound graph condition outputs for standalone kernels | 615 (97.00%) | 596 (94.01%) | 536 (84.54%) | +0.63 |
| Binary64 min, max and ordered or unordered comparisons | 615 (97.00%) | 596 (94.01%) | 538 (84.86%) | +0.32 |
| Fused binary64 multiply-add with full-precision cancellation | 615 (97.00%) | 596 (94.01%) | 544 (85.80%) | +0.95 |
| Indirect launch ABI for large and dynamically indexed parameter blocks | 615 (97.00%) | 596 (94.01%) | 551 (86.91%) | +1.10 |
| Serialized 64-bit integer and floating-point atomic adds | 615 (97.00%) | 596 (94.01%) | 558 (88.01%) | +1.10 |
| Layered 2D textures with discrete layer selection | 615 (97.00%) | 599 (94.48%) | 561 (88.49%) | +0.47 |
| Checked byte-addressed surface reads and writes | 621 (97.95%) | 605 (95.43%) | 564 (88.96%) | +0.47 |
| Direct integer-to-binary32 rounding and wide unsigned truncation | 621 (97.95%) | 605 (95.43%) | 567 (89.43%) | +0.47 |
| Binary64 division, square root and reciprocal square root | 621 (97.95%) | 605 (95.43%) | 571 (90.06%) | +0.63 |
| Packed unsigned byte differences for stereo disparity | 622 (98.11%) | 606 (95.58%) | 572 (90.22%) | +0.16 |
| M07 — Global f32 atomic add, 64-bit division, add.rz.f32 and trigonometry | 622 (98.11%) | 606 (95.58%) | 579 (91.32%) | +1.10 |
| M09 — Private dispatch atomics and ordered fences | 622 (98.11%) | 606 (95.58%) | 587 (92.59%) | +1.26 |
| M10 — IEEE half conversion and packed half arithmetic | 622 (98.11%) | 606 (95.58%) | 589 (92.90%) | +0.32 |
| M11 — Directed f32 FMA, FTZ operations and double rounding conversions | 622 (98.11%) | 606 (95.58%) | 592 (93.38%) | +0.47 |
| M12 — Logical KIR clocks for isolated timeout loops | 622 (98.11%) | 606 (95.58%) | 595 (93.85%) | +0.47 |
| M13 — Private frames for oversized local arrays and SSA spills | 622 (98.11%) | 606 (95.58%) | 598 (94.32%) | +0.47 |
| M14 — Per-CTA backing for oversized shared arrays | 622 (98.11%) | 606 (95.58%) | 606 (95.58%) | +1.26 |
| M15 — Cubemap faces and explicit mip levels | 622 (98.11%) | 608 (95.90%) | 608 (95.90%) | +0.32 |
| M16 — Warp matrix fragments and u8, FP16, BF16 and TF32 GEMM | 622 (98.11%) | 622 (98.11%) | 618 (97.48%) | +1.58 |
| M17 — FP64 GEMM and shared contraction bodies for unrolled WMMA | 622 (98.11%) | 622 (98.11%) | 622 (98.11%) | +0.63 |
| M18 — Split-phase CTA barriers, parity waits and async completion | 625 (98.58%) | 625 (98.58%) | 625 (98.58%) | +0.47 |
| M19 — Linked indirect calls, checked prototypes and host global bindings | 629 (99.21%) | 629 (99.21%) | 629 (99.21%) | +0.63 |
| M20 — Direct calls, bounded self-recursion and directed binary64 rounding | 630 (99.37%) | 630 (99.37%) | 630 (99.37%) | +0.16 |
| M21 — Device heap, function addresses and virtual dispatch | 634 (100.00%) | 634 (100.00%) | 634 (100.00%) | +0.63 |
| M22 — Single-CTA cooperative grid binding and normalization check | 634 (100.00%) | 634 (100.00%) | 634 (100.00%) | +0.00 |
<!-- /coverage-table -->

The scanner parses and verifies individual entries, so an unsupported sibling
cannot hide a working kernel. Verified KIR can contain opaque instructions.
The final column of counts requires both Tier-1 and silicon emission.
The scanner rejects any opaque success. As a sensitivity check, counting
each entry name once gives 613/613 (100%). All files with the same entry
name agree on the compilation stage in this snapshot.

## Reading the results

At 35/634 (5.52%), the frontend already produced verified KIR for 600
entries. The backend rejected 501 entries at SSA joins. Masked control
flow exposed the next requirements, especially shared storage, warp
exchanges and reductions. Many entries are template specializations, so
one implementation can change the result by several percentage points.

### Execution gaps

All 12 entries blocked at M17 now pass compilation, preflight and at least
one offline interpreter versus Tier-1 comparison. The [fixtures](check_samples.py)
use the original PTX modules with explicit bindings. Of the 317 entries without
passing simulation checks, 100 have [reproducible reduction mismatches](#partial-warp-reductions)
and 217 have no recorded execution check in this suite.
Only five corpus entries have gated hardware results.

| Sample | Entries | Offline evidence and limits |
| --- | ---: | --- |
| globalToShmemAsyncCopy | 2 | Both split-phase GEMMs match independently computed matrices. Copies complete eagerly. |
| simpleAWBarrier | 1 | One CTA normalizes both 64-element vectors and computes the FP64 norm. Multi-CTA grid synchronization remains unsupported. |
| FunctionPointers | 2 | Six Sobel cases exercise Sobel, box and threshold callbacks with known pixel values. |
| interval | 1 | Three input intervals select the recursive Newton solver. Interpreter agreement alone cannot establish root completeness. |
| newdelete | 6 | Independent fixtures check construction, push, pop, destruction and two shared placement variants. Four fixtures check the entire heap. No persistent cross-launch heap is assumed. |

## Mitigation results

The [per-step record](results/mitigations.json) uses the same 634 file and
entry pairs at O2. M08 changed eligibility only and appears in this table.
The scanner uses synthetic addresses,
placeholder arguments and a 32-thread block with the actual slot and submission
verifiers. Eligibility checks the binary and bindings. It cannot establish
the safety, correctness or progress of a particular launch.

| Step | Emitted | Eligible | Eligible change (pp) | Simulated | Cases | Median shader bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 572 (90.22%) | 31 (4.89%) | — | 157 (24.76%) | 166 | 6,921 |
| M01 | 572 (90.22%) | 61 (9.62%) | +4.73 | 157 (24.76%) | 166 | 6,923 |
| M02 | 572 (90.22%) | 488 (76.97%) | +67.35 | 157 (24.76%) | 166 | 6,923 |
| M03 | 572 (90.22%) | 564 (88.96%) | +11.99 | 157 (24.76%) | 166 | 6,923 |
| M04 | 572 (90.22%) | 564 (88.96%) | +0.00 | 157 (24.76%) | 166 | 6,906 |
| M05 | 572 (90.22%) | 564 (88.96%) | +0.00 | 157 (24.76%) | 166 | 4,970 |
| M06 | 572 (90.22%) | 564 (88.96%) | +0.00 | 162 (25.55%) | 171 | 4,970 |
| M07 | 579 (91.32%) | 571 (90.06%) | +1.10 | 169 (26.66%) | 178 | 4,970 |
| M08 | 579 (91.32%) | 579 (91.32%) | +1.26 | 170 (26.81%) | 179 | 4,970 |
| M09 | 587 (92.59%) | 587 (92.59%) | +1.26 | 177 (27.92%) | 186 | 4,970 |
| M10 | 589 (92.90%) | 589 (92.90%) | +0.32 | 179 (28.23%) | 188 | 4,970 |
| M11 | 592 (93.38%) | 592 (93.38%) | +0.47 | 182 (28.71%) | 191 | 4,970 |
| M12 | 595 (93.85%) | 595 (93.85%) | +0.47 | 185 (29.18%) | 194 | 4,970 |
| M13 | 598 (94.32%) | 598 (94.32%) | +0.47 | 185 (29.18%) | 194 | 4,970 |
| M14 | 606 (95.58%) | 606 (95.58%) | +1.26 | 185 (29.18%) | 194 | 5,026 |
| M15 | 608 (95.90%) | 608 (95.90%) | +0.32 | 187 (29.50%) | 198 | 5,124 |
| M16 | 618 (97.48%) | 618 (97.48%) | +1.58 | 191 (30.13%) | 202 | 5,390 |
| M17 | 622 (98.11%) | 622 (98.11%) | +0.63 | 192 (30.28%) | 203 | 5,422 |
| M18 | 625 (98.58%) | 625 (98.58%) | +0.47 | 194 (30.60%) | 205 | 5,488 |
| M19 | 629 (99.21%) | 629 (99.21%) | +0.63 | 196 (30.91%) | 211 | 5,518 |
| M20 | 630 (99.37%) | 630 (99.37%) | +0.16 | 197 (31.07%) | 214 | 5,527 |
| M21 | 634 (100.00%) | 634 (100.00%) | +0.63 | 203 (32.02%) | 220 | 5,570 |
| M22 | 634 (100.00%) | 634 (100.00%) | +0.00 | 204 (32.18%) | 221 | 5,570 |
| M23 | 634 (100.00%) | 634 (100.00%) | +0.00 | 204 (32.18%) | 221 | 5,570 |
| M24a | 634 (100.00%) | 634 (100.00%) | +0.00 | 240 (37.85%) | 267 | 5,570 |
| M24b | 634 (100.00%) | 634 (100.00%) | +0.00 | 252 (39.75%) | 279 | 5,570 |
| M24c | 634 (100.00%) | 634 (100.00%) | +0.00 | 270 (42.59%) | 298 | 5,570 |
| M24d | 634 (100.00%) | 634 (100.00%) | +0.00 | 295 (46.53%) | 325 | 5,570 |
| M24e | 634 (100.00%) | 634 (100.00%) | +0.00 | 305 (48.11%) | 335 | 5,570 |
| M24f | 634 (100.00%) | 634 (100.00%) | +0.00 | 317 (50.00%) | 347 | 5,570 |

- **M01** emits a terminal wait after masked reconvergence and for empty shaders.
- **M02** packs shaders at 256-byte boundaries in a checked, page-sized heap.
- **M03** binds [module storage](../../docs/kir-spec.md#61-standalone-g13-bindings),
  indirect arguments and atomic scratch. Eight shaders still contained traps at this step.
- **M04** sends pure ALU windows of up to 48 instructions through MIR scheduling,
  dead code elimination and scratch allocation. Masks, loops, waits and memory
  delimit windows. O0 preserves instruction order.
- **M05** shares constants, folds integer expressions and uses counted loops for
  division and square root. Median size fell 28.0% from M04. This measures
  space only. The largest M05 shader occupied 7,454,668 bytes.
- **M06** checks five hash-pinned pointwise launches on Mac13,2, build 26B131.
  Three files contain identical vector-add PTX. All five passed 16 timed
  replays each with zero mismatches, intact guards and zero recovery deltas.
  Hardware coverage is **5/634 (0.79%)**. Per-entry p50 ranged from 5,583
  to 8,584 ns. A separate single-lane [module probe](probe_module.py) passed
  five replays with 1,926 bytes of masked code, an indirect argument and a
  constant. A second five-replay run confirmed the stricter geometry checks.
  This probe contributes no corpus entries. See the [measurements](results/qualification.json).
- **M07** adds seven entries with [fixtures](check_samples.py) for DCT
  quantization, FFT processing, sine waves and Monte Carlo. The kernels
  exercise 64-bit division, global f32 atomic add, round-toward-zero addition
  and approximate trigonometry. These seven have only been tested offline.
- **M08** reports exceptions through a sticky status word in an isolated
  dispatch. The host rejects a fault before accepting results or timings.
- **M09** maps system scope to device scope for exclusively owned storage.
  Seven atomic fixtures exercise the restricted single-device contract.
- **M10** implements binary16 and packed half arithmetic. Two scalar-product
  kernels check packed accumulation with a partial final iteration.
- **M11** adds directed FMA and floating-point conversions. Fixtures cover
  both Asian option path generators and volume preintegration.
- **M12** checks timeout control flow with logical instruction ticks. The
  three fixtures provide no evidence about physical timers or GPU speed.
- **M13** spills SSA values and large local arrays into private lane frames.
- **M14** moves oversized shared arrays into per-CTA storage. M13 and M14
  have targeted Rust tests. Their eleven additional corpus entries have
  passed preflight only.
- **M15** checks six cubemap faces and explicit mip sampling at three LODs.
- **M16** implements warp-cooperative matrix operations with scalar
  arithmetic for u8, FP16, BF16 and TF32 inputs.
- **M17** adds FP64 and shares contraction bodies across unrolled operations.
  The largest FP16 shader shrank from 36,684,518 to 8,830,566 bytes.
  Five simple GEMMs passed against independently calculated matrices.
  The other nine tensor kernels passed preflight only. No tensor performance
  or NVIDIA numeric equivalence is inferred from these measurements.
- **M18** implements shared split-phase barriers with arrival tokens, parity
  waits and eager asynchronous copy completion.
- **M19** links indirect calls by prototype and accepts module global bindings.
  Two container entries compiled here and gained execution fixtures at M21.
- **M20** inlines direct calls, saves live values for bounded self-recursion
  and implements directed binary64 rounding for interval arithmetic.
- **M21** resolves function handles in vtables and implements checked,
  per-dispatch allocation and release.
- **M22** binds the cooperative grid pointer for a single CTA. The original
  normalization kernel traps without this binding. The [binding rules](../../docs/kir-spec.md#61-standalone-g13-bindings)
  describe the limits on calls, storage, and synchronization.

- **M23** records individual fixture identities and replay commands for all
  221 existing cases from 51 sample directories. CI checks the identities.
- **M24a** adds six cooperative reductions and 30 thread-fence entries.
  A ramp distinguishes the partial sums from two workgroups. Ten existing
  entries gained a second input. Simulation increased by 5.68 percentage points.
- **M24b** adds 12 alignedTypes entries from a 52nd directory, increasing
  simulation by 1.89 percentage points. All 261 elements and trailing
  sentinels must match. The aligned RGB32 kernel copies all four words.
- **M24c** adds eight tiled multiplications, eight copy or transpose variants
  and two Sobol kernels. The scanner reports 940 and 1,764 bytes of scratch
  per lane for Sobol32 and Sobol64. A new four-warp TF32 case exercises
  multiple tiles in an already covered kernel.
- **M24d** adds 25 vector and memory kernels. Five inactive tail lanes retain
  sentinels in the guarded vector cases. Paired checks exercise both outputs
  of the initialization kernels.
- **M24e** adds ten entries covering votes, scans, graph representatives
  and voxel compaction. The scan checks include a tail of five active lanes
  in an eight-lane block.
- **M24f** adds 12 entries including histogram merges, scalar products,
  graph reductions and image gradients. The capture and explicit graph
  modules have separate fixtures for both reduction passes. Each pass runs
  independently. Persistent graph execution remains untested.

The [M24c–f cases](execution_cases.py) added 68 fixtures for 65 new entries.
All 68 compare against explicit expected outputs. See the [execution plan](../../docs/execution-plan.md#progress-since-m22)
for simulation deltas and the remaining workload families.

A simulated entry passed at least one interpreter and Tier-1 comparison.
Repeated fixtures count once per file and entry. Both files containing
`_Z12simpleKernelPcic` ran in every scan and are counted separately.
The simulator serializes workgroups. It cannot establish hardware ordering,
forward progress or silicon instruction accuracy. Software binary64 and
serialized wide atomics can be expensive. Async copies complete eagerly.

## Reproduce and track each change

From the repository root, prepare the corpus once with Docker and Git.
The rebuild also regenerates the pointwise PTX, checks it with `ptxas` and
links the CUDA runner against the toolkit stub. It needs no GPU.

```sh
git clone https://github.com/NVIDIA/cuda-samples.git target/cuda-samples
git -C target/cuda-samples checkout 0ec046d5e99d7214cc8e9fbac2cc1e66f3019878
bash benchmarks/cuda/rebuild.sh
```

After **each** compiler step, rebuild the scanner and CLI. Run the following
checks, including on changes that leave coverage unchanged.

```sh
cargo build --release -p kir-eval --example ptx_coverage
cargo build --release -p fabimacptx-cli
python3 -B benchmarks/cuda/track_coverage.py target/cuda-corpus
set -o pipefail
cp target/cuda-coverage.jsonl target/m-current.jsonl
python3 -B benchmarks/cuda/check_samples.py target/cuda-corpus | tee target/m-current.log
python3 -B benchmarks/cuda/mitigations.py current --check
python3 -B benchmarks/cuda/probe_module.py
```

The fixture runner writes `target/m-current.cases.jsonl`. Each row includes
the case and evaluated PTX hashes, kernel, launch geometry, numerical policy,
reference checks, failure stage and a `replay` command. Deterministic fixtures
use a null seed. Replay one case with `--only FULL_ID` and the same corpus
and report. This regenerates extracted entries and writes a separate
`target/m-replay.cases.jsonl`. The default run is offline.

To record a mitigation, replace `current` with the step name in the scan copy
and log paths, add `--results target/m-STEP.cases.jsonl` to `check_samples.py`
and run `mitigations.py STEP` without `--check`. Since M23 each step records
new case IDs. Losing a case fails validation even if a different input for
the same entry passes. The flags string uses
the sorted file and entry order. Bit 0 records a passing fixture and bit 1
records slot eligibility. A lost bit blocks recording.

Inspect `target/cuda-coverage.jsonl` for per-entry diagnostics. Add offline
fixtures to `check_samples.py` for new successes. Once tested, append the step
with `python3 -B benchmarks/cuda/track_coverage.py target/cuda-corpus --record "Step name"`
and rerun the checks. Recording a step refreshes the table above. CI prints the history, uploads the diagnostics and fails
on unrecorded gains, changed entry identities or any individual downgrade.
The `levels` string encodes each sorted file and entry pair from 0 (failed)
through 1 (opaque), 2 (nonopaque KIR) and 3 (G13). Start a new series for a
different compiler, corpus or target configuration. Keep the scanner offline. Never submit its output. To reproduce M06 on a
dedicated approved Mac with all four hardware gates enabled, run
`python3 -B benchmarks/cuda/qualify.py target/cuda-corpus --live`.
The allowlist verifies PTX hashes and checks all five cases offline first.
The standalone module test uses `python3 -B benchmarks/cuda/probe_module.py --live`.

### Partial-warp reductions

The following diagnostic runs separately from the passing suite. It exits
nonzero on any failure and saves individual replay commands in
`target/m-shuffles.cases.jsonl`.

```sh
python3 -B benchmarks/cuda/check_samples.py target/cuda-corpus --probe-shuffles
```

At M24b all 100 probes failed the independent sum check in the interpreter.
Sixty use reduce4–6 with fewer than 32 threads. Forty use floating-point
reduce7 with a partially populated warp in the reduction. For example,
`_Z7reduce4IiLj1EEvPT_S1_j` returns 96 for a partial sum of 3. Five
shuffle-add steps read missing lanes and double the accumulator each time.
[KIR](../../crates/kir/src/interp.rs) and [G13 lowering](../../crates/agx-codegen/src/regions/warp.rs)
both select the caller's bits when the source lane is absent. This shared
choice makes an independent sum essential. The [execution plan](../../docs/execution-plan.md)
calls for NVIDIA comparisons. No hardware outcome is inferred here.

## Matched timings

The eight [pointwise kernels](workloads/pointwise.cu) use NVCC 13.1.80,
`sm_80 -O3 --fmad=false` and explicit fused operations. Add
`--samples target/cuda-corpus` for the pinned `sm_89` vectorAddDrv sample.
Only hash-matched modules enter this runner. Each launch leaves 11 inactive
lanes at the end of the output. The reference checks their sentinel bits,
all active outputs and the input buffers. Use the same options on each host.

```sh
python3 -B benchmarks/cuda/run.py --tier O3 --sizes 1024 262144
python3 -B -m unittest discover -s benchmarks/cuda
```

For Direct IOGPU follow the [hardware gates](../../README.md) on a dedicated
qualified test Mac. GPU resets and macOS panics are possible. With both
opt-in environment variables set, run

```sh
cargo build --release -p fabimacptx-cli --features live-iogpu
python3 -B benchmarks/cuda/run.py --backend iogpu --samples target/cuda-corpus \
  --sizes 1024 262144 --rounds 3 > target/g13.jsonl
```

On an NVIDIA Linux host with a compatible driver and toolkit, run

```sh
mkdir -p target
g++ -O2 -std=c++17 -I/usr/local/cuda/include benchmarks/cuda/cuda_runner/main.cpp \
  -lcuda -o target/cuda-runner
python3 -B benchmarks/cuda/run.py --backend cuda --samples target/cuda-corpus \
  --sizes 1024 262144 --rounds 3 > target/cuda.jsonl
python3 -B benchmarks/cuda/summarize.py target/g13.jsonl --cuda target/cuda.jsonl
```

The summary reports medians of per-round GPU percentiles after warmup,
logical GB/s, GFLOP/s and optionally CUDA p50 divided by G13 p50.
Ratios combine hardware and software differences. CUDA uses stream events
and IOGPU uses completion timestamps. G13 `cmp_us` and CUDA module lookup
have different scopes and are excluded from GPU timing.

The [M1 Ultra run](results/m1-ultra-26B131.jsonl) used O3 strict, three
rounds and 101 timed launches per case. All 54 rows passed with zero
recovery delta. For vectorAddDrv at 262,133 active elements the median
p50 was 11.584 µs, p90 was 201.125 µs and p99 was 2,195.250 µs.
The wide tail warrants separate investigation. No NVIDIA timings are included.
