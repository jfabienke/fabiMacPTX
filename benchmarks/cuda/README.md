# CUDA workload coverage

**634 of 634 entries (100%)** lower to verified KIR without opaque
operations, emit Tier-1 and G13 binaries, and pass offline Direct IOGPU
preflight. All 634 passed [simulation](#mitigation-results) and
[gated Direct IOGPU runs](#guarded-hardware-qualification) on the M1 Ultra.
This counts file and entry pairs on fixed inputs. It includes ten return-only
entries, 100 [partial-warp reductions](#partial-warp-reductions) with explicit
zero-fill and nine [single-tile GEMMs](#h95-tensor-core-tiles).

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
use the original PTX modules with explicit bindings. All 634 simulated entries
[passed gated hardware checks](#guarded-hardware-qualification). Coverage
of additional shapes and input distributions remains open. The 100 partial-warp probes still fail under
the default launch policy. H06 qualifies the same inputs with zero-fill.

The [hardware inventory](results/hardware-inventory.json) lists every entry
by PTX module. Each verified entry names its first hardware group. The
`simulation_only` and `no_fixture` lists are empty at H95. Rebuild
the inventory offline from the pinned history and recorded launches with
`python3 -B benchmarks/cuda/hardware.py --inventory`. This report contains
no dispatch inputs.

| Sample | Entries | Offline evidence and limits |
| --- | ---: | --- |
| Tensor Core GEMMs | 9 | H95 checks the complete reduction for the first output tile. Grid-stride execution across multiple tiles remains open. |
| globalToShmemAsyncCopy | 2 | Both split-phase GEMMs match independently computed matrices. Copies complete eagerly. H78 qualifies the full-CTA variant and H94 the partitioned single-stage variant. |
| simpleAWBarrier | 1 | H90 qualifies one CTA normalizing both 64-element vectors and computing the FP64 norm. Multi-CTA grid synchronization remains unsupported. |
| FunctionPointers | 2 | Eight Sobel cases exercise Sobel, box and threshold callbacks with known pixel values. |
| interval | 1 | Two additional controls check a known double root. The wider asymmetric case still relies on differential agreement. |
| newdelete | 6 | Independent fixtures check construction, push, pop, destruction and two shared placement variants. Eight of twelve fixtures check the entire heap. No persistent cross-launch heap is assumed. |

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
| M25a | 634 (100.00%) | 634 (100.00%) | +0.00 | 317 (50.00%) | 348 | 5,570 |
| H06 | 634 (100.00%) | 634 (100.00%) | +0.00 | 417 (65.77%) | 448 | 5,570 |
| H12 | 634 (100.00%) | 634 (100.00%) | +0.00 | 423 (66.72%) | 454 | 5,570 |
| H13 | 634 (100.00%) | 634 (100.00%) | +0.00 | 428 (67.51%) | 459 | 5,570 |
| H14 | 634 (100.00%) | 634 (100.00%) | +0.00 | 433 (68.30%) | 464 | 5,570 |
| H15 | 634 (100.00%) | 634 (100.00%) | +0.00 | 445 (70.19%) | 476 | 5,570 |
| H16 | 634 (100.00%) | 634 (100.00%) | +0.00 | 455 (71.77%) | 486 | 5,570 |
| H17 | 634 (100.00%) | 634 (100.00%) | +0.00 | 461 (72.71%) | 492 | 5,570 |
| H18 | 634 (100.00%) | 634 (100.00%) | +0.00 | 467 (73.66%) | 502 | 5,570 |
| H20 | 634 (100.00%) | 634 (100.00%) | +0.00 | 476 (75.08%) | 513 | 5,570 |
| H21 | 634 (100.00%) | 634 (100.00%) | +0.00 | 476 (75.08%) | 515 | 5,570 |
| H22 | 634 (100.00%) | 634 (100.00%) | +0.00 | 484 (76.34%) | 528 | 5,570 |
| H23 | 634 (100.00%) | 634 (100.00%) | +0.00 | 492 (77.60%) | 536 | 5,570 |
| H24 | 634 (100.00%) | 634 (100.00%) | +0.00 | 498 (78.55%) | 548 | 5,570 |
| H25 | 634 (100.00%) | 634 (100.00%) | +0.00 | 502 (79.18%) | 552 | 5,570 |
| H26 | 634 (100.00%) | 634 (100.00%) | +0.00 | 502 (79.18%) | 554 | 5,570 |
| H27 | 634 (100.00%) | 634 (100.00%) | +0.00 | 507 (79.97%) | 559 | 5,570 |
| H28 | 634 (100.00%) | 634 (100.00%) | +0.00 | 511 (80.60%) | 563 | 5,570 |
| H29 | 634 (100.00%) | 634 (100.00%) | +0.00 | 513 (80.91%) | 565 | 5,570 |
| H30 | 634 (100.00%) | 634 (100.00%) | +0.00 | 517 (81.55%) | 572 | 5,570 |
| H31 | 634 (100.00%) | 634 (100.00%) | +0.00 | 523 (82.49%) | 578 | 5,570 |
| H32 | 634 (100.00%) | 634 (100.00%) | +0.00 | 523 (82.49%) | 579 | 5,570 |
| H33 | 634 (100.00%) | 634 (100.00%) | +0.00 | 526 (82.97%) | 583 | 5,570 |
| H34 | 634 (100.00%) | 634 (100.00%) | +0.00 | 530 (83.60%) | 587 | 5,570 |
| H35 | 634 (100.00%) | 634 (100.00%) | +0.00 | 534 (84.23%) | 591 | 5,570 |
| H36 | 634 (100.00%) | 634 (100.00%) | +0.00 | 536 (84.54%) | 593 | 5,570 |
| H37 | 634 (100.00%) | 634 (100.00%) | +0.00 | 539 (85.02%) | 596 | 5,570 |
| H38 | 634 (100.00%) | 634 (100.00%) | +0.00 | 542 (85.49%) | 599 | 5,570 |
| H39 | 634 (100.00%) | 634 (100.00%) | +0.00 | 545 (85.96%) | 602 | 5,570 |
| H40 | 634 (100.00%) | 634 (100.00%) | +0.00 | 547 (86.28%) | 604 | 5,570 |
| H41 | 634 (100.00%) | 634 (100.00%) | +0.00 | 551 (86.91%) | 608 | 5,570 |
| H42 | 634 (100.00%) | 634 (100.00%) | +0.00 | 552 (87.07%) | 610 | 5,570 |
| H43 | 634 (100.00%) | 634 (100.00%) | +0.00 | 556 (87.70%) | 614 | 5,570 |
| H44 | 634 (100.00%) | 634 (100.00%) | +0.00 | 560 (88.33%) | 618 | 5,570 |
| H45 | 634 (100.00%) | 634 (100.00%) | +0.00 | 561 (88.49%) | 619 | 5,570 |
| H46 | 634 (100.00%) | 634 (100.00%) | +0.00 | 561 (88.49%) | 623 | 5,570 |
| H47 | 634 (100.00%) | 634 (100.00%) | +0.00 | 563 (88.80%) | 625 | 5,570 |
| H48 | 634 (100.00%) | 634 (100.00%) | +0.00 | 567 (89.43%) | 630 | 5,570 |
| H49 | 634 (100.00%) | 634 (100.00%) | +0.00 | 569 (89.75%) | 632 | 5,570 |
| H50 | 634 (100.00%) | 634 (100.00%) | +0.00 | 573 (90.38%) | 636 | 5,570 |
| H51 | 634 (100.00%) | 634 (100.00%) | +0.00 | 576 (90.85%) | 639 | 5,570 |
| H52 | 634 (100.00%) | 634 (100.00%) | +0.00 | 580 (91.48%) | 643 | 5,570 |
| H53 | 634 (100.00%) | 634 (100.00%) | +0.00 | 582 (91.80%) | 645 | 5,570 |
| H54 | 634 (100.00%) | 634 (100.00%) | +0.00 | 584 (92.11%) | 647 | 5,570 |
| H55 | 634 (100.00%) | 634 (100.00%) | +0.00 | 586 (92.43%) | 649 | 5,570 |
| H56 | 634 (100.00%) | 634 (100.00%) | +0.00 | 587 (92.59%) | 651 | 5,570 |
| H57 | 634 (100.00%) | 634 (100.00%) | +0.00 | 589 (92.90%) | 653 | 5,570 |
| H58 | 634 (100.00%) | 634 (100.00%) | +0.00 | 592 (93.38%) | 656 | 5,570 |
| H59 | 634 (100.00%) | 634 (100.00%) | +0.00 | 593 (93.53%) | 657 | 5,570 |
| H60 | 634 (100.00%) | 634 (100.00%) | +0.00 | 595 (93.85%) | 659 | 5,570 |
| H61 | 634 (100.00%) | 634 (100.00%) | +0.00 | 595 (93.85%) | 662 | 5,570 |
| H62 | 634 (100.00%) | 634 (100.00%) | +0.00 | 596 (94.01%) | 667 | 5,570 |
| H63 | 634 (100.00%) | 634 (100.00%) | +0.00 | 596 (94.01%) | 668 | 5,570 |
| H64 | 634 (100.00%) | 634 (100.00%) | +0.00 | 596 (94.01%) | 669 | 5,570 |
| H65 | 634 (100.00%) | 634 (100.00%) | +0.00 | 596 (94.01%) | 670 | 5,570 |
| H66 | 634 (100.00%) | 634 (100.00%) | +0.00 | 596 (94.01%) | 676 | 5,570 |
| H67 | 634 (100.00%) | 634 (100.00%) | +0.00 | 598 (94.32%) | 678 | 5,570 |
| H68 | 634 (100.00%) | 634 (100.00%) | +0.00 | 599 (94.48%) | 679 | 5,570 |
| H69 | 634 (100.00%) | 634 (100.00%) | +0.00 | 599 (94.48%) | 691 | 5,570 |
| H72 | 634 (100.00%) | 634 (100.00%) | +0.00 | 600 (94.64%) | 693 | 5,570 |
| H76 | 634 (100.00%) | 634 (100.00%) | +0.00 | 600 (94.64%) | 695 | 5,570 |
| H77 | 634 (100.00%) | 634 (100.00%) | +0.00 | 600 (94.64%) | 697 | 5,570 |
| H78 | 634 (100.00%) | 634 (100.00%) | +0.00 | 600 (94.64%) | 698 | 5,570 |
| H79 | 634 (100.00%) | 634 (100.00%) | +0.00 | 603 (95.11%) | 707 | 5,570 |
| H80 | 634 (100.00%) | 634 (100.00%) | +0.00 | 605 (95.43%) | 711 | 5,570 |
| H81 | 634 (100.00%) | 634 (100.00%) | +0.00 | 607 (95.74%) | 715 | 5,570 |
| H82 | 634 (100.00%) | 634 (100.00%) | +0.00 | 609 (96.06%) | 717 | 5,570 |
| H83 | 634 (100.00%) | 634 (100.00%) | +0.00 | 611 (96.37%) | 719 | 5,570 |
| H84 | 634 (100.00%) | 634 (100.00%) | +0.00 | 613 (96.69%) | 721 | 5,570 |
| H85 | 634 (100.00%) | 634 (100.00%) | +0.00 | 615 (97.00%) | 723 | 5,570 |
| H86 | 634 (100.00%) | 634 (100.00%) | +0.00 | 616 (97.16%) | 724 | 5,570 |
| H87 | 634 (100.00%) | 634 (100.00%) | +0.00 | 617 (97.32%) | 725 | 5,570 |
| H88 | 634 (100.00%) | 634 (100.00%) | +0.00 | 618 (97.48%) | 726 | 5,570 |
| H89 | 634 (100.00%) | 634 (100.00%) | +0.00 | 619 (97.63%) | 727 | 5,570 |
| H90 | 634 (100.00%) | 634 (100.00%) | +0.00 | 619 (97.63%) | 728 | 5,570 |
| H91 | 634 (100.00%) | 634 (100.00%) | +0.00 | 622 (98.11%) | 731 | 5,570 |
| H92 | 634 (100.00%) | 634 (100.00%) | +0.00 | 624 (98.42%) | 733 | 5,570 |
| H93 | 634 (100.00%) | 634 (100.00%) | +0.00 | 625 (98.58%) | 734 | 5,570 |
| H94 | 634 (100.00%) | 634 (100.00%) | +0.00 | 625 (98.58%) | 735 | 5,570 |
| H95 | 634 (100.00%) | 634 (100.00%) | +0.00 | 634 (100.00%) | 744 | 5,570 |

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
  Hardware coverage at M06 was **5/634 (0.79%)**. Per-entry p50 ranged from 5,583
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
  The other nine passed preflight at M17. [H95](#h95-tensor-core-tiles)
  adds execution checks. NVIDIA numeric equivalence remains untested.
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
- **M25a** adds a second launch for a covered atomic kernel. Across three
  blocks, 192 threads increment ten bins. Two bins finish at 20 and eight
  finish at 19. Entry coverage stays at 50.00%.
- **H06** adds 100 [partial-warp reductions](#partial-warp-reductions) with
  a zero contribution from absent source lanes (+15.77 percentage points).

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
links the CUDA runner against the toolkit stub. It also tests the buffer
guards and assembles the four reference modules. It needs no GPU.
On macOS, prefix the rebuild command with `DOCKER_CONTEXT=orbstack` to
select OrbStack. NVCC varies private symbol suffixes in `bisect_util` and
`reduction_kernel`. The build restores the original names in unused global
declarations and requires both full PTX hashes to match the pinned files.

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
and rerun the checks. Recording a step refreshes the table above.
[Full CI](../../docs/ci.md) runs on relevant main pushes and manual requests.
It prints the history and fails on unrecorded gains, changed entry identities
or any individual downgrade. Failed and manual runs retain diagnostics for
three days. Compare every offline cohort with its reviewed manifest using
`python3 -B benchmarks/cuda/hardware.py target/cuda-corpus --check-preflights target`.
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
by default select the caller's bits when the source lane is absent. This shared
choice makes an independent sum essential. The [execution plan](../../docs/execution-plan.md)
calls for NVIDIA comparisons. The original probes still fail all 100 checks.

H06 sets `"inactive_shuffle_down": "zero"` for these launches. That one
case field specializes KIR to [`down_zero`](../../docs/kir-spec.md#44-barriers-warp-collectives-and-opaque-intrinsics).
An absent in-segment source contributes zero. Segment bounds, original PTX,
inputs, launch geometry and expected sums stay unchanged. All 100 pass
with this policy in simulation and on the M1 Ultra. NVIDIA results remain
pending. Use the separate diagnostic command above to test default behavior.

### Core profile coverage

The [requirements command](../../docs/kir-architecture.md#inspect-a-kernel)
reports the operations and resources of one verified entry. Reproduce the
[initial audit](results/kir-requirements.json) after building the release CLI.

```sh
python3 -B benchmarks/cuda/check_requirements.py target/cuda-corpus
```

The audit compares each report with the instruction count from `check` and
rejects duplicate locations. It accounted for **429,600 instructions across
634 entries**. Of these entries, 324 observe a logical warp and 24 have
branches that could lead to different warp barriers.

The conservative G13 profile accepts **47/634 entries (7.41%)** without
launch evidence. The full compiler uses additional instructions, arena
layouts and launch-specific checks. Its emission and simulation coverage
are measured separately above. The most common gaps include unaligned
workgroup barriers (259 entries), conversion variants (241), vector
extraction (233) and down shuffles (187). Counts overlap. Adding the grid
dimension rule removed an unknown operation from 287 entries and exposed
two more direct parameter overflows. Other requirements kept the overall
pass count unchanged.

### Offline wave64 comparison

After building the release CLI and generating `target/cuda-coverage.jsonl`
with `track_coverage.py`, replay the pinned cases.

```sh
python3 -B benchmarks/cuda/check_wave64.py target/cuda-corpus --check
```

The [software wave64 scheduler](../../docs/kir-architecture.md#execute-on-wave64),
KIR interpreter and G13 simulator must agree byte for byte on the entire
dynamic arena and writable module globals. The run uses G13 arithmetic and strict O2 compilation. The
runner checks case identities against the original fixture log, preserving
its input data, launch policies and expected outputs. Results go to
`target/wave64.cases.jsonl`. `--check` compares the summary and the digest
of exact fixture IDs with the [recorded baseline](results/wave64.json).

| Software profile | Exact cases | Entries with an exact case | Outside profile | Execution failures |
|---|---:|---:|---:|---:|
| Initial direct subset | 53/744 (7.12%) | 48/634 (7.57%) | 691 | 0 |
| [KIR scalar operations and checked unaligned sync](results/wave64-initial.json) | 249/744 (33.47%) | 239/634 (37.70%) | 495 | 0 |
| [W01 — Types, generic addresses and private memory](results/wave64-w01.json) | 268/744 (36.02%) | 258/634 (40.69%) | 476 | 0 |
| [W02 — Module storage and binding](results/wave64-w02.json) | 293/744 (39.38%) | 276/634 (43.53%) | 451 | 0 |
| [W03 — Wide memory, relaxed atomics and asynchronous copies](results/wave64-w03.json) | 482/744 (64.78%) | 441/634 (69.56%) | 262 | 0 |
| [W04 — Masked matches and workgroup votes](results/wave64-w04.json) | 484/744 (65.05%) | 443/634 (69.87%) | 260 | 0 |
| [W09 — Buffer-backed textures and surfaces](results/wave64-w09.json) | 556/744 (74.73%) | 502/634 (79.18%) | 188 | 0 |
| [W10 — Serialized memory ordering](results/wave64-w10.json) | 623/744 (83.74%) | 558/634 (88.01%) | 121 | 0 |
| [W11 — Shared storage and cooperative scratch](results/wave64.json) | 647/744 (86.96%) | 578/634 (91.17%) | 97 | 0 |

W01 through W04 gained 19, 25, 189 and 2 exact cases respectively.
[W05–W08](../amd/README.md) use a separate Native KIR sum experiment.
No previously passing fixture ID disappeared during W09–W11.

* **W09 gained 72 cases.** The 68 texture and nine surface cases overlap.
  A focused test also rejects truncated descriptors whose payload would
  otherwise extend into buffer guards.
* **W10 gained 67 cases.** At this step, 67 cases issued volatile accesses
  and 30 reached fences. The profile exercises one serial schedule. Tests
  separately check acquire, release and acquire-release semantics.
* **W11 gained 24 cases.** Twelve radix-sort cases used 33,856 or 34,304
  shared bytes. Twelve cooperative reductions used reserved scratch space.
  Twelve cases now exercise ordered accesses beyond the volatile and fence
  counts. The 96 KiB simulator limit includes dynamic allocations.

The 97 remaining cases are classified by their first exclusion. There are
30 with `trap`, 15 specialized rendezvous, 15 matrix operations, 14 with
`nanosleep`, nine clock or timer reads, seven system-scope operations and
seven parameter overflows. Later blockers can overlap. Skipped cases provide
no execution evidence.

## Cross-checking original PTX

[M25a results](results/m25-offline.jsonl) cover four controls and 100
diagnostic launches. The controls are a 16×16 tiled GEMM, a 1,024-element
exclusive scan, a contended atomic increment and a two-block integer
reduction with a tail. All four passed the independent bit checks at O1,
O2 and O3 with G13 arithmetic and contraction enabled.

The interpreter and Tier-1 simulator agreed on every run. Both block sums
in all 100 diagnostics differed from the mathematical result by a predictable
factor. For 60 reduce4–6 launches the factor was `32 / block.x`. For 40
floating-point reduce7 launches it was `1024 / block.x`. Each absent source
step doubled the sum. The runner reports these discrepancies separately
and excludes the probes from passing coverage.

Run locally after building the release CLI and corpus.

```sh
python3 -B benchmarks/cuda/reference.py target/cuda-corpus > target/m25-offline.jsonl
```

On an NVIDIA Linux host with CUDA 13.1 headers and a device and driver
supporting the pinned `sm_89` PTX 9.1 modules, use the same checkout and
corpus. The NVIDIA run needs no Rust build.

```sh
g++ -O2 -std=c++17 -I/usr/local/cuda/include benchmarks/cuda/cuda_runner/main.cpp \
  -lcuda -o target/cuda-runner
python3 -B benchmarks/cuda/reference.py target/cuda-corpus \
  --cuda-runner target/cuda-runner > target/m25-cuda.jsonl
```

Copy the NVIDIA JSONL to the machine with the release CLI and run

```sh
python3 -B benchmarks/cuda/reference.py target/cuda-corpus \
  --compare target/m25-cuda.jsonl > target/m25-comparison.jsonl
```

Use `--controls-only` on both commands to omit the diagnostic launches.
The runner accepts four pinned modules, 32-bit scalars, distinct buffer
arguments and one writable buffer. It checks untouched inputs and guards,
then records output bytes, hashes, launch shape, GPU model, SM and driver.
Comparison rejects missing, stale, duplicate or mixed-device records.
A failed control or disagreement between backends exits nonzero. A probe
can agree across backends and still fail the independent sum check.
NVIDIA results are pending. The OrbStack runs below use Apple Silicon.

## OrbStack CUDA on Apple Silicon

[The runner](orbstack.py) builds the Linux client from
[fabiGPU](https://github.com/jfabienke/fabiGPU/tree/3dc600eb57a35bd96683e5eaed78624d08bdae10/crates/agx-cuda-shim)
and forwards CUDA Driver calls over TCP via `host.orb.internal`. The client
receives the pinned PTX and buffer bytes on stdin. The macOS endpoint
determines which compiler and device execute the launch.

### M25b — Full-module compatibility

The suite uses eight pointwise kernels, CUDA Samples vector addition, tiled
GEMM, scan, contended atomic increment and reduction. The denominator is
13 fixtures, separate from the 634-entry corpus. Each passes the local
interpreter and Tier-1 checks at O1–O3 before guest submission. A pass also
requires exact output, unchanged inputs and intact guards. Measurements
used macOS 26B131 on the M1 Ultra and CUDA 13.1 on Linux arm64.

| Metal implementation step | Passed | Coverage | Change |
| --- | ---: | ---: | ---: |
| [fabiGPU 3dc600e baseline](results/m25-orbstack.jsonl) | 10/13 | 76.92% | — |
| [Lazy entry compilation](results/m25-lazy.jsonl) | 11/13 | 84.62% | +7.69 pp |
| [Four-word integer vector access](results/m25-vector.jsonl) | 11/13 | 84.62% | +0.00 pp |
| [Volatile shared words and uniform barriers](results/m25-barrier.jsonl) | 12/13 | 92.31% | +7.69 pp |
| [Launch-specific shared memory and warp participation](results/m25-geometry.jsonl) | 13/13 | 100.00% | +7.69 pp |

- The original module loader compiled every entry. A system-scope fence
  in `increment_atomic_std` blocked `increment_atomic`. The updated loader
  parses the module up front and compiles the requested entry on lookup.
  Unsupported system-scope operations still fail when selected.
- Scan needed both four integer lanes and volatile shared loads and stores.
  A blocking, uncounted barrier with ID zero can lower without a PTX
  alignment promise when control flow proves uniform block participation.
- Reduction needs the dynamic shared size and block geometry. The runtime
  specializes at launch and checks the full launch key before reuse.
  In a one-dimensional block the linear thread index reduces to `tid.x`.
  A split at index 32 selects whole warps for the 64-thread case.

One cold rerun with a reused bind-mounted PTX file returned error 200 on
the atomic module. The cause was not established. After switching to stdin,
three cold runs with the metallib cache disabled produced identical passing
reports. The guest now gets the same byte sequence the host verified.

The Metal route uses fabiGPU’s KIR revision `afd13c7`, AIR and Metal. To
reproduce the final row, use the updated sibling checkout with the M25b
changes. Build the release CLI and pinned corpus as above. Run in one
terminal. Keep the server on loopback and stop it with Ctrl-C after testing.

```sh
cargo build --manifest-path ../fabiGPU/Cargo.toml --target-dir target/fabigpu-bridge \
  --release -p agx-cuda-shim --bin agx-cuda-server --features metal-live
AGX_CUDA_BIND=127.0.0.1:17420 AGX_CUDA_ARENA_MB=64 FABIGPU_APPLE_GPU_GO=1 \
  target/fabigpu-bridge/release/agx-cuda-server
```

In another terminal, run

```sh
python3 -B benchmarks/cuda/orbstack.py target/cuda-corpus --fabigpu ../fabiGPU \
  --port 17420 --diagnose > target/m25-orbstack.jsonl
```

The Metal server binds the lowest pointer argument as an allocation base.
A separate contiguous allocation holds the leading guard. The client
rejects a gap and checks both allocations after synchronization. On error
200, `--diagnose` retries a rejected control as a single entry. Isolated
rows retain their own PTX hash and never count as full-module passes.

### Native G13 via the OrbStack shim

The same guest can use the [G13 endpoint](g13_rpc.py) with the current
Rust CLI. Each run opens a one-client loopback socket per case. The endpoint
supports module loading from memory, function lookup, allocation, copies,
one default-stream launch, synchronization and cleanup. It checks PTX,
entry, layout, scalars, input bytes, launch dimensions and dynamic shared
size against the fixture. The CLI returns the selected backend’s actual
arena bytes. The endpoint maps them back to the guest pointers. Other
programs, resident multi-launch sessions, events and CUDA graphs are outside
this benchmark adapter’s scope. No Metal server is required.

**M26 reached 13/13 on Direct IOGPU** on 13 December 2026 using Mac13,2
(M1 Ultra, AGXG13X, build 26B131), O3 strict and the original full PTX
modules. The [Tier-1 route](results/m25-g13-sim.jsonl) already passed 13/13.
The columns below count cumulative hardware passes. Each additional case
adds 7.69 percentage points in OrbStack and 0.16 points in CUDA Samples
before rounding. No earlier case regressed.

| Step | OrbStack | CUDA Samples |
| --- | ---: | ---: |
| [M25b · Pointwise and vector addition](results/m25-g13-live.jsonl) | 9/13 (69.23%) | 5/634 (0.79%) |
| N01 · Decode final instructions and check control flow and waits | 9/13 (69.23%) | 5/634 (0.79%) |
| [N02 · Replay with bounds and buffer guards](results/n02-preflight.jsonl) | 9/13 (69.23%) | 5/634 (0.79%) |
| N03 · 192 atomic increments across ten bins | 10/13 (76.92%) | 6/634 (0.95%) |
| N04 · 1,024-element exclusive scan | 11/13 (84.62%) | 7/634 (1.10%) |
| N05 · Two-block reduction of 193 integers | 12/13 (92.31%) | 8/634 (1.26%) |
| N06 · One 16×16 GEMM tile | 13/13 (100%) | 9/634 (1.42%) |
| N07 · Two complete regression runs | 13/13 (100%) | 9/634 (1.42%) |

The [four individual qualifications](results/n03-n06-qualification.jsonl)
each include eight timed replays. The [original five](results/n07-m06-recheck.jsonl)
also passed again at O2 strict with 16 replays per case. Vector addition
already counted there. The eight synthetic pointwise kernels are outside
the sample corpus.

The [offline checker](silicon.py) decodes the final G13 bytes separately
from Tier-1. It checks registers, branch targets, waits and memory accesses,
then compares the guarded arena against the fixture, interpreter and
Tier-1 result. Each buffer has 256 guard bytes on each side. Scan and GEMM
accessed at most 2,048 shared bytes and reduction accessed 256, within
the compiler's conservative 32 KiB reservation. The checker models these
specific instruction forms, finite inputs and launch geometries. It uses
a synthetic device address and serializes workgroups. It cannot prove
arbitrary shader safety or cross-group progress.

The live endpoint checks module, case and shader identities against M25,
the N02 trace and the relevant hardware records. The CLI compares compiled
bytes with the offline image via `--require-si` before dispatch. The first
dispatch must pass before timing. Each replay restores inputs and checks
the entire result, including guards. A failed launch stops the run.

**N07 GPU times in microseconds** come from [round one](results/n07-live.jsonl)
and [round two](results/n07-repeat.jsonl). Each round used 128 timed replays
per case. All 3,328 passed with zero ULP error, intact guards and no change
in recovery count (1 → 1). The timings exclude guest RPC and CLI startup.

| Case | p50, round 1 / 2 | p90, round 1 / 2 | p99, round 1 / 2 |
| --- | ---: | ---: | ---: |
| Atomic | 7.250 / 6.584 | 10.333 / 45.417 | 1,728.792 / 1,784.083 |
| Scan | 21.709 / 21.750 | 75.417 / 75.834 | 1,191.958 / 1,744.708 |
| Reduction | 13.708 / 14.250 | 71.625 / 107.042 | 2,177.292 / 2,280.208 |
| GEMM | 17.958 / 17.875 | 98.958 / 18.750 | 833.667 / 1,459.541 |

The nine pointwise and vector-add medians ranged from 5.750 to 6.041 µs.
The high p99 values warrant separate profiling before performance claims.

To reproduce the offline checks without Docker or a GPU, build the release
CLI and run the following against the pinned corpus. Omit `--preflight` to
exercise the guest with OrbStack and the sibling shim.

```sh
python3 -B benchmarks/cuda/orbstack.py target/cuda-corpus --backend g13-sim --preflight > target/n02-preflight.jsonl
cmp benchmarks/cuda/results/n02-preflight.jsonl target/n02-preflight.jsonl
```

For hardware follow the [dedicated Mac procedure](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
To repeat a single qualification append `--qualify atomic`, `--qualify scan`,
`--qualify reduction` or `--qualify gemm` and use `--iters 8`.

```sh
cargo build --release -p fabimacptx-cli --features live-iogpu
FABIMACPTX_LIVE_GO=1 FABIMACPTX_HOST_ALLOW=Mac13,2 \
  python3 -B benchmarks/cuda/orbstack.py target/cuda-corpus --backend g13-live --iters 128
```

## Guarded hardware qualification

On 14 December 2026 the M1 Ultra (`Mac13,2`, AGXG13X, build `26B131`)
passed seven additional CUDA Samples entries at H02, 48 at H03, 64 at
H04, 32 at H05, 100 at H06, 26 at H07, 22 at H08, 11 at H09, 9 at H10,
20 at H11, 6 at H12, 6 at H13, 9 at H14, 12 at H15, 10 at H16, 6 at H17, 6 at H19,
14 at H20, 4 at H21, 13 at H22, 8 at H23, 6 at H24, 4 at H25, 3 at H26,
5 at H27, 4 at H28, 2 at H29, 4 at H30, 6 at H31, 1 at H32, 4 at H33, 4 at H34, 4 at H35,
2 at H36, 3 at H37, 3 at H38, 3 at H39, 2 at H40, 4 at H41, 2 at H42,
4 at H43, 4 at H44, 1 at H45, 2 at H47, 5 at H48, 2 at H49, 4 at H50,
3 at H51, 4 at H52, 2 at H53, 2 at H54, 2 at H55, 2 at H56, 2 at H57, 3 at H58,
1 at H59, 2 at H60, 3 at H61, 5 at H62, 1 at H63, 1 at H64, 1 at H65,
6 at H66, 2 at H67, 1 at H68, 11 at H69, 3 at H70, 2 at H71, 2 at H72, 2 at H73, 1 at H74, 1 at H75, 1 at H76, 1 at H77, 1 at H78,
3 at H79, 2 at H80, 2 at H81, 2 at H82, 2 at H83, 2 at H84, 2 at H85, 1 each at H86–H90, 3 at H91, 2 at H92, 1 each at H93–H94 and 9 at H95
through the Rust CLI at O3 strict. H86 uses the strict-exp2 variant. The [13-case OrbStack regression](results/h02-orbstack.jsonl)
also passed. These routes count a given PTX file and entry only once.
All 625 additional entries passed offline checks before dispatch. Ten check
launch and completion only.

| Step | Cumulative hardware coverage | Timed GPU p50 |
| --- | ---: | ---: |
| H01 · [Independent replay and ABI checks](results/h01-preflight.jsonl) | 9/634 (1.42%) | — |
| H02 · Double 64 FP32 values | 10/634 (1.58%) | 5.542 µs |
| Square 59 FP32 values | 11/634 (1.74%) | 5.459 µs |
| Add vectors with a scalar between pointer arguments | 12/634 (1.89%) | 5.792 µs |
| Copy and scale 59 integers | 13/634 (2.05%) | 5.625 µs |
| Increment 59 integers in place | 14/634 (2.21%) | 5.209 µs |
| Transpose a 64×64 matrix | 15/634 (2.37%) | 12.958 µs |
| Transpose via a shared 32×32 tile | 16/634 (2.52%) | 9.750 µs |

The [recorded run](results/h02-live.jsonl) had 32 timed replays per new
entry, all 224 exact, with intact guards and recovery count 1 → 1.
The [coverage gain](results/h02-coverage.json) was 1.10 percentage points.
These small samples measure correctness first. Latency varied across runs.

H03 added **48 entries (+7.57 percentage points)**. Each step links to the
live records and to the cumulative count after each distinct entry. Gains
use the unrounded counts and a fixed denominator of 634.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H03a · Vectors, patterns and copies](results/h03a-live.jsonl) | 10 | [26/634 (4.10%)](results/h03a-coverage.json) | 1.58 | 320 |
| [H03b · Aligned and misaligned copies](results/h03b-live.jsonl) | 12 | [38/634 (5.99%)](results/h03b-coverage.json) | 1.89 | 384 |
| [H03c · Tiled copies and transposes](results/h03c-live.jsonl) | 7 | [45/634 (7.10%)](results/h03c-coverage.json) | 1.10 | 224 |
| [H03d · 8×8 and 16×16 matrix products](results/h03d-live.jsonl) | 4 | [49/634 (7.73%)](results/h03d-coverage.json) | 0.63 | 128 |
| [H03e · Indexing, ocean fields, votes, scans and atomic count](results/h03e-live.jsonl) | 8 | [57/634 (8.99%)](results/h03e-coverage.json) | 1.26 | 256 |
| [H03f · Independent lanes in partial groups](results/h03f-live.jsonl) | 7 | [64/634 (10.09%)](results/h03f-coverage.json) | 1.10 | 224 |

All 1,536 H03 timed replays matched exactly with intact guards and recovery
count 1 → 1. No reviewed case failed or was skipped. H03 ended at 64
entries across 36 PTX modules.

### H04 reductions

H04 added **64 entries (+10.09 percentage points)**. Each group links to
its live evidence and per-entry coverage. Gains use the unrounded counts.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H04a · Shared reduction trees 0–3](results/h04a-live.jsonl) | 8 | [72/634 (11.36%)](results/h04a-coverage.json) | 1.26 | 256 |
| [H04b · Downward shuffles 4–5](results/h04b-live.jsonl) | 20 | [92/634 (14.51%)](results/h04b-coverage.json) | 3.15 | 640 |
| [H04c · Strided reduction 6](results/h04c-live.jsonl) | 19 | [111/634 (17.51%)](results/h04c-coverage.json) | 3.00 | 608 |
| [H04d · Multi-pass partial sums](results/h04d-live.jsonl) | 10 | [121/634 (19.09%)](results/h04d-coverage.json) | 1.58 | 320 |
| [H04e · Cooperative groups](results/h04e-live.jsonl) | 4 | [125/634 (19.72%)](results/h04e-coverage.json) | 0.63 | 128 |
| [H04f · Dot products and histogram merges](results/h04f-live.jsonl) | 3 | [128/634 (20.19%)](results/h04f-coverage.json) | 0.47 | 96 |

All 2,048 timed replays passed exactly with intact guards and recovery
count 1 → 1. No reviewed case failed or was skipped. N05 already counted
one 64-thread integer variant of reduction 6. The cumulative 128 entries
span 40 PTX modules. Each new entry covers one input and launch shape.
The separate OrbStack suite still counts 13 cases.

The first five groups sum consecutive integers in integer or FP32 buffers.
The fixtures check each block's output and the tests independently check
the combined sum against `n*(n+1)/2`. H04f checks two 1,031-element dot
products and merges five partial histograms at 64 and 256 bins. Final-byte
replay requires exactly one aligned load per input word across the grid.
H04 rejects simultaneous shared stores to the same word and requires all
32 lanes for broadcasts, XOR and downward shuffles.
H06 covers the 100 partial-warp probes with an explicit launch policy.

### H05 masked reductions and shared initialization

H05 added **32 entries (+5.05 percentage points)**. The approved M1 Ultra
passed all 1,024 timed replays with exact results, intact guards and
recovery count 1 → 1. No reviewed entry failed or was skipped on hardware.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H05a · Integer redux, 32–512 threads](results/h05a-live.jsonl) | 10 | [138/634 (21.77%)](results/h05a-coverage.json) | 1.58 | 320 |
| [H05b · Integer redux, 1–16 threads](results/h05b-live.jsonl) | 10 | [148/634 (23.34%)](results/h05b-coverage.json) | 1.58 | 320 |
| [H05c · Integer and FP32 reduce7, 1,024 threads](results/h05c-live.jsonl) | 2 | [150/634 (23.66%)](results/h05c-coverage.json) | 0.32 | 64 |
| [H05d · Multi-pass partial sums, 1–16 threads](results/h05d-live.jsonl) | 10 | [160/634 (25.24%)](results/h05d-coverage.json) | 1.58 | 320 |

The final integer reduction combines one subtotal per warp. The compiler
emits broadcasts from all 32 source lanes. Replay marks data from absent
lanes as unknown, propagates it through integer adds and requires a known
predicate to discard it before any observable use. H05c also exercises
ballot operands above register 31. Resident capacity now rounds each
threadgroup up to whole SIMD groups before applying the shared SRAM limit.

H05d initially failed offline because the kernels read all 32 shared
slots after fewer than 32 threads had written to them. These launches
require `"zero_shared": true` to match KIR's initial memory. The original
PTX and expected arrays are unchanged. Replay verifies 32 distinct zero
stores per block and a converged barrier before the first load. This is
a measured G13 launch policy. No CUDA guarantee about uninitialized
storage is assumed.

### H06 and H07 reductions

H06 added **100 entries (+15.77 percentage points)** using the
[zero-fill policy](#partial-warp-reductions). H07 added **26 entries
(+4.10 points)** with standard shuffle behavior. Across both groups all
4,032 timed replays passed with intact guards, zero mismatches and recovery
count 1 → 1. Coverage includes 186 entries without the H06 override and 100
with it across 40 PTX modules.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H06a · Integer reduce4–6, 1–16 threads](results/h06a-live.jsonl) | 20 | [180/634 (28.39%)](results/h06a-coverage.json) | 3.15 | 640 |
| [H06b · FP32 reduce4–6, 1–16 threads](results/h06b-live.jsonl) | 20 | [200/634 (31.55%)](results/h06b-coverage.json) | 3.15 | 640 |
| [H06c · FP32 reduce7, 1–512 threads](results/h06c-live.jsonl) | 20 | [220/634 (34.70%)](results/h06c-coverage.json) | 3.15 | 640 |
| [H06d · FP64 reduce4–6, 1–16 threads](results/h06d-live.jsonl) | 20 | [240/634 (37.85%)](results/h06d-coverage.json) | 3.15 | 640 |
| [H06e · FP64 reduce7, 1–512 threads](results/h06e-live.jsonl) | 20 | [260/634 (41.01%)](results/h06e-coverage.json) | 3.15 | 640 |
| [H07a · FP64 shared trees](results/h07a-live.jsonl) | 4 | [264/634 (41.64%)](results/h07a-coverage.json) | 0.63 | 128 |
| [H07b · FP64 reduce4–6, 32–512 threads](results/h07b-live.jsonl) | 20 | [284/634 (44.79%)](results/h07b-coverage.json) | 3.15 | 640 |
| [H07c · FP64 cooperative sums](results/h07c-live.jsonl) | 2 | [286/634 (45.11%)](results/h07c-coverage.json) | 0.32 | 64 |

Final-byte replay tracks results from absent source lanes as unknown until
an explicit selection discards them. It checks every input word once, each
output word and all shared accesses. The software FP64 path also requires
decoding popcount and comparing both words of each sum. The 1,024-thread
FP64 reduce7 launch requires 32 SIMD groups and exceeds the estimate of 20.
It remains outside hardware coverage.

### H08 and H09 matrices, graphs and sparse writes

H08 added **22 entries (+3.47 percentage points)** and H09 added **11
(+1.74 points)**. The M1 Ultra passed all 1,056 timed replays, with zero
mismatches, intact guards and recovery count 1 → 1. This brings hardware
coverage to 319 distinct file and entry pairs in 56 modules. Of those,
219 use the default shuffle behavior and 100 use the H06 override.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H08a · Pointwise operations and pixel pattern](results/h08a-live.jsonl) | 5 | [291/634 (45.90%)](results/h08a-coverage.json) | 0.79 | 160 |
| [H08b · Partial sums and captured graph passes](results/h08b-live.jsonl) | 3 | [294/634 (46.37%)](results/h08b-coverage.json) | 0.47 | 96 |
| [H08c · Explicit graph passes](results/h08c-live.jsonl) | 2 | [296/634 (46.69%)](results/h08c-coverage.json) | 0.32 | 64 |
| [H08d · Half-precision dot products](results/h08d-live.jsonl) | 2 | [298/634 (47.00%)](results/h08d-coverage.json) | 0.32 | 64 |
| [H08e · Async copy, 16×16 products](results/h08e-live.jsonl) | 4 | [302/634 (47.63%)](results/h08e-coverage.json) | 0.63 | 128 |
| [H08f · 32×32 products](results/h08f-live.jsonl) | 2 | [304/634 (47.95%)](results/h08f-coverage.json) | 0.32 | 64 |
| [H08g · WMMA, TF32 / U8 / BF16 / FP16](results/h08g-live.jsonl) | 4 | [308/634 (48.58%)](results/h08g-coverage.json) | 0.63 | 128 |
| [H09a · IPC byte fill and in-place increment](results/h09a-live.jsonl) | 2 | [310/634 (48.90%)](results/h09a-coverage.json) | 0.32 | 64 |
| [H09b · Ordered IPC and vote bytes](results/h09b-live.jsonl) | 2 | [312/634 (49.21%)](results/h09b-coverage.json) | 0.32 | 64 |
| [H09c · Segmentation and adjacent differences](results/h09c-live.jsonl) | 4 | [316/634 (49.84%)](results/h09c-coverage.json) | 0.63 | 128 |
| [H09d · Paired edge and bitonic outputs](results/h09d-live.jsonl) | 3 | [319/634 (50.32%)](results/h09d-coverage.json) | 0.47 | 96 |

H08 checks each graph reduction pass separately. Matrix cases include
four staged copies, two 1,024-thread launches that fit the residency
estimate and four single-warp WMMA kernels. These results cover the
compiled kernels. They establish neither persistent graph execution nor
native tensor-core acceleration.

H09 checks the byte argument and untouched three-byte tail of both IPC
fills. The vote kernel writes exactly 224 of 288 bytes. Scatter and paired
stores use explicit byte masks. The second destination starts with the
expected values from its complementary fixture. Replay requires a store
to every selected byte in both arrays and rejects all other writes.
The hardware readback checks the complete arena against these expectations.

### H10 through H13 atomics, publication and scans

The M1 Ultra passed 41 additional entries and 1,312 timed replays with
zero mismatches, intact guards and recovery count 1 → 1. Of 360 hardware
entries across 57 modules, 260 use standard shuffle behavior and 100 use
the H06 override.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H10a · Signed max and compare-and-swap](results/h10a-live.jsonl) | 2 | [321/634 (50.63%)](results/h10a-coverage.json) | 0.32 | 64 |
| [H10b · Isolated C++ and CUDA atomics](results/h10b-live.jsonl) | 6 | [327/634 (51.58%)](results/h10b-coverage.json) | 0.95 | 192 |
| [H10c · Shared 256-bin histogram](results/h10c-live.jsonl) | 1 | [328/634 (51.74%)](results/h10c-coverage.json) | 0.16 | 32 |
| [H11a · Two-block sums, 32 threads](results/h11a-live.jsonl) | 2 | [330/634 (52.05%)](results/h11a-coverage.json) | 0.32 | 64 |
| [H11b · Two-block sums, 64–512 threads](results/h11b-live.jsonl) | 8 | [338/634 (53.31%)](results/h11b-coverage.json) | 1.26 | 256 |
| [H11c · Two-block sums, 1–16 threads](results/h11c-live.jsonl) | 10 | [348/634 (54.89%)](results/h11c-coverage.json) | 1.58 | 320 |
| [H12a · Radix sort prefix sums](results/h12a-live.jsonl) | 5 | [353/634 (55.68%)](results/h12a-coverage.json) | 0.79 | 160 |
| [H12b · Segmentation prefix sum](results/h12b-live.jsonl) | 1 | [354/634 (55.84%)](results/h12b-coverage.json) | 0.16 | 32 |
| [H13a · Shared 64-bin histogram](results/h13a-live.jsonl) | 1 | [355/634 (55.99%)](results/h13a-coverage.json) | 0.16 | 32 |
| [H13b · Segment boundaries and head flags](results/h13b-live.jsonl) | 5 | [360/634 (56.78%)](results/h13b-coverage.json) | 0.79 | 160 |

- **H10** checks one independent output word per lane. The six system-scope
  cases run in private dispatch storage with no CPU or peer observers.
  Replay checks the device fence sequence and exchanges of the zero-valued
  ordering token. The histogram separately exercises contention with 1,508
  shared additions. Only the accumulated bins are observable.
- **H11** uses distinct partial sums from a ramp. Replay checks each block
  writes its own subtotal before its device fence and retirement increment.
  Only the last block reads both partials, stores the sum and resets the
  counter. Both arrival orders pass offline. Hardware timing does not
  identify the order the GPU chose. The ten small launches explicitly
  zero shared storage before use.
- **H12** adds six simulated entries and verifies them on hardware. Each
  kernel scans two 256-bin histograms in place. The independent 64-bit
  reference checks carries and resets the sum between tiles. These six
  specializations share one shader. Full sorting remains unverified.
- **H13** verifies a 64-bin histogram and adds five segmentation fixtures.
  The checker tracks byte ownership when a shared tile switches from
  words to flags. Four cases check 1,509 outputs, including a run across
  the 896-element tile boundary and a partial final tile.

### H14 through H17 sorting, aggregate arguments and scans

The M1 Ultra passed 1,184 timed replays with intact guards, zero mismatches
and recovery count 1 → 1. The 37 new file/entry pairs use 26 distinct
shaders. Cumulative coverage reached 397 entries across 62 modules. Of
those entries, 287 use standard shuffle behavior and perform work, 100 use
the H06 zero-fill policy and ten are return-only launch checks.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H14a · Vector initialization, modulation and IPC](results/h14a-live.jsonl) | 4 | [364/634 (57.41%)](results/h14a-coverage.json) | 0.63 | 128 |
| [H14b · Merge stages](results/h14b-live.jsonl) | 2 | [366/634 (57.73%)](results/h14b-coverage.json) | 0.32 | 64 |
| [H14c · Shared sorting networks](results/h14c-live.jsonl) | 3 | [369/634 (58.20%)](results/h14c-coverage.json) | 0.47 | 96 |
| [H15a · Scan tile state](results/h15a-live.jsonl) | 2 | [371/634 (58.52%)](results/h15a-coverage.json) | 0.32 | 64 |
| [H15b · Tile state and compaction counters](results/h15b-live.jsonl) | 4 | [375/634 (59.15%)](results/h15b-coverage.json) | 0.63 | 128 |
| [H15c · Scan-by-key boundaries](results/h15c-live.jsonl) | 2 | [377/634 (59.46%)](results/h15c-coverage.json) | 0.32 | 64 |
| [H15d · Thrust fills and sequence](results/h15d-live.jsonl) | 4 | [381/634 (60.09%)](results/h15d-coverage.json) | 0.63 | 128 |
| [H16a · Graph launch markers](results/h16a-live.jsonl) | 3 | [384/634 (60.57%)](results/h16a-coverage.json) | 0.47 | 96 |
| [H16b · CUB empty entries](results/h16b-live.jsonl) | 7 | [391/634 (61.67%)](results/h16b-coverage.json) | 1.10 | 224 |
| [H17a · Inclusive sums](results/h17a-live.jsonl) | 2 | [393/634 (61.99%)](results/h17a-coverage.json) | 0.32 | 64 |
| [H17b · Seeded exclusive sums](results/h17b-live.jsonl) | 2 | [395/634 (62.30%)](results/h17b-coverage.json) | 0.32 | 64 |
| [H17c · FP32 running maxima](results/h17c-live.jsonl) | 2 | [397/634 (62.62%)](results/h17c-coverage.json) | 0.32 | 64 |

- **H14** checks original positions alongside unsigned sort keys, including
  keys above 2³¹. Each shared network processes 1,024 pairs. Replay requires
  a store to every byte of both destinations, including prefilled values.
- **H15** uses [by-value pointer fields](../../docs/kir-spec.md#61-standalone-g13-bindings).
  The checker independently reconstructs all relocations. Tests cover a
  32-slot padding warp, 37 tile states, preserved boundary slot zero, and
  820-element Thrust operations spanning a full tile and a partial tile.
- **H16** checks three graph markers and the same CUB symbol in seven PTX
  modules. These count only toward launch coverage. Each source body must
  contain only `ret;` and each shader must be exactly `wait` and `stop`.
  The unbound sentinel and both guards must survive readback unchanged.
- **H17** checks all 1,509 prefixes with both 32-bit and 64-bit indices.
  Each case uses one 128-thread CTA. Replay requires all inputs, four
  converged barriers and no access to the inter-block state. It rejects
  any taken backward branch. Multi-block scans still need qualification.

### H18 single-tile radix sorts in simulation

Six more entries passed ten offline cases. Key-only variants sort 521
values. Four key/value variants each sort 4,864 pairs with duplicate keys
and check the stable permutation of original positions. Two complementary
runs poison each destination in turn. At 521 pairs the PTX leaves payloads
undefined for inactive items and the interpreter rejects their shared
stores. That case remains open.

Hardware coverage stayed at 397/634 (62.62%, +0.00 pp). The kernels need
33,856 bytes of shared storage plus private lane frames. For indirect
arguments the CLI now includes `param_hex`, `scratch_stride`, `cta_stride`
and `arena_bytes` in the binding pin. H19 added checks for those regions.

### H19 single-tile radix sorts on hardware

The M1 Ultra passed all 192 timed replays with zero mismatches, intact
guards and recovery count 1 → 1. This brings hardware coverage to 403
entries across 62 modules. The 100 H06 zero-fill cases and ten H16
launch-only cases remain part of that total.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H19a · Unsigned and FP32 keys](results/h19a-live.jsonl) | 2 | [399/634 (62.93%)](results/h19a-coverage.json) | 0.32 | 64 |
| [H19b · Unsigned pairs](results/h19b-live.jsonl) | 1 | [400/634 (63.09%)](results/h19b-coverage.json) | 0.16 | 32 |
| [H19c · FP32 keys with unsigned and FP32 values](results/h19c-live.jsonl) | 2 | [402/634 (63.41%)](results/h19c-coverage.json) | 0.32 | 64 |
| [H19d · Segmentation tree pairs](results/h19d-live.jsonl) | 1 | [403/634 (63.56%)](results/h19d-coverage.json) | 0.16 | 32 |

[Replay](spill.py) checks the indirect parameter block, every lane’s
private frame and the 33,856-byte shared tile across six passes. Each
of eight warps must fence before each barrier (42 for keys, 55 for
pairs). Hardware uses the 521-key and 4,864-pair cases. The paired run
poisons the key destination and prefills the payload destination with the
stable permutation. Replay requires writes to both outputs. Short paired
tiles remain unqualified.

### H20 images and complex products

All 14 entries passed 448 timed replays on the M1 Ultra. The recovery
count stayed at 1, all guards were intact and every output matched.
Hardware coverage reached 417 entries across 74 modules. The 11 new
simulation cases include two additional inputs for previously tested
surfaces. Nine entries gained their first simulation result.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H20a · Point, linear and cubemap sampling](results/h20a-live.jsonl) | 3 | [406/634 (64.04%)](results/h20a-coverage.json) | 0.47 | 96 |
| [H20b · Volume slice, layer and RGB packing](results/h20b-live.jsonl) | 3 | [409/634 (64.51%)](results/h20b-coverage.json) | 0.47 | 96 |
| [H20c · Two Sobel copies and complex modulation](results/h20c-live.jsonl) | 3 | [412/634 (64.98%)](results/h20c-coverage.json) | 0.47 | 96 |
| [H20d · Identity rotations](results/h20d-live.jsonl) | 3 | [415/634 (65.46%)](results/h20d-coverage.json) | 0.47 | 96 |
| [H20e · Surface writes and byte inversion](results/h20e-live.jsonl) | 2 | [417/634 (65.77%)](results/h20e-coverage.json) | 0.32 | 64 |

These cases use KIR’s buffer-backed RGBA sampler. The checker rebuilds
the descriptor and payload and verifies the entire guarded arena. The
rotation cases use zero radians. They leave the argument reduction table
untouched. Surface replay rejects any active fault-reporting instruction,
writes to the descriptor, and accesses to another lane’s pixel. The
byte inversion requires a read before each write.

### H21 bounded loops and large arguments

All four entries passed 128 timed runs, with zero mismatches, intact
guards and recovery count 1 → 1. This brings hardware coverage to 421
entries across 77 PTX modules. The 100 explicit zero-fill reductions and
ten return-only checks remain included.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H21a · FP64 matrix tile](results/h21a-live.jsonl) | 1 | [418/634 (65.93%)](results/h21a-coverage.json) | 0.16 | 32 |
| [H21b · Stereo disparity](results/h21b-live.jsonl) | 1 | [419/634 (66.09%)](results/h21b-coverage.json) | 0.16 | 32 |
| [H21c · By-value parameter sums](results/h21c-live.jsonl) | 2 | [421/634 (66.40%)](results/h21c-coverage.json) | 0.32 | 64 |

For each warp, replay bounds each loop by the decoded span and the exact
number of taken backedges. The FP64 case checks every element of an 8×8
product with a scaled accumulator. Stereo checks a one-pixel shift on a
32×8 image across 24 barriers and 4,608 bytes of shared storage. Both
parameter cases require exactly one read of every argument word, including
the two words of the destination pointer. The 4,096-byte array uses a
zero-initialized 27,904-byte constant tail. The 32,000-byte array must
leave that constant region untouched.

### H22 graph conditions and device messages

The M1 Ultra passed 416 timed replays with zero mismatches, intact guards
and recovery count 1 → 1. This brings hardware coverage to 434 entries
across 79 PTX modules. Eight graph bodies gained their first simulation
case. The four condition setters and simple printf already had cases.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H22a · If and loop bodies](results/h22a-live.jsonl) | 4 | [425/634 (67.03%)](results/h22a-coverage.json) | 0.63 | 128 |
| [H22b · Switch bodies](results/h22b-live.jsonl) | 4 | [429/634 (67.67%)](results/h22b-coverage.json) | 0.63 | 128 |
| [H22c · Condition setters](results/h22c-live.jsonl) | 4 | [433/634 (68.30%)](results/h22c-coverage.json) | 0.63 | 128 |
| [H22d · Signed printf arguments](results/h22d-live.jsonl) | 1 | [434/634 (68.45%)](results/h22d-coverage.json) | 0.16 | 32 |

[Single-lane cases](print_cases.py) check each static format string, one
atomic reservation and every word of the resulting record. Replay pins
both the record and decoded message. Live readback checks the full static
region against simulation on every run. The two loop cases prefill the
condition and require its store alongside a one-byte counter decrement.
The launches exercise individual kernels. Graph scheduling and concurrent
record allocation still need independent tests.

### H23–H25 CUB reductions, histograms and sorting

The M1 Ultra passed 576 timed replays across 18 new entries with intact
guards, zero mismatches and recovery count 1 → 1. The [cases](execution_cases.py)
exercise the original segmentationTreeThrust and radixSortThrust modules.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H23a · Merge partitions](results/h23a-live.jsonl) | 2 | [436/634 (68.77%)](results/h23a-coverage.json) | 0.32 | 64 |
| [H23b · Single-block find](results/h23b-live.jsonl) | 2 | [438/634 (69.09%)](results/h23b-coverage.json) | 0.32 | 64 |
| [H23c · Final find reduction](results/h23c-live.jsonl) | 2 | [440/634 (69.40%)](results/h23c-coverage.json) | 0.32 | 64 |
| [H23d · Grid find reduction](results/h23d-live.jsonl) | 2 | [442/634 (69.72%)](results/h23d-coverage.json) | 0.32 | 64 |
| [H24a · Unsigned radix histograms](results/h24a-live.jsonl) | 2 | [444/634 (70.03%)](results/h24a-coverage.json) | 0.32 | 64 |
| [H24b · FP32 radix histograms](results/h24b-live.jsonl) | 3 | [447/634 (70.50%)](results/h24b-coverage.json) | 0.47 | 96 |
| [H24c · Tree radix histogram](results/h24c-live.jsonl) | 1 | [448/634 (70.66%)](results/h24c-coverage.json) | 0.16 | 32 |
| [H25a · Block sort](results/h25a-live.jsonl) | 2 | [450/634 (70.98%)](results/h25a-coverage.json) | 0.32 | 64 |
| [H25b · Two-block merge](results/h25b-live.jsonl) | 2 | [452/634 (71.29%)](results/h25b-coverage.json) | 0.32 | 64 |

**H23.** Partition checks split 110 pairs into sorted runs of 64 and 46
and validate eight boundaries, including a partial tile. The first-match
cases use 511 inputs and force the result index past 2³². Each input word
must be read once. The result must preserve seven padding bytes. KIR now
propagates undefined shuffle payloads so unused tuple padding can be
discarded while undefined stores and shuffle controls still fail.

**H24.** Each 2,048-key tile issues 8,192 shared increments across four
byte positions. Both bins per position carry into the upper word of a
64-bit count. The checker requires thread five to publish all eight bins
with the exact lock, fence and word access sequence. The six wider
distributions passed simulation only. They require separate checks for
lock progress with multiple writers.

**H25.** Each block sorts 2,048 pairs, or merges one output tile from
two sorted runs totaling 4,096 pairs. Checks cover both index widths,
repeated leading keys, exact per-warp loop counts and every output pair.
The merge explicitly clears 16,912 shared bytes per block because it
prefetches beyond the populated tile. Both block orders passed offline
replay. Hardware checks cover full tiles only.

### H26 loop invalidation and prefix scans

These three entries already had simulation coverage. All 96 timed runs
passed on the M1 Ultra with intact guards and recovery count 1 → 1.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H26a · Invalidate internal edges](results/h26a-live.jsonl) | 1 | [453/634 (71.45%)](results/h26a-coverage.json) | 0.16 | 32 |
| [H26b · Segment offsets](results/h26b-live.jsonl) | 1 | [454/634 (71.61%)](results/h26b-coverage.json) | 0.16 | 32 |
| [H26c · Inclusive scan](results/h26c-live.jsonl) | 1 | [455/634 (71.77%)](results/h26c-coverage.json) | 0.16 | 32 |

The graph case invalidates 15 of 29 edges and preserves three tail words.
Replay requires both early exits to target the same terminal mask pop.
Each changed word must first be read by the lane that writes it.

The exclusive scan reads the final prefix and value of 29 segments of
1,024 words. The inclusive scan combines two warp totals using lanes
zero and one. Replay tracks inactive broadcast results through selects
and rejects any that reach an observable operand.

### H27–H31 Selection, radix passes, Monte Carlo and box filters

The M1 Ultra passed 672 timed replays across 21 additional entries.
Cumulative coverage reached 82 PTX modules. All guards held, all outputs matched and the
GPU recovery count stayed at 1. Each row links to the live records and
the cumulative counts after each individual kernel.

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H27a · Unique key positions](results/h27a-live.jsonl) | 2 | [457/634 (72.08%)](results/h27a-coverage.json) | 0.32 | 64 |
| [H27b · Segmented prefix minima](results/h27b-live.jsonl) | 2 | [459/634 (72.40%)](results/h27b-coverage.json) | 0.32 | 64 |
| [H27c · Flagged selection](results/h27c-live.jsonl) | 1 | [460/634 (72.56%)](results/h27c-coverage.json) | 0.16 | 32 |
| [H28a · Unsigned pairs](results/h28a-live.jsonl) | 1 | [461/634 (72.71%)](results/h28a-coverage.json) | 0.16 | 32 |
| [H28b · FP32 key pairs](results/h28b-live.jsonl) | 2 | [463/634 (73.03%)](results/h28b-coverage.json) | 0.32 | 64 |
| [H28c · Graph key pairs](results/h28c-live.jsonl) | 1 | [464/634 (73.19%)](results/h28c-coverage.json) | 0.16 | 32 |
| [H29a · Unsigned keys](results/h29a-live.jsonl) | 1 | [465/634 (73.34%)](results/h29a-coverage.json) | 0.16 | 32 |
| [H29b · FP32 keys](results/h29b-live.jsonl) | 1 | [466/634 (73.50%)](results/h29b-coverage.json) | 0.16 | 32 |
| [H30a · EstimatePiP counters](results/h30a-live.jsonl) | 2 | [468/634 (73.82%)](results/h30a-coverage.json) | 0.32 | 64 |
| [H30b · EstimatePiQ counters](results/h30b-live.jsonl) | 2 | [470/634 (74.13%)](results/h30b-coverage.json) | 0.32 | 64 |
| [H31a · Global FP32 filters](results/h31a-live.jsonl) | 2 | [472/634 (74.45%)](results/h31a-coverage.json) | 0.32 | 64 |
| [H31b · Texture FP32 filters](results/h31b-live.jsonl) | 2 | [474/634 (74.76%)](results/h31b-coverage.json) | 0.32 | 64 |
| [H31c · Packed RGBA filters](results/h31c-live.jsonl) | 2 | [476/634 (75.08%)](results/h31c-coverage.json) | 0.32 | 64 |

**H27.** The 32-bit and 64-bit index cases select 203 run starts among
697 keys and check lexicographic minima for 2,304 pairs with segment
length 37. The flag case selects 549 of 1,280 positions. The CLI checks
counts and secondary outputs through `check_buffers`. All five launches
use one block. The checker rejects reads of predecessor state.

**H28.** One 384-thread block sorts 6,528 pairs by one byte. Repeated
keys test stability. Replay checks the tile ticket, rank allocation,
all 256 published bins and the original positions in the payload.
These cases cover one radix digit without inter-block lookback.

**H29.** The key-only variants sort 8,064 keys per block. The checker
tracks per-lane frames, 34,304 bytes of device-backed block storage
and the fences at each barrier. GPU p50 was 29.20 ms for unsigned
keys and 31.07 ms for FP32 keys. All 21 radixSortThrust entries and
46 of 47 segmentationTreeThrust entries had hardware evidence at H29.

**H30.** Two blocks of 64 threads count 384 points in three grid-stride
iterations. Integer squared distances predict 158 and 155 hits. Both
FP32 and FP64 agree in both modules. This checks the counters with
supplied points. Random-number generation remains separate. Three
additional selection tails (1,211, 1,237 and 1,279 flags) passed
simulation with the corrected predicate handling.

**H31.** Six radius-one box filters process a 32×32 image. Global and
buffer-backed texture paths agree on signed FP32 inputs. Packed RGBA
checks cover normalized samples horizontally and distinct binary
channel planes vertically. The reference clamps each neighborhood
independently and checks all 1,024 pixels, including borders.

### H32 Cycle removal

The [cycle-removal kernel](results/h32a-live.jsonl) reached
[477/634 (75.24%, +0.16 pp)](results/h32a-coverage.json) with 32 timed
replays, intact guards, zero mismatches and recovery count 1 → 1.
All 47 segmentationTreeThrust entries now have hardware cases.

One warp processes the lower 32 vertices of a 64-vertex graph. Each lane
reads its own link and a distinct upper vertex. The kernel breaks all 16
two-cycles and leaves eight four-cycles intact. Replay requires 64 distinct
loads and 16 same-lane stores. Launching both endpoints would introduce
conflicting writes. That original fixture remains simulation-only.

### H33 Quantization and 8×8 transforms

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H33a · FP32 and signed 16-bit quantization](results/h33a-live.jsonl) | 2 | [479/634 (75.55%)](results/h33a-coverage.json) | 0.32 | 64 |
| [H33b · Forward and inverse DCT](results/h33b-live.jsonl) | 2 | [481/634 (75.87%)](results/h33b-coverage.json) | 0.32 | 64 |

All four cases ran one 8×8 block with intact guards, zero mismatches
and unchanged GPU recovery count (1). The [coefficient checker](dct.py)
compares both constant declarations with the cosine basis and the
quantization table. It rejects wrong widths, addresses and read counts.

The quantizers update 64 coefficients in place. The transform cases
sample an impulse at (1, 3) and check all 64 outputs against products
of basis coefficients. This tests orientation and indexing. Dense inputs
and rounding during accumulation still need separate checks.

### H34 Tiled transforms

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H34a · Tiled FP32 DCT and inverse](results/h34a-live.jsonl) | 2 | [483/634 (76.18%)](results/h34a-coverage.json) | 0.32 | 64 |
| [H34b · Packed 16-bit DCT and inverse](results/h34b-live.jsonl) | 2 | [485/634 (76.50%)](results/h34b-coverage.json) | 0.32 | 64 |

The FP32 cases transform eight tiles in a 32×16 image with a different
impulse per tile. The fixed-point cases transform 1,024 signed samples
in place. [Replay](dct.py) checks the lane, width and order of all 4,096
shared accesses in each packed case. The four phases exclude row padding.

All 128 timed replays matched bit for bit with intact guards and recovery
count 1 → 1. A separate direct cosine sum checks the reference calculations.
Fixed-point results differed from the ideal transform by at most 1.35 units
on these inputs due to intermediate rounding.

### H35 Denoising

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H35a · KNN and diagnostic](results/h35a-live.jsonl) | 2 | [487/634 (76.81%)](results/h35a-coverage.json) | 0.32 | 64 |
| [H35b · NLM2 and diagnostic](results/h35b-live.jsonl) | 2 | [489/634 (77.13%)](results/h35b-coverage.json) | 0.32 | 64 |

An 8×8 RGB image combines a sharp edge, a gradient and repeating noise.
The [reference filters](denoise.py) compute weights in double precision
and check packed pixels exactly. The KNN diagnostic selects 32 pixels
per class. NLM2 shares 64 weights across two warps. Its diagnostic uses
8×8 patches and the filter uses 7×7 patches.

[Replay](silicon.py) accepts the FP32 register form of `exp2` for the
reviewed filters and counts every sample, loop repeat and exponential.
The hardware checks establish agreement on the final packed pixels.
They do not measure error in intermediate exponential approximations.
All guards held and recovery count stayed at 1.

### H36 Full non-local means

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H36a · NLM diagnostic](results/h36a-live.jsonl) | 1 | [490/634 (77.29%)](results/h36a-coverage.json) | 0.16 | 32 |
| [H36b · NLM filter](results/h36b-live.jsonl) | 1 | [491/634 (77.44%)](results/h36b-coverage.json) | 0.16 | 32 |

The full search recomputes 49 weights per pixel. Each weight compares
two 7×7 patches. The diagnostic reads 2,151,296 words and the blended
filter reads 2,173,696. Both write exactly 64 pixels. On this input the
diagnostic is uniform. The blended filter produces 64 distinct colors.

The [Tier-1 simulator](../../crates/kir-runtime/src/g13.rs) previously
stopped at one million steps per lane. Grids below 128 lanes may now use
up to two million per lane within a 128-million-step total. Larger grids
keep their original cap. Final-byte replay checks each warp's loop counts
separately. These limits affect offline checks only.

### H37 and H38 Mandelbrot

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H37a · FP32 and double-single](results/h37a-live.jsonl) | 2 | [493/634 (77.76%)](results/h37a-coverage.json) | 0.32 | 64 |
| [H37b · Emulated FP64](results/h37b-live.jsonl) | 1 | [494/634 (77.92%)](results/h37b-coverage.json) | 0.16 | 32 |
| [H38a · FP32 and double-single refinement](results/h38a-live.jsonl) | 2 | [496/634 (78.23%)](results/h38a-coverage.json) | 0.32 | 64 |
| [H38b · Emulated FP64 refinement](results/h38b-live.jsonl) | 1 | [497/634 (78.39%)](results/h38b-coverage.json) | 0.16 | 32 |

The [8×4 fixture](execution_cases.py) crosses the set boundary with an
iteration limit of 40. H37 checks every packed pixel against an independent
escape-time calculation. H38 starts with a vertical edge after 31 samples.
The checker requires one warp to finish all 136 center and neighbor reads
before updating the eight edge pixels. Each lane writes only its own RGB
bytes. Two results round back to the original value. All 32 alpha bytes
and the 24 pixels outside the edge must stay unchanged.

The [replay checker](silicon.py) checks exactly which lanes repeat the
three RGB divisions. The higher FP64 replay limits apply only to these
fixed launches. These tests cover one tile and one frame per pass.
Multi-warp in-place refinement remains unverified.

### H39 and H40 Optical flow

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H39a · Downscale and upscale](results/h39a-live.jsonl) | 2 | [499/634 (78.71%)](results/h39a-coverage.json) | 0.32 | 64 |
| [H39b · Warp](results/h39b-live.jsonl) | 1 | [500/634 (78.86%)](results/h39b-coverage.json) | 0.16 | 32 |
| [H40a · Derivatives](results/h40a-live.jsonl) | 1 | [501/634 (79.02%)](results/h40a-coverage.json) | 0.16 | 32 |
| [H40b · Jacobi iteration](results/h40b-live.jsonl) | 1 | [502/634 (79.18%)](results/h40b-coverage.json) | 0.16 | 32 |

The [sampling cases](optical.py) use normalized, bilinearly filtered
textures. Each 8×4 output row has two padding words. H39 checks all 32
pixels and leaves all eight padding words unchanged. The warp uses
fractional displacements in both directions and reaches clamped edges.

H40 checks both spatial derivatives and the temporal difference across
two frames. The 32×6 Jacobi block stages both velocity fields and their
borders in shared memory. Six warps synchronize before writing the 384
output words. [Tests](test_optical.py) independently verify both equations
at every pixel. These cases measure individual kernels and one iteration.

### H41 to H46 Textures, volumes and convolution

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H41a · Linear and B-spline](results/h41a-live.jsonl) | 2 | [504/634 (79.50%)](results/h41a-coverage.json) | 0.32 | 64 |
| [H41b · Fast B-spline and Catmull–Rom](results/h41b-live.jsonl) | 2 | [506/634 (79.81%)](results/h41b-coverage.json) | 0.32 | 64 |
| [H42a · Trapezoidal integration](results/h42a-live.jsonl) | 1 | [507/634 (79.97%)](results/h42a-coverage.json) | 0.16 | 32 |
| [H42b · Preintegration](results/h42b-live.jsonl) | 1 | [508/634 (80.13%)](results/h42b-coverage.json) | 0.16 | 32 |
| [H43a · Volume render](results/h43a-live.jsonl) | 1 | [509/634 (80.28%)](results/h43a-coverage.json) | 0.16 | 32 |
| [H43b · Preintegrated and diagonal lookups](results/h43b-live.jsonl) | 2 | [511/634 (80.60%)](results/h43b-coverage.json) | 0.32 | 64 |
| [H43c · Regular render](results/h43c-live.jsonl) | 1 | [512/634 (80.76%)](results/h43c-coverage.json) | 0.16 | 32 |
| [H44a · Texture convolution](results/h44a-live.jsonl) | 2 | [514/634 (81.07%)](results/h44a-coverage.json) | 0.32 | 64 |
| [H44b · Tiled convolution](results/h44b-live.jsonl) | 2 | [516/634 (81.39%)](results/h44b-coverage.json) | 0.32 | 64 |
| [H45a · 3D volume filter](results/h45a-live.jsonl) | 1 | [517/634 (81.55%)](results/h45a-coverage.json) | 0.16 | 32 |
| [H46a · Asymmetric texture recheck](results/h46a-live.jsonl) | 0 | [517/634 (81.55%)](results/h46a-coverage.json) | 0.00 | 64 |
| [H46b · Asymmetric tiled recheck](results/h46b-live.jsonl) | 0 | [517/634 (81.55%)](results/h46b-coverage.json) | 0.00 | 64 |

H41 checks fractional coordinates and clamped edges on an 8×4 image.
The [full B-spline reference](bicubic.py) evaluates sixteen taps for
both implementations. The fast kernel uses four bilinear samples.
H42 checks a five-sample integral and a 4×4 transfer table. The original
preintegration case relied on interpreter agreement. The new one checks
all four output channels independently.

H43 binds a 3×4 camera matrix through the [case constants](../../docs/kir-spec.md#61-standalone-g13-bindings).
Three [renderers](volume.py) composite three samples per pixel. The
pinned regular variant multiplies opacity by literal zero, so its 32
transparent pixels provide limited numerical evidence. Final-byte replay
checks 5,055 samples against independently computed exit distances and
requires all 384 camera reads. Hardware checks the full returned arena.

H44 exercises [17-tap convolution](convolution.py) on clamped textures
and on zero-padded shared tiles. The two blocks exchange no state.
Each reads its border from neighboring input pixels. H45 filters a 4×4×2
volume with eleven signed taps. It exercises both unrolled and remainder
loops, clamps both ends of the output range and checks each byte store.

H44 uses symmetric weights. H46 reruns the same four shaders with
asymmetric weights to detect a reversed table. The checker requires
different input and expected-output hashes with identical PTX and
instruction traces. The inventory preserves the original H44 attribution.

### H47 Sobel filter

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H47a · Texture](results/h47a-live.jsonl) | 1 | [518/634 (81.70%)](results/h47a-coverage.json) | 0.16 | 32 |
| [H47b · Shared tile](results/h47b-live.jsonl) | 1 | [519/634 (81.86%)](results/h47b-coverage.json) | 0.16 | 32 |

Both kernels filter a 32×4 image with clamped borders. The reference
halves the sum of absolute horizontal and vertical gradients and clips
56 pixels to 255. H47a writes individual bytes. H47b packs four pixels
per store and uses 160 shared bytes per block. The independent replay
checks all five 16-bit arguments, alignment padding and four barriers
across the two blocks.

### H48 Flags, FFT padding and heightmap

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H48a · Visibility and validation](results/h48a-live.jsonl) | 2 | [521/634 (82.18%)](results/h48a-coverage.json) | 0.32 | 64 |
| [H48b · FFT padding](results/h48b-live.jsonl) | 2 | [523/634 (82.49%)](results/h48b-coverage.json) | 0.32 | 64 |
| [H48c · Ocean heightmap](results/h48c-live.jsonl) | 1 | [524/634 (82.65%)](results/h48c-coverage.json) | 0.16 | 32 |

H48a checks 61 line-of-sight flags including equal peaks. A separate
graph validation case has exactly one lane outside the relative error
threshold. Both preserve three trailing sentinel bytes. H48b wraps a
5×3 kernel around the origin of an 8×8 tile and checks all 49 unwritten
cells. The data-padding kernel extends a 5×5 image with different border
widths on the two axes. H48c reads only the real half of each complex
value. Replay checks each lane’s eight-byte input stride, four-byte
output stride and destination across two blocks.

### H49 Ray angles and bilateral filtering

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H49a · Ray elevation](results/h49a-live.jsonl) | 1 | [525/634 (82.81%)](results/h49a-coverage.json) | 0.16 | 32 |
| [H49b · Bilateral filter](results/h49b-live.jsonl) | 1 | [526/634 (82.97%)](results/h49b-coverage.json) | 0.16 | 32 |

H49a samples a 33×1 height texture at unit intervals and compares each
elevation with the arctangent of its signed slope. H49b applies a 3×3
bilateral filter to an 8×4 image with clamped borders. RGB distance
determines the range weight for all four channels. Replay checks 192
constant reads, 288 exponentials and all 32 packed stores.

### H50 to H53 Video, textures and transforms

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H50a · Pack and resize planar BGR](results/h50a-live.jsonl) | 2 | [528/634 (83.28%)](results/h50a-coverage.json) | 0.32 | 64 |
| [H50b · Resize NV12](results/h50b-live.jsonl) | 1 | [529/634 (83.44%)](results/h50b-coverage.json) | 0.16 | 32 |
| [H50c · NV12 to BGR](results/h50c-live.jsonl) | 1 | [530/634 (83.60%)](results/h50c-coverage.json) | 0.16 | 32 |
| [H51a · Volume texture](results/h51a-live.jsonl) | 1 | [531/634 (83.75%)](results/h51a-coverage.json) | 0.16 | 32 |
| [H51b · Cube face](results/h51b-live.jsonl) | 1 | [532/634 (83.91%)](results/h51b-coverage.json) | 0.16 | 32 |
| [H51c · Blend 2D texture](results/h51c-live.jsonl) | 1 | [533/634 (84.07%)](results/h51c-coverage.json) | 0.16 | 32 |
| [H52a · Walsh transforms](results/h52a-live.jsonl) | 2 | [535/634 (84.38%)](results/h52a-coverage.json) | 0.32 | 64 |
| [H52b · Haar transform](results/h52b-live.jsonl) | 1 | [536/634 (84.54%)](results/h52b-coverage.json) | 0.16 | 32 |
| [H52c · Sobol points](results/h52c-live.jsonl) | 1 | [537/634 (84.70%)](results/h52c-coverage.json) | 0.16 | 32 |
| [H53a · RGBA rotation](results/h53a-live.jsonl) | 1 | [538/634 (84.86%)](results/h53a-coverage.json) | 0.16 | 32 |
| [H53b · Grayscale](results/h53b-live.jsonl) | 1 | [539/634 (85.02%)](results/h53b-coverage.json) | 0.16 | 32 |

H50 packs ten frames into interleaved BGR and resizes two cropped images.
The NV12 case checks every luma and chroma byte and preserves four bytes of
padding per row. Conversion uses 36-byte input rows and three FP32 output
planes. Each UV pair contributes to a 2×2 square.

H51 generates textures in standalone buffers. The checker verifies each
lane’s channel order and allows the second green store only on the chosen
cube face. It checks row and slice padding in the 3D case and reads the old
red and green channels before blending in the 2D case.

H52 compares two 128-point Walsh transforms and a separate radix-four
stage against Hadamard matrix products. The Haar test packs six levels
of detail and the final approximation into disjoint words. The Sobol
test checks 128 points in each of two dimensions against direct Gray codes.

H53 rotates an 8×4 normalized texture by 0.25 radians. It also checks
64 in-place grayscale conversions using FP64 coefficients and two pixels
per lane. H51 and H53 cover kernel execution only. Direct3D and NvSci
resource sharing remain untested.

### H54 to H55 Bitonic sorting and recursive filters

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H54a · Shared sort](results/h54a-live.jsonl) | 1 | [540/634 (85.17%)](results/h54a-coverage.json) | 0.16 | 32 |
| [H54b · Global sort](results/h54b-live.jsonl) | 1 | [541/634 (85.33%)](results/h54b-coverage.json) | 0.16 | 32 |
| [H55a · Simple recursive filter](results/h55a-live.jsonl) | 1 | [542/634 (85.49%)](results/h55a-coverage.json) | 0.16 | 32 |
| [H55b · Recursive Gaussian](results/h55b-live.jsonl) | 1 | [543/634 (85.65%)](results/h55b-coverage.json) | 0.16 | 32 |

H54 sorts 47 unsigned keys with duplicates and high bits set. The shared
sort preserves three leading and two trailing words. The global sort uses
one warp and a separate 17-word buffer for padding. Replay checks all 21
stages against an independent pairing schedule and verifies both buffers.
These standalone kernels do not exercise dynamic child launches.

H55 filters a 32×5 RGBA image with one column per lane. Replay checks all
544 loads and 320 stores per kernel, including the read of each intermediate
pixel before its replacement. The reference rounds feedback terms to FP32
and packs the forward pass before combining the two directions. All 640
output bytes must match exactly.

### H56 to H57 Bindless textures and image scans

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H56a · Mipmap surface](results/h56a-live.jsonl) | 1 | [544/634 (85.80%)](results/h56a-coverage.json) | 0.16 | 32 |
| [H56b · Bindless rendering](results/h56b-live.jsonl) | 1 | [545/634 (85.96%)](results/h56b-coverage.json) | 0.16 | 32 |
| [H57a · Row scan](results/h57a-live.jsonl) | 1 | [546/634 (86.12%)](results/h57a-coverage.json) | 0.16 | 32 |
| [H57b · Column scan](results/h57b-live.jsonl) | 1 | [547/634 (86.28%)](results/h57b-coverage.json) | 0.16 | 32 |

H56 checks two standalone kernels using software texture descriptors. The
first averages four clamped taps per pixel and writes an 8×4 surface. The
second reads a 64-bit handle at runtime, selects level one at LOD 0.75
and flips the vertical coordinate. Replay checks each descriptor and
texel address against the guarded layout. The renderer already passed
simulation on a smaller case, so simulation gains one distinct entry.

H57 checks inclusive prefix sums. The horizontal case uses a 1,536-byte
row and three full warps. Explicit shared zeroing covers unused warp totals.
Only this case permits the XOR shuffle with immediate 3. The vertical
case processes 135 bands of eight rows. All eight warps converge at 406
barriers. Each of the 34,560 input words is read and replaced by its owner.

### H58 Warp-aggregated atomics

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H58a · Positive filter](results/h58a-live.jsonl) | 1 | [548/634 (86.44%)](results/h58a-coverage.json) | 0.16 | 32 |
| [H58b · Bucket indices](results/h58b-live.jsonl) | 1 | [549/634 (86.59%)](results/h58b-coverage.json) | 0.16 | 32 |
| [H58c · Signed maxima](results/h58c-live.jsonl) | 1 | [550/634 (86.75%)](results/h58c-coverage.json) | 0.16 | 32 |

H58 uses one warp per launch so the order of reservations is deterministic.
Sixteen noncontiguous lanes pass the filter. Replay tracks undefined
broadcast results from the other lanes until a select discards them.
The bucket mapper reserves five disjoint ranges and checks the final
counters alongside all 32 indices. The signed maximum kernel includes
two buckets containing only negative values. Each group must issue exactly
one atomic from its first participating lane. Cross-warp contention and
ordering remain outside these cases.

### H59–H63 Warp partition, transforms and control flow

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H59a · Odd/even warp partition](results/h59a-live.jsonl) | 1 | [551/634 (86.91%)](results/h59a-coverage.json) | 0.16 | 32 |
| [H60a · Bloom](results/h60a-live.jsonl) | 1 | [552/634 (87.07%)](results/h60a-coverage.json) | 0.16 | 32 |
| [H60b · Ocean spectrum](results/h60b-live.jsonl) | 1 | [553/634 (87.22%)](results/h60b-coverage.json) | 0.16 | 32 |
| [H61a · FFT postprocess](results/h61a-live.jsonl) | 1 | [554/634 (87.38%)](results/h61a-coverage.json) | 0.16 | 32 |
| [H61b · FFT preprocess](results/h61b-live.jsonl) | 1 | [555/634 (87.54%)](results/h61b-coverage.json) | 0.16 | 32 |
| [H61c · Fused FFT product](results/h61c-live.jsonl) | 1 | [556/634 (87.70%)](results/h61c-coverage.json) | 0.16 | 32 |
| [H62a · Delay](results/h62a-live.jsonl) | 1 | [557/634 (87.85%)](results/h62a-coverage.json) | 0.16 | 32 |
| [H62b · Clock loop](results/h62b-live.jsonl) | 1 | [558/634 (88.01%)](results/h62b-coverage.json) | 0.16 | 32 |
| [H62c · Ready flag](results/h62c-live.jsonl) | 1 | [559/634 (88.17%)](results/h62c-coverage.json) | 0.16 | 32 |
| [H62d · Assertion success](results/h62d-live.jsonl) | 1 | [560/634 (88.33%)](results/h62d-coverage.json) | 0.16 | 32 |
| [H62e · Timeout](results/h62e-live.jsonl) | 1 | [561/634 (88.49%)](results/h62e-coverage.json) | 0.16 | 32 |
| [H63a · Sine wave](results/h63a-live.jsonl) | 1 | [562/634 (88.64%)](results/h63a-coverage.json) | 0.16 | 32 |

H59 checks a noncontiguous partition of 32 lanes. Three leader atomics
produce an odd count of 15, odd sum of 373 and even sum of 430. H60
checks a clamped 8×4 bloom filter with a shared apron and an ocean
spectrum with nonzero time and mirrored complex inputs.

H61 checks three 4×8 packed FFT stages against [complex references](fourier.py).
Only the same lane may rewrite a self-paired bin. Two skipped bins retain
their markers. Improved angle reduction and residual correction removed
errors of up to 8 ULP in preprocessing and 64 ULP in the fused product
on these fixtures. General sine and cosine remain approximate.

The first postprocess dispatch passed the numerical comparison but failed
the byte check. Two imaginary components had negative zero on the GPU.
An isolated eight-lane multiply confirmed that opcode `0x1a` preserves
the product sign. The interpreter, Tier-1 simulator and byte replay now
agree with the unchanged shader. Only passing reruns count above.

H62 checks two bounded clock loops (26 and 13 taken backedges), a
pre-set ready flag, the successful assertion path and a one-lane timeout.
Replay checks all nine volatile polls and 18 fences on the timeout path.
The flag is 1 after 90 virtual ticks for an 80-tick threshold. The four
cases without stores check completion and unchanged memory. These launches
do not establish wall-clock duration or progress under contention.

H63 checks 32 sine-wave heights with a nonzero phase against the sample’s
inlined polynomial and cross-checks the reference within `1e-7` of the
double-precision formula. This covers the compute kernel alone.
All 384 timed replays across H59–H63 had intact guards, zero reported
mismatches and no increase in the GPU recovery counter.

### H64–H65 Image callbacks

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H64a · Sobel and threshold](results/h64a-live.jsonl) | 1 | [563/634 (88.80%)](results/h64a-coverage.json) | 0.16 | 32 |
| [H65a · Shared box filter](results/h65a-live.jsonl) | 1 | [564/634 (88.96%)](results/h65a-coverage.json) | 0.16 | 32 |

H64 selects Sobel from the module’s global function table, then applies
a threshold of 150. Replay checks all nine clamped samples per pixel
and each lane’s two function ID loads. The 32×4 image has 100 white
pixels and 28 black pixels.

H65 selects the box filter and checks a single four-pixel output row
against `[44, 83, 95, 86]`. Every lane in the PTX writes the same global
pointer, so the launch has one lane and one block. The third shared row
is explicitly zeroed to match a black lower neighbor. Replay checks
the indirect arguments, 5,916-byte private frame, three barriers,
and the two words of the published callback. The other lanes and
concurrent pointer publication remain unverified.

### H66–H68 Device vectors, Sobol and cache segments

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H66a · Allocate vector](results/h66a-live.jsonl) | 1 | [565/634 (89.12%)](results/h66a-coverage.json) | 0.16 | 32 |
| [H66b · Push](results/h66b-live.jsonl) | 1 | [566/634 (89.27%)](results/h66b-coverage.json) | 0.16 | 32 |
| [H66c · Pop](results/h66c-live.jsonl) | 1 | [567/634 (89.43%)](results/h66c-coverage.json) | 0.16 | 32 |
| [H66d · Delete](results/h66d-live.jsonl) | 1 | [568/634 (89.59%)](results/h66d-coverage.json) | 0.16 | 32 |
| [H66e · Placement int](results/h66e-live.jsonl) | 1 | [569/634 (89.75%)](results/h66e-coverage.json) | 0.16 | 32 |
| [H66f · Placement complex](results/h66f-live.jsonl) | 1 | [570/634 (89.91%)](results/h66f-coverage.json) | 0.16 | 32 |
| [H67a · Sobol32](results/h67a-live.jsonl) | 1 | [571/634 (90.06%)](results/h67a-coverage.json) | 0.16 | 32 |
| [H67b · Sobol64](results/h67b-live.jsonl) | 1 | [572/634 (90.22%)](results/h67b-coverage.json) | 0.16 | 32 |
| [H68a · Cache segments](results/h68a-live.jsonl) | 1 | [573/634 (90.38%)](results/h68a-coverage.json) | 0.16 | 32 |

H66 runs six independent, single-lane `newdelete` cases. The allocator
encounters three occupied slots across two allocations. Push and pop
use a preloaded stack. Deletion frees the data slot before the object.
Each heap case checks all 1,048,640 bytes, including unrelated markers.
The two placement cases exercise virtual calls, shared atomics and two
barriers. They do not establish concurrent access or heap persistence
across launches.

H67 crossed **90% hardware coverage**. Each initializer writes two Sobol
states per lane for 32 lanes. The fixture advances one point at a time
and samples indices 0, 3, …, 93. Final instruction replay independently
computes each point from its Gray code and verifies every direction word
and intermediate state write. This covers initialization only.

H68 runs `simpleAttributes` with two single-lane blocks. One doubles
word 0 three times. The other updates words 18 and 9 using xorshift32.
Replay checks both block orders and three increments per shared counter.
This checks indexing and updates. CUDA cache policy and concurrent
writers remain untested.

### H69 Cooperative reductions

| Reviewed group | New | Cumulative hardware coverage | Gain (pp) | Timed replays |
| --- | ---: | ---: | ---: | ---: |
| [H69a · INT32 · 128 threads](results/h69a-live.jsonl) | 1 | [574/634 (90.54%)](results/h69a-coverage.json) | 0.16 | 32 |
| [H69b · FP32 · 128 threads](results/h69b-live.jsonl) | 1 | [575/634 (90.69%)](results/h69b-coverage.json) | 0.16 | 32 |
| [H69c · FP64 · 128 threads](results/h69c-live.jsonl) | 1 | [576/634 (90.85%)](results/h69c-coverage.json) | 0.16 | 32 |
| [H69d · INT32 · 256 threads](results/h69d-live.jsonl) | 1 | [577/634 (91.01%)](results/h69d-coverage.json) | 0.16 | 32 |
| [H69e · FP32 · 256 threads](results/h69e-live.jsonl) | 1 | [578/634 (91.17%)](results/h69e-coverage.json) | 0.16 | 32 |
| [H69f · FP64 · 256 threads](results/h69f-live.jsonl) | 1 | [579/634 (91.32%)](results/h69f-coverage.json) | 0.16 | 32 |
| [H69g · INT32 · 512 threads](results/h69g-live.jsonl) | 1 | [580/634 (91.48%)](results/h69g-coverage.json) | 0.16 | 32 |
| [H69h · FP32 · 512 threads](results/h69h-live.jsonl) | 1 | [581/634 (91.64%)](results/h69h-coverage.json) | 0.16 | 32 |
| [H69i · FP64 · 512 threads](results/h69i-live.jsonl) | 1 | [582/634 (91.80%)](results/h69i-coverage.json) | 0.16 | 32 |
| [H69j · INT32 · 1024 threads](results/h69j-live.jsonl) | 1 | [583/634 (91.96%)](results/h69j-coverage.json) | 0.16 | 32 |
| [H69k · FP32 · 1024 threads](results/h69k-live.jsonl) | 1 | [584/634 (92.11%)](results/h69k-coverage.json) | 0.16 | 32 |

The [new cases](cooperative.py) give every warp a distinct subtotal.
The expected sums for 128, 256, 512 and 1,024 threads are 8,297, 22,766,
70,134 and 238,590. Integer-valued inputs keep every intermediate
exactly representable in FP32 and FP64. The earlier uniform cases
remain in the suite with their original synchronization behavior.

The CPU runs the original PTX through KIR. The [ordered rendezvous](../../docs/kir-spec.md#44-barriers-warp-collectives-and-opaque-intrinsics)
checks its trace and replaces the shared arrival counter and polling
loop in the compiled copy. Replay checks each lane’s two inputs,
one writer per warp, both elected warps, every partial and result
word, all four barriers and the final loop over two tile totals.
These results establish the specialized launches. They leave arbitrary
cross-warp polling unverified.

The 1,024-thread FP64 variant passed offline replay at H69. Its original
register footprint allowed 18 resident warps. H70 qualified it on hardware.

### H70 Full threadgroups

The original PTX modules, inputs and 1,024-thread blocks ran with
`--g13 --O3 --fp strict` and buffer guards. Each median covers 32 timed
Direct IOGPU replays on the M1 Ultra. The original shaders did not fit,
so there is no hardware timing baseline for these launches.

| Entry | Register groups | Resident warps | Shader bytes | GPU p50 | Cumulative hardware coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| [H70a · 32×32 driver GEMM](results/h70a-live.jsonl) | 14 → 13 | 28 → 32 | 5,172 → 5,146 | 27.375 µs | [585/634 (92.27%)](results/h70a-coverage.json) |
| [H70b · FP64 reduce7](results/h70b-live.jsonl) | 19 → 11 | 20 → 32 | 15,064 → 14,662 | 113.625 µs | [586/634 (92.43%)](results/h70b-coverage.json) |
| [H70c · FP64 ordered reduction](results/h70c-live.jsonl) | 21 → 13 | 18 → 32 | 39,952 → 39,342 | 91.875 µs | [587/634 (92.59%)](results/h70c-coverage.json) |

When register pressure prevents an unspilled O3 region from fitting,
the case compiler retries with [temporary reuse](../../crates/agx-codegen/src/regions/compact.rs).
Inputs and block state stay reserved. The pass tracks individual definitions
inside one straight-line expansion, skips memory and control flow, and
remaps all result words together. The original remains the fallback if
the retry fails to fit.

Independent checks covered all 1,024 matrix elements, the two block sums
2,098,176 and 6,292,480, and the ordered sum 238,590. All replays matched,
guards held and the recovery counter stayed at 1.

### H71 Sobol estimators

| Entry | Private bytes per lane | GPU p50 | Cumulative hardware coverage |
| --- | ---: | ---: | ---: |
| [H71a · Sobol32](results/h71a-live.jsonl) | 940 | 480.375 µs | [588/634 (92.74%)](results/h71a-coverage.json) |
| [H71b · Sobol64](results/h71b-live.jsonl) | 1,764 | 984.209 µs | [589/634 (92.90%)](results/h71b-coverage.json) |

Two eight-lane blocks draw 43 points from independent x and y states.
The first 11 lanes draw three points and the rest draw two. The integer
circle test expects 20 and 17 hits per block. [Replay](spill.py) checks
every local state update, spill ownership and initialization, and the
indirect parameter bytes. Both block orders agreed offline. Each O3 strict
case passed 32 timed Direct IOGPU replays with intact guards and no
recovery increase. These fixtures start with known states and do not
measure random number quality.

### H72 Asian option payoffs

| Entry | Shared bytes used | GPU p50 | Cumulative hardware coverage |
| --- | ---: | ---: | ---: |
| [H72a · FP32](results/h72a-live.jsonl) | 32 | 38.250 µs | [590/634 (93.06%)](results/h72a-coverage.json) |
| [H72b · FP64](results/h72b-live.jsonl) | 64 | 91.167 µs | [591/634 (93.22%)](results/h72b-coverage.json) |

The two [pricing fixtures](execution_cases.py) average five prices per
path. With spot 80 and strike 55, the eight payoffs are 0, 10, 0, 20, 5,
0, 15 and 0. Replay checks each price load, partial sum and barrier through
the final total of 50. The software division loops repeat 24 times in
FP32 and 54 in FP64. Each case passed 32 timed O3 strict replays with
intact guards and no recovery increase. Path generation is separate.

### H73 Asian option paths

| Entry | Loop backedges taken | GPU p50 | Cumulative hardware coverage |
| --- | ---: | ---: | ---: |
| [H73a · FP32](results/h73a-live.jsonl) | 72 | 79.125 µs | [592/634 (93.38%)](results/h73a-coverage.json) |
| [H73b · FP64](results/h73b-live.jsonl) | 275 | 751.625 µs | [593/634 (93.53%)](results/h73b-coverage.json) |

Each [control](check_samples.py) uses two lanes, three time steps, zero
drift and zero volatility. Replay checks each option and XORWOW state
load and all six time-major ratios against exactly 1.0. Both passed
32 timed O3 strict replays with intact guards and no recovery increase.
The zero inputs leave generator quality and nonzero volatility untested.

### H74 Private atomic control

[One lane](results/h74a-live.jsonl) reached [594/634 (93.69%)](results/h74a-coverage.json).
It applies ten operations in each of 50 rounds to a zeroed 40-byte
allocation. Replay checks 596 atomic instructions including 47 increment
and 49 decrement retries. Wraparound leaves the counters at 14 and 88.
All 32 timed O3 strict replays passed with intact guards and no recovery
increase. GPU p50 was 158.291 µs. The [isolated dispatch](../../docs/kir-spec.md#61-standalone-g13-bindings)
uses device scope and excludes concurrent CPU and peer access.

### H75 Monte Carlo pricing

[One block of 256 lanes](results/h75a-live.jsonl) reached
[595/634 (93.85%)](results/h75a-coverage.json). With zero drift and
volatility, each payoff is 2. [Replay](pricing.py) checks both shared
arrays, five reduction rounds per warp and the final eight-warp merge.
The sum was 512 and the sum of squares was 1,024. All 32 timed O3 strict
replays passed with intact guards and no recovery increase. GPU p50 was
73.917 µs. This checks one option on one GPU.

### H76 XORWOW points

[One lane](results/h76a-live.jsonl) reached [596/634 (94.01%)](results/h76a-coverage.json).
A [seed-one reference](monte_carlo.py) checks all 16 coordinates, eight
circle flags and the atomic total of six hits. The four-lane simulation
advances each sequence by 2⁶⁷ steps using repeated squaring over GF(2).
It gives different points and the same total. Only sequence zero ran
on hardware. Replay rejects any matrix access in that launch. All 32
timed O3 strict replays passed with intact guards and no recovery increase.
GPU p50 was 97.500 µs. Vulkan interoperability remains untested.

### H77 Interval Newton

[One lane](results/h77a-live.jsonl) reached [597/634 (94.16%)](results/h77a-coverage.json).
For thread zero the polynomial is (x − 1)². Starting from [0, 2], the
recursive solver returned one interval [1, 1]. [Replay](newton.py)
checks all nine parameter words, private storage and both endpoints.
The 2,430,184-byte shader took one recursive backedge. All 32 timed
O3 strict replays passed with intact guards and no recovery increase.
GPU p50 was 1,225.167 µs. This case checks a known double root and
leaves wider inputs and root completeness for further study.

### H78 Collective split barrier

[One 16×16 tile](results/h78a-live.jsonl) reached [598/634 (94.32%)](results/h78a-coverage.json).
The [launch check](../../crates/kir/src/interp/split.rs) observed two
complete rounds of 256 arrivals before substituting CTA synchronization.
[Shader replay](silicon.py) verified each copy, row and column read,
40 warp fences and three CTA barriers. All 256 outputs matched the
integer matrix product exactly. The 32 timed O3 strict replays had a
GPU p50 of 36.750 µs, intact guards and no recovery increase.
The multistage producer and consumer kernel remains simulation-only.

### H79 XORWOW initialization

[The reference](monte_carlo.py) squares the XORWOW transition 67 times
over GF(2) and checks the first 3,200 bytes of the PTX jump table.
One, two and four lanes passed offline. The two-lane hardware case
checked the initial state, the first subsequence, all 420 matrix-word
reads, zeroed Box-Muller fields and untouched padding. The first two
modules contain the same entry name and count separately by file.

| Module | Cumulative hardware coverage | GPU p50 |
| --- | ---: | ---: |
| [Pi estimator](results/h79a-live.jsonl) | [599/634 (94.48%)](results/h79a-coverage.json) | 252.125 µs |
| [Asian options](results/h79b-live.jsonl) | [600/634 (94.64%)](results/h79b-coverage.json) | 168.833 µs |
| [Multi-GPU pricing](results/h79c-live.jsonl) | [601/634 (94.79%)](results/h79c-coverage.json) | 247.083 µs |

### H80 XORWOW estimators

[Two estimators](results/h80a-live.jsonl) consumed independent seed-1
states. The offline 21-point control includes a partial final iteration.
On hardware, eight lanes each drew three points. FP32 uses two random
words per point and FP64 uses four. [Replay](silicon.py) verified each
partial hit count, all four barriers and the final reduction.

| Precision | Hits | [Cumulative hardware coverage](results/h80a-coverage.json) | GPU p50 |
| --- | ---: | ---: | ---: |
| FP32 | 23/24 | 602/634 (94.95%) | 12.791 µs |
| FP64 | 20/24 | 603/634 (95.11%) | 98.417 µs |

Across H79 and H80 all 160 timed O3 strict replays passed with intact
guards and no recovery increase. FP32 estimator p99 reached 1,600.167 µs.
These small controls qualify execution only. They do not measure random
number quality or end-to-end application performance.

### H81 Quasirandom samples

[Two kernels](results/h81a-live.jsonl) reached [605/634 (95.43%)](results/h81a-coverage.json).
The [independent generator](quasirandom.py) reproduced all 93 direction
words from the sample's CPU reference. At seed `0x7fffffd1`, replay
checked 2,691 constant reads and 96 output values. All values matched
the CPU reference. GPU p50 was 28.375 µs.

The offline endpoint control reaches index `0x7fffffff`. In dimensions
zero and one, the CPU sample adds one to the maximum signed integer
and returned −1 in the local build. The unsigned PTX converts the sum
to FP32 and produces +1. This endpoint remains outside the hardware case.

The inverse-normal control checks 32 central quantiles. Buffer guards
ensure the supplied input has a nonzero offset. A null pointer selects a
different distribution of inputs. Every output matched the FP32
approximation exactly and agreed with the sample's double reference
within 2×10⁻⁷. GPU p50 was 23.584 µs. The logarithmic tails remain
untested. Both launches passed 32 timed O3 strict replays each with
intact guards and no recovery increase.

### H82 Two-body integration

[Two lanes](nbody.py) load masses 2 and 4 at (0,0,0) and (1,1,1).
Unit softening gives squared radii 1 and 4. With a time step and damping
of 0.5, both lanes have nonzero acceleration. Replay checks constant
reads, the entire shared tile, both barriers and each output word.
All positions, velocities and fourth components matched exactly across
64 timed O3 strict replays with intact guards and no recovery increase.

| Precision | Cumulative hardware coverage | GPU p50 | GPU p99 |
| --- | ---: | ---: | ---: |
| [FP32](results/h82a-live.jsonl) | [606/634 (95.58%)](results/h82a-coverage.json) | 21.250 µs | 2,248.209 µs |
| [FP64](results/h82b-live.jsonl) | [607/634 (95.74%)](results/h82b-coverage.json) | 353.416 µs | 2,051.959 µs |

The 7,448,760-byte FP64 shader includes 128 unrolled interactions.
Only the two-body remainder executes here. Full tiles, multiple tiles
and OpenGL interoperability remain untested.

### H83 Eigenvalue bisection

[Two bisection kernels](results/h83a-live.jsonl) reached
[609/634 (96.06%)](results/h83a-coverage.json). The [cases](eigen.py)
pass `{"buf_at":["b",4]}` so the first off-diagonal read at index −1
finds a zero inside the allocation. Replay checks each shared endpoint,
matrix read, flag exchange and output. Both launches completed 32 timed
O3 strict replays each with intact guards and no recovery increase.

| Kernel | Result | CTA barriers | GPU p50 |
| --- | --- | ---: | ---: |
| Small matrix, one lane | 2.28125 at index 0 | 49 | 133.250 µs |
| One eigenvalue per interval, two lanes | 1.53125 and 2.53125 | 21 | 101.625 µs |

The second matrix has equal diagonal entries 2.03125 and off-diagonal
0.5. The roots match both its trace and determinant. These small inputs
leave large-matrix partitioning and multi-interval compaction untested.

### H84 Interval compaction

[Two further bisection cases](eigen.py) passed [64 timed O3 strict replays](results/h84a-live.jsonl)
on the M1 Ultra. Both used one two-lane CTA, retained intact guards and
left the recovery counter at 1. Each row adds one distinct entry to
[hardware coverage](results/h84a-coverage.json).

| Kernel | Result | CTA barriers | Flag exchanges | GPU p50 | Cumulative |
| --- | --- | ---: | ---: | ---: | ---: |
| Multi-interval refinement | 3.53125 and 4.53125 with ranks 1 and 2 | 44 | 10 | 253.250 µs | 610/634 (96.21%) |
| Large-matrix partition | Four singleton intervals in rank order 1, 3, 2, 4 | 43 | 6 | 244.084 µs | 611/634 (96.37%) |

The first case splits [3, 5] for a symmetric matrix with diagonal 4.03125
and off-diagonal 0.5. The second partitions [1, 5] around four diagonal
values from 1.25 through 4.25. [Replay](results/h84a-preflight.jsonl)
checks the packed 16-bit counters and all 56 reads of the 128-byte
argument block. This case emits zero follow-up blocks. A separate
six-root offline experiment also reported zero blocks despite two
non-singleton intervals. Its reduced launch needs investigation and
does not count toward qualification.

### H85 Jacobi residuals

The [Jacobi controls](jacobi.py) use one 32-lane CTA and an initial
accumulator of 3. Each passed [32 timed O3 strict replays](results/h85a-live.jsonl)
on the M1 Ultra with exact results, intact guards and no change in
the recovery count. [Coverage](results/h85a-coverage.json) counts each kernel once.

| Kernel | Accumulated value | FP64 additions under lock | GPU p50 | Cumulative |
| --- | ---: | ---: | ---: | ---: |
| Final absolute error over 512 values | 112.875 | 1 | 73.542 µs | 612/634 (96.53%) |
| Eight Jacobi updates across 512 columns | 5.0 | 9 | 566.125 µs | 613/634 (96.69%) |

Each row couples its diagonal to column 511−i. The test recomputes
all eight signed corrections from the matrix and checks the updated
vector. [Instruction replay](results/h85a-preflight.jsonl) checks every
lock exchange, fence and word transfer. Out-of-tile shuffle data stays
unknown until discarded by a select. Concurrent lock contenders,
multi-CTA convergence and CUDA Graph orchestration remain untested.

### H86 Black–Scholes

One lane prices a pair of options with stock/strike ratios 2 and 0.5,
maturities 1 and 4, zero rates and volatility 29/64. The original O3
strict run [stopped before timing](results/h86-strict-mismatch.json).
The second call differed by four ULPs. A Metal probe of the two relevant
`exp2` inputs reproduced the difference when propagated through the
sample's normal-CDF polynomial.

| FP32 input | Host result | Metal fast::exp2 |
| --- | --- | --- |
| 0xbd8f8e86 | 0x3f73dbed | 0x3f73dbec |
| 0xbf88f8e8 | 0x3ef3dbee | 0x3ef3dbec |

[O3 strict-exp2](results/h86a-preflight.jsonl) replaced six native
exponentials with explicit polynomial arithmetic. Shader size grew from
13,336 to 15,750 bytes. The PTX, case and exact expected prices stayed
unchanged. Calls and puts satisfy parity and agree with the analytical
formula within 0.000002. All [32 timed replays](results/h86a-live.jsonl)
passed on the M1 Ultra with intact guards and no recovery increase.
GPU p50 was 76.792 µs at [614/634 (96.85%)](results/h86a-coverage.json).

### H87 Binomial tree

The [one-option case](pricing.py) supplies a flat terminal payoff of 2
and weights 0.5 and 0.5−1/2048 through `d_OptionData`. One 128-thread
CTA executes all 2,048 backward steps. [Replay](results/h87a-preflight.jsonl)
checks the 4,096 barriers, neighbor exchanges and single global store.
The verifier checks all 4,096 bytes of `d_CallValue` and the untouched
guarded buffer. The price 0.73557979 agrees with 2 × (2047/2048)²⁰⁴⁸
within 0.000001. Nonuniform terminal payoffs remain untested.

The M1 Ultra passed [32 timed O3 strict replays](results/h87a-live.jsonl)
with intact guards and no recovery increase. GPU p50 was 1,960.459 µs
at [615/634 (97.00%)](results/h87a-coverage.json).

### H88–H89 Cooperative groups

Each kernel used one 32-thread CTA on the M1 Ultra. Both passed
32 timed O3 strict replays each with exact output, intact guards
and recovery count 1 → 1.

| Step | Check | GPU p50 | Cumulative |
| --- | --- | ---: | ---: |
| [H88](results/h88a-live.jsonl) | Sum of −30 through 33 equals 96 | 45.167 µs | [616/634 (97.16%)](results/h88a-coverage.json) |
| [H89](results/h89a-live.jsonl) | Rank sums of 496 for the block and 120 for each 16-lane tile | 72.417 µs | [617/634 (97.32%)](results/h89a-coverage.json) |

[Grid replay](grid_barrier.py) checks five block barriers, ten butterfly
shuffles and one release increment of the grid counter. Lane zero must
observe the phase change on its first acquire. Cross-block progress
remains untested. [Group replay](print_cases.py) verifies the four
device messages, all partial sums and both reservation orders for
the two identical tile records.

### H90 Split-barrier normalization

The [normalization case](grid_barrier.py) uses a single 32-lane CTA.
Two signed 64-element vectors have dot product 64. Every component
must be divided by 8 and the FP64 norm must equal 8. The original CPU
execution proves both 32-lane arrival rounds before the compiler replaces
them with CTA barriers. [Replay](results/h90a-preflight.jsonl) checks
all seven barriers and 40 shuffles. The grid counter toggles twice and
returns to zero. Neither fallback poll may execute.

The M1 Ultra passed [32 timed O3 strict replays](results/h90a-live.jsonl)
with intact guards and no recovery increase. GPU p50 was 262.709 µs
at [618/634 (97.48%)](results/h90a-coverage.json). This adds one
hardware entry and one new case for an already simulated entry.

### H91 Marching cubes

The [three cases](marching.py) qualify the original PTX for a single
occupied voxel. The classifier checks all eight vertex counts and occupancy
flags in a 2×2×2 volume. The flat triangle uses edges 0, 8 and 3. The
analytic field interpolates finite differences on edges 10, 6 and 5.
[Replay](results/h91a-preflight.jsonl) checks texture fetches, parameter
offsets, shared edge storage, all positions and normals, and the untouched
fourth slot. The cases use only the table rows they need.

The M1 Ultra passed [96 timed O3 strict replays](results/h91a-live.jsonl)
with exact outputs, intact guards and no recovery increase. GPU p50 was
21.750 µs for classification, 129.667 µs for flat normals and 92.334 µs
for interpolated normals. [Direct coverage](results/h91a-coverage.json)
reached 621/634 (97.95%). Full-volume rendering remains untested.

### H92 Conjugate gradient

[Both solvers](conjugate.py) solve a 32-row CSR system with diagonal 2
in one iteration. The multi-block entry starts at alternating ±0.25
and solves for ±0.75. The multi-device entry initializes its own inputs
and solves for 0.5. [Replay](results/h92a-preflight.jsonl) checks every
CSR access, the FP64 dot products 32, 64 and 0, the grid counters, the
accumulator locks and the final zero residual. The peer group contains
only device zero. No cross-device communication or multi-CTA progress
is claimed.

The M1 Ultra passed [64 timed O3 strict replays](results/h92a-live.jsonl)
with exact outputs, intact guards and no recovery increase. GPU p50 was
351.917 µs for the multi-block entry and 387.334 µs for the multi-device
entry. [Direct coverage](results/h92a-coverage.json) reached 623/634 (98.26%).

### H93 DXT1 compression

[One 4×4 block](dxtc.py) alternates red and black pixels. The two warps
search 992 four-color and 160 three-color candidates. Partition 43 wins.
Its RGB565 endpoints pack to `0x0000f800` and the selectors to `0x44444444`.
[Offline replay](results/h93a-preflight.jsonl) checks both warp orders,
the sort, all six reduction stages and each lane’s 5,756-byte private
frame. This case checks exact encoding of two colors, leaving compression
quality on natural images unmeasured.

The M1 Ultra passed [32 timed O3 strict replays](results/h93a-live.jsonl)
with exact output, intact guards and no recovery increase. GPU p50 was
5,434.125 µs. [Direct coverage](results/h93a-coverage.json) reached
624/634 (98.42%).

### H94 Producer and consumer tile

The [partitioned pipeline](pipeline.py) uses a 16×18 CTA for a single
16×16 product. One warp copies two tiles and eight warps compute the
256 outputs. The original CPU execution checks arrivals, polls, every
copy and the drain. The specialized kernel joins the two roles before
consumption and before destroying the pipeline state. The second join
prevents cleanup from racing a counter read. [Replay](results/h94a-preflight.jsonl)
checks both warp orders, all 512 loads, all 256 stores and final cleanup.
This does not exercise overlapping stages or multiple CTAs.

The M1 Ultra passed [32 timed O3 strict replays](results/h94a-live.jsonl)
with exact outputs, intact guards and no recovery increase. GPU p50 was
63.375 µs. [Direct coverage](results/h94a-coverage.json) reached
625/634 (98.58%). The original poll case remains in the simulator suite.

### Reproducing guarded qualification

The [final-byte checker](silicon.py) reconstructs the uniform bytes and
pointer relocations, checks the USC resource fields and replays each memory
access. Byte, halfword and word stores must cover every active output byte.
The 261-element copy cases check partial final words and untouched padding.
In-place updates must read and write the same word in the same lane. The
checker rejects conflicting shared accesses across warps between barriers.
Partial groups require independent lanes, checked per-lane atomics or
a reviewed reduction with full input coverage and converged barriers.
The checker supports direct bindings and reviewed module layouts for
isolated atomics, retirement counters, radix sorts, images and large
arguments and device messages. Paired outputs require explicit write masks
or a reviewed policy for both destinations.

The [runner](hardware.py) regenerates [reviewed groups](cohorts.py) from recorded
fixtures using full original modules and adds 256-byte guards on both sides
of each allocation. The interpreter, Tier-1 simulator and final-byte replay
must agree with the full expected arena. A block must fit the estimated
resident SIMD count. H03d omitted all 32×32 products. H70a qualified
the driver GEMM with all 32 required groups resident.

Each group's PTX, case, geometry, bindings, trace and shader hashes must
match its reviewed manifest before the first live dispatch. The CLI checks
the shader and binding pins again on each dispatch. Failures stop the run.
Offline summaries recheck every earlier group and reject duplicate entries.

To reproduce the offline checks and recompute the recorded coverage, run

```sh
cargo build --release -p fabimacptx-cli
python3 -B benchmarks/cuda/hardware.py --list-cohorts > target/hardware-cohorts.txt || exit 1
while IFS= read -r cohort; do
  pin=$cohort
  if [ "$cohort" = h02 ]; then pin=h01; fi
  python3 -B benchmarks/cuda/hardware.py target/cuda-corpus --cohort "$cohort" > "target/$pin-preflight.jsonl" || exit 1
  cmp "benchmarks/cuda/results/$pin-preflight.jsonl" "target/$pin-preflight.jsonl" || exit 1
  python3 -B benchmarks/cuda/hardware.py --cohort "$cohort" --summary "benchmarks/cuda/results/$cohort-live.jsonl" || exit 1
done < target/hardware-cohorts.txt
```

On the [approved dedicated Mac](../../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only)
only, use the following commands. For a single case append `--only transpose`
to the live command. H02 is the default. To repeat a later group, pass the
same option, for example `--cohort h03c`, to both commands and use a
separate output file. A coverage summary requires the complete group.

```sh
cargo build --release -p fabimacptx-cli --features live-iogpu
FABIMACPTX_LIVE_GO=1 FABIMACPTX_HOST_ALLOW=Mac13,2 \
  python3 -B benchmarks/cuda/hardware.py target/cuda-corpus --live > target/h02-live.jsonl
python3 -B benchmarks/cuda/hardware.py --summary target/h02-live.jsonl
```

## Matched timings

The [PTX, AIR and Native KIR comparison](frontends.md) uses the same O3
build and 23 guarded G13 cases for all three frontends. It includes matched
six-entry module compilation, cache hits and single-dispatch GPU timings.
The [optimization results](frontend-optimization.md) track each PTX change
and compare the common pointwise shader with the previous binaries.
The [resident-buffer follow-up](frontend-access.md) covers all 69 bounds
checks and compares the 11 newly qualified PTX cases with AIR, KIR and Metal.
The [batched reduction experiment](row-plan.md) then regroups eight rows
per threadgroup and measures compilation, cache hits and warm throughput.

The [Native KIR comparison](native-scaling.md) measures six Rust-built
kernels on the same 23 inputs as NVCC PTX and hand-written Metal. Both
KIR and PTX use Direct IOGPU on the M1 Ultra.
The [optimization follow-up](native-optimization.md) compares the original
Native KIR, tuned Native KIR and Metal. It includes the slower intermediate
variants and the measured effect of replacing a shared-memory reduction.
The [cooperative kernel results](cooperative.md) cover the nine cases
where Metal also knows the loop bound at compile time. They include
separate Metal implementations of the same matrix tiles and paired loads.

The [FP32 scaling study](scaling.md), [initial O3 comparison](region-metal.md)
and [launch specialization results](metal-parity.md) compare Direct G13 with
hand-written Metal on 23 cases including complete matrix products and reductions.
With `o3-launch`, G13 went from 12 to 23 median GPU time wins, averaging
1.83× by geometric mean. The
[published NVIDIA profiles](results/vector-add-comparison.md) cover a separate
50,000-element vector addition.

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


### H95 Tensor Core tiles

[The nine fixtures](tensor_gemm.py) select CTA zero of each original
grid-stride GEMM. They bind `nctaid.x` to the number of output tiles in the
logical grid and launch one physical CTA with 256 lanes. Each executes
the full reduction for its tile. No other grid position, inter-block progress
or complete CUDA application is qualified by these tests.

For row i and column j, A alternates 1 + i mod 5 and 2 along K. Column-major
B alternates 3 and 1 + j mod 7. Both coefficients are 2. C starts at 1 and
increments by 1 along the original row stride, except for FP64 where C is
all ones. The independent expectation is
`K × (3 × (1 + i mod 5) + 2 × (1 + j mod 7)) + 2 × C[i,j]`.
Every result word, the untouched row tails, all inputs and guards must match.
These integer-valued controls exercise data movement and arithmetic. They
do not characterize rounding on general floating-point inputs.

Each tile reserves 96 KiB of device-backed CTA storage plus a private frame
per lane. Async copies complete eagerly and need no additional 32 KiB of
on-chip memory. For tiled FP64 FMA, a per-lane check permits binary32
only for positive integers A and B below 2¹⁰ and an integer accumulator
in [1, 2²⁰). The sum is below 2²¹ and exact. Other inputs use the software
binary64 implementation. A mixed-lane test covers both paths.

The [silicon decoder](silicon.py) checks instruction boundaries, registers,
jumps and scoreboard waits. The [standalone Rust replay](tensor_replay.rs)
uses the decoded instructions and a synthetic relocation to verify every
warp. It rejects uninitialized reads, cross-lane spills, unfenced shared
conflicts, divergent CTA barriers, duplicate or missing transfers, and
unexpected output values. Copy waits never release another warp's accesses.
The interpreter and simulator have separate budgets. The extra simulator
allowance requires a single 256-thread CTA, at least 1 MB of Tier-1 code
and an explicit above-default interpreter limit. The device completion
timeout is unchanged.

On the qualified M1 Ultra (`Mac13,2`, AGXG13X, build 26B131), all nine
entries passed 32 timed O3 strict Direct IOGPU replays each. GPU p50
covers one tile. All 288 timed outputs matched, guards stayed intact
and the recovery counter held at 1.

| Case | Tile | K | CTA barriers | GPU p50 | Cumulative hardware coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| [H95A · INT8 (unsigned)](results/h95a-live.jsonl) | 128² | 4,096 | 68 | 116.210 ms | [626/634 (98.74%)](results/h95a-coverage.json) |
| [H95B · FP16](results/h95b-live.jsonl) | 128² | 4,096 | 132 | 177.065 ms | [627/634 (98.90%)](results/h95b-coverage.json) |
| [H95C · BF16](results/h95c-live.jsonl) | 128² | 8,192 | 132 | 268.515 ms | [628/634 (99.05%)](results/h95c-coverage.json) |
| [H95D · BF16 async](results/h95d-live.jsonl) | 128² | 8,192 | 132 | 259.108 ms | [629/634 (99.21%)](results/h95d-coverage.json) |
| [H95E · TF32](results/h95e-live.jsonl) | 128² | 4,096 | 132 | 283.616 ms | [630/634 (99.37%)](results/h95e-coverage.json) |
| [H95F · TF32 async](results/h95f-live.jsonl) | 128² | 4,096 | 132 | 275.002 ms | [631/634 (99.53%)](results/h95f-coverage.json) |
| [H95G · FP64](results/h95g-live.jsonl) | 64² | 4,096 | 132 | 289.409 ms | [632/634 (99.68%)](results/h95g-coverage.json) |
| [H95H · FP64 async](results/h95h-live.jsonl) | 64² | 4,096 | 132 | 280.066 ms | [633/634 (99.84%)](results/h95h-coverage.json) |
| [H95I · FP64 cooperative async](results/h95i-live.jsonl) | 64² | 4,096 | 132 | 281.312 ms | [634/634 (100.00%)](results/h95i-coverage.json) |

These shaders emulate matrix instructions on G13. Their medians include
private frame and device-backed tile traffic. The measurements do not
establish a performance advantage over Metal or CUDA.

Run the replay checker tests and reproduce the IMMA preflight offline with

```sh
rustc --edition 2024 --test benchmarks/cuda/tensor_replay.rs -o target/tensor-replay-tests
target/tensor-replay-tests
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/cuda/hardware.py target/cuda-corpus --cohort h95a \
  | cmp - benchmarks/cuda/results/h95a-preflight.jsonl
```
