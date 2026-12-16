# G13 execution plan after M22

The first deliverable is a checked reduction that runs through the Rust CLI,
the Native KIR runtime and a small CUDA Driver API adapter. It should produce
the same partial sums and final result across two dependent launches. This
exercises synchronization, persistent buffers and dispatch overhead in one
workload. Start with integer inputs and add floating point after defining
the allowed reduction order and error budget.

## Scorecard and proposed targets

Keep the [M22 baseline](../benchmarks/cuda/results/mitigations.json) at
[abff6f1](https://github.com/jfabienke/fabiMacPTX/commit/abff6f19819a0f92fa96bf977d6312f1bafae8f5).
Count each pinned PTX file and entry pair once. Publish the numerator,
percentage, percentage-point change, regressions and skipped cases after
each step. Keep failures and unsupported launches in the denominator.

| Measure | M22 | Next checkpoint | Longer-term target |
| --- | ---: | ---: | ---: |
| G13 O2 emission and offline preflight | 634/634 (100%) | Preserve all 634 | Preserve all 634 |
| Interpreter and Tier-1 agreement | 204/634 (32.18%), 221 cases | 634/634 (100%) at H95 | 634/634 (100%) |
| Direct IOGPU on the qualified M1 Ultra | 5/634 (0.79%) | 634/634 (100%) reached at H95 | 634/634 (100%) |
| Driver compatibility | No adapter baseline | Run the existing pointwise host runner | Run three multi-kernel programs with resident data |
| Performance | [Six matched rounds on eight cases](../benchmarks/metal/g13-recovery.md#three-way-comparison) | Reproduce all eight with raw timings | Cut warm end-to-end p50 by 10% on two profiled workloads without a p90 regression above 5% |

These are planning targets. Promote hardware cases individually. Report
independent reference coverage separately from simulation agreement and
record hardware results by machine, OS build, driver and shader hash.

## Progress since M22

| Step | Passing entries | Change | Cases | Sample directories |
| --- | ---: | ---: | ---: | ---: |
| M23 · Per-case replay and CI checks | 204/634 (32.18%) | +0.00 pp | 221 | 51 |
| M24a · Cooperative and thread-fence reductions | 240/634 (37.85%) | +5.68 pp | 267 | 51 |
| M24b · Aligned and misaligned copies | 252/634 (39.75%) | +1.89 pp | 279 | 52 |
| M24c · Tiled matrices, transposes and Sobol states | 270/634 (42.59%) | +2.84 pp | 298 | 57 |
| M24d · Vector arithmetic and memory | 295/634 (46.53%) | +3.94 pp | 325 | 74 |
| M24e · Votes, scans, traversal and compaction | 305/634 (48.11%) | +1.58 pp | 335 | 78 |
| M24f · Block reductions, histograms and images | 317/634 (50.00%) | +1.89 pp | 347 | 82 |
| M25a · Cross-tier checks and a contended atomic | 317/634 (50.00%) | +0.00 pp | 348 | 82 |
| H06 · Explicit zero-fill for absent shuffle sources | 417/634 (65.77%) | +15.77 pp | 448 | 82 |
| H12 · Radix histogram prefix sums | 423/634 (66.72%) | +0.95 pp | 454 | 83 |
| H13 · Segment boundaries and head flags | 428/634 (67.51%) | +0.79 pp | 459 | 83 |
| H14 · Sorting networks | 433/634 (68.30%) | +0.79 pp | 464 | 83 |
| H15 · CUB state and Thrust functors | 445/634 (70.19%) | +1.89 pp | 476 | 84 |
| H16 · Return-only launches | 455/634 (71.77%) | +1.58 pp | 486 | 84 |
| H17 · Single-tile CUB scans | 461/634 (72.71%) | +0.95 pp | 492 | 84 |
| H18 · Single-tile radix sorts, simulation only | 467/634 (73.66%) | +0.95 pp | 502 | 84 |
| H20 · Image sampling, surfaces and complex products | 476/634 (75.08%) | +1.42 pp | 513 | 90 |
| H21 · Additional by-value parameter cases | 476/634 (75.08%) | +0.00 pp | 515 | 90 |
| H22 · Graph conditions and device messages | 484/634 (76.34%) | +1.26 pp | 528 | 90 |
| H23 · Merge partitions and first-match reductions | 492/634 (77.60%) | +1.26 pp | 536 | 90 |
| H24 · Radix histograms | 498/634 (78.55%) | +0.95 pp | 548 | 90 |
| H25 · Block sort and two-block merge | 502/634 (79.18%) | +0.63 pp | 552 | 90 |
| H26 · Loop invalidation and prefix scans | 502/634 (79.18%) | +0.00 pp | 554 | 90 |
| H27 · Unique keys, segmented minima and selection | 507/634 (79.97%) | +0.79 pp | 559 | 90 |
| H28 · Single-digit radix passes with values | 511/634 (80.60%) | +0.63 pp | 563 | 90 |
| H29 · Key-only radix passes | 513/634 (80.91%) | +0.32 pp | 565 | 90 |
| H30 · Monte Carlo counts and selection tails | 517/634 (81.55%) | +0.63 pp | 572 | 92 |
| H31 · Box filters | 523/634 (82.49%) | +0.95 pp | 578 | 93 |
| H32 · Disjoint graph pairs | 523/634 (82.49%) | +0.00 pp | 579 | 93 |
| H33 · Quantization and 8×8 transforms | 526/634 (82.97%) | +0.47 pp | 583 | 93 |
| H34 · Tiled FP32 and fixed-point DCT | 530/634 (83.60%) | +0.63 pp | 587 | 93 |
| H35 · Nearest-neighbor and shared-weight filters | 534/634 (84.23%) | +0.63 pp | 591 | 93 |
| H36 · Full non-local means | 536/634 (84.54%) | +0.32 pp | 593 | 93 |
| H37 · Mandelbrot first pass | 539/634 (85.02%) | +0.47 pp | 596 | 94 |
| H38 · Mandelbrot refinement | 542/634 (85.49%) | +0.47 pp | 599 | 94 |
| H39 · Optical flow resampling | 545/634 (85.96%) | +0.47 pp | 602 | 94 |
| H40 · Optical flow derivatives and Jacobi iteration | 547/634 (86.28%) | +0.32 pp | 604 | 94 |
| H41 · Bicubic texture | 551/634 (86.91%) | +0.63 pp | 608 | 95 |
| H42 · Volume transfer tables | 552/634 (87.07%) | +0.16 pp | 610 | 95 |
| H43 · Volume rendering | 556/634 (87.70%) | +0.63 pp | 614 | 96 |
| H44 · Convolution | 560/634 (88.33%) | +0.63 pp | 618 | 98 |
| H45 · 3D volume filter | 561/634 (88.49%) | +0.16 pp | 619 | 98 |
| H46 · Convolution orientation recheck | 561/634 (88.49%) | +0.00 pp | 623 | 98 |
| H47 · Sobel filter | 563/634 (88.80%) | +0.32 pp | 625 | 98 |
| H48 · Flags, FFT padding and heightmap | 567/634 (89.43%) | +0.63 pp | 630 | 98 |
| H49 · Ray angles and bilateral filtering | 569/634 (89.75%) | +0.32 pp | 632 | 99 |
| H50 · NV12 and planar BGR | 573/634 (90.38%) | +0.63 pp | 636 | 100 |
| H51 · Texture generation | 576/634 (90.85%) | +0.47 pp | 639 | 101 |
| H52 · Walsh, Haar and Sobol | 580/634 (91.48%) | +0.63 pp | 643 | 102 |
| H53 · RGBA rotation and grayscale | 582/634 (91.80%) | +0.32 pp | 645 | 103 |
| H54 · Bitonic sorting | 584/634 (92.11%) | +0.32 pp | 647 | 104 |
| H55 · Recursive RGBA filters | 586/634 (92.43%) | +0.32 pp | 649 | 104 |
| H56 · Bindless textures | 587/634 (92.59%) | +0.16 pp | 651 | 104 |
| H57 · Image prefix sums | 589/634 (92.90%) | +0.32 pp | 653 | 104 |
| H58 · Warp-aggregated atomics | 592/634 (93.38%) | +0.47 pp | 656 | 105 |
| H59 · Binary warp partition | 593/634 (93.53%) | +0.16 pp | 657 | 106 |
| H60 · Bloom and ocean spectrum | 595/634 (93.85%) | +0.32 pp | 659 | 107 |
| H61 · Explicit complex FFT references | 595/634 (93.85%) | +0.00 pp | 662 | 107 |
| H62 · Bounded control paths | 596/634 (94.01%) | +0.16 pp | 667 | 107 |
| H63 · Sine-wave heights | 596/634 (94.01%) | +0.00 pp | 668 | 107 |
| H64 · Texture Sobel and threshold callbacks | 596/634 (94.01%) | +0.00 pp | 669 | 107 |
| H65 · Shared box callback | 596/634 (94.01%) | +0.00 pp | 670 | 107 |
| H66 · Device vector lifecycle | 596/634 (94.01%) | +0.00 pp | 676 | 107 |
| H67 · Sobol state initialization | 598/634 (94.32%) | +0.32 pp | 678 | 107 |
| H68 · Cache segment updates | 599/634 (94.48%) | +0.16 pp | 679 | 108 |
| H69 · Ordered warp rendezvous | 599/634 (94.48%) | +0.00 pp | 691 | 108 |
| H72 · Asian option payoffs | 600/634 (94.64%) | +0.16 pp | 693 | 108 |
| H76 · XORWOW point checks | 600/634 (94.64%) | +0.00 pp | 695 | 108 |
| H77 · Interval Newton | 600/634 (94.64%) | +0.00 pp | 697 | 108 |
| H78 · Collective split barrier | 600/634 (94.64%) | +0.00 pp | 698 | 108 |
| H79 · XORWOW initialization | 603/634 (95.11%) | +0.47 pp | 707 | 109 |
| H80 · XORWOW estimators | 605/634 (95.43%) | +0.32 pp | 711 | 109 |
| H81 · Niederreiter and inverse normal | 607/634 (95.74%) | +0.32 pp | 715 | 110 |
| H82 · Two-body integration | 609/634 (96.06%) | +0.32 pp | 717 | 110 |
| H83 · Eigenvalue bisection | 611/634 (96.37%) | +0.32 pp | 719 | 111 |
| H84 · Interval compaction | 613/634 (96.69%) | +0.32 pp | 721 | 111 |
| H85 · Jacobi residuals | 615/634 (97.00%) | +0.32 pp | 723 | 112 |
| H86 · Black–Scholes | 616/634 (97.16%) | +0.16 pp | 724 | 113 |
| H87 · Binomial tree | 617/634 (97.32%) | +0.16 pp | 725 | 114 |
| H88 · Single-CTA grid reduction | 618/634 (97.48%) | +0.16 pp | 726 | 115 |
| H89 · Cooperative rank sums | 619/634 (97.63%) | +0.16 pp | 727 | 116 |
| H90 · Split-barrier normalization | 619/634 (97.63%) | +0.00 pp | 728 | 116 |
| H91 · Marching cubes | 622/634 (98.11%) | +0.47 pp | 731 | 116 |
| H92 · Conjugate gradient | 624/634 (98.42%) | +0.32 pp | 733 | 118 |
| H93 · DXT1 compression | 625/634 (98.58%) | +0.16 pp | 734 | 119 |
| H94 · Producer and consumer tile | 625/634 (98.58%) | +0.00 pp | 735 | 119 |
| H95 · Full-K tensor tiles | 634/634 (100.00%) | +1.42 pp | 744 | 119 |

**M24 reached 50% with 113 additional passing entries.** The
[fixture record](../benchmarks/cuda/results/mitigations.json) preserves
all earlier cases. All 634 simulated entries now have at least one explicit
output, global or printf expectation. Fourteen of 744 cases still rely
on differential agreement alone. An unchanged sentinel only checks for unexpected writes.

### Remaining work after H95

1. Compare the [100 default shuffle probes](../benchmarks/cuda/README.md#partial-warp-reductions)
   on NVIDIA hardware. Separate invalid launch assumptions and inactive
   source reads from compiler errors. Keep the mathematical checks intact.
2. Extend the tensor cases beyond CTA zero. Test nonzero tile origins,
   multiple outputs per block, cross-block isolation and fractional inputs.
   Measure full grids separately from these single-tile checks.

## 1. Establish execution correctness

**M23 — Reproducible failures.** The [fixture runner](../benchmarks/cuda/check_samples.py)
records launch geometry, hashes, numerical policy, reference source, failure
stage and replay command. CI rejects missing cases even when another input
for the same kernel passes. Preserve minimized failures as Rust regressions.

**M24 — Simulation coverage.** The suite now exercises private spill frames,
a four-warp TF32 multiplication and partial warps. The five largest gaps
at M22 accounted for 207 of 430 missing entries.

| CUDA Samples directory | Unchecked at M22 | Independent check |
| --- | ---: | --- |
| `reduction` | 106 | Per-block sums for valid block sizes, exact multiples and tails |
| `segmentationTreeThrust` | 38 | Small labeled graphs, connected components and sorted edge invariants |
| `threadFenceReduction` | 30 | Partial sums, final sum and counter reset across launches |
| `radixSortThrust` | 21 | Stable key/value ordering, duplicates, selected bit ranges and permutation checks |
| `alignedTypes` | 12 | Bytewise copies, field offsets, padding and sentinels |

**M25 — Test the reference itself.** Compare original PTX on NVIDIA hardware
with the same inputs on the KIR interpreter and G13 simulator. Extend the
[CUDA runner](../benchmarks/cuda/cuda_runner/main.cpp) beyond pointwise
parameters. Start with the reduction, a scan, a tiled GEMM and a contended
atomic. Preserve reference outputs and device metadata. Use exact bits for
integers and defined special values, declared tolerances for floating point,
and invariants for valid nondeterministic outcomes. Record unavailable
NVIDIA runs as pending. Compare O1, O2 and O3 against the original program,
including every writable buffer, untouched inputs, globals and guards.

**M25a completed the offline comparison.** The [reference suite](../benchmarks/cuda/README.md#cross-checking-original-ptx)
checks four controls and 100 diagnostic reductions across three tiers.
All 312 comparisons agreed with the interpreter. Only the four controls
matched the mathematical expectations. The 100 default-policy failures remain
excluded. H06 measures an explicit alternative launch policy. OrbStack reproduced all 136 pinned modules
and assembled the four reference modules. The [OrbStack CUDA shim](../benchmarks/cuda/README.md#orbstack-cuda-on-apple-silicon)
initially executed ten of thirteen full-module cases through Metal on the M1 Ultra.
The NVIDIA comparison and nine independent expectations remain open.

**M26 — Qualify final code and hardware.** The [N01–N07 results](../benchmarks/cuda/README.md#native-g13-via-the-orbstack-shim)
cover 13 reviewed OrbStack launches. The final-byte checker replays these
specific shaders with logical bounds checks and per-buffer guards. All five
M06 controls passed again. Atomic, scan, reduction and GEMM raised hardware
coverage from 5 to 9/634 (1.42%, +0.63 pp).

**H01–H02 — Guarded hardware qualification.** The [seven new cases](../benchmarks/cuda/README.md#guarded-hardware-qualification)
raised hardware coverage to **16/634 (2.52%, +1.10 pp)**. H01 extended
independent decoding, replay and binding verification. H02 pinned the
reviewed fixtures, verified every replay and automated coverage reporting.
The 13-case OrbStack denominator stays fixed.

**H03 — Copies and vector operations.** [Six groups](../benchmarks/cuda/README.md#guarded-hardware-qualification)
raised hardware coverage to **64/634 (10.09%, +7.57 pp)** across 36 PTX
modules. All 1,536 timed replays passed. The checker now tracks individual
bytes, models partial SIMD groups for independent lanes and rejects launches
above the compiler's residency estimate. The 100 partial-warp reduction
probes still need independent validation.

**H04 — Full-warp reductions.** [Six groups](../benchmarks/cuda/README.md#h04-reductions)
raised hardware coverage to **128/634 (20.19%, +10.09 pp)** across 40 PTX
modules. All 2,048 new timed replays passed. The checker validates broadcast,
XOR and downward shuffle forms with full participation, rejects simultaneous
shared stores to the same word and checks that every reduction input word is
read exactly once. The OrbStack control suite stays at 13 cases.

**H05 — Masked reductions and shared initialization.** [Four groups](../benchmarks/cuda/README.md#h05-masked-reductions-and-shared-initialization)
raised hardware coverage to **160/634 (25.24%, +5.05 pp)**. All 1,024 new
timed replays passed. The verifier tracks unknown broadcast results until
a known predicate discards them. Ten cases explicitly initialize the
shared tile on the GPU. Keep this policy visible in comparisons.

**H06 — Partial-warp reductions.** [Five groups](../benchmarks/cuda/README.md#h06-and-h07-reductions)
raised hardware coverage to **260/634 (41.01%, +15.77 pp)**. All 3,200 timed
replays passed with explicit zero-fill for missing downward shuffle sources.
The same PTX, inputs and expectations still fail all 100 probes with default
caller fallback. NVIDIA behavior remains unverified.

**H07 — Software FP64.** [Three groups](../benchmarks/cuda/README.md#h06-and-h07-reductions)
raised hardware coverage to **286/634 (45.11%, +4.10 pp)**. All 832 timed
replays passed without the H06 override. These cases check both words of
each double across tree, shuffle and cooperative sums.

**H08 — Matrix products, graph reductions and elementwise kernels.**
[Seven groups](../benchmarks/cuda/README.md#h08-and-h09-matrices-graphs-and-sparse-writes)
raised hardware coverage to **308/634 (48.58%, +3.47 pp)**. All 704 timed
replays passed. The two 32×32 products fit 32 resident SIMD groups. Graph
passes use separate launches and independent expected partial sums.

**H09 — Byte arguments and sparse outputs.** [Four groups](../benchmarks/cuda/README.md#h08-and-h09-matrices-graphs-and-sparse-writes)
raised hardware coverage to **319/634 (50.32%, +1.74 pp)** across 56 PTX
modules. All 352 timed replays passed. Per-byte write masks distinguish
required writes from untouched bytes even when a store preserves a value.

**H10–H13 — Atomics, publication and scans.** The [ten groups](../benchmarks/cuda/README.md#h10-through-h13-atomics-publication-and-scans)
passed 1,312 timed replays on the M1 Ultra. H10 reached **328/634 (51.74%,
+1.42 pp)** with per-lane atomics and a contended shared histogram.
H11 reached **348/634 (54.89%, +3.15 pp)** with two-block thread-fence
reductions. Replay validates both arrival orders and the final counter reset.
H12 reached **354/634 (55.84%, +0.95 pp)** with 64-bit radix prefix sums.
H13 reached **360/634 (56.78%, +0.95 pp)** with a byte histogram and segment
flags. Per-lane atomics ran without concurrent host or peer access.

**H14–H17 — Sorting, aggregate arguments and scans.** The
[twelve groups](../benchmarks/cuda/README.md#h14-through-h17-sorting-aggregate-arguments-and-scans)
added 37 entries across 26 distinct shaders and 1,184 timed replays.
H14 reached **369/634 (58.20%, +1.42 pp)** with paired sorting and vector
outputs. H15 reached **381/634 (60.09%, +1.89 pp)** with embedded pointer
relocations. H16 reached **391/634 (61.67%, +1.58 pp)** with ten return-only
entries that check launch and completion. H17 reached **397/634 (62.62%,
+0.95 pp)** with six single-tile scans. Multi-tile progress remains open.

**H18 — Radix sort, offline only.** Six entries passed ten cases with
duplicate keys. Four paired variants each verify both destinations on a
full tile. A short tile leaves payload lanes undefined. Hardware coverage
held at **397/634 (62.62%, +0.00 pp)**.

**H19 — [Radix sort on hardware](../benchmarks/cuda/README.md#h19-single-tile-radix-sorts-on-hardware).**
Replay now checks indirect arguments, private frame bounds and ownership,
shared storage and device fences. All six entries passed 192 timed runs,
reaching **403/634 (63.56%, +0.95 pp)**. Short key/value tiles remain open.

**H20 — [Images and complex products](../benchmarks/cuda/README.md#h20-images-and-complex-products).**
Fourteen entries passed 448 timed replays, reaching **417/634 (65.77%,
+2.21 pp)**. These exercise buffer-backed image descriptors and exact
surface writes. Rotations use the identity angle.

**H21 — [Bounded loops and large arguments](../benchmarks/cuda/README.md#h21-bounded-loops-and-large-arguments).**
The FP64 matrix tile, stereo disparity and both by-value parameter sums
passed 128 timed runs, reaching **421/634 (66.40%, +0.63 pp)**. Each
launch pins its exact repeat count per warp and loop.

**H22 — [Graph conditions and device messages](../benchmarks/cuda/README.md#h22-graph-conditions-and-device-messages).**
Thirteen single-lane kernels passed 416 timed replays, reaching **434/634
(68.45%, +2.05 pp)**. Each must reserve a single record and store its
exact format pointer and fields. Concurrent logging and full graph
scheduling remain open.

**H23–H25 — [CUB reductions, histograms and sorting](../benchmarks/cuda/README.md#h23h25-cub-reductions-histograms-and-sorting).**
Eight partition and reduction entries reached **442/634 (69.72%, +1.26 pp)**.
Six histograms with a single global writer reached **448/634 (70.66%, +0.95 pp)**.
Four block sorts and merges reached **452/634 (71.29%, +0.63 pp)**.
All 576 timed replays passed. Multi-writer histogram publication and
partial merge tiles remain open.

**H26 — [Loop invalidation and prefix scans](../benchmarks/cuda/README.md#h26-loop-invalidation-and-prefix-scans).**
Three previously simulated kernels passed 96 timed replays, reaching
**455/634 (71.77%, +0.47 pp)**. They cover nested early exits, sparse
in-place writes, a 29-segment exclusive scan and a two-warp inclusive scan.

**H27–H31 — [Selection, radix passes, Monte Carlo and box filters](../benchmarks/cuda/README.md#h27h31-selection-radix-passes-monte-carlo-and-box-filters).**
Five selection and reduction entries reached **460/634 (72.56%, +0.79 pp)**.
Four paired radix passes reached **464/634 (73.19%, +0.63 pp)**.
Two key-only passes reached **466/634 (73.50%, +0.32 pp)**.
Four Monte Carlo counters reached **470/634 (74.13%, +0.63 pp)**.
Six box filters reached **476/634 (75.08%, +0.95 pp)**.
All 672 timed replays passed. The two key-only passes took about 29 and
31 ms per dispatch. Profile their per-lane scratch traffic before tuning.
The radix passes use a single tile and do not test inter-block progress.

**H32 — [Cycle removal](../benchmarks/cuda/README.md#h32-cycle-removal).**
A single warp tested one endpoint per pair, bringing hardware coverage to
**477/634 (75.24%, +0.16 pp)**. All 47 segmentationTreeThrust entries
now have a hardware case. Concurrent writes by both endpoints remain untested.

**H33 — [Quantization and 8×8 transforms](../benchmarks/cuda/README.md#h33-quantization-and-88-transforms).**
Two quantizers reached **479/634 (75.55%, +0.32 pp)**. Forward and
inverse DCT reached **481/634 (75.87%, +0.32 pp)**. The floating-point
quantizer already had a simulation case. All 128 timed replays passed.

**H34 — [Tiled transforms](../benchmarks/cuda/README.md#h34-tiled-transforms).**
FP32 forward and inverse kernels reached **483/634 (76.18%, +0.32 pp)**.
The signed 16-bit pair reached **485/634 (76.50%, +0.32 pp)**. All eight
dct8x8 entries now have hardware evidence.

**H35 — [Denoising](../benchmarks/cuda/README.md#h35-denoising).**
Nearest-neighbor filtering and its diagnostic reached **487/634 (76.81%,
+0.32 pp)**. Shared-weight non-local means and its diagnostic reached
**489/634 (77.13%, +0.32 pp)**. All 128 timed replays passed.

**H36 — [Full non-local means](../benchmarks/cuda/README.md#h36-full-non-local-means).**
The diagnostic reached **490/634 (77.29%, +0.16 pp)** and the blended
filter reached **491/634 (77.44%, +0.16 pp)**. All seven imageDenoising
entries now have hardware cases.

**H37–H38 — [Mandelbrot](../benchmarks/cuda/README.md#h37-and-h38-mandelbrot).**
The first pass reached **494/634 (77.92%, +0.47 pp)** and adaptive
refinement reached **497/634 (78.39%, +0.47 pp)**. All three precision
variants passed both stages. The refinement check covers one warp and
requires all neighbor reads to finish before the first RGB write.

**H39–H40 — [Optical flow](../benchmarks/cuda/README.md#h39-and-h40-optical-flow).**
Resampling reached **500/634 (78.86%, +0.47 pp)**. Derivatives and one
Jacobi step reached **502/634 (79.18%, +0.32 pp)**. With the earlier
addition kernel, all six HSOpticalFlow entries have individual hardware
cases. End-to-end convergence remains untested.

**H41–H46 — [Textures, volumes and convolution](../benchmarks/cuda/README.md#h41-to-h46-textures-volumes-and-convolution).**
Bicubic interpolation reached **506/634 (79.81%, +0.63 pp)**. Transfer
tables reached **508/634 (80.13%, +0.32 pp)** and camera-bound rendering
reached **512/634 (80.76%, +0.63 pp)**. Convolution reached **516/634
(81.39%, +0.63 pp)** and the 3D filter reached **517/634 (81.55%,
+0.16 pp)**. H46 added four asymmetric convolution cases for existing entries.
The transparent regular renderer has a zero opacity multiplier in its PTX.
Validation includes per-ray traversal checks in the final-byte replay.

**H47 — [Sobel filter](../benchmarks/cuda/README.md#h47-sobel-filter).**
The texture and shared-memory variants matched all 128 output bytes,
reaching **519/634 (81.86%, +0.32 pp)**.

**H48 — [Flags, FFT padding and heightmap](../benchmarks/cuda/README.md#h48-flags-fft-padding-and-heightmap).**
Two byte-output kernels and two padding kernels added four simulation
entries. The heightmap already had a simulation case. A two-block case
now checks complex input strides and alternating signs. All five passed
on hardware, reaching **524/634 (82.65%, +0.79 pp)**.

**H49 — [Ray angles and bilateral filtering](../benchmarks/cuda/README.md#h49-ray-angles-and-bilateral-filtering).**
Ray elevations matched the reference for 32 signed slopes, including
four samples steeper than 45 degrees. The bilateral filter matched all
128 RGBA bytes, reaching **526/634 (82.97%, +0.32 pp)**.

**H50–H53 — [Video, textures and transforms](../benchmarks/cuda/README.md#h50-to-h53-video-textures-and-transforms).**
NV12 and BGR raised hardware coverage to **530/634 (83.60%, +0.63 pp)**.
The three texture generators reached **533/634 (84.07%, +0.47 pp)**.
Walsh, Haar and Sobol reached **537/634 (84.70%, +0.63 pp)** and the
two cudaNvSci image kernels reached **539/634 (85.02%, +0.32 pp)**.
These standalone launches do not test Direct3D or NvSci resource sharing.

**H54–H55 — [Bitonic sorting and recursive filters](../benchmarks/cuda/README.md#h54-to-h55-bitonic-sorting-and-recursive-filters).**
Two standalone sorts reached **541/634 (85.33%, +0.32 pp)**. They check
47 keys in a 64-word tile, including the global padding buffer. Two
vertical RGBA filters reached **543/634 (85.65%, +0.32 pp)**. Both read
back the packed forward pass and combine it with the reverse pass.

**H56–H57 — [Bindless textures and image scans](../benchmarks/cuda/README.md#h56-to-h57-bindless-textures-and-image-scans).**
The mipmap writer and renderer reached **545/634 (85.96%, +0.32 pp)**.
The renderer already had simulation coverage. Horizontal and vertical
prefix sums reached **547/634 (86.28%, +0.32 pp)**. The horizontal scan
uses 96 threads and explicit shared initialization. The vertical scan
uses eight warps and checks every output in a 32×1,080 image.

**H58 — [Warp-aggregated atomics](../benchmarks/cuda/README.md#h58-warp-aggregated-atomics).**
Filtering, index placement and signed maximum reached **550/634
(86.75%, +0.47 pp)**. Each case uses one warp. Replay checks exactly one
atomic per group and verifies the operands, lane and output addresses.

**H59–H63 — [Warp partition, transforms and control flow](../benchmarks/cuda/README.md#h59h63-warp-partition-transforms-and-control-flow).**
Twelve entries reached **562/634 (88.64%, +1.89 pp)**. FFT validation
exposed a sign error in the interpreter and simulator for zero products.
An isolated native multiply confirmed the correction. Timer cases check
virtual ticks and bounded execution. The ready flag needs no external writer.

**H64–H65 — [Image callbacks](../benchmarks/cuda/README.md#h64h65-image-callbacks).**
Texture Sobel with a threshold and a single-writer shared box filter
reached **564/634 (88.96%, +0.32 pp)**. Concurrent writes to the
shared kernel’s global function pointer remain outside the tested launch.

**H66–H68 — [Device vectors, Sobol and cache segments](../benchmarks/cuda/README.md#h66h68-device-vectors-sobol-and-cache-segments).**
Six single-lane vector operations reached 570/634 (89.91%, +0.95 pp).
The two Sobol initializers crossed 90% at 572/634 (90.22%, +0.32 pp).
Two isolated blocks exercising both cache segment branches reached
**573/634 (90.38%, +0.16 pp)**. All 288 timed replays passed.

**H69 — [Cooperative reductions](../benchmarks/cuda/README.md#h69-cooperative-reductions).**
Eleven two-tile reductions reached **584/634 (92.11%, +1.74 pp)**.
The CPU executes the original polling protocol. Compiled code uses
checked warp ordering and CTA barriers. Twelve additional nonuniform
cases passed simulation. Each entry already had a uniform-input fixture.

**H70 — [Full threadgroups](../benchmarks/cuda/README.md#h70-full-threadgroups).**
The 32×32 driver GEMM and two FP64 reductions reached **587/634
(92.59%, +0.47 pp)**. An O3 retry reuses temporary registers within
one KIR instruction. All three original blocks now fit 32 resident warps.

**H71 — [Sobol estimators](../benchmarks/cuda/README.md#h71-sobol-estimators).**
The 32-bit and 64-bit variants reached **589/634 (92.90%, +0.32 pp)**.
Replay checks both block orders, each lane’s private frame, all 43 draws
and both block totals.

**H72 — [Asian option payoffs](../benchmarks/cuda/README.md#h72-asian-option-payoffs).**
Two eight-path reductions reached **591/634 (93.22%, +0.32 pp)**.
The FP32 variant adds a simulated entry. FP64 gains a second input.

**H73 — [Asian option paths](../benchmarks/cuda/README.md#h73-asian-option-paths).**
FP32 and FP64 path generation reached **593/634 (93.53%, +0.32 pp)**.
The zero-drift, zero-volatility control checks both lanes and all three
time steps. A stochastic pricing comparison remains open.

**H74 — [Private atomic control](../benchmarks/cuda/README.md#h74-private-atomic-control).**
One lane completed all ten operations in each of 50 rounds, reaching
**594/634 (93.69%, +0.16 pp)**. This covers isolated device ownership.
CPU or peer contention remains unverified.

**H75 — [Monte Carlo pricing](../benchmarks/cuda/README.md#h75-monte-carlo-pricing).**
Eight warps reduced 256 option payoffs and their squares, reaching
**595/634 (93.85%, +0.16 pp)**.

**H76 — [XORWOW points](../benchmarks/cuda/README.md#h76-xorwow-points).**
One lane generated eight points, reaching **596/634 (94.01%, +0.16 pp)**.
The four-lane launch also passes an independent reference offline.

**H77 — [Interval Newton](../benchmarks/cuda/README.md#h77-interval-newton).**
The recursive solver returned one interval enclosing the exact double
root at 1, reaching **597/634 (94.16%, +0.16 pp)**.

**H78 — [Collective split barrier](../benchmarks/cuda/README.md#h78-collective-split-barrier).**
One 16×16 matrix tile completed both arrival rounds and passed every
output check, reaching **598/634 (94.32%, +0.16 pp)**.

**H79–H80 — [XORWOW initialization and estimation](../benchmarks/cuda/README.md#h79-xorwow-initialization).**
Three state initializers reached **601/634 (94.79%, +0.47 pp)**. Both
eight-lane Monte Carlo estimators then passed, bringing hardware coverage
to **603/634 (95.11%, +0.32 pp)**. Their 24-point controls check per-lane
hits and each reduction stage.

**H81 — [Quasirandom samples](../benchmarks/cuda/README.md#h81-quasirandom-samples).**
The direction table and 32 central inverse normal quantiles passed,
reaching **605/634 (95.43%, +0.32 pp)**.

**H82 — [Two-body integration](../benchmarks/cuda/README.md#h82-two-body-integration).**
Both precisions updated positions and velocities exactly. Hardware
coverage reached **607/634 (95.74%, +0.32 pp)**.

**H83 — [Eigenvalue bisection](../benchmarks/cuda/README.md#h83-eigenvalue-bisection).**
The scalar and two-interval controls returned exact eigenvalues. The
new interior pointer binding preserves a leading zero for the first
off-diagonal read. Coverage reached **609/634 (96.06%, +0.32 pp)**.

**H84 — [Interval compaction](../benchmarks/cuda/README.md#h84-interval-compaction).**
Two more bisection kernels split intervals, refined a pair of eigenvalues
and returned four singleton intervals with the expected ranks. Coverage
reached **611/634 (96.37%, +0.32 pp)**.

**H85 — [Jacobi residuals](../benchmarks/cuda/README.md#h85-jacobi-residuals).**
One warp reduced 512 errors and another updated eight rows of a
512-column matrix. The two controls exercised serialized FP64 additions
and reached **613/634 (96.69%, +0.32 pp)**.

**H86 — [Black–Scholes](../benchmarks/cuda/README.md#h86-blackscholes).**
The native exponential missed one call by four ULPs. The same two
options passed with polynomial exponentials and unchanged expectations,
reaching **614/634 (96.85%, +0.16 pp)**.

**H87 — [Binomial tree](../benchmarks/cuda/README.md#h87-binomial-tree).**
A full 128-thread CTA discounted 2,049 equal terminal payoffs over
2,048 steps. The checked global output brought hardware qualification
to **615/634 (97.00%, +0.16 pp)**.

**H88–H89 — [Cooperative groups](../benchmarks/cuda/README.md#h88h89-cooperative-groups).**
A one-block reduction checked the grid phase and sum, reaching **616/634
(97.16%, +0.16 pp)**. Four device messages confirmed both tile and block
sums at **617/634 (97.32%, +0.16 pp)**.

**H90 — [Split-barrier normalization](../benchmarks/cuda/README.md#h90-split-barrier-normalization).**
One warp normalized two 64-element vectors after two complete split
barrier phases. Coverage reached **618/634 (97.48%, +0.16 pp)**.

**H91 — [Marching cubes](../benchmarks/cuda/README.md#h91-marching-cubes).**
The classifier and two triangle generators passed for one occupied voxel.
Coverage reached **621/634 (97.95%, +0.47 pp)**.

**H92 — [Conjugate gradient](../benchmarks/cuda/README.md#h92-conjugate-gradient).**
Two sparse linear solvers each completed one exact iteration with one
warp on one GPU. Coverage reached **623/634 (98.26%, +0.32 pp)**.

**H93 — [DXT1 compression](../benchmarks/cuda/README.md#h93-dxt1-compression).**
The compressor encoded one two-color block after a full partition search.
Coverage reached **624/634 (98.42%, +0.16 pp)**.

**H94 — [Producer and consumer tile](../benchmarks/cuda/README.md#h94-producer-and-consumer-tile).**
One producer warp and eight consumer warps completed a 16×16 matrix
multiply. Coverage reached **625/634 (98.58%, +0.16 pp)**.

**H95 — [Tensor Core tiles](../benchmarks/cuda/README.md#h95-tensor-core-tiles).**
Nine original grid-stride GEMMs completed a full reduction for CTA zero.
All 288 timed Direct IOGPU replays passed. The [inventory](../benchmarks/cuda/results/hardware-inventory.json)
now records **634/634 file and entry pairs (100%, +1.42 pp)** on the
qualified M1 Ultra. The next checks are additional launch shapes, full-grid
execution, NVIDIA comparisons and performance.

Preserve independent expectations and report each new launch policy
alongside its hardware evidence. General runtime integration remains
open in [G03–G05](open-issues.md).

Require offline agreement, a reviewed launch
and a matching driver profile before each new hardware case. Never submit
scanner output. Follow the [dedicated-host procedure](../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
Check every replay. On a timeout, mismatch, guard change, failed completion
or recovery increase, stop the run, retain diagnostics and isolate the failing
case before retrying. Serial simulation cannot establish cross-workgroup progress.

## 2. Build runtime compatibility

Start offline after M23. Keep the Rust CLI, Rust callers and bindings on the
same [runtime](../crates/kir-runtime/src/lib.rs) and case semantics.

**M25b — OrbStack.** The [compatibility run](../benchmarks/cuda/README.md#orbstack-cuda-on-apple-silicon)
reached 13/13 on Metal after lazy compilation, vector memory access,
volatile shared operations and launch-specific synchronization proofs.
The same Linux client passed 13/13 through the G13 simulator and initially
9/13 through Direct IOGPU. M26 reached 13/13 with two full hardware runs.
This adapter accepts one reviewed launch per session.
Keep this benchmark separate from corpus-wide execution coverage.

1. **Resident execution.** Support module storage, typed buffer views,
   reusable scratch, dynamic shared memory and multidimensional launches.
   Run the two-pass reduction without host copies between passes. Check
   resizing, overlapping views, stale handles, failed launches and teardown
   with mocks, then run 1,000 reuse cycles on qualified hardware with stable
   allocation counts and zero recoveries.
2. **CUDA Driver API subset.** Inventory the calls made by the existing
   runner. Implement device and context queries, PTX module loading from
   file and memory, function lookup, allocation, copies, argument packing,
   launch, synchronization, events and cleanup. Build the runner against
   the adapter without changing its workload logic. Compare output and
   error behavior with the NVIDIA run. Publish a supported, emulated or
   rejected status for each call. Reject unsupported binaries explicitly.
3. **Application compatibility.** Add ordered streams and event dependencies.
   Test reduction, scan and an image-processing pipeline with resident
   buffers and independent outputs. Exercise early free, module unload and
   errors crossing stream boundaries. Track persistent heap storage and
   cooperative grids separately under the [current ABI limits](kir-spec.md#61-standalone-g13-bindings).

## 3. Improve measured performance

Begin instrumentation alongside M23. Benchmark only verified configurations.

1. **Locate the cost.** Use Instruments Time Profiler and Allocations with
   signposts around compilation, cache lookup, packing, transfer, submission,
   waiting, verification and readback. Separate cold builds, warm cache hits
   and retained executables. Investigate residual and squared-distance p90
   first. Use uninstrumented runs for published timings.
2. **Remove repeated work.** Measure prepared bindings, persistent buffers,
   scratch reuse and fewer host round trips individually. Keep the checked
   path and report its validation cost separately. Compare against the same
   workload before each change.
3. **Optimize kernels.** Follow [O3.1–O3.3](optimization-tiers.md#o3-development-stages).
   Sweep scheduling and register pressure, then working-set size, stride,
   alignment and load reuse. Finally compare tiled GEMM, pipelining and
   fusion against unfused implementations. Record logical bytes moved,
   spills, occupancy, shader size and compilation cost. Confirm suspected
   cache effects with counters where available.
4. **Decide from paired runs.** Compare hand-written Metal, KIR via Metal
   and Native KIR on the same Mac with matched inputs, precision and work.
   Rotate order for at least six rounds. Save raw samples, p50, p90 and a
   95% confidence interval for paired speedups. Report speedup as baseline
   time divided by candidate time. Use matching host boundaries for
   end-to-end comparisons. Label device timestamp sources separately.
   Repeat inconclusive runs and reject incomplete or incorrect results.

## Review after each change

Run the [offline coverage checks](../benchmarks/cuda/README.md#reproduce-and-track-each-change)
and workspace tests. Publish the scorecard with each fixture or optimization
change. At 50% simulation coverage, rerank the remaining families using
observed failure causes. Prioritize cross-workgroup ordering, large scratch
allocations and unsupported launch contracts before expanding hardware runs.
