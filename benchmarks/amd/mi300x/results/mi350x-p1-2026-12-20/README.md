# MI350X dispatch and replay results

On 20 December 2026 UTC, one Runpod MI350X ran eight native KIR code
objects through HIP streams, HIP Graphs and two AMDA KFD queue policies.
The [six original objects](../mi350x-direct-2026-12-19/README.md) retained
identical SHA-256 digests. The additional kernels test a dependent wrapping
accumulation and an integer conditional select.

**Keep system fences at host boundaries and use agent fences between ordered
packets on this queue.** At depth 100 this change reduced synchronized time
in all 28 data cases in both sweep orders. The improvement over HIP depends
strongly on size. At 16,777,216 elements the median was within 0.4% of HIP
streams and HIP Graphs.

## Warm wall time

Each cell gives the median of 28 ratios across seven data kernels and four
sizes, followed by the number of cases where optimized KFD finished sooner.
The denominator is optimized KFD time. The empty exit control is excluded.

| Launches per wait | HIP stream / optimized | HIP Graph / optimized | System KFD / optimized |
|---:|---:|---:|---:|
| 1 | 1.251× (28/28) | 1.937× (28/28) | 0.996× (6/28) |
| 10 | 1.253× (25/28) | 1.269× (26/28) | 1.377× (27/28) |
| 100 | 1.178× (24/28) | 1.040× (25/28) | 1.557× (28/28) |

At depth 1 the two KFD policies generate identical fence scopes.
At depth 100 optimized KFD beat HIP streams in both orders for 23/28
cases and HIP Graphs in both orders for 24/28. Small differences can
reverse between trials.

| Elements at depth 100 | HIP stream / optimized | HIP Graph / optimized | System KFD / optimized |
|---:|---:|---:|---:|
| 256 | 1.352× | 1.072× | 1.652× |
| 16,384 | 1.384× | 1.056× | 1.784× |
| 1,048,576 | 1.026× | 1.027× | 1.509× |
| 16,777,216 | 0.997× | 1.002× | 1.060× |

For example, 256-element accumulation at depth 100 took 2.572 µs per
launch on HIP, 2.009 µs on HIP Graph, 3.119 µs on system KFD and
1.870 µs on optimized KFD. At 16,777,216 elements the respective times
were 33.290, 33.352, 35.350 and 33.279 µs.

Depth-100 preparation took a median 404.69 µs per batch configuration
for HIP Graph capture and instantiation and 0.94 µs for optimized KFD
packet preparation. Warm enqueue medians per batch were 261.58 µs for
HIP streams, 9.29 µs for HIP Graphs and 0.48 µs for optimized KFD.
Enqueue overlaps GPU execution. Use the synchronized ratios above when
estimating completion time.

## Evidence and scope

- [Raw report](results.json) with device details, object and executable
  digests, all runs and profiling samples summarized per configuration.
  SHA-256 `41682c07d2145f51ca87e75b1b583d065be2fd8bc59dffc30e2345016b424d80`.
- [Per-configuration comparisons](comparison.csv) and
  [reproduction instructions](../../direct/README.md). Linux x86-64,
  ROCm 7.1.1, Rust 1.100.0, `gfx950:sramecc+:xnack-`, wave64, block 128.
  The provider identified the MI350X. HIP reported the generic name
  `AMD Radeon Graphics`.
- All 208 preflight cases passed. The persistent worker passed 21 requests
  across seven kernels, reuse and resizing, plus rejection of an unknown
  object. This used the runtime client source directly. The public Rust
  adapter's launch validation was tested offline.
- All 696 timed records passed input, output and guard checks. Each
  configuration uses the mean of two synchronized wall medians, each
  from 21 samples after three warmups. The second sweep reverses order.
  A separate profiling pass also passed validation.
- These are resident, single-device microbenchmarks. Compilation, transfers,
  worker IPC, preparation and validation are outside the timed interval.
  Results do not establish end-to-end application or multi-GPU speedups.
