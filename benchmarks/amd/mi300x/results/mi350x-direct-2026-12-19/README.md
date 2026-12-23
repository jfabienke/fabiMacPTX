# Direct KFD versus HIP on MI350X

On 19 December 2026 UTC, a single Runpod MI350X ran all six KIR code objects
via both AMDA KFD and HIP. Each backend passed 38 preflight cases and two
timing sweeps of 63 configurations each. The 252 timed rows passed byte
comparisons, input preservation, guard checks and explicit cleanup. Each
includes a separate profiling sample set. All six native code object digests
match the [original HIP run](../mi350x-gfx950-2026-12-19/bundle_manifest.json).

## Synchronized wall time

Each comparison divides HIP time by KFD time. The table excludes the empty
exit kernel. It includes five data kernels at four sizes per depth. Each
configuration has equal weight regardless of buffer size.

| Launches per wait | Median HIP / KFD | KFD wins | KFD wins in both orders |
|---:|---:|---:|---:|
| 1 | 1.256× | 20/20 | 20/20 |
| 10 | 0.984× | 9/20 | 8/20 |
| 100 | 0.853× | 0/20 | 0/20 |

Examples below show µs per launch, including the amortized wait.

| Kernel | Elements | Depth | HIP | KFD | HIP / KFD |
|---|---:|---:|---:|---:|---:|
| Copy | 256 | 1 | 11.207 | 8.874 | 1.26× |
| Native64 Butterfly | 256 | 1 | 11.287 | 8.332 | 1.35× |
| Native64 Butterfly | 16,777,216 | 1 | 45.353 | 43.310 | 1.05× |
| Copy | 1,048,576 | 100 | 3.932 | 5.823 | 0.68× |
| Native64 Butterfly | 16,777,216 | 100 | 33.421 | 35.668 | 0.94× |

The host can enqueue a prepared KFD batch quickly. At depth 100, the
median of the 40 per-pass data-kernel enqueue medians was 0.491 µs per
batch for KFD versus 285.279 µs for HIP. The GPU can run during submission,
so that difference need not translate to earlier completion. For example,
the empty exit kernel at depth 100 still took 3.159 µs per launch on KFD
and 1.831 µs on HIP. The KFD packets use barriers and system-scope acquire
and release on every launch. Measure the effect of those fences in a
separate experiment before attributing the difference to them.

## Evidence and limits

- [Raw report](results.json) with SHA-256
  `52083c0eb87219989a89cde3d319e9fd7103419c0e4706606b6f5610e8d451eb`
  and [all 63 comparisons](comparison.csv).
- The [runner](../../direct/README.md) used the same Rust loop and bytes
  in separate processes, ordered HIP, KFD, KFD, HIP. Each configuration
  used three warmup batches and 21 samples. The CSV averages two synchronized
  medians for each backend before dividing. Depth 100 compares prebuilt
  AQL submission with 100 HIP stream launches. HIP Graph replay remains untested.
- One host, one session, wave64, `gfx950:sramecc+:xnack-`, 256 CUs,
  `rocm/dev-ubuntu-24.04:7.1.1-complete`. The process selected the single
  readable KFD render node matching the HIP PCI address. Other GPUs'
  restricted sysfs entries were skipped.
- The remote build used rustc 1.100.0 on Linux x86-64 at optimization
  level 2 with panic abort. The Pod received the six HSACOs and runner
  sources, fetched the pinned AMDA revision and checked its source hashes
  before compiling. The raw report identifies that Linux executable.
  A subsequent lint cleanup simplified host reference-buffer filling
  outside the timer. The hardware measurements predate that cleanup.
- This is a dispatch experiment on fixed kernels. It measures neither
  compile speed nor full CUDA compatibility. HIP provided the device probe
  and control. The KFD subprocess called AMDA HAL directly.
