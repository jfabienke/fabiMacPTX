# Direct MI350X dispatch experiment

Compare HIP streams, HIP Graphs and two AMDA Linux KFD policies on the
same eight KIR HSACOs. Use one visible MI350X with `gfx950:sramecc+`,
wave64 and 128 threads per block. The default compiler stays offline.

- [P1 hardware results](../results/mi350x-p1-2026-12-20/README.md)
  cover exit, copy, four subgroup sums, accumulation and select.
- [P0 baseline](../results/mi350x-direct-2026-12-19/README.md)
  covers the first six objects with HIP streams and system-scope KFD.

## Build and test

Use Rust with the `x86_64-unknown-linux-gnu` target. Cross-builds from macOS
also need Zig on PATH. The build reads the exact Git tree at
[AMDA 735b3ad](https://github.com/cleett/amda/tree/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea).
Use a separate checkout at that revision. Run from the repository root.

```sh
export AMDA=/path/to/amda
python3 -B -m unittest discover -s benchmarks/amd/mi300x/direct
bash benchmarks/amd/mi300x/direct/build.sh
shasum -a 256 target/amd08-direct/direct.tar.xz
```

The build runs the native Rust tests and embeds the eight P1 objects and
three wide worker variants from `dump_hsaco --pointwise --vectorized`.
The packager verifies that each object appears
byte-for-byte in the executable. It includes AMDA's Apache-2.0 LICENSE
and NOTICE. The build uses direct rustc invocations to isolate AMDA
dependencies and avoid third-party Cargo build scripts.

## Hardware run

Use an isolated Linux x86-64 test machine with Python 3, access to the
allocated GPU's DRM render node and `/dev/kfd`, and ROCm development tools
for the identity probe and HIP control. Verify the archive digest before
extracting it into an empty directory on the test host.

```sh
tar xf direct.tar.xz
python3 -B -u run.py --live
```

Retrieve `results.json` before releasing the host. Use a fresh directory
for each run. A failed trial produces no new report. On the local host run

```sh
python3 -B benchmarks/amd/mi300x/direct/compare.py results.json > comparison.csv
```

The probe matches HIP's PCI address to the KFD topology and validates
architecture, SRAM ECC, wave size and launch limits. Each backend runs in
a separate process. Both HIP controls load libamdhip64. The KFD process
creates one queue, uploads the code, binds the kernel descriptor and submits
ordered 64-byte AQL packets. Each batch signals completion on its last packet.
The process exits on a failed submission or watchdog timeout. Inspect the
host before retrying a GPU fault.

## Replay policies

- `hip` enqueues one HIP stream launch per packet. `graph` uses
  [HIP stream capture](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/hipgraph.html)
  to instantiate one graph per configuration and launches it once per batch.
- `kfd` uses system-scope acquire and release on every packet. `agent`
  keeps the first acquire and last release at system scope. Between
  dispatches on the same GPU it pairs agent release with agent acquire.
  Both policies set the barrier bit on every [AQL packet](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/latest/api-reference/api.html)
  and ring one doorbell per batch. Do not apply this policy to cross-device
  dependencies or host access during a batch.

## Persistent Rust session

After the gated run passes, use the KFD index and render minor printed by
`Persistent session passed` on that host. Repeat the probe after device
reassignment. Supply an absolute path to the trusted worker.

```rust
use kir_runtime::amd::KfdSession;

let mut session = KfdSession::open(worker_path, kfd_index, render_minor)?;
session.dispatch(&artifact, &x, &mut y, 10)?;
session.close()?;
```

The worker checks the exact artifact bytes against seven scalar data
objects and wide copy, accumulation and select. Supply disjoint equal-length
`u32` slices of 128 to 16,777,216 words, and 1 to 100 launches. Scalar
objects require multiples of 128 words, wide objects multiples of 512.
Use `compiler.compile_for_u32_launch(&kernel, options, x.len(), 256)`
for pointwise kernels. The worker allocates 256-byte aligned buffers and
derives the physical grid from the matched object. It keeps the queue
alive and reuses the loaded kernel, allocations and packet list when
compatible. Each request exchanges the artifact and host buffers over
pipes. The client publishes the new output only after a complete response.
The session smoke test covers all ten data objects, reuse, resizing and
rejection of unknown objects and partial vector blocks.

## Reading the results

Each path passes 52 preflight cases. Each data kernel runs lane IDs,
four boundary impulses, integer overflow and deterministic random inputs.
Exit runs three grid sizes. Each timed case checks a single launch, the
measured batches and a separate profiling pass. Comparisons cover both
buffers and their 256-byte guards. Accumulation checks every replay's
contribution to `y[i] += x[i]` with wrapping arithmetic.

- Run HIP, Graph, KFD and agent in that order, then reverse the order.
  Each pass covers 87 configurations with three warmups and 21 samples
  at depths 1, 10 and 100.
- Raw times are nanoseconds per **batch**. The CSV averages both wall
  medians and divides by depth to give µs per launch. In `hip_over_agent`,
  ratios above 1 favor agent. Depth 1 measures synchronized latency.
  Larger depths measure amortized throughput. The same script can
  regenerate the historical P0 CSV.
- Device profiling uses HIP events or AMDA signal timestamps in a separate
  pass. Missing timestamps become JSON null. The timing boundaries differ,
  so use synchronized wall times for cross-backend ratios.
- Module load, first launch and preparation are recorded separately.
  Compilation, worker IPC, allocation, transfers and result checks are
  outside the warm interval.
