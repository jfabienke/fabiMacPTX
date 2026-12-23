# KIR compute adapter for Objective-C

Use [KIRCompute.h](../crates/kir-metal/objc/KIRCompute.h) to run a synchronous
Metal-style compute client through AIR → KIR → G13. The app creates its own
device. Apple's device list, default selection and other processes stay unchanged.
See the [driver discovery study](metal-driver-discovery.md) for the reason.

The [mapped buffer study](../benchmarks/metal/adapter-mapped.md) measures
build, first result, repeated command latency and GPU execution separately.
It also measures the cost of handing work to the queue worker.
The [large-buffer comparison](../benchmarks/metal/adapter-large.md) covers
separate output storage and the CPU cost of waiting for completion.

## Try it offline

From the repository root on macOS with Rust and the macOS SDK, run

```sh
bash benchmarks/metal/build_adapter.sh
d=target/metal-adapter
python3 -B benchmarks/metal/adapter_cases.py "$d/scale" --air benchmarks/cuda/workloads/scaling.ll
```

The build runs a [two-dispatch SAXPY test](../crates/kir-metal/objc/test_compute.m)
and produces `work` and `scale`. The last command checks seven small cases
against the scalar reference, including unchanged bytes and guards. This path
needs neither a GPU nor a Metal compiler. Add `--full` for all 23 cases.

### Opt-in pointwise canonicalization

Build the [shared O3 pass](../benchmarks/cuda/frontend-optimization.md)
in a separate directory and qualify all 23 cases offline.

```sh
bash benchmarks/metal/build_adapter.sh --canonical
python3 -B benchmarks/metal/adapter_cases.py target/metal-adapter/canonical/scale \
  --mode qualify --full --air benchmarks/cuda/workloads/scaling.ll
```

This build substitutes [four VecAdd fingerprints](../crates/kir-metal/src/pins-canonical-pointwise.txt)
derived from the reviewed Native KIR shader with matching inputs and outputs.
Reproduce them with `python3 -B benchmarks/metal/adapter_pins.py --canonical-pointwise`.
The other 19 fixed-grid fingerprints and the default build are unchanged.

### Opt-in batched reductions

With `--canonical --live-iogpu`, native resident batches can also use
[warp-per-row reduction plans](../benchmarks/cuda/row-plan.md). The
adapter keeps the original logical launch in its replay key and passes
the physical grid to the GPU. It preserves the original schedule for
grids of 64 groups or fewer. Single launches and the other replay modes
retain their original grids.

The [separate fingerprints](../crates/kir-metal/src/pins-canonical-rows.txt)
bind both grids, the same full input and output digests and the reviewed
physical program. Reproduce them with
`python3 -B benchmarks/metal/adapter_pins.py --canonical-rows`.

## M1 Ultra results

On 16 December 2026, Mac13,2 with build 26B131 passed these
[correctness checks](../benchmarks/metal/results/m1-ultra-26B131-adapter.jsonl).
The scaling rows use the **same 23 cases** across six entry points.
Each client checked its complete buffer against the same reference.

| Client and input | Apple Metal | KIR CPU + G13 simulator | KIR Direct IOGPU |
|---|---:|---:|---:|
| Scaling, MSL source | 23/23 | 23/23 | 23/23 |
| Scaling, linked `.metallib` | 23/23 | 23/23 | 23/23 |
| Scaling, textual AIR | — | 23/23 | 23/23 |
| Scaling, fixed-width source | 7/7 | 7/7 | — |
| Application kernels, MSL source | 8/8 | 8/8 | — |

The recovery counter stayed at 1. A corrupted library, a changed input guard
and a live request without host approval all failed before submission.
The hardware client linked IOKit without a Metal.framework dependency.

The result file uses `msl` for source, `bin` for linked libraries and `air`
for text. Each scaling run discarded a warmup. We recorded one verification
interval per direct path and three samples per Apple control. These sample
counts support a timing sanity check only. Across the eight application
kernels, median first MSL library and pipeline setup was 40.75 ms. The
median of the eight cached setup medians was 2.50 µs over 21 repeats per
kernel. Setup excludes G13 compilation at dispatch. These figures cannot
establish an end-to-end compile or execution advantage.

## Integrate a client

Compile [KIRCompute.m](../crates/kir-metal/objc/KIRCompute.m) with ARC and
link Foundation and `target/metal-adapter/release/libkir_metal.a`.
Use the SDK's Metal headers for value types. Start with the checked-in
`examples/air/pointwise.ll` inside an Objective-C function.

```objc
NSError *error = nil;
id<KIRDevice> device = KIRCreateComputeDevice(KIRSimulate);
NSData *air = [NSData dataWithContentsOfFile:@"examples/air/pointwise.ll"];
id<KIRLibrary> library = [device newLibraryWithAIR:air error:&error];
if (!library) { NSLog(@"%@", error); return; }
id<KIRFunction> function = [library newFunctionWithName:@"saxpy"];
if (!function) { NSLog(@"Missing saxpy"); return; }
id<KIRComputePipelineState> pipeline =
    [device newComputePipelineStateWithFunction:function error:&error];
if (!pipeline) { NSLog(@"%@", error); return; }
```

The two benchmark clients use [local aliases](../benchmarks/metal/adapter-client.h)
under `-DKIR_ADAPTER`. Their normal builds still use Apple Metal. The aliases
cover the [25 observed protocol and selector pairs](metal-driver-discovery.md#how-much-metal-do-our-clients-use).
KIR objects implement their own protocols. They cannot be passed to Apple queues.

| Input | First use | Boundaries |
|---|---|---|
| `newLibraryWithAIR:error:` | Import textual AIR in process | [Supported AIR instructions and metadata](air.md#bindings-and-semantics) |
| `newLibraryWithSource:options:error:` | Invoke Xcode's `metal -fno-fast-math -S -emit-llvm` | Safe math. Optional source specialization of exactly `constant uint n [[function_constant(0)]];` |
| `newLibraryWithData:error:` | Check the directory and SHA-256 of wrapped AIR, then disassemble per entry or read a matching AIR pack | Tested macOS MTLB 2.9 compute layout, up to 64 functions, one kernel per wrapper |

Use trusted inputs. For source, install the Metal toolchain or set
`KIR_METAL_COMPILER` to its executable. For linked libraries, put a compatible
`llvm-dis` on `PATH` at import time. Unsupported formats and failed tools return errors.

### Prepare a linked library at build time

After building the linked library below, choose a new output file and run

```sh
d=target/metal-adapter
cargo run --offline --release -p kir-metal --example preimport --target-dir "$d" -- \
  "$d/scaling.metallib" "$d/scaling.airpack"
python3 -B benchmarks/metal/adapter_cases.py "$d/scale" --mode qualify --full \
  --metallib "$d/scaling.metallib" --air-pack "$d/scaling.airpack"
```

In an application, set `KIR_METALLIB_AIR_PACK` to the companion path before
loading that library. The process must use the matching library while the
variable is set. The importer checks both file digests, the original directory
and entry names, then lowers and verifies each AIR module. A missing, stale
or corrupt pack fails the import. Ship the pack as trusted application data.
The checksums detect damage and mismatches. They do not authenticate the producer.

## Command semantics

- Use one thread and one shared buffer per command buffer, up to 256 MiB.
  Bind views by word-aligned byte offset. Supply valid extents for every
  view. Slots start at zero and must be contiguous. `setBytes` copies up to
  4 KiB in whole words at encoding time.
- Encode one-dimensional threadgroups of 1–256 threads, up to 65,536 groups.
  End each encoder before opening the next. `commit` publishes to the original
  host address after all jobs succeed. Multiple jobs share a private working
  copy for rollback. Check `status` and `error` after `waitUntilCompleted`.
- The device caches imported programs. Each program caches up to 32 G13
  compilations. O3 specialization uses the actual launch at dispatch.
  Simulation, qualification and `KIRLive` run the CPU interpreter and Tier-1
  simulator on each invocation. Offline GPU timestamps are zero.
- Textures, rendering, asynchronous completion, independent allocations
  within one command and general Metal function specialization remain open.

## Reproduce the controls

The scaling runner defaults to MSL. For the linked path, build the library
once and pass it to both clients.

```sh
d=target/metal-adapter
xcrun -sdk macosx metal -fno-fast-math -c benchmarks/cuda/workloads/scaling.metal -o "$d/scaling.air"
xcrun -sdk macosx metallib "$d/scaling.air" -o "$d/scaling.metallib"
xcrun clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Metal -framework Foundation \
  benchmarks/cuda/scaling_metal.m -o "$d/stock-scale"
python3 -B benchmarks/metal/adapter_cases.py "$d/stock-scale" --mode apple --full --reps 3
python3 -B benchmarks/metal/adapter_cases.py "$d/scale" --mode qualify --full
```

Repeat the last two commands with `--metallib "$d/scaling.metallib"`.
Use `--fixed-width` on the small source cases with `--mode simulate` or
`--mode apple` to test function constants.

For the other client, use `compare_metal` to generate the eight fixtures.
Compile `benchmarks/metal/metal.m` with the stock flags above and substitute
its executable for `"$d/work"` to run the Apple control.

```sh
cargo build --offline --release -p kir-runtime --example compare_metal --target-dir "$d"
"$d/release/examples/compare_metal" --metal "$d/work" --iters 1
for k in repeat forward separate chain; do
  "$d/release/examples/compare_metal" --metal "$d/work" --iters 1 --step-size 1024 --workload "$k"
done
```

## Hardware qualification

`KIRQualify` checks the same launch fingerprint as `KIRLive` without submitting.
[The generator](../benchmarks/metal/adapter_pins.py) derives the
[23 approved fingerprints](../crates/kir-metal/src/pins.txt) from previously
reviewed O3 launches. A fingerprint binds the entry, grid, input, expected
output, G13 code, USC descriptor and uniforms. The adapter separately checks
the 256-thread block and pointer relocations. Changing even an input byte
requires new qualification. There is no automatic fallback to Apple Metal.

Direct submission can reset the GPU or panic macOS. Follow the
[dedicated-host requirements](../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only).
This adapter additionally limits live execution to the reviewed Mac13,2 profile.

```sh
bash benchmarks/metal/build_adapter.sh --live-iogpu
FABIMACPTX_LIVE_GO=1 FABIMACPTX_HOST_ALLOW=Mac13,2 \
  python3 -B benchmarks/metal/adapter_cases.py target/metal-adapter/hardware/scale \
  --mode live --full --air benchmarks/cuda/workloads/scaling.ll
```

In `KIRLive`, every launch checks GPU readback, guards, a second execution and
the recovery counter. GPU timestamps cover the first verification dispatch.
The original [AIR study](../benchmarks/cuda/air-parity.md) measures the backend
outside the Objective-C clients.

### Replay an already qualified launch

Use `KIRCreateComputeDevice(KIRReplay)` or change the runner to
`--mode replay --latency --reps 21`. Keep the same host and build opt-ins.
Replay uses the previously reviewed CPU and simulator evidence. It requires
an exact match to the original fingerprint, including the SHA-256 of the
expected output. It submits **one real GPU dispatch per request**.

The first request uploads the guarded arena and initializes the uniforms
and command stream. The worker keeps these allocations resident. It verifies
the first completed mapping against the approved SHA-256 before retaining
or publishing any changes. At 512 KiB and above, input hashing can overlap
compilation and the host copy. Submission waits for the full input check.

The adapter records SHA-256 state every 64 KiB of input. It can reuse the
last state for which it has independently established byte-for-byte equality
from the start of the readback. It hashes the remaining suffix in full.
These temporary states are released after the first verification.

On each ordinary repeat the adapter checks the entry, grid, block, every binding and
every input byte, including padding. For larger inputs the worker can restore
the mapping while this check runs. Only confirmation of a complete match
allows submission. A miss closes the worker and requires fresh qualification.

The worker retains and restores only runs of 4 KiB chunks that differed on
the first execution. After each completion it compares every changed run
against the saved result and every other byte against the immutable input.
That equality makes the same restoration valid for the next request.
The adapter publishes the changed runs from the matched snapshot to the
original host address. Even a launch that changes zero bytes must execute
and pass the checks. No writable GPU mapping escapes the worker.

`replayUploadedBytes` and `replayPublishedBytes` count logical arena bytes
copied per command. The first upload covers the full arena. Warm copies
cover the changed runs in each direction. These counters exclude scans,
control data, guard words and any multi-job rollback copy. See the
[resident measurements](../benchmarks/metal/adapter-memory.md) for timings.

The worker checks host model, OS build and loaded driver UUIDs before opening
the connection. It uses `sysctlbyname` and `KextManagerCopyLoadedKextInfo`
against the same driver allowlist. It checks both opt-ins and reads
`recoveryCount` from the matched service before and after each request.
Failures discard the session and leave the caller's buffer unchanged.

### Capture an immutable dispatch

When all inputs and bindings are fixed, encode one dispatch on a `KIRReplay`
device. End encoding and capture it **in place of** calling `commit`. Capture
is synchronous and publishes the first verified result to the original buffer.

```objc
NSError *error = nil;
id<KIRReplayPlan> plan = [command commitAndCaptureReplayWithError:&error];
if (!plan) { NSLog(@"%@", error); return; }
for (NSUInteger i = 0; i < repeats; ++i) {
    NSData *result = [plan replayWithError:&error];
    if (!result) { NSLog(@"%@", error); break; }
    consume(result.bytes, result.length);
}
```

The plan owns a dedicated queue, its original inputs and an extra immutable
copy of the entire first result. You can release or overwrite the original
buffer after capture. Repeats accept no arguments and never update that
buffer. Use ordinary commands for changing inputs or a writable result.

Each call restores the changed chunks and submits a fresh GPU command.
Starting at 640 KiB of changed data, restoration can overlap the preflight
health check. Both finish before submission. The worker checks the guards,
every byte of the completed mapping and the recovery counter before returning
the same immutable `NSData`. The plan exposes the latest GPU interval and
`replayUploadedBytes`. Failure returns `nil`, clears the metrics and retires
the plan. Use one thread per plan and release it to close the queue.

To run the [warm dispatch comparison](../benchmarks/metal/adapter-warm.md),
add `--capture` to the gated runner's `--mode replay --latency` options.

### Read a resident buffer in place

Use `commitResidentWithError:` for an exact, pinned launch when the consumer
can finish reading before another dispatch. Encode one job on a `KIRReplay`
device and end its encoder. This call runs the first job and leaves the
original host buffer unchanged. You can release it immediately afterwards.

```objc
NSError *error = nil;
id<KIRResidentBuffer> arena = [command commitResidentWithError:&error];
if (!arena) { NSLog(@"%@", error); return; }
BOOL ok = [arena withContents:^(const void *bytes, NSUInteger length) {
    consume(bytes, length);
}];
if (!ok) return;
if (![arena dispatchWithError:&error]) { NSLog(@"%@", error); return; }
// Optionally run eight more verified repetitions with one worker request.
if (![arena dispatchCount:8 error:&error]) { NSLog(@"%@", error); return; }
```

The block sees the full verified arena at the original offsets, excluding
the transport guard. Use one thread per buffer. The pointer is read-only
and valid **only inside the block**. Never retain it, write through it or
pass it to asynchronous work. Nested reads and reentrant dispatch fail.
If the result must outlive the read, copy the needed range or use
`commitAndCaptureReplayWithError:` for an owned snapshot.

The Rust API `ResidentSession::dispatch_mapped(count)` returns a completion
and an arena slice tied to an exclusive session borrow. The worker remains
idle until the next request or teardown. No extra full-output snapshot or
publication to caller memory is needed. The worker still retains the
original input and compact reference runs for full verification.

One initial upload populates the persistent mapping. For each changed run,
the worker can reconstruct a repeated four-byte word directly in that
mapping if it has checked every original word in the affected span.
Unchanged edges stay untouched. Other patterns use the original copy path.
`replayFilledBytes` counts bytes regenerated in place and
`replayUploadedBytes` counts host input copies. Neither includes comparisons.

Groups accept 1–128 identical commands. Every command independently restores
inputs, checks health, submits, waits and checks the GPU interval, guards,
full result and health. Only the last result becomes readable. A failed
command stops the group, retires the buffer and clears its metrics and view.
Invalid counts are rejected before submission. `completedDispatches`,
`gpuNanoseconds` and the byte counters cover the whole successful request.
The GPU start and end timestamps describe its last command.

### Read only the resident output

For pinned scaling launches with guarded X, Y and Z bindings, use the
following call in place of `commitResidentWithError:` when the consumer
only needs Z.

```objc
id<KIRResidentBuffer> output = [command commitResidentOutputWithError:&error];
if (!output) { NSLog(@"%@", error); return; }
[output withContents:^(const void *bytes, NSUInteger length) {
    consume(bytes, length);  // Z starts at byte zero, including any inactive lanes.
}];
```

The same lifetime and grouped dispatch rules apply. X and Y share a GPU
resource declared for reads. Z occupies a separate writable resource.
Each allocation has its own transport guard. The worker checks all input
bytes, padding, output and guards on every dispatch. The access declaration
alone does not establish hardware write protection.

`ResidentSession::split` verifies the final Tier-1 program against a fresh
G13 encoding and proves upper bounds on all device accesses for this
launch. The checker accepts direct 32-bit loads from X/Y and stores to Z.
It follows constant-count loops and conservatively merges masked paths.
An unknown index, an unexpected base or a bound beyond its payload rejects
the split request before allocation. The existing AIR pins, health checks
and first-result digest still apply. The adapter charges this proof to
`replayCompileNanoseconds` once per new split plan.

Mapped arenas of at least 2 MiB use 1 MiB comparison chunks. Restores
below 2 MiB keep 384 KiB chunks so multiple workers can share the writes.
After a previous long wait on the same plan, the worker can sleep once
for up to 140 µs when it has observed scheduling and drained the ring.
Only the matching completion record releases the mapping for verification.

### Pipeline independent repetitions

Use a pipeline when the same qualified launch can run independently on
two private copies of the input. Finish encoding exactly one job on a
`KIRReplay` device. The [pipeline comparison](../benchmarks/metal/adapter-pipeline.md)
includes setup, single commands and groups of eight.

```objc
NSError *error = nil;
id<KIRResidentBuffer> result =
    [command commitResidentPipeline:KIRPipelineBatch error:&error];
if (!result) { NSLog(@"%@", error); return; }
if (![result dispatchCount:8 error:&error]) { NSLog(@"%@", error); return; }
[result withContents:^(const void *bytes, NSUInteger length) {
    consume(bytes, length);  // Verified Z from the last logical launch.
}];
```

The commit runs exactly once. A one-command request always uses the
primary queue. The first request of two or more commands initializes
and checks the second queue within the requested count. That group runs
serially. Subsequent groups follow the selected policy.

| Policy | Scheduling |
|---|---|
| `KIRPipelinePrefetch` | Restore and check the next arena while the current command runs. Submit serially. |
| `KIRPipelineOverlap` | Give each worker one independent command, then wait for both verifications before the next pair. |
| `KIRPipelineBatch` | Send one group to each worker. Each worker restores, submits and verifies its share independently. |

Both queues use the same proven launch, compiled once. Each owns its own
GPU allocations, queue state, notification ring and verified reference.
Budget for a second resident arena and reference runs. Each worker allows
one GPU command in flight. Batch mode amortizes worker handoffs while
retaining a separate IOGPU submission and completion per launch.

The caller waits for both workers. Only the last logical output is
readable. Its GPU timestamps may precede the other queue's final
completion. The sum in `gpuNanoseconds` can include overlapping intervals.
Measure throughput using elapsed group time divided by the requested count.
On a worker failure the peer stops at its next submission check, any
in-flight command is drained or handled as uncertain by the transport,
and the entire plan retires without publishing a partial result. The
existing scoped read rules and 1–128 count limit apply. Use serial
dispatch for dependencies or when each intermediate output is needed.

### Submit a native batch

Use `commitResidentNativeBatch:error:` on a `KIRReplay` command with one
reviewed, independent 1D launch. The commit itself executes the full
group. Pick a fixed width from 2 through 8. This path is qualified on
Mac13,2 with the pinned 26B131 driver profile.

```objc
NSError *error = nil;
id<KIRResidentBuffer> group =
    [command commitResidentNativeBatch:8 error:&error];
if (!group) { NSLog(@"%@", error); return; }
// A second group of eight, with the original inputs and launch.
if (![group dispatchWithError:&error]) { NSLog(@"%@", error); return; }
[group withContents:^(const void *bytes, NSUInteger length) {
    consume(bytes, length);
}];
```

Each request uses one submission and one completion. `completedDispatches`
counts logical launches. The GPU timestamps and `gpuNanoseconds` span the
entire command. Divide group time by the width to measure throughput.
`dispatchCount:error:` accepts only the captured width. A width error
leaves the previous view intact. Submission or verification failure
retires the plan.

The compiler must prove that X/Y are read-only and Z is write-only.
All launches share X/Y and the shader. Each has its own uniforms,
pipeline descriptor and guarded Z in a single output allocation.
Budget for the shared input prefix and one output stride per launch.
The stride includes the guarded Z tail and a 16-byte transport guard,
rounded up to 16 KiB. The output allocation is capped at 256 MiB.

The worker checks health before and after each command, compares the
entire input prefix once per group, and checks all output slots and
guards. On the first group each peer must match the first output,
which must satisfy the pinned digest. On repeats each slot must match
the retained reference. The scoped read exposes only the last Z.
Use separate commands for dependencies, changing inputs, intermediate
readback or per-launch timing. See the [native batch measurements](../benchmarks/metal/adapter-native.md).
