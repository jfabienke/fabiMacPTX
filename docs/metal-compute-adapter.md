# KIR compute adapter for Objective-C

Use [KIRCompute.h](../crates/kir-metal/objc/KIRCompute.h) to run a synchronous
Metal-style compute client through AIR → KIR → G13. The app creates its own
device. Apple's device list, default selection and other processes stay unchanged.
See the [driver discovery study](metal-driver-discovery.md) for the reason.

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
| `newLibraryWithData:error:` | Check the function directory and SHA-256 of wrapped AIR, then run `llvm-dis` per entry | Tested macOS MTLB 2.9 compute layout, up to 64 functions, one kernel per wrapper |

Use trusted inputs. For source, install the Metal toolchain or set
`KIR_METAL_COMPILER` to its executable. For linked libraries, put a compatible
`llvm-dis` on `PATH`. Unsupported formats and failed tools return errors.

## Command semantics

- Use one thread and one shared buffer per command buffer, up to 256 MiB.
  Bind views by word-aligned byte offset. Supply valid extents for every
  view. Slots start at zero and must be contiguous. `setBytes` copies up to
  4 KiB in whole words at encoding time.
- Encode one-dimensional threadgroups of 1–256 threads, up to 65,536 groups.
  End each encoder before opening the next. `commit` executes in order on
  a private copy and publishes to the original host address after all jobs
  succeed. Check `status` and `error` after `waitUntilCompleted`.
- The device caches imported programs. Each program caches up to 32 G13
  compilations. O3 specialization uses the actual launch at dispatch.
  Every invocation still runs the CPU interpreter and Tier-1 simulator
  and checks the entire buffer. Offline GPU timestamps are zero.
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

The runner explicitly selects live mode. Each launch verifies GPU readback,
guards, a replay and the recovery counter. GPU times come from the initial
verification dispatch's completion record. They exclude import, CPU simulation,
driver setup and replay. Use the [separate performance study](../benchmarks/cuda/air-parity.md)
for repeated GPU measurements. The adapter measurements validate correctness.
