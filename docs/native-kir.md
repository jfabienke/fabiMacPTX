# Native KIR API

**Experimental.** Build, verify, compile and execute a kernel from Rust without PTX, textual KIR, JSON or the CLI. The core crates have no external Rust dependencies. The optional AMD and SPIR-V object emitters invoke Clang. The [KIR specification](kir-spec.md) and language bindings remain preliminary.

The [architecture proposal](kir-architecture.md) explains how future structured operations would lower into verified Core KIR. The existing builder and examples below use the current API.

## Run SAXPY

From the repository root, run the [complete Rust example](../crates/kir-runtime/examples/saxpy.rs).

```sh
cargo run --release -p kir-runtime --example saxpy
cargo test -p kir-runtime
```

The example runs on the CPU and G13 simulator. It constructs the [fixture](../examples/kir/saxpy.case.json) in memory. Two groups of eight lanes process twelve elements, leaving four trailing values unchanged. Both paths check the output and the read-only input.

For another Rust application, add a path dependency on `crates/kir-runtime`. The following function builds and launches the same kernel.

```rust
use kir_runtime::{Argument, Device, KernelBuilder, Target, launch_1d};

fn saxpy() -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut k = KernelBuilder::new("saxpy");
    let n = k.scalar::<i32>("n");
    let alpha = k.scalar::<f32>("alpha");
    let x = k.input::<f32>("x");
    let y = k.inout::<f32>("y");
    let i = k.global_id_x_i32();
    k.return_if_ge(i, n);
    let xi = k.load(x, i);
    let yi = k.load(y, i);
    let result = k.fma(alpha, xi, yi);
    k.store(y, i, result);
    let program = k.finish()?;

    let device = Device::new(Target::G13Simulator);
    let exe = device.compile(&program, Default::default())?;
    let host_x: Vec<_> = (0..16).map(|i| i as f32).collect();
    let x = device.buffer_from(&host_x);
    let mut y = device.buffer_from(&[1.0_f32; 16]);
    exe.launch(launch_1d(2, 8), &mut [
        Argument::scalar(12_i32), Argument::scalar(2.0_f32),
        x.input(), y.inout(),
    ])?;
    Ok(y.read())
}
```

## Native KIR benchmarks

The [FP32 example](../crates/kir/examples/native_scaling.rs) builds vector
addition, two FMA workloads, row reduction and two matrix products directly
in Rust. It emits [textual KIR](../benchmarks/cuda/workloads/scaling.kir)
for the guarded CLI. See the [three-way comparison](../benchmarks/cuda/native-scaling.md)
for timing against NVCC PTX on G13 and hand-written Metal on the same inputs.
The [optimization follow-up](../benchmarks/cuda/native-optimization.md)
includes an alternate 256-element row reduction. Generate it with
`cargo run -p kir --example native_scaling -- --warp-rows`. Launch one
256-thread group per eight rows. The caller must provide complete groups.

Generate [cooperative variants](../benchmarks/cuda/cooperative.md) with
`cargo run -p kir --example native_scaling -- --tile` or `--pairs`.
Use 256 threads per group. For square power-of-two matrices of width
`n >= 32`, launch `n²/256` groups for `gemm` and `n²/1024` for `gemm4`.
The paired sum needs an eight-byte aligned input and complete 512-element
chunks. Launch one group per row. The guarded runner limits hardware
execution to the reviewed sizes. Choose these kernels explicitly and
enable `o3-cooperative` for the G13 CLI.

## Interfaces and responsibilities

| Layer | Implementation | Contract |
|---|---|---|
| Raw KIR | [IR](../crates/kir/src/ir.rs) and [verifier](../crates/kir/src/verify.rs) | Frontends and search tools can construct modules directly. Import with `VerifiedKernel::import(module, entry, bindings)` to specify which parameters hold buffer addresses. |
| Typed construction | [Builder](../crates/kir/src/builder.rs) | Allocates SSA IDs, blocks and parameter offsets. Supports `f32`, `i32` and `u32`, addition, multiplication, explicit FMA, constants and an optional signed early return. |
| Portable transformation | [Optimizer](../crates/kir/src/opt.rs) | Eliminates common expressions. `a.then(&b)` fuses pointwise programs with matching positional signatures and guards, forwarding intermediate values. |
| Compilation | [Runtime](../crates/kir-runtime/src/lib.rs) | `Backend` exposes capabilities and an associated artifact type. Each device caches up to 64 compiled programs by structural equality, entry, bindings and options. |
| Execution | [Dispatch](../crates/kir-runtime/src/dispatch.rs) | Synchronous, device-scoped buffers. Validate arguments and compare results before committing writable output. |
| G13 adapter | [Shared functions](../crates/kir-runtime/src/g13.rs) | The runtime reuses structural verification of immutable programs. Raw lowering verifies KIR before target checks. Both paths share uniform layout and Tier-1 simulation. The CLI handles argument parsing, file selection, gated submission and reporting. |

### Check a target profile

For a builder result or verified import, inspect one entry without generating
code. Keep its requirements and reassess each proposed launch independently.

```rust
use kir_runtime::{FloatMode, VerifiedKernel, capability::TargetEnvironment, launch_1d};

fn fits_profile(program: &VerifiedKernel) -> bool {
    let req = program.requirements(FloatMode::G13);
    let report = TargetEnvironment::g13().assess(&req, Some(launch_1d(2, 8)));
    report.supported()
}
```

`VerifiedKernel::requirements` reuses verification. For mutable IR,
`Kernel::requirements(mode)` verifies the entry and returns a `Result`.
Inspect `report.decisions` for operations and `report.issues` for launch
and resource limits. A profile covers a [documented Core subset](kir-architecture.md#inspect-a-kernel).
Device compilation and dispatch still enforce their own import, ABI, buffer
and geometry checks. The wave64 model cannot emit an AMD object.

Use `TargetEnvironment::wave64_simulator(mode)` to inspect the executable
software profile. Call `kir_eval::evaluate_wave64(&module, Some("row_sum"), &case, mode, true)`
to [compare three engines offline](kir-architecture.md#execute-on-wave64).
The final argument adds strict O2 G13 simulation. A successful result contains
the dynamic arena, physical wave counts and a `g13_checked` flag.

### Select a subgroup width

The experimental `SubgroupSum` operation broadcasts the wrapping `u32` sum
of each complete subgroup to its members. Choose `Logical32` to retain two
independent sums per wave64 or `Native` to use the target width.

```rust
use kir_runtime::{SubgroupSum, SubgroupWidth};

let plan = SubgroupSum::plan(SubgroupWidth::Native, 64, 128)?;
let reference = plan.expand()?;
```

The arguments are the policy, physical width and one-dimensional block size.
Launch the expansion with that same block size and one input and output word
per invocation. The planner rejects incomplete waves. The expanded program
uses ordinary `kir 1` operations and is ineligible for pointwise fusion.
See [W05–W08](../benchmarks/amd/README.md) for the corresponding AMD objects.

### Evaluation and search from Rust

Run the [offline example](../crates/kir-search/examples/optimize.rs) with `cargo run -p kir-search --example optimize`. It builds a vector-add kernel in Rust, loads the existing case fixture and passes the module directly to the search engine. It replays the winner with its selected entry point, launch geometry and compiler settings.

| Task | API | Result |
|---|---|---|
| Load an input | [`kir_eval::load_case`](../crates/kir-eval/src/case.rs) | An immutable case with parameters, initial memory and an optional expected result. Clones share the backing data. |
| Evaluate a module | [`kir_eval::evaluate`](../crates/kir-eval/src/lib.rs) | CPU output, optional expectation or baseline comparison, compiler metrics, both G13 binaries, packed uniforms and a Tier-1 comparison. Errors identify the stage and preserve mismatch details. |
| Rank source variants | [`kir_search::batch::evaluate_batch`](../crates/kir-search/src/batch.rs) | Parallel results deduplicated by code hash, Pareto membership and a failure histogram. Omitting the case requests compilation only. |
| Optimize a kernel | [`kir_search::evolve`](../crates/kir-search/src/evolve.rs) | A seed baseline and ranked elites. Use `SearchOptions::seed` to repeat the search. Each candidate must agree with the first seed on the supplied case. |
| Keep a search across runs | [`kir_search::archive`](../crates/kir-search/src/archive.rs) | Use `initialize` in a fresh directory, then `Archive::open` and `ingest` for each round. The CLI and library share the same single-writer archive format. |

For a native program, pass `program.module()` and `Some(&program.kernel().name)` to the evaluator. For text input, `parse_module_auto` accepts KIR, PTX and [Apple AIR](air.md). Use `evaluate_cpu` for interpreter-only workloads and `evaluate_with_launch` to try another grid or block size. The [case rules](../README.md#case-validation) apply to all three paths.

Static ranking uses estimated cycles. Validate winners on additional cases before drawing performance conclusions. To measure finalists separately, enable `SearchOptions::retain_outputs` and supply verified timings to `promote_elites` in rank order. For an archive round, call `prepare`, measure the returned prefix and pass one verdict per planned candidate to `finish`. An incomplete round leaves the saved archive unchanged. Neither library submits GPU work.

### Compiler sessions

Keep one [`kir_eval::Compiler`](../crates/kir-eval/src/compiler.rs) per
session for repeated KIR, PTX or AIR builds. Share it across workers. The
following example assumes `source`, a loaded `case`, and an `opt` level.

```rust
let compiler = kir_eval::Compiler::default();
let module = compiler.parse(source)?;
let first = compiler.compile(&module, Some("saxpy"), Some(&case), opt)?;
let again = compiler.compile(&module, Some("saxpy"), Some(&case), opt)?;
assert!(!first.cache_hit && again.cache_hit);
let checked = compiler.evaluate(&module, Some("saxpy"), &case,
                                kir_eval::FloatMode::G13, opt, None)?;
assert!(checked.simulation.ok);
```

Parsing uses exact source text. The compiled entry matches the bound kernel,
entry name, full optimization policy, packed arguments, launch geometry
and shared initialization. Changing input buffer contents can reuse code.
`evaluate` rebuilds bindings and reruns the CPU, baseline and simulator
checks. Use it for interpreter-dependent launch bindings such as ordered
rendezvous. `compile` performs no dispatch or output verification.

Each cache retains the 64 most recently used entries by default.
`Compiler::new(n)` controls both capacities, including zero to disable
retention. `stats()` returns counters. `clear()` evicts entries and resets
counters while existing handles remain usable. A shared compilation's
`metrics.compile_us` records the original build cost. Owned metrics from
`into_metrics()` and `evaluate` report zero compile time on hits.

The CLI shares a session per batch, evolution run or archive ingestion.
Evolution starts with parsed genomes, so its parse counters stay zero.
Failed builds can be retried. No compiled artifacts persist across
processes. The separate `kir_runtime::Device` cache still serves typed
builder programs.

### Verification and numerical behavior

`finish()` verifies the module and returns an immutable handle. Clones share the program. Transformations reverify their output. Execution reuses structural verification while preserving target checks and launch validation.

Use `Target::Cpu(FloatMode::Ptx)` or `Target::Cpu(FloatMode::G13)` for reference execution. The simulator target compares the entire device arena bit-for-bit against the G13 interpreter. A mismatch identifies the failing target and byte. The launch report distinguishes simulation and hardware checks. An imported signature describes how to bind memory and does not prove arbitrary pointer accesses are in bounds. Live execution and cross-compilation accept builder programs only.

The default optimizer preserves separate multiply and add operations. Set `CompileOptions { optimize: true, contract: true }` to permit FMA contraction. This can change rounding. The reference executes the transformed program. Use `k.constant(value)` to specialize a program at construction time.

The G13 [optimization tiers](optimization-tiers.md) share the same launch API. The following example selects O3 with strict arithmetic.

```rust
use kir_runtime::{NumericalOptions, OptimizationTier};
let exe = device.compile_with_tier(&program, OptimizationTier::O3, NumericalOptions::default())?;
```

O1 preserves program order and skips portable expression analysis under strict arithmetic. O2 shares its cache entry with the standard optimized call. O3 reports the selected schedule and candidate costs through `exe.binary()` in `tier1.opt_report.search`. Set `NumericalOptions { contract: true }` to allow contraction. The CPU interpreter rejects explicit O1 and O3 requests.

### Composing pointwise kernels

Use `first.then(&second)?` for two stages or `first.then_many(&[&second, &third])?` for a longer sequence. The latter remaps values, forwards intermediate results and verifies the combined kernel once. It accepts builder kernels with matching positional bindings and the same optional length guard. An empty chain returns the original program.

Use the same buffers, scalar values and launch dimensions for every stage. Only fuse when intermediate writes are unobservable and each lane consumes its own element. Keep distinct launches for cross-lane dependencies or host readback between stages. The [offline example](../crates/kir-runtime/examples/optimization_steps.rs) compares four updates against a scalar reference, including the inactive tail.

### Reuse and live execution

Retain the device, executable and buffers across launches. A second SAXPY call reads the previous contents of `y`. Use `Buffer::write` to restore inputs before independent trials. Each launch still packs a host arena and computes a reference. Measure these costs separately from GPU time.

The runtime currently accepts one-dimensional launches with up to 1,024 threads per group, signed 32-bit indices and no dynamic shared memory. G13 limits parameters to 112 bytes. Its compiler can reject operations that the interpreter accepts.

Only on a dedicated test Mac, follow the [four live opt-ins](../README.md#2-gated-live-hardware-probe-dedicated-test-mac-only) before running the example with `--features live-iogpu -- --live`. The common transport requires a qualified driver and a [model-specific compute-state layout](../benchmarks/metal/g13-recovery.md) for `MacBookPro18,3` or `Mac13,2`. Each live executable owns a [session](../crates/agx-iogpu/src/session.rs) that reuses the queue and mappings for an identical submission template and allocation size. Changing scalar arguments, geometry or allocation size recreates the session. Dropping the executable closes it. Offline tests exercise a mock worker. Physical reuse and timing require dedicated hardware validation.

## Cross-compilation

[CrossCompiler](../crates/kir-runtime/src/cross.rs) lowers the builder subset to OpenCL C with a fixed workgroup size. Pass a compatible Clang path explicitly. The entry is `kir_main` and arguments follow binding order. The targets are AMD `gfx1100` and `gfx90a` relocatable objects and 64-bit OpenCL SPIR-V. These are offline artifacts. Linking, device execution and numerical conformance remain separate milestones.

```sh
KIR_CLANG="$(command -v clang)" cargo test -p kir-runtime cross_compile_pointwise_objects -- --nocapture
```

Without `KIR_CLANG` the test checks generated source only. The optional compiler must support AMDGPU and SPIR-V for all six object checks.

The [native AMD backend design](amd-backend.md) proposes a separate Rust path from verified KIR to loadable AMD code objects. It keeps this Clang adapter as a reference and uses HIP for optional hardware validation.

## C and Python

The [C header](../crates/kir-ffi/include/kir.h) and [Python wrapper](../crates/kir-ffi/python/native_kir.py) expose same-thread float maps over `x`, `y` and `alpha`. Compose add, multiply and FMA expressions, compile once and reuse the map. Each call copies the input arrays. The interface supports the CPU and G13 simulator.

```sh
cargo build -p kir-ffi
cc -Icrates/kir-ffi/include crates/kir-ffi/tests/saxpy.c -Ltarget/debug -lkir_ffi \
  -Wl,-rpath,"$PWD/target/debug" -o target/debug/kir-c-test
target/debug/kir-c-test
PYTHONPATH=crates/kir-ffi/python python3 -B crates/kir-ffi/tests/test_map.py
```

Set `KIR_LIBRARY` to load a different shared library. With `crates/kir-ffi/python` on your Python path, use the context manager to release the compiled map.

```python
from native_kir import Map

with Map("g13-sim") as k:
    k.compile(k.fma(k.alpha, k.x, k.y))
    assert k.run([1, 2, 3], [1, 1, 1], alpha=2) == [3, 5, 7]
```

See the [roadmap](roadmap.md) for the remaining work before stabilizing the API.
