<p align="center">
  <img src="assets/kir-logo.jpg" alt="KIR Open Source Logo" width="200" />
</p>

# fabiMacPTX

**Compile NVIDIA PTX directly to native Apple Silicon (G13) machine code and execute it on macOS with zero `Metal.framework`.**

> **Major milestone · 20 December 2026**
>
> [Native KIR reached rocBLAS parity on AMD MI350X](docs/roadmap.md#native-kir-matrix-multiplication-on-mi350x) for 2048² FP64 matrix multiplication, sustaining 58.5 TFLOP/s in two validation runs. KIR outperformed rocBLAS at 512² and 1024² in both runs. All 414 hardware trials passed.

> **Major milestone · 13 December 2026**
>
> [All 634 entries in the pinned CUDA Samples corpus compile to G13](docs/roadmap.md#full-compiler-coverage-of-the-pinned-cuda-samples-corpus) and pass offline Direct IOGPU preflight. At this milestone, 204 entries had passed differential simulation and five had passed hardware tests.

`fabiMacPTX` is a clean-room, zero-dependency Rust stack (`MIT OR Apache-2.0`) that lowers NVIDIA PTX and a [compute subset of Apple AIR](docs/air.md) into a typed SSA kernel IR (`kir`), optimizes and encodes native Apple G13 GPU machine code (`agx-codegen`) with Tier-1 hazard verification and offline differential simulation, checks resource ownership, descriptors, CDM stream structure, and shader termination before submission (`agx-iogpu`), and dispatches compute streams directly through macOS `IOKit` — without linking `Metal.framework` or invoking Apple's XPC shader compiler.

---

## AMD compiler

[Reusable AMD compilation](docs/amd-general-coverage.md) passes all **634 pinned
CUDA Samples entries** and **744 launches per target** in offline differential
simulation for MI300X (gfx942) and MI350X (gfx950). Of the 634 entries,
534 use default KIR semantics and 100 opt into inactive shuffle-down zero-fill.
The compiler fixes the logical block shape and takes the grid, scalar values
and buffer addresses at dispatch. Hardware qualification is separate.
The [original mixed-mode replay](docs/amd-cuda-coverage.md) remains available.

```sh
cargo run -p fabimacptx-cli -- amd compile examples/kir/saxpy.kir --target gfx950 --reusable --block-x 32
```

## Architecture

```text
  NVIDIA PTX (.entry) or Apple AIR (!air.kernel)
         │
         ▼
  ┌──────────────┐
  │ crates/kir   │  PTX/AIR frontends -> typed SSA KIR -> verifier -> IEEE-754 softfloat interpreter
  └──────┬───────┘
         │
         ▼
  ┌──────────────────┐
  │ crates/          │  KIR -> optimized MIR or masked blocks with explicit edge copies
  │ agx-codegen      │      -> native Apple G13 ISA + 23 B USC descriptor + static verifier + sim
  └──────┬───────────┘
         │
         ▼
  ┌──────────────────┐
  │ crates/          │  IOGPUFamily/AGXG13X wire structs, CDM stream builder, pre-submit
  │ agx-iogpu        │  verifier, 4-slot seg_shmem ring, adaptive spin wait (IOKit only)
  └──────┬───────────┘
         │  (ZERO Metal.framework linked)
         ▼
  Apple Silicon G13 GPU (IOGPUFamily / AGXG13X)
```

---

## Apple AIR frontend

[Import Metal compute kernels](docs/air.md) from textual AIR or binary `.air` objects. Text runs offline using Rust alone. Binary input uses `llvm-dis` from `PATH`. The [PTX, AIR and Native KIR comparison](benchmarks/cuda/frontends.md) measures compilation, cache reuse and GPU execution on the same 23 workloads. See the [PTX optimization results](benchmarks/cuda/frontend-optimization.md) for updated build times and the opt-in `o3-canonical` pass.

Objective-C clients can opt into the [KIR compute adapter](docs/metal-compute-adapter.md). It accepts textual AIR, Metal source and a compute-only subset of linked `.metallib` files. Run `bash benchmarks/metal/build_adapter.sh` on macOS for the offline smoke test. Apple's default device and other applications are unchanged.

The [M1 Ultra mapped buffer study](benchmarks/metal/adapter-mapped.md) measured **1.28×** faster builds from textual AIR than Apple's linked Metal library and **1.001×** warm dispatch, effectively parity across 23 qualified launches. The [large-buffer follow-up](benchmarks/metal/adapter-large.md) measures the optional split output view and CPU cost of waiting for completion. [Resident buffers](docs/metal-compute-adapter.md#read-a-resident-buffer-in-place) let callers read verified results directly in GPU memory. The [two-queue pipeline](benchmarks/metal/adapter-pipeline.md) improved verified group throughput **1.844×** over serial KIR. The [native batch follow-up](benchmarks/metal/adapter-native.md) put eight independent repetitions in one KIR command. Verified throughput reached **2.74×** the two-queue KIR rate and **1.22×** shared-input Metal across 23 cases. KIR built **1.26×** faster. Verified throughput was effectively tied on the five large cases, where Metal still led on GPU time.

```sh
cargo run --release -p fabimacptx-cli -- eval examples/air/pointwise.ll \
  --kernel saxpy --case examples/air/saxpy.case.json --g13 --O3 --fp strict
```

On the [M1 Ultra AIR benchmark](benchmarks/cuda/air-parity.md), KIR led both Apple Metal paths in all 23 median GPU times by a geometric mean of **1.92×**. Fresh binary AIR builds were **2.94× faster** across eight distinct shaders. Apple's library path retained a small lead on previously seen binary exports. Use `--features o3-immediates` and `eval --g13 --O3 --fp strict --sb batch0` with a case. The [generic baseline](benchmarks/cuda/air-metal.md) remains available separately.

## Native Metal comparison

The [cooperative Native KIR kernels](benchmarks/cuda/cooperative.md) led
fixed-width Metal on median GPU time in **9 of 9** cases on the 48-core
M1 Ultra. The geometric mean speedup was **1.16×** over Metal and
**1.44×** over the previous KIR build. With the same tiling and paired
loads implemented in Metal, KIR led by **1.13×** across the eight changed
programs and sizes. These experiments use explicit KIR kernels and the
opt-in `o3-cooperative` feature. Compilation took longer, and fixed-width
Metal led at p90 in six of the nine cases.

The [earlier Native KIR optimization results](benchmarks/cuda/native-optimization.md)
on the 48-core M1 Ultra show **1.14×** geometric mean speedup over the
original Native KIR across 23 cases and **1.30×** across the 11 changed
cases. Tuned KIR led the original Metal controls by **2.09×** on median
GPU time. In a separate nine-case comparison, giving Metal the loop
width at compile time put **Metal ahead by 1.22×**. Metal won all six
matrix products in that run.

The earlier [three-way FP32 benchmark](benchmarks/cuda/native-scaling.md) runs
Rust-built Native KIR, NVCC PTX and hand-written Metal on the same M1 Ultra.
Native KIR and PTX both led Metal on median GPU time in all 23 cases, with
geometric mean speedups of **1.87×** and **1.85×** respectively. Both used
the opt-in `o3-launch` feature and Direct IOGPU.

In the earlier two-way run, Direct G13 beat hand-written Metal on
median GPU time in all 23 FP32 cases on the 48-core M1 Ultra, with a **1.83×**
geometric mean speedup. It led in 21 cases at p90 and 19 at p99. See the
[measurements and build instructions](benchmarks/cuda/metal-parity.md).

The [three-way M1 Ultra comparison](benchmarks/metal/g13-recovery.md#three-way-comparison) covers hand-written Metal, KIR-generated Metal and native G13 via direct IOGPU. All eight cases passed six rounds on the corrected compute-state layout. Keep these results separate from the M1 Pro measurements below.

The [CUDA Samples coverage tracker](benchmarks/cuda/README.md) records PTX translation and G13 emission after each compiler change. A separate set of guarded CUDA kernels measures execution on identical inputs.

## Measured Silicon Results (Apple M1 Pro, macOS `26B131`)

Measured back-to-back on an Apple M1 Pro (`AGXG13X`, 16 GiB) with bit-exact (`0 ULP`) output verification, zero GPU faults (`recoveryCount` delta `0`), and peaceful GPU sharing with macOS WindowServer:

| Benchmark | Native Metal (`MSL → Apple Compiler → Metal`) | `fabiMacPTX` (`PTX → G13 ISA → IOGPU`, zero Metal) |
|---|---|---|
| **Links `Metal.framework`?** | Yes | **No** (`IOKit` + `libSystem` only) |
| **Cold compile (`saxpy`)** | `77.4–492.9 ms` (XPC `MTLCompilerService`) | **`0.19–0.54 ms`** (in-process, `102 B` G13 + `23 B` USC) |
| **Host round-trip (`N = 1000`, 32× median)** | `193 µs` | **`100–125 µs`** (`113 µs` median across 5 runs) |
| **Small GPU time (`N = 1000`, `16×64`, 32×)** | `9.50 µs` | **`3.83–5.83 µs`** (min `3.25 µs`, tail lanes predicated off) |
| **Shared-memory reverse (`256 B`, `64`/TG)** | `9.50 µs` | **`4.25–7.04 µs`** (cross-SIMDgroup barrier, `1024/1024` exact) |
| **Large bandwidth (`N = 65,536`, `768 KiB`)** | `47.9 GB/s` (`16.4 µs`) | **`60.9–120.2 GB/s`** (`6.5–12.9 µs`, base / boosted clock) |

---

## Crates (Zero External Dependencies)

| Crate | Purpose | Platforms |
|---|---|---|
| [`crates/kir`](crates/kir) | NVIDIA PTX and Apple AIR frontends, typed SSA IR ([KIR v1 Preliminary Spec](docs/kir-spec.md)), verifier, deterministic softfloat CPU interpreter | Any (macOS, Linux, Windows) |
| [`crates/kir-runtime`](crates/kir-runtime) | [Native KIR](docs/native-kir.md) execution, typed buffers, compilation cache, optional Clang object emission | Offline CPU and G13 simulation, gated live G13 on macOS |
| [`crates/kir-eval`](crates/kir-eval) | Case loading, CPU reference execution, G13 compiler metrics and differential checks | Offline |
| [`crates/kir-search`](crates/kir-search) | Batch ranking, MAP-Elites evolution, mutation and persistent archives | Offline, accepts caller-supplied measurements |
| [`crates/kir-ffi`](crates/kir-ffi) | Experimental C and Python bindings for pointwise float kernels | Offline |
| [`crates/kir-metal`](crates/kir-metal) | Opt-in Objective-C compute API for AIR with synchronous command buffers | macOS, offline by default and gated Direct IOGPU for reviewed cases |
| [`crates/agx-codegen`](crates/agx-codegen) | Apple G13 ISA encoder/decoder, `-O2` optimizer, 23-byte USC descriptor builder, static hazard verifier, functional G13 simulator | Any |
| [`crates/agx-iogpu`](crates/agx-iogpu) | `IOGPUFamily`/`AGXG13X` compute wire structs, CDM stream builder/verifier, pre-submit address/shader verifier, opt-in live IOKit probe | Offline on any OS; live IOKit on macOS Apple Silicon |
| [`crates/fabimacptx-cli`](crates/fabimacptx-cli) | Machine-ergonomic, token-frugal 1-line JSON CLI (`fabimacptx`) + portable [LLM Agent Skill](skills/fabimacptx-kir/SKILL.md) for KIR/PTX kernel synthesis & optimization | Any (live `live-bench` gated on macOS) |

---

## Evaluate and optimize from Rust

Inspect [kernel requirements and target support](docs/kir-architecture.md#inspect-a-kernel) offline with `cargo run -p fabimacptx-cli -- requirements examples/kir/saxpy.kir --g13`. The report lists each typed operation, its KIR locations and any missing capability.

Test two logical 32-lane warps on the [software wave64 simulator](docs/kir-architecture.md#execute-on-wave64). This command compares the entire buffer image against the KIR interpreter and the G13 simulator offline.

```sh
cargo run --offline --release -p fabimacptx-cli -- wave64 examples/kir/logical_warps.kir \
  --case examples/kir/logical_warps.case.json --g13 --compare-g13
```

Choose a [G13 optimization tier](docs/optimization-tiers.md) with `--O1` for interactive builds, `--O2` for the default schedule or `--O3` to compare three schedules. Use `--O0` for diagnostics. See [measurements by implementation step](benchmarks/optimization/README.md) for compile times and offline validation.

Run `cargo run -p kir-search --example optimize` to build a vector-add kernel, search for compiler settings and replay the best candidate against the seed. The [example](crates/kir-search/examples/optimize.rs) calls the same [evaluation and search APIs](docs/native-kir.md#evaluation-and-search-from-rust) as the CLI. It requires no GPU access.

## LLM Kernel Development Loop (`fabimacptx` CLI + Skill)

`fabiMacPTX` includes a compact, zero-dependency JSON CLI (`crates/fabimacptx-cli`) and portable Agent Skill ([`skills/fabimacptx-kir/SKILL.md`](skills/fabimacptx-kir/SKILL.md)) tailored for LLM-assisted kernel authoring, verification, and optimization:

```sh
# 1. One-call inner loop: parse -> verify -> CPU interp (--g13) -> native G13 -O2 compile + occupancy/mix telemetry
cargo run --release -p fabimacptx-cli -- eval examples/kir/saxpy.kir \
  --case examples/kir/saxpy.case.json --g13 --O2
# -> {"ok":true,"kernel":"saxpy","opt":"O2","mode":"g13","int_us":...,"max_ulp":0,"mismatches":0,"hash":"568799396bc51b8a","si_b":102,"gprs":4,"reg_grp":2,"occ_pct":100,"simds":32,"occ_lim":"none","u_regs":9,"sh_b":0,"insts":15,"est_cyc":76,"stall_cyc":60,"mix":{"f32":1,"i32":6,"ld":2,"st":1,"tg":0,"wait":3,"bar":0,"cf":2},"fma_fused":0,"dce":1,"cmp_us":...}

# 2. Equivalence + codegen delta between baseline and mutated candidate kernel
cargo run --release -p fabimacptx-cli -- diff baseline.kir candidate.kir --case case.json --g13

# 3. Parallel batch evaluation (directory or NDJSON via stdin), dedup by G13 code hash, Pareto ranking
#    Add `--live --iters 16` (with `--features live-iogpu` on a test Mac) to benchmark top-K unique survivors in 1 IOGPU session
cargo run --release -p fabimacptx-cli -- batch variants.ndjson --case case.json --g13 --O2 --top 8

# 4. Inner-loop Multi-Island MAP-Elites GA + UCB1 bandit (zero LLM tokens, deterministic --seed)
cargo run --release -p fabimacptx-cli -- evolve examples/kir/saxpy.kir \
  --case examples/kir/saxpy.case.json --gens 10 --pop 16 --islands 3 --g13 --out-dir /tmp/elites

# 5. Persistent AlphaEvolve/ShinkaEvolve/ReEvo LLM archive (parent + inspirations + contrastive + insights)
cargo run --release -p fabimacptx-cli -- archive init /tmp/arch --seed examples/kir/saxpy.kir --case examples/kir/saxpy.case.json --islands 3
cargo run --release -p fabimacptx-cli -- archive sample /tmp/arch --inspirations 2
```

### Reusing compiled kernels

`batch`, `evolve` and `archive ingest` share a bounded in-memory compiler
cache across workers within each command. `batch` and `evolve` report
parse and compilation hits and misses under `cache`. Verification still
runs for each input. Separate CLI invocations start empty. In Rust, keep
a [compiler session](docs/native-kir.md#compiler-sessions) alive across calls.

On the M1 Ultra, [repeated compiler requests](benchmarks/cuda/compile-scaling.md#compiler-cache)
took 1.64 µs for cached KIR and 47.23 µs for Metal across nine cases.
These are API timings with identical source, excluding GPU execution.

### Case validation

Set `"buffer_guards": true` to reserve 256 canary bytes on each side of every buffer. Guarded cases change buffer offsets and arena size. The CLI checks the guards with the rest of the padding. Enable guards when a kernel compares an input pointer with null. Without a static prefix or guards, the first dynamic buffer can have arena offset zero and select the null branch.

A named `check.buf` declares the primary output. To check additional outputs, add a top-level field such as `"check_buffers": {"count": {"u32": [549, 0]}}`. Supply a complete expected array for each output. Additional outputs must match bit for bit, even when the primary check allows a ULP tolerance. The CLI checks all other buffers and alignment padding against their initial bytes. An interpreter-only run without a check supplies no independent correctness verdict.

For deterministic shared-memory initialization in a G13 evaluation, set `"zero_shared": true` in the case. The compiler emits a clearing loop and a threadgroup barrier for the static and dynamic allocation. This opt-in requires 4–32,768 bytes of word-aligned on-chip storage. The [H05 checks](benchmarks/cuda/README.md#h05-masked-reductions-and-shared-initialization) exercise it on small blocks.

For byte-level debugging, pass `--cpu-output-hex` to `eval` with a case. The optional `cpu_output_hex` field contains the interpreter’s complete dynamic buffer arena after execution, including inputs and alignment padding. Use `--device-output-hex` for the verified `sim_output_hex` arena or, with `--live`, `live_output_hex` from hardware.

With a case, `eval --hex` returns the shader in `si_hex` and the relocatable uniform layout and USC descriptor in `bindings`. Use `--require-si <binary>` and `--require-bindings '<json>'` to check the reviewed shader bytes and bindings before device setup. The benchmark separately pins the module, case and launch geometry.

Use `u32` for exact bits. The `max_ulp` tolerance applies only to finite `f32` comparisons. In float mode, signed zeros compare equal, any two NaNs compare equal and infinities must match signs. When the CLI has both an expectation and a reference, it checks both. The G13 simulator coordinates lanes within each threadgroup and runs threadgroups serially. It cannot establish cross-group progress.

---

## Quickstart

### 1. Offline Build, Lint, Compile & Simulate (Safe on Any OS / Any Mac)

Default builds compile **zero** IOKit symbols and are strictly offline (`Stage::S0`):

```sh
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

This runs PTX and AIR lowering tests, softfloat interpreter tests, G13 ISA golden-vector & round-trip tests, `-O2` optimizer checks, CDM stream checks, and offline pre-submit address/shader verification.

### 2. Gated Live Hardware Probe (Dedicated Test Mac Only)

> **WARNING:** Live execution talks directly to undocumented macOS `IOGPUFamily` / `AGXG13X` IOKit interfaces. A mismatched macOS build or buggy command stream can trigger a GPU reset (`recoveryCount` increment) or kernel panic. **Only run live probes on a dedicated test Mac.**

Live execution requires **four** explicit opt-ins:
1. Compile with `--features live-iogpu` (default builds refuse with `DisarmedBuild` and link zero IOKit symbols).
2. Set `FABIMACPTX_LIVE_GO=1`.
3. Set `FABIMACPTX_HOST_ALLOW=<exact sysctl -n hw.model>` to confirm the target machine.
4. The macOS build, loaded `IOGPUFamily` and `AGXG13X` kext UUIDs and compute model must match the [driver profile](crates/agx-iogpu/src/gate.rs). Only `MacBookPro18,3` and `Mac13,2` on build `26B131` qualify for compute.

**Use the [corrected compute-state layout](benchmarks/metal/g13-recovery.md) on both models.** Older binaries allocated only one page and triggered a GPU write fault on Mac13,2. The CLI, native sessions, benchmark and compute probes share the profile checks.

Batch timing starts after the caller validates the first dispatch. Each replay restores the original inputs, including in-place buffers, and must reproduce the verified arena and trailing guard words exactly. Host timing excludes reset and readback. A numerical rejection yields zero timed samples. Guard damage or a replay mismatch stops the batch.

```sh
# Build release probe (links ONLY IOKit + libSystem; verify with `otool -L`)
cargo build -p agx-iogpu --features live-iogpu --bin agx-iogpu-probe --release
otool -L target/release/agx-iogpu-probe

# Run Stage D2 (PTX saxpy + 256 B threadgroup shared-memory reverse + latency/bw benchmark)
FABIMACPTX_LIVE_GO=1 FABIMACPTX_HOST_ALLOW="$(sysctl -n hw.model)" \
  target/release/agx-iogpu-probe d2
```

Available probes include `s1` (read-only capabilities), `s2` (queue lifecycle), `s2b` (resource lifecycle), `s2b-hd` and `s2b-hd-legacy` (allocation-only HD layouts), `s3` (single write), `d1` (vector and cache checks) and `d2` (PTX, shared memory and timing).

---

## Current Scope & Roadmap

**OrbStack CUDA.** The [Linux-to-macOS runner](benchmarks/cuda/README.md#orbstack-cuda-on-apple-silicon) uses the sibling fabiGPU CUDA shim. On the M1 Ultra, all 13 full-module cases passed through the updated Metal backend and separately through G13 simulation. Native Direct IOGPU also passed [13/13](benchmarks/cuda/README.md#native-g13-via-the-orbstack-shim) in two rounds of 128 timed replays per case. NVIDIA results remain pending.

**CUDA Samples coverage.** On the [pinned CUDA Samples corpus](benchmarks/cuda/README.md), **634 of 634 entries (100%)** lower to verified KIR without opaque operations, emit both Tier-1 and G13 code and pass offline Direct IOGPU preflight. The simulator checks [744 cases across 634 entries (100%)](benchmarks/cuda/README.md#execution-gaps). [All 634 corpus entries](benchmarks/cuda/README.md#guarded-hardware-qualification) passed gated hardware tests on the M1 Ultra (100%). The last [nine Tensor Core GEMMs](benchmarks/cuda/README.md#h95-tensor-core-tiles) ran one complete output tile each. This measures entry coverage on fixed cases. Full grids, complete applications and NVIDIA equivalence remain separate checks. The [Black–Scholes case](benchmarks/cuda/README.md#h86-blackscholes) uses `--fp strict-exp2`. Both counts include ten return-only entries and 100 [partial-warp reductions](benchmarks/cuda/README.md#partial-warp-reductions) with explicit zero-fill for missing shuffle sources. Twelve cooperative reductions use a [checked warp rendezvous](benchmarks/cuda/README.md#h69-cooperative-reductions). See the [standalone G13 bindings](docs/kir-spec.md#61-standalone-g13-bindings) for emulation and launch limits.

**Working live on Apple M1 Pro (`G13`):**
- End-to-end `PTX → KIR → -O2 → G13 ISA` straight-line and early-exit predicated 32-bit compute kernels (`if_icmp` / `jmp_exec_none` / `pop_exec`), with explicit capability validation and offline Tier-1 differential simulation against the KIR CPU interpreter
- Hand-assembled threadgroup shared memory (`threadgroup_store` / `threadgroup_load` / `threadgroup_barrier`) across SIMD-groups (`256 B` reverse, `1024/1024` bit-exact)
- Multi-buffer compute dispatches, `invalidateICache` (`sel 0x110`), 4-slot `seg_shmem` ring, and `IOSharedDataQueue` ring wraparound

Build, verify and run SAXPY directly in Rust with `cargo run -p kir-runtime --example saxpy`. The [Native KIR API guide](docs/native-kir.md) covers typed construction, reusable execution, C and Python bindings, and experimental AMD and SPIR-V object emission.

The [KIR architecture proposal](docs/kir-architecture.md) separates portable kernel semantics from target-specific scheduling and includes an offline subgroup conformance test. See the [G13 execution plan](docs/execution-plan.md) for correctness, runtime compatibility and performance targets. The [project roadmap](docs/roadmap.md) covers Apple and AMD GPU milestones, planned SPIR-V support, and the criteria for stabilizing KIR.

---

## Clean-Room Attribution & Legal Notice

- Licensed under **`MIT OR Apache-2.0`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- Apple G13 ISA encodings, USC descriptor layouts, and CDM packet formats are clean-room Rust implementations corroborated against public MIT-licensed community documentation:
  - [Mesa Asahi](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/asahi) (`src/asahi/genxml/cmdbuf.xml`, `src/asahi/compiler/agx_pack.c`, MIT)
  - Dougall Johnson, [*Apple G13 GPU Architecture Reference*](https://dougallj.github.io/applegpu/docs.html) (`applegpu`, MIT)
- This is an independent experimental research project and is **not affiliated with, endorsed by, or supported by Apple Inc. or NVIDIA Corporation**. Apple, macOS, Metal, and Apple Silicon are trademarks of Apple Inc. NVIDIA, CUDA, and PTX are trademarks of NVIDIA Corporation.
