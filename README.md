<p align="center">
  <img src="assets/kir-logo.jpg" alt="KIR Open Source Logo" width="200" />
</p>

# fabiMacPTX

**Compile NVIDIA PTX directly to native Apple Silicon (G13) machine code and execute it on macOS with zero `Metal.framework`.**

> **Major milestone · 13 December 2026**
>
> [All 634 entries in the pinned CUDA Samples corpus compile to G13](docs/roadmap.md#full-compiler-coverage-of-the-pinned-cuda-samples-corpus) and pass offline Direct IOGPU preflight. At this milestone, 204 entries had passed differential simulation and five had passed hardware tests.

`fabiMacPTX` is a clean-room, zero-dependency Rust stack (`MIT OR Apache-2.0`) that lowers NVIDIA PTX into a typed SSA kernel IR (`kir`), optimizes and encodes native Apple G13 GPU machine code (`agx-codegen`) with Tier-1 hazard verification and offline differential simulation, checks resource ownership, descriptors, CDM stream structure, and shader termination before submission (`agx-iogpu`), and dispatches compute streams directly through macOS `IOKit` — without linking `Metal.framework` or invoking Apple's XPC shader compiler.

---

## Architecture

```text
  NVIDIA PTX (.entry)
         │
         ▼
  ┌──────────────┐
  │ crates/kir   │  PTX parser -> typed SSA KIR -> verifier -> IEEE-754 softfloat interpreter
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

## Native Metal comparison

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
| [`crates/kir`](crates/kir) | NVIDIA PTX parser/lowerer, typed SSA IR ([KIR v1 Preliminary Spec](docs/kir-spec.md)), verifier, deterministic softfloat CPU interpreter | Any (macOS, Linux, Windows) |
| [`crates/kir-runtime`](crates/kir-runtime) | [Native KIR](docs/native-kir.md) execution, typed buffers, compilation cache, optional Clang object emission | Offline CPU and G13 simulation, gated live G13 on macOS |
| [`crates/kir-eval`](crates/kir-eval) | Case loading, CPU reference execution, G13 compiler metrics and differential checks | Offline |
| [`crates/kir-search`](crates/kir-search) | Batch ranking, MAP-Elites evolution, mutation and persistent archives | Offline, accepts caller-supplied measurements |
| [`crates/kir-ffi`](crates/kir-ffi) | Experimental C and Python bindings for pointwise float kernels | Offline |
| [`crates/agx-codegen`](crates/agx-codegen) | Apple G13 ISA encoder/decoder, `-O2` optimizer, 23-byte USC descriptor builder, static hazard verifier, functional G13 simulator | Any |
| [`crates/agx-iogpu`](crates/agx-iogpu) | `IOGPUFamily`/`AGXG13X` compute wire structs, CDM stream builder/verifier, pre-submit address/shader verifier, opt-in live IOKit probe | Offline on any OS; live IOKit on macOS Apple Silicon |
| [`crates/fabimacptx-cli`](crates/fabimacptx-cli) | Machine-ergonomic, token-frugal 1-line JSON CLI (`fabimacptx`) + portable [LLM Agent Skill](skills/fabimacptx-kir/SKILL.md) for KIR/PTX kernel synthesis & optimization | Any (live `live-bench` gated on macOS) |

---

## Evaluate and optimize from Rust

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

### Case validation

A named `check.buf` declares the only writable buffer. Its expected array must cover the entire buffer. The CLI checks all other buffers and alignment padding byte for byte against their initial contents. For multiple writable buffers, omit `check` and use a reference kernel with `diff` or a seed with `evolve` or `archive`. An interpreter-only run without a check supplies no independent correctness verdict.

Use `u32` for exact bits. The `max_ulp` tolerance applies only to finite `f32` comparisons. In float mode, signed zeros compare equal, any two NaNs compare equal and infinities must match signs. When the CLI has both an expectation and a reference, it checks both. The serial G13 simulator rejects threadgroup and memory barriers before execution.

---

## Quickstart

### 1. Offline Build, Lint, Compile & Simulate (Safe on Any OS / Any Mac)

Default builds compile **zero** IOKit symbols and are strictly offline (`Stage::S0`):

```sh
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

This runs all PTX→KIR lowering tests, softfloat interpreter tests, G13 ISA golden-vector & round-trip tests, `-O2` optimizer checks, CDM stream checks, and offline pre-submit address/shader verification.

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

**Offline compiler coverage.** On the [pinned CUDA Samples corpus](benchmarks/cuda/README.md), **634 of 634 entries (100%)** lower to verified KIR without opaque operations, emit both Tier-1 and G13 code and pass offline Direct IOGPU preflight. The simulator checks [347 cases across 317 entries (50%)](benchmarks/cuda/README.md#execution-gaps). Five corpus entries passed gated hardware tests on the M1 Ultra (0.79%). See the [standalone G13 bindings](docs/kir-spec.md#61-standalone-g13-bindings) for emulation and launch limits.

**Working live on Apple M1 Pro (`G13`):**
- End-to-end `PTX → KIR → -O2 → G13 ISA` straight-line and early-exit predicated 32-bit compute kernels (`if_icmp` / `jmp_exec_none` / `pop_exec`), with explicit capability validation and offline Tier-1 differential simulation against the KIR CPU interpreter
- Hand-assembled threadgroup shared memory (`threadgroup_store` / `threadgroup_load` / `threadgroup_barrier`) across SIMD-groups (`256 B` reverse, `1024/1024` bit-exact)
- Multi-buffer compute dispatches, `invalidateICache` (`sel 0x110`), 4-slot `seg_shmem` ring, and `IOSharedDataQueue` ring wraparound

Build, verify and run SAXPY directly in Rust with `cargo run -p kir-runtime --example saxpy`. The [Native KIR API guide](docs/native-kir.md) covers typed construction, reusable execution, C and Python bindings, and experimental AMD and SPIR-V object emission.

See the [G13 execution plan](docs/execution-plan.md) for correctness, runtime compatibility and performance targets. The [project roadmap](docs/roadmap.md) covers Apple GPU milestones, planned AMD and SPIR-V backends, and the criteria for stabilizing KIR.

---

## Clean-Room Attribution & Legal Notice

- Licensed under **`MIT OR Apache-2.0`** ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).
- Apple G13 ISA encodings, USC descriptor layouts, and CDM packet formats are clean-room Rust implementations corroborated against public MIT-licensed community documentation:
  - [Mesa Asahi](https://gitlab.freedesktop.org/mesa/mesa/-/tree/main/src/asahi) (`src/asahi/genxml/cmdbuf.xml`, `src/asahi/compiler/agx_pack.c`, MIT)
  - Dougall Johnson, [*Apple G13 GPU Architecture Reference*](https://dougallj.github.io/applegpu/docs.html) (`applegpu`, MIT)
- This is an independent experimental research project and is **not affiliated with, endorsed by, or supported by Apple Inc. or NVIDIA Corporation**. Apple, macOS, Metal, and Apple Silicon are trademarks of Apple Inc. NVIDIA, CUDA, and PTX are trademarks of NVIDIA Corporation.
