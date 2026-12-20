# Native NVIDIA SASS and PTX backend for KIR

**Status — proposed design (revised after design review `NV-R01`–`NV-R10`).** Build a clean-room, zero-dependency Rust NVIDIA backend for verified KIR supporting **two explicit, non-fallback compilation paths**:

1. **Native `KIR → SASS` (`crates/nv-isa` + `crates/nv-codegen`):** Compiles verified KIR directly to standalone NVIDIA `EM_CUDA = 190` `.cubin` executables without invoking `ptxas`, NVRTC, LLVM, or copying upstream compiler source code.
2. **Portable `KIR → PTX` (`NV07`):** Emits production-quality PTX from verified KIR for independent validation, the 634-entry CUDA Samples corpus, forward portability to newer SM generations, and apples-to-apples benchmarking against `ptxas`.

Because NVIDIA does not publish a machine-readable SASS ISA specification (unlike AMD's MIT ISA XML) and explicitly excludes hand-generated binaries from official binary-compatibility guarantees, native SASS uses a **strict, auditable dirty-room / clean-room specification boundary** paired with **early hardware validation (`NV04`)** on a minimal 10–12 instruction subset before scaling to general MIR, shared compiler analysis (`kir-analysis`), collectives, and Tensor Cores.

**Reading guide** · [Architecture and dual compilation paths](#architecture-and-dual-compilation-paths) · [Clean-room / dirty-room process](#clean-room--dirty-room-process) · [Dirty-room specification deliverables](#dirty-room-specification-deliverables) · [Components and shared analysis](#components-and-shared-analysis) · [Architecture, ABI, and qualification model](#architecture-abi-and-qualification-model) · [Instruction database and codec](#instruction-database-and-codec) · [Scoreboard, hazards, and memory semantics](#scoreboard-hazards-and-memory-semantics) · [Executable format and verification](#executable-format-and-verification) · [Decoded simulation and numerical policy](#decoded-simulation-and-numerical-policy) · [Four-layer oracle and benchmark strategy](#four-layer-oracle-and-benchmark-strategy) · [NV00–NV12 sequence and priorities](#implementation-sequence-and-priorities)

---

## Architecture and dual compilation paths

```text
   CUDA PTX          Apple AIR          Native KIR
       └─────────────────┼──────────────────┘
                         ▼
                   Verified KIR
                         │
              Shared compiler analysis
           ┌───────────────────────────┐
           │   crates/kir-analysis     │
           │  CFG, dominance, liveness │
           │  uniformity, alias, loops │
           │  memory access, tiles     │
           └─────────────┬─────────────┘
                         │
       ┌─────────────────┼─────────────────┐
       ▼                 ▼                 ▼
   Apple AGX         AMD CDNA          NVIDIA
       │                 │          ┌──────┴──────┐
   AGX binary          HSACO        ▼             ▼
       │                 │      KIR -> PTX    KIR -> SASS
     IOGPU           HIP / KFD      │             │
                                  ptxas      Native Rust
                                    │          .cubin
                                    └──────┬──────┘
                                           ▼
                                    CUDA Driver / QMD
```

Both NVIDIA compilation paths are **explicitly selected by the caller**. Native SASS never silently falls back to PTX on failure; silent fallback would mask coverage gaps and corrupt benchmark ratios.

### Why both paths are first-class (`NV-R10`)

- **`KIR → PTX`** validates KIR lowering independently on NVIDIA silicon, unlocks hardware cross-checks of the existing 634-entry CUDA Samples corpus, provides forward portability to SM generations without a native SASS encoder, gives an exact `ptxas` performance baseline, and directly satisfies roadmap milestone `T02` ([open-issues.md](open-issues.md#backend-and-release-milestones)).
- **`KIR → SASS`** delivers sub-millisecond in-process compilation (`zero ptxas`), full control over register allocation, scoreboard placement, and instruction scheduling for `kir-search`, decoded machine-code simulation, and direct `.cubin` execution through both stock Linux `libcuda.so` and direct macOS QMD dispatch (sibling `fabiGPU` AD104 driver).

### Target priority and scope

| Priority | Device / Family | Exact target | Physical warp | Role |
|---|---|---|---|---|
| **1 (Bring-up)** | Ada Lovelace (`AD104` / L4 / RTX 4090) | `sm_89` | 32 | Minimal bring-up (`NV04`), Linux CUDA qualification, and local AD104 QMD (`NV11`) |
| **2 (Second profile)** | Ampere (`GA100` / A100) | `sm_80` | 32 | Second-profile hardware qualification (`NV10`), including `DMMA.884` FP64 Tensor Core delta |
| **3 (Deferred)** | Pascal (`sm_61`), Turing (`sm_75`), Hopper (`sm_90a`), Blackwell (`sm_100`/`sm_120`) | Separate exact targets | 32 | Separate encoding/bundle/ABI specifications; never conflated with `sm_80`/`sm_89` |

### Explicit non-goals

- Do **not** port existing SASS encoders or scoreboard code from sibling `fabiGPU` (`sm89_encode.rs`, `nak_sass.rs`) into `fabiMacPTX`; those files carry unaudited Mesa NAK lineage and lack a bounded decoder, hazard verifier, and decoded simulator.
- Do **not** store or track **any** NVIDIA backend dirty-room collateral in `fabiMacPTX` git history (no dirty-room probe scripts, no vendor-generated `.cubin`/`.fatbin`/`.nvcc.ptx`, no `nvdisasm`/`cuobjdump`/`readelf` dumps, no raw latency-probe logs, and no upstream reference checkouts).
- Do **not** copy NVIDIA-attributed latency tables or CSVs from upstream compilers.
- Defer graphics `SPH` shaders, texture/surface descriptors, CUDA Dynamic Parallelism, and multi-GPU collectives.

---

## Clean-room / dirty-room process

Directory separation alone is insufficient for strong provenance assurance (`NV-R04`). This project enforces a **process wall**, **physical separation**, **immutable handoff manifests**, and a **CI audit gate**.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ DIRTY-ROOM CONTEXT (OUTSIDE THIS REPO — NEVER GIT TRACKED)              │
│                                                                         │
│  Collateral kept strictly outside fabiMacPTX (e.g., ../nv-dirty-room/): │
│   • Empirical micro-probe sources & harness scripts                     │
│   • ptxas-compiled .cubin / .fatbin / .nvcc.ptx outputs                 │
│   • nvdisasm / cuobjdump / readelf disassembly & ELF dumps              │
│   • Raw silicon latency microbenchmarks & scratch notes                 │
│   • Dirty-room differential oracle runner (nvdisasm / ptxas wrapper)    │
│   • Read-only upstream references (open-gpu-doc, Mesa NAK — never copied)│
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
          Versioned, independently reviewed, code-free handoff specs
          with SHA-256 hashes in refs/nvidia/manifest.json + factual
          pass/fail discrepancy reports ONLY:
            1. profiles.toml + launch-abi.md     (NvTarget/ABI/LaunchAbi)
            2. cubin-format.md                   (EM_CUDA ELF64 & EIATTR_*)
            3. sm89-minimal-isa.toml (+ md)      (admitted 128-bit forms)
            4. sm89-hazards.md                   (empirical scoreboard spec)
            5. sm89-semantics.md                 (lane/carry/FP/MMA math)
            6. nv-oracle-contract.md             (4-level validation rules)
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ CLEAN-ROOM CONTEXT (fabiMacPTX — Git tracked, MIT OR Apache-2.0)        │
│                                                                         │
│  Reads ONLY the reviewed specs under refs/nvidia/ + KIR spec.           │
│  Never reads Mesa NAK source, dirty-room scripts, or nvdisasm dumps.    │
│   • refs/nvidia/        — ONLY reviewed handoff specs + manifest.json   │
│   • tools/nv-isa-gen/   — deterministic table generator + spec linter   │
│   • crates/nv-isa/      — safe Rust encoder, bounded decoder, disasm    │
│   • crates/nv-codegen/  — MIR, regalloc, hazards, sim, .cubin, PTX      │
│   • crates/kir-analysis/— shared CFG/liveness/uniformity/alias/loops    │
│   • crates/kir-runtime/ — NvCompiler adapter & qualification matrix     │
│   • benchmarks/nvidia/  — guarded 3-way qualification & cloud runner    │
└─────────────────────────────────────────────────────────────────────────┘
```

### Enforceable provenance controls (`NV00`)

1. **Separate research and implementation contexts:** Dirty-room specification research and clean-room Rust implementation run in separate sessions/contexts. Only versioned, reviewed specifications in `refs/nvidia/` and factual discrepancy reports cross the boundary.
2. **Specification provenance manifest (`refs/nvidia/manifest.json`):** Every handoff specification carries a semantic version, immutable SHA-256 digest, author/reviewer sign-off record, and list of evidence IDs. Clean-room codegen tables bind to the manifest digest so silent spec drift is impossible.
3. **Explicit epistemic classification per fact:** Every admitted instruction form, ELF field, launch ABI offset, and hazard rule must carry an **evidence ID** and exactly one status tag:
   - **`observed`** — seen in `nvdisasm --binary` or `cuobjdump` inspection only.
   - **`inferred`** — deduced from bit-field patterns or cross-checked against public docs; **not yet executable on hardware**.
   - **`verified`** — confirmed by both independent decoding/loading and **live NVIDIA GPU execution**. Only `verified` entries may enter qualified hardware profiles.
4. **Classification rule (`IDEA` / `FACT` only):** Only ideas (compiler architecture, pass order, test methodology) and independently evidenced hardware facts restated in neutral declarative form enter `fabiMacPTX`. No upstream source code (`PORT`) is copied across the wall.
5. **Two-layer Git exclusion + CI scope boundary:**
   - **Physical separation (primary):** All NVIDIA backend dirty-room collateral lives outside the `fabiMacPTX` repository directory.
   - **`.gitignore` + CI audit gate (defense-in-depth):** [`.gitignore`](../.gitignore) blocks `dirty-room/`, `**/dirty-room/`, `{refs,benchmarks}/nvidia/{dirty,probes,vendor}/`, `tools/nv-isa-gen/dirty/`, `*.cubin`, `*.fatbin`, `*.sass`, `*.nvdisasm`, `*.cuobjdump`, `*.vendor.ptx`, and `*.nvcc.ptx`. Add an automated CI check in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) verifying `git ls-files` contains zero forbidden dirty-room paths or extensions and verifying `refs/nvidia/manifest.json` hashes match cleanly.
   - **Explicit CI scope distinction (`NV-R04`):** The existing `cuda-coverage` job in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) checks out `NVIDIA/cuda-samples` into gitignored `target/cuda-samples` and generates frontend test PTX into gitignored `target/cuda-corpus`. That job exercises the **PTX → KIR frontend** and is explicitly distinct from NVIDIA backend dirty-room research collateral; neither ever enters tracked Git history, and backend dirty-room artifacts must never be placed under `target/` inside the repo.
6. **Latency provenance:** Never copy NVIDIA-attributed latency CSVs or generated tables from Mesa NAK. Start with `Conservative` scheduling and calibrate `Verified`/`Optimized` schedules strictly from our own hardware microbenchmarks.
7. **Attribution:** Record `NVIDIA/open-gpu-doc` (MIT) and Mesa NAK (MIT) in `NOTICE` wherever public reference facts informed the dirty-room specifications.

---

## Dirty-room specification deliverables

`NV01` produces a minimal, hardware-targeted first revision of six code-free specifications focused on the **10–12 core bring-up instructions** first, then extends them incrementally across `NV05`–`NV10`:

1. **Target, ABI & Complete Launch ABI Spec (`profiles.toml` + `launch-abi.md`, `NV-R03`):**
   Documents every launch-time invariant supplied by the driver so that **both** `libcuda.so` and the local QMD launcher (`fabiGPU`) implement an identical `NvLaunchAbi` contract:
   - Global memory descriptor and address-space requirements.
   - Complete inventory of driver-populated `c[0]` constant-bank fields (not just user parameter base `0x160`, including grid/block dimensions `ntid`/`nctaid`, driver prefix words, and parameter alignment/packing).
   - Initial GPR, uniform GPR, and predicate state at kernel entry.
   - 64-bit device address validity, canonical bounds, and alignment requirements.
   - Static and dynamic shared-memory configuration and bounds.
   - Local memory / scratch allocation (`EIATTR_FRAME_SIZE`, stack pointer setup, and explicit rejection when scratch is unconfigured).
   - Grid and block dimension encoding and maximum limits.
   - Required resource metadata (register count, barrier count, max/required thread count).
   - Entry-point alignment (`128 B`) and executable code-padding conventions (`NOP` vs. zero-fill).
2. **`.cubin` Container & Relocation Spec (`cubin-format.md`):**
   Exact ELF64 `EM_CUDA = 190` header rules per `NvCubinAbi` (ELF ABI rev 7 vs. 8, `OSABI`, `e_flags`), program headers and loadable segments (where required), section table layout (`.text.<entry>`, `.nv.constant0.<entry>`, `.nv.info`, `.nv.info.<entry>`, `.nv.shared.<entry>`, `.symtab`, `.strtab`, `.shstrtab`), symbol-table ordering, required vs. optional `EIATTR_*` TLV records, and relocation formulas for `R_CUDA_*`.
3. **Admitted 128-bit Instruction Spec (`sm89-minimal-isa.toml` → `sm80-sm89-isa.toml`):**
   - **Initial bring-up subset (`NV01`–`NV04`, 10–12 forms):** `NOP`, `EXIT`, `S2R`, `MOV` (reg/imm/`c[0]`), `ULDC`, `IADD3` (including `.X` carry), `IMAD`, `IMAD.WIDE`, `ISETP`, `LDG`, `STG`, and `BRA` (if needed).
   - **Expanded subset (`NV06`–`NV09`, ~45–60 forms):** `LEA`, `LOP3`, `SHF`, `SEL`, `IMNMX`, `FADD`/`FMUL`/`FFMA`/`FSETP`/`FRND`/`FMNMX`/`MUFU`, `DADD`/`DMUL`/`DFMA`/`DSETP`, `HADD2`/`HMUL2`/`HFMA2`, `I2F`/`F2I`/`F2F`/`PRMT`, `LDC`, `LDS`/`STS`, `ATOMG`, `MEMBAR`, `BAR.SYNC`, `WARPSYNC`, `VOTE`, `SHFL.SYNC`, `BSSY`/`BSYNC`, `LDGSTS`, `HMMA.16816`, `HMMA.1688`, and (`sm_80`) `DMMA.884`.
   - Every form records fixed bits, masks, field bit-slices across `(lo, hi)`, operand alignment/legality rules, `sm_80` vs. `sm_89` deltas, evidence ID, and epistemic tag (`observed` / `inferred` / `verified`).
4. **Empirical Scoreboard & Hazard Spec (`sm89-hazards.md`, `NV-R02`):**
   Explicitly separates **verified hardware facts** from **open empirical questions** to be resolved in `NV01`/`NV04`/`NV05`:
   - Exact bit map of the scheduling control region, explicitly classifying the **21 documented bits** (`4` stall + `1` yield + `3` write barrier + `3` read barrier + `6` wait mask + `4` reuse) **and** empirically investigating and classifying the **remaining 2 bits** of the 23-bit control region before finalizing `nv-isa`.
   - Empirical tests for: zero-stall encoding legality, fixed vs. variable latency per admitted form, per-operand read-barrier requirements, barrier allocation and reuse rules, barrier retirement semantics, pipeline forwarding, predicate and uniform-register dependencies, and control-flow interaction with outstanding barriers.
5. **Behavioral & Numerical Semantics Spec (`sm89-semantics.md`, `NV-R09`):**
   Exact lane-level execution semantics for decoded simulation (`sim.rs`), 64-bit `IADD3.X` carry propagation, `SHFL.SYNC` mask/clamp behavior, `BSSY`/`BSYNC` convergence, `HMMA`/`DMMA` fragment layouts, and operation-specific floating-point contracts shared across all three backends.
6. **Four-Level Validation Oracle Spec (`nv-oracle-contract.md`, `NV-R01`):**
   Exact black-box protocol defining what each of the four oracles establishes (`nvdisasm --binary`, `ptxas`, CUDA Driver API, physical GPU execution) and how factual discrepancy reports return across the wall.

---

## Components and shared analysis

To avoid building a second specialized-only compiler alongside AMD (`NV-R06`), general KIR analyses are extracted into a shared, vendor-neutral **`crates/kir-analysis`** crate consumed by Apple AGX, AMD P4 general lowering, and NVIDIA MIR alike:

| Location | Owns | Dependency boundary |
|---|---|---|
| `refs/nvidia/` | Versioned, reviewed clean-room handoff specs + `manifest.json` SHA-256 registry | Code-free declarative data/docs only; zero dirty-room collateral |
| `crates/kir-analysis/` | Shared vendor-neutral KIR analyses: CFG & dominance, liveness, uniformity, alias analysis, memory-access range analysis, loop analysis, and cooperative tile descriptors | `#![forbid(unsafe_code)]`, depends only on `kir` |
| `tools/nv-isa-gen/` | Python stdlib spec validator, manifest hash checker, and deterministic Rust table generator | Development tool outside Cargo builds |
| `crates/nv-isa/` | `NvTarget`, `NvCubinAbi`, typed `NvInst` + scheduling control word, legality checks, 128-bit encoder, bounded decoder, disassembler, vector exporter (`examples/emit_vectors.rs`) | `#![forbid(unsafe_code)]`, zero external deps, no KIR/runtime dependency |
| `crates/nv-codegen/` | Capability admission, memory legalization, NVIDIA MIR, register allocation, scoreboard/hazard verifier, `.cubin` writer & independent verifier, decoded 32-lane simulator, and `KIR → PTX` emitter | `#![forbid(unsafe_code)]`, depends only on `kir`, `kir-analysis`, and `nv-isa` |
| `crates/kir-runtime/` | `NvCompiler` adapter (`Backend` impl, explicit SASS vs. PTX selection), `NvLaunchAbi`, and explicit qualification matrix | Offline by default (`hardware: false`); zero CUDA FFI in default workspace builds |
| `benchmarks/nvidia/` | Guarded Linux `libcuda.so` qualification runner, `ptxas` + CUDA C++ reference controls, `cuFuncGetAttribute`/`cuFuncGetParamInfo` cross-checks, offline mock-CUDA tests, and non-destructive cloud deployment | External CUDA tools permitted only in explicit qualification scripts |

---

## Architecture, ABI, and qualification model

Instead of conflating hardware target, executable ELF revision, and runtime driver version into a single monolithic enum (`NV-R05`), model five distinct concepts explicitly:

| Type | Responsibility | Examples |
|---|---|---|
| `NvTarget` | Hardware ISA architecture and suffix identity (never silently stripped) | `sm_89`, `sm_80`, `sm_90a` |
| `NvCubinAbi` | Executable `.cubin` ELF format (`OSABI`, `ABI_VERSION` 7 vs. 8, `e_flags`, `c[0]` prefix size) | `CubinAbiV7` (`0x33/7`), `CubinAbiV8` (`0x41/8`) |
| `NvDriverCompatibility` | Driver API compatibility window checked against `cuDriverGetVersion()` | Note: `cuDriverGetVersion()` reports the maximum CUDA version supported by the installed driver, *not* which toolkit produced an executable |
| `NvDeviceCapabilities` | Physical GPU properties discovered at runtime (compute capability, warp size, max threads, shared memory, SM count) | `sm_89`, warp 32, 1024 threads/CTA |
| `NvQualification` | Experimentally verified matrix of `(NvTarget, NvCubinAbi, driver version range, dispatch path)` tuples | Fail closed on any unqualified tuple without duplicating instruction encoders |

Because NVIDIA explicitly excludes manually generated binaries from its binary-compatibility guarantees, only experimentally qualified combinations in `NvQualification` are admitted for live execution.

---

## Instruction database and codec

`tools/nv-isa-gen/` reads the manifest-checked `refs/nvidia/*.toml` files and generates deterministic, sorted Rust tables into `crates/nv-isa/src/generated/`:

1. **Single source of truth for encode + decode:** Fixed bits, masks, field bit-slices, operand classes, target applicability (`sm_80`, `sm_89`), and evidence IDs drive both `encode_inst` and `decode_inst`.
2. **Strict typed operand legality:** Reject register overflow (`>= 255` where `RZ` is illegal), unaligned 64-bit/128-bit register pairs/quads, multiple constant-bank sources, invalid scheduling control fields, out-of-range `c[0]` offsets, and unaligned branch displacements before encoding. Never silently mask overflow.
3. **Bounded decoding:** `decode_program` consumes exact 16-byte little-endian slices, rejects truncated trailing bytes, rejects unrecognized opcodes or non-canonical reserved bits, and never skips unknown instructions during verification.

---

## Scoreboard, hazards, and memory semantics

### Separation of execution dependencies and memory semantics (`NV-R08`)

Register-dependency retirement does **not** establish memory visibility across threads. `nv-codegen` keeps all six mechanisms architecturally distinct:

| Mechanism | Responsibility | Enforced by |
|---|---|---|
| **Instruction stalls** | Fixed-latency pipeline dependency timing | Scoreboard scheduler & `hazards.rs` |
| **Scoreboard barriers (`B0..B5`)** | Outstanding variable-latency instruction dependencies (`wr_bar`, `rd_bar`, `wait_mask`) | Scoreboard scheduler & `hazards.rs` |
| **`MEMBAR`** | Cross-thread / cross-CTA / system memory ordering & visibility | Explicit memory legalization pass |
| **`BAR.SYNC`** | CTA-wide thread synchronization | Explicit memory/sync legalization pass |
| **`WARPSYNC`** | Participating-lane warp synchronization | Explicit collective legalization pass |
| **`BSSY` / `BSYNC`** | Divergent control-flow reconvergence management | Structured CFG lowering & verifier |

An explicit **memory legalization pass** translates KIR memory orderings, scopes, and address spaces into supported NVIDIA operations and **rejects** any combination without an established, verified lowering.

### Three scheduling policies (`NV-R02`)

Every policy produces decoded instructions verified by the same decode-independent `hazards.rs` checker:

| Policy | Purpose | When used |
|---|---|---|
| **`Conservative`** | Maximum verified separation and minimal concurrent outstanding operations (barrier-wait before reuse, conservative stalls) | Default for `NV04`–`NV08` bring-up and baseline correctness |
| **`Verified`** | Dependency-aware scheduling using empirically confirmed timing and barrier retirement rules from `NV05` | General `O1`/`O2` lowering once timing rules are proven on hardware |
| **`Optimized`** | Hardware-calibrated instruction scheduling, register reuse flags, software pipelining, and latency hiding | `O3` / `NV09` performance tuning after correctness is established |

Every hazard rule requires a **decode-independent negative test** that mutates a valid `.cubin` (deleting a `wait_mask` bit, `wr_bar`, `rd_bar`, or reducing a stall below the verified minimum) and asserts rejection by both `verify_hazards` and `verify_cubin_against_contract`.

---

## Executable format and verification

`crates/nv-codegen/src/cubin.rs` implements both standalone `.cubin` emission and an independent contract verifier (`verify_cubin_against_contract`) that shares no layout shortcuts with the writer (`NV-R07`):

### Mandatory verifier invariants

1. **ELF header & profile identity:** Validate `EM_CUDA = 190`, `EI_OSABI`, `EI_ABIVERSION`, `e_version`, and `e_flags` against `NvTarget` + `NvCubinAbi`.
2. **Program headers & loadable segments:** Validate program headers (when present) and prove file-offset / virtual-address consistency with section mappings.
3. **Checked bounds & overflow protection:** Use checked arithmetic on every section, note, attribute, and symbol offset/size calculation; reject overlapping file ranges.
4. **Executable entry-point resolution:** Resolve the kernel symbol in `.symtab`, check symbol ordering (`STB_LOCAL` before `STB_GLOBAL`) and visibility, and prove the entry maps inside `.text.<entry>` at required alignment (`128 B`).
5. **Metadata integrity:** Reject duplicate or contradictory `EIATTR_*` records; distinguish required attributes (`PARAM_CBANK`, `CBANK_PARAM_SIZE`, `KPARAM_INFO`, `REGCOUNT`) from optional attributes; cross-check `EIATTR_KPARAM_INFO` ordinals, offsets, and sizes against `NvLaunchAbi` and `LaunchContract`.
6. **Resource consistency:** Verify declared register counts (`EIATTR_REGCOUNT` and section `sh_info`), barrier counts, and static shared memory match or bound the decoded instructions.
7. **Decoded instruction & control-flow verification:** Decode every 16-byte word in `.text.<entry>`, verify reachable instruction boundaries, validate all branch targets and termination (`EXIT` with drained barriers), distinguish trailing padding from executable instructions, and run `verify_hazards` directly on the decoded stream.

### Live driver cross-checks (`NV-R07`)

Inside `benchmarks/nvidia/`, before launching any kernel on Linux `libcuda.so`, query **`cuFuncGetAttribute`** (registers, shared/local bytes, max threads) and **`cuFuncGetParamInfo`** (where supported by the driver) on the loaded `CUfunction` and assert exact agreement with `LaunchContract` and `NvLaunchAbi`.

---

## Decoded simulation and numerical policy

### Decoded 32-lane SASS simulator (`sim.rs`)

Executes **only the decoded 128-bit instructions extracted via `verify_cubin_against_contract`** (never intermediate MIR or hardcoded ELF offsets):
- Models 32-lane warps, GPRs, UGPRs, predicates, `c[0]` populated strictly from `NvLaunchAbi`, shared memory (`LDS`/`STS` with bounds and uninitialized-read checks), `SHFL.SYNC`, `BAR.SYNC`, and 256-byte `0xa5` pre/post memory guards plus `0x5a` output poison.
- Tracks **asynchronous barrier readiness dynamically**: destinations of variable-latency ops remain poisoned until a matching `wait_mask` retires their `wr_bar`, catching missing waits dynamically as well as statically.
- Exercises explicit **64-bit effective-address low-word carry** cases (`IADD3.X` / `IMAD.WIDE`) in both simulation and hardware bring-up.

### Shared cross-vendor numerical policy (`NV-R09`)

Shared across Apple AGX, AMD CDNA, and NVIDIA SASS/PTX so cross-vendor conformance uses one explicit contract:

| Operation class | Validation policy |
|---|---|
| Integer arithmetic | Bit-exact |
| Strict FP32 / FP64 | Bit-exact where specified |
| Contracted FMA | Compare against contracted reference (only when contraction is explicitly permitted) |
| Approximate transcendentals (`MUFU`) | Operation-specific ULP error limits |
| Matrix / Tensor Core (`HMMA` / `DMMA` / `MFMA`) | Format-aware accumulation tolerance; begin with the existing **exactly representable AMD matrix fixtures** as the first shared cross-vendor test set |
| NaN, infinity, signed zero, subnormals | Explicit classification, canonicalization, and propagation tests |

---

## Four-layer oracle and benchmark strategy

### Four distinct validation oracles (`NV-R01`)

`ptxas` is an optimizing PTX compiler, not a general SASS assembler, and an accepted disassembly alone cannot prove executable legality. Validation therefore separates four independent evidence levels (all checked against the independent host CPU oracle and `crates/kir` softfloat interpreter):

| Level | Oracle | What it establishes |
|---|---|---|
| **1. Decoding** | `nvdisasm --binary` (dirty-room only) | Raw 128-bit instruction recognition, operand interpretation, and control-word fields |
| **2. Compiler control** | `ptxas` + `cuobjdump` (dirty-room / harness only) | Equivalent compiler-generated instruction sequences, ELF structure, and ABI conventions |
| **3. Loader ABI** | CUDA Driver API (`cuModuleLoadData`, `cuFuncGetAttribute`, `cuFuncGetParamInfo`) | Executable loading, metadata parsing, and launch-contract compatibility |
| **4. Execution ground truth** | Physical GPU execution (`sm_89`, `sm_80`) | Actual instruction semantics, memory visibility, and scoreboard/scheduling correctness |

### Six-way benchmarking matrix and targets

Resident kernel execution, compilation, and loading are measured **separately** (cold compile, warm compile, cached artifact retrieval, module load, dispatch latency, resident kernel via CUDA events, and end-to-end application time), reusing all AMD08 guard/poison/untouched-post-timing/fail-closed-cleanup/non-destructive-remote invariants:

| Path | What it measures |
|---|---|
| `Original PTX → ptxas` | NVIDIA compiler baseline |
| `PTX → KIR → PTX → ptxas` | KIR frontend/round-trip transformation overhead and optimization quality |
| `PTX → KIR → SASS` | Complete clean-room PTX-to-SASS compiler |
| `Native KIR → SASS` | Clean-room native backend without frontend overhead |
| `CUDA C++ → nvcc` | Conventional CUDA application development path |
| `cuBLAS` | Optimized vendor library performance ceiling |

**Initial engineering targets (unmeasured — targets only, not claims):**
- Simple kernel cold compilation: `< 1 ms` (`≥ 10×` faster than `ptxas`); cached retrieval: `< 50 µs`.
- Memory-bound kernel throughput: `≥ 95%` of NVIDIA-generated code.
- General arithmetic throughput: `≥ 90%` of NVIDIA-generated code.
- Optimized matrix multiplication: `≥ 80%` of `cuBLAS` initially.

---

## Implementation sequence and priorities

### Restructured `NV00`–`NV12` milestones (early hardware confirmation at `NV04`)

Hardware validation moves up to **`NV04`** on a minimal 10–12 instruction subset (`EXIT` + guarded 32-bit `copy` with real 64-bit addresses) so any ABI or scheduling error is caught before investing in general MIR or wide ISA coverage:

| Phase | Deliverable | Hardware? | Exit gate |
|---|---|---|---|
| **NV00** | Clean-room/dirty-room process, `refs/nvidia/manifest.json` schema, and CI hygiene audit in `.github/workflows/ci.yml` | No | CI blocks all dirty-room paths/extensions and validates spec hashes while preserving existing frontend `target/cuda-*` CI jobs |
| **NV01** | Minimal `sm_89` `NvLaunchAbi`, `cubin-format.md`, and 10–12 instruction ISA/hazard specs (`NOP`, `EXIT`, `S2R`, `MOV`, `ULDC`, `IADD3`, `IMAD`, `IMAD.WIDE`, `ISETP`, `LDG`, `STG`, `BRA`) including 21+2 control-bit audit | No | Reviewed specs with evidence IDs, epistemic tags (`observed`/`inferred`), and manifest hashes |
| **NV02** | `tools/nv-isa-gen/` declarative generator + minimal `crates/nv-isa` codec (encode, bounded decode, disasm, legality checks) | No | Byte-identical regeneration, 100% round-trip + negative rejections, dirty-room `nvdisasm --binary` oracle passes |
| **NV03** | Minimal `.cubin` writer & hardened `verify_cubin_against_contract` (`NV-R07`) | No | Passes negative ELF/metadata/overflow mutation suite and dirty-room `cuobjdump` comparison |
| **NV04** | **`EXIT` and guarded 32-bit `copy` (with 64-bit addresses + carry) on Linux `libcuda.so`** via conservative scheduling + `cuFuncGetAttribute`/`cuFuncGetParamInfo` checks | **Yes** | First live hardware confirmation (`CORRECTNESS_ONLY_PASS` across native SASS, `ptxas`, and CUDA C++); upgrades initial spec entries to `verified` |
| **NV05** | Empirical scoreboard/latency validation, `hazards.rs` (`Conservative`/`Verified` policies + negative mutation suite), and decoded 32-lane `sim.rs` | Partial | Decoded sim matches KIR interpreter and hardware; removing any required barrier or stall fails verification |
| **NV06** | Shared `crates/kir-analysis` + general NVIDIA MIR, register allocator, memory legalization (`NV-R08`), and pointwise lowering | No | Shared analysis reused by AMD P4 and NVIDIA; differential sim passes pointwise suite |
| **NV07** | Production-quality **`KIR → PTX` emitter** + differential corpus infrastructure (`T02`) | No | `PTX → KIR → PTX` and `Native KIR → PTX` pass offline verification and `ptxas` compilation on shared corpus |
| **NV08** | Warp collectives (`SHFL.SYNC`, `VOTE`, `WARPSYNC`), shared memory (`LDS`/`STS`, `BAR.SYNC`), and reductions | Partial | Guarded 3-way `QUALIFIED_PASS` on `sm_89` across bring-up patterns and scale sweep |
| **NV09** | Tensor Cores (`HMMA.16816`, `HMMA.1688`), `Optimized` scheduling policy, software pipelining, and 6-way benchmark campaign | **Yes** | Shared cross-vendor matrix fixtures pass (`NV-R09`); 6-way benchmark report archived against exact Git revision |
| **NV10** | Second-profile implementation and qualification on `sm_80` (Ampere A100, including `DMMA.884`) | Partial | Separate `NvQualification` entry verified on `sm_80` without duplicating encoder logic |
| **NV11** | Local macOS AD104 direct QMD qualification (`fabiGPU` dispatch satisfying `NvLaunchAbi`) | **Yes** | Identical verified `NvArtifact` `.cubin` objects pass guarded execution on both `libcuda.so` and local AD104 QMD |
| **NV12** | CUDA Samples corpus expansion and 3-vendor (`Apple AGX` + `AMD CDNA` + `NVIDIA`) conformance matrix (`T05`) | Partial | Shared conformance report across all three vendors informing `kir 1` stabilization |

### Cross-backend workstream priority

AMD P4 general compiler work and NVIDIA specification research reinforce each other around `crates/kir-analysis`:

| Workstream | Priority |
|---|---|
| AMD general-purpose compiler infrastructure (`P4`) | **P0** |
| Shared `crates/kir-analysis` compiler analyses | **P0** |
| NVIDIA clean-room specifications & provenance gate (`NV00`–`NV01`) | **P0** |
| NVIDIA minimal executable bring-up (`NV02`–`NV04`) | **P1** |
| Production `KIR → PTX` emitter (`NV07`) | **P1** |
| NVIDIA general-purpose lowering (`NV05`–`NV06`, `NV08`) | **P2** |
| NVIDIA Tensor Core optimization & `sm_80`/AD104 QMD (`NV09`–`NV11`) | **P2** |
| AMD RDNA4 (`AMD10`) expansion | **P2** |
