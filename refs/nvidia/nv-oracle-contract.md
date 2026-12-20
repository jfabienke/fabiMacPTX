# NV01 Four-Level Validation Oracle and Codex Clean-Room Handoff Contract

- **Spec version:** `0.1.0-nv01`
- **Purpose:** Defines the black-box 4-level validation protocol (`NV-R01`) and the clean-room vector exporter contract so Codex (`NV02`–`NV06`) can implement `tools/nv-isa-gen`, `crates/nv-isa`, and `crates/nv-codegen` cleanly while external dirty-room verification remains strictly outside the repository.

---

## 1. Four Independent Validation Oracles (`NV-R01`)

Because `ptxas` is an optimizing compiler rather than a general SASS assembler, and accepted disassembly alone cannot prove execution legality, verification is split into four independent levels (all semantically checked against the independent host CPU oracle and `crates/kir` interpreter):

| Level | Oracle | Location | What It Proves |
|---|---|---|---|
| **1. Decoding** | `nvdisasm --binary=SM89` and `--binary=SM80` | External dirty-room harness only | Raw 128-bit instruction recognition, operand interpretation, control-word `opex` legality, and barrier-class legality (`Class 1..4`) |
| **2. Compiler & ELF Control** | `ptxas` + `cuobjdump --dump-elf --dump-sass` + `readelf` | External dirty-room / benchmark harness only | Equivalent compiler-generated instruction sequences, ELF ABI v8/v7 structure, section/symbol ordering, and `EIATTR_*` conventions |
| **3. Loader ABI** | Stock CUDA Driver API (`cuModuleLoadData`, `cuModuleGetFunction`, `cuFuncGetAttribute`, `cuFuncGetParamInfo`) | Live qualification runner (`NV04`+) | Real driver acceptance of standalone `.cubin` images and agreement on register count, shared/local memory, max threads, and parameter offsets/sizes |
| **4. Physical Silicon** | Guarded 3-way GPU execution (Native SASS `.cubin` vs. `ptxas` control vs. CUDA C++ reference) | Real `sm_89` / `sm_80` GPU (`NV04`, `NV08`–`NV11`) | Actual instruction semantics, 64-bit address carries, memory visibility, scoreboard/barrier safety, intact 256-byte `0xa5` guards, `0x5a` poison overwrite, input immutability, untouched post-timing checks, and fail-closed cleanup |

---

## 2. Clean-Room Vector Exporter Contract (`crates/nv-isa/examples/emit_vectors.rs`)

When Codex implements `crates/nv-isa` (`NV02`), it MUST provide a standalone clean-room example `cargo run -p nv-isa --example emit_vectors` that prints a single JSON object to `stdout` (zero external dependencies, zero GPU/CUDA calls) containing:

```json
{
  "schema_version": 1,
  "spec_version": "0.1.0-nv01",
  "manifest_sha256": "<sha256 of refs/nvidia/manifest.json>",
  "targets": ["sm_89", "sm_80"],
  "positive": [
    {
      "id": "mov_cbuf_x",
      "form": "mov_cbuf",
      "targets": ["sm_89", "sm_80"],
      "lo": "0x0000580000037a02",
      "hi": "0x000fe20000000f00",
      "disasm": "MOV R3, c[0x0][0x160]"
    }
  ],
  "negative": [
    {
      "id": "stg_wr_bar_illegal",
      "reason": "Class 2 STG requires wr_bar == 7",
      "rejected_by_encoder": true,
      "rejected_by_decoder": true
    }
  ]
}
```

**How the external dirty-room oracle validates `NV02`/`NV03` across the wall:**
1. Runs `cargo run --offline -p nv-isa --example emit_vectors > /tmp/nv-dirty-room/vectors.json` (outside the repo).
2. Feeds every `positive` 16-byte little-endian `(lo, hi)` word to `nvdisasm --binary=SM89` and `nvdisasm --binary=SM80` and verifies zero errors and exact canonical mnemonic/operand agreement.
3. For `NV03`, runs a clean-room `.cubin` dumper example (`crates/nv-codegen/examples/dump_cubin.rs`) into `/tmp/nv-dirty-room/out/` emitting `exit_sm89.cubin` and `copy_sm89.cubin`, then inspects both with `cuobjdump --dump-elf --dump-sass`, `nvdisasm`, and `readelf`.
4. Returns **only factual pass/fail discrepancy reports** across the wall (e.g., *"section `.note.nv.cuinfo` index was 5 while `e_flags[31:24]` was 6"*), never upstream source patches or vendor disassembly dumps.

---

## 3. Clean-Room Handoff Checklist for Codex (`NV02` → `NV03` → `NV04`)

Codex reads **ONLY** [`docs/nvidia-backend.md`](../../docs/nvidia-backend.md), [`refs/nvidia/`](manifest.json), and existing `fabiMacPTX` crates (`crates/kir`, `crates/kir-runtime`, `crates/amd-isa` for workspace conventions):

1. **`NV02` (`tools/nv-isa-gen/` + `crates/nv-isa/`):**
   - Implement a Python stdlib generator `tools/nv-isa-gen/generate.py` reading `refs/nvidia/profiles.toml` and `refs/nvidia/sm89-minimal-isa.toml` (verifying `refs/nvidia/manifest.json` SHA-256 digests first) and emitting byte-identical Rust tables into `crates/nv-isa/src/generated/`.
   - Implement safe (`#![forbid(unsafe_code)]`), zero-dependency `crates/nv-isa` with `NvTarget`, `NvCubinAbi`, `NvDriverCompatibility`, `NvDeviceCapabilities`, `NvQualification`, `SchedCtrl` (enforcing `no_yield == 1 => stall in 1..=11`, `wr_bar`/`rd_bar != 6`, barrier-class legality, `hi[63:61] == 0`, `hi[40:38] == 0`), typed `NvInst`, strict operand legality (even register pairs for `ULDC.64`/`IMAD.WIDE`/`LDG`/`STG`, signed offsets, alignment), 128-bit `encode_inst`, bounded `decode_inst`/`decode_program`, disassembler, and `examples/emit_vectors.rs`.
   - Assert 100% round-trip pass on every `[[vector]]` in `refs/nvidia/sm89-minimal-isa.toml` plus negative rejection tests.
2. **`NV03` (`crates/nv-codegen/` minimal `.cubin` + verifier + `EXIT`/`copy`):**
   - Implement standalone `CubinAbiV8` (and `CubinAbiV7`) ELF64 writer emitting `.note.nv.cuinfo`, `e_flags`, 3-PHDR zero-vaddr layout, `.symtab` (`STO_CUDA_ENTRY = 0x10`), `.nv.info`, `.nv.info.<entry>` (`EIATTR_KPARAM_INFO` 12-byte bitfield, `EIATTR_EXIT_INSTR_OFFSETS`, `EIATTR_NUM_BARRIERS`, `sm_80` `EIATTR_SW2861232_WAR`), `.nv.constant0.<entry>`, and `.text.<entry>` with mandatory `BRA <self>` + `NOP` guard cacheline (`align_up(bra_off + 0x10, 0x80) + 0x80`).
   - Implement independent `verify_cubin_against_contract` enforcing all 10 invariants in [`cubin-format.md`](cubin-format.md), plus a negative single-field ELF/ABI mutation regression suite.
   - Lower minimal `exit` and guarded 32-bit `copy` (with genuine 64-bit address calculation using `IADD3`/`IADD3.X` or `IMAD.WIDE.U32`, `Conservative` scheduling, and explicit `ULDC.64 UR4, c[0x0][0x118]` or `URZ` descriptor mode) + `examples/dump_cubin.rs`.
3. **`NV04` (First Live Linux CUDA Hardware Qualification):**
   - Build a self-contained guarded Python `libcuda.so` runner under `benchmarks/nvidia/` (matching `benchmarks/amd/mi300x/` invariants + `cuFuncGetAttribute`/`cuFuncGetParamInfo` checks + offline mock-CUDA tests).
   - Qualify `exit` and guarded 32-bit `copy` (including 64-bit low-word carry and 256-byte canaries) on a real `sm_89` Linux CUDA GPU (`CORRECTNESS_ONLY_PASS`), then upgrade initial spec entries from `observed` to `verified` before proceeding to `NV05`–`NV07`.
