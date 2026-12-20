# NV01 Scheduling Control-Word, Scoreboard, and Hazard Specification (`sm_89` / `sm_80`)

- **Spec version:** `0.1.0-nv01`
- **Targets covered:** `sm_89` (Ada Lovelace) and `sm_80` (Ampere)
- **Evidence basis:** 10,560-case exhaustive control-word sweep across 48 opclasses (`EV-CTRL-01`–`EV-CTRL-07`) and 20+ scheduling/hazard micro-probes (`EV-HAZ-01`–`EV-HAZ-08`) under CUDA 13.1 (`V13.1.80`).

---

## 1. Exact Bit Layout of `hi[63:38]` (Resolving `NV-R02`)

Empirical bit-sweep auditing across all 48 opclasses on `sm_75` through `sm_90` resolved the 21-vs-23-bit scheduling field discrepancy completely (`EV-CTRL-05`, `EV-CTRL-06`, `EV-CTRL-07`, `observed`):

- **`hi[63:41]` (23 bits)** contains **20 active scheduling bits (`hi[60:41]`)** and **3 unused/reserved top bits (`hi[63:61]`)**.
- **`reuse` is 3 bits (`hi[60:58]`), NOT 4 bits.** `hi[61]` and `hi[63:62]` are ignored by the disassembler on all 48 opclasses across `sm_75`–`sm_90` and are always emitted as `0b000`.
- **Two active control bits exist *below* `hi[41]` at `hi[39:38]` on `sm_86`/`sm_87`/`sm_89`/`sm_90`** (ignored on `sm_75` and `sm_80`). Always emit `hi[39:38] = 0b00` and `hi[40] = 0`.

| `hi` bits | Width | Field | Valid Values & Rules | `sm_80` vs `sm_89` | Status |
|---|---:|---|---|---|---|
| `hi[39:38]` | 2 | `aux_sm86` | MUST emit `0b00` (active non-default control metadata on `sm_86+`) | Ignored on `sm_80`; active on `sm_89` | `observed` (silicon effect `requires_hardware_verification`) |
| `hi[40]` | 1 | `reserved_40` | MUST emit `0` | Identical | `observed` |
| `hi[44:41]` | 4 | `stall` | `0..=15` if `no_yield == 0` and `reuse == 0`; **`1..=11` ONLY if `no_yield == 1`** | Identical | `observed` |
| `hi[45]` | 1 | `no_yield` | **`0` = yield enabled**; **`1` = no-yield** | Identical | `observed` |
| `hi[48:46]` | 3 | `wr_bar` | `0..=5` (`B0..B5`) on Class 1 only; `7` = none; **`6` (`INVALID6`) FORBIDDEN** | Identical | `observed` |
| `hi[51:49]` | 3 | `rd_bar` | `0..=5` (`B0..B5`) on Class 1/2 only; `7` = none; **`6` (`INVALID6`) FORBIDDEN** | Identical | `observed` |
| `hi[57:52]` | 6 | `wait_mask` | Bit `i` (`hi[52 + i]`) = wait on scoreboard `Bi` (`i = 0..=5`) | Identical | `observed` |
| `hi[60:58]` | 3 | `reuse` | `hi[58]=Ra`, `hi[59]=Rb`, `hi[60]=Rc` **ONLY when `no_yield == 1` and slot has a register operand**; otherwise emit `0b000` | Identical bitmaps | `observed` |
| `hi[63:61]` | 3 | `reserved_top` | MUST emit `0b000` (ignored by disassembler across 48 opclasses) | Identical | `observed` (silicon effect `requires_hardware_verification`) |

---

## 2. Hard `opex` Encoding Constraints (`EV-CTRL-02`, `observed`)

`hi[60:58]` and `hi[45:41]` form an 8-bit joint table index `opex = (reuse << 5) | (no_yield << 4) | stall`:

1. **`stall = 0` legality:** Legal **ONLY** at `opex = 0x00` (`stall = 0, no_yield = 0, reuse = 0b000`). Used only for tail `NOP` padding and the unreachable tail `BRA <self>`. Never emit `stall = 0` on active ALU or `EXIT` instructions (`opex = 0x10` is a **hard decode error** on every opclass).
2. **`no_yield = 1` stall cap:** When `no_yield == 1`, **`stall` MUST be in `1..=11`**. Both `stall == 0` (`0x10`) and **`stall in 12..=15` (`0x1c..=0x1f`)** are **hard decode errors** on every opclass on both `sm_89` and `sm_80`. Any stall `>= 12` MUST set `no_yield = 0` (yield enabled) and `reuse = 0b000`.
3. **`.reuse` coupling:** `.reuse` bits in `hi[60:58]` only apply when `no_yield == 1`, `stall in 1..=11`, and the opclass permits `.reuse` on that specific operand slot (`opex_3` = `Rb` only on `MOV_reg`; `opex_7` = `Ra/Rb/Rc` on `IADD3`/`IMAD`/`IMAD.WIDE_reg`; `opex_8` = `Ra/Rb` on `IMAD.WIDE_cbuf`/`ISETP`; `opex_0`/`opex_2` = none). For `Conservative` and `Verified` bring-up policies, always emit `reuse = 0b000`.

---

## 3. Four Hardware Barrier Classes (`EV-CTRL-03`, `EV-CTRL-04`, `observed`)

| Class | Minimal 12-Instruction Members | `wr_bar` (`hi[48:46]`) | `rd_bar` (`hi[51:49]`) |
|---|---|---|---|
| **Class 1 (`var_wr_rd`)** | `LDG.E`, `S2R` | `0..=5` or `7` | `0..=5` or `7` |
| **Class 2 (`var_rd_only`)** | `STG.E` | **`7` ONLY** (`0..=6` = illegal instruction!) | `0..=5` or `7` |
| **Class 3 (`forbidden`)** | `BRA`, `EXIT` | **`7` ONLY** (`0..=6` = illegal instruction!) | **`7` ONLY** (`0..=6` = illegal instruction!) |
| **Class 4 (`fixed`)** | `NOP`, `MOV`, `ULDC`, `ULDC.64`, `IADD3`, `IMAD`, `IMAD.WIDE`, `ISETP` | Must emit `7` | Must emit `7` |

- **Value `6` (`0b110`) is strictly forbidden** in both `wr_bar` and `rd_bar` (decodes as `INVALID6` in `DEPBAR.LE` and cannot be waited on via 6-bit `wait_mask`).
- **`ULDC` / `ULDC.64` is Class 4 (fixed-latency):** Never sets `wr_bar` (`EV-HAZ-01`).
- **`wait_mask` (`hi[57:52]`):** Legal on ALL four classes (including `BRA` and `EXIT`).

---

## 4. Separation of Execution Dependencies and Memory Semantics (`NV-R08`)

`hazards.rs` validates **intra-thread register and barrier dependencies only**. Completing a `wr_bar` or `rd_bar` on `LDG.E`/`STG.E` guarantees only that local registers are safe to read/overwrite — it does **not** establish cross-thread memory visibility:

- **Instruction stalls:** fixed-latency pipeline timing (`Class 4` → consumer).
- **Scoreboard barriers (`B0..B5`):** variable-latency register/operand readiness (`Class 1`/`Class 2`).
- **`MEMBAR` + `.STRONG.GPU`/`.STRONG.SYS`:** cross-thread memory ordering and visibility (handled by the memory legalization pass; unsupported KIR memory orders/scopes are rejected).
- **`BAR.SYNC`:** CTA-wide thread synchronization.
- **`WARPSYNC` / `BSSY` / `BSYNC`:** warp lane and divergent control-flow synchronization.

---

## 5. Observed Minimum Fixed-Latency Stalls (`EV-HAZ-03`, `observed`)

Observed on adjacent producer → consumer pairs (`sm_89` and `sm_80` identical):

| Producer | Consumer | Observed `(stall, no_yield)` | Notes |
|---|---|---|---|
| `IADD3` | `IADD3` (data or carry `P0` → `IADD3.X`) | `(4, 0)` | Fixed ALU chain |
| `IMAD` | `IMAD` | `(4, 0)` | Fixed ALU chain |
| `ULDC.64 UR4` | `LDG.E` / `STG.E` (desc `UR4`) | `(4, 0)` | Prologue descriptor load |
| `MOV` / `IADD3` / `IMAD` / `IADD3.X` | `STG.E` (addr or data) | `(5, 0)` | |
| `IMAD.WIDE.U32` | `IADD3` | `(5, 0)` | |
| `IADD3.X` / `IMAD.WIDE.U32` | `LDG.E` (addr64) | `(6, 0)` | |
| **`ISETP` (writes `Pd`)** | **`@Pd EXIT` / `@Pd BRA` / `@Pd ALU`** | **`(13, 0)`** | **Must use `no_yield = 0` (`stall > 11`)!** |
| Active `BRA` / `EXIT` | Target / termination | `(5, 1)` | Tail `BRA <self>` uses `(0, 0)` |

---

## 6. Three Scheduling Policies (`NV-R02`)

1. **`Conservative` (required for `NV04` bring-up, `EV-HAZ-06` / `EV-HAZ-08`):**
   Mirrors the compiler `-O0` universal scoreboard template (all `observed` valid in disassembler; physical silicon confirmation occurs in `NV04`):
   - Every fixed-latency op (`MOV`, `ULDC`, `IADD3`, `IMAD`, `IMAD.WIDE`, `ISETP`), `BRA`, and `EXIT`: `stall = 15, no_yield = 0, wr_bar = 7, rd_bar = 7, wait_mask = 0x03, reuse = 0` (`hi[63:40] = 0x003fde`).
   - Every Class 1 op (`LDG.E`, `S2R`): `stall = 15, no_yield = 0, wr_bar = 0, rd_bar = 1, wait_mask = 0x03, reuse = 0` (`hi[63:40] = 0x00321e`).
   - Every Class 2 op (`STG.E`): `stall = 15, no_yield = 0, wr_bar = 7, rd_bar = 1, wait_mask = 0x03, reuse = 0` (`hi[63:40] = 0x0033de`).
   - Tail `BRA <self>` and trailing `NOP` padding: `stall = 0, no_yield = 0, wr_bar = 7, rd_bar = 7, wait_mask = 0x00, reuse = 0` (`hi[63:40] = 0x000fc0`).
2. **`Verified` (`NV05`–`NV08`):** Dependency-aware stalls using `EV-HAZ-03` minimums (after hardware verification in `NV05`), per-producer `wr_bar` (`B0..B5`), `rd_bar` on `LDG`/`STG` whenever source/address registers are overwritten before completion, and explicit `wait_mask` drain before `EXIT` until hardware-verified.
3. **`Optimized` (`NV09`):** Hardware-calibrated instruction interleaving, `.reuse` flags (`no_yield = 1, stall in 1..=11`), and multi-barrier latency hiding — checked by the exact same `hazards.rs` verifier.

---

## 7. Mandatory Negative Verifier Tests and Open Hardware Checks

**Negative tests required in `hazards.rs` (`NV05`):**
1. Reject `no_yield == 1` with `stall == 0` or `stall in 12..=15`.
2. Reject `wr_bar == 6` or `rd_bar == 6` on any instruction.
3. Reject `wr_bar != 7` on `STG.E` (Class 2) or `wr_bar != 7 || rd_bar != 7` on `BRA`/`EXIT` (Class 3).
4. Reject `reuse != 0` when `no_yield == 0` or on non-register slots (`opex_0`, `opex_2`).
5. Reject `hi[63:61] != 0`, `hi[40] != 0`, or `hi[39:38] != 0`.
6. Reject reading a `LDG.E`/`S2R` destination register without waiting on its `wr_bar` (`wait_mask`).
7. Reject overwriting a `STG.E`/`LDG.E` source/address register without waiting on its `rd_bar`.
8. Reject reusing a live `wr_bar`/`rd_bar` before waiting on it.
9. Reject `ISETP → @P0 EXIT` with `stall < 13` (under `Verified` policy).
10. Reject live unwaited barriers reaching `EXIT` (under `Conservative` and `Verified` policies).

**Explicit items `requires_hardware_verification` on physical `sm_89` silicon (`NV04`/`NV05`):**
- Whether `EXIT` drains pending `STG.E` global stores without explicit `wait_mask` (`ptxas -O3` omits `wait_mask` on `EXIT`; `Conservative` drains explicitly via `wait_mask = 0x03`).
- Exact minimum hardware latencies for every fixed-latency pair (especially `ISETP → @P0`, `ULDC.64 → LDG/STG`, `IADD3.X → LDG`, and pipeline forwarding across branches).
- Exact silicon behavior of `UR_desc = 4` (with `ULDC.64 UR4, c[0x0][0x118]`) vs. `UR_desc = 63` (`URZ`) on `LDG.E`/`STG.E`.
- Physical silicon meaning of `hi[39:38]` on `sm_89` (always `0b00` in our emitter).
