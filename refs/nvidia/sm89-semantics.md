# NV01 Behavioral and Numerical Semantics Specification (`sm_89` / `sm_80`)

- **Spec version:** `0.1.0-nv01`
- **Purpose:** Authoritative lane-level execution semantics for the clean-room 32-lane decoded SASS simulator (`crates/nv-codegen/src/sim.rs`) and shared cross-vendor numerical validation contract (`NV-R09`).

---

## 1. Execution Model for Decoded Simulation (`sim.rs`)

- **Warp & CTA geometry:** Physical warp width is **32 lanes** (`lane_id = tid_x % 32`). Every CTA runs `block_x` threads partitioned into `ceil(block_x / 32)` warps.
- **Architectural state per thread:**
  - `r[0..255]: [u32; 255]` (`r[255]` = `RZ`: reads `0`, ignores writes). Uninitialized at entry; reading an uninitialized register traps in simulation.
  - `p[0..7]: [bool; 7]` (`p[7]` = `PT`: reads `true`, ignores writes). Uninitialized at entry.
  - Per-warp uniform state: `ur[0..63]: [u32; 63]` (`ur[63]` = `URZ`: reads `0`, ignores writes), `up[0..7]: [bool; 7]` (`up[7]` = `UPT`).
  - Constant bank `c[0]`: populated strictly from `NvLaunchAbi` (`0x000..0x017` dims, `0x028` stack init, `0x118` global desc, `0x160+` user params). Reading outside `0x000..c0_size` traps.
- **Dynamic barrier readiness (poisoning model):**
  - When a Class 1 op (`LDG.E`, `S2R`) writes destination `Rd` with `wr_bar = b` (`0..=5`), `sim.rs` stores the pending value tagged with barrier `b` and marks `Rd` *unready* until a subsequent instruction executes with `(wait_mask & (1 << b)) != 0` (at which point all writes tagged with `b` commit and become readable).
  - Reading an *unready* register traps with a scoreboard hazard error.
  - When a Class 1/2 op (`LDG.E`, `STG.E`) sets `rd_bar = b` (`0..=5`), its source/address registers are marked *read-locked on `b`*; overwriting a read-locked register before waiting on `b` traps.
- **Guarded memory model:** Global buffers are bracketed by 256-byte `0xa5` pre- and post-canaries; outputs are initialized to `0x5a` poison bytes; out-of-bounds, unaligned, or overlapping/read-only-input writes trap immediately.

---

## 2. Lane-Level Semantics of the 12 Minimal Bring-Up Instructions

All instructions execute on a lane iff its execution predicate guard `eval_guard(lo[15:12])` is `true` (on `ULDC`, uniform predicate `eval_uguard(lo[15:12])`):

1. **`NOP`:** No state change.
2. **`EXIT`:** Marks active guarded lanes as exited. When all lanes in a warp have exited, the warp terminates. In `Conservative`/`Verified` verification, any live uncommitted `wr_bar`/`rd_bar` at `EXIT` traps.
3. **`S2R Rd, SR`:** Writes special register value (`SR_LANEID = tid % 32`, `SR_TID.{X,Y,Z}`, `SR_CTAID.{X,Y,Z}`) into `Rd` (tagged pending on `wr_bar`).
4. **`MOV Rd, src`:** Copies `Ra`, `imm32`, or little-endian `u32` from `c[bank][off]` into `Rd` (requires byte mask `hi[11:8] == 0xf`).
5. **`ULDC` / `ULDC.64 URd, c[bank][off]`:** Loads little-endian `u32` into `URd` (32-bit, `off % 4 == 0`), or little-endian `u64` into even pair `(URd, URd+1)` (`.64`, `off % 8 == 0`, `URd % 2 == 0 || URd == 63`). Traps on odd `URd` or misaligned `off`.
6. **`IADD3` / `IADD3.X`:**
   - Let `a = if neg_a { !Ra } else { Ra }` (when `.X` or `-Ra`? **Exact two's complement rule:** when `carry_in_x == 0`, negating operand `v` adds `-v = (!v).wrapping_add(1)` mod `2^32`, matching `IADD3` arithmetic negation; when `carry_in_x == 1`, negating operand `v` forms bitwise invert `!v` and carry-in provides the `+1` if needed).
   - Compute wide unsigned sum `sum: u64 = (a_u32 as u64) + (b_u32 as u64) + (c_u32 as u64) + cin0 + cin1` (where `cin0 = if carry_in_x && eval_pred(ps0) { 1 } else { 0 }`, `cin1 = if carry_in_x && eval_pred(ps1) { 1 } else { 0 }`).
   - Write `Rd = (sum & 0xffff_ffff) as u32`.
   - Carry-out predicates: `Pd0 = (sum >> 32) != 0` (when `Pd0 != 7`); `Pd1 = ((sum >> 32) > 1)` (when `Pd1 != 7`).
   - **Verified 64-bit pointer addition (`ptr64 + off64`):**
     - `IADD3 Rlo, P0, Ra_lo, Rb_lo, RZ` computes `lo = (Ra_lo + Rb_lo) mod 2^32` and `P0 = (Ra_lo as u64 + Rb_lo as u64) >= 2^32`.
     - `IADD3.X Rhi, Ra_hi, Rb_hi, RZ, P0, !PT` computes `hi = (Ra_hi + Rb_hi + P0) mod 2^32`.
7. **`IMAD` (32-bit):** `Rd = (Ra.wrapping_mul(srcB)).wrapping_add(c_term)` where `c_term = if neg_c { Rc.wrapping_neg() } else { Rc }`. Low 32 bits are identical for `.U32` and `.S32`.
8. **`IMAD.WIDE` (`32 × 32 + 64 → 64`):**
   - Traps if `(Rd % 2 != 0 && Rd != 255)` or `(Rc % 2 != 0 && Rc != 255)`.
   - Let `c64 = if Rc == 255 { 0u64 } else { (r[Rc] as u64) | ((r[Rc+1] as u64) << 32) }`; if `neg_c`, `c64 = c64.wrapping_neg()`.
   - If `signed_s32 == 0` (`.U32`): `prod = (Ra as u64) * (srcB as u64)`.
   - If `signed_s32 == 1` (`.S32`): `prod = ((Ra as i32 as i64) * (srcB as i32 as i64)) as u64`.
   - `res64 = prod.wrapping_add(c64)`. Write `r[Rd] = res64 as u32`, `r[Rd+1] = (res64 >> 32) as u32` (when `Rd != 255`).
9. **`ISETP.<CMP>.<U32|S32>.<BOOL> Pd, Qd, Ra, srcB, Pp`:**
   - Evaluate integer comparison `cmp`: unsigned (`u32`) when `signed_s32 == 0`, signed (`i32`) when `signed_s32 == 1`, using `cmp_op` (`0=false, 1=LT, 2=EQ, 3=LE, 4=GT, 5=NE, 6=GE, 7=true`).
   - Evaluate source predicate `pp_val = eval_pred(Pp)`.
   - Combine via `bool_op` (`0=AND`, `1=OR`, `2=XOR`): `Pd = combine(cmp, pp_val)`, `Qd = combine(!cmp, pp_val)` (writing only if `Pd != 7` / `Qd != 7`).
10. **`LDG.E[.64] Rd, [Raddr.64 + off_s24]`:**
    - Traps if `Raddr % 2 != 0 && Raddr != 255`, or (for `.64`) `Rd % 2 != 0 && Rd != 255`.
    - `base64 = if Raddr == 255 { 0u64 } else { (r[Raddr] as u64) | ((r[Raddr+1] as u64) << 32) }`.
    - `ea = base64.wrapping_add(sign_extend_s24(off_s24) as u64)`. Checks alignment (`% 4 == 0` for 32-bit, `% 8 == 0` for `.64`) and buffer bounds.
    - Reads little-endian `u32` (into `Rd`) or `u64` (into `Rd, Rd+1`), tagged pending on `wr_bar`.
11. **`STG.E[.64] [Raddr.64 + off_s24], Rval`:**
    - Traps if `Raddr % 2 != 0 && Raddr != 255`, or (for `.64`) `Rval % 2 != 0 && Rval != 255`.
    - Computes `ea` identically to `LDG.E`, checks alignment and writable output bounds, writes little-endian `u32` or `u64`, and read-locks `Raddr` and `Rval` on `rd_bar` (if `rd_bar != 7`).
12. **`BRA target`:**
    - Reconstruct 50-bit signed displacement: `disp50 = sign_extend_50(((disp_hi18 as u64) << 32) | ((disp_lo30 as u64) << 2))`.
    - Target byte offset = `(pc as i64) + 16 + disp50` (must be 16-byte aligned and inside executable `.text` bounds). Note: in `NV04` bring-up, only uniform branches are admitted; divergent `BRA` requires `BSSY`/`BSYNC` (added in `NV08`).

---

## 3. Shared Cross-Vendor Numerical Validation Policy (`NV-R09`)

Applies uniformly across Apple AGX, AMD CDNA, and NVIDIA SASS/PTX:

| Operation Class | Required Validation Policy |
|---|---|
| Integer arithmetic (`u32`, `i32`, `u64`, 64-bit carries) | **Bit-exact** against host CPU oracle and KIR interpreter |
| Strict FP32 / FP64 (`FADD`, `FMUL`, `DADD`, `DMUL`, explicit `FFMA`/`DFMA`) | **Bit-exact** where IEEE-754 rounding mode is specified; preserve separate mul/add unless contraction is explicitly authorized |
| Contracted FMA | Compare against explicit contracted FMA reference (never silently change rounding under optimization flags) |
| Approximate transcendentals (`MUFU.*`) | Operation-specific ULP error bounds declared per profile |
| Matrix / Tensor Core (`HMMA`, `DMMA`, `MFMA`) | Format-aware accumulation tolerance; start with the existing **exactly representable AMD matrix fixtures** (integers / multiples of `1/8` with exact intermediate sums) as the first shared 3-vendor bit-exact test suite |
| Non-finite & boundary floats (`NaN`, `±Inf`, `±0.0`, subnormals) | Explicit classification, FTZ, and canonicalization/propagation test vectors per target |
