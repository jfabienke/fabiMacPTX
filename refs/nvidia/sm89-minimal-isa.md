# NV01 Minimal 12-Instruction Encoding Specification (`sm_89` / `sm_80`)

- **Spec version:** `0.1.0-nv01`
- **Machine-readable companion:** [`sm89-minimal-isa.toml`](sm89-minimal-isa.toml) (23 canonical sub-forms across 12 instruction families)
- **Targets covered:** `sm_89` (Ada Lovelace) and `sm_80` (Ampere) — **zero encoding deltas** across all 23 sub-forms (`EV-ISA-12`, `observed`).
- **Evidence basis:** Exhaustive 105-bit single-bit-flip audit (2,968 probes), 1,201 field/modifier/alignment sweeps, 311/311 round-trip decode checks on both `SM89` and `SM80`, 39/39 bit-exact compiler parity checks, and 23/23 disjoint bit-partition checks (`EV-ISA-00`–`EV-ISA-15`, `status = "observed"`).

---

## 1. Common 128-Bit Frame and Operand Numbering (`EV-ISA-05`)

Every `sm_80` / `sm_89` instruction is 128 bits (16 bytes), stored little-endian as `(lo: u64, hi: u64)`:
- Bytes `0..8` = `lo` (`lo[63:0]`), bytes `8..16` = `hi` (`hi[63:0]`).
- **`hi[63:41]`** (23 bits, mask `0xfffffe00_00000000`): Scheduling control word (specified in [`sm89-hazards.md`](sm89-hazards.md)); excluded from `fixed_hi`/`mask_hi` in `sm89-minimal-isa.toml`.
- **`hi[39:38]`**: Must be `0b00` (`SM86+` auxiliary control bits, see [`sm89-hazards.md`](sm89-hazards.md)); included as fixed `0` in `mask_hi`.
- **`lo[11:0]`**: 12-bit primary opcode + source-B mode selector (`0x2xx` = register `Rb`, `0x8xx` = `imm32`, `0xaxx` = constant bank `c[bank][off]`, `0x9xx` = fixed-format ops `NOP`/`EXIT`/`S2R`/`LDG`/`STG`/`BRA`).
- **`lo[15:12]`**: 4-bit execution predicate guard on all 12 families:
  - `0x0..0x6` = `@P0..@P6` (or `@UP0..@UP6` on `ULDC`)
  - `0x7` = `@PT` unconditional (or `@UPT` on `ULDC`)
  - `0x8..0xe` = `@!P0..@!P6` (or `@!UP0..@!UP6` on `ULDC`)
  - `0xf` = `@!PT` suppressed (or `@!UPT` on `ULDC`)
- **Register encodings:**
  - GPRs: 8-bit (`0..254 = R0..R254`, `255 = RZ`).
  - Uniform GPRs: **6-bit** (`0..62 = UR0..UR62`, `63 = URZ`). Adjacent upper bits (`lo[23:22]`, `lo[39:38]`, `hi[7:6]`) must be `0`.
  - Predicates: 3-bit dest (`0..6 = P0..P6`, `7 = PT`); 4-bit source adds negate bit `[3]` (`0xf = !PT`).

---

## 2. Instruction-Family Notes and Critical Legality Rules

All exact `fixed_lo`/`mask_lo`/`fixed_hi`/`mask_hi` constants and `(word, lsb, width)` field slices are authoritative in [`sm89-minimal-isa.toml`](sm89-minimal-isa.toml). Key non-obvious invariants clean-room `nv-isa` MUST enforce:

1. **`NOP` (`0x918`, `EV-ISA-01..04`):** `hi[27]` must be `0`; all unused bits emitted as `0`.
2. **`EXIT` (`0x94d`, `EV-ISA-01..04`):** Inline predicate `hi[26:23]` MUST be `0x7` (`PT`) for ordinary `EXIT` (value `0` encodes predicated `EXIT P0`). Default modifiers `hi[22:20] = 0`.
3. **`S2R` (`0x919`, `EV-ISA-01..03`):** `Rd` in `lo[23:16]`, special register code `SR` in `hi[15:8]`. Minimal admitted SR codes: `SR_LANEID = 0x00`, `SR_TID.X/Y/Z = 0x21/0x22/0x23`, `SR_CTAID.X/Y/Z = 0x25/0x26/0x27`.
4. **`MOV` (`0x202` reg, `0x802` imm32, `0xa02` cbuf, `EV-ISA-06`):**
   - `MOV_reg` reads `Ra` from **`lo[39:32]`** (NOT `lo[31:24]`).
   - `MOV_cbuf` encodes `off >> 2` as a 14-bit signed 4-byte word index in `lo[53:40]` (`off % 4 == 0`, `-0x8000 <= off <= 0x7ffc`) and `bank` in `lo[58:54]`.
   - **Mandatory write mask:** `hi[11:8]` MUST be `0xf` (`fixed_hi = 0x0f00`) to write all 4 bytes; `0x0` writes zero bytes.
5. **`ULDC` / `ULDC.64` (`0xab9`, `EV-ISA-07`):**
   - Predicate guard `lo[15:12]` is a **uniform** predicate (`@UPx`, `0x7 = @UPT`).
   - Destination `URd` is **6 bits** in `lo[21:16]`.
   - Constant-bank offset `lo[53:38]` is a **16-bit signed BYTE offset** (NOT word-shifted like `MOV_cbuf`!).
   - Width is in `hi[11:9]`: `4` (`0x800`) = 32-bit `ULDC`, `5` (`0xa00`) = `ULDC.64`.
   - **Architectural legality (not caught by disassembler):** 32-bit requires `off % 4 == 0`; `.64` requires `off % 8 == 0` AND even pair `URd % 2 == 0 || URd == 63`.
6. **`IADD3` (`0x210` reg, `0x810` imm32, `0xa10` cbuf, `EV-ISA-08`):**
   - Supports 3-input integer addition plus carry-out predicates (`Pd0` in `hi[19:17]`, `Pd1` in `hi[22:20]`, default `7 = PT`) and `.X` carry-in (`hi[10] = 1`, `Ps0` in `hi[26:23]`, `Ps1` in `hi[16:13]`, default `0xf = !PT`).
   - Negate bits: `neg_a = hi[8]`, `neg_c = hi[11]`, and `neg_b = lo[63]` (reg/cbuf only; `lo[63]` is MSB of `imm32` in `IADD3_imm`).
   - **Verified 64-bit pointer addition pair:**
     - Low word with carry-out to `P0`: `hi[26:10]` has `Ps0 = 0xf`, `Pd1 = 7`, `Pd0 = 0`, `Ps1 = 0xf`, `X = 0` (`hi[40:0] = 0x07f1e000 | Rc`).
     - High word `IADD3.X` with carry-in from `P0`: `Ps0 = 0`, `Pd1 = 7`, `Pd0 = 7`, `Ps1 = 0xf`, `X = 1` (`hi[40:0] = 0x007fe400 | Rc`).
     - Plain 32-bit (no carry): `hi[40:0] = 0x07ffe000 | Rc`.
7. **`IMAD` (32-bit: `0x224`/`0x824`/`0xa24`) & `IMAD.WIDE` (`0x225`/`0x825`/`0xa25`, `EV-ISA-09`):**
   - Identical field layout (`lo[0] = 0` for 32-bit, `1` for `.WIDE`).
   - Signedness `hi[9]`: `0` = `.U32`, `1` = `.S32`.
   - Default non-carry `hi[26:17]` MUST be `0x078e0000` (`Ps = 0xf (!PT)`, `Pd = 7 (PT)`).
   - **Architectural legality on `IMAD.WIDE` (not caught by disassembler):** Both 64-bit register pairs MUST satisfy `(Rd % 2 == 0 || Rd == 255)` and `(Rc % 2 == 0 || Rc == 255)`.
8. **`ISETP` (`0x20c`/`0x80c`/`0xa0c`, `EV-ISA-03`):**
   - `Ra` in `lo[31:24]`, `srcB` in `lo[63:32]`, `hi[7:4]` fixed `0x7` (`PT`).
   - `signed_S32 = hi[9]` (`0 = .U32`, `1 = .S32`), `bool_op = hi[11:10]` (`0 = AND`, `1 = OR`, `2 = XOR`; `3` invalid), `cmp_op = hi[14:12]` (`0 = F`, `1 = LT`, `2 = EQ`, `3 = LE`, `4 = GT`, `5 = NE`, `6 = GE`, `7 = T`).
   - Dest predicates: `Pd = hi[19:17]`, `Qd = hi[22:20]`; source combine predicate `Pp = hi[26:23]` (default `7 = PT`).
9. **`LDG.E` (`0x981`) and `STG.E` (`0x986`, `EV-ISA-10`):**
   - Both carry 24-bit signed byte offset `off_s24` in `lo[63:40]` (`[-0x800000, +0x7fffff]`), 6-bit `UR_desc` (`lo[37:32]` on `LDG`, `hi[5:0]` on `STG`), width `hi[11:9]` (`4` = 32-bit, `5` = `.64`), memory scope `hi[16:13]` (`0x0` = default weak, `0x7` = `.STRONG.GPU`, `0xa` = `.STRONG.SYS`), fixed `.E` bit `hi[8] = 1`, fixed `no_ur_offset` bit `hi[12] = 1`, default cache policy `hi[22:20] = 1`, mandatory `hi[27:26] = 0b11`, and `hi[37] = 0`.
   - On `LDG.E`: `hi[19:17]` MUST be `7` (`PT`) and `hi[3:0] = 0` (inverted `PT`).
   - **Global descriptor rule (`EV-ISA-10`):** Either initialize `UR4:UR5` via `ULDC.64 UR4, c[0x0][0x118]` and emit `UR_desc = 4`, OR emit `UR_desc = 63` (`URZ`). Never reference an uninitialized `UR` pair.
   - **Alignment legality (not caught by disassembler):** `Raddr64` MUST satisfy `Raddr64 % 2 == 0 || Raddr64 == 255`; `.64` `Rd`/`Rval` MUST satisfy `reg % 2 == 0 || reg == 255`.
10. **`BRA` (`0x947`, `EV-ISA-11`):**
    - Target PC = **`PC + 16 + signed_byte_disp`** (relative to the next instruction).
    - `lo[33:32]` is a 2-bit divergence hint (`0` = default, `1` = `.U`, `2` = `.DIV`, `3` = `.CONV`) — NOT displacement bits.
    - 50-bit signed byte displacement (4-byte granular, 16-byte aligned for valid SASS targets): `disp[31:2]` in `lo[63:34]` (`lo[35:34]` = `0b00` for 16-byte targets) and `disp[49:32]` in `hi[17:0]` with **`hi[17]` = sign bit** (negative branches MUST sign-extend `hi[17:0] = 0x3ffff`).
    - Inline predicate `hi[26:23]` MUST be `0x7` (`PT`).

---

## 3. `sm_80` vs `sm_89` Delta Summary (`EV-ISA-12`)

Zero instruction-encoding differences across all 12 instruction families and 23 sub-forms. Every canonical fixed mask, field slice, and verified test vector in [`sm89-minimal-isa.toml`](sm89-minimal-isa.toml) decodes identically on both `sm_89` and `sm_80`.
