# NV01 `.cubin` ELF64 Container Specification (`EM_CUDA = 190`)

- **Spec version:** `0.1.0-nv01`
- **Targets covered:** `sm_89` (Ada Lovelace) and `sm_80` (Ampere)
- **Evidence basis:** 100 compiled cubins + single-bit-flip ELF/TLV oracles under CUDA 13.1 (`V13.1.80`, `EV-ELF-01`–`EV-ELF-07`, `EV-SEC-01`–`EV-SEC-06`, `EV-SYM-01`–`EV-SYM-03`, `EV-TLV-01`–`EV-TLV-06`, `EV-TAIL-01`–`EV-TAIL-03`).

---

## 1. ELF64 File Header (`Elf64_Ehdr`, 64 bytes)

### 1.1 CUDA Standard ELF — `CubinAbiV8` (`EV-ELF-01`, `EV-ELF-03`, `observed`)

| Field | Offset | Size | Value (`sm_89` / `sm_80`) | Notes |
|---|---:|---:|---|---|
| `e_ident[0..3]` | `0x00` | 4 | `7f 45 4c 46` | ELF magic |
| `e_ident[EI_CLASS]` | `0x04` | 1 | `0x02` | `ELFCLASS64` |
| `e_ident[EI_DATA]` | `0x05` | 1 | `0x01` | `ELFDATA2LSB` (little-endian) |
| `e_ident[EI_VERSION]` | `0x06` | 1 | `0x01` | `EV_CURRENT` |
| `e_ident[EI_OSABI]` | `0x07` | 1 | **`0x41`** (`65`) | CUDA Standard ELF ABI |
| `e_ident[EI_ABIVERSION]` | `0x08` | 1 | **`0x08`** | ABI version 8 |
| `e_ident[9..15]` | `0x09` | 7 | `0x00` × 7 | Padding |
| `e_type` | `0x10` | 2 | `0x0002` | `ET_EXEC` |
| `e_machine` | `0x12` | 2 | `0x00be` (`190`) | `EM_CUDA` |
| `e_version` | `0x14` | 4 | `0x00000001` | Version 1 |
| `e_entry` | `0x18` | 8 | `0x0` | Always zero |
| `e_phoff` | `0x20` | 8 | `file_len - e_phnum * 56` | Program header table placed at EOF |
| `e_shoff` | `0x28` | 8 | `e_phoff - e_shnum * 64` | 8-byte aligned, immediately before PHDRs |
| `e_flags` | `0x30` | 4 | `(cuinfo_shndx << 24) \| (sm << 8) \| 0x04` | `0x06005904` (`sm_89`), `0x06005004` (`sm_80`) when `.note.nv.cuinfo` is section `[6]` |
| `e_ehsize` | `0x34` | 2 | `64` (`0x40`) | |
| `e_phentsize` | `0x36` | 2 | `56` (`0x38`) | |
| `e_phnum` | `0x38` | 2 | `3` (no RW alloc) or `4` (with `.nv.shared`/`.nv.global`) | |
| `e_shentsize` | `0x3a` | 2 | `64` (`0x40`) | |
| `e_shnum` | `0x3c` | 2 | Section count | |
| `e_shstrndx` | `0x3e` | 2 | `1` | Index of `.shstrtab` |

**`CubinAbiV8` `e_flags` bit breakdown (`EV-ELF-03`, `observed`):**
- `bits [31:24]` (8 bits): Section header index of `.note.nv.cuinfo` (must match actual section index; mismatch drops toolkit identification to `0.0`).
- `bits [23:8]` (16 bits): Target SM architecture (`0x0059` = 89 for `sm_89`, `0x0050` = 80 for `sm_80`).
- `bits [7:0]` (8 bits): `bit 0 (0x01)` must be `0` (rejected by disassembler); `bit 2 (0x04)` set for native SASS (`sm_75`..`sm_90a`); `bit 3 (0x08)` = `EF_CUDA_ACCELERATORS` (`sm_XXa`, `0` for plain `sm_89`/`sm_80`); `bits [7:4]` = `0`.

### 1.2 Legacy CUDA ELF — `CubinAbiV7` (`EV-ELF-05`, `observed`)

Accepted by CUDA 12.8 drivers and CUDA 13.1 tools:
- `EI_OSABI = 0x33` (`51`), `EI_ABIVERSION = 0x07`.
- `e_flags = (sm << 16) | 0x0500 | sm`: `0x00590559` (`sm_89`), `0x00500550` (`sm_80`), where `bits [7:0]` = `EF_CUDA_SM`, `bit 8 (0x0100)` = `EF_CUDA_TEXMODE_UNIFIED`, `bit 10 (0x0400)` = `EF_CUDA_64BIT_ADDRESS`, `bits [23:16]` = `EF_CUDA_VIRTUAL_SM`.
- Does not store `.note.nv.cuinfo` index in `e_flags`.

---

## 2. Physical File Layout and Program Headers (`EV-ELF-06`, `EV-ELF-07`, `observed`)

Physical file ordering:
1. `Elf64_Ehdr` (`0x00..0x40`)
2. Non-`SHF_ALLOC` metadata sections (`.shstrtab`, `.strtab`, `.symtab`, `.note.nv.tkinfo`, `.note.nv.cuinfo`, `.nv.info`, `.nv.info.<entry>`, etc.)
3. Read/Exec `SHF_ALLOC` sections (`.nv.constant0.<entry>`, zero-pad to `0x80` alignment, `.text.<entry>`)
4. Optional Read/Write `SHF_ALLOC` sections (`.nv.shared.<entry>`, `.nv.global*`)
5. Section Header Table (`e_shoff`, 8-byte aligned)
6. Program Header Table (`e_phoff`, 56 bytes × `e_phnum`, at EOF)

**Program header invariants (`observed`):**
- Every `p_vaddr = 0`, `p_paddr = 0`, `sh_addr = 0`, and `p_align = 8`.
- **3-PHDR layout** (no RW `SHF_ALLOC` sections, e.g. `exit` and `copy`):
  - `PHDR[0]`: `PT_PHDR` (`p_type = 6`), `p_flags = 5` (`PF_R | PF_X`), `p_offset = e_phoff`, `p_filesz = p_memsz = 3 * 56 = 0xa8`.
  - `PHDR[1]`: `PT_LOAD` (`p_type = 1`), `p_flags = 5` (`PF_R | PF_X`), spans from start of first `.nv.constant*` to end of last `.text.*` (`p_filesz == p_memsz`).
  - `PHDR[2]`: `PT_LOAD` (`p_type = 1`), `p_flags = 5` (`PF_R | PF_X`), covers the PHDR table itself (`p_offset = e_phoff`, `p_filesz = p_memsz = 0xa8`).
- **4-PHDR layout** (when `.nv.shared.<entry>` or `.nv.global*` exists):
  - Inserts `PHDR[2]`: `PT_LOAD` (`p_type = 1`), `p_flags = 6` (`PF_R | PF_W`), covering RW `SHF_ALLOC` sections (`p_filesz = 0`, `p_memsz = smem_bytes` for pure `SHT_NOBITS`), shifting the PHDR-covering `PT_LOAD` to `PHDR[3]`.

---

## 3. Section Roster and Special Sections (`EV-SEC-01`–`EV-SEC-05`, `observed`)

| Section | `sh_type` | `sh_flags` | `sh_link` | `sh_info` | `sh_addralign` | `sh_entsize` | Required for minimal `CubinAbiV8`? |
|---|---|---|---|---|---:|---:|---|
| *(null)* | `0x0` | `0x0` | `0` | `0` | `0` | `0` | Required (`[0]`) |
| `.shstrtab` | `0x3` (`SHT_STRTAB`) | `0x0` | `0` | `0` | `1` | `0` | Required (`[1]`) |
| `.strtab` | `0x3` (`SHT_STRTAB`) | `0x0` | `0` | `0` | `1` | `0` | Required (`[2]`) |
| `.symtab` | `0x2` (`SHT_SYMTAB`) | `0x0` | `shndx(.strtab)` | first `STB_GLOBAL` sym idx | `8` | `24` | Required (`[3]`) |
| `.note.nv.tkinfo` | `0x7` (`SHT_NOTE`) | `0x02000000` | `0` | `0` | `4` | `0` | Optional (linked by `.note.nv.cuinfo` `sh_link` if present; `0` if omitted — test in `NV04`) |
| `.note.nv.cuinfo` | `0x7` (`SHT_NOTE`) | `0x01000000` | `shndx(.note.nv.tkinfo)` or `0` | `0` | `4` | `0` | Required for `CubinAbiV8` (its section index goes in `e_flags[31:24]`) |
| `.nv.info` | `0x70000000` (`SHT_CUDA_INFO`) | `0x0` | `shndx(.symtab)` | `0` | `4` | `0` | Required |
| `.nv.info.<entry>` | `0x70000000` (`SHT_CUDA_INFO`) | `0x40` (`SHF_INFO_LINK`) | `shndx(.symtab)` | `shndx(.text.<entry>)` | `4` | `0` | Required |
| `.nv.constant0.<entry>` | `0x1` (`SHT_PROGBITS`) | `0x42` (`ALLOC \| INFO_LINK`) | `0` | `shndx(.text.<entry>)` | `4` | `0` | Required; zero-filled, `sh_size = 0x160 + cbank_param_size` |
| `.text.<entry>` | `0x1` (`SHT_PROGBITS`) | `0x6` (`ALLOC \| EXECINSTR`) | `shndx(.symtab)` | `((regs & 0xff) << 24) \| entry_sym_idx` | `0x80` | `0` | Required |
| `.nv.shared.<entry>` | `0x8` (`SHT_NOBITS`) | `0x43` (`ALLOC \| WRITE \| INFO_LINK`) | `0` | `shndx(.text.<entry>)` | `align` | `0` | Only if static or dynamic shared memory is used |

### `.note.nv.cuinfo` Exact Binary Layout (32 bytes, `EV-SEC-03`, `observed`)

Little-endian `Elf64_Nhdr` (12 B) + name (12 B) + descriptor (8 B):
- `n_namesz`: `u32 = 12` (`0x0000000c`)
- `n_descsz`: `u32 = 8` (`0x00000008`)
- `n_type`: `u32 = 1000` (`0x000003e8`)
- `name`: 12 ASCII bytes `"NVIDIA Corp\0"` (`4e 56 49 44 49 41 20 43 6f 72 70 00`)
- `desc[0..2]`: `u16 = 2` (note format version 2)
- `desc[2..4]`: `u16 = sm` (`0x0059` = 89 for `sm_89`, `0x0050` = 80 for `sm_80`)
- `desc[4..8]`: `u32 = toolkit` (`0x00000083` = 131 for CUDA 13.1)

### Register Count and Barrier Count Rules (`EV-SEC-04`, `EV-SEC-05`, `observed`)

- **Register count:** On `sm_89` and `sm_80`, `.text.<entry>` `sh_info` encodes `((regcount & 0xff) << 24) | (entry_sym_idx & 0x00ffffff)` (`SHI_REGISTERS`) AND `.nv.info` carries matching `EIATTR_REGCOUNT`. Both values MUST agree.
- **Barrier count:** `.text.<entry>` `sh_flags` is ALWAYS `0x6` (barriers are NOT placed in `sh_flags[26:20]`). Non-zero barrier requirements are emitted in `.nv.info.<entry>` via `EIATTR_NUM_BARRIERS` (`fmt = 0x02`, `attr = 0x4c`, `value = max_static_barrier_id + 1`, or `16` for dynamic barriers; omitted when `0`).

---

## 4. Symbol Table `.symtab` (`EV-SYM-01`–`EV-SYM-03`, `observed`)

- Strictly ordered: all `STB_LOCAL` symbols first, followed by all `STB_GLOBAL` symbols. `.symtab`'s `sh_info` equals the exact index of the first `STB_GLOBAL` symbol.
- Minimum symbols for a single-kernel cubin:
  - `[0]`: `STN_UNDEF` (all zeros)
  - Local `STT_SECTION` (`st_info = 0x03`, `st_other = 0x00`) symbols for `.note.nv.cuinfo` (if ABI v8), `.text.<entry>`, `.nv.constant0.<entry>` (referenced by `EIATTR_PARAM_CBANK`), and `.nv.shared.<entry>` (only for static shared memory).
  - Global kernel entry symbol: `st_info = 0x12` (`STB_GLOBAL | STT_FUNC`), **`st_other = 0x10` (`STO_CUDA_ENTRY | STV_DEFAULT`)**, `st_shndx = shndx(.text.<entry>)`, `st_value = 0`, `st_size = sh_size(.text.<entry>)`.
- Known `st_other` storage flags (`EV-SYM-03`, `observed`): `0x10 = STO_CUDA_ENTRY`, `0x20 = STO_CUDA_GLOBAL`, `0x40 = STO_CUDA_SHARED`, `0x80 = STO_CUDA_CONSTANT`.

---

## 5. `.nv.info` and `.nv.info.<entry>` Binary TLV Records (`EV-TLV-01`–`EV-TLV-06`, `observed`)

All records are little-endian and 4-byte aligned:

| `EIFMT` | Name | Record Size | Wire Format |
|---:|---|---:|---|
| `0x01` | `EIFMT_NVAL` | 4 B | `[0x01, attr, 0x00, 0x00]` |
| `0x02` | `EIFMT_BVAL` | 4 B | `[0x02, attr, val, 0x00]` |
| `0x03` | `EIFMT_HVAL` | 4 B | `[0x03, attr, u16_lo, u16_hi]` |
| `0x04` | `EIFMT_SVAL` | `4 + len` B | `[0x04, attr, len_lo, len_hi, payload[len]]` (`len % 4 == 0`) |

### Module-Level `.nv.info` Attributes

| Attr | Name | Format | Len | Payload | Required? |
|---:|---|---|---:|---|---|
| `0x2f` | `EIATTR_REGCOUNT` | `SVAL` (`0x04`) | 8 | `<u32 entry_sym_idx, u32 regcount>` | Required |
| `0x11` | `EIATTR_FRAME_SIZE` | `SVAL` (`0x04`) | 8 | `<u32 entry_sym_idx, u32 frame_bytes>` | Required (`0` if no local stack) |
| `0x12` | `EIATTR_MIN_STACK_SIZE` | `SVAL` (`0x04`) | 8 | `<u32 entry_sym_idx, u32 stack_bytes>` | Required (`0` if no local stack) |

### Per-Entry `.nv.info.<entry>` Attributes

| Attr | Name | Format | Len | Payload | Required? |
|---:|---|---|---:|---|---|
| `0x37` | `EIATTR_CUDA_API_VERSION` | `SVAL` (`0x04`) | 4 | `<u32 api_ver>` (`0x83` = 131 for CUDA 13.1) | Required (`CubinAbiV8`) |
| `0x35` | `EIATTR_SW2861232_WAR` | `NVAL` (`0x01`) | 0 | *(none)* | **Required on `sm_80`; OMIT on `sm_89`** |
| `0x0a` | `EIATTR_PARAM_CBANK` | `SVAL` (`0x04`) | 8 | `<u32 c0_sym_idx, u16 0x0160, u16 param_bytes>` | Required iff `params.len() > 0` |
| `0x19` | `EIATTR_CBANK_PARAM_SIZE` | `HVAL` (`0x03`) | 2 | `<u16 param_bytes>` | Required iff `params.len() > 0` |
| `0x17` | `EIATTR_KPARAM_INFO` | `SVAL` (`0x04`) | 12 | See bitfield below (1 record per param) | Required iff `params.len() > 0` |
| `0x1b` | `EIATTR_MAXREG_COUNT` | `HVAL` (`0x03`) | 2 | `<u16 max_regs>` (`0x00ff` default) | Recommended |
| `0x4c` | `EIATTR_NUM_BARRIERS` | `BVAL` (`0x02`) | 1 | `<u8 barrier_count>` (`max_id + 1`, or `16` dynamic) | Required iff barriers > 0 |
| `0x5f` | `EIATTR_MERCURY_ISA_VERSION` | `HVAL` (`0x03`) | 2 | `<u8 minor, u8 major>` (`0x0000` for `0.0` on `sm_80`/`sm_89`) | Emitted in `CubinAbiV8` |
| `0x1c` | `EIATTR_EXIT_INSTR_OFFSETS` | `SVAL` (`0x04`) | `4*K` | `<u32 byte_off_0, ...>` (offsets of all `EXIT` insns in `.text`) | Required |
| `0x10` | `EIATTR_REQNTID` | `SVAL` (`0x04`) | 12 | `<u32 x, u32 y, u32 z>` | Optional (emit when exact block shape is required) |
| `0x05` | `EIATTR_MAX_THREADS` | `SVAL` (`0x04`) | 12 | `<u32 x, u32 y, u32 z>` | Optional |
| `0x04` | `EIATTR_CTAIDZ_USED` | `NVAL` (`0x01`) | 0 | *(none)* | Required iff kernel reads `SR_CTAID.Z` |

### Exact 12-Byte `EIATTR_KPARAM_INFO` (`0x17`) Bitfield (`EV-TLV-03`, `observed`)

- Bytes `[0..4]`: `u32 index` (`0`)
- Bytes `[4..6]`: `u16 ordinal` (`0, 1, ..., N-1`; note `ptxas` emits reverse order `N-1..0` while `nvlink` emits ascending `0..N-1`; verifier MUST accept either order while requiring exact bijection with `0..N`)
- Bytes `[6..8]`: `u16 offset` (byte offset relative to `c[0x0][0x160]`)
- Bytes `[8..12]`: `u32 word2`:
  - `bits [7:0]` (8 b): pointee `log2(align)` (`0` for non-pointer)
  - `bits [11:8]` (4 b): pointee space (`0` = none, `1` = local, `2` = shared, `3` = const, `4` = global, `5` = generic)
  - `bits [16:12]` (5 b): constant bank selector (`0x1f` = 31)
  - `bit [17]` (1 b): `is_smem` (`0` = CBANK, `1` = SMEM)
  - `bits [31:18]` (14 b): parameter byte size (`0..16383`)
- Standard CBANK parameter formula: `word2 = (size_bytes << 18) | 0x0001_f000` (e.g., `u32` → `0x0011_f000`, `u64` → `0x0021_f000`).

---

## 6. Mandatory `verify_cubin_against_contract` Checks (`NV-R07`)

The clean-room `.cubin` verifier MUST independently validate all ten invariants before constructing an `NvArtifact`:

1. **ELF64 header & ABI identity:** Checked against declared `NvTarget` + `NvCubinAbi` (`e_machine = 190`, `EI_OSABI`, `EI_ABIVERSION`, `e_flags`, and `.note.nv.cuinfo` index/contents for ABI v8).
2. **Program headers & segment bounds:** Every `Elf64_Phdr` lies within file bounds with `p_vaddr == 0`, `p_paddr == 0`, `p_filesz <= p_memsz`; the RX `PT_LOAD` covers `.nv.constant0.<entry>` and `.text.<entry>`, and `PT_PHDR` matches `e_phoff`.
3. **Checked arithmetic & non-overlapping ranges:** Every section offset/size addition uses checked `u64` arithmetic; no two file-backed sections overlap; SHT and PHDR tables lie cleanly within file bounds.
4. **Symbol table & entry resolution:** `.symtab` obeys strict `STB_LOCAL < STB_GLOBAL` ordering matching `sh_info`; kernel entry symbol has `STB_GLOBAL | STT_FUNC`, `st_other == 0x10`, `st_value == 0`, `st_shndx == shndx(.text.<entry>)`, `st_size == sh_size(.text.<entry>)`.
5. **No duplicate/contradictory metadata:** Reject duplicate `REGCOUNT`, `PARAM_CBANK`, `CBANK_PARAM_SIZE`, `REQNTID`, or duplicate `KPARAM_INFO` ordinals; reject contradictory `PARAM_CBANK.size != CBANK_PARAM_SIZE` or `.nv.constant0.sh_size != 0x160 + CBANK_PARAM_SIZE`.
6. **Required vs. optional attributes:** Require `REGCOUNT`, `FRAME_SIZE`, `MIN_STACK_SIZE`, `EXIT_INSTR_OFFSETS`, and (when `params` non-empty) `PARAM_CBANK`, `CBANK_PARAM_SIZE`, and full `KPARAM_INFO` coverage; require `EIATTR_SW2861232_WAR` on `sm_80` and reject it on `sm_89`.
7. **Parameter layout & resource bounds:** Every `KPARAM_INFO` `(ordinal, offset, size)` matches `LaunchContract` with zero overlap and natural alignment; `EIATTR_REGCOUNT == .text sh_info[31:24]` and covers decoded GPR high-water mark (`>= max_gpr + 1`, `>= 4`).
8. **Reachable instruction boundaries & decoding:** `.text.<entry>` starts at `0x80` alignment, has length `>= 0x100` and multiple of `0x80`, and every 16-byte word decodes cleanly via `nv-isa::decode_program`.
9. **Branch targets, termination & padding separation:** Every `BRA` target is 16-byte aligned and within executable code before the tail trap; every `EXIT` offset matches `EIATTR_EXIT_INSTR_OFFSETS`; the code ends with `EXIT` followed by the `BRA <self>` trap and encoded `NOP` padding to `align_up(bra_off + 0x10, 0x80) + 0x80` (zero raw zero-word padding).
10. **Decoded hazard verification:** Run `verify_hazards` on the decoded executable instructions before the tail trap.
