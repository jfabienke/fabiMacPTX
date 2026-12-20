# NV01 Launch ABI and Compatibility Specification (`NvLaunchAbi`)

- **Spec version:** `0.1.0-nv01`
- **Targets covered:** `sm_89` (Ada Lovelace) and `sm_80` (Ampere)
- **Evidence basis:** Empirical probing of CUDA 13.1 (`V13.1.80`) on `sm_89` and `sm_80` (`EV-ABI-01`–`EV-ABI-05`, `EV-ELF-01`–`EV-ELF-07`, `EV-SEC-01`–`EV-SEC-06`, `EV-TAIL-01`–`EV-TAIL-03`).
- **Epistemic legend:** `observed` (confirmed by toolchain/disassembler), `inferred` (deduced from controlled probes), `verified` (confirmed on physical GPU silicon — pending `NV04`/`NV10`/`NV11`).

---

## 1. Five-Part Target, ABI, and Qualification Separation (`NV-R05`)

Clean-room code MUST NOT conflate hardware architecture, `.cubin` ELF ABI revision, and runtime driver version into a single type. Model five distinct concepts:

1. **`NvTarget`:** Hardware ISA architecture and suffix identity (`sm_89`, `sm_80`, and future suffixed spellings like `sm_90a`). Suffixes are part of target identity and are never silently dropped.
2. **`NvCubinAbi`:** Executable ELF binary format revision:
   - **`CubinAbiV8`** (`EI_OSABI = 0x41`, `EI_ABIVERSION = 0x08`, `e_flags = (cuinfo_shndx << 24) | (sm << 8) | 0x04`, requires `.note.nv.cuinfo`) — native format emitted by CUDA 13.1 (`observed`, `EV-ELF-01`).
   - **`CubinAbiV7`** (`EI_OSABI = 0x33`, `EI_ABIVERSION = 0x07`, `e_flags = (sm << 16) | 0x0500 | sm`, no `.note.nv.cuinfo` required in `e_flags`) — legacy format still accepted by CUDA 13.1 tools (`observed`, `EV-ELF-05`).
3. **`NvDriverCompatibility`:** Runtime driver API version returned by `cuDriverGetVersion()`. That call reports the *maximum CUDA API version supported by the installed driver*, not which toolkit produced an executable.
4. **`NvDeviceCapabilities`:** Runtime device properties (`COMPUTE_CAPABILITY_MAJOR/MINOR`, `WARP_SIZE = 32`, `MAX_THREADS_PER_BLOCK`, `MAX_SHARED_MEMORY_PER_BLOCK`, `MULTIPROCESSOR_COUNT`).
5. **`NvQualification`:** Explicit fail-closed matrix of experimentally qualified `(NvTarget, NvCubinAbi, driver_version_range, dispatch_path)` tuples. Because NVIDIA excludes hand-generated binaries from official binary-compatibility guarantees, only entries confirmed on hardware may be marked qualified.

---

## 2. Complete `NvLaunchAbi` Contract (`NV-R03`)

Both live dispatch implementations — stock Linux `libcuda.so` (`cuModuleLoadData` + `cuLaunchKernel`) and direct macOS QMD/GPFIFO dispatch (`fabiGPU` AD104) — MUST establish all nine launch-time state components below before shader execution begins.

### 2.1 Driver-Populated Constant Bank 0 (`c[0x0]`) Map (`EV-ABI-01`, `observed`)

100% identical across `sm_89` and `sm_80`:

| `c[0x0]` Offset | Size | Type | Meaning | Required for `NV04` bring-up? |
|---|---:|---|---|---|
| `0x000` | 4 B | `u32` | `blockDim.x` (`%ntid.x`) | Yes (for general index `ctaid.x * ntid.x + tid.x`) |
| `0x004` | 4 B | `u32` | `blockDim.y` (`%ntid.y`) | Yes (set to `1` for 1D) |
| `0x008` | 4 B | `u32` | `blockDim.z` (`%ntid.z`) | Yes (set to `1` for 1D) |
| `0x00c` | 4 B | `u32` | `gridDim.x` (`%nctaid.x`) | Yes |
| `0x010` | 4 B | `u32` | `gridDim.y` (`%nctaid.y`) | Yes (set to `1` for 1D) |
| `0x014` | 4 B | `u32` | `gridDim.z` (`%nctaid.z`) | Yes (set to `1` for 1D) |
| `0x018..0x01f` | 8 B | `u64` | Shared-memory generic aperture base (`cvta.shared`) | Only if generic shared pointers used |
| `0x020..0x027` | 8 B | `u64` | Local-memory generic aperture base (`cvta.local`) | Only if generic local pointers used |
| `0x028` | 4 B | `u32` | Initial per-thread local stack pointer (`R1`) | Yes if prologue executes `MOV R1, c[0x0][0x28]` |
| `0x02c` | 4 B | `u32` | Dynamic shared-memory byte size (`%dynamic_smem_size`) | Only if dynamic shared memory used |
| `0x030..0x037` | 8 B | `u64` | 64-bit `%gridid` | Optional |
| `0x050..0x057` | 8 B | `u64` | `.nv.constant3` 64-bit generic base (`cvta.const`) | Only if `.nv.constant3` used |
| `0x088..0x107` | 128 B | `32 × u32` | `%envreg0..31` (stride 4 B) | Optional |
| `0x10c` | 4 B | `u32` | `%nsmid` (SM count) | Optional |
| `0x114` | 4 B | `u32` | Driver-reserved shared-memory bias subtracted from `SR_SMEMSZ` | Only if `%total_smem_size` used |
| **`0x118..0x11f`** | **8 B** | **`u64`** | **Global memory / L2 access-policy descriptor (`desc[URx]`)** | **CRITICAL — see §2.2** |
| **`0x160+`** | `CBANK_PARAM_SIZE` | User ABI | Kernel launch parameters (naturally aligned) | **Yes** |

*(Cross-architecture note: user parameter base is `0x160` on `sm_75`, `sm_80`, and `sm_89`; `0x210` on `sm_90`; `0x380` on `sm_100` — `observed`, `EV-ABI-05`.)*

### 2.2 Global Memory Descriptor Requirements (`EV-ABI-04`, `EV-ISA-10`, `observed`)

On both `sm_80` and `sm_89`, `LDG.E` (`lo[37:32]`) and `STG.E` (`hi[5:0]`) carry a 6-bit uniform register field `UR_desc`. Standard compiled kernels load an 8-byte global/L2 access-policy descriptor from `c[0x0][0x118]` via `ULDC.64 UR4, c[0x0][0x118]` at kernel entry and encode `UR_desc = 4`.

**Clean-room emitter & dispatch rule:**
- **Option A (driver-descriptor mode, matches `ptxas`):** Emit `ULDC.64 UR4, c[0x0][0x118]` in the prologue (with required fixed-latency stall before first `LDG`/`STG`) and encode `UR_desc = 4`. Requires the driver (`libcuda.so` or QMD launcher) to populate a valid 64-bit descriptor (or zero default policy) at `c[0x0][0x118]`.
- **Option B (architectural zero descriptor):** Encode `UR_desc = 63` (`URZ`) in `LDG.E`/`STG.E` and omit the prologue `ULDC.64`.
- **Forbidden:** Never encode `UR_desc = 4` (or any `UR0..UR62`) without first initializing that uniform register pair. Confirm Option A and Option B parity on physical `sm_89` silicon in `NV04` (`requires_hardware_verification`).

### 2.3 User Parameter Alignment and Packing (`EV-TLV-03`, `EV-TLV-06`, `observed`)

- Parameters begin at byte offset `0x00` relative to `c[0x0][0x160]`.
- Each parameter is aligned to its natural alignment (`u8`: 1, `u16`: 2, `u32`/`f32`: 4, `u64`/`f64`/pointer: 8). Example: `(u32, u64, u32, u64)` occupies offsets `0x00`, `0x08`, `0x10`, `0x18` (total `0x20` bytes).
- **No trailing struct rounding:** `CBANK_PARAM_SIZE` and `.nv.constant0.<entry>` `sh_size = 0x160 + CBANK_PARAM_SIZE` are exact, unrounded byte lengths (e.g., `(u32, u8)` yields `CBANK_PARAM_SIZE = 5` and `.nv.constant0` size `0x165`).
- Zero-parameter kernels (`exit`) have `.nv.constant0` size `0x160` and omit `EIATTR_PARAM_CBANK`, `EIATTR_CBANK_PARAM_SIZE`, and `EIATTR_KPARAM_INFO`.

### 2.4 Initial Register, Uniform Register, and Predicate State (`EV-ABI-01`, `EV-ABI-02`)

- **GPRs (`R0..R254`) and UGPRs (`UR0..UR62`):** Treated as **uninitialized** at kernel entry. Kernels must define every register before reading it (standard prologues initialize `R1` from `c[0x0][0x028]` only if local memory/stack is used, and `UR4:UR5` from `c[0x0][0x118]` if global descriptor mode is used). `RZ = 255` and `URZ = 63` always read as zero and discard writes.
- **Predicates (`P0..P6`, `UP0..UP6`):** Treated as **uninitialized** at entry. `PT = 7` and `UPT = 7` always read as true (`!PT = 0xf` / `!UPT = 0xf` always read as false).
- **Thread/CTA indices:** Read via `S2R` (`SR_TID.{X,Y,Z} = 0x21..0x23`, `SR_CTAID.{X,Y,Z} = 0x25..0x27`, `SR_LANEID = 0x00`), not from preloaded GPRs.
- **Note on `%nwarpid`:** Not a runtime `c[0]` or `S2R` value — `sm_89` uses compile-time constant `48` (`0x30`) while `sm_80` uses `64` (`0x40`) (`observed`, `EV-ABI-02`).

### 2.5 64-Bit Global Address Validity and Alignment (`EV-ISA-03`, `EV-ISA-10`)

- All global memory accesses use 64-bit extended addressing (`LDG.E`, `STG.E`) with an **even-aligned GPR pair** `(Raddr, Raddr+1)` (`Raddr % 2 == 0` or `RZ = 255`).
- Device pointers passed via `c[0x0][0x160+]` must be non-null (unless zero-length/predicated off), naturally aligned to the access width (`4 B` for 32-bit, `8 B` for `.64`, `16 B` for `.128`), and must not wrap the 64-bit address space across `[base, base + byte_len)`.
- 64-bit index arithmetic MUST propagate low-word carry into the upper 32 bits (`IADD3` carry-out to `P0` + `IADD3.X` carry-in from `P0`, or `IMAD.WIDE.U32`), verified with an explicit low-word wraparound carry fixture in `NV04` and `NV05`.

### 2.6 Static and Dynamic Shared Memory (`EV-SEC-01`, `EV-TLV-06`, `observed`)

- **Static shared memory:** Emits `.nv.shared.<entry>` (`SHT_NOBITS`, `sh_flags = 0x43`, `sh_info = shndx(.text.<entry>)`, `sh_size = static_bytes`, `sh_addralign = align`), adds an RW `PT_LOAD` segment (`p_flags = 0x6`, `p_filesz = 0`, `p_memsz = static_bytes`), and adds a local `STT_SECTION` symbol in `.symtab`.
- **Dynamic shared memory:** Emits `.nv.shared.<entry>` with `sh_size = 0`, `sh_addralign = 0x10`, adds an RW `PT_LOAD` with `p_memsz = 0`, adds no `.symtab` symbol, and receives runtime byte size in `c[0x0][0x02c]` (configured via `sharedMemBytes` on `cuLaunchKernel` / QMD shared-memory size field).
- For `NV04` bring-up (`exit` and `copy`), static and dynamic shared memory are both `0` and `.nv.shared.<entry>` is omitted.

### 2.7 Local Memory and Scratch Allocation (`EV-SEC-02`, `EV-TLV-06`, `observed`)

- `sm_89` and `sm_80` do **NOT** emit a `.nv.local.<entry>` section.
- Per-thread stack/local memory is declared solely via `.nv.info` records `EIATTR_FRAME_SIZE` (`0x11`) and `EIATTR_MIN_STACK_SIZE` (`0x12`), both `0` when a kernel has zero spills and zero `.local` storage.
- The driver allocates per-thread local memory and supplies the initial stack pointer in `c[0x0][0x028]`. Bring-up kernels (`NV04`) require `frame_size = 0` and `min_stack_size = 0` (zero spills).

### 2.8 Grid, Block Dimensions, and Resource Metadata (`EV-SEC-04`, `EV-SEC-05`, `EV-TLV-02`)

- Grid dimensions (`gridDim.{x,y,z}`) and CTA dimensions (`blockDim.{x,y,z}`) are passed to the launch API and mirrored into `c[0x0][0x000..0x017]`.
- Required per-kernel resource declarations:
  - Register count: declared identically in both `.nv.info` `EIATTR_REGCOUNT` (`0x2f`) AND `.text.<entry>` `sh_info[31:24]` (`SHI_REGISTERS`) on `sm_89` and `sm_80`. Minimum observed register count is `4`.
  - Barrier count: omitted when `0`; otherwise declared via `EIATTR_NUM_BARRIERS` (`0x4c`) = `max_static_barrier_id + 1` (or `16` if dynamic). `.text.<entry>` `sh_flags` stays `0x6`.
  - Optional launch bounds: `EIATTR_REQNTID` (`0x10`, `<u32 x, y, z>`), `EIATTR_MAX_THREADS` (`0x05`, `<u32 x, y, z>`), and `EIATTR_MAXREG_COUNT` (`0x1b`, default `0xff`).

### 2.9 Entry-Point Alignment and Executable Padding (`EV-TAIL-01`, `EV-TAIL-02`, `observed`)

- Every `.text.<entry>` section has `sh_addralign = 0x80` (128 bytes = 8 instructions) and starts at a `0x80`-aligned file offset; kernel entry symbol has `st_value = 0` and `st_size = sh_size(.text.<entry>)`.
- Immediately after the final `EXIT` instruction (at offset `bra_off = last_exit_off + 0x10`), emit:
  1. One 16-byte unconditional self-branch trap `BRA <self>` (`lo = 0xfffffff000007947`, `hi = 0x000fc0000383ffff`, displacement `-0x10`).
  2. Encoded SASS `NOP` instructions (`lo = 0x0000000000007918`, `hi = 0x000fc00000000000` — **never raw zero bytes**) filling to exact section size:
     `sh_size = align_up(bra_off + 0x10, 0x80) + 0x80`
     (guaranteeing 8–15 trailing `NOP` instructions, i.e., one complete 128-byte instruction-fetch skid cacheline on `sm_80` and `sm_89`).
- Minimum `.text.<entry>` size on `sm_89` and `sm_80` is `0x100` (256 bytes = 16 instructions).
