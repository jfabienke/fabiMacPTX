<p align="center">
  <img src="../assets/kir-logo.jpg" alt="KIR Open Source Logo" width="220" />
</p>

# KIR v1 — Preliminary Specification

> **Status:** Preliminary (`kir 1`). KIR is the typed SSA kernel intermediate representation used by `fabiMacPTX` between NVIDIA PTX ingestion (`crates/kir`) and Apple Silicon code generation (`crates/agx-codegen`). The textual format, verifier invariants, and execution model below match the current implementation in `crates/kir/src/{ir,text,verify,interp,softfloat}.rs` and may evolve as new GPU targets and kernel features are added.

---

## 1. Design Goals

- **Explicit GPU semantics:** Every memory operation carries its address space, scope, and memory ordering; every floating-point operation carries its rounding mode, flush-to-zero (`ftz`), and saturation (`sat`) flags; every warp and CTA collective is a first-class operation.
- **Strict SSA with block arguments:** Control-flow joins pass values via typed block parameters rather than `phi` nodes, simplifying dominance verification and backend lowering.
- **Versioned round-trip text format:** Every valid `Module` prints deterministically (`Module::to_string`) and parses back bijectively (`str::parse::<Module>()`).
- **Executable reference semantics:** The crate ships a deterministic CPU interpreter (`kir::interp`) with IEEE-754 softfloat and an opt-in Apple G13 numeric mode so compiler backends can be cross-checked bit-for-bit against KIR before touching hardware.

---

## 2. Module & Kernel Structure

A KIR v1 textual module begins with the version header `kir 1`, followed by zero or more `kernel ... end` definitions:

```text
kir 1
kernel <name> <shared_bytes> <local_bytes> <param_bytes>
  [param <name> <type> <offset> <size>]*
  [data <space> <name> <offset> <size> <alignment> <hex|->]*
  block ^0
    [ <def>* = <op> <arg>* ]*
    <terminator>
  [block ^<n> [<def>*]
    ...]*
end
```

### Header & Storage Declarations
- **`kernel <name> <shared> <local> <param>`:** Declares a kernel entry point and its static byte budgets for CTA shared memory (`shared`), per-thread local memory (`local`), and parameter buffer (`param`). Kernel names must be unique within a module and contain no whitespace.
- **`param <name> <type> <offset> <size>`:** Declares a kernel argument located at byte `[offset, offset + size)` inside the `param` address space. Parameters must be non-empty, non-overlapping, have valid memory types, and fit within `<param_bytes>`.
- **`data <space> <name> <offset> <size> <alignment> <hex|->`:** Declares static module storage in `global` or `const` space. `alignment` must be a power of two dividing `offset`; initial contents are encoded as lowercase hexadecimal bytes or `-` for zero initialization. Across all kernels in a module, static objects with the same name must be identical and distinct objects in the same space must not overlap.

### Blocks, SSA Definitions, and Terminators
- Block indices are sequential `^0`, `^1`, ... where `^0` is the entry block (which must take zero block arguments).
- An SSA definition has the syntax `%<id>:<type>[:<uniformity>]`. When `uniformity` is `unknown`, the `:unknown` suffix is omitted.
- Every block ends with exactly one terminator:
  - `ret` — returns from the kernel for the active lane(s).
  - `unreachable` — marks an unreachable control-flow path.
  - `br ^<target> [%<arg>...]` — unconditional branch supplying target block arguments.
  - `cond %<pred> ^<yes> [%<arg>...] | ^<no> [%<arg>...]` — conditional branch on a `pred` value.

---

## 3. Type System & Address Spaces

### Scalar Types
| Token | Bits | Category |
|---|---:|---|
| `pred` | 1 | Predicate / boolean |
| `i8`, `i16`, `i32`, `i64` | 8, 16, 32, 64 | Bit-vector / integer (signedness is carried per op) |
| `f16` | 16 | IEEE-754 binary16 |
| `bf16` | 16 | bfloat16 (1 sign, 8 exp, 7 frac) |
| `f32` | 32 | IEEE-754 binary32 |
| `f64` | 64 | IEEE-754 binary64 |

### Composite, Pointer, and Fragment Types
| Syntax | Meaning |
|---|---|
| `v<N>.<scalar>` | Packed vector of `N` scalar elements (e.g., `v2.f16`, `v4.f32`) |
| `ptr.<space>` | 64-bit pointer tagged with an explicit address space |
| `frag<N>.<scalar>` | Opaque per-lane register fragment (used for MMA/WMMA lowering) |

### Address Spaces (`Space`)
| Token | Semantics |
|---|---|
| `global` | Device-wide global memory |
| `shared` | CTA / threadgroup shared memory |
| `local` | Thread-private local / spill memory |
| `const` | Read-only constant memory |
| `param` | Kernel parameter / call-argument memory |
| `generic` | Generic pointer space (castable to/from concrete spaces via `spacecast` / `isspace`) |

### Uniformity Annotations
Every `Def` carries a `Uniformity` tag (`unknown`, `uniform`, `varying`):
- `unknown` (omitted in text) — uniformity not yet analyzed (default emitted by the PTX frontend).
- `uniform` — guaranteed identical across all active lanes in a warp / SIMD-group.
- `varying` — may differ across lanes.

---

## 4. Operation Vocabulary (`kir::ir::Op`)

### 4.1 Constants, Special Registers, and Misc
| Syntax | Description |
|---|---|
| `const 0x<hex>` | Typed constant bit pattern |
| `undef` | Undefined SSA value of the result type |
| `special <reg>` | Hardware/PTX special register (`tid.{x,y,z}`, `ntid.{x,y,z}`, `ctaid.{x,y,z}`, `nctaid.{x,y,z}`, `laneid`, `warpid`, `nwarpid`, `warpsize`, `lanemask_{eq,le,lt,ge,gt}`, `clock`, `clock64`, `clock_hi`, `globaltimer{,_lo,_hi}`, `smid`, `nsmid`, `gridid`, `reserved_smem_offset_*`) |
| `envreg <u8>` | Driver environment register |
| `nanosleep` | Execution sleep hint |
| `trap` | Unconditional trap |

### 4.2 Arithmetic, Comparisons, Conversions, and Packing
Floating-point controls are printed as `<round> <ftz> <sat>` where `<round> ∈ {rne, rz, rm, rp, rna}` and `<ftz>, <sat> ∈ {false, true}`.

| Syntax | Description |
|---|---|
| `alu <kind> <signed> <signed_rhs> <round> <ftz> <sat>` | Arithmetic/bitwise/math op. `<kind>`: `add`, `sub`, `mul`, `mulhi`, `mad`, `fma`, `min`, `max`, `min_nan`, `max_nan`, `div`, `rem`, `neg`, `abs`, `and`, `or`, `xor`, `not`, `shl`, `shr`, `prmt`, `dp4a`, `ex2`, `rsqrt`, `sqrt`, `popc`, `clz`, `brev`, `copysign`, `bfi`, `bfind`, `bfind_shift`, `bmsk_clamp`, `bmsk_wrap`, `lg2`, `sin`, `cos`, `tanh` |
| `cmp <kind> <signed> <ftz>` | Comparison returning `pred`. `<kind>`: `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `equ`, `neu`, `ltu`, `leu`, `gtu`, `geu`, `num`, `nan` |
| `cvt <from_signed> <to_signed> <integral> <round> <ftz> <sat>` | Numeric conversion between scalar/packed types |
| `tf32 <round>` | Round `f32` to TF32 precision |
| `unpack_e4m3`, `pack_e4m3`, `unpack_e5m2`, `pack_e5m2` | FP8 (E4M3 / E5M2) conversions |
| `bitcast`, `pack`, `extract <u8>`, `select` | Reinterpret bits, build/slice vectors, ternary predicate select |

### 4.3 Pointers, Memory, Atomics, and Async Copy
Memory attributes are printed as `<scope> <order>`:
- `<scope> ∈ {cta, cluster, gpu, sys}`
- `<order> ∈ {relaxed, acquire, release, acq_rel, sc, volatile}`

| Syntax | Description |
|---|---|
| `address` | Convert integer byte offset to `ptr.<space>` |
| `addrbits` | Extract integer address bits from `ptr.<space>` |
| `spacecast` | Cast between `ptr.generic` and a concrete address space |
| `isspace <space>` | Predicate testing whether a generic pointer belongs to `<space>` |
| `load <scope> <order>` | Typed memory load |
| `store <scope> <order>` | Typed memory store (0 results) |
| `fence <scope> <order>` | Memory fence at scope/ordering |
| `atomic <kind> <signed> <scope> <order>` | Atomic RMW (`add`, `min`, `max`, `inc`, `dec`, `and`, `or`, `xor`, `exch`, `cas`) |
| `async_copy <bytes> <full\|size\|ignore>` | Asynchronous global→shared copy (`cp.async`) |
| `async_commit`, `async_wait <n>`, `async_wait_all` | Async copy group commit and wait barriers |

### 4.4 Barriers, Warp Collectives, and Opaque Intrinsics
| Syntax | Description |
|---|---|
| `barrier <kind> <counted> <aligned>` | CTA barrier (`sync`, `arrive`, `popc`, `and`, `or`) |
| `warpbarrier` | Masked warp barrier (`bar.warp.sync`, `sm_70+` divergent-site rendezvous) |
| `shuffle <idx\|up\|down\|bfly>` | Warp shuffle with clamp/segment control word and explicit in-bounds predicate |
| `vote <all\|any\|uni\|ballot>` | Warp predicate vote / ballot |
| `activemask` | Bitmask of currently active warp lanes |
| `match <all>` | Warp value match (`match.any` / `match.all`) |
| `redux <kind> <signed>` | Warp synchronous reduction (`redux.sync`) |
| `movmatrix` | Warp matrix transpose (`movmatrix.sync`) |
| `texture <opcode>` | Opaque bindless texture lookup preserving full PTX opcode |
| `opaque <opcode> <space\|->` | Opaque target-specific instruction (e.g., MMA/WMMA/LDMATRIX) |

---

## 5. Verifier Invariants (`Module::verify` / `Kernel::verify`)

Every lowered or parsed KIR module must pass the verifier before interpretation or backend lowering:

1. **Unique names & layouts:** Kernel names are unique per module; parameter names are unique per kernel, non-overlapping, and contained in `[0, layout.param)`; static data ranges are power-of-two aligned and non-overlapping per space (`global`, `const`).
2. **Valid CFG:** Entry block `^0` exists and takes 0 arguments; every branch target is in bounds; every edge's argument count and types match the target block's parameter list.
3. **Strict SSA & Dominance:** Every `ValueId` is defined at most once; every use in a block instruction, terminator, or outgoing edge is strictly dominated by its definition.
4. **Operation Signatures:** Arity, operand types, result types, pointer address spaces, and memory/atomic type constraints match each `Op`'s exact rule.

---

## 6. Execution & Numeric Semantics

- **Concurrency model:** CTAs are 3D grids partitioned into 32-lane warps in x-fastest order. Divergent paths split and rejoin at the immediate postdominator (or advance waiting paths when needed to avoid rendezvous deadlock).
- **Warp & CTA synchronization:** `warpbarrier` follows PTX `sm_70+` independent-thread-scheduling semantics (matching member masks rendezvous across divergent program points). CTA `barrier` tracks barrier IDs, participant counts, and predicate reductions (`popc`, `and`, `or`).
- **IEEE-754 Softfloat (default):** `kir::softfloat` computes exact binary significands with a single rounding step after FMA for `f16`, `bf16`, `f32`, and `f64`, supporting `rne`/`rz`/`rm`/`rp`/`rna`, signed zero, gradual underflow, `ftz`, and `sat`.
- **Opt-in Apple G13 Numeric Mode:** `kir` provides an opt-in G13 arithmetic mode matching Apple G13 hardware behavior (single-precision subnormal flush-before-rounding, half-precision subnormal preservation, canonical quiet NaNs, and G13 saturation/signed-zero rules) so `agx-codegen` silicon outputs can be verified bit-for-bit against the interpreter.

---

## 7. Example (`saxpy` in KIR v1)

```text
kir 1
kernel saxpy 0 0 24
param n i32 0 4
param alpha f32 4 4
param x_ptr i64 8 8
param y_ptr i64 16 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i32 = load gpu relaxed %1
  %3:i64 = const 0x4
  %4:ptr.param = address %3
  %5:f32 = load gpu relaxed %4
  %6:i64 = const 0x8
  %7:ptr.param = address %6
  %8:i64 = load gpu relaxed %7
  %9:i64 = const 0x10
  %10:ptr.param = address %9
  %11:i64 = load gpu relaxed %10
  %12:i32 = special ctaid.x
  %13:i32 = special ntid.x
  %14:i32 = special tid.x
  %15:i32 = alu mad true true rne false false %12 %13 %14
  %16:pred = cmp ge true false %15 %2
  cond %16 ^2 | ^1
block ^1
  %17:i64 = cvt true true false rne false false %15
  %18:i64 = const 0x4
  %19:i64 = alu mul true true rne false false %17 %18
  %20:i64 = alu add true true rne false false %8 %19
  %21:ptr.global = address %20
  %22:f32 = load gpu relaxed %21
  %23:i64 = alu add true true rne false false %11 %19
  %24:ptr.global = address %23
  %25:f32 = load gpu relaxed %24
  %26:f32 = alu fma false false rne false false %5 %22 %25
  = store gpu relaxed %24 %26
  br ^2
block ^2
  ret
end
```
