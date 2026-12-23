<p align="center">
  <img src="../assets/kir-logo.jpg" alt="KIR Open Source Logo" width="220" />
</p>

# KIR v1 — Preliminary Specification

> **Preliminary format (`kir 1`).** PTX, AIR and Native KIR share this typed SSA representation. This document describes the current implementation. The [KIR architecture proposal](kir-architecture.md) covers portable semantics, optional structured operations and the experiments required before stabilization.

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
| `shuffle <idx\|up\|down\|down_zero\|bfly>` | Warp shuffle with clamp/segment control word and explicit in-bounds predicate |
| `vote <all\|any\|uni\|ballot>` | Warp predicate vote / ballot |
| `activemask` | Bitmask of currently active warp lanes |
| `match <all>` | Warp value match (`match.any` / `match.all`) |
| `redux <kind> <signed>` | Warp synchronous reduction (`redux.sync`) |
| `matrix <op> <format>` | Cooperative warp tile load, multiply-accumulate or store (see §6.2) |
| `movmatrix` | Warp matrix transpose (`movmatrix.sync`) |
| `sample <opcode>` | Typed read from a bound RGBA32 texture |
| `surface_address <bytes>` | Bounds-checked global pointer for a 1, 4 or 16 byte surface access |
| `texture <opcode>` | Opaque bindless texture lookup preserving full PTX opcode |
| `opaque <opcode> <space\|->` | Opaque target-specific instruction (e.g., MMA/WMMA/LDMATRIX) |

For predicate operations, `true OR undef` yields true and `false AND undef`
yields false in either operand order. The known operand determines the result.
An unknown predicate that can affect the result remains undefined. Using it
to control a branch or memory access fails interpretation.

A downward shuffle returns the caller's bits when the requested lane lies
outside the segment. For an in-segment source that does not participate,
`down` returns the caller's bits and `down_zero` returns zero. The predicate
reports segment bounds in both modes. Participating sources are unchanged.
An undefined payload stays undefined when selected. The interpreter can
discard it or use the bounds predicate independently. Storing that payload
or using undefined shuffle controls remains an error.

`down_zero` is a KIR extension. PTX imports use `down`. A launch case with
`"inactive_shuffle_down": "zero"` specializes all downward shuffles in the
selected kernel before interpretation and compilation. Use this only when
the algorithm requires a zero contribution from absent lanes.

The evaluator also supports `"warp_rendezvous": "ordered"` for a single
CTA containing two equal multi-warp reduction tiles. The original KIR
executes on the CPU. The evaluator checks the control flow and observes
the reserved scratch addresses, uniform warp partials, one-hot arrival
bits, winning warps, release masks and polling lanes. Any failed check
rejects the specialization.

For this exact launch the compiled copy publishes one partial per warp.
In increasing warp order, a warp setting bit `b` observes `b - 1` before
its atomic OR. The compiler uses that value and preserves the election
and arithmetic. Two CTA barriers separate publication, combination and
consumption. This removes the private atomic handshake and polling loop.
The other two CTA barriers remain. The specialization applies only to
the checked inputs and launch geometry. It provides no general progress
guarantee for arbitrary spin loops.

The case option `"split_barrier": "collective"` checks one 16×16 CTA
without dynamic shared memory or a single 32-lane reduction warp with
256 dynamic shared bytes. The original CPU execution must
initialize the two shared words at offsets 0 and 4, synchronize and
complete two rounds of full participation and phase changes. For the
warp, each round also requires two grid synchronizations around one
lane-zero release increment and one acquire at the same address.
The counter must change from 0 to 2³¹ and back. The two slow poll sites
must remain inactive. Only phase
comparisons may consume the atomic return values. An incomplete round,
unexpected counter access or conflicting rendezvous policy rejects the case.

For that launch the compiled copy removes the redundant initialization
stores, replaces each arrival round with a full CTA barrier and uses the
completed phase for its poll. Copies complete eagerly. Differential
execution still checks the original CPU output. This option does not
cover overlapping producer and consumer groups or arbitrary phase counts.

The same opt-in accepts one partitioned 16×18 CTA with 8,264 static
shared bytes and no dynamic allocation for a single 16×16 product.
The [pipeline audit](../crates/kir/src/interp/split/pipeline.rs)
checks one producer warp, two 256-word copies, a complete async drain,
256 consumers, two distinct phase counters and disjoint output storage.
The compiled kernel joins the roles before consumption and again before
teardown. Only the single stage is used. Both CPU versions must agree on
the entire global image before Tier-1 comparison. This gives no guarantee
for pipelining across multiple tiles.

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
- **Opt-in Apple G13 Numeric Mode:** `kir` provides an opt-in G13 arithmetic mode matching Apple G13 hardware behavior (single-precision subnormal flush-before-rounding, half-precision subnormal preservation, canonical quiet NaNs, and G13 saturation/signed-zero rules) so `agx-codegen` silicon outputs can be verified bit-for-bit against the interpreter. FP32 multiplication preserves the XOR of the operand signs for a zero product. This also applies to half products widened to FP32. An explicit FMA with a positive zero addend can instead produce positive zero.

The [logical warp fixture](kir-architecture.md#first-portability-fixture) checks the observable 32-lane partition across three workgroup shapes. Physical wave size is a separate backend property.

### 6.1 Standalone G13 bindings

These provisional conventions apply to standalone PTX evaluation and
checked Direct IOGPU batches. See the [sample fixtures](../benchmarks/cuda/check_samples.py)
for complete launch cases.

- **Parameters.** Use `{"buf":"name"}` for a global buffer or `{"bytes":[...]}` for an exact by-value payload. Launch dimensions follow the parameter words. Region kernels that exceed 31 uniform words use an indirect parameter block.
- **Interior pointers.** Use `{"buf_at":["b",4]}` for a pointer four bytes into buffer `b`. The byte offset must be an unsigned integer strictly below the buffer length. The evaluator adds it before relocation, including inside `fields`. The pointer may reference the previous word within the same allocation. Guards still surround the entire buffer.
- **By-value pointer fields.** In a PTX byte-array parameter of at least eight bytes, use `{"fields":[{"buf":"z"},{"u32":17},{"u32":5}]}` for a 16-byte payload. The CLI concatenates fields in order. Supply padding explicitly, align each buffer pointer to an eight-byte parameter offset and fill the entire declared size. Only `buf` fields receive pointer relocations. Nested fields are rejected.
- **Module arena.** The CLI binds initialized globals, 256-byte-aligned dynamic data, protected status words, constants, optional indirect parameters and optional scratch. Pointers are byte offsets from the corresponding 64-bit base. The transport validates relocations and geometry, checks globals against simulation and rejects changes to protected bytes. Batched candidates share an initial image. Persistent Native KIR sessions still require flat storage.
- **Indirect binding checks.** For indirect launches, `eval --hex` includes the packed argument bytes in `bindings.param_hex`. It also reports `scratch_stride` per lane, `cta_stride` per block and `arena_bytes` for the whole allocation. `--require-bindings` checks all four before live setup. Regenerate and review older indirect binding pins before reuse.
- **Isolated dispatch.** The allocation belongs exclusively to a single device until synchronized readback. Under this restriction the compiler can map system scope to device scope. Three words at constant base minus 12, 8 and 4 bytes provide a sequential consistency token, sticky fault flag and wide-atomic lock respectively. A trap retires the lane and sets the flag. The host rejects the dispatch before exposing output or timings. Raw binaries containing traps remain ineligible.
- **Storage.** Small private arrays occupy lane registers. Excess register pressure uses indirect parameters and private frames indexed by the full 3D grid and block coordinates. Large shared arrays and shared matrix kernels use a separate device-backed region per CTA, with device fences at synchronization. The runner caps combined scratch at 256 MiB per dispatch. Native CTA reductions reserve a word below the cooperative-groups runtime’s top KiB of shared storage. Launches that overlap reserved data fail.
- **Time.** In isolated G13 code, clock and global timer reads count KIR operations on the lane’s path, including terminators. The interpreter counts issued steps across the launch. Compare elapsed ticks only for a single converged warp. These values cannot measure hardware time.
- **Synchronization.** Uncounted block reductions and sync use barrier zero. Async copies complete eagerly. The simulator checks warp rendezvous at a common instruction. Divergent-site rendezvous and cross-workgroup progress need separate qualification. Shared `mbarrier` uses an expected count N and a counter modulo 2N. Arrival returns the previous phase. Waits test that phase against the current one. Sleep hints use bounded backoff.
- **CTA zero of a larger grid.** A case may set `"logical_grid_x":1024` with physical `"grid":[1,1,1]`. Before interpretation and compilation the evaluator binds KIR reads of `nctaid.x` to that width. The actual grid still controls scratch allocation and block indices. Use only for independent tiles with no cross-block communication. The width must be 2 through 2,147,483,647, the kernel must read it, and `grid_sync` is incompatible.
- **Cooperative grid.** Environment registers default to zero. For one CTA, `"grid_sync":"sync"` binds `envreg1` and `envreg2` to the high and low words of a dedicated zeroed eight-byte buffer named `sync` at a nonzero arena offset. The evaluator specializes both execution paths with this address. Multi-CTA bindings are rejected.
- **Arithmetic.** Masked G13 code expands binary64 arithmetic into integer operations, including single-rounding FMA and directed addition, subtraction, multiplication and division. Binary32 sine and cosine use fixed-point range reduction and FMA polynomials. They can differ from the CPU reference by a few ULP. Global relaxed f32 atomic adds retry compare-exchange with flushed subnormals. Round-toward-zero f32 addition preserves gradual underflow. Measure hardware error separately.
- **Device calls.** Static UTF-8 `vprintf` formats accept up to three `%d` fields. The runner compares message multisets and rejects overflow beyond 1,024 records. Bind a graph condition handle to a writable global `u32`. The host consumes the value and schedules graph nodes.
- **Linked calls.** The PTX frontend inlines device calls from the entry. Indirect calls select definitions matching the declared prototype. Handles start at one in module definition order, excluding declarations. Unknown or incompatible handles trap. A void scalar function with a single unconditional self-call can suspend 128 frames. Deeper recursion traps.
- **Device heap.** The 64-bit standalone ABI reserves `__kir_heap` for kernels that allocate or free. Sixteen atomic occupancy words guard sixteen 64 KiB slots. Oversize requests, exhaustion, misaligned frees, foreign pointers and double frees trap. Freeing zero is a no-op. Each evaluation starts with a fresh image.
- **Case constants.** Use `constants` to supply a declared constant symbol for one evaluation. For example, `{"constants":{"weights":{"f32":[0.25,0.5,0.25]}}}` binds a 12-byte table. Each symbol must resolve unambiguously in constant space and match the full declared size. Omitted symbols keep their module initializers. The interpreter, simulator and live dispatch use the same constant image.
- **Case globals.** Use `globals` to initialize a module symbol and `check_globals` to require its complete final contents on both execution paths. Sizes must match. For example, `{"zeros":64,"u32_at":{"3":9}}` places 9 at byte offset 12 in an otherwise zeroed buffer.

### 6.2 Cooperative matrix tiles

The dense `matrix` operations are `load.a`, `load.b`, `load.c`, `mma` and `store.d`.
All 32 lanes must participate. Memory operations use a uniform pointer and
leading dimension in elements. A, C and D are row-major and B is column-major.
The software implementation partitions rows and columns across lanes, then
uses warp exchanges to accumulate in increasing K order. Fragment layout is
internal to KIR. The arithmetic order can differ from a hardware tensor core.

| Inputs | M × N × K | Accumulator |
| --- | --- | --- |
| `f16`, `bf16` | 16 × 16 × 16 | f32 |
| `tf32` | 16 × 16 × 8 | f32 |
| `u8` | 16 × 16 × 16 | wrapping i32 |
| `f64` | 8 × 8 × 4 | f64 |

The register form `matrix mma.m16n8k16 f16` (or `bf16`) takes
`frag4.i32`, `frag2.i32` and `frag4.f32` and returns `frag4.f32`.
All 32 lanes participate in D = AB + C. Each A/B word packs two adjacent
K elements, lower K in the low half. This form preserves the
[PTX m16n8k16 register layout](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float).
For lane `l`, let `g = l / 4` and `t = l % 4` using integer division.
Word `w` and half `h` address the following elements.

| Operand | Row | Column |
| --- | --- | --- |
| A | `g + 8*(w%2)` | `2*t + h + 8*(w/2)` |
| B | `2*t + h + 8*w` | `g` |
| C, D | `g + 8*(w/2)` | `2*t + w%2` |

The interpreter accumulates in increasing K order. Hardware may group
products differently. See [AMD tile admission](amd-backend.md#cuda-tensor-core-tiles)
for the current restrictions on complete kernels.

### 6.3 Texture bindings

A texture buffer starts with four little-endian words for width, height,
depth and flags. Missing dimensions are one. The [sampler](../crates/kir/src/texture.rs)
uses tightly packed, x-major RGBA32 texels and clamp-to-edge addressing.
The case format accepts `texture.shape`, `rgba_f32` or `rgba_u32`, and optional
`coordinates` (`texel` or `normalized`) and `filter` (`point` or `linear`).
Integer channels require point filtering. Layered 2D reads use a third
integer coordinate and interpolate only within that layer. Cubemaps use
six normalized square faces ordered +X, −X, +Y, −Y, +Z, −Z with per-face
clamping. For explicit LOD, bind `mipmap` to an array of 2D float texture
specifications with successively halved dimensions. The sampler selects
the nearest level and clamps to the available range. Bindless lookup tables
store 64-bit arena offsets in the first two unsigned channels.

A writable surface uses `{"surface":{"shape":[4,1],"bytes":[1,2,3,4]}}`.
Shape counts bytes per row, rows per plane and planes. The header stores
these three words and tag `0x4b530001`. Coordinates are byte x, row y and
plane z. Misalignment or crossing a row or plane boundary traps.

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
