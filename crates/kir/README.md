<p align="center">
  <img src="../../assets/kir-logo.jpg" alt="KIR Open Source Logo" width="220" />
</p>

# `kir` — Kernel IR & PTX Lowering

`kir` is a zero-dependency Rust crate for parsing NVIDIA PTX into a typed SSA kernel IR (KIR),
verifying invariants, round-tripping textual IR, and executing kernels on a deterministic CPU
interpreter (including IEEE-754 softfloat).

## Usage

```sh
cargo test -p kir
cargo clippy -p kir --all-targets -- -D warnings
```

Optional local corpus scans (ignored by default):

```sh
KIR_PTX_CORPUS_DIR=/path/to/ptx cargo test -p kir --test corpus -- --ignored
KIR_LLAMA_PTX_DIR=/path/to/llama-ptx cargo test -p kir --test llama -- --ignored --nocapture
cargo run --release -p kir --bin kir-corpus -- /path/to/ptx-dir
```

## IR and execution

A module contains named kernels with typed kernel parameters, static storage, and a CFG.
Block arguments carry SSA φ values. The verifier checks SSA uniqueness and dominance, edge
arity and types, parameter ranges, static data layouts, and operation signatures. Explicit
uniformity annotations are available on definitions. The PTX adapter leaves uniformity
unknown and converts guarded instructions to branches before computing the register values
needed on each edge.

The versioned printer and parser are available through `Module::to_string` and
`str::parse::<Module>()`. For example:

```text
kir 1
kernel write_id 0 0 0
block ^0
  %0:i32 = special tid.x
  %1:i32 = const 0x4
  %2:i32 = alu mul false false rne false false %0 %1
  %3:ptr.global = address %2
  = store gpu relaxed %3 %0
  ret
end
```

The three kernel-header sizes are static shared, per-thread local, and parameter bytes. A
`param` line gives a name, type, byte offset, and byte size. A `data` line gives a state space,
name, offset, size, alignment, and initial bytes as hex or `-` for zero initialization.
The memory operation's pointer type records its address space. `static_memory` initializes
referenced globals and constants once. Keep the same global byte buffer across launches for
persistent device memory. Scalar launch arguments can be packed with `pack_params`. Supply raw
parameter bytes for aggregates. Input addresses are offsets into the interpreter's buffers.

The scheduler runs three-dimensional CTAs and partitions each into 32-lane warps using
x-fastest thread order. It splits divergent paths and normally rejoins them at the immediate
postdominator. Where join holds would stall a rendezvous, it can let a waiting path advance.
`activemask` observes the issued path. Warp barriers with the same member mask rendezvous
across divergent sites, following the PTX rule for sm_70 and later. Other
masked warp collectives still rendezvous at the same instruction. Shuffles carry the PTX
clamp and segment control word, with an explicit result predicate. CTA barriers track IDs,
participant counts, and predicate reductions. Shared memory belongs to each CTA and local
memory to each thread. [PTX warp barrier semantics][warp-sync]

[warp-sync]: https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar-warp-sync

Loads, stores, atomics, and fences carry scope and ordering. The interpreter issues CTAs and
memory operations in one deterministic sequentially consistent order. It supports bitwise
CAS, integer RMW and reductions, scalar float add, and packed half/bfloat add. Software
arithmetic rounds exact binary significands for f16, bf16, f32, and f64, including a single
rounding after FMA. RNE, RZ, RM, RP, signed zero, subnormal handling, FTZ, and saturation are
covered by fixtures and hand-written tests.

## Validation

| Check | Result |
| --- | ---: |
| FS6 synchronization, warp topology, shuffle, vote, match, and redux | 50 cases, 9,414 defined output cells matched |
| FS6 conversion and arithmetic | 1,512 rows matched bit for bit |
| FS6 shared and global atomics | 132 shared and 60 global rows matched, including final state and old-value multisets |
| FS6 64-bit update-only min/max | 1 row matched |
| FS6 memory-order litmus | One sequentially consistent outcome within the PTX mask for each of 96 rows |
| Hand-written PTX | SAXPY, shuffle reduction, 2D shared transpose, shared atomic histogram, predicated loop, directed f16/f32 arithmetic, and conversion cases |
| Additional regressions | Named rendezvous across divergent paths, unmatched warp participants, async-copy groups and zero fill, static data across launches, opaque fragments, and verifier errors |

The FS6 harness wraps the PTX reference fragments in launches and reads the JSON oracles directly.
It skips only the JSON `null` cells for undefined shuffle sources. The legacy reduction case
uses an explicit `redux.sync` to reproduce the intended warp sum. The original implicit
shared-memory schedule has undefined behavior under independent thread scheduling.

### Round 2 corpus

The scanner counts a kernel definition as lowered when every instruction has a KIR representation
and the kernel passes verification. Matrix fragments and textures can satisfy that criterion as
opaque instructions. CPU execution is measured by the separate oracle and kernel tests. Each
failed entry contributes one first-unsupported full opcode, or an adapter error when the
adapter cannot identify the opcode. See [`docs/kir-spec.md`](../../docs/kir-spec.md) for the
preliminary KIR v1 specification.

| Corpus | PTX modules | Baseline lowered | Round 2 lowered | Round 2 entries with opaque instructions |
| --- | ---: | ---: | ---: | ---: |
| llama-faithful | 149 | 5,122 / 8,033 | 6,132 / 8,033 | 1,952 |
| CUTLASS | 167 | 530 / 1,118 | 715 / 1,118 | 111 |
| CUDA-samples | 136 | 494 / 634 | 600 / 634 | 67 |

Both reported scans used the AST adapter. During a transient sibling frontend compile failure,
the text adapter was used for intermediate work. The baseline CUTLASS scan included eight
entries from one AST-rejected module in its total, using the text adapter for that denominator.
The final AST scan had zero module or entry adapter failures. The final CUDA-samples combined
FS5 tier-1 subset lowered 12 of 12 entries and its CUDA-samples tier-1 subset lowered 23 of 23
entries. The extracted-kernel test also verified and round-tripped seven CUDA-samples entries.

#### Baseline first-unsupported histogram

| Full opcode or adapter error | llama-faithful | CUTLASS | CUDA-samples |
| --- | ---: | ---: | ---: |
| `st.param.b64` | 1890 | 383 | 20 |
| `bfi.b32` | 257 | 99 | 4 |
| `tanh.approx.f32` | 286 | — | — |
| `lg2.approx.ftz.f32` | 258 | — | — |
| `cp.async.cg.shared.global.L2::128B` | 98 | 1 | — |
| `cp.async.cg.shared.global.L2::64B` | 52 | — | — |
| entry rejected by input adapter | — | 34 | — |
| `sin.approx.f32` | — | 31 | 2 |
| `tex.2d.v4.f32.f32` | — | — | 29 |
| `cp.async.cg.shared.global.L2::256B` | 24 | — | — |
| `mov.u32` | 7 | — | 16 |
| `nanosleep.u32` | 5 | 6 | 11 |
| `bfi.b64` | 8 | — | 9 |
| `bmsk.clamp.b32` | 10 | — | 6 |
| `bfind.shiftamt.u32` | — | — | 9 |
| `sin.approx.ftz.f32` | 9 | — | — |
| `tex.2d.v4.u32.f32` | — | — | 9 |
| module rejected by input adapter | — | 8 | — |
| `cvt.rn.satfinite.e5m2x2.f32` | — | 8 | — |
| `cvt.rn.f16x2.e5m2x2` | — | 7 | — |
| `cos.approx.ftz.f32` | 6 | — | — |
| `mov.u64` | 1 | — | 5 |
| `tex.3d.v4.f32.f32` | — | — | 6 |
| `set.eq.f32.f32` | — | 5 | — |
| `tex.1d.v4.f32.s32` | — | — | 4 |
| `cp.async.ca.shared.global.L2::128B` | — | 3 | — |
| `lg2.approx.f32` | — | — | 2 |
| `set.lt.f32.f32` | — | 2 | — |
| `tex.1d.v4.f32.f32` | — | — | 2 |
| `bfind.u32` | — | — | 1 |
| `mbarrier.init.shared.b64` | — | — | 1 |
| `redux.sync.max.NaN.f32` | — | 1 | — |
| `suld.b.2d.b8.trap` | — | — | 1 |
| `sust.b.2d.b32.trap` | — | — | 1 |
| `tex.a2d.v4.f32.f32` | — | — | 1 |
| `tex.cube.v4.f32.f32` | — | — | 1 |

#### Round 2 first-unsupported histogram

| Full opcode or adapter error | llama-faithful | CUTLASS | CUDA-samples |
| --- | ---: | ---: | ---: |
| `call.uni` | 1901 | 397 | 17 |
| `call` | — | — | 5 |
| `fma.rn.f16x2.relu` | — | 3 | — |
| `mbarrier.init.shared.b64` | — | — | 3 |
| `mov.u64` | — | — | 2 |
| `set.eq.f16x2.f16x2` | — | 2 | — |
| `lop3.b32` | — | 1 | — |
| `suld.b.2d.b8.trap` | — | — | 1 |
| `sust.b.1d.v4.b32.trap` | — | — | 1 |
| `sust.b.2d.b32.trap` | — | — | 1 |
| `sust.b.2d.v4.b8.trap` | — | — | 1 |
| `sust.b.3d.b8.trap` | — | — | 1 |
| `sust.b.a2d.v4.b32.trap` | — | — | 1 |
| `vabsdiff4.u32.u32.u32.add` | — | — | 1 |

In llama-faithful, the 1,901 `call.uni` failures targeted `vprintf` (1,882) and
`__assertfail` (19). In CUTLASS, the 397 targeted `__assertfail` (334) and `vprintf` (63).
The new `st.param` lowering reaches these calls after writing their per-thread arguments.
Device calls and function-symbol addresses still require linking and execution support.

CUDA-samples had 53 successfully lowered entries with opaque textures. Per-opcode counts can
overlap because an entry may use more than one texture form.

| Opaque texture opcode | Entries |
| --- | ---: |
| `tex.2d.v4.f32.f32` | 32 |
| `tex.1d.v4.f32.s32` | 7 |
| `tex.2d.v4.u32.f32` | 6 |
| `tex.3d.v4.f32.f32` | 5 |
| `tex.1d.v4.u32.s32` | 3 |
| `tex.a2d.v4.f32.f32` | 3 |
| `tex.1d.v4.f32.f32` | 2 |
| `tex.cube.v4.f32.f32` | 1 |
| `tex.level.2d.v4.f32.f32` | 1 |

### llama-faithful CPU execution

The test launches the original sm_89 PTX against deterministic buffers. It exercises broadcast
strides, a strided scale input, repeated row gathers, a two-warp argmax, and a one-warp RMS
normalization. Its Rust references use the kernels' C++ semantics. The full mangled entry names,
argument packing, and launch dimensions are in [tests/llama.rs](tests/llama.rs).

| ggml-cuda source and specialization | Output cells | Different bits | Max ULP | Test limit |
| --- | ---: | ---: | ---: | ---: |
| `binbcast.cu` — `k_bin_bcast<op_add, float, …>` | 13 | 0 | 0 | 0 |
| `binbcast.cu` — `k_bin_bcast<op_mul, float, …>` | 13 | 0 | 0 | 0 |
| `scale.cu` — `scale_f32<float>` | 6 | 0 | 0 | 0 |
| `unary.cu` — `unary_op_kernel<op_silu, float>` | 13 | 5 | 2 | 4 |
| `unary.cu` — `unary_op_kernel<op_neg, float>` | 13 | 0 | 0 | 0 |
| `unary.cu` — `unary_op_kernel<op_sin, float>` | 13 | 0 | 0 | 2 |
| `unary.cu` — `unary_op_kernel<op_log, float>` | 9 | 1 | 1 | 2 |
| `cpy.cu` — `cpy_scalar_contiguous<__half, float>` | 7 | 0 | 0 | 0 |
| `getrows.cu` — `k_get_rows_float<float, float>` | 15 | 0 | 0 | 0 |
| `argmax.cu` — `argmax_f32` | 2 | 0 | — | exact integer |
| `norm.cu` — unfused `rms_norm_f32<float, 32, 1, true>` | 28 | 4 | 1 | 3 |

Eight kernels matched bit for bit. All 11 met their test limits over 132 output cells, with
122 exact. All 10 differing cells matched when the CPU reference followed PTX's evaluation
order. SiLU rounds the base-2 exponent before `ex2.approx`, log uses `lg2.approx` followed by
multiplication by ln(2), and RMS norm rounds the reciprocal square root before multiplying each
element. These observed differences come from arithmetic and approximation choices in the
compiled kernels.

### CPU model and remaining gaps

- Entry argument loads support symbols and register-based offsets. Body-local call parameters
  use per-thread storage with bounds checks for named objects. The CPU also handles CTA
  arrive/wait, legacy and masked vote, 16-bit CAS, existing reductions and `selp`, funnel shifts,
  bit-field instructions, NaN-propagating min/max, and register-matrix transpose.
- Clock reads use simulated issue counts. The model exposes one SM and zero-filled driver
  environment registers. `nanosleep` executes without a wall-clock delay. Access to NVIDIA's
  reserved shared-memory registers produces a CPU execution diagnostic.
- Bindless texture lookup preserves the full opcode, handle, coordinates, result lanes, and any
  explicit mip level. Issuing it on the CPU produces an opaque-operation diagnostic, as for
  MMA, WMMA, and LDMATRIX. Surfaces, mbarriers, and device function linking remain gaps.
- The scheduler samples one memory interleaving and updates packed atomics as a unit.
  Asynchronous copies become visible on their issuing lane's wait. Generic shared, local, and
  constant pointers use interpreter tags and require 64-bit storage.

### Approximate floating point

KIR evaluates `lg2`, `sin`, `cos`, `tanh`, `ex2`, and `rsqrt` in host binary64 and rounds
to the result format. For ordinary finite f32 inputs, this targets the correctly rounded
mathematical value to within one ULP on the host. `rcp.approx.f32` and `sqrt.approx.f32` use the
software arithmetic's round-to-nearest result. The model applies sign-preserving FTZ to inputs
and outputs where PTX requests it. Host math and GPU SFUs can produce different bits.

NVIDIA specifies one ULP for `rcp.approx.f32` and two ULP for `ex2.approx.f32`. The documented
relative errors are 2⁻²³ for `sqrt.approx.f32` and 2⁻²²·⁹ for `rsqrt.approx.f32` on positive
finite inputs. `lg2.approx.f32` has a 2⁻²² absolute bound on (0.5, 2) and a 2⁻²² relative bound
elsewhere on positive finite inputs. Sine and cosine use input-range-dependent absolute bounds,
so the ULP distance near zeros can exceed the llama checkpoint's finite-input test limits.
These are ISA bounds. This study compared against Rust CPU references.
[NVIDIA PTX ISA floating-point instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions)
