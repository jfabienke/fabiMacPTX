# AMDA and native KIR on AMD

Reviewed 20 December 2026 against [cleett/amda at 735b3ad](https://github.com/cleett/amda/tree/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea).
The [17 December release](https://github.com/cleett/amda/releases/tag/261217.64)
and the source snapshot have distinct revisions. The observations below refer to the source snapshot.

## Hardware follow-up

A [Linux CUDA Driver API smoke test](../benchmarks/amd/mi300x/results/mi350x-p2-2026-12-20/README.md#separate-linux-cuda-smoke-test)
ran the unchanged fabiGPU C SAXPY example on MI350X through AMDA's
`libcuda.so.1` and KFD. All 32 outputs matched. This extends the HAL
experiments below to a single embedded PTX program.

The [direct MI350X comparison](../benchmarks/amd/mi300x/results/mi350x-direct-2026-12-19/README.md)
qualified AMDA HAL dispatch of all six KIR objects. KFD won all 20 synchronized
single-launch data cases. HIP won all 20 at depth 100. This covers the HAL
and KIR-generated binaries only. AMDA's PTX frontend and CUDA shims were
outside the experiment.

The [P1 replay study](../benchmarks/amd/mi300x/results/mi350x-p1-2026-12-20/README.md)
kept system fences at host boundaries and used agent fences between ordered
dispatches. At 100 launches per wait this improved median throughput by
1.56× over system fences throughout, 1.18× over HIP streams and 1.04×
over HIP Graphs across 28 data cases. The advantage over HIP disappeared
at the largest size. The persistent worker also passed kernel switching,
buffer resizing and rejection of an unknown code object.

## Original decision

Test AMDA as a second Linux dispatch path for the existing KIR code objects.
Keep HIP as the control. This separates the effect of queue submission from
compiler quality. Preserve the KIR compiler, hazard checks and decoded ISA
simulator. No change to the KIR specification is needed for this experiment.

## Observed interoperability

I built AMDA's unmodified [ELF parser](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-elf/src/elf64.rs#L305)
and [compiler](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-compiler/src/lib.rs#L850-L925) in a temporary
directory. I used the six native and six Clang HSACOs from our
[MI350X hardware run](../benchmarks/amd/mi300x/results/mi350x-gfx950-2026-12-19/README.md).

| Offline check | Result |
|---|---|
| Parse architecture, kernel and wave size | 12/12 `gfx950`, `kir_main`, wave64 |
| Descriptor and arguments | One descriptor each, zero bytes for exit, 16 bytes for the two pointers in the others |
| Import as `Gfx950` with disk cache disabled | 12/12 returned identical HSACO bytes |
| Import the same bytes as `Gfx942` | 12/12 rejected |

The [KFD loader](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-hal/src/kfd.rs#L4997-L5124) still has to place
code, resolve symbols and patch the entry offset. The [mock device](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-hal/src/mock.rs#L2207-L2217)
interprets a private `.amda.ir` section absent from our HSACOs. The later
direct hardware runs provide the separate evidence for KFD dispatch.

## What the public claims cover

- [Runtime](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-hal/src/backend.rs) — Linux KFD, DRM render nodes,
  64-byte AQL packets and batched submission. The [Cargo lockfile](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/Cargo.lock)
  lists 11 workspace packages and no registry dependencies. Clang is needed
  for the [CUDA C++ route](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-compiler/src/clang.rs). The
  [tiered compiler](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-compiler/src/lib.rs#L599-L665) includes
  direct ISA generation and an optional external LLVM path.
- [Binary coverage](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/hardware_reports/m10a-wheel-elf-fatbin-audit.md) —
  PTX availability, supported API calls and library substitutions matter.
  The wheel audit found no PTX in several stable PyTorch releases. A selected
  nightly had 477 PTX entries across 535 fatbins. Arbitrary SASS translation
  remains outside this path.
- [Embedded bundle](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-compiler/src/aot.rs) — independently
  decompressed all 42 HSACOs and confirmed the count with AMDA's own reader.
  Seven each target `gfx942`, `gfx1100`, `gfx1103`, `gfx1151`, `gfx1200` and
  `gfx1201`. No embedded `gfx950` module was present. AOT coverage and JIT
  support are separate.
- [Hardware](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/README.md#tested-hardware) — author runs on MI300X and
  MI325X, community smoke tests on RDNA3 and Strix Halo, partial RDNA4
  results and offline-only MI350X support at the reviewed revision.
- [License](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/LICENSE) — Apache-2.0 for the public code. The
  [commercial boundary](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/OPEN_CORE.md) describes separate fleet
  modules such as inter-node RDMA. The cited 16-GPU example imposes no
  GPU-count condition in the published license.

## Interpreting throughput

The author's [MI300X measurements](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/docs/hardware_reports/gfx942-20261215-m88.md)
compare a CUDA build through AMDA with a HIP build of llama.cpp on the same
GPU. These are whole-stack comparisons. AMDA includes
[GGML kernel recognition](https://github.com/cleett/amda/blob/735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea/crates/amda-compiler/src/ggml_fingerprint.rs)
and specialized native routines. These results cannot isolate the speedup
from direct KFD or generic PTX compilation.

| Workload | AMDA / ROCm throughput |
|---|---:|
| Qwen2.5 0.5B Q4_0, decode 128 | 1.28× |
| Qwen2.5 7B Q4_0, decode 64 | 1.12× |
| Qwen2.5 7B Q4_0, prompt 128 / 512 | 0.91× / 1.19× |
| FP16 GEMM, 2048³ / 4096³ | 0.70× / 0.98× |

These ratios come from published data. The separate KIR dispatch experiment
did not reproduce the llama.cpp or GEMM measurements.

## Unmodified binaries and the AllReduce headline

The [llama.cpp run](https://github.com/cleett/amda/blob/735b3ad/docs/hardware_reports/gfx942-20261215-m88.md#L15)
used an upstream CUDA build with `GGML_CUDA_FORCE_CUBLAS=ON`. The host
executable can stay unchanged while AMDA replaces dynamic libraries and
compiles embedded PTX or dispatches its own implementation. If translation
is required and the fatbin has no PTX, the [driver](https://github.com/cleett/amda/blob/735b3ad/crates/amda-cuda/src/driver.rs#L713-L721)
maps that error to `CUDA_ERROR_NO_BINARY_FOR_GPU`.

The [eight-GPU report](https://github.com/cleett/amda/blob/735b3ad/docs/hardware_reports/gfx942-20261216-m9-hotaisle.md#L39-L55)
compares AMDA pipelined FP16 AllReduce with RCCL HIP Graph.

| Payload | AMDA sync per step | AMDA pipelined | RCCL HIP Graph | Reported ratio |
|---|---:|---:|---:|---:|
| 4 KiB | 71.34 µs | 18.97 µs | 180.1 µs | 9.5× |
| 256 KiB | 77.28 µs | 26.11 µs | 184.6 µs | 7.1× |

The [benchmark](https://github.com/cleett/amda/blob/735b3ad/examples/c_m9_nccl_bench.c#L353-L422)
queues 200 iterations before a single synchronization in the pipelined
case. Its error column reuses the check from one earlier replay on rank 3
over at most 4,096 elements. I could not verify an equivalent RCCL queue
depth from the published material. Reproduce both synchronization modes
on each stack and check all ranks after timing before drawing conclusions
about single-operation latency or pipelined correctness.

## Original experimental plan

1. Use a separate Linux test executable with the pinned AMDA HAL. Supply
   our six verified HSACOs directly. Check the actual GPU and feature flags
   against each artifact before dispatch.
2. On the same MI350X run exit, copy, then the four subgroup sums through
   both HIP and KFD. Require identical results, preserved inputs, intact
   256-byte guards and successful cleanup before timing.
3. Compare equivalent Rust host loops with identical geometry and buffers.
   Separate module load, first launch, warm single launch and graph batches
   of 1, 10 and 100. Report host enqueue, synchronized wall time and device
   timing separately. The existing Python HIP loop is a correctness baseline.
4. Only then change the compiler or substitute tuned kernels. Record every
   dispatch as generic PTX, specialized kernel, cached object or unsupported.
   This keeps compatibility coverage distinct from peak throughput.

## Reproduce the offline import

Use a separate checkout at the pinned revision. Set `AMDA` to its absolute
path. From the fabiMacPTX root, build the [MI350X package](../benchmarks/amd/mi300x/README.md#mi350x)
and run the following in a shell with Rust installed.

```sh
set -e
test "$(git -C "$AMDA" rev-parse HEAD)" = 735b3ad39c6366e560c3ebf0a3c1a6c7b2b01fea
out=$(mktemp -d)
rustc --edition 2021 --crate-name amda_elf --crate-type rlib \
  "$AMDA/crates/amda-elf/src/lib.rs" -o "$out/libamda_elf.rlib"
rustc --edition 2021 --crate-name amda_compiler --crate-type rlib \
  --extern amda_elf="$out/libamda_elf.rlib" \
  "$AMDA/crates/amda-compiler/src/lib.rs" -o "$out/libamda_compiler.rlib"
rustc --edition 2021 -L "$out" --extern amda_elf="$out/libamda_elf.rlib" \
  --extern amda_compiler="$out/libamda_compiler.rlib" -o "$out/check" - <<'RS'
use amda_elf::IsaTarget::{Gfx942, Gfx950};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let compiler = amda_compiler::Compiler::with_cache_dir(None);
    let paths = std::env::args().skip(1);
    assert_eq!(paths.len(), 12);
    for path in paths {
        let bytes = std::fs::read(&path)?;
        let image = amda_elf::parse_hsaco(&bytes)?;
        assert_eq!(image.isa, Gfx950);
        assert_eq!(image.kernel_descriptors.len(), 1);
        assert_eq!(image.kernels.len(), 1);
        let kernel = &image.kernels[0];
        assert_eq!(kernel.name, "kir_main");
        assert_eq!(kernel.wavefront_size, 64);
        let count = if path.ends_with("/exit_gfx950.hsaco") { 0 } else { 2 };
        assert_eq!(kernel.args.len(), count);
        assert_eq!(kernel.kernarg_segment_size as usize, 8 * count);
        let imported = compiler.compile_module_artifact(&bytes, Gfx950)?;
        assert_eq!(imported.hsaco, bytes);
        assert!(compiler.compile_module_artifact(&bytes, Gfx942).is_err());
        println!("PASS {path}");
    }
    Ok(())
}
RS
"$out/check" target/amd08-mi350x-bundle/native/*.hsaco \
  target/amd08-mi350x-bundle/controls/*.hsaco
```
