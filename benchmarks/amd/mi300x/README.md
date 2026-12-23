# AMD08 — MI300X and MI350X hardware qualification

Use the [single-MI350X campaign](campaign.md) for a paired replay of the
original and current compilers, all 742 corpus comparisons and structured
C0–C5 benchmarks. The offline rehearsal covers 4,748 timing records.

For [C0–C5 automatic composition](results/gfx950-composition-2026-12-21/README.md),
use `composition.py package` to export the vector-add and SAXPY comparison
suite. The two-input HIP runner emits measured-mode evidence on MI350X.
[Import and recheck persistent decisions](../../../docs/amd-auto-composition.md#persistent-decisions)
on the consuming build.

For the [744-case MI350X CUDA Samples replay](results/mi350x-corpus-corrected-2026-12-20/README.md),
use the separate corpus exporter and HIP runner. The report includes raw
measurements, mismatch details and reproduction commands.

For the [nine compiler changes](results/gfx950-optimization-2026-12-21/README.md),
use `optimization.py` and `step_suite.py` to benchmark the baseline and each
successive build on the same device.

For the [seven P1 changes](results/gfx950-p1-2026-12-21/README.md),
use the `--p1` campaign option with both tools. Its baseline is the
previous final compiler. The corpus suite targets gfx950 only.

For [P2 register allocation and memory scheduling](results/gfx950-p2-2026-12-21/README.md),
use `--p2` with both tools. Run `optimization.py --p2 --memory` after
exporting all eight builds to decode the static memory counters.
Use the [paired timing controls](results/gfx950-p2-2026-12-21/README.md#paired-timing-controls)
to compare changed fixtures separately from repeated identical workloads.

For [P3 instruction selection and scheduling](results/gfx950-p3-2026-12-21/README.md),
use `--p3` with both tools. Compare all four builds in forward and reverse
order on the same MI350X.

For [P10 uniform parameter operands](results/gfx950-p10-2026-12-21/README.md),
use `--p10` with both tools to compare four builds against the P3 control.

The AMD08 qualification runner supports `gfx942` (MI300X, default) and `gfx950` (MI350X).
Build locally with Rust and AMDGPU-enabled Clang/LLD. On the GPU host, use
Linux, Python 3 and a ROCm development image with hipcc supporting the target.

## CUDA Tensor Core tiles

Build the [PTX to MFMA](../../../docs/amd-backend.md#cuda-tensor-core-tiles)
qualification bundle from the repository root with Rust and an AMDGPU-enabled
`llvm-objdump` on PATH.

```sh
cargo test --offline -p kir-runtime --test amd_tensor
python3 -B benchmarks/amd/mi300x/tensor.py --package
```

Packaging compares 12 MI350X cases with a scalar reference, KIR interpreter
and decoded HSACO execution. It also checks for one MFMA per binary.
Extract `target/amd-tensor/bundle.tar.xz` into an empty directory on
a dedicated Linux MI350X with HIP and hipcc. Run `python3 -B tensor.py --live`
there. Each launch checks three immutable inputs, a poisoned output and
256-byte guards at both ends of all four buffers. The runner writes
`results.json` only after all 12 cases pass. This suite checks correctness
on exactly representable inputs and collects no timings.

## MI350X

The [first MI350X run](results/mi350x-gfx950-2026-12-19/README.md) passed
all 174 cases on ROCm 7.1.1. The report includes both raw runs and the
bundle manifest.

Use the [direct dispatch experiment](direct/README.md) to compare HIP streams,
HIP Graphs and two KFD fence policies. The [P1 results](results/mi350x-p1-2026-12-20/README.md)
cover the original six objects, accumulation and select. The independent
three-way HIP qualification below keeps its original six-object matrix.

The [memory and FP64 benchmark](results/mi350x-throughput-2026-12-20/README.md)
compares the P1 KIR objects with 128-bit memory controls and measures
Clang FP64 vector FMA throughput. It includes a separate packaging command.
The [P2.1 comparison](results/mi350x-p21-2026-12-20/README.md) adds native KIR
128-bit loads and stores to the same sweep.
The [P2.2–P2.5 results and reproduction steps](results/mi350x-p2-2026-12-20/README.md)
cover native FP64, scheduling, register tiling, DAXPY, a heat stencil,
DGEMM versus rocBLAS and a separate Linux CUDA Driver API smoke test.

The [P3 cooperative matrix study](results/mi350x-p3-2026-12-20/README.md)
compares shared-memory tiling, MFMA, prefetch and automatic selection
against P2 and rocBLAS. Run `python3 -B benchmarks/amd/mi300x/matrix.py --package --panels`
to build the fractional-input validation bundle.

The [P4 CDNA4 matrix sweep](results/gfx950-p4-2026-12-21/README.md)
compares matched K16 controls with K32 FP16 and BF16 schedules. Run
`python3 -B benchmarks/amd/mi300x/matrix.py --package --p4` to produce
`target/amd-p4/bundle.tar.xz` and the offline measurements.

The [P5 direct-to-LDS study](results/gfx950-p5-2026-12-21/README.md)
adds 36 matched panel cases to all 30 P4 controls. Run
`python3 -B benchmarks/amd/mi300x/matrix.py --package --p5` to produce
`target/amd-p5/bundle.tar.xz` and a CSV of disassembly counts and compile times.

The [P6 row-major study](results/gfx950-p6-2026-12-21/README.md)
pairs 12 FP16/BF16 kernels with matched P5 cooperative kernels and six
K16 controls. Run `python3 -B benchmarks/amd/mi300x/matrix.py --package --p6`.
The study records host preparation time in `target/amd-p6/measurements.csv`.
Use `target/amd-p6/bundle.tar.xz` for the separate MI350X timing run.

The [P7 pipeline study](results/gfx950-p7-2026-12-21/README.md)
adds 24 double-buffered cases to the P6 controls. Run
`python3 -B benchmarks/amd/mi300x/matrix.py --package --p7` to generate
`target/amd-p7/bundle.tar.xz` and the offline measurements.

The [P8 FP32 study](results/gfx950-p8-2026-12-21/README.md) compares
scalar, wide and packed pointwise kernels. Run
`python3 -B benchmarks/amd/mi300x/packed.py --package` to generate
`target/amd-p8/bundle.tar.xz` and offline measurements.

The [P14 matrix tuner](results/gfx950-p14-2026-12-21/README.md)
ships inside the P11 bundle. Run `python3 -B autotune.py --live --out profile.json`
on a dedicated MI350X to collect separate training and confirmation sweeps.

The [P13 pointwise fusion study](results/gfx950-p13-2026-12-21/README.md)
times complete chains with and without intermediate dispatches.
Use `python3 -B benchmarks/amd/mi300x/fusion.py --package`.

The [P12 small-format study](results/gfx950-p12-2026-12-21/README.md)
compares signed INT8 and unscaled FP8, FP6 and FP4 against FP16.
Use `python3 -B benchmarks/amd/mi300x/lowp.py --package`.

The [P11 layout study](results/gfx950-p11-2026-12-21/README.md)
compares grouped workgroups and an XOR permutation of A in LDS.
Use `python3 -B benchmarks/amd/mi300x/matrix.py --package --p11`.

The [P9 register reduction study](results/gfx950-p9-2026-12-21/README.md)
compares four wrapping sum schedules at logical width 32 and native
width 64. Run `python3 -B benchmarks/amd/mi300x/lanes.py --package` to
generate `target/amd-p9/bundle.tar.xz` and offline measurements.

From the repository root, build and verify the MI350X package.

```sh
python3 -B benchmarks/amd/mi300x/deploy_runpod.py package --target gfx950
python3 -B benchmarks/amd/mi300x/deploy_runpod.py verify-bundle target/amd08-mi350x-bundle
```

Extract `target/amd08-mi350x-bundle.tar.gz` into an empty directory on
the MI350X host. Run both stages there.

```sh
python3 -B qualify_mi300x.py --bundle . --out preflight --skip-timing &&
python3 -B qualify_mi300x.py --bundle . --out full
```

Alternatively, add `--target gfx950` to both SSH commands below. The runner
checks the target in the manifests, ELF flags, AMDHSA notes and device probe.
An architecture override cannot retarget an existing binary. Retrieve
`mi350x_qualification.json` and `mi350x_qualification.md` from each output
directory before terminating the Pod. Timing covers five kernels, three
implementations and four sizes. Exit is a correctness test only.

## Contents

| File | Role |
|---|---|
| `hip_runtime.py` | Guarded `libamdhip64.so` `ctypes` driver (ABI-stable C entry points only), 256-byte `0xa5` pre/post canaries, `0x5a` output poison init, input immutability checks, repeated load/unload lifecycle, and correctness-gated HIP event timing |
| `hip_probe.cpp` | Host-compiled ROCm helper querying `hipDeviceProp_t` and `hipFuncGetAttribute` against the host's exact installed `<hip/hip_runtime.h>` headers |
| `hip_ref_kernels.hip` | Separately written HIP C++ reference kernels (`__shfl_xor` / `__shfl`) compiled on-pod with `hipcc --genco` for 3-way validation (Native Rust vs. Clang+LLD control vs. HIP C++) |
| `qualify_mi300x.py` | Qualification driver executing all 6 native kernels across 7 wave patterns (`lane_id` checking `496`/`1520`/`2016`, `impulse_lane_{0,31,32,63}`, `wraparound_w05`, `random_seeded`), scale sweep (`256` to `16,777,216` elements), rotated benchmark order, and JSON + Markdown reports |
| `deploy_runpod.py` | Local packager (`package`), SHA-256/ELF bundle verifier (`verify-bundle`), and automated SSH/SCP deployment + result downloader (`run`) |
| `test_mi300x_qualify.py` | Exhaustive offline unit tests using `MockHipBackend` covering compatibility gating, guard/input/output corruption detection, cleanup error preservation, and bundle verification |

## Offline Checks (macOS / Linux without GPU)

```sh
# 1. Run AMD08 offline unit tests (MockHipBackend + bundle verification)
python3 -B -m unittest discover -s benchmarks/amd/mi300x -p 'test_*.py' -v

# 2. Build & verify a self-contained MI300X qualification bundle locally
python3 -B benchmarks/amd/mi300x/deploy_runpod.py package \
  --bundle-dir /tmp/amd08-bundle \
  --tarball /tmp/amd08-mi300x-bundle.tar.gz
python3 -B benchmarks/amd/mi300x/deploy_runpod.py verify-bundle /tmp/amd08-bundle
```

## Live MI300X Qualification (RunPod / Remote Linux ROCm)

Recommended two-stage campaign (each invocation creates a unique preserved `run-<timestamp>`
directory on the pod and updates a `latest` symlink so interrupted downloads never lose evidence):

```sh
# Stage 1: Guarded correctness pre-flight across all 18 implementations (6 native + 6 Clang + 6 HIP)
# Reports CORRECTNESS_ONLY_PASS only when all 18/18 implementations pass every guarded pattern.
python3 -B benchmarks/amd/mi300x/deploy_runpod.py run \
  --ssh root@<pod-host> \
  --port <pod-ssh-port> \
  --identity ~/.ssh/id_ed25519 \
  --skip-timing \
  --out target/amd08-preflight

# Stage 2: Full qualification + scale sweep (256 -> 16,777,216) + 3-way speedup ratios
# Reports QUALIFIED_PASS only when all 18/18 implementations, full benchmarks, and ratios pass.
python3 -B benchmarks/amd/mi300x/deploy_runpod.py run \
  --ssh root@<pod-host> \
  --port <pod-ssh-port> \
  --identity ~/.ssh/id_ed25519 \
  --out target/amd08-results
```

Or manually on the MI300X host after unpacking `amd08-mi300x-bundle.tar.gz`:

```sh
python3 -B qualify_mi300x.py --bundle . --out results
```
