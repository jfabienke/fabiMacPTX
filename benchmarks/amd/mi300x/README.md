# AMD08 — MI300X (`gfx942`) Hardware Qualification Suite

Self-contained MI300X hardware qualification and benchmarking harness for the native zero-LLVM
Rust AMD backend (`crates/amd-isa` + `crates/amd-codegen`). Runs directly on any Linux ROCm
MI300X host (such as a RunPod MI300X pod) with stock Python 3 and ROCm/HIP—**no Rust toolchain
is required on the rented GPU instance**.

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
