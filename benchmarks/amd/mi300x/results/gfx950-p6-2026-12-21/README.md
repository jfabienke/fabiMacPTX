# P6 row-major K32 inputs on CDNA4

The opt-in `PanelTransfer::RowMajor` schedule removes the host K8
permutation for FP16 and BF16 square GEMM. It takes one 16-byte aligned
buffer containing A followed by B, both row-major. The Rust helper still
allocates and copies the two matrices. An existing contiguous A+B buffer
can be used directly. Automatic selection and general PTX lowering are
unchanged. Physical MI350X results are pending.

## Host preparation on Apple M1 Ultra

| Dimension | P5 cooperative | P6 row-major | P5 time / P6 time |
|---:|---:|---:|---:|
| 512 | 268.44 µs | 21.90 µs | 12.26× |
| 1024 | 1,033.75 µs | 91.52 µs | 11.30× |
| 2048 | 4,749.90 µs | 497.67 µs | 9.54× |

[Measurements](measurements.csv) cover release builds with rustc 1.100.0.
Each table cell summarizes four per-case medians across both precisions
and tile sizes. Each case measures 11 calls to `MatrixProgram::pack_inputs`
after one warm-up, starting with resident u16 inputs. Timing includes
allocation and excludes initialization, freeing the result, transfers and
GPU execution. Prepacked weights can amortize the original cost.

## What changes on the GPU

The four waves still share panels loaded by `GLOBAL_LOAD_LDS_DWORDX4`.
A uses ordinary 64-bit LDS reads. Two `DS_READ_B64_TR_B16` reads per
B fragment gather four K values each. In each 16-lane group the simulator
maps a 4×16 halfword rectangle to one column per lane. The second read
starts 128 bytes later. See [AMD CDNA4 ISA, section 11.4](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=106)
and [AMD's transpose layout example](https://rocm.blogs.amd.com/artificial-intelligence/flashinfer-release3/README.html).
Verify this lane order on hardware before enabling automatic selection.

| Tiles per wave | Code bytes P5 → P6 | Compile µs P5 → P6 | VGPRs | LDS | Transposed / total LDS reads per wave iteration |
|---|---:|---:|---:|---:|---:|
| 2×2 | 640 → 684 | 100.5 → 108 | 48 | 8 KiB | 4 / 8 |
| 4×4 | 1,496 → 1,536 | 204 → 216 | 112 | 16 KiB | 8 / 16 |

Compile times are medians across six cases, each with 21 timed compiles
after a warm-up. They include verification. LLVM disassembly confirms
unchanged MFMA, load, barrier and wait counts within each pair. Neither
schedule spills. At 2048², the 2×2 and 4×4 variants request 512 and
256 MiB of input respectively. These counts exclude cache effects.
Row-major accesses change locality and may affect throughput.

## Validation and reproduction

[Intermediate measurements](steps.csv) record each build and HSACO digest.
The baseline and codec each produced 18 identical controls. The 2×2
schedule added six objects and 4×4 added six more. All 30 final objects
matched the isolated build. The separate P4 and P5 sweeps reproduced
all 30 and 66 prior binaries respectively.

Run from the repository root.

```sh
cargo test --release --offline -p amd-codegen --test matrix
python3 -B benchmarks/amd/mi300x/matrix.py --package --p6
```

The decoded tests compare full products at 64² and 128² for 2×2 and
128² and 256² for 4×4 against CPU sums of signed small integers. Packaging
executes the first workgroup of each large binary with a sparse permutation
and checks untouched output bytes. These exact inputs leave arbitrary
floating-point rounding unqualified. The separate general replay matched
P5 byte-for-byte at 634/634 entries and 744/744 cases per target on
gfx942 and gfx950. That replay does not exercise the opt-in schedule.

Extract `target/amd-p6/bundle.tar.xz` into an empty directory on a dedicated
MI350X host with HIP, rocBLAS and g++. Run there.

```sh
python3 -B matrix.py --live
python3 -B matrix.py --report results.json
```

The harness validates inputs, output and guards before and after timing
in forward and reverse order. It collects 15 HIP event samples after
three warm-ups per sweep. The report compares the mean of both medians
against K16 and matched P5 cooperative controls. Host packing and transfers
are excluded from kernel timing.
