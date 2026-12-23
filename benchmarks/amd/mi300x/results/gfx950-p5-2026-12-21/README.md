# P5 CDNA4 direct loads and cooperative K32 panels

**Offline result.** Two waves sharing each A or B fragment halve the
requested global input bytes at both tile sizes. This adds LDS reads,
a wait and two barriers per iteration. MI350X timings are pending.
Automatic selection still uses the previously qualified schedules.

## Matched comparison

Each wave computes an array of 16×16 tiles. Four waves per workgroup form
a 2×2 square, with a single K32 fragment per iteration. FP16 and BF16 use
FP32 accumulators. Counts below cover one 2048² product of either type.

| Schedule | Input MiB | Global loads | Loop waits | Wave barriers | LDS KiB | VGPRs | Code bytes | Compile µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2×2 wave | 1,024 | 1,048,576 | 262,144 | 0 | 0 | 48 | 492 | 80 |
| 2×2 staged via VGPRs | 1,024 | 1,048,576 | 786,432 | 524,288 | 16 | 48 | 640 | 95 |
| 2×2 direct | 1,024 | 1,048,576 | 524,288 | 524,288 | 16 | 48 | 672 | 102.5 |
| 2×2 cooperative | 512 | 524,288 | 524,288 | 524,288 | 8 | 48 | 640 | 101.5 |
| 4×4 wave | 512 | 524,288 | 65,536 | 0 | 0 | 112 | 1,244 | 169 |
| 4×4 cooperative | 256 | 262,144 | 131,072 | 131,072 | 16 | 112 | 1,496 | 201 |

[Final sweep](measurements.csv) · [Intermediate builds](steps.csv)

LLVM disassembly gives counts per loop. Multiply by K iterations and
launched waves for the totals. Requested bytes exclude output stores and
cache effects. Each product executes 1,048,576 wave MFMA instructions.
No spills were reported. Compile times summarize six per-case medians
across both precisions and N = 512, 1024, 2048. Each median covers 21
release builds after one warm-up, including verification and excluding
packing, simulation and writes to disk.

## What changed

1. **Staged.** Route wave-private data through VGPRs and LDS. This adds
   eight 64-bit LDS writes and eight reads per wave iteration.
2. **Direct.** Replace the explicit LDS writes with four
   `GLOBAL_LOAD_LDS_DWORDX4` instructions. The VGPR high-water mark stays
   fixed because MFMA still consumes the full operand bank.
3. **Guarded.** Verify distinct M0 plane bases, wait states, VMEM drain,
   M0 restoration and barrier ordering. The simulator queues direct writes
   until the wait and checks bounds, initialization and duplicate writers.
   See the [CDNA4 ISA, section 10.3](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=101)
   for the 16-byte lane stride. Only zero instruction offset is admitted.
4. **Reuse.** Each wave loads one A and one B fragment. Neighboring columns
   share A and neighboring rows share B. Four 1 KiB stripes form each plane.
5. **Tile.** The 4×4 variant loads another A/B pair. It launches only 16
   workgroups at 512² versus 64 for 2×2. Compare sizes separately.
6. **Matched.** Replace the initial horizontal wave controls with square
   placement. Only the final matched controls are used for live ratios.

## Validation and timing

Run from the repository root with LLVM tools on PATH.

```sh
cargo test --offline -p amd-codegen --test matrix
python3 -B tools/amd-isa-gen/crosscheck_llvm.py
python3 -B benchmarks/amd/mi300x/matrix.py --package --p5
```

The matrix tests compare full 128² products against an independent CPU
reference. Packaging executes the first workgroup of each large binary
with sparse exact inputs. The 30 [P4](../gfx950-p4-2026-12-21/README.md)
objects retain their original bytes. The general compiler replay matched P4 byte for byte
with 634/634 entries and 744/744 cases per target on gfx942 and gfx950.
That corpus exercises existing paths separately. These tests leave
arbitrary MFMA rounding and physical timing unqualified.

On a dedicated MI350X with HIP, rocBLAS and g++, extract
`target/amd-p5/bundle.tar.xz` into an empty directory and run there.

```sh
python3 -B matrix.py --live
python3 -B matrix.py --report results.json
```

Both sweeps verify every output byte, inputs and guards before and after
timing. The harness uses 3 warm-ups and 15 HIP event samples in each
direction. Ratios divide control time by candidate time using the mean
of the two medians. P5 rows include both K16 and same-size wave controls.
Packing and transfers are outside the timed interval. Measure occupancy
and HBM traffic separately before attributing any speedup to either.
