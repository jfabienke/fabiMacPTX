# Wave64 portability report

For native AMD code generation and decoded execution across the pinned
CUDA Samples suite, see the [offline coverage guide](../../docs/amd-cuda-coverage.md).
Use [corpus.py](corpus.py) for all launches and [coverage.py](coverage.py)
for the general compiler and reduction controls.

The [CUDA replay](../cuda/README.md#offline-wave64-comparison) measures
W01–W04 and W09–W11. W05–W08 use a separate Native KIR program so that the requested
group width is explicit. They add no CUDA coverage claims.

## W05 — Width selection

The [structured sum](../../crates/kir/src/builder/subgroup.rs) broadcasts a
wrapping unsigned 32-bit sum. `Logical32` fixes the group width. `Native`
chooses the target width. The planner requires a one-dimensional workgroup
of complete waves. Existing PTX, AIR and `kir 1` collectives keep their
original logical width.

All three reference expansions agreed across KIR, the wave64 simulator
and strict O2 G13 simulation on two 128-thread workgroups. Every 32nd input
is `u32::MAX` to exercise wraparound. Width 64 joins two 32-lane sums through
shared memory and one workgroup barrier. The independent host calculation
checks each output and verifies input preservation.

## W06 — Linked AMD objects

The [Clang adapter](../../crates/kir-runtime/src/cross.rs) specializes the
same sum plan directly. This supports a single structured operation.
It does not translate arbitrary KIR modules to AMD instructions.

From the repository root, use AMD-enabled Clang, `ld.lld`, `llvm-readelf`
and `llvm-objdump` on the path. Set `KIR_CLANG` to override Clang.

```sh
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/amd/check_sum.py
```

The [runner](check_sum.py) generates reference kernels and six objects,
links with unresolved symbols forbidden, then inspects each ELF entry,
descriptor, target, physical wave size, workgroup shape and two 64-bit
buffer arguments. Outputs and disassemblies are under `target/amd-sum/`.
All six objects passed offline checks using Clang 23.1.5.

## W07 — Hardware verification pending

The development Mac has an Apple M1 Ultra. The [HIP runner](hip_sum.py)
has not run against ROCm hardware. On a matching Linux ROCm device, select
device zero and run the corresponding command.

```sh
python3 -B benchmarks/amd/check_sum.py --hip gfx1100
python3 -B benchmarks/amd/check_sum.py --hip gfx90a
```

Each command builds all three plans and dispatches only the requested
architecture through [HIP module launch](https://rocm.docs.amd.com/projects/HIP/en/latest/doxygen/html/group___execution.html).
It checks both buffers and 256-byte guards on each end against the W05
fixture before and after timing. Hardware evidence requires both schedules
to pass for each plan. An absent `hardware_target` value means offline only.

## W08 — Static optimization results

The baseline reads every lane. The butterfly exchanges values at XOR
distances 1, 2, 4, 8 and 16. Native wave64 then combines the two half sums.
The [recorded results](sum-results.json) measure the `kir_main` symbol and
register metadata for the same dispatch and Clang `-O2` settings.

| Target | Logical width | Kernel bytes, baseline → butterfly | Scalar registers | Vector registers |
|---|---:|---:|---:|---:|
| gfx1100 | 32 | 488 → 216 | 18 → 18 | 4 → 6 |
| gfx90a | 32 | 860 → 192 | 62 → 11 | 6 → 6 |
| gfx90a | 64 | 848 → 216 | 70 → 11 | 4 → 6 |

No object reported a spill. Smaller code alone cannot establish speedup.
The optional HIP path reports median event time per dispatch over 21 batches
of 100 launches. This small fixture can be dominated by submission overhead.
Compare schedules within each row. Width 32 and width 64 compute different
results and should not be treated as equivalent workloads.
