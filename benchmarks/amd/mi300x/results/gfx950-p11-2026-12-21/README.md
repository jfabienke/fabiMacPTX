# P11 workgroup order and A panel layout

These opt-in gfx950 schedules retain P7's row-major FP16/BF16 inputs,
two K32 panels, four waves per workgroup and FP32 output.

1. `Grouped` walks a strip of up to four workgroup rows before advancing
   columns. This permutation preserves each wave's quadrant. At 2048² an
   aligned window of 16 consecutive workgroup IDs touches eight distinct
   A and B panels per K slice, down from 17. Hardware can dispatch groups
   in another order.
2. `GroupedXor` also permutes the four 16-byte chunks within each A row.
   The load and read both XOR the chunk index with the local row divided
   by four. Across 16 rows reading a common chunk, distinct starting
   addresses modulo 128 bytes rise from two to eight. Modulo 256 they
   rise from four to sixteen. The B transpose stays unchanged.

Both are locality models. Hardware cache hits, LDS bank conflicts and
execution speed remain unmeasured.

## Measurements

[Step results](steps.csv) cover 54, 66 and 78 objects. Every inherited
object kept its SHA-256. The [final sweep](measurements.csv) includes
sizes 512, 1024 and 2048. Times summarize six medians of 21 warm release
compiles on Apple M1 Ultra.

| Layout | Bytes 2×2 / 4×4 | Compile µs 2×2 / 4×4 |
|---|---:|---:|
| P7 row | 852 / 1,920 | 138 / 268 |
| Grouped | 864 / 1,932 | 139 / 269.5 |
| Grouped XOR | 876 / 1,944 | 142.5 / 273.5 |

Each change costs three instructions outside the loop. VGPR demand stays
at 48 / 112 and LDS at 16 / 32 KiB. No spills. The loop retains identical
load, wait, barrier and MFMA counts.

## Reproduction

```sh
cargo test --release --offline -p amd-codegen --test matrix
python3 -B benchmarks/amd/mi300x/matrix.py --package --p11
```

Tests check full decoded products against a host reference and reject
unpaired XOR operations. Packaging checks disassembly and executes
the first workgroup of each size-specific object. Extract
`target/amd-p11/bundle.tar.xz` on a dedicated MI350X HIP host and run
`python3 -B matrix.py --live`, then `python3 -B matrix.py --report results.json`.
Compare each change with its immediate predecessor at the same size,
precision and tile count.
