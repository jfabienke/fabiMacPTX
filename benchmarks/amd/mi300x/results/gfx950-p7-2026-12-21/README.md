# P7 double-buffered K32 panels

The opt-in gfx950 pipeline covers FP16 and BF16 at 256 threads.
It issues the second panel's direct loads after draining the first
panel's LDS reads, then executes the first product before waiting on
VMEM. One barrier releases bank zero and publishes bank one. Each loop
processes exactly 64 K values, with no speculative final fetch. The
first load in each pair still waits immediately. Both banks are drained
before the backedge. Minimum N is 128 for the counted loop.

## Measurements

[Intermediate sweeps](steps.csv) cover 30 controls, then 42 objects with
2×2, then 54 with 4×4. [Final measurements](measurements.csv) cover both
input types at 512², 1024² and 2048². Each compile time below summarizes
six medians of 21 release compiles after warm-up on an Apple M1 Ultra.

| Layout | Tiles | Code bytes before → after | Compile µs | VGPRs | LDS KiB |
|---|---|---:|---:|---:|---:|
| K8 | 2×2 | 640 → 808 | 97.5 → 119 | 48 | 8 → 16 |
| Row-major | 2×2 | 684 → 852 | 107 → 125 | 48 | 8 → 16 |
| K8 | 4×4 | 1,496 → 1,880 | 194 → 242.5 | 112 | 16 → 32 |
| Row-major | 4×4 | 1,536 → 1,920 | 203 → 248 | 112 | 16 → 32 |

At 2048², 524,288 of 1,048,576 wave MFMA instructions occur between the
second load group and its VMEM wait. Dynamic wave barriers calculated
from disassembly fall from 524,288 to 393,216 at 2×2 and from 131,072 to
98,304 at 4×4. Load counts, total loop waits, input requests and VGPRs
stay constant. No spills occurred. Larger LDS allocations can reduce
occupancy. Actual latency hiding and GPU speed remain unmeasured.

## Reproduction

Run these commands at the repository root.

```sh
cargo test --release --offline -p amd-codegen --test matrix
python3 -B benchmarks/amd/mi300x/matrix.py --package --p7
```

Tests check full decoded products against an independent CPU calculation
using small signed integers. Negative cases include shared bank addresses,
incorrect read offsets, missing waits and missing barriers. Packaging
executes the first workgroup of each large binary with a sparse permutation.
The 30 controls match P6 byte for byte. General PTX lowering is unchanged.

Extract `target/amd-p7/bundle.tar.xz` on a dedicated MI350X host with
HIP, rocBLAS and g++. Run `python3 -B matrix.py --live` followed by
`python3 -B matrix.py --report results.json`. Both sweeps use three
warm-ups and 15 HIP event samples per case. Compare each pipeline
against the same tile shape and layout. The report uses the mean of
the two medians and excludes host packing and transfers.
