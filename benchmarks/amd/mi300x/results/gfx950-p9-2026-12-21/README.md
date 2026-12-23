# P9 register reductions on gfx950

The opt-in schedules lower structured u32 subgroup sums. Four in-place
DPP adds reduce each 16-lane row using permutations equivalent to XOR
with 1, 2, 7 and 15. The last two permutations reverse each half row and
the full row. Each step combines two disjoint partial sums.

The DPP control keeps the final DS exchange and the native-width scalar
join. The register variant copies the row sums into a second register,
swaps rows across the two registers and adds them. Logical width 32 stops
there. Native width 64 repeats this step across the two 32-lane halves.
The verifier requires full EXEC and two explicit delay slots before
each DPP or swap. See AMD's [wait states](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=29)
and [VOP1 swap semantics](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-cdna4-instruction-set-architecture.pdf#page=226).

## Static results

| Width | Schedule | Instructions | Code bytes | VGPRs | SGPRs | Memory waits | NOP instructions |
|---|---|---:|---:|---:|---:|---:|---:|
| 32 | Butterfly | 36 | 176 | 7 | 9 | 8 | 0 |
| 32 | DPP | 24 | 128 | 7 | 9 | 4 | 4 |
| 32 | Register | 22 | 116 | 5 | 9 | 3 | 5 |
| 64 | Butterfly | 41 | 204 | 7 | 12 | 8 | 1 |
| 64 | DPP | 29 | 156 | 7 | 12 | 4 | 5 |
| 64 | Register | 26 | 132 | 5 | 9 | 3 | 6 |

[Step measurements](steps.csv) cover 8, 12 and 16 builds. The
[final sweep](measurements.csv) includes readlane controls at 65,536
and 16,777,216 elements. Compilation uses 21 warm release samples per
object on Apple M1 Ultra. The register schedule removes all five
DS exchanges. Its explicit delays can still limit performance.
Physical speedups remain unmeasured.

## Validation

Run at the repository root.

```sh
cargo test --offline -p amd-isa -p amd-codegen
python3 -B tools/amd-isa-gen/crosscheck_llvm.py
python3 -B benchmarks/amd/mi300x/lanes.py --package
```

Tests include impulse lanes on both sides of each 16-lane boundary,
random wrapping values, 192-thread blocks, host and KIR differential
execution, malformed encodings and shortened delays. Each packaged
binary also executes four decoded 256-thread groups.

Extract `target/amd-p9/bundle.tar.xz` on a dedicated MI350X host
with HIP, rocBLAS and g++. Run `python3 -B lanes.py --live` followed
by `python3 -B lanes.py --report results.json`. Both sweeps use three
warm-up batches and 15 HIP event samples of ten launches. The report
compares to butterfly at the same width and element count.
