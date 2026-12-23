# C0–C5 automatic composition · 21 December 2026

[Design and API](../../../../../docs/amd-auto-composition.md) ·
[Per-profile alternatives](alternatives.csv) · [Local measurements](measurements.csv)

## Offline replay

The default and comparison runs each passed 634/634 pinned PTX entries
and 744/744 decoded cases per target. Each retained 534 default entries
and 100 with explicit zero-fill shuffle semantics. All 1,488 incumbent
HSACO fingerprints agreed across the two runs. Compilation never took a
case, input value or arena layout. Each evaluation was checked against a
separate case-free compilation with the same block and shuffle policy.

The 653 profiles per target distinguish entry, logical block and shuffle
mode. On gfx950, **46/653 profiles (7.04%)** produced alternatives and
**58/744 launches (7.80%)** exercised them. All 66 extra full-arena
comparisons agreed with both decoded incumbent execution and the KIR
interpreter. The incumbent also passed the existing fixture checks.
The 54 alternatives count profile/schedule pairs. Different entry points
may produce identical machine code.

| Measurement point on gfx950 | Profiles with alternatives | Alternatives | Eligible launches | Extra decoded passes |
|---|---:|---:|---:|---:|
| C0 inspection | 0 | 0 | — | — |
| C1 complete quads only | 3 | 6 | 0 | 0 |
| C1 scalar suffix in the same dispatch | 3 | 6 | 3 | 6 |
| C2 measured mode without evidence | 3 | 6 | 3 | 0 |
| C4 with uniform operands | 41 | 44 | 53 | 56 |
| C5 plus padded wave64 maps and final binding checks | 46 | 54 | 58 | 66 |

The original C0 inspection found eight signed vector adds. Five had
short blocks. The other three launches all had partial quads. Handling
the suffix and padding the physical wave made all eight eligible. C2
deliberately retained the incumbent without timing evidence. C3 and C5
structured tests are counted separately from the PTX corpus.

| Final profile classification | gfx942 | gfx950 |
|---|---:|---:|
| Vector add recognized | 8 target exclusions | 8 |
| Uniform operands changed | 0 | 38 |
| Dataflow unproven | 376 | 346 |
| Subgroup participation unproven | 254 | 246 |
| Matrix layout or accumulation unproven | 15 | 15 |

The 38 scalarized profiles account for 50 launches. Eight of these
profiles also contain subgroup operations. Only the uniform operands
changed. The reduction algorithm stayed intact. The remaining gfx950
launches had no candidate (478) or required external bindings (208).
gfx942 served as the unchanged control and produced no new alternatives.

## Cost and scope

The release example measures 21 warm compiler calls per package on
Apple M1 Ultra. The CSV repeats the package median for each constituent
variant. Static counts sum all stages of a logical operation. VGPRs are
the maximum per stage. The SAXPY block has 256 logical threads.
Compiling the original reusable program took 654.4 µs at p50. Building
the full package took 711.4 µs (+8.7%). A hit in a four-entry LRU with
one resident package took 166 ns. That lookup excludes binding, evidence
matching, GPU upload and execution.

| Structured control or example | Original | Intermediate | Last variant |
|---|---:|---:|---:|
| C3 SAXPY instructions | 129 | 46 wide | 44 packed |
| C3 four-stage graph instructions | 52 | 43 fused wide | 27 fused packed |
| Graph dispatches / waits | 4 / 12 | 1 / 3 | 1 / 3 |
| C4 logical-32 sum instructions | 36 | 24 DPP | 22 register |
| C4 native-64 sum instructions | 41 | 29 DPP | 26 register |

The graph uses 16 peak VGPRs after fusion, up from 7. Both maps for
the eight PTX vector adds occupy 208 bytes each, up from 128 or 136
bytes for the incumbent. They handle four elements per active vector
lane and a scalar suffix. Scalarization shrank 28 objects, preserved
size for nine and grew one. These trade-offs require GPU timing.

C5 checked 12 decoded products at N=128 across FP16/BF16, K8/row-major
and three transfers per pair. The example separately measures compilation
at N=2048. Larger panels raise VGPRs from 48 to 112. No imported matrix
operation was promoted. The explicit graph preserves visible boundaries,
and the exact sum matcher rejects partial participation.

## Reproduce

From the repository root, prepare the [pinned corpus](../../../../../docs/amd-general-coverage.md#reproduce).
Run with default Cargo features.

```sh
mkdir -p target/composition
cargo test --offline -p amd-codegen --test compose
cargo test --offline -p fabimacptx-cli --test amd_cli
cargo run --offline --release -p amd-codegen --example compose >target/composition/measurements.csv
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/amd/general.py target/cuda-corpus --cli target/release/fabimacptx \
  --results target/composition/default.jsonl
python3 -B benchmarks/amd/general.py target/cuda-corpus --cli target/release/fabimacptx \
  --compose compare --results target/composition/final.jsonl
python3 -B benchmarks/amd/compare_composition.py target/composition/default.jsonl \
  target/composition/final.jsonl target/composition/alternatives.csv
```

## Hardware qualification pending

Zero new hardware measurements and zero promoted schedules. Earlier
MI350X results apply only to their original objects. The [runner](../../composition.py)
packages four logical workloads, each with two independent inputs and
three verified single-dispatch programs. It targets vector addition
and SAXPY at 1,013 and 65,536 elements with block 256. The 24 records
passed offline checks. Synthetic evidence exercised selection, rejection
on a changed device stack and detection of a modified program.

```sh
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/mi300x/composition.py package
```

Extract `target/composition/bundle.tar.xz` in a fresh directory on a
dedicated single MI350X HIP host. Run `python3 -B composition.py check`,
then `python3 -B composition.py live`. Preserve the printed stack key and
`evidence.json`. Each direction uses one warmup and 11 HIP event samples
per program. Every launch checks complete allocations and guards. Times
exclude compilation, transfer and host-side binding. A failed trial
aborts the report. With 11 samples, nearest-rank p95 is the maximum.

On an equivalent case, append `--compose measured --device-stack "$stack"
--evidence evidence.json` to `amd eval`. Use a trusted report and the
actual device stack key. The CLI validates the raw samples, medians,
p95, objects and workload. The same candidate must win by at least
1.03× in both directions on training and confirmation. A changed
binding class, device stack or object retains the incumbent. Malformed
evidence returns an error. The report contains no executable input for
the compiler. Scalarization, structured graphs, sums and matrix plans
still require dedicated paired hardware qualification.
