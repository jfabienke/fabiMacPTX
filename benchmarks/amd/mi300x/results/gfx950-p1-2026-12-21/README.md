# P1 AMD compiler measurements

The seven P1 changes removed **728,392 instructions (14.29%)** and
**3,116,032 bytes (13.58%)** from the [P0 final build](../gfx950-optimization-2026-12-21/README.md).
616 of 653 gfx950 profiles shrank and none grew. Compared with the original
pre-P0 baseline, static instructions fell 34.98% and code size fell 34.28%.

All seven builds passed all 744 gfx950 offline replays. The default release
passed 744/744 decoded cases for 634/634 CUDA Samples entries on each of
gfx942 and gfx950. It reproduced all 744 gfx950 object fingerprints from
P1.7. Of those, 715 differed from P0.9. The 100 entries with explicit
inactive shuffle-down zero-fill retain that policy.

**Physical MI350X validation remains pending.** These measurements say how
much code the compiler emits and how long it takes on the host. GPU execution
time depends on dynamic instruction counts, memory behavior and occupancy.

## Measurements between changes

Step 0 uses the previous final compiler. Every subsequent row adds one
change and shows the difference from the preceding row. The timing column
uses the sum of five per-entry medians in milliseconds.

| Step | Change | Code bytes | Instructions | Waits | VGPRs | Host ms |
|---|---|---:|---:|---:|---:|---:|
| 0 | P0 final | 22,948,152 | 5,098,732 | 208,440 | 28,321 | 2,914.7 |
| P1.1 | inline comparisons | -351,880 | -87,785 | -34 | -235 | 2,910.7 |
| P1.2 | predicate propagation | -615,968 | -153,722 | -456 | 0 | 2,872.3 |
| P1.3 | reuse constants | -277,744 | -69,436 | 0 | -337 | 2,861.1 |
| P1.4 | merge EXEC regions | -22,340 | -5,585 | 0 | -1 | 2,856.6 |
| P1.5 | integer range proofs | -1,599,108 | -350,651 | -3,827 | -783 | 2,844.1 |
| P1.6 | boolean simplification | -181,892 | -44,438 | 0 | -10 | 2,836.0 |
| P1.7 | copy coalescing | -67,100 | -16,775 | 0 | -13 | 2,836.9 |
| | **Final totals** | **19,832,120** | **4,370,340** | **204,123** | **26,942** | **2,836.9** |

[All 653 profiles](profiles.csv) · [All static counters](measurements.csv) · [Per-entry medians](medians.csv) ·
[Individual timings](compile.csv)

A profile counts each distinct entry, logical block shape and shuffle
policy once. VGPRs sum per-profile peaks. Three profiles needed more
registers than P0.9. The conjugate-gradient graph division kernel and
graph memory validation each went from 26 to 28. Image denoising KNN
went from 53 to 54. No profile added waits relative to P0.9.

## What changed

1. **Inline comparison operands.** Move constants into the first source
   slot. Preserve operand order by adjusting the threshold and polarity
   only if the predecessor exists in the comparison's signed or unsigned
   domain.
2. **Predicate propagation.** Reuse VCC across arithmetic and multiple
   selects while tracking polarity. Forget it at mask, control and
   potentially clobbering instructions.
3. **Constant reuse.** Share zero and one in reserved temporary registers
   for lifetimes entirely within a stable region. Exclude padded
   synchronization paths, spills and loop-carried destinations.
4. **Guarded memory.** Share one EXEC save and restore between two adjacent
   matching dword loads or stores. Preserve both waits and initialize
   inactive load results before narrowing EXEC. The verifier checks the
   pair, waits and restore.
5. **Integer range proofs.** Track potentially set bits to prove an upper
   bound or alignment. Keep unknown parameters and loop-carried values
   unconstrained. This step removed 350,651 instructions and 3,827 waits.
6. **Boolean simplification.** Fold select identities, repeated operands
   and absorption expressions outside loop-carried programs. Require
   proven 0/1 values when returning a predicate as an integer.
7. **Copy coalescing.** Transfer final-use registers to copies, aligned
   pairs or high-word projections. Preserve still-live and spilled sources.

The compiler preserves runtime checks when a proof is unavailable.
The pinned fixtures include cases with known outputs and supplemental
checks. See the [coverage methodology](../../../../../docs/amd-general-coverage.md)
for the scope of the CPU and decoded comparisons.

## Host timing

The Apple M1 Ultra host used Rust 1.100.0 release builds. The benchmark
selects the five largest distinct entries by P0.9 code size. This selects
SineWave in place of LargeKernelParameter from the earlier campaign.
Compare within this campaign. The timing process ran after the replays
and packaging finished. It invoked the case-free CLI serially, rotating
build order each round. Each entry had one warmup and five timed launches
of the compiler per build. Wall time includes process startup, PTX input,
verification and JSON output. Each timed object matched its expected
fingerprint. Small differences may reflect host noise.

| Entry | P0.9 ms | P1.7 ms | P0.9 / P1.7 |
|---|---:|---:|---:|
| Interval Newton | 258.3 | 237.2 | 1.089× |
| Binomial options | 1,930.6 | 1,916.1 | 1.008× |
| Sobel texture | 221.2 | 218.7 | 1.011× |
| Sobel shared | 292.9 | 274.4 | 1.067× |
| Sine wave | 211.6 | 190.4 | 1.111× |
| **Sum of medians** | **2,914.7** | **2,836.9** | **1.027×** |

## Reproduction

Use a fresh output directory with the [pinned corpus](../../../../../docs/amd-general-coverage.md).
Only a build with the hardware fixture feature accepts a measured prefix.
The P1 script maps local steps 0–7 to compiler steps 9–16.

```sh
set -e
tools=benchmarks/amd/mi300x
root=target/amd-p1-replay
for i in 0 1 2 3 4 5 6 7
do
  python3 -B "$tools/optimization.py" --p1 "$i" --root "$root" --build --export
done
python3 -B "$tools/optimization.py" --p1 --root "$root" --time
python3 -B "$tools/optimization.py" --p1 --root "$root" --summary
python3 -B "$tools/step_suite.py" pack --p1 --root "$root"
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/general.py target/cuda-corpus --results "$root/final.jsonl"
```

The measured archive had SHA-256
`8d11335f7608251b64aa1e0c7cb419cd5c7ca0ad215e6800b74eb1a6e01aacdd`.
All eight extracted manifests passed the offline check. Verify the archive
against the locally printed hash after upload. On a single MI350X with HIP
and hipcc, extract into a fresh directory and run

```sh
tar -xzf suite.tar.gz
python3 -B suite/step_suite.py check
python3 -B suite/step_suite.py run
```

Keep `suite/results/`. The runner measures 0–7 and 7–0, checks all outputs
and guards, and records one warmup plus eleven timed repetitions per case.
Any failed case blocks the speedup comparison.
