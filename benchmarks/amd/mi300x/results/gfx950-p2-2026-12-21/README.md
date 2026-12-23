# P2 AMD register allocation and memory scheduling

Across 653 gfx950 profiles the compiler emitted **7,596 fewer waits
(3.72%)** than [P1.7](../gfx950-p1-2026-12-21/README.md).
The largest contribution came from recreating cheap spilled values.
Static global spill transfers fell from 21,960 to 18,127 (17.45%).

**MI350X execution and timing remain pending.** Each step passed 744/744
offline replays on gfx950. The default release passed all 744 cases across
634 entries on both gfx942 and gfx950. The 100 explicit zero-fill entries
retain that policy. All 744 final gfx950 fingerprints matched step 7, and
734 differed from the P1 baseline. Prior hardware results only cover the
binaries from that run.

## Per-step measurements

Step 0 contains totals. Each subsequent row shows changes from its immediate
predecessor. Host time is the sum of five per-entry medians in milliseconds.

| Step | Change | Code bytes | Instructions | Waits | VGPRs | Host ms |
|---|---|---:|---:|---:|---:|---:|
| 0 | P1 final | 19,832,120 | 4,370,340 | 204,123 | 26,942 | 2,817.4 |
| P2.1 | last-use reuse | 6,544 | 1,636 | 0 | -366 | 2,810.9 |
| P2.2 | rematerialization | -41,240 | -3,591 | -6,809 | 2 | 2,843.7 |
| P2.3 | pressure-aware expression reuse | -3,268 | -804 | 0 | 11 | 2,844.4 |
| P2.4 | deferred VMEM waits | -3,028 | -757 | -757 | 0 | 2,880.0 |
| P2.5 | redundant load elimination | 0 | 0 | 0 | 0 | 2,868.3 |
| P2.6 | scalar parameters | -964 | -90 | -30 | 0 | 2,900.6 |
| P2.7 | wide kernarg loads | -19,552 | -2,444 | 0 | 0 | 2,882.8 |
| | **Final totals** | **19,770,612** | **4,364,290** | **196,527** | **26,589** | **2,882.8** |

[All profiles](profiles.csv) · [Static counters](measurements.csv) ·
[Decoded memory counters](memory.csv) · [Timing medians](medians.csv) ·
[Individual timings](compile.csv)

A profile counts each distinct entry, block shape and inactive shuffle
policy once. Register counts sum per-profile peaks. Of the 653 profiles,
585 shrank and 26 grew. 289 needed fewer VGPRs and 34 needed more.
Aggregate SGPR counts rose from 15,218 to 15,486. No profile gained waits.

## What the measurements show

1. **Last-use allocation.** Release dying single-word operands before
   assigning a compatible VALU result. The summed VGPR count fell by 366.
   Different register choices increased code size by 6,544 bytes.
2. **Rematerialization.** Prefer immutable literals, ABI scalars and thread
   IDs as spill candidates. Recreate them in reload registers and allocate
   spill slots only for other values. Eleven profiles changed. Global spill
   loads fell from 16,552 to 12,759 and stores from 5,408 to 5,368.
3. **Expression reuse.** Share overlapping lifetimes beyond the usual
   48-step window. Near the spill limit, avoid bridging gaps longer than
   eight steps. Code shrank by 3,268 bytes while summed VGPRs rose by 11.
4. **Deferred waits.** Move a whole VMEM drain past independent vector
   work and combine up to four independent loads. Retain the original
   length for branches and indexed barriers. Guarded transfers remain
   intact. Exclude ordered, volatile-load and clock-sensitive kernels.
   This step alone moved immediate waits from 91,318 to 89,823 and
   increased vector instructions issued with loads outstanding from
   6,144 to 55,967. Keeping the exclusions cost ten waits compared with
   the first experimental schedule.
5. **Load reuse.** Require the same address, width, address space and
   predicate in a straight-line region. Invalidate arena reads at writes,
   synchronization and control changes. This changed **zero** pinned
   profiles, including after address canonicalization and a wider window.
   A [regression test](../../../../../crates/amd-codegen/tests/reusable.rs)
   verifies that two identical parameter reads become one while global
   reads with different fault masks stay separate. A volatile global load
   disables reuse for the whole kernel.
6. **Scalar parameter reads.** Prefetch up to two complete, aligned
   16-byte groups from the immutable parameter image. An initial version
   added 8,035 instructions and 155 waits. Requiring at least three reads
   per group and choosing VALU operands first removed 90 instructions and
   30 waits relative to step 5. The 67 scalar quad loads used 268 additional
   SGPRs summed across the 57 affected profiles.
7. **Wide kernel argument reads.** Four 128-bit transfers and one 64-bit
   tail cover the 72-byte ABI. Across all profiles scalar kernarg loads
   fell from 5,613 to 3,169 (43.54%).

The final binaries contain 110,306 global loads. Of these, 89,807 are
immediately followed by a VMEM drain, down from 95,111 at baseline.
The [decoder](../../../../../crates/amd-codegen/examples/memory_counts.rs)
counts selected vector instructions once while at least one global read
is outstanding, until the next zero VMEM drain. The final count is 53,910.
These static opportunities do not establish cycles saved, cache hit rates,
dynamic memory bandwidth or GPU speedup.

## Host compilation benchmark

The Apple M1 Ultra host used Rust 1.100.0 release builds. The benchmark
selects the five largest distinct P1.7 entries by code size. Each timed
CLI invocation compiled without case data, and the script checked the
resulting fingerprint. Build order rotated each round. Each entry had
one warmup and five measurements per build. Wall time includes process
startup, PTX input, verification and JSON output.

| Entry | P1.7 ms | P2.7 ms | P1.7 / P2.7 |
|---|---:|---:|---:|
| Interval Newton | 231.1 | 243.2 | 0.950× |
| Binomial options | 1,892.1 | 1,923.2 | 0.984× |
| Sobel texture | 223.0 | 234.7 | 0.950× |
| Sobel shared | 282.8 | 287.9 | 0.982× |
| Sine wave | 188.3 | 193.8 | 0.972× |
| **Sum of medians** | **2,817.4** | **2,882.8** | **0.977×** |

All five final medians increased. Their sum rose by 65.4 ms (2.32%).
This measures host compilation on five large entries. The tradeoff for
GPU execution remains open until the same binaries are timed on hardware.

## Reproduction

Prepare the [pinned corpus](../../../../../docs/amd-general-coverage.md).
Use a fresh output directory. The hardware fixture feature maps P2
steps 0–7 to compiler prefixes 16–23. Normal builds enable all passes.

```sh
set -e
tools=benchmarks/amd/mi300x
root=target/amd-p2-replay
for i in 0 1 2 3 4 5 6 7
do
  python3 -B "$tools/optimization.py" --p2 "$i" --root "$root" --build --export
done
python3 -B "$tools/optimization.py" --p2 --root "$root" --time
python3 -B "$tools/optimization.py" --p2 --root "$root" --summary
python3 -B "$tools/optimization.py" --p2 --root "$root" --memory
python3 -B "$tools/step_suite.py" pack --p2 --root "$root"
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/general.py target/cuda-corpus --results "$root/final.jsonl"
```

All eight extracted manifests passed offline checks. The measured archive
SHA-256 was `5959cc90bbbe9bf0cfaf0d2a8a76bf77580929a494ff565ebb04bbc6fd702318`.
Verify the uploaded archive against the hash printed for that build.
On a single MI350X with HIP and hipcc, use a fresh directory and run

```sh
tar -xzf suite.tar.gz
python3 -B suite/step_suite.py check
python3 -B suite/step_suite.py run
```

Keep `suite/results/`. The suite measures 0–7 then 7–0, checks output
bytes and guards, and records one warmup plus eleven timed repetitions per
case. Any failure blocks the speedup comparison.

## Paired timing controls

Use [compare_steps.py](../../compare_steps.py) on the host with the extracted
suite. Before renting a GPU, run the suite's file checks and compare each
manifest against the baseline. The comparison allows changes to generated
code and private spill storage. Inputs, expected user outputs, dispatch
geometry and argument bindings must match.

```sh
tools=benchmarks/amd/mi300x
suite=target/amd-p2/suite
python3 -B "$suite/step_suite.py" check
python3 -B "$tools/compare_steps.py" --check "$suite"
python3 -B "$tools/compare_steps.py" --control "$tools/results/mi350x-corpus-corrected-2026-12-20"
```

All 744 fixtures were byte-identical between P2.4 and P2.5. Treat that
pair as a timing control. Only 14 fixtures changed at P2.2. Comparing
those 14 separately avoids diluting any change across 730 identical cases.

After downloading the two sweeps, point the tool at the directory containing
`run0` through `run7`.

```sh
python3 -B "$tools/compare_steps.py" --suite "$suite" --results target/amd-p2/results
```

For each case, average the two sweep medians before dividing earlier time
by later time. Values above 1 indicate faster execution. The sum ratio
weights long cases more heavily. The geometric mean gives each case equal
weight. The final column measures spread using the larger time divided
by the smaller one, regardless of direction.

As a reference, the [December 20 MI350X control](../mi350x-corpus-corrected-2026-12-20/README.md)
had a first-to-repeat geometric mean of 1.0019× and a median of 1.0000×.
The 95th percentile of the larger-to-smaller ratio was 1.0440×. This
describes that earlier run only. Use the same-rental controls to assess P2.
