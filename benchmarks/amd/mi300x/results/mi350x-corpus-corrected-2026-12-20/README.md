# MI350X validation after compiler corrections

On 20 December 2026 UTC, **744/744 cases covering 634/634 CUDA Samples PTX
entries passed both hardware sweeps**. All 27 cases with previous mismatches
also passed 100 additional executions each. The fixture identities, inputs,
reference checks and byte comparisons stayed unchanged. The backend emitted
different HSACOs for 90 of the 744 cases.

[Per-case results](timings.csv) · [First sweep](results.jsonl) ·
[Second sweep](repeat/results.jsonl) · [27-case stress run](measure.jsonl) ·
[Device](device.json) · [Original results](../mi350x-corpus-2026-12-20/README.md)

## What changed

- **Special functions.** On gfx950, insert one `s_nop 0` after reciprocal,
  square-root, reciprocal square-root, exponential and logarithm instructions
  in general code generation. Intermediate register traces changed the failure
  pattern. A separate build with only the instruction spacing change passed
  25 of the original 27 cases in a focused sweep. This is an empirical
  workaround. The precise microarchitectural cause remains unconfirmed.
- **FP64 square root.** In both `simpleAWBarrier` cases the stored square
  root of 64 was `0x4020000004000000` instead of `0x4020000000000000`
  after adding the spacing. The compiler now normalizes the significand,
  extracts 53 binary digits using integer operations and rounds from the
  remainder. Both CDNA targets use this path for round-to-nearest FP64 sqrt.
- **Coordination buffer.** The 32-bit offset at byte 56 occupies s18.
  The original code also consumed s19, the padding before the 64-bit spill
  pointer. This could explain intermittent errors even when the arithmetic
  was unchanged. The host checks the offset width and the compiler now
  supplies an explicit zero high word. This affected cases 383, 384, 388,
  389 and 743.

## Benchmark results

Both sweeps used a single MI350X, ROCm 7.1.1 and the same HIP event
method as the original run. Each case had one warmup and 11 timed
repetitions per sweep. Each repetition reset inputs and checked all device
allocations and guards. All 18,576 dispatches completed, including 17,028
timed dispatches. The stress run added 2,700 executions, each case with
one warmup and 99 timed repetitions. No launch, guard or byte check failed.

| Case medians in µs | Original | Original repeat | Corrected | Corrected repeat |
|---|---:|---:|---:|---:|
| Median, same 717 passing cases | 20.201 | 20.241 | 20.360 | 20.321 |
| P95, same 717 passing cases | 2,584.752 | 2,586.191 | 2,584.592 | 2,587.271 |
| Median, all 744 correct | — | — | 20.880 | 20.861 |
| P95, all 744 correct | — | — | 2,762.874 | 2,761.313 |

Across the common 717 cases, the geometric mean of the per-case ratios
of original to corrected latency was 0.990×, averaging both sweeps per case
before division. Runs used separate rentals. Sub-percent differences can
reflect run-to-run noise. These timings exclude compilation and transfers.

## Reproduction and limits

Prepare the [pinned corpus](../../../../../docs/amd-general-coverage.md).
Use fresh output paths to preserve earlier measurements.

```sh
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/general.py target/cuda-corpus --results target/replay-baseline.jsonl
python3 -B benchmarks/amd/mi300x/package_corpus.py --baseline target/replay-baseline.jsonl --out target/replay-mi350x
python3 -B target/replay-mi350x/run_corpus.py --check
```

Follow the [hardware replay procedure](../mi350x-corpus-2026-12-20/README.md#reproduction)
using the newly printed archive path and hash. The archive used here had
SHA-256 `59b43820645f772e7e39da04ded286d6147e29a43ecac675d25ee640c5cc2be6`.
Archive timestamps vary across builds. Compare program and fixture hashes
in the journals. All 744 measured objects matched the case-free compiler
fingerprints.

This qualifies these inputs on gfx950 through HIP. It does not cover whole
CUDA host applications, arbitrary inputs, all hardware schedules, direct
KFD submission or physical gfx942 execution. The original 100 entries with
explicit shuffle zero-fill retain that policy.
