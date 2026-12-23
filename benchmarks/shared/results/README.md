# Shared infrastructure baseline

See the [shared comparison and cache trial](analysis.md) and the
[16-fixture conformance extension](semantics.md) for later measurements.

Measured offline on 23 December 2026 on Mac13,2 with Rust 1.100.0.
The [final run](final.jsonl) records the source digest because the working
tree contained unpublished compiler work. The production release CLI was
byte-identical throughout. These measurements cover the host only.

## End-to-end control

Each step ran the [same six CLI commands](../cli_control.py), one warm-up
then 31 trials in alternating order. G13 uses O2 with G13 arithmetic.
Both AMD targets use reusable compilation. [Raw samples](cli.json)
include process launch and JSON output. All six output fingerprints
remained identical. The sums of medians moved from 31.540 to 31.708 ms
(+0.53%). Intermediate changes also reflect host and process startup noise.

| Change | Total ms |
|---|---:|
| Before shared tooling | 31.540 |
| Common records | 33.840 |
| Differential suite | 33.911 |
| Catalogue and checks | 32.653 |
| Concurrent outcome test | 31.708 |

## In-process comparison

An [initial short run](balanced.json) showed +6.24% G13 compile time
from the records driver to the catalogue driver. We kept each release
executable and [repeated the comparison](repeat.json) with longer batches.
For each target and case we rotated the driver order through every
starting position and ran each order forward and backward. Each process
ran 501 uncached compilations and checked replays on G13, 151 on CDNA.
Medians pool samples per case and driver. Timings exclude the initial
compile and replay. The offline CUDA replay was also active during the
repeat. Small differences should be treated as measurement uncertainty.

Each cell shows the change in summed median **compile / replay** time
against the indicated control. Positive means slower. All matched object,
descriptor and decoded hashes were unchanged. Each row uses only cases
available at both steps, including unchanged cases.

| Change | Cases per target | G13 O3 strict | gfx942 | gfx950 |
|---|---:|---:|---:|---:|
| Records → suite | 2 | −0.54% / +0.26% | +1.26% / −0.55% | +0.82% / +0.17% |
| Suite → catalogue | 8 | −0.39% / −1.08% | −1.43% / +0.10% | −0.88% / +0.13% |
| Catalogue → final | 8 | +0.34% / +0.40% | +0.28% / +0.30% | +0.76% / +1.19% |
| Records → final | 2 | −0.54% / −0.25% | +0.16% / −1.00% | +0.90% / +1.20% |

## Correctness and code generation

All nine fixtures passed on all three targets. Each rejected the invalid
read. The reload kernel produced a single object per target for all three
bindings. G13 emitted 76 bytes with four GPRs, two Tier 1 loads, four waits
and zero scratch stride. Both AMD targets emitted 680 code bytes with
24 SGPRs, 16 VGPRs, six global loads including parameters, seven waits
and zero spills. The test establishes alias correctness. No load reuse
speedup follows from these counts.

The [G13 O2 corpus](../../cuda/README.md) passed 744 distinct offline
cases covering all 634 entries. The [AMD replay](../../../docs/amd-general-coverage.md)
also passed 634 entries and 744 cases per target including 100 explicit
zero-fill entries. All 1,488 HSACO fingerprints
matched the local composition baseline. No physical GPU qualification
or resident GPU timing was performed.
