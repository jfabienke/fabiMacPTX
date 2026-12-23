# CDNA compiler passes measured individually

On 21 December 2026 the reusable compiler reduced gfx950 machine code by
**23.96%** and static instructions by **24.14%** across 653 profiles.
620 profiles shrank, none grew, and 63 used more VGPRs than at baseline.
The final compiler passed all 744 decoded launches across 634 entries
on each of gfx942 and gfx950. **Physical timing and validation are pending.**
713 of the 744 gfx950 cases changed binaries since the
[previous hardware run](../mi350x-corpus-corrected-2026-12-20/README.md).

## Measured changes

Each row adds one change. Deltas compare with the preceding row. Step 0
shows totals. The last column sums five per-entry median compiler times.

| Step | Change | Code bytes | Instructions | Waits | VGPRs | Compile ms |
|---:|---|---:|---:|---:|---:|---:|
| 0 | Baseline | 30,177,452 | 6,721,624 | 212,786 | 29,643 | 2,994.6 |
| 1 | Fold integer constants and inline operands | −2,398,064 | −586,322 | −94 | −1,604 | 2,911.7 |
| 2 | Feed eligible selects from VCC | −585,552 | −146,388 | 0 | −15 | 2,910.3 |
| 3 | Reuse zero and one across comparisons | −1,766,128 | −441,532 | 0 | 0 | 2,876.0 |
| 4 | Remove identities and replace power-of-two multiplies with shifts | −529,212 | −46,552 | 0 | −3 | 2,863.4 |
| 5 | Use uniform SGPR operands directly | +476 | +158 | −38 | −98 | 2,866.1 |
| 6 | Drain up to eight LDS clear writes together | −12,332 | −3,083 | −3,083 | 0 | 2,882.1 |
| 7 | Pair aligned, unconditional 64-bit parameter reads | −27,840 | −5,809 | −1,131 | +998 | 2,888.7 |
| 8 | Reuse nearby pure expressions in large unrolled kernels | −1,906,128 | −392,234 | 0 | +392 | 2,856.8 |
| 9 | Give each word of a loaded pair its own lifetime | −4,520 | −1,130 | 0 | −992 | 2,843.0 |
| | **Final totals** | **22,948,152** | **5,098,732** | **208,440** | **28,321** | **2,843.0** |

[Static measurements](measurements.csv) · [Per-entry medians](medians.csv) ·
[250 individual timings](compile.csv)

### Interpretation

- A profile is an entry, logical block shape and inactive shuffle policy.
  Repeated launches count once for static totals. VGPRs sum the per-profile
  high-water marks. Neither this sum nor instruction counts predict occupancy
  or elapsed GPU time. Aggregate SGPR and LDS counts stayed fixed.
- Step 5 grew 280 profiles and shrank 67. Keep it under review alongside
  step 8 on register-sensitive kernels. Step 9 followed the register
  increase observed at step 7. Check these transitions on hardware before
  expanding the admitted ISA or claiming a GPU speedup.
- The expression pass requires at least 1,024 steps, excludes loop latches
  and caps reuse distance at 48. A padded workgroup mask also invalidates
  the cached zero. That correction changed zero corpus binaries and has a
  separate regression test.
- Each gfx950 build had 744 matching case-free and decoded executions.
  The baseline matched the previous corrected replay. The final dual-target
  run covered the same 534 default and 100 explicit zero-fill entries per
  target. These checks cover pinned inputs, including supplemental checks.

### Compilation timing

The Apple M1 Ultra host used Rust 1.100.0 release binaries. Select the five
largest baseline code sizes with one profile per distinct entry. Invoke
`amd compile` serially in a fresh process, rotate build order each round,
discard one warmup and take the median of five trials. Wall time includes
process startup, PTX input, compilation, verification and JSON output.
Every timed object matched its measured fingerprint. Packaging overlapped
part of the timing run. Treat small differences as noise.

| Entry | Baseline ms | Final ms | Baseline / final |
|---|---:|---:|---:|
| Interval Newton | 291.9 | 256.9 | 1.136× |
| Binomial options | 1,972.4 | 1,948.1 | 1.012× |
| Sobel texture | 246.3 | 228.1 | 1.080× |
| Sobel shared | 320.8 | 296.0 | 1.084× |
| LargeKernelParameter | 163.2 | 113.9 | 1.433× |
| **Sum of medians** | **2,994.6** | **2,843.0** | **1.053×** |

## Reproduce

Prepare the [pinned corpus](../../../../../docs/amd-general-coverage.md).
Use a fresh output directory. Only builds with the hardware fixture feature
can select a pass prefix through `FABIMACPTX_AMD_STEP`. Normal builds enable
all passes.

```sh
set -e
tools=benchmarks/amd/mi300x
root=target/amd-steps-replay
for i in 0 1 2 3 4 5 6 7 8 9
do
  python3 -B "$tools/optimization.py" "$i" --root "$root" --build --export
done
python3 -B "$tools/optimization.py" --root "$root" --time
python3 -B "$tools/optimization.py" --root "$root" --summary
python3 -B "$tools/step_suite.py" pack --root "$root"
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/general.py target/cuda-corpus --results "$root/final.jsonl"
```

The measured archive SHA-256 was
`3886f7c89f0622a25ab7573091dc556a0dfe86b2b0187d0a027139d2c70be8d3`.
All ten extracted manifests passed offline checks. Compare each new
archive with its own local hash after upload. Extract into a fresh
directory on a single MI350X with HIP and hipcc on PATH.

```sh
tar -xzf suite.tar.gz
python3 -B suite/step_suite.py check
python3 -B suite/step_suite.py run
```

The runner checks device identity and runs steps 0–9, then 9–0. Every case
gets one warmup and eleven timed repetitions with restored inputs, full
output comparison and 256-byte canaries. Keep `suite/results/` including
both journals per step. The comparison divides the previous step's sum
of per-case median kernel times by the current sum within each sweep.
Any failed case blocks the comparison. Transfer and compilation times
are excluded from HIP event timings.
