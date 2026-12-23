# P14 measured MI350X matrix schedules

The tuner compares resident kernels within one size, precision and input
layout. It ranks candidates by the slower of the two HIP event medians
in the training run. It freezes this choice before reading a second run.
A challenger needs at least 1.03× over its control in **both directions
of both runs**. This conservative policy is configurable in source.
It makes no statistical significance claim. A winning incumbent may
remain selected without a margin over itself.

## Replay of recorded hardware measurements

The [original MI350X run](../mi350x-p3-2026-12-20/README.md) measured
22 wave and burst candidates per size. The tuner trained on burst.json,
then checked the chosen binary as auto in holdout.json. The repeat uses
panels.json as a separate confirmation. Ratios are minimum per-direction
speedups over the P2 kernel on those historical runs.

| N | Candidate | Holdout | Repeat | Current object eligibility |
|---:|---|---:|---:|---|
| 512 | burst_1_8_128 | 3.787× | 3.057× | Selected |
| 1024 | burst_2_8_64 | 5.682× | 5.665× | Selected |
| 2048 | wave_4_8_64 | 2.943× | 2.948× | Remeasure |

The original 2048² winner and today's build have identical executable
text. The writable ELF segment and dynamic section moved from virtual
address 0x2040 to 0x3040. The whole-object fingerprints changed for
both winner and P2 control. The tuner withholds this entry. This study
leaves the pre-existing automatic schedule table unchanged.

[Selection](selection.json) · [Repeat](repeat.json) ·
[Initial host samples](initial-timing.csv) · [Final host samples](measurements.csv)

On Apple M1 Ultra, median selection time across 21 warm runs rose from
1.131 to 1.171 ms after adding explicit failure checks. The two cached
lookups took 32.8 and 30.3 µs, including device checks and hashing the
file. Measurements use in-memory JSON, exclude Rust compilation and
do not represent GPU execution. No new GPU timings were collected.

## Reproduce the archived comparison

```sh
d=benchmarks/amd/mi300x
r=$d/results/mi350x-p3-2026-12-20
cargo run --offline --release -p amd-codegen --example dump_matrix -- target/p14-objects
python3 -B "$d/autotune.py" --training "$r/burst.json" --confirmation "$r/holdout.json" \
  --objects target/p14-objects --out target/p14-selection.json
```

## Run the FP16 and BF16 search

Run `python3 -B benchmarks/amd/mi300x/matrix.py --package --p11` locally.
Extract `target/amd-p11/bundle.tar.xz` on a dedicated MI350X HIP host and
run `python3 -B autotune.py --live --out profile.json`. Use a fresh path.
The harness checks inputs, full output and canaries before and after
timing, then saves training and confirmation files alongside the profile.
Each run includes forward and reverse sweeps of 78 objects. The second
run repeats the same inputs for timing confirmation. The FP64 archived
holdout additionally used different data.

The 12 profile keys cover two precisions, three dimensions and two layouts.
K8 uses the cooperative packed control. Row-major uses the transposed
panel control. The sole K4 control has no same-layout competitor.
Packing and transfer times are excluded. FP16/BF16 hardware tuning is pending.

## Apply a profile

Use trusted reports emitted by the guarded runner. File digests check
identity and cannot authenticate the origin of a report. Call
`autotune.lookup(profile, device.to_dict(), objects, n, dtype, layout)`
with a current HIP probe and a directory of freshly compiled HSACOs.
Use `f64` with `k1`, or `f16` / `bf16` with `k8` or `row`.
Pass the returned variant and bytes to
`AmdCompiler::compile_measured_matrix(plan, variant, measured)`.
It regenerates the verified program and compares every byte.
Use the returned program's layout, block and grid. A missing entry,
changed device stack or stale object requires a new measurement.
