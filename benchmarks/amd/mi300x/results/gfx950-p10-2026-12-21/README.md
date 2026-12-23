# P10 uniform parameter operands

The opt-in `amd-codegen/scalarize` feature lets integer VALU instructions
read uniform words directly from the existing parameter prefetch. It runs
after address combination, preserves source order for subtraction and
reverse shifts, and allows one distinct SGPR per ternary instruction.
Loads require a complete aligned parameter region and unconditional
literal offsets. Ordered memory, clock reads and loop counters exclude
the prefetch. No argument contents participate in compilation.

## Measurements

Each gfx950 build compiled 653 profiles and passed 744 decoded replays.
Static totals count each entry, block shape and shuffle policy once.
Host time sums the five largest baseline entries' median CLI times
on Apple M1 Ultra, five rotated trials after warm-up.

| Policy | Instructions | Waits | VGPR sum | SGPR sum | Host ms |
|---|---:|---:|---:|---:|---:|
| P3 final | 4,123,852 | 192,025 | 26,589 | 15,486 | 2,910.3 |
| Also prefetch pairs and two-load quads | 4,124,851 | 192,197 | 26,585 | 16,902 | 2,902.5 |
| Also consume scalar operands directly | 4,124,317 | 192,197 | 26,031 | 16,902 | 2,908.4 |
| Direct operands on original quads only | 4,123,794 | 192,025 | 26,537 | 15,486 | 2,917.7 |

The final policy changed 55 profiles. Instructions fell in 45 and rose
in one (BlackScholes, 852 to 859). VGPR demand fell in 35 and rose in
none. Code shrank by 232 bytes overall. Spill traffic stayed constant.
Register sums describe the corpus. They cannot establish occupancy.
The broader promotion policies remain measurement controls only.
Physical timings are pending.

[Totals](measurements.csv) · [Profiles](profiles.csv) ·
[Decoded memory counters](memory.csv) · [Host medians](medians.csv) ·
[All samples](compile.csv)

## Verification and reproduction

With scalarization enabled, both gfx942 and gfx950 passed 634/634 entries
and 744/744 decoded launches. Each target changed 72 launch fingerprints.
The 100 explicit zero-fill entries retain their original semantics.
All gfx950 fingerprints match step 3.

```sh
tools=benchmarks/amd/mi300x
root=target/amd-p10-new
for i in 0 1 2 3
do
  python3 -B "$tools/optimization.py" --p10 "$i" --root "$root" --build --export
done
for action in --time --summary --memory
do
  python3 -B "$tools/optimization.py" --p10 --root "$root" "$action"
done
python3 -B "$tools/step_suite.py" pack --p10 --root "$root"
tar -xzf "$root/suite.tar.gz" -C "$root"
python3 -B "$root/suite/step_suite.py" check
python3 -B "$tools/compare_steps.py" --check "$root/suite"
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures,amd-codegen/scalarize
python3 -B benchmarks/amd/general.py target/cuda-corpus --results "$root/scalar.jsonl"
```

All four extracted builds passed workload checks. On a dedicated MI350X
with HIP and hipcc, run `python3 -B suite/step_suite.py run` from the
extraction directory. Follow the [paired timing controls](../gfx950-p2-2026-12-21/README.md#paired-timing-controls)
for the forward and reverse sweeps.
