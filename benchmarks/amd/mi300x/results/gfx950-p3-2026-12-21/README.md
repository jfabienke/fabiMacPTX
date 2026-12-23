# P3 CDNA instruction selection and scheduling

The [P2.7](../gfx950-p2-2026-12-21/README.md) baseline and three successive
builds each passed 744 gfx950 replays. The final compiler passed 634/634
entries and 744/744 cases on each of gfx942 and gfx950. Of those entries,
534 use default KIR semantics and 100 use explicit inactive shuffle zero-fill.
The final gfx950 fingerprints match all 744 step 3 objects. Of those, 688
differ from P2.7.

**GPU execution and timing are pending.** All counts below are static.
The [earlier hardware results](../mi350x-corpus-corrected-2026-12-20/README.md)
apply to the binaries tested in that run.

## Per-step measurements

Each row sums 653 distinct combinations of entry, block shape and shuffle
policy. The instruction delta compares each step with its predecessor.

| Build | Instructions | Delta | Code bytes | Waits | Loads immediately followed by wait | VALU instructions with loads pending | Host ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| P2.7 | 4,364,290 | — | 19,770,612 | 196,527 | 89,807 | 53,910 | 2,885.2 |
| P3.1 logic | 4,222,279 | −142,011 | 19,770,540 | 196,527 | 89,807 | 11,860 | 2,886.2 |
| P3.2 address arithmetic | 4,123,854 | −98,425 | 19,752,484 | 192,027 | 85,304 | 14,308 | 2,877.1 |
| P3.3 scheduling | 4,123,852 | −2 | 19,752,476 | 192,025 | 80,801 | 57,570 | 2,898.1 |

[Totals](measurements.csv) · [Per-profile changes](profiles.csv) ·
[Decoded memory counters](memory.csv) · [Host medians](medians.csv) ·
[All host samples](compile.csv)

- Instruction count fell by **5.51%** overall. It fell in 600 profiles
  and stayed flat in 53. Three-source VOP3 instructions occupy eight bytes,
  often replacing two four-byte instructions. Code size fell by **0.09%**.
  Seven profiles shrank and one CUB select profile grew by 16 bytes.
- All **4,502 fewer waits** came from LargeKernelParameter.
  The large-parameter kernel went from 7,996 to 4,001 waits and the
  default-parameter kernel from 7,996 to 7,489. Immediate waits after
  global loads fell by 10.03% overall. The scheduler can move a wait
  without removing it.
- Summed peak VGPR counts were unchanged at 26,589. Histogram256 lost
  one VGPR and a CUB merge sort gained one. Static global spill transfers
  stayed at 18,127. Occupancy and elapsed GPU time require measurement.
- Host time sums the medians of the five largest distinct baseline
  entries on the M1 Ultra. The release CLI compiled each entry without
  case data, with one warmup and five timed samples per build in rotating
  order. The sum rose by **0.45%**. Each sample includes process startup,
  PTX input, verification and JSON output.

## Selection and validation

The [combiner](../../../../../crates/amd-codegen/src/general/combine.rs)
folds single-use integer expressions within eight steps. It preserves
shift operand order, control boundaries, KIR saturation checks and CDNA's
scalar source limit. The [scheduler](../../../../../crates/amd-codegen/src/general/schedule.rs)
can move independent vector arithmetic ahead of a whole VMEM drain.
It looks ahead at most six instructions beyond the blocked operation
and checks source and destination dependencies. The first two steps
treat new opcodes as scheduling boundaries, explaining the transient
drop in arithmetic while loads are outstanding.

LLVM 23.1.5 disassembled all four gfx950 builds with zero unknown
instructions. The new forms in the final build are listed below.

| Instruction | Static count |
|---|---:|
| V_AND_OR_B32 | 94,405 |
| V_OR3_B32 | 38,643 |
| V_ADD3_U32 | 37,467 |
| V_LSHL_OR_B32 | 32,608 |
| V_LSHL_ADD_U32 | 32,382 |
| V_ADD_LSHL_U32 | 399 |

The LLVM MC differential suite passed 399 positive and 12 negative cases
across the supported ISA targets. Both CDNA tables now admit 127 forms.
RDNA4 is unchanged. Regression tests cover invalid encodings, constant-bus
limits, wrapping arithmetic, large shifts and scheduling dependencies.

## Reproduction

Prepare the [pinned corpus](../../../../../docs/amd-general-coverage.md).
Use a new directory. The hardware fixture feature maps P3 steps 0–3 to
compiler prefixes 23–26. Default builds enable all passes.

```sh
set -e
tools=benchmarks/amd/mi300x
root=target/amd-p3-replay
for i in 0 1 2 3
do
  python3 -B "$tools/optimization.py" --p3 "$i" --root "$root" --build --export
done
for action in --time --summary --memory
do
  python3 -B "$tools/optimization.py" --p3 --root "$root" "$action"
done
python3 -B "$tools/step_suite.py" pack --p3 --root "$root"
tar -xzf "$root/suite.tar.gz" -C "$root"
python3 -B "$root/suite/step_suite.py" check
python3 -B "$tools/compare_steps.py" --check "$root/suite"
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/general.py target/cuda-corpus --results "$root/final.jsonl"
python3 -B tools/amd-isa-gen/crosscheck_llvm.py
```

All four extracted builds passed file and workload checks. The measured
archive SHA-256 was
`b4952de1f535b7fa7202c742ebb6ffeb11e4be90d89f947b7ebb71db274c8e42`.
Verify each upload against its own packaging hash. On an MI350X with HIP
and hipcc, extract the archive and run `python3 -B suite/step_suite.py run`.
Keep both sweeps and apply the [paired comparison](../gfx950-p2-2026-12-21/README.md#paired-timing-controls)
using the P3 suite and results directories. The adjacent steps have
58, 66 and 496 unchanged fixtures respectively for timing controls.
