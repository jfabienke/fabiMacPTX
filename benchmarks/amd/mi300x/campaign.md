# Single-MI350X benchmark campaign

The [runner](campaign.py) compares the hardware-validated
[20 December baseline](results/mi350x-corpus-corrected-2026-12-20/README.md)
with the current default compiler and opt-in
[corpus alternatives](../../../docs/amd-auto-composition.md). All GPU
measurements in the comparison come from the same run. Preparation
and rehearsal ran locally on 23 December 2026. Hardware results are pending.

## Prepared archive

Use `target/bounds/campaign-ready/campaign.tar.gz` and its sibling
`campaign.sha256`. The compressed archive is 52,529,880 bytes.
Its SHA-256 is `7fd62cd05b4f2d89aace005a739b9b648330b9069fd38bf62039984bbe72fd97`.
The local extraction at `target/bounds/campaign-ready/campaign`
passed an offline rehearsal. Repackaging changes timestamps and the
archive hash. Always transfer the matching checksum file.

| Workload | Comparison | Timing records |
|---|---|---:|
| Vector add and SAXPY | 1,013 and 65,536 elements, control, wide, packed, two inputs and both orders | 48 |
| CUDA Samples | 634 PTX entries, 744 cases each on the original and current default compiler, both orders | 2,976 |
| Corpus alternatives | 674 checked-operand launches, nine compact-word launches, nine compact panels, 13 general arrays, 13 large-kernel launches, two warp votes, six virtual-clock launches and eight vector adds with two alternatives each, both orders | 1,484 |
| FP32 graphs | Two and four stages, separate scalar, fused wide and fused packed | 48 |
| Wrapping u32 sums | Logical 32 and native 64, butterfly, DPP and register exchange | 48 |
| Matrix products | N=512/1024/2048, FP16/BF16, K8/row-major, three K32 schedules each | 144 |
| **Total** | **4,748 records across 82,160 planned physical dispatches including warmups and checks** | **4,748** |

Of the 744 paired corpus objects, 734 have different SHA-256 values.
The 597 checked-operand profiles cover 674 launches. Six compact-word
profiles cover nine launches. Nine compact-panel
profiles and eight vector-add profiles add 25 comparisons.
General arrays and large kernels add 13 comparisons each.
Two warp votes and six virtual-clock launches add eight more.
All [742](results/gfx950-bounds-2026-12-23/README.md) passed offline
differential checks. A profile identifies an entry, logical block and
shuffle mode. No measured profile is installed by this campaign.

Graphs and reductions run at 65,536 and 16,777,216 elements.
The [Rust exporter](../../../crates/amd-codegen/examples/dump_campaign.rs)
uses the actual composition APIs and checks repeated graph stages for
identical code. Structured candidates run on two input sets in both
orders. The independent C++ reference uses exact small values. Rehearsal
checks dot products directly from packed input bytes. It generates
synthetic timing records in a temporary directory, never GPU evidence.

## Run on a dedicated host

Use one MI350X with HIP development tools, Python 3, g++, GNU coreutils
and at least 1 GiB of free disk. The previous qualification used ROCm
7.1.1. No Rust toolchain, repository checkout or account credentials are
needed inside the pod. Copy only the archive and checksum to a new
directory. From that directory run

```sh
sha256sum -c campaign.sha256
tar -xzf campaign.tar.gz
bash campaign/run_campaign.sh
```

The [wrapper](run_campaign.sh) checks prerequisites, limits the live
process to 45 minutes, captures the log and archives results even on a
normal nonzero exit. The runner verifies manifests, object identities,
geometry, device attributes and HIP versions before launch. A wrong GPU,
guard fault, mismatch, invalid time or incomplete report fails the run.
The timeout stops the benchmark process only. **It does not terminate
the rental.** Retrieve `campaign/results.tar.gz` and
`campaign/results.sha256` promptly. Verify them locally, then terminate
the pod and confirm termination. No cloud resource is created or managed
by these scripts.

On failure keep `exit-code.txt`, `campaign.log`, `results/active.json`
when present and the partial journal. The active key gives the campaign,
input, order, case or group and variant. Use a fresh extraction for a
rerun. Never combine partial runs or reuse incomplete measurements.

## Review results offline

Extract the downloaded results in a fresh copy of the exact campaign.
Require exit code zero and a completion marker before accepting a run.

```sh
sha256sum -c results.sha256
tar -xzf campaign.tar.gz
tar -xzf results.tar.gz -C campaign
test "$(cat campaign/exit-code.txt)" = 0 && test -s campaign/results/complete.json
python3 -B campaign/campaign.py report
```

The [reporter](campaign_report.py) validates campaign identity, device
stack, ordered workloads and trial completeness before summarizing.

* `trials.jsonl` contains raw samples. Corpus and map records have one
  warmup and 11 timed repetitions. Each resets inputs and checks full
  allocations and 256-byte guards. Multi-dispatch cases sum all stages.
* `totals.csv` compares the original and current defaults with checked
  operands alone, then adds compact panels and compact words in turn.
  The next two policies add general arrays and then large kernels.
  Then add parallel and clock alternatives in turn. Compare wide and
  packed maps separately on the combined policy. Each fixed
  policy uses the current default for every unchanged case. Speedup is
  the ratio of sums of case medians. The mean row averages the two sums
  before division. There is no fastest-per-case selection.
* `hip_events` measures resident GPU work. `checked_replay` also includes
  transfers, synchronization, event queries and host comparisons.
  Both exclude module loading, allocation and compilation. Neither is
  whole-application runtime. `corpus.csv` includes p50 and nearest-rank
  p95. `alternatives.csv` isolates the changed subsets.
* `structured_and_maps.csv` includes per-variant speedups, logical GB/s
  and applicable TFLOP/s. Logical bytes count the operation's inputs and
  output once, independent of intermediate traffic. Structured timings
  use 15 samples with 10 chains or sums per sample and one product per
  matrix sample. Input, output and guards are verified before and after
  the timing batch. Host reference generation and packing are excluded.
* `choices.json` records the control or a confirmed variant. Freeze the
  best slower-direction training median. Require at least 1.03× in
  each direction of both input sets. Only the four map workloads export
  CLI-compatible `evidence.json`. Single-input corpus comparisons do
  not qualify a schedule for automatic use.

## Rebuild on the development Mac

Preserve the original `target/hip-corpus-fix` fixture export. The
packager checks every baseline ID and object SHA-256 against the saved
hardware run. It refuses to silently substitute a modern build. Use a
fresh output directory with the [pinned corpus](../../../docs/amd-general-coverage.md#reproduce).

```sh
out=target/mi350x-campaign-new
mkdir -p "$out"
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/general.py target/cuda-corpus --compose compare --results "$out/compare.jsonl"
python3 -B benchmarks/amd/mi300x/campaign.py package --out "$out" --baseline "$out/compare.jsonl"
(cd "$out" && shasum -a 256 -c campaign.sha256 && tar -xzf campaign.tar.gz)
python3 -B "$out/campaign/campaign.py" rehearse
```

The packager requires LLVM objdump with gfx950 support. It pins the
current comparison counts. Review any change in scope before updating
the counts and repeating hardware qualification.
