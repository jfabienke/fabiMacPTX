# Shared KIR optimization checks

Run from the workspace root with stable Rust and Python 3.10 or later.
The [driver](../../crates/kir-runtime/examples/shared_bench.rs) builds as
an example. There are no runtime hooks or new dependencies. See the
[design](../../docs/kir-optimizer.md), [catalogue](catalogue.md) and
[baseline](results/README.md).

## Reproduce a change

```sh
python3 -B benchmarks/shared/bench.py --smoke --out target/smoke.jsonl
python3 -B -m unittest discover -s benchmarks/shared
python3 -B benchmarks/shared/bench.py --trials 51 --out target/before.jsonl
# Make one change, then repeat on the same host.
python3 -B benchmarks/shared/bench.py --trials 51 --out target/after.jsonl
python3 -B benchmarks/shared/bench.py --compare target/before.jsonl target/after.jsonl --require-identical
```

Smoke mode uses a debug build for CI. Drop `--require-identical` for an
intentional code generation change and requalify each changed object.
Use `--control` on both runs to restrict the suite to text KIR vector
addition and SAXPY. To measure process startup plus end-to-end CLI evaluation
separately, run the following at each step with a distinct output path.

```sh
cargo build --offline --release -p fabimacptx-cli
python3 -B benchmarks/shared/cli_control.py --out target/cli.json
```

## Conformance

Each required fixture runs on G13 O3 strict, gfx942 and gfx950 reusable
defaults. The [fixtures](../../crates/kir-runtime/examples/shared/fixtures.rs)
bind runtime data separately. Compilation only sees verified KIR and
target settings, including the AMD logical block shape.

* Vector addition uses identical data and outputs for textual KIR, PTX,
  AIR and Native KIR builder input. The builder case compiles the resulting
  kernel through the raw interface without assuming disjoint arguments.
* SAXPY updates 61 of 64 elements. The inactive suffix must remain intact.
  Rebind the same kernel with X equal to Y. The gfx950 alternatives must
  reject the alias. The example test checks disjoint → aliased → disjoint
  using a single cached package.
* One raw kernel reads X across a write to Y. It runs with disjoint,
  identical and partially overlapping 64-word views. A single lane
  accesses X[63] and Y[0] in the last case, so both name the same word
  without a race. Rebinding the offset to 512 must fail on the same object.
* Two lanes increment the same counter atomically. Either ticket order
  is legal. Duplicate tickets or a lost increment fail the oracle.
* A 16×4 block distinguishes two logical warps. On a four-lane tail,
  ordinary downward shuffle returns the last caller’s own value (13)
  while explicit zero fill returns 0. Both use identical input bytes.
* A 64-lane reversal crosses the warp boundary through shared memory
  and a workgroup barrier. The separate ordered alias test checks a
  release store followed by an acquire reload on CPU and both AMD
  targets. Direct G13 must reject the unsupported release order.
* The same SAXPY object must produce exact fused cancellation at
  ±2⁻⁴⁶, negative zero and positive infinity on changed input.
* A PTX WMMA product permutes the rows of an asymmetric column-major
  matrix and adds a nonzero accumulator. The host checks all 256 outputs.

The host oracle checks every byte including unchanged inputs and padding.
The interpreter and decoded simulator must independently agree with it.
G13 replays Tier 1. CDNA decodes the emitted HSACO. Every current combination
is required. A missing operation, unexpected rejection or mismatch fails
the run before publication. Hardware skips count separately. The atomic test
checks allowed outcomes without exploring every interleaving.

A verified [SM ID probe](fixtures/smid.kir) must receive the expected
unsupported-special diagnostic on each target. Its result appears once
per target on the text vector row. Other compiler errors fail the run.

## JSONL version 2

The [48 current records](results/semantics.jsonl) and [previous 30](results/evidence.jsonl) include actual cache
lookups and candidate decisions. The comparator still reads historical
version 1 runs. Compare records of the same version and fixture set.

One record per target and case contains the revision, compiler source
digest including local changes, driver digest, Rust version, host, flags,
grid, block, allocation offsets and lengths, pointer slots and SHA-256
identities of KIR, parameters, initial and concatenated allowed images, object,
descriptor and decoded image. G13 records code and USC separately. AMD
includes its descriptor in the HSACO and hashes an empty sidecar.
Static loads and waits refer to Tier 1 or CDNA instructions, including
atomic reads and AMD parameter traffic. Register classes differ. G13 spill count is unknown.

* `cold_compile_ns` times the first backend call per process after parsing
  and verification. `compile_ns` samples subsequent uncached builds.
  Every repeated object must match the first.
* `contract` hashes the launch ABI and dispatch requirements. G13 includes
  parameter offsets, uniform layout and resource counts. AMD includes the
  launch contract, physical groups, ordering, fault storage and LDS audit.
  `--require-identical` checks this digest and candidate object identities too.
* `cache_hit_ns` averages batches of 32 warm lookups. The driver checks
  every handle for shared ownership and compares the cached control with
  the uncached image and ABI. G13 uses the simulator Device and CDNA uses
  the reusable PackageCache. Their key comparisons do different work.
* `checked_replay_ns` includes input reset, binding, decoded execution and
  full comparison after one warm-up. It excludes host and interpreter setup.
* G13 recognition means O3 searched schedules. Eligibility requires a second
  distinct scored schedule. Only the selected Tier 1 image is replayed.
  CDNA recognition means composition proved a pattern, even on a target
  without an implementation. Eligibility requires the current binding to
  pass all guards. Every eligible CDNA alternative runs against the oracle.
  The two experiments have different denominators and no shared score.
* `hardware` is skipped offline. Device, resident GPU time and measured
  wins remain null. Never attach old timings to new binaries.

An independent live runner can supply `hardware="pass"`, `device` with
`id` and `driver`, `qualified_object=[object, descriptor]` using the
actual dispatched digests, and positive integer `resident_gpu_ns` samples.
Set `qualification` with `bench.qualification(row)` at measurement time.
It ties the result to the compiler, binary, device, launch and fixture.
The comparator requires the same device, driver and timing categories.
It counts lower hardware medians separately from aggregate speedup.
This count alone does not establish a statistically significant win.
The offline example never submits work to a GPU.

The comparator rejects duplicates, missing pairs, changes to inputs,
expected results, flags or host and unverified rows. Each reported ratio
divides the sum of baseline case medians by the sum of candidate medians
on that target, including unchanged cases. Ratios above one are faster.
Add `--max-regression-pct 3` to fail a comparison when either timing
total increases by more than 3% on any target. Repeat small differences
in alternating order before drawing conclusions.
