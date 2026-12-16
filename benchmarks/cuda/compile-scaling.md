# Native KIR and Metal compilation on M1 Ultra

The [cached comparison](#compiler-cache) measures the new compiler session.
The original experiment below provides the uncached baseline.

On 16 December 2026, KIR compiled the [nine cooperative cases](cooperative.md)
**16.19× faster than Metal** when requesting a second uniquely named
kernel in the same process. For an identical request in
the same process, **Metal was 28.34× faster**. The KIR harness calls
the compiler for every sample. Metal can use its normal caches.

## From source text to a compiled kernel

The table gives geometric means of nine per-case medians in milliseconds.
The two compilers receive the same algorithms, launch widths and entry
names. Metal uses the tiled and paired implementations where applicable.

| Request | KIR | Metal | Faster path |
|---|---:|---:|---|
| First call in a process, unique name | 1.687 | 70.969 | KIR 42.06× |
| Another unique name after a unique first build and 21 repeats | 1.336 | 21.617 | KIR 16.19× |
| First call in a process, previously used name | 1.686 | 1.919 | KIR 1.14× |
| Identical repeat of the previously used name | 1.349 | 0.048 | Metal 28.34× |

KIR won all nine cases for each unique-name comparison and five of nine
for the first call with the original name. Metal won every identical
repeat comparison. A new name after an original-name build and its
repeats took 1.317 ms for KIR and 69.631 ms for Metal. Prior use of
the process alone did not predict the cost of the next Metal build.

Only the selected entry's name changed. This tests a new source identity
with unchanged arithmetic. System caches stayed enabled. The experiment
cannot establish which requests missed every cache or predict compile
time for arbitrary new algorithms. It excludes application-level reuse
of a retained pipeline or KIR artifact.

## Comparing the compiler stages

The earlier **1.98×** cost compared two versions of the KIR compiler
after parsing. For a closer comparison to that timer, the
[Rust benchmark](../../crates/fabimacptx-cli/examples/compile_scaling.rs)
times parameter packing and launch specialization through generation
of the Tier-1 binary, G13 code and USC descriptor. The
[Metal benchmark](scaling_metal.m) times function specialization and
compute pipeline creation after library creation. These stages produce
different artifacts and divide the work differently.

| Request | KIR after parsing | Metal after library creation | Faster path |
|---|---:|---:|---|
| First unique name | 1.102 ms | 21.576 ms | KIR 19.58× |
| Another unique name after the first unique build and repeats | 0.866 ms | 9.833 ms | KIR 11.36× |
| First call with the previously used name | 1.096 ms | 0.992 ms | Metal 1.10× |
| Identical repeat of the previously used name | 0.883 ms | 0.033 ms | Metal 26.51× |

The full times include KIR text parsing and verification or Metal source
library creation. Both exclude process startup, file I/O, fixture setup,
device acquisition, execution and validation. KIR uses release
`o3-cooperative`, strict FP32 and batch slot zero. Metal uses safe math
and a width function constant.

## Compiler cache

The follow-up compared [cached KIR](../../crates/kir-eval/src/compiler.rs),
the same API with capacity zero and the same Metal controls in rotated
order. These timings include source lookup and artifact retrieval. KIR
also collects instruction and occupancy metrics on misses. The original
experiment above timed the lowerer directly.

| Request | Cached KIR | Cache disabled | Matching Metal | KIR vs Metal |
|---|---:|---:|---:|---:|
| Identical original-name repeat | 1.645 µs | 1,324.895 µs | 47.232 µs | 28.72× |
| Identical unique-name repeat | 1.629 µs | 1,321.895 µs | 47.132 µs | 28.93× |
| First unique name | 1,679.272 µs | 1,672.897 µs | 67,446.688 µs | 40.16× |
| Another unique name after a unique first build and repeats | 1,473.156 µs | 1,308.837 µs | 20,672.686 µs | 14.03× |
| First call with the original name | 1,699.491 µs | 1,662.065 µs | 2,033.549 µs | 1.20× |

For identical original-name repeats, KIR retrieved compiled programs
**805× faster than rebuilding** and led matching Metal in all nine cases.
The initial [copying implementation](results/compile-cache-copy.csv) took
3.448 µs. Sharing immutable parsed modules cut this to 1.645 µs.
Miss costs remain measurable. The second unique build took 12.6% longer
with retention enabled. Workloads with little reuse can choose capacity zero.

The [final measurements](results/compile-cache.csv) cover 126 KIR sessions
with 2,646 hits and 252 misses in each cache. Every session missed on
the initial and renamed entries and hit on all 21 identical repeats.
All emitted bytes and USC descriptors matched the reviewed programs.
The Metal runner requested a library, function and pipeline on each call.
An application that already holds an executable or Metal pipeline can
skip these calls altogether. The ratios describe build requests, excluding
application execution, dispatch and output verification.

The release CLI also reported one parse and one compile for 64 copies
of `examples/kir/saxpy.kir` in a single `batch --g13 --O3` run, both
with and without `--case examples/kir/saxpy.case.json`. With that case,
`evolve --g13 --gens 10 --pop 16 --islands 3 --seed 7` recorded 92
compilation hits in 165 requests.

## Measurement and reproduction

The [runner](compile_scaling.py) rotates implementations over seven rounds
and reverses case order every other round. Each process makes one initial
build, 21 identical repeats, then a build with another unique name.
Each repeat result is the median of 21 calls before taking the median
across rounds. Totals use complete build timings. Stage medians may
therefore sum to a different value.

All 2,898 KIR builds matched the G13 bytes and descriptors previously
verified on hardware. The Metal runner made 5,474 builds, including the
original fixed-width controls. It dispatched the first and last pipeline
in every process and verified all 476 output arenas including guards.
The [CSV](results/compile-scaling.csv) gives microseconds and Metal/KIR
ratios. The [JSONL](results/compile-scaling.jsonl) preserves stage times
in nanoseconds. The `fixed` columns retain the original Metal controls.

Run from the repository root. The summary and tests work offline.

```sh
python3 -B benchmarks/cuda/compile_scaling.py --summary benchmarks/cuda/results/compile-scaling.jsonl
python3 -B benchmarks/cuda/compile_scaling.py --cache --summary benchmarks/cuda/results/compile-cache.jsonl
python3 -B -m unittest discover -s benchmarks/cuda -p 'test_compile_scaling.py'
```

For fresh measurements on the M1 Ultra, build both runners and use a
smoke pass to exercise the original names before recording seven rounds.
Only the Metal runner opens the GPU.

```sh
cargo build --offline --release -p fabimacptx-cli --example compile_scaling \
  --features o3-cooperative --target-dir target/scale-opt/compiler
clang -O2 -Wall -Wextra -Werror -fobjc-arc -framework Foundation -framework Metal \
  benchmarks/cuda/scaling_metal.m -o target/scale-opt/compiler/metal
python3 -B benchmarks/cuda/compile_scaling.py --smoke > target/scale-opt/compiler/smoke.jsonl
python3 -B benchmarks/cuda/compile_scaling.py --measure > target/scale-opt/compiler/measure.jsonl
python3 -B benchmarks/cuda/compile_scaling.py --summary target/scale-opt/compiler/measure.jsonl
python3 -B benchmarks/cuda/compile_scaling.py --cache --measure > target/scale-opt/compiler/cache.jsonl
python3 -B benchmarks/cuda/compile_scaling.py --cache --summary target/scale-opt/compiler/cache.jsonl
```
