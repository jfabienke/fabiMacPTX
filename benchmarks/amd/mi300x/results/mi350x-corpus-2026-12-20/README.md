# MI350X physical CUDA Samples validation

The [corrected replay](../mi350x-corpus-corrected-2026-12-20/README.md) passed
all 744 cases twice. The original observations below are retained for comparison.

On 20 December 2026 UTC, one Runpod MI350X ran all 744 pinned cases
twice. **717/744 cases (96.37%) and 608/634 PTX entries (95.90%)**
passed both sweeps. An entry passes only if every one of its cases passed
on every repetition. These are native gfx950 kernels submitted through HIP.
The original CUDA host applications and the Linux CUDA shim were outside
this test.

| Hardware result | First | Repeat | Passed both |
|---|---:|---:|---:|
| Cases | 717/744 | 720/744 | 717/744 |
| Entries | 608/634 | 611/634 | 608/634 |
| Cases with mismatches | 27 | 24 | |
| Launch or guard errors | 0 | 0 | |

[All timings and failure counts](timings.csv) use zero-based case indices.
The [first sweep](results.jsonl) and [repeat](repeat/results.jsonl) contain
the warmups, every timed stage, object and fixture hashes, and the first
difference per failing allocation. Both files matched their on-pod SHA-256
digests after transfer. See the [HIP probe](device.json) and
[repeat probe](repeat/device.json). ROCm 7.1.1 reported AMD Radeon Graphics,
gfx950:sramecc+:xnack-, 256 CUs, wave64 and 309,220,868,096 bytes.
Runpod identified the device as MI350X.

## Benchmarks

Each sweep ran one warmup and 11 timed repetitions for every case.
714 cases used one dispatch and 30 used two. This gives 18,576 physical
dispatches including warmups, with 17,028 timed. Each HIP event interval
covers one dispatch. Sum the intervals per repetition, then take the
median of the 11 totals. Only the 717 cases that passed both sweeps
contribute to the summaries below.

| Case or statistic | First µs | Repeat µs |
|---|---:|---:|
| Median of case medians | 20.201 | 20.241 |
| 95th percentile of case medians | 2,584.752 | 2,586.191 |
| 0 · VecAdd_kernel | 6.400 | 6.440 |
| 445 · matrixMul_bs32_64bit | 92.681 | 93.001 |
| 44 · MatrixMulAsyncCopyLargeChunkAWBarrier | 53,451.279 | 54,090.111 |

Compilation, loading, allocation, transfers and comparisons are outside
the timed region. Event and queue overhead can dominate short launches.
These small correctness fixtures vary widely in size and work. The medians
describe latency on these inputs only. No NVIDIA or ROCm baseline was timed.

## Failure analysis

Every failing case had a global memory difference. 18 differed on all
24 attempts. Nine varied across attempts. No wider tolerance was applied.
A different byte establishes a disagreement with decoded execution. Root
causes require further isolation.

| Observation | Case indices |
|---|---|
| Failed the first sweep, passed the entire repeat | 383, 384, 389 |
| Other intermittent mismatches | 382, 403, 542, 543, 649, 651 |
| Device fault buffer also differed in at least one sweep | 383, 384, 388, 389, 523, 542, 649, 651 |
| Always mismatched | 368, 387, 388, 390, 391, 398, 399, 420, 513, 523, 551–554, 597, 598, 605, 743 |

Start with the three cooperative kernels that changed outcome between
sweeps and the other fault-buffer differences. Check synchronization and
device fault paths before investigating numerical tolerance. For example,
case 403 first differed by one bit in a float, while several volume-rendering
cases returned the original 0xDEADBEEF word at the first mismatch.

## Reproduction

Use the [pinned corpus and case-free compilation procedure](../../../../../docs/amd-general-coverage.md).
From the repository root, with the original 744 fixtures and matching
`target/amd-general.jsonl`, export into a fresh `target/hip-corpus`.

```sh
cargo build --offline --release -p fabimacptx-cli --features hardware-fixtures
python3 -B benchmarks/amd/mi300x/package_corpus.py
python3 -B target/hip-corpus/run_corpus.py --check
```

The exporter checks each HSACO fingerprint against the case-free build.
It captures dispatch geometry and ABI arguments, initial memory and final
decoded memory. Only pointer arguments are relocated. Each repetition
restores the original inputs, runs every stage in order, and checks all
returned bytes, including constants, fault and spill buffers where present,
plus 256-byte canaries at both ends. Exit-only cases check completion.
The 744 fixture identities and 604 distinct object hashes are in the CSV.

Transfer the archive to a dedicated MI350X with HIP and Python 3, verify
its printed SHA-256 before extraction and run the following in a fresh
directory. The measured archive SHA-256 was
`f95524e13be81330d20b991846ff465ad50ccff21b7617856cefe9f7b4045626`.
The original image was `rocm/dev-ubuntu-24.04:7.1.1-complete`.

```sh
tar xzf hip-corpus.tar.gz
cd corpus
hipcc --offload-arch=gfx950 -O2 hip_probe.cpp -o hip_probe
hipcc --offload-arch=gfx950 -O2 -shared -fPIC corpus_launch.cpp -o corpus_launch.so
python3 -Bu run_corpus.py
mkdir repeat
(cd repeat && python3 -Bu ../run_corpus.py)
```

Collect both pairs of `device.json` and `results.jsonl`, preserving the
`repeat/` directory. A complete journal can contain mismatches. Rebuild
the CSV and check the totals from the repository root with
`python3 -B benchmarks/amd/mi300x/summarize_corpus.py RESULTS_DIRECTORY`.
