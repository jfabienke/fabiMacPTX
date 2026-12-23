# Offline CI

The [workflow](../.github/workflows/ci.yml) runs on relevant pushes to
`main` and review-ready pull requests targeting `main`. New revisions
cancel superseded PR runs. Draft PRs use no runners. General documentation,
artwork, reference downloads and other paths outside the workflow filters
do not start CI. The published CUDA table and shared benchmark docs have
executable checks.

| Change | Automatic checks |
|---|---|
| Rust tests | Linux workspace Clippy and tests, plus Apple checks for platform tests |
| AMD compiler sources | Linux workspace and shared conformance |
| KIR core or G13 compiler sources | Linux workspace, shared conformance, CUDA smoke, bindings and macOS |
| Metal adapter | Apple checks and binding tests |
| CUDA fixture tests or coverage README | Linux CUDA unit tests |
| CI or workspace configuration | All applicable checks |

The [selector](../.github/ci/scope.py) combines paths across the entire
push or PR merge diff, including deletions. Missing history selects every
check. macOS and full coverage wait for Linux success. macOS checks the
Apple feature build, runtime tests and Objective-C adapter offline.

## Full coverage

On relevant main pushes the CUDA job runs the [pinned corpus](../benchmarks/cuda/README.md),
including all reviewed offline preflights. A newer eligible push cancels
the previous coverage job. To run every job on a branch before merging,
choose **Actions → CI → Run workflow** and select the branch. This does
not reserve a GPU or submit hardware work.

The CUDA job uses Linux ARM64, the host architecture that produced the
pinned PTX. With the same sources and CUDA 13.1 image tag, the x86-64 job
changed the PTX hashes of six modules used by 70 fixtures. Their case
data matched. Keep the architecture and complete module hashes pinned
when reproducing this check. Other Linux jobs can still use x86-64.

Only the generated PTX directory is cached. The exact key covers the sample
revision, runner architecture, rebuild scripts, list of samples, toolkit
checks, CUDA runner and pointwise inputs. A hit skips the NVIDIA checkout
and Docker build. The current compiler still replays the corpus. Diagnostics
are uploaded for failures and manual runs and expire after three days.

When adding a checked input, update both the workflow filters and the
selector. Test the routing with `python3 -B -m unittest discover -s .github/ci`
and lint the YAML with `actionlint`. If enabling required status checks,
account for GitHub leaving path-filtered workflows pending.
