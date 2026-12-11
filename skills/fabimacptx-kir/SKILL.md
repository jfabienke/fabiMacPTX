---
name: fabimacptx-kir
description: Tight, token-frugal LLM workflow for authoring, verifying, optimizing, and benchmarking native KIR/PTX GPU kernels on Apple Silicon via the `fabimacptx` JSON CLI.
---

# fabiMacPTX KIR Kernel Development Loop

Use `fabimacptx` as a tight, crash-proof JSON inner loop: **draft/lower -> check -> CPU interp (`--g13`) -> G13 compile (`-O2`) -> diff -> optional gated silicon bench**. Never touch live hardware until CPU `--g13` and G13 `-O2` compile both pass.

## 1. Build CLI Once
```sh
cargo build --release -p fabimacptx-cli
# Binary: target/release/fabimacptx  (zero external deps; offline-safe by default)
```

## 2. Core Commands (1-Line JSON Out, Stdin `-` Supported)

- **Bootstrap KIR from PTX:**
  `fabimacptx lower kernel.ptx > kernel.kir`
- **Fast syntax + SSA/dominance/type check (< 0.2 ms):**
  `fabimacptx check kernel.kir`
- **One-call inner loop (verify + CPU interp + Apple G13 `-O2` compile + occupancy/mix telemetry):**
  `fabimacptx eval kernel.kir --case case.json --g13 --O2 [--sched crit|min_reg|load_hoist|order] [--sb rr8|batch0|dual2]`
  - Returns `hash`, `si_b`, `gprs`, `reg_grp`, `occ_pct`, `simds`, `occ_lim` (`"none"|"reg"|"sh"`), `est_cyc`, `stall_cyc`, `mix` (`f32,i32,ld,st,tg,wait,bar,cf`), `fma_fused`, `dce`.
  - Add `--live [--iters 16]` (requires `--features live-iogpu` + `FABIMACPTX_LIVE_GO=1` + `FABIMACPTX_HOST_ALLOW`) to execute & benchmark the compiled kernel directly on Apple Silicon and verify live output + guard words (`min_ns`, `p50_ns`, `p90_ns`, `wall_us`, `buf_gbs`, `rc_delta`).
  - Add `--interp-only` when experimenting with KIR ops not yet in the Tier-1 G13 lowerer (e.g., warp shuffles or loops).
  - Use `--case-json '{...}'` inline to avoid temp files; add `--hex` only when inspecting encoded G13 bytes.
- **Parallel batch variant evaluation (directory of `.kir`/`.ptx` OR NDJSON `{"id","src"}` via file/stdin `-`):**
  `fabimacptx batch variants/ --case case.json --g13 --O2 --top 8 [--live --iters 16]`
  - Evaluates all variants in parallel across CPU cores, deduplicates identical compiled G13 binaries by `hash`, tags the Pareto front (`pareto:true`), summarizes errors in `fails` + up to 3 `fail_samples`, and (with `--live`) benchmarks up to 16 unique survivors in **one** IOGPU session.
- **Inner-loop MAP-Elites Genetic Algorithm (zero LLM tokens, deterministic `--seed`, optional `--live` A/B vs baseline):**
  `fabimacptx evolve seed.kir --case case.json --gens 10 --pop 16 --seed 42 --g13 [--tune-block] [--out-dir elites/] [--live --live-top 8 --iters 16]`
  - Evolves compiler tuning genes (`unroll`, `peep`, `sched`, `sb`, `coal`), KIR AST rewrites (`fuse_fma`, `split_fma`, `commute`, `swap`, `cse_const`, `ftz`, `unif`), and optional `block_x`, maintaining a MAP-Elites archive bucketed by `(reg_grp, sh_bucket, wait_bucket)`.
  - Exports top elite `.kir` files + `elites.json` to `--out-dir` for the outer LLM loop to inspect and structurally mutate next.
- **Equivalence + optimization delta (uses baseline `a` as oracle — no expected array needed):**
  `fabimacptx diff baseline.kir candidate.kir --case case.json --g13`
  - Returns `equiv`, `max_ulp_vs_a`, `same_bin`, and exact `delta` (`si_b`, `gprs`, `occ_pct`, `est_cyc`, `stall_cyc`).
- **Built-in Stage D2 live silicon sanity benchmark (dedicated test Mac only; requires `--features live-iogpu`):**
  `FABIMACPTX_LIVE_GO=1 FABIMACPTX_HOST_ALLOW="$(sysctl -n hw.model)" target/release/fabimacptx live-bench`

## 3. Compact `--case` JSON Schema
```json
{
  "grid": [2, 1, 1],
  "block": [8, 1, 1],
  "bufs": {
    "x": {"f32_lin": [0.0, 1.0, 16]},
    "y": {"f32_fill": [1.0, 16]}
  },
  "params": [{"u32": 12}, {"f32": 2.0}, {"buf": "x"}, {"buf": "y"}],
  "check": {"buf": "y", "max_ulp": 0, "f32": [1.0, 3.0, ...]}
}
```
Buffer generators: `f32`, `u32`, `f32_fill:[v,n]`, `f32_lin:[start,step,n]`, `u32_fill:[v,n]`, `u32_lin:[start,step,n]`, `zeros:bytes`.
Param kinds: `u32`, `i32`, `f32`, `u64`, `buf` (resolves to 64-bit byte offset in global memory).

## 4. KIR v1 Minimal Cheat Sheet (Full Spec: `docs/kir-spec.md`)
```text
kir 1
kernel <name> <shared_b> <local_b> <param_b>
param <name> <ty> <off> <sz>
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i32 = load gpu relaxed %1
  %3:i32 = special tid.x
  %4:pred = cmp ge true false %3 %2
  cond %4 ^2 | ^1
block ^1
  ...
  br ^2
block ^2
  ret
end
```
- **Types:** `pred`, `i8..i64`, `f16`, `bf16`, `f32`, `f64`, `v<N>.<scalar>`, `ptr.{global,shared,local,param,const,generic}`.
- **Uniformity suffix:** optional `:uniform` / `:varying` on defs (`%id:ty:uniform`).
- **ALU:** `alu <op> <signed> <signed_rhs> <rne|rz|rm|rp|rna> <ftz> <sat> %a %b [%c]`
- **Convert:** `cvt <from_s> <to_s> <integral> <round> <ftz> <sat> %x`
- **Memory:** `load <cta|gpu|sys> <relaxed|acquire|release|acq_rel|sc> %ptr`, `= store <scope> <order> %ptr %val`
- **Barriers:** `= barrier sync false true %id_zero`, `= warpbarrier %mask`

## 5. Optimization, Batch Search & Repair Protocol
1. **Parse/Verify error:** Read `"stage"` + `"err"`, fix exact `%id`/dominance/type, re-run `eval`.
2. **Interp mismatch:** Inspect `"first":{"idx","exp","got","exp_hex","got_hex"}`; check `--g13` FTZ/rounding vs `--ptx` and tail-lane bounds.
3. **Codegen optimization:** Use `occ_pct` / `occ_lim` / `mix` / `stall_cyc` to choose mutations:
   - `occ_lim == "reg"` -> shrink live ranges, drop temporaries, fuse `mul`+`add` -> `fma`.
   - `occ_lim == "sh"` -> shrink threadgroup SRAM footprint or raise threads/TG.
   - high `stall_cyc` / `wait` -> issue independent loads earlier before consumers.
   Verify with `fabimacptx diff baseline.kir candidate.kir --case case.json --g13`; keep only when `equiv == true` and `same_bin == false` with improved Pareto metrics.
4. **Two-level Hybrid Optimization (Outer LLM + Inner Rust MAP-Elites GA):**
   - **Outer LLM:** Propose 2–6 structural KIR seed architectures (tiling, vectorization, shared-memory reuse, fusion) and screen them with `fabimacptx batch`.
   - **Inner GA (`0` LLM tokens):** Run `fabimacptx evolve seeds/ --case case.json --gens 12 --pop 24 --out-dir elites/ [--live]` to automatically optimize compiler knobs + local KIR structure across MAP-Elites niches and promote top unique elites to Apple Silicon.
   - Read `elites/elites.json` + top `.kir` files back into the outer LLM for the next structural leap.
5. **Templates:** Start from verified examples in `examples/kir/` (`saxpy.kir`, `vec_add.kir`, `shared_reverse.kir`).
