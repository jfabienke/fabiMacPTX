// SPDX-License-Identifier: MIT OR Apache-2.0
//! Parallel batch evaluator (`fabimacptx batch`) for LLM- and GA-driven KIR/PTX variant search.
//!
//! Accepts either a directory of `.kir`/`.ptx` files or NDJSON (`{"id":"...","src":"..."}` /
//! `{"id":"...","path":"..."}`, including stdin `-`), runs parallel CPU `parse -> verify ->
//! interp -> G13 compile`, deduplicates identical compiled G13 binaries by 64-bit `code_hash`,
//! optionally benchmarks the top-`K` unique survivors in a single gated Apple Silicon IOGPU session
//! (`--live`), and emits one compact Pareto-ranked JSON line with failure histogram.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::thread;

use agx_codegen::OptLevel;
use agx_iogpu::transport::{LiveKernelInput, MAX_LIVE_BATCH_KERNELS, run_live_kir_batch};
use kir::interp::FloatMode;

use crate::case::{CaseSpec, pack_uniform_template_for_live};
use crate::json::{self, escape};
use crate::{
    CompileMetrics, case_tg_threads, compile_for_g13, err_json, format_mix_json, load_case_opt,
    parse_module_auto, read_input, run_agx_sim_differential, run_cpu_case, select_kernel,
    verify_output_against_case,
};

pub(crate) struct CandidateInput {
    pub id: String,
    pub thought: String,
    pub src: Result<String, (&'static str, String)>,
}

struct LiveSummary {
    ok: bool,
    guards: bool,
    live_ulp: u32,
    mismatches: usize,
    min_ns: u64,
    p50_ns: u64,
    p90_ns: u64,
    wall_us: u64,
}

struct EvalSuccess {
    id: String,
    thought: String,
    order: usize,
    int_us: u64,
    max_ulp: u32,
    metrics: CompileMetrics,
    uniform_template: Option<(Vec<u8>, Vec<usize>)>,
    cpu_global: Option<Vec<u8>>,
    dup_count: usize,
    pareto: bool,
    live: Option<LiveSummary>,
}

enum EvalOutcome {
    Ok(Box<EvalSuccess>),
    Fail {
        id: String,
        stage: &'static str,
        err: String,
    },
}

fn apply_patches(base: &str, patch_val: &json::Val) -> Result<String, (&'static str, String)> {
    let items = patch_val.as_arr().map_err(|e| ("patch", e))?;
    if items.is_empty() {
        return Err(("patch", "patch array must be non-empty".to_owned()));
    }
    let mut cur = base.to_owned();
    for (idx, item) in items.iter().enumerate() {
        let obj = item.as_obj().map_err(|e| ("patch", e))?;
        let find = obj
            .get("find")
            .ok_or_else(|| ("patch", format!("patch[{idx}] missing `find`")))?
            .as_str()
            .map_err(|e| ("patch", e))?;
        let replace = obj
            .get("replace")
            .ok_or_else(|| ("patch", format!("patch[{idx}] missing `replace`")))?
            .as_str()
            .map_err(|e| ("patch", e))?;
        if find.is_empty() || !cur.contains(find) {
            return Err((
                "patch",
                format!("patch[{idx}] target substring not found in parent"),
            ));
        }
        cur = cur.replacen(find, replace, 1);
    }
    Ok(cur)
}

pub(crate) fn load_candidates_with_resolver<F>(
    source_arg: &str,
    resolve_parent: F,
) -> Result<Vec<CandidateInput>, String>
where
    F: Fn(&str) -> Result<String, String>,
{
    let path = Path::new(source_arg);
    if source_arg != "-" && path.is_dir() {
        let mut entries = Vec::new();
        let rd = fs::read_dir(path).map_err(|e| format!("read dir `{source_arg}` failed: {e}"))?;
        for entry in rd {
            let entry = entry.map_err(|e| format!("dir entry error: {e}"))?;
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let Some(ext) = p.extension().and_then(|s| s.to_str()) else {
                continue;
            };
            if ext != "kir" && ext != "ptx" {
                continue;
            }
            entries.push(p);
        }
        entries.sort();
        let mut out = Vec::with_capacity(entries.len());
        for p in entries {
            let id = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unnamed")
                .to_owned();
            let src = fs::read_to_string(&p)
                .map_err(|e| ("read", format!("read `{}` failed: {e}", p.display())));
            out.push(CandidateInput {
                id,
                thought: String::new(),
                src,
            });
        }
        return Ok(out);
    }

    if source_arg != "-"
        && path.is_file()
        && matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("kir" | "ptx")
        )
    {
        let id = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cand")
            .to_owned();
        let src = fs::read_to_string(path)
            .map_err(|e| ("read", format!("read `{source_arg}` failed: {e}")));
        return Ok(vec![CandidateInput {
            id,
            thought: String::new(),
            src,
        }]);
    }

    let raw = read_input(source_arg)?;
    let mut out = Vec::new();
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let fallback_id = format!("line_{}", line_idx + 1);
        let parsed = match json::parse(trimmed) {
            Ok(v) => v,
            Err(e) => {
                out.push(CandidateInput {
                    id: fallback_id,
                    thought: String::new(),
                    src: Err(("json", e)),
                });
                continue;
            }
        };
        let Ok(obj) = parsed.as_obj() else {
            out.push(CandidateInput {
                id: fallback_id,
                thought: String::new(),
                src: Err(("json", "NDJSON line must be a JSON object".to_owned())),
            });
            continue;
        };
        let id = obj
            .get("id")
            .and_then(|v| v.as_str().ok())
            .map_or(fallback_id, str::to_owned);
        let thought = obj
            .get("thought")
            .and_then(|v| v.as_str().ok())
            .unwrap_or("")
            .to_owned();
        if let Some(src_val) = obj.get("src") {
            let src = src_val.as_str().map(str::to_owned).map_err(|e| ("json", e));
            out.push(CandidateInput { id, thought, src });
        } else if let Some(path_val) = obj.get("path") {
            let src = match path_val.as_str() {
                Ok(p) => fs::read_to_string(p).map_err(|e| ("read", format!("read `{p}`: {e}"))),
                Err(e) => Err(("json", e)),
            };
            out.push(CandidateInput { id, thought, src });
        } else if let (Some(parent_val), Some(patch_val)) = (obj.get("parent"), obj.get("patch")) {
            let src = match parent_val.as_str() {
                Ok(p) => match resolve_parent(p) {
                    Ok(base) => apply_patches(&base, patch_val),
                    Err(e) => Err(("read", e)),
                },
                Err(e) => Err(("json", e)),
            };
            out.push(CandidateInput { id, thought, src });
        } else {
            out.push(CandidateInput {
                id,
                thought,
                src: Err((
                    "json",
                    "NDJSON object requires `src`, `path`, or `parent`+`patch`".to_owned(),
                )),
            });
        }
    }
    Ok(out)
}

fn load_candidates(source_arg: &str) -> Result<Vec<CandidateInput>, String> {
    load_candidates_with_resolver(source_arg, |p| {
        fs::read_to_string(p).map_err(|e| format!("read parent `{p}`: {e}"))
    })
}

fn eval_one_candidate(
    order: usize,
    cand: &CandidateInput,
    kernel_name: Option<&str>,
    case: Option<&CaseSpec>,
    mode: FloatMode,
    opt_level: OptLevel,
    need_live_prep: bool,
) -> EvalOutcome {
    let src = match &cand.src {
        Ok(s) => s.as_str(),
        Err((stage, msg)) => {
            return EvalOutcome::Fail {
                id: cand.id.clone(),
                stage,
                err: msg.clone(),
            };
        }
    };
    let (module, _) = match parse_module_auto(src) {
        Ok(v) => v,
        Err((stage, msg)) => {
            return EvalOutcome::Fail {
                id: cand.id.clone(),
                stage,
                err: msg,
            };
        }
    };
    let kernel = match select_kernel(&module, kernel_name) {
        Ok(k) => k,
        Err(msg) => {
            return EvalOutcome::Fail {
                id: cand.id.clone(),
                stage: "kernel",
                err: msg,
            };
        }
    };

    let mut int_us = 0u64;
    let mut max_ulp = 0u32;
    let mut cpu_global = None;
    if let Some(c) = case {
        let (global, us) = match run_cpu_case(&module, kernel, c, mode) {
            Ok(v) => v,
            Err(msg) => {
                return EvalOutcome::Fail {
                    id: cand.id.clone(),
                    stage: "interp",
                    err: msg,
                };
            }
        };
        int_us = us;
        if c.check.is_some() {
            match verify_output_against_case(c, &global, None) {
                Ok(rep) => {
                    if !rep.ok {
                        let first_info = rep
                            .first
                            .map_or_else(String::new, |m| format!(" at idx {}", m.idx));
                        return EvalOutcome::Fail {
                            id: cand.id.clone(),
                            stage: "interp",
                            err: format!(
                                "mismatch (max_ulp={}, count={}{first_info})",
                                rep.max_ulp, rep.mismatches
                            ),
                        };
                    }
                    max_ulp = rep.max_ulp;
                }
                Err(msg) => {
                    return EvalOutcome::Fail {
                        id: cand.id.clone(),
                        stage: "check",
                        err: msg,
                    };
                }
            }
        }
        cpu_global = Some(global);
    }

    let metrics = match compile_for_g13(kernel, opt_level, case_tg_threads(case)) {
        Ok(m) => m,
        Err(msg) => {
            return EvalOutcome::Fail {
                id: cand.id.clone(),
                stage: "codegen",
                err: msg,
            };
        }
    };

    if let (Some(c), Some(ref_global)) = (case, cpu_global.as_deref()) {
        match run_agx_sim_differential(kernel, &metrics, c, ref_global) {
            Ok(rep) if rep.ok => {}
            Ok(rep) => {
                return EvalOutcome::Fail {
                    id: cand.id.clone(),
                    stage: "sim_diff",
                    err: format!(
                        "tier1 sim diverged from KIR interp (sim_ulp={}, count={})",
                        rep.max_ulp, rep.mismatches
                    ),
                };
            }
            Err(msg) => {
                return EvalOutcome::Fail {
                    id: cand.id.clone(),
                    stage: "sim_diff",
                    err: msg,
                };
            }
        }
    }

    let uniform_template = if need_live_prep && let Some(c) = case {
        match pack_uniform_template_for_live(
            kernel,
            metrics.uniform_regs,
            metrics.ntid_uniform_base,
            c,
        ) {
            Ok(v) => Some(v),
            Err(msg) => {
                return EvalOutcome::Fail {
                    id: cand.id.clone(),
                    stage: "case",
                    err: msg,
                };
            }
        }
    } else {
        None
    };

    EvalOutcome::Ok(Box::new(EvalSuccess {
        id: cand.id.clone(),
        thought: cand.thought.clone(),
        order,
        int_us,
        max_ulp,
        metrics,
        uniform_template,
        cpu_global,
        dup_count: 1,
        pareto: false,
        live: None,
    }))
}

fn mark_pareto_front(items: &mut [EvalSuccess], use_live: bool) {
    let n = items.len();
    for i in 0..n {
        if use_live && items[i].live.as_ref().is_some_and(|l| !l.ok) {
            items[i].pareto = false;
            continue;
        }
        let a_is_live = use_live && items[i].live.is_some();
        let (a_perf, a_gprs, a_bytes) = if a_is_live && let Some(ref l) = items[i].live {
            (l.p50_ns, items[i].metrics.gprs, items[i].metrics.si_bytes)
        } else {
            (
                items[i].metrics.est_cycles,
                items[i].metrics.gprs,
                items[i].metrics.si_bytes,
            )
        };
        let mut dominated = false;
        for (j, other) in items.iter().enumerate() {
            if i == j {
                continue;
            }
            let b_is_live = use_live && other.live.is_some();
            // Keep measured (ns) and static (est_cycles) Pareto fronts dimensionally separate.
            if a_is_live != b_is_live {
                continue;
            }
            let (b_perf, b_gprs, b_bytes) = if b_is_live && let Some(ref l) = other.live {
                if !l.ok {
                    continue;
                }
                (l.p50_ns, other.metrics.gprs, other.metrics.si_bytes)
            } else {
                (
                    other.metrics.est_cycles,
                    other.metrics.gprs,
                    other.metrics.si_bytes,
                )
            };
            let le_all = b_perf <= a_perf && b_gprs <= a_gprs && b_bytes <= a_bytes;
            let lt_any = b_perf < a_perf || b_gprs < a_gprs || b_bytes < a_bytes;
            if le_all && lt_any {
                dominated = true;
                break;
            }
        }
        items[i].pareto = !dominated;
    }
}

pub(crate) fn cmd_batch(args: &[String]) -> ExitCode {
    let mut source: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut g13_mode = false;
    let mut opt_level = OptLevel::O2 { unroll_factor: 4 };
    let mut opt_label = "O2";
    let mut top_k: usize = 8;
    let mut live_run = false;
    let mut live_iters: u32 = 16;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--kernel" | "-k" => {
                i += 1;
                kernel_name = args.get(i).map(String::as_str);
            }
            "--case" | "-c" => {
                i += 1;
                case_path = args.get(i).map(String::as_str);
            }
            "--case-json" => {
                i += 1;
                case_inline = args.get(i).map(String::as_str);
            }
            "--g13" => g13_mode = true,
            "--ptx" => g13_mode = false,
            "--O0" => {
                opt_level = OptLevel::O0;
                opt_label = "O0";
            }
            "--O2" => {
                opt_level = OptLevel::O2 { unroll_factor: 4 };
                opt_label = "O2";
            }
            "--top" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--top expects a positive integer"));
                    return ExitCode::FAILURE;
                };
                top_k = v.clamp(1, 64);
            }
            "--live" => live_run = true,
            "--iters" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) else {
                    println!("{}", err_json("args", "--iters expects a positive integer"));
                    return ExitCode::FAILURE;
                };
                live_iters = v;
            }
            other if source.is_none() && (!other.starts_with('-') || other == "-") => {
                source = Some(other);
            }
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(src_arg) = source else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx batch <dir|ndjson|-> [--case <f>|--case-json <j>] [--g13] [--O0|--O2] [--top K] [--live] [--iters N]"
            )
        );
        return ExitCode::FAILURE;
    };

    let case = match load_case_opt(case_path, case_inline) {
        Ok(c) => c,
        Err(e) => {
            println!("{}", err_json("case", &e));
            return ExitCode::FAILURE;
        }
    };
    if live_run && case.is_none() {
        println!(
            "{}",
            err_json("args", "--live requires --case or --case-json")
        );
        return ExitCode::FAILURE;
    }

    let candidates = match load_candidates(src_arg) {
        Ok(c) => c,
        Err(e) => {
            println!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };
    let total = candidates.len();
    if total == 0 {
        println!("{}", err_json("batch", "no candidates found"));
        return ExitCode::FAILURE;
    }

    let mode = if g13_mode {
        FloatMode::G13
    } else {
        FloatMode::Ptx
    };

    // Parallel CPU evaluation across available cores using `std::thread::scope` (zero external
    // dependencies).
    let n_threads = thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(total);
    let chunk_size = total.div_ceil(n_threads);
    let mut outcomes: Vec<EvalOutcome> = Vec::with_capacity(total);
    thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for (chunk_idx, chunk) in candidates.chunks(chunk_size).enumerate() {
            let base_order = chunk_idx * chunk_size;
            let case_ref = case.as_ref();
            handles.push(s.spawn(move || {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(off, cand)| {
                        eval_one_candidate(
                            base_order + off,
                            cand,
                            kernel_name,
                            case_ref,
                            mode,
                            opt_level,
                            live_run,
                        )
                    })
                    .collect::<Vec<_>>()
            }));
        }
        for h in handles {
            if let Ok(part) = h.join() {
                outcomes.extend(part);
            }
        }
    });

    let mut valid_count = 0usize;
    let mut fail_hist: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut fail_samples: Vec<(String, &'static str, String)> = Vec::new();
    let mut by_hash: BTreeMap<u64, EvalSuccess> = BTreeMap::new();
    let mut dups = 0usize;

    for outcome in outcomes {
        match outcome {
            EvalOutcome::Ok(s) => {
                valid_count += 1;
                let h = s.metrics.code_hash;
                if let Some(existing) = by_hash.get_mut(&h) {
                    existing.dup_count += 1;
                    if s.order < existing.order {
                        let count = existing.dup_count;
                        *existing = *s;
                        existing.dup_count = count;
                    }
                    dups += 1;
                } else {
                    by_hash.insert(h, *s);
                }
            }
            EvalOutcome::Fail { id, stage, err } => {
                *fail_hist.entry(stage).or_insert(0) += 1;
                if fail_samples.len() < 3 {
                    fail_samples.push((id, stage, err));
                }
            }
        }
    }

    let mut survivors: Vec<EvalSuccess> = by_hash.into_values().collect();
    survivors.sort_by(|a, b| {
        a.metrics
            .est_cycles
            .cmp(&b.metrics.est_cycles)
            .then_with(|| a.metrics.gprs.cmp(&b.metrics.gprs))
            .then_with(|| a.metrics.si_bytes.cmp(&b.metrics.si_bytes))
            .then_with(|| a.order.cmp(&b.order))
    });

    let mut live_meta = String::new();
    if live_run
        && !survivors.is_empty()
        && let Some(ref c) = case
    {
        let live_n = survivors.len().min(top_k).min(MAX_LIVE_BATCH_KERNELS);
        let mut live_inputs = Vec::with_capacity(live_n);
        for s in survivors.iter().take(live_n) {
            if let Some((ref tmpl, ref rebase)) = s.uniform_template {
                live_inputs.push(LiveKernelInput {
                    id: s.id.clone(),
                    binary: s.metrics.silicon.clone(),
                    grid: c.launch.grid,
                    block: c.launch.block,
                    uniform_template: tmpl.clone(),
                    rebase_offsets: rebase.clone(),
                });
            }
        }
        let report = match run_live_kir_batch(&c.global_init, &live_inputs, live_iters) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", err_json("live", &e.to_string()));
                return ExitCode::FAILURE;
            }
        };
        let rc_delta = report
            .post_recovery_count
            .saturating_sub(report.pre_recovery_count);
        let mut live_passed: usize = 0;
        let mut live_failed: usize = 0;
        for (slot, res) in report.results.iter().enumerate() {
            let chk = match verify_output_against_case(
                c,
                &res.output_global,
                survivors[slot].cpu_global.as_deref(),
            ) {
                Ok(r) => r,
                Err(e) => {
                    println!("{}", err_json("live_check", &e));
                    return ExitCode::FAILURE;
                }
            };
            let ok = res.guards_ok && chk.ok;
            if ok {
                live_passed += 1;
                survivors[slot].live = Some(LiveSummary {
                    ok: true,
                    guards: res.guards_ok,
                    live_ulp: chk.max_ulp,
                    mismatches: chk.mismatches,
                    min_ns: res.gpu_min_ns,
                    p50_ns: res.gpu_p50_ns,
                    p90_ns: res.gpu_p90_ns,
                    wall_us: res.wall_med_us,
                });
            } else {
                live_failed += 1;
                *fail_hist.entry("live_verify").or_insert(0) += 1;
                if fail_samples.len() < 8 {
                    fail_samples.push((
                        survivors[slot].id.clone(),
                        "live_verify",
                        format!(
                            "live verification failed (guards={}, mismatches={}, max_ulp={})",
                            res.guards_ok, chk.mismatches, chk.max_ulp
                        ),
                    ));
                }
                survivors[slot].live = Some(LiveSummary {
                    ok: false,
                    guards: res.guards_ok,
                    live_ulp: chk.max_ulp,
                    mismatches: chk.mismatches,
                    min_ns: res.gpu_min_ns,
                    p50_ns: res.gpu_p50_ns,
                    p90_ns: res.gpu_p90_ns,
                    wall_us: res.wall_med_us,
                });
            }
        }
        // Exclude all live-failed candidates from survivors and Pareto selection.
        survivors.retain(|s| s.live.as_ref().is_none_or(|l| l.ok));
        let _ = write!(
            live_meta,
            ",\"live\":{{\"dev\":{},\"tested\":{},\"passed\":{live_passed},\"failed\":{live_failed},\"iters\":{},\"rc_delta\":{rc_delta}}}",
            escape(&report.device_name),
            report.results.len(),
            report.timed_iters
        );
        survivors.sort_by(|a, b| match (&a.live, &b.live) {
            (Some(la), Some(lb)) => la
                .p50_ns
                .cmp(&lb.p50_ns)
                .then_with(|| la.min_ns.cmp(&lb.min_ns)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => a.metrics.est_cycles.cmp(&b.metrics.est_cycles),
        });
        mark_pareto_front(&mut survivors, true);
        if live_passed == 0 {
            println!(
                "{}",
                err_json(
                    "live_verify",
                    "all live-tested batch candidates failed verification"
                )
            );
            return ExitCode::FAILURE;
        }
    } else {
        mark_pareto_front(&mut survivors, false);
    }

    let unique = survivors.len();
    let mut out = format!(
        "{{\"ok\":{},\"opt\":\"{opt_label}\",\"total\":{total},\"valid\":{valid_count},\"unique\":{unique},\"dups\":{dups}{live_meta},\"fails\":{{",
        unique > 0
    );
    for (idx, (stage, count)) in fail_hist.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}:{count}", escape(stage));
    }
    out.push('}');

    if !fail_samples.is_empty() {
        out.push_str(",\"fail_samples\":[");
        for (idx, (id, stage, err)) in fail_samples.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{},\"stage\":{},\"err\":{}}}",
                escape(id),
                escape(stage),
                escape(err)
            );
        }
        out.push(']');
    }

    out.push_str(",\"top\":[");
    for (idx, s) in survivors.iter().take(top_k).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let m = &s.metrics;
        let _ = write!(
            out,
            "{{\"id\":{},\"hash\":\"{:016x}\",\"dups\":{},\"pareto\":{},\"si_b\":{},\"gprs\":{},\"reg_grp\":{},\"occ_pct\":{},\"simds\":{},\"est_cyc\":{},\"stall_cyc\":{},\"mix\":{},\"fma_fused\":{},\"dce\":{},\"int_us\":{},\"max_ulp\":{}",
            escape(&s.id),
            m.code_hash,
            s.dup_count,
            s.pareto,
            m.si_bytes,
            m.gprs,
            m.occ.reg_groups,
            m.occ.occ_pct,
            m.occ.max_simds,
            m.est_cycles,
            m.stall_cycles,
            format_mix_json(m.mix),
            m.fma_fused,
            m.dce,
            s.int_us,
            s.max_ulp
        );
        if !s.thought.is_empty() {
            let _ = write!(out, ",\"thought\":{}", escape(&s.thought));
        }
        if let Some(ref l) = s.live {
            let _ = write!(
                out,
                ",\"live_ok\":{},\"guards\":{},\"live_ulp\":{},\"mismatches\":{},\"min_ns\":{},\"p50_ns\":{},\"p90_ns\":{},\"wall_us\":{}",
                l.ok, l.guards, l.live_ulp, l.mismatches, l.min_ns, l.p50_ns, l.p90_ns, l.wall_us
            );
        }
        out.push('}');
    }
    out.push_str("]}");
    println!("{out}");

    if unique > 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
