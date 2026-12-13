// SPDX-License-Identifier: MIT OR Apache-2.0
//! Parallel batch evaluator (`fabimacptx batch`) for LLM- and GA-driven KIR/PTX variant search.
//!
//! Accepts either a directory of `.kir`/`.ptx` files or NDJSON (`{"id":"...","src":"..."}` /
//! `{"id":"...","path":"..."}`, including stdin `-`), runs parallel CPU `parse -> verify ->
//! interp -> G13 compile`, deduplicates identical compiled G13 binaries by 64-bit `code_hash`,
//! optionally benchmarks the top-`K` unique survivors in a single gated Apple Silicon IOGPU session
//! (`--live`), and emits one compact Pareto-ranked JSON line with failure histogram.

use crate::LevelArg;
use agx_iogpu::transport::{LiveKernelInput, MAX_LIVE_BATCH_KERNELS};
use kir::interp::FloatMode;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use crate::{err_json, format_mix_json, load_case_opt, read_input};
use kir_eval::json::{self, escape};
use kir_search::batch::{BatchReport, CandidateInput, evaluate_batch, mark_pareto_front};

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

pub(crate) fn cmd_batch(args: &[String]) -> ExitCode {
    let mut source: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut g13_mode = false;
    let mut level = LevelArg::default();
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
            flag if flag.starts_with("--O") => {
                if !level.set(flag) {
                    return ExitCode::FAILURE;
                }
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
                "usage: fabimacptx batch <dir|ndjson|-> [--case <f>|--case-json <j>] [--g13] [--O0|--O1|--O2|--O3] [--top K] [--live] [--iters N]"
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

    let BatchReport {
        mut survivors,
        valid_count,
        dups,
        mut fail_hist,
        mut fail_samples,
    } = match evaluate_batch(
        candidates,
        kernel_name,
        case.as_ref(),
        mode,
        level.level(),
        live_run,
    ) {
        Ok(report) => report,
        Err(e) => {
            println!("{}", err_json(e.stage, &e.message));
            return ExitCode::FAILURE;
        }
    };
    let mut live_meta = String::new();
    if live_run
        && !survivors.is_empty()
        && let Some(ref c) = case
    {
        let live_n = survivors.len().min(top_k).min(MAX_LIVE_BATCH_KERNELS);
        let mut live_inputs = Vec::with_capacity(live_n);
        for s in survivors.iter().take(live_n) {
            if let Some(kir_eval::LaunchBindings(ref tmpl, ref rebase, ref arena)) =
                s.uniform_template
            {
                live_inputs.push(LiveKernelInput {
                    id: s.id.clone(),
                    binary: s.metrics.silicon.clone(),
                    grid: c.launch().grid,
                    block: c.launch().block,
                    module_arena: arena.clone(),
                    uniform_template: tmpl.clone(),
                    rebase_offsets: rebase.clone(),
                });
            }
        }
        if live_inputs.len() != live_n {
            println!("{}", err_json("live_verify", "missing batch uniforms"));
            return ExitCode::FAILURE;
        }
        let (report, results) =
            match crate::measure_candidates(c, &live_inputs, live_iters, |slot| {
                survivors[slot].cpu_global.as_deref()
            }) {
                Ok(r) => r,
                Err(e) => {
                    println!("{}", err_json(e.stage, &e.message));
                    return ExitCode::FAILURE;
                }
            };
        let rc_delta = report
            .post_recovery_count
            .saturating_sub(report.pre_recovery_count);
        let mut live_passed = 0;
        for (candidate, result) in survivors.iter_mut().zip(results) {
            if result.passed() {
                live_passed += 1;
            } else {
                *fail_hist.entry("live_verify").or_insert(0) += 1;
                if fail_samples.len() < 8 {
                    fail_samples.push((
                        candidate.id.clone(),
                        "live_verify",
                        format!(
                            "live verification failed (guards={}, mismatches={}, max_ulp={})",
                            result.guards, result.mismatches, result.live_ulp
                        ),
                    ));
                }
            }
            candidate.live = Some(result);
        }
        let live_failed = live_n - live_passed;
        survivors.retain(|s| s.live.as_ref().is_none_or(|l| l.passed()));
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
        mark_pareto_front(&mut survivors);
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
    }

    let unique = survivors.len();
    let opt_label = level.label();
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
