// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency MAP-Elites Genetic Algorithm engine (`fabimacptx evolve`) for inner-loop KIR
//! and Apple G13 backend optimization, designed to pair with an outer LLM loop.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use agx_codegen::OptTune;
use agx_iogpu::transport::{LiveKernelInput, MAX_LIVE_BATCH_KERNELS};
use kir::interp::FloatMode;

use crate::{err_json, format_mix_json, load_case_opt, read_input};
use kir_eval::{json::escape, parse_module_auto};
use kir_search::{EvaluatedElite, SearchOptions, SearchReport, Seed, ValidationStatus, evolve};

fn load_seed_modules(source: &str, kernel_name: Option<&str>) -> Result<Vec<Seed>, String> {
    let mut raw_items: Vec<(String, String)> = Vec::new();
    let path = Path::new(source);
    if source != "-" && path.is_dir() {
        let mut files = Vec::new();
        let rd = fs::read_dir(path).map_err(|e| format!("read dir `{source}` failed: {e}"))?;
        for entry in rd {
            let p = entry.map_err(|e| format!("dir entry: {e}"))?.path();
            if p.is_file() && matches!(p.extension().and_then(|s| s.to_str()), Some("kir" | "ptx"))
            {
                files.push(p);
            }
        }
        files.sort();
        for p in files {
            let id = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("seed")
                .to_owned();
            let src = fs::read_to_string(&p)
                .map_err(|e| format!("read `{}` failed: {e}", p.display()))?;
            raw_items.push((id, src));
        }
    } else {
        let src = read_input(source)?;
        let id = if source == "-" {
            "seed".to_owned()
        } else {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("seed")
                .to_owned()
        };
        raw_items.push((id, src));
    }

    if raw_items.is_empty() {
        return Err("no seed kernels found".to_owned());
    }

    let mut out = Vec::with_capacity(raw_items.len());
    for (id, src) in raw_items {
        let (module, _) =
            parse_module_auto(&src).map_err(|(stage, msg)| format!("{id} ({stage}): {msg}"))?;

        out.push(Seed::new(&id, module, kernel_name).map_err(|e| format!("{id}: {}", e.message))?);
    }
    Ok(out)
}

fn format_tune_json(t: OptTune) -> String {
    format!(
        "{{\"unroll\":{},\"peep\":{},\"sched\":{},\"sb\":{},\"coal\":{}}}",
        t.unroll_factor,
        t.peephole,
        escape(t.schedule.as_str()),
        escape(t.scoreboard.as_str()),
        t.coalesce_moves
    )
}

fn format_elite_json(e: &EvaluatedElite, id: &str) -> String {
    let m = &e.metrics;
    let mut s = format!(
        "{{\"id\":{},\"hash\":\"{:016x}\",\"niche\":[{},{},{}],\"lineage\":{},\"tune\":{},\"blk_x\":{},\"si_b\":{},\"gprs\":{},\"reg_grp\":{},\"occ_pct\":{},\"simds\":{},\"est_cyc\":{},\"stall_cyc\":{},\"mix\":{},\"fma_fused\":{},\"dce\":{}",
        escape(id),
        m.code_hash,
        e.niche.reg_grp,
        e.niche.sh_bucket,
        e.niche.wait_bucket,
        escape(&e.genome.lineage),
        format_tune_json(e.genome.tune),
        e.block[0],
        m.si_bytes,
        m.gprs,
        m.occ.reg_groups,
        m.occ.occ_pct,
        m.occ.max_simds,
        m.est_cycles,
        m.stall_cycles,
        format_mix_json(m.mix),
        m.fma_fused,
        m.dce
    );
    if let Some(ref l) = e.live {
        let _ = write!(
            s,
            ",\"live_ok\":{},\"guards\":{},\"live_ulp\":{},\"mismatches\":{},\"min_ns\":{},\"p50_ns\":{},\"p90_ns\":{},\"wall_us\":{}",
            l.ok, l.guards, l.live_ulp, l.mismatches, l.min_ns, l.p50_ns, l.p90_ns, l.wall_us
        );
    }
    s.push('}');
    s
}

pub(crate) fn cmd_evolve(args: &[String]) -> ExitCode {
    let mut source: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let SearchOptions {
        generations: mut gens,
        population: mut pop,
        islands: mut n_islands,
        mut migrate_every,
        mut seed,
        mut tune_block,
        mode,
        ..
    } = SearchOptions::default();
    let mut g13_mode = mode == FloatMode::G13;
    let mut out_dir: Option<&str> = None;
    let mut top_k: usize = 6;
    let mut live_run = false;
    let mut live_top: usize = 8;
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
            "--gens" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--gens expects an integer"));
                    return ExitCode::FAILURE;
                };
                gens = v.clamp(1, 500);
            }
            "--pop" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--pop expects an integer"));
                    return ExitCode::FAILURE;
                };
                pop = v.clamp(2, 256);
            }
            "--islands" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--islands expects an integer"));
                    return ExitCode::FAILURE;
                };
                n_islands = v.clamp(1, 8);
            }
            "--migrate-every" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--migrate-every expects an integer"));
                    return ExitCode::FAILURE;
                };
                migrate_every = v.clamp(1, 100);
            }
            "--seed" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u64>().ok()) else {
                    println!("{}", err_json("args", "--seed expects a u64"));
                    return ExitCode::FAILURE;
                };
                seed = v;
            }
            "--tune-block" => tune_block = true,
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).map(String::as_str);
            }
            "--top" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--top expects an integer"));
                    return ExitCode::FAILURE;
                };
                top_k = v.clamp(1, 32);
            }
            "--live" => live_run = true,
            "--live-top" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--live-top expects an integer"));
                    return ExitCode::FAILURE;
                };
                live_top = v.clamp(1, MAX_LIVE_BATCH_KERNELS);
            }
            "--iters" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) else {
                    println!("{}", err_json("args", "--iters expects an integer"));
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
                "usage: fabimacptx evolve <seed.kir|ptx|dir|-> --case <f>|--case-json <j> [--gens N] [--pop P] [--seed S] [--g13|--ptx] [--tune-block] [--out-dir <dir>] [--top K] [--live] [--live-top L] [--iters I]"
            )
        );
        return ExitCode::FAILURE;
    };

    let case = match load_case_opt(case_path, case_inline) {
        Ok(Some(c)) => c,
        Ok(None) => {
            println!(
                "{}",
                err_json("args", "evolve requires --case or --case-json")
            );
            return ExitCode::FAILURE;
        }
        Err(e) => {
            println!("{}", err_json("case", &e));
            return ExitCode::FAILURE;
        }
    };

    let seeds = match load_seed_modules(src_arg, kernel_name) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("seed", &e));
            return ExitCode::FAILURE;
        }
    };

    let mode = if g13_mode {
        FloatMode::G13
    } else {
        FloatMode::Ptx
    };
    let t_start = Instant::now();

    let options = SearchOptions {
        generations: gens,
        population: pop,
        islands: n_islands,
        migrate_every,
        seed,
        tune_block,
        mode,
        retain_outputs: live_run,
    };
    let SearchReport {
        baseline,
        mut elites,
        total_evals,
        valid_evals,
        unique,
        migrations,
        mut fail_hist,
        bandit,
    } = match evolve(&seeds, &case, options) {
        Ok(r) => r,
        Err(e) => {
            println!("{}", err_json(e.stage, &e.message));
            return ExitCode::FAILURE;
        }
    };
    let base = &baseline.metrics;
    // Optional gated live Apple Silicon promotion of top unique elites (+ baseline for A/B).
    let mut live_meta = String::new();
    if live_run && !elites.is_empty() {
        let mut live_inputs: Vec<LiveKernelInput> = Vec::new();
        let max_elites = live_top.min(MAX_LIVE_BATCH_KERNELS);
        let mut base_in_elites: Option<usize> = None;

        for (idx, e) in elites.iter().enumerate().take(max_elites) {
            if e.metrics.code_hash == base.code_hash && e.block[0] == case.launch().block[0] {
                base_in_elites = Some(live_inputs.len());
            }
            if let Some(kir_eval::LaunchBindings(ref tmpl, ref rebase, ref arena)) =
                e.uniform_template
            {
                live_inputs.push(LiveKernelInput {
                    id: format!("e{}", idx + 1),
                    binary: e.metrics.silicon.clone(),
                    grid: e.grid,
                    block: e.block,
                    module_arena: arena.clone(),
                    uniform_template: tmpl.clone(),
                    rebase_offsets: rebase.clone(),
                });
            } else {
                println!("{}", err_json("live_verify", "missing elite uniforms"));
                return ExitCode::FAILURE;
            }
        }

        // Append baseline at the end if not already in the top-K so live A/B speedup is exact.
        let mut extra_base_slot: Option<usize> = None;
        if base_in_elites.is_none()
            && live_inputs.len() < MAX_LIVE_BATCH_KERNELS
            && let Some(kir_eval::LaunchBindings(b_tmpl, b_rebase, arena)) =
                &baseline.uniform_template
        {
            extra_base_slot = Some(live_inputs.len());
            live_inputs.push(LiveKernelInput {
                id: "baseline_o2".to_owned(),
                binary: baseline.metrics.silicon.clone(),
                grid: baseline.grid,
                block: baseline.block,
                module_arena: arena.clone(),
                uniform_template: b_tmpl.clone(),
                rebase_offsets: b_rebase.clone(),
            });
        }

        let (report, mut results) =
            match crate::measure_candidates(&case, &live_inputs, live_iters, |slot| {
                if Some(slot) == extra_base_slot {
                    baseline.cpu_global.as_deref()
                } else {
                    elites[slot].cpu_global.as_deref()
                }
            }) {
                Ok(r) => r,
                Err(e) => {
                    println!("{}", err_json(e.stage, &e.message));
                    return ExitCode::FAILURE;
                }
            };
        let base_p50_ns = extra_base_slot
            .or(base_in_elites)
            .and_then(|i| results.get(i))
            .filter(|m| m.ok)
            .map(|m| m.p50_ns);
        if extra_base_slot.is_some() {
            results.pop();
        }
        let tested = results.len();
        let live_passed = match kir_search::promote_elites(&mut elites, results) {
            Ok(passed) => passed,
            Err(e) => {
                println!("{}", err_json(e.stage, &e.message));
                return ExitCode::FAILURE;
            }
        };
        let live_failed = tested - live_passed;
        if live_failed > 0 {
            *fail_hist.entry("live_verify").or_insert(0) += live_failed;
        }

        let rc_delta = report
            .post_recovery_count
            .saturating_sub(report.pre_recovery_count);
        let best_p50_ns = elites
            .first()
            .filter(|e| e.status == ValidationStatus::HardwareVerified)
            .and_then(|e| e.live.as_ref().map(|l| l.p50_ns))
            .unwrap_or(0);
        let base_ns_field = match base_p50_ns {
            Some(b) if best_p50_ns > 0 => {
                let speedup = (b as f64) / (best_p50_ns as f64);
                format!(
                    ",\"base_p50_ns\":{b},\"best_p50_ns\":{best_p50_ns},\"speedup\":{speedup:.3}"
                )
            }
            Some(b) => format!(",\"base_p50_ns\":{b}"),
            None => String::new(),
        };
        let _ = write!(
            live_meta,
            ",\"live\":{{\"dev\":{},\"tested\":{},\"passed\":{live_passed},\"failed\":{live_failed},\"iters\":{},\"rc_delta\":{rc_delta}{base_ns_field}}}",
            escape(&report.device_name),
            report.results.len(),
            report.timed_iters
        );
    }

    // Optional export of top elites to `--out-dir` for outer-LLM inspection.
    if let Some(dir) = out_dir {
        if let Err(e) = fs::create_dir_all(dir) {
            println!("{}", err_json("write", &format!("create `{dir}`: {e}")));
            return ExitCode::FAILURE;
        }
        let mut manifest = String::from("[");
        for (idx, e) in elites.iter().take(top_k).enumerate() {
            let fname = format!("elite_{:02}.kir", idx + 1);
            let fpath = Path::new(dir).join(&fname);
            if let Err(err) = fs::write(&fpath, e.genome.module.to_string()) {
                println!(
                    "{}",
                    err_json("write", &format!("write `{}`: {err}", fpath.display()))
                );
                return ExitCode::FAILURE;
            }
            if idx > 0 {
                manifest.push(',');
            }
            manifest.push_str(&format_elite_json(e, &fname));
        }
        manifest.push(']');
        let mpath = Path::new(dir).join("elites.json");
        if let Err(err) = fs::write(&mpath, manifest) {
            println!(
                "{}",
                err_json("write", &format!("write `{}`: {err}", mpath.display()))
            );
            return ExitCode::FAILURE;
        }
    }

    let elapsed_ms = t_start.elapsed().as_millis() as u64;
    let evals_per_sec = if elapsed_ms > 0 {
        (total_evals as f64) * 1000.0 / (elapsed_ms as f64)
    } else {
        total_evals as f64
    };

    let Some(best) = elites.first() else {
        println!("{}", err_json("evolve", "archive empty"));
        return ExitCode::FAILURE;
    };
    let d_si = best.metrics.si_bytes as isize - base.si_bytes as isize;
    let d_gprs = i32::from(best.metrics.gprs) - i32::from(base.gprs);
    let d_cyc = best.metrics.est_cycles as i64 - base.est_cycles as i64;
    let d_stall = best.metrics.stall_cycles as i64 - base.stall_cycles as i64;
    let d_wait = best.metrics.mix.wait as isize - base.mix.wait as isize;

    let mut out = format!(
        "{{\"ok\":true,\"gens\":{gens},\"pop\":{pop},\"islands\":{n_islands},\"migrations\":{migrations},\"seed\":{seed},\"evals\":{total_evals},\"valid\":{valid_evals},\"unique\":{},\"niches\":{},\"ms\":{elapsed_ms},\"evals_s\":{evals_per_sec:.1}{live_meta},\"baseline\":{{\"hash\":\"{:016x}\",\"si_b\":{},\"gprs\":{},\"occ_pct\":{},\"est_cyc\":{},\"stall_cyc\":{},\"wait\":{}}},\"delta\":{{\"si_b\":{d_si},\"gprs\":{d_gprs},\"est_cyc\":{d_cyc},\"stall_cyc\":{d_stall},\"wait\":{d_wait}}},\"bandit_top\":[",
        unique,
        elites.len(),
        base.code_hash,
        base.si_bytes,
        base.gprs,
        base.occ.occ_pct,
        base.est_cycles,
        base.stall_cycles,
        base.mix.wait,
    );
    for (idx, (arm, pulls, avg)) in bandit.top_arms(5).into_iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"arm\":{},\"pulls\":{pulls},\"avg\":{avg:.2}}}",
            escape(arm)
        );
    }
    out.push_str("],\"fails\":{");
    for (idx, (stage, cnt)) in fail_hist.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}:{cnt}", escape(stage));
    }
    out.push_str("},\"elites\":[");
    for (idx, e) in elites.iter().take(top_k).enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let eid = format!("e{}", idx + 1);
        out.push_str(&format_elite_json(e, &eid));
    }
    out.push_str("]}");
    println!("{out}");
    ExitCode::SUCCESS
}
