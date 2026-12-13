// SPDX-License-Identifier: MIT OR Apache-2.0
//! Zero-dependency persistent multi-island MAP-Elites archive (`fabimacptx archive`) combining:
//! - AlphaEvolve: multi-island archive, cross-niche inspirations, targeted KIR diffs
//! - ShinkaEvolve: novelty-weighted sampling, hash novelty rejection, running insight scratchpad
//! - ReEvo / EoH: `thought`+code pairs and contrastive winner-vs-loser verbal-gradient packets
//! - CodeEvolve / Promptbreeder: per-island stagnation tracking (`"mode":"refine"|"explore"`)

use crate::LevelArg;
use agx_iogpu::transport::{LiveKernelInput, MAX_LIVE_BATCH_KERNELS};
use kir::interp::FloatMode;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use crate::{batch::load_candidates_with_resolver, err_json, load_case_opt, read_input};
use kir_eval::{EvalError, json::escape, parse_module_auto};
use kir_search::Seed;
use kir_search::archive::{
    self, Archive, ArchiveState, IngestReport, Sample, Trial, load_insights,
};

fn fail(error: EvalError) -> ExitCode {
    println!("{}", err_json(error.stage, &error.message));
    ExitCode::FAILURE
}

fn cmd_archive_init(args: &[String]) -> ExitCode {
    let mut dir: Option<&str> = None;
    let mut seed_path: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut islands: usize = 3;
    let mut g13_mode = true;
    let mut level = LevelArg::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed" => {
                i += 1;
                seed_path = args.get(i).map(String::as_str);
            }
            "--case" | "-c" => {
                i += 1;
                case_path = args.get(i).map(String::as_str);
            }
            "--case-json" => {
                i += 1;
                case_inline = args.get(i).map(String::as_str);
            }
            "--kernel" | "-k" => {
                i += 1;
                kernel_name = args.get(i).map(String::as_str);
            }
            "--islands" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--islands expects an integer"));
                    return ExitCode::FAILURE;
                };
                islands = v.clamp(1, 8);
            }
            "--g13" => g13_mode = true,
            "--ptx" => g13_mode = false,
            flag if flag.starts_with("--O") => {
                if !level.set(flag) {
                    return ExitCode::FAILURE;
                }
            }
            other if dir.is_none() && !other.starts_with('-') => dir = Some(other),
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let (Some(dir_str), Some(seed_str)) = (dir, seed_path) else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx archive init <dir> --seed <file.kir|ptx> [--case <f>|--case-json <j>] [--islands 3] [--g13]"
            )
        );
        return ExitCode::FAILURE;
    };

    let src = match read_input(seed_str) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };
    let (module, _) = match parse_module_auto(&src) {
        Ok(v) => v,
        Err((stage, msg)) => {
            println!("{}", err_json(stage, &msg));
            return ExitCode::FAILURE;
        }
    };
    let case = match load_case_opt(case_path, case_inline) {
        Ok(Some(c)) => c,
        Ok(None) => {
            println!(
                "{}",
                err_json(
                    "args",
                    "archive init requires --case or --case-json to establish an immutable validation contract"
                )
            );
            return ExitCode::FAILURE;
        }
        Err(e) => {
            println!("{}", err_json("case", &e));
            return ExitCode::FAILURE;
        }
    };
    let mode = if g13_mode {
        FloatMode::G13
    } else {
        FloatMode::Ptx
    };

    let archive_dir = Path::new(dir_str);
    let id = Path::new(seed_str)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("seed")
        .to_owned();

    let seed = match Seed::new(id, module, kernel_name) {
        Ok(seed) => seed,
        Err(e) => return fail(e),
    };
    let entry = match archive::initialize(archive_dir, &seed, &case, mode, level.level(), islands) {
        Ok(entry) => entry,
        Err(e) => return fail(e),
    };
    println!(
        "{{\"ok\":true,\"dir\":{},\"islands\":{islands},\"elites\":1,\"seed\":{}}}",
        escape(dir_str),
        entry.to_json(Some(archive_dir))
    );
    ExitCode::SUCCESS
}

fn cmd_archive_ingest(args: &[String]) -> ExitCode {
    let mut pos: Vec<&str> = Vec::new();
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut island_opt: Option<usize> = None;
    let mut g13_mode = true;
    let mut level = LevelArg::default();
    let mut live_run = false;
    let mut live_iters: u32 = 16;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--case" | "-c" => {
                i += 1;
                case_path = args.get(i).map(String::as_str);
            }
            "--case-json" => {
                i += 1;
                case_inline = args.get(i).map(String::as_str);
            }
            "--kernel" | "-k" => {
                i += 1;
                kernel_name = args.get(i).map(String::as_str);
            }
            "--island" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--island expects an integer"));
                    return ExitCode::FAILURE;
                };
                island_opt = Some(v);
            }
            "--g13" => g13_mode = true,
            "--ptx" => g13_mode = false,
            flag if flag.starts_with("--O") => {
                if !level.set(flag) {
                    return ExitCode::FAILURE;
                }
            }
            "--live" => live_run = true,
            "--iters" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) else {
                    println!("{}", err_json("args", "--iters expects an integer"));
                    return ExitCode::FAILURE;
                };
                live_iters = v;
            }
            other if !other.starts_with('-') || other == "-" => pos.push(other),
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    if pos.len() != 2 {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx archive ingest <dir> <ndjson|kir|dir|-> [--case <f>|--case-json <j>] [--island N] [--g13] [--live] [--iters I]"
            )
        );
        return ExitCode::FAILURE;
    }

    let archive_dir = Path::new(pos[0]);
    let source_arg = pos[1];

    let mode = if g13_mode {
        FloatMode::G13
    } else {
        FloatMode::Ptx
    };
    let supplied = match load_case_opt(case_path, case_inline) {
        Ok(c) => c,
        Err(e) => return fail(EvalError::new("case", e)),
    };
    let archive = match Archive::open(archive_dir, mode, supplied) {
        Ok(a) => a,
        Err(e) => return fail(e),
    };
    let elites_snapshot = &archive.state().elites;
    let candidates = match load_candidates_with_resolver(source_arg, |parent_ref| {
        // Resolve `parent` by archive hash or id first, then fall back to a filesystem path.
        if let Some(found) = elites_snapshot
            .iter()
            .find(|e| e.hash == parent_ref || e.id == parent_ref)
        {
            let p = archive_dir
                .join("elites")
                .join(format!("{}.kir", found.hash));
            return fs::read_to_string(&p)
                .map_err(|e| format!("read archive elite `{}`: {e}", p.display()));
        }
        fs::read_to_string(parent_ref).map_err(|e| format!("read parent `{parent_ref}`: {e}"))
    }) {
        Ok(c) => c,
        Err(e) => {
            println!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };

    let total = candidates.len();

    let measure = if live_run { MAX_LIVE_BATCH_KERNELS } else { 0 };
    let round = match archive.prepare(candidates, kernel_name, level.level(), island_opt, measure) {
        Ok(r) => r,
        Err(e) => return fail(e),
    };
    let novel_valid = round.candidates_to_measure();
    let mut trials = Vec::with_capacity(novel_valid.len());
    let mut live_meta = String::new();
    if !novel_valid.is_empty() {
        let c = round.case();
        let mut live_inputs = Vec::with_capacity(novel_valid.len());
        for ev in novel_valid {
            let kir_eval::LaunchBindings(tmpl, rebase, arena) = &ev.uniform_template;
            live_inputs.push(LiveKernelInput {
                id: ev.id.clone(),
                binary: ev.metrics.silicon.clone(),
                grid: c.launch().grid,
                block: c.launch().block,
                module_arena: arena.clone(),
                uniform_template: tmpl.clone(),
                rebase_offsets: rebase.clone(),
            });
        }
        let (report, results) =
            match crate::measure_candidates(c, &live_inputs, live_iters, |slot| {
                Some(novel_valid[slot].cpu_global.as_slice())
            }) {
                Ok(r) => r,
                Err(e) => return fail(e),
            };
        let mut live_pass = 0;
        for result in results {
            trials.push(if result.passed() {
                live_pass += 1;
                Trial::Verified {
                    p50_ns: result.p50_ns,
                }
            } else {
                Trial::Rejected
            });
        }
        let live_fail = trials.len() - live_pass;
        let rc_delta = report
            .post_recovery_count
            .saturating_sub(report.pre_recovery_count);
        let _ = write!(
            live_meta,
            ",\"live\":{{\"dev\":{},\"tested\":{},\"passed\":{live_pass},\"failed\":{live_fail},\"rc_delta\":{rc_delta}}}",
            escape(&report.device_name),
            report.results.len()
        );
    }

    let IngestReport {
        state,
        target_island,
        accepted,
        migrations,
        rejected_dups,
        fail_hist,
    } = match round.finish(&trials) {
        Ok(report) => report,
        Err(e) => return fail(e),
    };
    let best_json = state
        .best_overall()
        .map_or_else(|| "null".to_owned(), |b| b.to_json(Some(archive_dir)));

    let mut out = format!(
        "{{\"ok\":true,\"round\":{},\"island\":{target_island},\"ingested\":{total},\"accepted\":{accepted},\"rejected_dups\":{rejected_dups},\"migrations\":{migrations},\"elites\":{}{live_meta},\"stagnant\":[",
        state.round,
        state.elites.len()
    );
    for (idx, &st) in state.stagnant.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{st}");
    }
    out.push_str("],\"fails\":{");
    for (idx, (stage, cnt)) in fail_hist.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}:{cnt}", escape(stage));
    }
    let _ = write!(out, "}},\"best\":{best_json}}}");
    println!("{out}");
    ExitCode::SUCCESS
}

fn cmd_archive_sample(args: &[String]) -> ExitCode {
    let mut dir: Option<&str> = None;
    let mut island_opt: Option<usize> = None;
    let mut n_insp: usize = 2;
    let mut seed_opt: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--island" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--island expects an integer"));
                    return ExitCode::FAILURE;
                };
                island_opt = Some(v);
            }
            "--inspirations" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    println!("{}", err_json("args", "--inspirations expects an integer"));
                    return ExitCode::FAILURE;
                };
                n_insp = v.clamp(0, 6);
            }
            "--seed" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u64>().ok()) else {
                    println!("{}", err_json("args", "--seed expects a u64"));
                    return ExitCode::FAILURE;
                };
                seed_opt = Some(v);
            }
            other if dir.is_none() && !other.starts_with('-') => dir = Some(other),
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(dir_str) = dir else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx archive sample <dir> [--island N] [--inspirations 2] [--seed S]"
            )
        );
        return ExitCode::FAILURE;
    };
    let archive_dir = Path::new(dir_str);

    let Sample {
        round,
        target_island,
        stagnant_rounds,
        stagnated,
        parent,
        inspirations,
        contrast,
        insights,
    } = match archive::sample(archive_dir, island_opt, n_insp, seed_opt) {
        Ok(sample) => sample,
        Err(e) => return fail(e),
    };
    let mode_str = if stagnated { "explore" } else { "refine" };
    let contrastive_json = if let Some((win, lose)) = contrast {
        let d_si = win.si_b as isize - lose.si_b as isize;
        let d_gprs = i32::from(win.gprs) - i32::from(lose.gprs);
        let d_cyc = win.est_cyc as i64 - lose.est_cyc as i64;
        let d_wait = win.wait as isize - lose.wait as isize;
        let d_ns = match (win.p50_ns, lose.p50_ns) {
            (Some(w), Some(l)) => format!(",\"p50_ns\":{}", w as i64 - l as i64),
            _ => String::new(),
        };
        format!(
            ",\"contrastive\":{{\"winner\":{},\"loser\":{},\"delta\":{{\"si_b\":{d_si},\"gprs\":{d_gprs},\"est_cyc\":{d_cyc},\"wait\":{d_wait}{d_ns}}}}}",
            win.to_json(Some(archive_dir)),
            lose.to_json(Some(archive_dir))
        )
    } else {
        String::new()
    };

    let mut out = format!(
        "{{\"ok\":true,\"round\":{},\"island\":{target_island},\"stagnant_rounds\":{stagnant_rounds},\"stagnated\":{stagnated},\"mode\":\"{mode_str}\",\"parent\":{},\"inspirations\":[",
        round,
        parent.to_json(Some(archive_dir))
    );
    for (idx, insp) in inspirations.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&insp.to_json(Some(archive_dir)));
    }
    out.push(']');
    out.push_str(&contrastive_json);
    out.push_str(",\"insights\":[");
    for (idx, ins) in insights.iter().rev().take(12).rev().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&escape(ins));
    }
    out.push_str("]}");
    println!("{out}");
    ExitCode::SUCCESS
}

fn cmd_archive_insight(args: &[String]) -> ExitCode {
    if args.len() < 2 {
        println!(
            "{}",
            err_json("args", "usage: fabimacptx archive insight <dir> <text>")
        );
        return ExitCode::FAILURE;
    }
    let archive_dir = Path::new(&args[0]);
    let text = args[1..].join(" ");
    let trimmed = text.trim();

    let count = match archive::add_insight(archive_dir, trimmed) {
        Ok(count) => count,
        Err(e) => return fail(e),
    };
    println!(
        "{{\"ok\":true,\"insights_count\":{},\"latest\":{}}}",
        count,
        escape(trimmed)
    );
    ExitCode::SUCCESS
}

fn cmd_archive_status(args: &[String]) -> ExitCode {
    let Some(dir_str) = args.first() else {
        println!(
            "{}",
            err_json("args", "usage: fabimacptx archive status <dir>")
        );
        return ExitCode::FAILURE;
    };
    let archive_dir = Path::new(dir_str);
    let state = match ArchiveState::load(archive_dir) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("archive", &e));
            return ExitCode::FAILURE;
        }
    };
    let insights = load_insights(archive_dir).unwrap_or_default();
    let best_json = state
        .best_overall()
        .map_or_else(|| "null".to_owned(), |b| b.to_json(Some(archive_dir)));
    let mut out = format!(
        "{{\"ok\":true,\"islands\":{},\"round\":{},\"elites\":{},\"insights\":{},\"stagnant\":[",
        state.islands,
        state.round,
        state.elites.len(),
        insights.len()
    );
    for (idx, &st) in state.stagnant.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let _ = write!(out, "{st}");
    }
    let _ = write!(out, "],\"best\":{best_json}}}");
    println!("{out}");
    ExitCode::SUCCESS
}

pub(crate) fn cmd_archive(args: &[String]) -> ExitCode {
    let Some(sub) = args.first().map(String::as_str) else {
        println!(
            "{}",
            err_json(
                "args",
                "archive subcommands: init | ingest | sample | insight | status"
            )
        );
        return ExitCode::FAILURE;
    };
    let rest = &args[1..];
    match sub {
        "init" => cmd_archive_init(rest),
        "ingest" => cmd_archive_ingest(rest),
        "sample" => cmd_archive_sample(rest),
        "insight" => cmd_archive_insight(rest),
        "status" => cmd_archive_status(rest),
        other => {
            println!(
                "{}",
                err_json("args", &format!("unknown archive subcommand `{other}`"))
            );
            ExitCode::FAILURE
        }
    }
}
