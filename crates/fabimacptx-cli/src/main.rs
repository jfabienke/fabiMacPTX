// SPDX-License-Identifier: MIT OR Apache-2.0
//! `fabimacptx` — machine-ergonomic, token-frugal JSON CLI for LLM-assisted KIR/PTX/AIR kernel
//! experimentation, verification, Apple G13 compilation, and gated silicon benchmarking.

mod amd;
mod archive;
mod batch;
mod evolve;
mod requirements;
mod source;
mod wave64;

use source::read_program;

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use agx_codegen::{FpPolicy, InstMix, OptLevel, OptTune, SchedulePolicy, ScoreboardPolicy};
use agx_iogpu::transport::{LiveKernelInput, run_live_kir_batch};
use kir::interp::FloatMode;
use kir::ir::Module;
use kir_eval::{
    CaseSpec, CompareReport, CpuResult, EvalError, case_tg_threads, compare_all_buffers,
    compile_for_g13, evaluate_cpu,
    json::{escape, hex_encode},
    load_case, parse_module_auto, run_cpu_case, select_kernel, verify_output_against_case,
};

/// Keep device access in the command-line adapter. All search modes require a
/// complete, ordered batch before they associate a timing with a candidate.
fn measure_candidates<'a>(
    case: &CaseSpec,
    inputs: &[LiveKernelInput],
    iterations: u32,
    reference: impl Fn(usize) -> Option<&'a [u8]>,
) -> Result<
    (
        agx_iogpu::transport::LiveBatchReport,
        Vec<kir_search::LiveResult>,
    ),
    EvalError,
> {
    let report = run_live_kir_batch(case.initial_memory(), inputs, iterations, |slot, output| {
        verify_output_against_case(case, output, reference(slot)).is_ok_and(|r| r.ok)
    })
    .map_err(|e| EvalError::new("live", e.to_string()))?;
    if !report
        .results
        .iter()
        .map(|r| &r.id)
        .eq(inputs.iter().map(|i| &i.id))
    {
        return Err(EvalError::new(
            "live_verify",
            "missing or out-of-order live results",
        ));
    }
    let mut measurements = Vec::with_capacity(inputs.len());
    for (slot, res) in report.results.iter().enumerate() {
        let chk = verify_output_against_case(case, &res.output_global, reference(slot))
            .map_err(|e| EvalError::new("live_check", e))?;
        measurements.push(kir_search::LiveResult {
            ok: res.timed_samples > 0
                && res.timed_samples == report.timed_iters
                && res.guards_ok
                && chk.ok,
            guards: res.guards_ok,
            live_ulp: chk.max_ulp,
            mismatches: chk.mismatches,
            min_ns: res.gpu_min_ns,
            p50_ns: res.gpu_p50_ns,
            p90_ns: res.gpu_p90_ns,
            wall_us: res.wall_med_us,
        });
    }
    Ok((report, measurements))
}

pub(crate) fn read_input(path: &str) -> Result<String, String> {
    if path == "-" {
        let mut s = String::new();
        io::stdin()
            .read_to_string(&mut s)
            .map_err(|e| format!("stdin read failed: {e}"))?;
        Ok(s)
    } else {
        fs::read_to_string(path).map_err(|e| format!("read `{path}` failed: {e}"))
    }
}

pub(crate) fn err_json(stage: &str, msg: &str) -> String {
    format!(
        "{{\"ok\":false,\"stage\":{},\"err\":{}}}",
        escape(stage),
        escape(msg)
    )
}

fn cache_json(cache: &kir_eval::CacheStats) -> String {
    format!(
        r#"{{"parse_hits":{},"parse_misses":{},"compile_hits":{},"compile_misses":{}}}"#,
        cache.parse_hits, cache.parse_misses, cache.compile_hits, cache.compile_misses
    )
}

fn format_f32_json(bits: u32) -> String {
    let v = f32::from_bits(bits);
    if v.is_finite() {
        format!("{v}")
    } else if v.is_nan() {
        "\"NaN\"".to_owned()
    } else if v.is_sign_negative() {
        "\"-inf\"".to_owned()
    } else {
        "\"inf\"".to_owned()
    }
}

fn format_mismatch_field(rep: &CompareReport) -> String {
    match &rep.first {
        Some(m) => {
            if m.is_f32 {
                format!(
                    ",\"first\":{{\"buf\":{},\"idx\":{},\"exp\":{},\"got\":{},\"exp_hex\":\"{:08x}\",\"got_hex\":\"{:08x}\"}}",
                    escape(&m.buffer),
                    m.idx,
                    format_f32_json(m.exp_bits),
                    format_f32_json(m.got_bits),
                    m.exp_bits,
                    m.got_bits
                )
            } else {
                format!(
                    ",\"first\":{{\"buf\":{},\"idx\":{},\"exp\":{},\"got\":{},\"exp_hex\":\"{:08x}\",\"got_hex\":\"{:08x}\"}}",
                    escape(&m.buffer),
                    m.idx,
                    m.exp_bits,
                    m.got_bits,
                    m.exp_bits,
                    m.got_bits
                )
            }
        }
        None => String::new(),
    }
}

pub(crate) fn format_mix_json(m: InstMix) -> String {
    format!(
        "{{\"f32\":{},\"i32\":{},\"ld\":{},\"st\":{},\"tg\":{},\"wait\":{},\"bar\":{},\"cf\":{}}}",
        m.f32_ops, m.i32_ops, m.dev_ld, m.dev_st, m.tg_mem, m.wait, m.barrier, m.cf
    )
}

fn cmd_lower(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!(
            "{}",
            err_json("args", "usage: fabimacptx lower <in.ptx|in.ll|in.air|->")
        );
        return ExitCode::FAILURE;
    };
    let src = match read_program(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };
    match parse_module_auto(&src) {
        Ok((m, _)) => {
            print!("{m}");
            ExitCode::SUCCESS
        }
        Err((stage, msg)) => {
            eprintln!("{}", err_json(stage, &msg));
            ExitCode::FAILURE
        }
    }
}

fn cmd_check(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        println!("{}", err_json("args", "usage: fabimacptx check <in|->"));
        return ExitCode::FAILURE;
    };
    let src = match read_program(path) {
        Ok(s) => s,
        Err(e) => {
            println!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };
    let (module, fmt) = match parse_module_auto(&src) {
        Ok(v) => v,
        Err((stage, msg)) => {
            println!("{}", err_json(stage, &msg));
            return ExitCode::FAILURE;
        }
    };
    let mut out = format!("{{\"ok\":true,\"in\":\"{fmt}\",\"kernels\":[");
    for (ki, k) in module.kernels.iter().enumerate() {
        if ki > 0 {
            out.push(',');
        }
        let inst_count: usize = k.blocks.iter().map(|b| b.insts.len()).sum();
        let _ = write!(
            out,
            "{{\"name\":{},\"sh_b\":{},\"loc_b\":{},\"par_b\":{},\"blks\":{},\"insts\":{},\"params\":[",
            escape(&k.name),
            k.layout.shared,
            k.layout.local,
            k.layout.param,
            k.blocks.len(),
            inst_count
        );
        for (pi, p) in k.params.iter().enumerate() {
            if pi > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"n\":{},\"ty\":{},\"off\":{},\"sz\":{}}}",
                escape(&p.name),
                escape(&p.ty.to_string()),
                p.offset,
                p.size
            );
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    println!("{out}");
    ExitCode::SUCCESS
}

pub(crate) fn load_case_opt(
    case_path: Option<&str>,
    case_inline: Option<&str>,
) -> Result<Option<CaseSpec>, String> {
    if let Some(inline) = case_inline {
        return load_case(inline).map(Some);
    }
    if let Some(p) = case_path {
        let text = read_input(p)?;
        return load_case(&text).map(Some);
    }
    Ok(None)
}

fn eval_failure(e: EvalError, kernel: &str, mode_label: &str) -> ExitCode {
    match (e.stage, e.comparison.as_deref()) {
        ("interp", Some(rep)) => {
            println!(
                "{{\"ok\":false,\"stage\":\"interp\",\"kernel\":{},\"mode\":\"{mode_label}\",\"max_ulp\":{},\"mismatches\":{}{}}}",
                escape(kernel),
                rep.max_ulp,
                rep.mismatches,
                format_mismatch_field(rep)
            );
        }
        ("sim_diff", Some(sim_rep)) => {
            println!(
                "{{\"ok\":false,\"stage\":\"sim_diff\",\"kernel\":{},\"sim_ulp\":{},\"mismatches\":{}{}}}",
                escape(kernel),
                sim_rep.max_ulp,
                sim_rep.mismatches,
                format_mismatch_field(sim_rep)
            );
        }
        _ => println!("{}", err_json(e.stage, &e.message)),
    }
    ExitCode::FAILURE
}

fn format_interp_fields(cpu: &CpuResult, mode_label: &str, show_output: bool) -> String {
    let mut interp_fields = String::new();
    let int_us = cpu.int_us;
    let _ = write!(
        interp_fields,
        ",\"mode\":\"{mode_label}\",\"int_us\":{int_us}"
    );
    if !cpu.messages.is_empty() {
        let records = cpu
            .messages
            .iter()
            .map(|line| escape(line))
            .collect::<Vec<_>>()
            .join(",");
        let _ = write!(interp_fields, ",\"printf\":[{records}]");
    }
    if let Some(rep) = &cpu.check {
        let _ = write!(
            interp_fields,
            ",\"max_ulp\":{},\"mismatches\":0",
            rep.max_ulp
        );
    }
    if show_output {
        let _ = write!(
            interp_fields,
            r#","cpu_output_hex":"{}""#,
            hex_encode(&cpu.output)
        );
    }
    interp_fields
}

#[derive(Default)]
struct LevelArg(Option<&'static str>);

impl LevelArg {
    fn set(&mut self, flag: &str) -> bool {
        let label = match flag {
            "--O0" => "O0",
            "--O1" => "O1",
            "--O2" => "O2",
            "--O3" => "O3",
            _ => {
                println!("{}", err_json("args", "expected --O0, --O1, --O2 or --O3"));
                return false;
            }
        };
        if self.0.replace(label).is_some_and(|prior| prior != label) {
            println!("{}", err_json("args", "conflicting optimization levels"));
            return false;
        }
        true
    }

    fn label(&self) -> &'static str {
        self.0.unwrap_or("O2")
    }

    fn resolve(
        &self,
        sched: Option<SchedulePolicy>,
        sb: Option<ScoreboardPolicy>,
        fp: Option<FpPolicy>,
    ) -> OptLevel {
        let tier = match self.label() {
            "O0" => return OptLevel::O0,
            "O1" => kir::OptimizationTier::O1,
            "O3" => {
                return OptLevel::O3 {
                    schedule: sched,
                    fp_policy: fp.unwrap_or(FpPolicy::Contract),
                    scoreboard: sb.unwrap_or_default(),
                };
            }
            _ if sched.is_none() && sb.is_none() && fp.is_none() => {
                return OptLevel::O2 { unroll_factor: 4 };
            }
            _ => kir::OptimizationTier::O2,
        };
        let mut tune = OptTune::for_tier(tier, fp.unwrap_or(FpPolicy::Contract));
        if let Some(policy) = sched {
            tune.schedule = policy;
        }
        if let Some(policy) = sb {
            tune.scoreboard = policy;
        }
        OptLevel::Custom(tune)
    }

    fn level(&self) -> OptLevel {
        self.resolve(None, None, None)
    }
}

fn schedule_fields(opt: OptLevel, search: Option<agx_codegen::ScheduleSearch>) -> String {
    use agx_codegen::ScheduleTrial;
    let (schedule, fp, sb) = match opt {
        OptLevel::O0 => return String::new(),
        OptLevel::O2 { .. } => (
            SchedulePolicy::CriticalPath,
            FpPolicy::Contract,
            ScoreboardPolicy::RoundRobin,
        ),
        OptLevel::Custom(t) => (t.schedule, t.fp_policy, t.scoreboard),
        OptLevel::O3 {
            schedule,
            fp_policy,
            scoreboard,
        } => (
            search.map_or(schedule.unwrap_or_default(), |s| s.selected),
            fp_policy,
            scoreboard,
        ),
    };
    let mut fields = format!(
        r#","sched":"{}","fp":"{}","sb":"{}""#,
        schedule.as_str(),
        fp.as_str(),
        sb.as_str()
    );
    if let Some(search) = search {
        let [crit, min_reg, load_hoist] = search.trials.map(|trial| match trial {
            ScheduleTrial::Duplicate => r#""duplicate""#.to_owned(),
            ScheduleTrial::RegisterLimit => r#""register_limit""#.to_owned(),
            ScheduleTrial::Scored {
                cycles,
                groups,
                bytes,
            } => format!(r#"{{"est_cyc":{cycles},"reg_grp":{groups},"si_b":{bytes}}}"#),
        });
        let _ = write!(
            fields,
            r#","schedules":{{"crit":{crit},"min_reg":{min_reg},"load_hoist":{load_hoist}}}"#
        );
    }
    fields
}

fn cmd_eval(args: &[String]) -> ExitCode {
    let mut input: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut g13_mode = false;
    let mut level = LevelArg::default();
    let mut sched_opt: Option<SchedulePolicy> = None;
    let mut sb_opt: Option<ScoreboardPolicy> = None;
    let mut fp_opt: Option<FpPolicy> = None;
    let mut interp_only = false;
    let mut show_hex = false;
    let mut require_si = None;
    let mut require_bindings = None;
    let mut show_output = false;
    let mut device_output = false;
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
            "--sched" => {
                i += 1;
                let sched = match args.get(i).map(String::as_str) {
                    Some("crit") => SchedulePolicy::CriticalPath,
                    Some("min_reg") => SchedulePolicy::MinRegPressure,
                    Some("load_hoist") => SchedulePolicy::LoadHoist,
                    Some("order") => SchedulePolicy::ProgramOrder,
                    _ => {
                        println!(
                            "{}",
                            err_json("args", "--sched expects crit|min_reg|load_hoist|order")
                        );
                        return ExitCode::FAILURE;
                    }
                };
                sched_opt = Some(sched);
            }
            "--sb" => {
                i += 1;
                let sb = match args.get(i).map(String::as_str) {
                    Some("rr8") => ScoreboardPolicy::RoundRobin,
                    Some("batch0") => ScoreboardPolicy::BatchSlotZero,
                    Some("dual2") => ScoreboardPolicy::DualSlot,
                    _ => {
                        println!("{}", err_json("args", "--sb expects rr8|batch0|dual2"));
                        return ExitCode::FAILURE;
                    }
                };
                sb_opt = Some(sb);
            }
            "--fp" => {
                i += 1;
                let fp = match args.get(i).map(String::as_str) {
                    Some("strict") => FpPolicy::Strict,
                    Some("strict-exp2") => FpPolicy::StrictExp2,
                    Some("contract") => FpPolicy::Contract,
                    Some("fast") => FpPolicy::Fast,
                    _ => {
                        println!(
                            "{}",
                            err_json("args", "--fp expects strict|strict-exp2|contract|fast")
                        );
                        return ExitCode::FAILURE;
                    }
                };
                fp_opt = Some(fp);
            }
            "--interp-only" => interp_only = true,
            "--hex" => show_hex = true,
            "--require-si" => {
                i += 1;
                let Some(path) = args.get(i) else {
                    println!("{}", err_json("args", "--require-si expects a binary path"));
                    return ExitCode::FAILURE;
                };
                require_si = Some(path);
            }
            "--require-bindings" => {
                i += 1;
                let Some(json) = args.get(i) else {
                    println!(
                        "{}",
                        err_json("args", "--require-bindings expects a JSON object")
                    );
                    return ExitCode::FAILURE;
                };
                require_bindings = Some(json);
            }
            "--cpu-output-hex" => show_output = true,
            "--device-output-hex" => device_output = true,
            "--live" => live_run = true,
            "--iters" => {
                i += 1;
                let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) else {
                    println!("{}", err_json("args", "--iters expects a positive integer"));
                    return ExitCode::FAILURE;
                };
                live_iters = v;
            }
            other if input.is_none() && (!other.starts_with('-') || other == "-") => {
                input = Some(other);
            }
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    // Resolve effective optimization configuration once after parsing so flag order never
    // silently overrides `--fp`, `--sched`, or `--sb`.
    let has_custom_tune = sched_opt.is_some() || sb_opt.is_some() || fp_opt.is_some();
    if level.label() == "O0" && has_custom_tune {
        println!(
            "{}",
            err_json(
                "args",
                "--O0 cannot be combined with --sched, --sb, or --fp"
            )
        );
        return ExitCode::FAILURE;
    }
    let opt_level = level.resolve(sched_opt, sb_opt, fp_opt);
    let tier = level.label();
    let opt_label = if has_custom_tune && tier == "O2" {
        "custom"
    } else {
        tier
    };

    let Some(path) = input else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx eval <in|-> [--case <f>|--case-json <j>] [--g13] [--O0|--O1|--O2|--O3] [--interp-only] [--hex] [--require-si <binary>] [--require-bindings <json>] [--cpu-output-hex] [--device-output-hex] [--live] [--iters N]"
            )
        );
        return ExitCode::FAILURE;
    };

    let src = match read_program(path) {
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
    let kernel = match select_kernel(&module, kernel_name) {
        Ok(k) => k,
        Err(e) => {
            println!("{}", err_json("kernel", &e));
            return ExitCode::FAILURE;
        }
    };

    let case = match load_case_opt(case_path, case_inline) {
        Ok(c) => c,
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
    let mode_label = if g13_mode { "g13" } else { "ptx" };

    if show_output && case.is_none() {
        println!("{}", err_json("args", "--cpu-output-hex requires a case"));
        return ExitCode::FAILURE;
    }
    if require_bindings.is_some() && (case.is_none() || interp_only) {
        println!(
            "{}",
            err_json("args", "--require-bindings requires a compiled case")
        );
        return ExitCode::FAILURE;
    }
    if device_output && (case.is_none() || interp_only) {
        println!(
            "{}",
            err_json(
                "args",
                "--device-output-hex requires a simulated or live case"
            )
        );
        return ExitCode::FAILURE;
    }
    let mut interp_fields = String::new();

    if interp_only {
        if require_si.is_some() || live_run {
            println!(
                "{}",
                err_json(
                    "args",
                    "silicon checks and live execution require code generation"
                )
            );
            return ExitCode::FAILURE;
        }
        if let Some(c) = &case {
            match evaluate_cpu(&module, kernel, c, mode, None) {
                Ok(cpu) => interp_fields = format_interp_fields(&cpu, mode_label, show_output),
                Err(e) => return eval_failure(e, &kernel.name, mode_label),
            }
        }
        println!(
            "{{\"ok\":true,\"kernel\":{}{}}}",
            escape(&kernel.name),
            interp_fields
        );
        return ExitCode::SUCCESS;
    }

    let mut sim_field = String::new();
    let (cm, cpu_global, uniforms) = if let Some(c) = &case {
        let result = match kir_eval::evaluate_with_readback(
            &module,
            kernel_name,
            c,
            mode,
            opt_level,
            None,
            |bytes| {
                if device_output && !live_run {
                    let _ = write!(sim_field, r#","sim_output_hex":"{}""#, hex_encode(bytes));
                }
            },
        ) {
            Ok(r) => r,
            Err(e) => return eval_failure(e, &kernel.name, mode_label),
        };
        interp_fields = format_interp_fields(&result.cpu, mode_label, show_output);
        let sim_rep = result.simulation;
        let _ = write!(
            sim_field,
            ",\"sim_ok\":true,\"sim_ulp\":{}",
            sim_rep.max_ulp
        );

        (
            result.metrics,
            Some(result.cpu.output),
            Some(result.uniforms),
        )
    } else {
        match compile_for_g13(kernel, opt_level, case_tg_threads(None)) {
            Ok(m) => (m, None, None),
            Err(e) => {
                println!("{}", err_json("codegen", &e));
                return ExitCode::FAILURE;
            }
        }
    };
    // Pin the bytes in this process, before any device setup or submission.
    if let Some(path) = require_si {
        match fs::read(path) {
            Ok(code) if code == cm.silicon.code => {}
            Ok(_) => {
                println!(
                    "{}",
                    err_json("silicon", "shader differs from reviewed bytes")
                );
                return ExitCode::FAILURE;
            }
            Err(e) => {
                println!("{}", err_json("silicon", &e.to_string()));
                return ExitCode::FAILURE;
            }
        }
    }
    // Expose the relocatable ABI for independent offline replay. These are
    // arena-relative offsets, before any device addresses are assigned.
    let mut hex_field = String::new();
    if show_hex {
        let _ = write!(hex_field, r#","si_hex":"{}""#, hex_encode(&cm.silicon.code));
    }
    if (show_hex || require_bindings.is_some())
        && let Some(kir_eval::LaunchBindings(template, offsets, arena)) = &uniforms
    {
        // A spilled kernel's uniforms contain the argument block address.
        // Pin the bytes behind it and both scratch strides as well.
        let mut indirect = String::new();
        if let Some(storage) = arena
            && let Some(params) = storage.indirect_params()
        {
            let _ = write!(
                indirect,
                r#","param_hex":"{}","scratch_stride":{},"cta_stride":{},"arena_bytes":{}"#,
                hex_encode(params),
                cm.silicon.scratch_stride,
                cm.silicon.cta_stride,
                storage.image().len()
            );
        }
        let binding_json = format!(
            r#"{{"uniform_hex":"{}","relocations":{:?},"module_arena":{},"usc_hex":"{}"{indirect}}}"#,
            hex_encode(template),
            offsets,
            arena.is_some(),
            hex_encode(&cm.silicon.usc_descriptor)
        );
        if let Some(pin) = require_bindings {
            let actual = kir_eval::json::parse(&binding_json);
            if actual.is_err() || kir_eval::json::parse(pin) != actual {
                println!(
                    "{}",
                    err_json("bindings", "launch bindings differ from reviewed layout")
                );
                return ExitCode::FAILURE;
            }
        }
        if show_hex {
            let _ = write!(hex_field, r#","bindings":{binding_json}"#);
        }
    }
    let mut live_field = String::new();
    let mut overall_ok = true;
    if live_run {
        let (
            Some(c),
            Some(kir_eval::LaunchBindings(uniform_template, rebase_offsets, module_arena)),
        ) = (&case, uniforms)
        else {
            println!(
                "{}",
                err_json("args", "--live requires --case or --case-json")
            );
            return ExitCode::FAILURE;
        };
        let input = LiveKernelInput {
            id: kernel.name.clone(),
            binary: cm.silicon.clone(),
            grid: c.launch().grid,
            block: c.launch().block,
            module_arena,
            uniform_template,
            rebase_offsets,
        };
        let rep = match run_live_kir_batch(c.initial_memory(), &[input], live_iters, |_, output| {
            let reference = cpu_global.as_deref();
            verify_output_against_case(c, output, reference).is_ok_and(|r| r.ok)
        }) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", err_json("live", &e.to_string()));
                return ExitCode::FAILURE;
            }
        };
        let Some(res) = rep.results.first() else {
            println!("{}", err_json("live", "empty live batch result"));
            return ExitCode::FAILURE;
        };
        let chk = match verify_output_against_case(c, &res.output_global, cpu_global.as_deref()) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", err_json("live_check", &e));
                return ExitCode::FAILURE;
            }
        };
        let live_ok = res.timed_samples > 0 && res.guards_ok && chk.ok;
        if !live_ok {
            overall_ok = false;
        }
        let rc_delta = rep
            .post_recovery_count
            .saturating_sub(rep.pre_recovery_count);
        if device_output && live_ok && rc_delta == 0 {
            let _ = write!(
                live_field,
                r#","live_output_hex":"{}""#,
                hex_encode(&res.output_global)
            );
        }
        let buf_bytes: usize = c.buffers().values().map(|(_, l)| *l).sum();
        let gbs = if res.gpu_p50_ns > 0 && buf_bytes > 0 {
            (buf_bytes as f64) / (res.gpu_p50_ns as f64)
        } else {
            0.0
        };
        let _ = write!(
            live_field,
            ",\"live\":{{\"dev\":{},\"ok\":{live_ok},\"guards\":{},\"live_ulp\":{},\"mismatches\":{},\"iters\":{},\"min_ns\":{},\"p50_ns\":{},\"p90_ns\":{},\"p99_ns\":{},\"wall_us\":{},\"buf_gbs\":{gbs:.2},\"rc_delta\":{rc_delta}{}}}",
            escape(&rep.device_name),
            res.guards_ok,
            chk.max_ulp,
            chk.mismatches,
            res.timed_samples,
            res.gpu_min_ns,
            res.gpu_p50_ns,
            res.gpu_p90_ns,
            res.gpu_p99_ns,
            res.wall_med_us,
            format_mismatch_field(&chk)
        );
    }

    let mut tuning = schedule_fields(opt_level, cm.schedule_search);
    if cm.launch_specialized {
        tuning.push_str(r#","launch_specialized":true"#);
    }
    if matches!(opt_level, OptLevel::O3 { .. }) {
        let _ = write!(
            tuning,
            r#","loads_reused":{},"stores_forwarded":{},"stores_removed":{}"#,
            cm.loads_reused, cm.stores_forwarded, cm.stores_removed
        );
    }

    println!(
        "{{\"ok\":{overall_ok},\"kernel\":{},\"opt\":\"{opt_label}\",\"tier\":\"{tier}\"{tuning}{interp_fields}{sim_field},\"hash\":\"{:016x}\",\"si_b\":{},\"gprs\":{},\"reg_grp\":{},\"occ_pct\":{},\"simds\":{},\"occ_lim\":{},\"u_regs\":{},\"sh_b\":{},\"insts\":{},\"est_cyc\":{},\"stall_cyc\":{},\"mix\":{},\"fma_fused\":{},\"dce\":{},\"cmp_us\":{}{live_field}{hex_field}}}",
        escape(&kernel.name),
        cm.code_hash,
        cm.si_bytes,
        cm.gprs,
        cm.occ.reg_groups,
        cm.occ.occ_pct,
        cm.occ.max_simds,
        escape(cm.occ.limiter),
        cm.uniform_regs,
        cm.shared_bytes,
        cm.insts,
        cm.est_cycles,
        cm.stall_cycles,
        format_mix_json(cm.mix),
        cm.fma_fused,
        cm.dce,
        cm.compile_us
    );
    if overall_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_diff(args: &[String]) -> ExitCode {
    let mut paths: Vec<&str> = Vec::new();
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut g13_mode = false;
    let mut level = LevelArg::default();
    let mut max_ulp: u32 = 0;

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
            "--g13" => g13_mode = true,
            flag if flag.starts_with("--O") => {
                if !level.set(flag) {
                    return ExitCode::FAILURE;
                }
            }
            "--max-ulp" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse::<u32>().ok()) {
                    max_ulp = v;
                }
            }
            other if !other.starts_with('-') => paths.push(other),
            other => {
                println!("{}", err_json("args", &format!("unknown flag `{other}`")));
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    if paths.len() != 2 {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx diff <a> <b> [--case <f>|--case-json <j>] [--g13] [--max-ulp N]"
            )
        );
        return ExitCode::FAILURE;
    }

    let load_one =
        |p: &str, label: &'static str| -> Result<(Module, String), (&'static str, String)> {
            let src = read_program(p).map_err(|e| (label, e))?;
            let (m, _) = parse_module_auto(&src)?;
            let kname = select_kernel(&m, None)
                .map_err(|e| (label, e))?
                .name
                .clone();
            Ok((m, kname))
        };

    let (mod_a, name_a) = match load_one(paths[0], "read_a") {
        Ok(v) => v,
        Err((s, e)) => {
            println!("{}", err_json(s, &e));
            return ExitCode::FAILURE;
        }
    };
    let (mod_b, name_b) = match load_one(paths[1], "read_b") {
        Ok(v) => v,
        Err((s, e)) => {
            println!("{}", err_json(s, &e));
            return ExitCode::FAILURE;
        }
    };
    let Some(ka) = mod_a.kernel(&name_a) else {
        println!("{}", err_json("kernel", "missing a"));
        return ExitCode::FAILURE;
    };
    let Some(kb) = mod_b.kernel(&name_b) else {
        println!("{}", err_json("kernel", "missing b"));
        return ExitCode::FAILURE;
    };

    let case = match load_case_opt(case_path, case_inline) {
        Ok(c) => c,
        Err(e) => {
            println!("{}", err_json("case", &e));
            return ExitCode::FAILURE;
        }
    };

    let mut equiv_fields = String::new();
    let mut equiv_ok = true;
    if let Some(ref c) = case {
        let mode = if g13_mode {
            FloatMode::G13
        } else {
            FloatMode::Ptx
        };
        let (ga, _) = match run_cpu_case(&mod_a, ka, c, mode) {
            Ok(v) => v,
            Err(e) => {
                println!("{}", err_json("interp_a", &e));
                return ExitCode::FAILURE;
            }
        };
        let (gb, _) = match run_cpu_case(&mod_b, kb, c, mode) {
            Ok(v) => v,
            Err(e) => {
                println!("{}", err_json("interp_b", &e));
                return ExitCode::FAILURE;
            }
        };
        let rep = match compare_all_buffers(c, Some(&ga), &gb, max_ulp) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", err_json("diff_check", &e));
                return ExitCode::FAILURE;
            }
        };
        equiv_ok = rep.ok;
        let _ = write!(
            equiv_fields,
            ",\"equiv\":{},\"max_ulp_vs_a\":{},\"mismatches\":{}{}",
            rep.ok,
            rep.max_ulp,
            rep.mismatches,
            format_mismatch_field(&rep)
        );
    }

    let tg_threads = case_tg_threads(case.as_ref());
    let ca = match compile_for_g13(ka, level.level(), tg_threads) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen_a", &e));
            return ExitCode::FAILURE;
        }
    };
    let cb = match compile_for_g13(kb, level.level(), tg_threads) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen_b", &e));
            return ExitCode::FAILURE;
        }
    };

    let d_si = cb.si_bytes as isize - ca.si_bytes as isize;
    let d_gprs = i32::from(cb.gprs) - i32::from(ca.gprs);
    let d_occ = i32::from(cb.occ.occ_pct) - i32::from(ca.occ.occ_pct);
    let d_cyc = cb.est_cycles as i64 - ca.est_cycles as i64;
    let d_stall = cb.stall_cycles as i64 - ca.stall_cycles as i64;
    let same_bin = ca.code_hash == cb.code_hash;

    println!(
        "{{\"ok\":{equiv_ok}{equiv_fields},\"same_bin\":{same_bin},\"a\":{{\"hash\":\"{:016x}\",\"si_b\":{},\"gprs\":{},\"occ_pct\":{},\"est_cyc\":{},\"stall_cyc\":{}}},\"b\":{{\"hash\":\"{:016x}\",\"si_b\":{},\"gprs\":{},\"occ_pct\":{},\"est_cyc\":{},\"stall_cyc\":{}}},\"delta\":{{\"si_b\":{d_si},\"gprs\":{d_gprs},\"occ_pct\":{d_occ},\"est_cyc\":{d_cyc},\"stall_cyc\":{d_stall}}}}}",
        ca.code_hash,
        ca.si_bytes,
        ca.gprs,
        ca.occ.occ_pct,
        ca.est_cycles,
        ca.stall_cycles,
        cb.code_hash,
        cb.si_bytes,
        cb.gprs,
        cb.occ.occ_pct,
        cb.est_cycles,
        cb.stall_cycles
    );
    if equiv_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn cmd_live_bench() -> ExitCode {
    match agx_iogpu::transport::run_d2_ptx_and_shared() {
        Ok(rep) => {
            let bw_gbs = if rep.bw_median_gpu_ns > 0 {
                (rep.bw_elems as f64) * 12.0 / (rep.bw_median_gpu_ns as f64)
            } else {
                0.0
            };
            let rc_delta = rep
                .post_recovery_count
                .saturating_sub(rep.pre_recovery_count);
            println!(
                "{{\"ok\":true,\"dev\":{},\"cmp_us\":{},\"si_b\":{},\"gprs\":{},\"saxpy_ns\":{},\"shrev_ns\":{},\"lat_min_ns\":{},\"lat_med_ns\":{},\"wall_med_us\":{},\"bw_med_ns\":{},\"bw_gbs\":{bw_gbs:.2},\"rc_delta\":{rc_delta}}}",
                escape(&rep.device_name),
                rep.ptx_compile_us,
                rep.saxpy_code_bytes,
                rep.saxpy_gprs,
                rep.saxpy_gpu_ns,
                rep.shared_rev_gpu_ns,
                rep.lat_min_gpu_ns,
                rep.lat_median_gpu_ns,
                rep.lat_median_wall_us,
                rep.bw_median_gpu_ns
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            println!("{}", err_json("live", &e.to_string()));
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let Some(cmd) = args.get(1).map(String::as_str) else {
        println!(
            "{}",
            err_json(
                "args",
                "subcommands: amd | lower | check | requirements | wave64 | eval | diff | batch | evolve | archive | live-bench"
            )
        );
        return ExitCode::FAILURE;
    };
    let rest = &args[2..];
    match cmd {
        "amd" => amd::run(rest),
        "lower" => cmd_lower(rest),
        "check" => cmd_check(rest),
        "requirements" => requirements::run(rest),
        "wave64" => wave64::run(rest),
        "eval" => cmd_eval(rest),
        "diff" => cmd_diff(rest),
        "batch" => batch::cmd_batch(rest),
        "evolve" => evolve::cmd_evolve(rest),
        "archive" => archive::cmd_archive(rest),
        "live-bench" => cmd_live_bench(),
        other => {
            println!(
                "{}",
                err_json("args", &format!("unknown subcommand `{other}`"))
            );
            ExitCode::FAILURE
        }
    }
}
