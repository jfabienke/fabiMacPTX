// SPDX-License-Identifier: MIT OR Apache-2.0
//! `fabimacptx` — machine-ergonomic, token-frugal JSON CLI for LLM-assisted KIR/PTX kernel
//! experimentation, verification, Apple G13 compilation, and gated silicon benchmarking.

mod archive;
mod batch;
mod case;
mod evolve;
mod json;
mod mutate;

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;
use std::time::Instant;

use agx_codegen::{
    AgxBinary, FpPolicy, G13Occupancy, InstMix, LowerConfig, LoweredKernel, OptLevel, OptTune,
    SchedulePolicy, ScoreboardPolicy, SimMemory, classify_inst_mix, estimate_binary_cycles,
    fnv1a64, g13_occupancy, lower_kir_to_silicon_bundle, simulate_binary,
};
use agx_iogpu::transport::{LiveKernelInput, rebase_uniform_buffer, run_live_kir_batch};
use kir::interp::{FloatMode, run_with_float_mode, static_memory};
use kir::ir::{Kernel, Module};

use crate::case::{
    CaseSpec, CheckFormat, CompareReport, compare_bytes, load_case, pack_params_for_kernel,
    pack_uniform_template_for_live,
};
use crate::json::{escape, hex_encode};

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

fn is_kir_source(src: &str) -> bool {
    src.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .is_some_and(|first| first.starts_with("kir "))
}

pub(crate) fn parse_module_auto(
    src: &str,
) -> Result<(Module, &'static str), (&'static str, String)> {
    if is_kir_source(src) {
        let m: Module = src.parse().map_err(|e| ("parse", format!("{e}")))?;
        m.verify().map_err(|e| ("verify", format!("{e}")))?;
        Ok((m, "kir"))
    } else {
        let m = kir::ptx::lower(src).map_err(|e| ("ptx", format!("{e}")))?;
        m.verify().map_err(|e| ("verify", format!("{e}")))?;
        Ok((m, "ptx"))
    }
}

pub(crate) fn select_kernel<'a>(
    module: &'a Module,
    name: Option<&str>,
) -> Result<&'a Kernel, String> {
    match name {
        Some(n) => module
            .kernel(n)
            .ok_or_else(|| format!("kernel `{n}` not found")),
        None => module
            .kernels
            .first()
            .ok_or_else(|| "module contains no kernels".to_owned()),
    }
}

pub(crate) fn err_json(stage: &str, msg: &str) -> String {
    format!(
        "{{\"ok\":false,\"stage\":{},\"err\":{}}}",
        escape(stage),
        escape(msg)
    )
}

fn format_mismatch_field(rep: &CompareReport) -> String {
    match &rep.first {
        Some(m) => {
            if m.is_f32 {
                format!(
                    ",\"first\":{{\"idx\":{},\"exp\":{},\"got\":{},\"exp_hex\":\"{:08x}\",\"got_hex\":\"{:08x}\"}}",
                    m.idx,
                    f32::from_bits(m.exp_bits),
                    f32::from_bits(m.got_bits),
                    m.exp_bits,
                    m.got_bits
                )
            } else {
                format!(
                    ",\"first\":{{\"idx\":{},\"exp\":{},\"got\":{},\"exp_hex\":\"{:08x}\",\"got_hex\":\"{:08x}\"}}",
                    m.idx, m.exp_bits, m.got_bits, m.exp_bits, m.got_bits
                )
            }
        }
        None => String::new(),
    }
}

#[derive(Clone)]
pub(crate) struct CompileMetrics {
    pub tier1_binary: AgxBinary,
    pub silicon: LoweredKernel,
    pub si_bytes: usize,
    pub gprs: u8,
    pub occ: G13Occupancy,
    pub uniform_regs: u16,
    pub shared_bytes: u32,
    pub insts: usize,
    pub est_cycles: u64,
    pub stall_cycles: u64,
    pub mix: InstMix,
    pub fma_fused: usize,
    pub dce: usize,
    pub compile_us: u64,
    pub code_hash: u64,
    pub si_hex: String,
}

pub(crate) fn format_mix_json(m: InstMix) -> String {
    format!(
        "{{\"f32\":{},\"i32\":{},\"ld\":{},\"st\":{},\"tg\":{},\"wait\":{},\"bar\":{},\"cf\":{}}}",
        m.f32_ops, m.i32_ops, m.dev_ld, m.dev_st, m.tg_mem, m.wait, m.barrier, m.cf
    )
}

pub(crate) fn compile_for_g13(
    kernel: &Kernel,
    opt_level: OptLevel,
    tg_threads: u32,
) -> Result<CompileMetrics, String> {
    let cfg = LowerConfig {
        opt_level,
        ..LowerConfig::default()
    };
    let t0 = Instant::now();
    let bundle = lower_kir_to_silicon_bundle(kernel, cfg).map_err(|e| e.to_string())?;
    let compile_us = t0.elapsed().as_micros() as u64;

    let cyc = estimate_binary_cycles(&bundle.tier1.binary).map_err(|e| e.to_string())?;
    let mix = classify_inst_mix(&bundle.tier1.binary).map_err(|e| e.to_string())?;

    let shared_bytes = kernel.layout.shared as u32;
    let occ = g13_occupancy(bundle.silicon.reg_groups, shared_bytes, tg_threads);
    let code_hash = fnv1a64(&bundle.silicon.code);
    let si_hex = hex_encode(&bundle.silicon.code);
    let si_bytes = bundle.silicon.code.len();
    let gprs = bundle.silicon.gpr_count;
    let uniform_regs = bundle.tier1.uniform_regs;
    let fma_fused = bundle.tier1.opt_report.peephole.fmas_fused;
    let dce = bundle.tier1.opt_report.peephole.dead_insts_removed;
    let silicon = bundle.to_live_lowered_kernel();

    Ok(CompileMetrics {
        tier1_binary: bundle.tier1.binary,
        si_bytes,
        gprs,
        occ,
        uniform_regs,
        shared_bytes,
        insts: cyc.instructions,
        est_cycles: cyc.total_cycles,
        stall_cycles: cyc.stall_cycles,
        mix,
        fma_fused,
        dce,
        compile_us,
        code_hash,
        si_hex,
        silicon,
    })
}

/// Runs the offline Tier-1 Apple G13 simulator on `cm.tier1_binary` and compares its device memory
/// against `cpu_ref` (the KIR CPU interpreter output) to establish offline differential equivalence
/// between KIR semantics and compiled G13 code.
pub(crate) fn run_agx_sim_differential(
    kernel: &Kernel,
    cm: &CompileMetrics,
    case: &CaseSpec,
    cpu_ref: &[u8],
) -> Result<CompareReport, String> {
    const SIM_BASE_VA: u64 = 0x15_0000_0000;
    let (tmpl, rebase) = pack_uniform_template_for_live(
        kernel,
        cm.silicon.uniform_regs,
        cm.silicon.ntid_uniform_base,
        case,
    )?;
    let rebased = rebase_uniform_buffer(&tmpl, &rebase, SIM_BASE_VA).map_err(|e| e.to_string())?;
    let mut uniforms = Vec::with_capacity(rebased.len() / 4);
    for chunk in rebased.as_chunks::<4>().0 {
        uniforms.push(u32::from_le_bytes(*chunk));
    }
    let mut sim_mem = SimMemory {
        base_va: SIM_BASE_VA,
        device: case.global_init.clone(),
        uniforms,
        shared_bytes: cm.shared_bytes as usize,
    };
    let _ = simulate_binary(
        &cm.tier1_binary,
        case.launch.grid,
        case.launch.block,
        &mut sim_mem,
        10_000,
    )
    .map_err(|e| e.to_string())?;

    let allowed_ulp = if let Some(ref chk) = case.check {
        chk.max_ulp
    } else if cm.fma_fused > 0 {
        1
    } else {
        0
    };
    if let Some((ref name, ref fmt)) = case.compare_buf
        && let Some(&(off, len)) = case.buffers.get(name)
    {
        let exp = cpu_ref
            .get(off as usize..off as usize + len)
            .ok_or_else(|| "sim compare buffer out of bounds".to_owned())?;
        let got = sim_mem
            .device
            .get(off as usize..off as usize + len)
            .ok_or_else(|| "sim device buffer out of bounds".to_owned())?;
        return compare_bytes(exp, got, fmt, allowed_ulp);
    }
    compare_bytes(cpu_ref, &sim_mem.device, &CheckFormat::U32, allowed_ulp)
}

pub(crate) fn case_tg_threads(case: Option<&CaseSpec>) -> u32 {
    case.map_or(64, |c| {
        c.launch.block[0]
            .saturating_mul(c.launch.block[1])
            .saturating_mul(c.launch.block[2])
    })
}

pub(crate) fn verify_output_against_case(
    case: &CaseSpec,
    got_global: &[u8],
    cpu_ref: Option<&[u8]>,
) -> Result<CompareReport, String> {
    if let Some(ref chk) = case.check {
        let &(off, len) = case
            .buffers
            .get(&chk.buf_name)
            .ok_or_else(|| "missing check buffer".to_owned())?;
        let slice = got_global
            .get(off as usize..off as usize + len)
            .ok_or_else(|| "check buffer out of bounds".to_owned())?;
        return compare_bytes(&chk.expected, slice, &chk.format, chk.max_ulp);
    }
    if let Some(ref_global) = cpu_ref {
        if let Some((ref name, ref fmt)) = case.compare_buf
            && let Some(&(off, len)) = case.buffers.get(name)
        {
            let exp = ref_global
                .get(off as usize..off as usize + len)
                .ok_or_else(|| "compare buffer out of bounds".to_owned())?;
            let got = got_global
                .get(off as usize..off as usize + len)
                .ok_or_else(|| "compare buffer out of bounds".to_owned())?;
            return compare_bytes(exp, got, fmt, 0);
        }
        return compare_bytes(ref_global, got_global, &CheckFormat::U32, 0);
    }
    Ok(CompareReport {
        ok: true,
        max_ulp: 0,
        mismatches: 0,
        first: None,
    })
}

pub(crate) fn run_cpu_case(
    module: &Module,
    kernel: &Kernel,
    case: &CaseSpec,
    mode: FloatMode,
) -> Result<(Vec<u8>, u64), String> {
    let params = pack_params_for_kernel(kernel, case)?;
    let mut mem = static_memory(module).map_err(|e| e.to_string())?;
    if mem.global.len() < case.global_init.len() {
        mem.global.resize(case.global_init.len(), 0);
    }
    mem.global[..case.global_init.len()].copy_from_slice(&case.global_init);
    let t0 = Instant::now();
    run_with_float_mode(
        kernel,
        case.launch,
        &params,
        &mut mem.global,
        &mem.constant,
        mode,
    )
    .map_err(|e| e.to_string())?;
    let int_us = t0.elapsed().as_micros() as u64;
    Ok((mem.global, int_us))
}

fn cmd_lower(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        eprintln!("{}", err_json("args", "usage: fabimacptx lower <in.ptx|->"));
        return ExitCode::FAILURE;
    };
    let src = match read_input(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{}", err_json("read", &e));
            return ExitCode::FAILURE;
        }
    };
    match kir::ptx::lower(src.as_str()) {
        Ok(m) => {
            if let Err(e) = m.verify() {
                eprintln!("{}", err_json("verify", &e.to_string()));
                return ExitCode::FAILURE;
            }
            print!("{m}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{}", err_json("ptx", &e.to_string()));
            ExitCode::FAILURE
        }
    }
}

fn cmd_check(args: &[String]) -> ExitCode {
    let Some(path) = args.first() else {
        println!("{}", err_json("args", "usage: fabimacptx check <in|->"));
        return ExitCode::FAILURE;
    };
    let src = match read_input(path) {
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

fn cmd_eval(args: &[String]) -> ExitCode {
    let mut input: Option<&str> = None;
    let mut kernel_name: Option<&str> = None;
    let mut case_path: Option<&str> = None;
    let mut case_inline: Option<&str> = None;
    let mut g13_mode = false;
    let mut opt_level = OptLevel::O2 { unroll_factor: 4 };
    let mut opt_label = "O2";
    let mut custom_tune: Option<OptTune> = None;
    let mut interp_only = false;
    let mut show_hex = false;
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
                custom_tune = None;
            }
            "--O2" => {
                opt_level = OptLevel::O2 { unroll_factor: 4 };
                opt_label = "O2";
                custom_tune = None;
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
                let mut t = custom_tune.unwrap_or_default();
                t.schedule = sched;
                custom_tune = Some(t);
                opt_level = OptLevel::Custom(t);
                opt_label = "custom";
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
                let mut t = custom_tune.unwrap_or_default();
                t.scoreboard = sb;
                custom_tune = Some(t);
                opt_level = OptLevel::Custom(t);
                opt_label = "custom";
            }
            "--fp" => {
                i += 1;
                let fp = match args.get(i).map(String::as_str) {
                    Some("strict") => FpPolicy::Strict,
                    Some("contract") => FpPolicy::Contract,
                    Some("fast") => FpPolicy::Fast,
                    _ => {
                        println!("{}", err_json("args", "--fp expects strict|contract|fast"));
                        return ExitCode::FAILURE;
                    }
                };
                let mut t = custom_tune.unwrap_or_default();
                t.fp_policy = fp;
                custom_tune = Some(t);
                opt_level = OptLevel::Custom(t);
                opt_label = "custom";
            }
            "--interp-only" => interp_only = true,
            "--hex" => show_hex = true,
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

    let Some(path) = input else {
        println!(
            "{}",
            err_json(
                "args",
                "usage: fabimacptx eval <in|-> [--case <f>|--case-json <j>] [--g13] [--O0|--O2] [--interp-only] [--hex] [--live] [--iters N]"
            )
        );
        return ExitCode::FAILURE;
    };

    let src = match read_input(path) {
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

    let mut interp_fields = String::new();
    let mut cpu_global: Option<Vec<u8>> = None;
    if let Some(ref c) = case {
        let (global, int_us) = match run_cpu_case(&module, kernel, c, mode) {
            Ok(v) => v,
            Err(e) => {
                println!("{}", err_json("interp", &e));
                return ExitCode::FAILURE;
            }
        };
        let _ = write!(
            interp_fields,
            ",\"mode\":\"{mode_label}\",\"int_us\":{int_us}"
        );
        if c.check.is_some() {
            let rep = match verify_output_against_case(c, &global, None) {
                Ok(r) => r,
                Err(e) => {
                    println!("{}", err_json("check", &e));
                    return ExitCode::FAILURE;
                }
            };
            if !rep.ok {
                println!(
                    "{{\"ok\":false,\"stage\":\"interp\",\"kernel\":{},\"mode\":\"{mode_label}\",\"max_ulp\":{},\"mismatches\":{}{}}}",
                    escape(&kernel.name),
                    rep.max_ulp,
                    rep.mismatches,
                    format_mismatch_field(&rep)
                );
                return ExitCode::FAILURE;
            }
            let _ = write!(
                interp_fields,
                ",\"max_ulp\":{},\"mismatches\":0",
                rep.max_ulp
            );
        }
        cpu_global = Some(global);
    }

    if interp_only {
        println!(
            "{{\"ok\":true,\"kernel\":{}{}}}",
            escape(&kernel.name),
            interp_fields
        );
        return ExitCode::SUCCESS;
    }

    let cm = match compile_for_g13(kernel, opt_level, case_tg_threads(case.as_ref())) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen", &e));
            return ExitCode::FAILURE;
        }
    };

    // Offline differential equivalence: execute compiled Tier-1 G13 binary on the offline
    // simulator and verify its output matches the KIR CPU interpreter before claiming success.
    let mut sim_field = String::new();
    if let (Some(c), Some(ref_global)) = (case.as_ref(), cpu_global.as_deref()) {
        let sim_rep = match run_agx_sim_differential(kernel, &cm, c, ref_global) {
            Ok(r) => r,
            Err(e) => {
                println!("{}", err_json("sim_diff", &e));
                return ExitCode::FAILURE;
            }
        };
        if !sim_rep.ok {
            println!(
                "{{\"ok\":false,\"stage\":\"sim_diff\",\"kernel\":{},\"sim_ulp\":{},\"mismatches\":{}{}}}",
                escape(&kernel.name),
                sim_rep.max_ulp,
                sim_rep.mismatches,
                format_mismatch_field(&sim_rep)
            );
            return ExitCode::FAILURE;
        }
        let _ = write!(
            sim_field,
            ",\"sim_ok\":true,\"sim_ulp\":{}",
            sim_rep.max_ulp
        );
    }

    let mut live_field = String::new();
    let mut overall_ok = true;
    if live_run {
        let Some(ref c) = case else {
            println!(
                "{}",
                err_json("args", "--live requires --case or --case-json")
            );
            return ExitCode::FAILURE;
        };
        let (uniform_template, rebase_offsets) = match pack_uniform_template_for_live(
            kernel,
            cm.silicon.uniform_regs,
            cm.silicon.ntid_uniform_base,
            c,
        ) {
            Ok(v) => v,
            Err(e) => {
                println!("{}", err_json("case", &e));
                return ExitCode::FAILURE;
            }
        };
        let input = LiveKernelInput {
            id: kernel.name.clone(),
            kernel: cm.silicon.clone(),
            grid: c.launch.grid,
            block: c.launch.block,
            uniform_template,
            rebase_offsets,
        };
        let rep = match run_live_kir_batch(&c.global_init, &[input], live_iters) {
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
        let live_ok = res.guards_ok && chk.ok;
        if !live_ok {
            overall_ok = false;
        }
        let rc_delta = rep
            .post_recovery_count
            .saturating_sub(rep.pre_recovery_count);
        let buf_bytes: usize = c.buffers.values().map(|(_, l)| *l).sum();
        let gbs = if res.gpu_p50_ns > 0 && buf_bytes > 0 {
            (buf_bytes as f64) / (res.gpu_p50_ns as f64)
        } else {
            0.0
        };
        let _ = write!(
            live_field,
            ",\"live\":{{\"dev\":{},\"ok\":{live_ok},\"guards\":{},\"live_ulp\":{},\"mismatches\":{},\"iters\":{},\"min_ns\":{},\"p50_ns\":{},\"p90_ns\":{},\"wall_us\":{},\"buf_gbs\":{gbs:.2},\"rc_delta\":{rc_delta}{}}}",
            escape(&rep.device_name),
            res.guards_ok,
            chk.max_ulp,
            chk.mismatches,
            rep.timed_iters,
            res.gpu_min_ns,
            res.gpu_p50_ns,
            res.gpu_p90_ns,
            res.wall_med_us,
            format_mismatch_field(&chk)
        );
    }

    let hex_field = if show_hex {
        format!(",\"si_hex\":\"{}\"", cm.si_hex)
    } else {
        String::new()
    };

    println!(
        "{{\"ok\":{overall_ok},\"kernel\":{},\"opt\":\"{opt_label}\"{interp_fields}{sim_field},\"hash\":\"{:016x}\",\"si_b\":{},\"gprs\":{},\"reg_grp\":{},\"occ_pct\":{},\"simds\":{},\"occ_lim\":{},\"u_regs\":{},\"sh_b\":{},\"insts\":{},\"est_cyc\":{},\"stall_cyc\":{},\"mix\":{},\"fma_fused\":{},\"dce\":{},\"cmp_us\":{}{live_field}{hex_field}}}",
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
    let mut opt_level = OptLevel::O2 { unroll_factor: 4 };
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
            "--O0" => opt_level = OptLevel::O0,
            "--O2" => opt_level = OptLevel::O2 { unroll_factor: 4 },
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
                "usage: fabimacptx diff <a.kir|ptx> <b.kir|ptx> [--case <f>|--case-json <j>] [--g13] [--max-ulp N]"
            )
        );
        return ExitCode::FAILURE;
    }

    let load_one =
        |p: &str, label: &'static str| -> Result<(Module, String), (&'static str, String)> {
            let src = read_input(p).map_err(|e| (label, e))?;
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
        let (bname, fmt) = match &c.compare_buf {
            Some((n, f)) => (n.as_str(), f.clone()),
            None => ("", CheckFormat::U32),
        };
        let (slice_a, slice_b) = if let Some(&(off, len)) = c.buffers.get(bname) {
            (
                &ga[off as usize..off as usize + len],
                &gb[off as usize..off as usize + len],
            )
        } else {
            (ga.as_slice(), gb.as_slice())
        };
        let rep = match compare_bytes(slice_a, slice_b, &fmt, max_ulp) {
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
    let ca = match compile_for_g13(ka, opt_level, tg_threads) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen_a", &e));
            return ExitCode::FAILURE;
        }
    };
    let cb = match compile_for_g13(kb, opt_level, tg_threads) {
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
                "subcommands: lower | check | eval | diff | batch | evolve | archive | live-bench"
            )
        );
        return ExitCode::FAILURE;
    };
    let rest = &args[2..];
    match cmd {
        "lower" => cmd_lower(rest),
        "check" => cmd_check(rest),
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
