// SPDX-License-Identifier: MIT OR Apache-2.0
//! `fabimacptx` — machine-ergonomic, token-frugal JSON CLI for LLM-assisted KIR/PTX kernel
//! experimentation, verification, Apple G13 compilation, and gated silicon benchmarking.

mod case;
mod json;

use std::fmt::Write as _;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;
use std::time::Instant;

use agx_codegen::{
    LowerConfig, OptLevel, estimate_binary_cycles, lower_kir_kernel, lower_kir_to_silicon,
};
use kir::interp::{FloatMode, run_with_float_mode, static_memory};
use kir::ir::{Kernel, Module};

use crate::case::{
    CaseSpec, CheckFormat, CompareReport, compare_bytes, load_case, pack_params_for_kernel,
};
use crate::json::{escape, hex_encode};

fn read_input(path: &str) -> Result<String, String> {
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

fn parse_module_auto(src: &str) -> Result<(Module, &'static str), (&'static str, String)> {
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

fn select_kernel<'a>(module: &'a Module, name: Option<&str>) -> Result<&'a Kernel, String> {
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

fn err_json(stage: &str, msg: &str) -> String {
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

struct CompileMetrics {
    si_bytes: usize,
    gprs: u8,
    uniform_regs: u16,
    shared_bytes: u32,
    insts: usize,
    est_cycles: u64,
    stall_cycles: u64,
    fma_fused: usize,
    dce: usize,
    compile_us: u64,
    si_hex: String,
}

fn compile_for_g13(kernel: &Kernel, opt_level: OptLevel) -> Result<CompileMetrics, String> {
    let cfg = LowerConfig {
        opt_level,
        ..LowerConfig::default()
    };
    let t0 = Instant::now();
    let tier1 = lower_kir_kernel(kernel, cfg).map_err(|e| e.to_string())?;
    let cyc = estimate_binary_cycles(&tier1.binary).map_err(|e| e.to_string())?;
    let silicon = lower_kir_to_silicon(kernel, cfg).map_err(|e| e.to_string())?;
    let compile_us = t0.elapsed().as_micros() as u64;

    Ok(CompileMetrics {
        si_bytes: silicon.binary.code.len(),
        gprs: silicon.binary.report.gpr_count,
        uniform_regs: silicon.uniform_regs,
        shared_bytes: kernel.layout.shared as u32,
        insts: cyc.instructions,
        est_cycles: cyc.total_cycles,
        stall_cycles: cyc.stall_cycles,
        fma_fused: tier1.opt_report.peephole.fmas_fused,
        dce: tier1.opt_report.peephole.dead_insts_removed,
        compile_us,
        si_hex: hex_encode(&silicon.binary.code),
    })
}

fn run_cpu_case(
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

fn load_case_opt(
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
    let mut interp_only = false;
    let mut show_hex = false;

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
            "--interp-only" => interp_only = true,
            "--hex" => show_hex = true,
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
                "usage: fabimacptx eval <in|-> [--case <f>|--case-json <j>] [--g13] [--O0|--O2] [--interp-only] [--hex]"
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
        if let Some(ref chk) = c.check {
            let &(off, len) = match c.buffers.get(&chk.buf_name) {
                Some(b) => b,
                None => {
                    println!("{}", err_json("case", "missing check buffer"));
                    return ExitCode::FAILURE;
                }
            };
            let slice = &global[off as usize..off as usize + len];
            let rep = match compare_bytes(&chk.expected, slice, &chk.format, chk.max_ulp) {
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
    }

    if interp_only {
        println!(
            "{{\"ok\":true,\"kernel\":{}{}}}",
            escape(&kernel.name),
            interp_fields
        );
        return ExitCode::SUCCESS;
    }

    let cm = match compile_for_g13(kernel, opt_level) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen", &e));
            return ExitCode::FAILURE;
        }
    };

    let hex_field = if show_hex {
        format!(",\"si_hex\":\"{}\"", cm.si_hex)
    } else {
        String::new()
    };

    println!(
        "{{\"ok\":true,\"kernel\":{},\"opt\":\"{opt_label}\"{interp_fields},\"si_b\":{},\"gprs\":{},\"u_regs\":{},\"sh_b\":{},\"insts\":{},\"est_cyc\":{},\"stall_cyc\":{},\"fma_fused\":{},\"dce\":{},\"cmp_us\":{}{hex_field}}}",
        escape(&kernel.name),
        cm.si_bytes,
        cm.gprs,
        cm.uniform_regs,
        cm.shared_bytes,
        cm.insts,
        cm.est_cycles,
        cm.stall_cycles,
        cm.fma_fused,
        cm.dce,
        cm.compile_us
    );
    ExitCode::SUCCESS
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

    let ca = match compile_for_g13(ka, opt_level) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen_a", &e));
            return ExitCode::FAILURE;
        }
    };
    let cb = match compile_for_g13(kb, opt_level) {
        Ok(m) => m,
        Err(e) => {
            println!("{}", err_json("codegen_b", &e));
            return ExitCode::FAILURE;
        }
    };

    let d_si = cb.si_bytes as isize - ca.si_bytes as isize;
    let d_gprs = i32::from(cb.gprs) - i32::from(ca.gprs);
    let d_cyc = cb.est_cycles as i64 - ca.est_cycles as i64;
    let d_stall = cb.stall_cycles as i64 - ca.stall_cycles as i64;

    println!(
        "{{\"ok\":{equiv_ok}{equiv_fields},\"a\":{{\"si_b\":{},\"gprs\":{},\"est_cyc\":{},\"stall_cyc\":{}}},\"b\":{{\"si_b\":{},\"gprs\":{},\"est_cyc\":{},\"stall_cyc\":{}}},\"delta\":{{\"si_b\":{d_si},\"gprs\":{d_gprs},\"est_cyc\":{d_cyc},\"stall_cyc\":{d_stall}}}}}",
        ca.si_bytes,
        ca.gprs,
        ca.est_cycles,
        ca.stall_cycles,
        cb.si_bytes,
        cb.gprs,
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
                "subcommands: lower | check | eval | diff | live-bench"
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
