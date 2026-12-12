// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline KIR evaluation. The CPU reference and G13 simulator share a case
//! and numerical policy. This crate never opens a device or submits work.

pub mod case;
pub mod json;
pub use agx_codegen::OptLevel;
use agx_codegen::{
    AgxBinary, G13Occupancy, InstMix, SiliconBinary, classify_inst_mix, estimate_binary_cycles,
    fnv1a64, g13_occupancy,
};
pub use case::{
    CaseSpec, CheckFormat, CheckSpec, CompareReport, Mismatch, compare_all_buffers, load_case,
};
use case::{pack_params_with_base, pack_uniform_template};
pub use kir::interp::{FloatMode, Launch};
use kir::interp::{run_with_float_mode, static_memory};
use kir::ir::{Kernel, Module};
use std::time::Instant;

fn is_kir_source(src: &str) -> bool {
    src.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .is_some_and(|first| first.starts_with("kir "))
}

/// Parse and verify textual KIR or PTX, returning the detected format.
pub fn parse_module_auto(src: &str) -> Result<(Module, &'static str), (&'static str, String)> {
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

pub fn select_kernel<'a>(module: &'a Module, name: Option<&str>) -> Result<&'a Kernel, String> {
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

#[derive(Clone, Debug)]
pub struct CompileMetrics {
    pub tier1_binary: AgxBinary,
    pub silicon: SiliconBinary,
    pub ntid_uniform_base: u8,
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
}

pub fn compile_for_g13(
    kernel: &Kernel,
    opt_level: OptLevel,
    tg_threads: u32,
) -> Result<CompileMetrics, String> {
    let t0 = Instant::now();
    let bundle = kir_runtime::g13::compile(kernel, opt_level)?;
    let compile_us = t0.elapsed().as_micros() as u64;

    let cyc = estimate_binary_cycles(&bundle.tier1.binary).map_err(|e| e.to_string())?;
    let mix = classify_inst_mix(&bundle.tier1.binary).map_err(|e| e.to_string())?;

    let shared_bytes = kernel.layout.shared as u32;
    let occ = g13_occupancy(bundle.silicon.reg_groups, shared_bytes, tg_threads);
    let code_hash = fnv1a64(&bundle.silicon.code);
    let si_bytes = bundle.silicon.code.len();
    let gprs = bundle.silicon.gpr_count;
    let uniform_regs = bundle.tier1.uniform_regs;
    let ntid_uniform_base = bundle.tier1.ntid_uniform_base;
    let fma_fused = bundle.tier1.opt_report.peephole.fmas_fused;
    let dce = bundle.tier1.opt_report.peephole.dead_insts_removed;

    Ok(CompileMetrics {
        tier1_binary: bundle.tier1.binary,
        silicon: bundle.silicon,
        ntid_uniform_base,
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
    })
}

pub fn case_tg_threads(case: Option<&CaseSpec>) -> u32 {
    case.map_or(64, |c| {
        c.launch.block[0]
            .saturating_mul(c.launch.block[1])
            .saturating_mul(c.launch.block[2])
    })
}

pub fn verify_output_against_case(
    case: &CaseSpec,
    got_global: &[u8],
    cpu_ref: Option<&[u8]>,
) -> Result<CompareReport, String> {
    if let Some(chk) = case.check() {
        let mut report = compare_all_buffers(case, None, got_global, chk.max_ulp)?;
        // Two outputs can each fall within tolerance of the expectation yet
        // exceed that tolerance relative to one another.
        if report.ok && cpu_ref.is_some() {
            let comparison = compare_all_buffers(case, cpu_ref, got_global, chk.max_ulp)?;
            if !comparison.ok {
                return Ok(comparison);
            }
            report.max_ulp = report.max_ulp.max(comparison.max_ulp);
        }
        return Ok(report);
    }
    if cpu_ref.is_some() {
        return compare_all_buffers(case, cpu_ref, got_global, 0);
    }
    Err("verification requires a named check or reference output".into())
}

pub fn run_cpu_case(
    module: &Module,
    kernel: &Kernel,
    case: &CaseSpec,
    mode: FloatMode,
) -> Result<(Vec<u8>, u64), String> {
    let mut mem = static_memory(module).map_err(|e| e.to_string())?;
    let dyn_base = mem.global.len().next_multiple_of(256);
    let params = pack_params_with_base(kernel, case, dyn_base as u64)?;
    mem.global.resize(dyn_base, 0);
    mem.global.extend_from_slice(case.initial_memory());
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
    let output = if dyn_base == 0 {
        mem.global
    } else {
        mem.global.split_off(dyn_base)
    };
    Ok((output, int_us))
}

/// Stage names match the JSON CLI. Comparison failures retain their first mismatch.
#[derive(Debug)]
pub struct EvalError {
    pub stage: &'static str,
    pub message: String,
    pub comparison: Option<Box<CompareReport>>,
}

impl EvalError {
    pub fn new(stage: &'static str, message: impl Into<String>) -> Self {
        Self {
            stage,
            message: message.into(),
            comparison: None,
        }
    }

    fn mismatch(stage: &'static str, report: CompareReport) -> Self {
        let message = if stage == "sim_diff" {
            format!(
                "tier1 sim diverged from KIR interp (sim_ulp={}, count={})",
                report.max_ulp, report.mismatches
            )
        } else {
            let at = report
                .first
                .as_ref()
                .map_or_else(String::new, |m| format!(" at idx {}", m.idx));
            format!(
                "mismatch (max_ulp={}, count={}{at})",
                report.max_ulp, report.mismatches
            )
        };
        Self {
            stage,
            message,
            comparison: Some(Box::new(report)),
        }
    }
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.stage, self.message)
    }
}
impl std::error::Error for EvalError {}

#[derive(Debug)]
pub struct CpuResult {
    pub output: Vec<u8>,
    pub int_us: u64,
    /// Absent for a seed without an expected output or supplied reference.
    pub check: Option<CompareReport>,
}

#[derive(Debug)]
pub struct Evaluation {
    pub metrics: CompileMetrics,
    pub cpu: CpuResult,
    pub simulation: CompareReport,
    /// Uniform bytes and relocation offsets used for the simulation.
    pub uniforms: (Vec<u8>, Vec<usize>),
}

/// Interpret the selected entry and enforce any case expectation and baseline.
/// A missing expectation and baseline leaves the CPU result unchecked.
pub fn evaluate_cpu(
    module: &Module,
    kernel: &Kernel,
    case: &CaseSpec,
    mode: FloatMode,
    baseline: Option<&[u8]>,
) -> Result<CpuResult, EvalError> {
    let (output, int_us) =
        run_cpu_case(module, kernel, case, mode).map_err(|e| EvalError::new("interp", e))?;
    let check = if case.check().is_some() || baseline.is_some() {
        let report = verify_output_against_case(case, &output, baseline)
            .map_err(|e| EvalError::new("check", e))?;
        if !report.ok {
            return Err(EvalError::mismatch("interp", report));
        }
        Some(report)
    } else {
        None
    };
    Ok(CpuResult {
        output,
        int_us,
        check,
    })
}

/// Evaluate alternative launch geometry without changing the saved case or copying its buffers.
/// The caller is responsible for preserving the workload, including any tail guards.
pub fn evaluate_with_launch(
    module: &Module,
    entry: Option<&str>,
    case: &CaseSpec,
    launch: Launch,
    mode: FloatMode,
    opt: OptLevel,
    baseline: Option<&[u8]>,
) -> Result<Evaluation, EvalError> {
    let mut trial = case.clone();
    trial.launch = launch;
    evaluate(module, entry, &trial, mode, opt, baseline)
}

/// Interpret, compile once and compare the Tier-1 simulator with the interpreter.
/// A successful result establishes agreement on this case only. The optional
/// baseline is the complete dynamic arena from another execution of the same case.
pub fn evaluate(
    module: &Module,
    entry: Option<&str>,
    case: &CaseSpec,
    mode: FloatMode,
    opt: OptLevel,
    baseline: Option<&[u8]>,
) -> Result<Evaluation, EvalError> {
    let kernel = select_kernel(module, entry).map_err(|e| EvalError::new("kernel", e))?;
    let cpu = evaluate_cpu(module, kernel, case, mode, baseline)?;
    let metrics = compile_for_g13(kernel, opt, case_tg_threads(Some(case)))
        .map_err(|e| EvalError::new("codegen", e))?;
    let uniforms = pack_uniform_template(
        kernel,
        metrics.uniform_regs,
        metrics.ntid_uniform_base,
        case,
    )
    .map_err(|e| EvalError::new("sim_diff", e))?;
    let simulated = kir_runtime::g13::simulate(
        &metrics.tier1_binary,
        case.launch,
        metrics.shared_bytes as usize,
        &uniforms.0,
        &uniforms.1,
        case.initial_memory().to_vec(),
    )
    .map_err(|e| EvalError::new("sim_diff", e))?;
    let simulation = if case.check().is_some() {
        verify_output_against_case(case, &simulated, Some(&cpu.output))
    } else {
        compare_all_buffers(
            case,
            Some(&cpu.output),
            &simulated,
            u32::from(metrics.fma_fused > 0),
        )
    }
    .map_err(|e| EvalError::new("sim_diff", e))?;
    if !simulation.ok {
        return Err(EvalError::mismatch("sim_diff", simulation));
    }
    Ok(Evaluation {
        metrics,
        cpu,
        simulation,
        uniforms,
    })
}

#[cfg(test)]
mod validation_tests {
    use super::{load_case, verify_output_against_case};

    #[test]
    fn named_check_also_requires_direct_agreement_with_reference() {
        let case =
            load_case(r#"{"bufs":{"x":{"zeros":4}},"check":{"buf":"x","f32":[1],"max_ulp":1}}"#)
                .expect("case");
        let a = (1.0f32.to_bits() - 1).to_le_bytes();
        let b = (1.0f32.to_bits() + 1).to_le_bytes();
        assert!(
            verify_output_against_case(&case, &a, None)
                .expect("first")
                .ok
        );
        assert!(
            verify_output_against_case(&case, &b, None)
                .expect("second")
                .ok
        );
        let report = verify_output_against_case(&case, &a, Some(&b)).expect("reference");
        assert!(!report.ok);
        assert_eq!(report.max_ulp, 2);
    }
}
