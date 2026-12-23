// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline KIR evaluation. The CPU reference and G13 simulator share a case
//! and numerical policy. This crate never opens a device or submits work.

#[cfg(feature = "o3-canonical")]
mod canonical;
pub mod case;
mod compiler;
mod wave64;
pub use compiler::{CacheStats, Compilation, Compiler};
pub use kir_runtime::capability;
pub use wave64::{Wave64Evaluation, evaluate_wave64};

/// An executable together with its required physical launch geometry.
#[cfg(feature = "o3-canonical")]
pub struct ArenaPlan {
    pub launch: Launch,
    pub metrics: CompileMetrics,
    pub bindings: LaunchBindings,
}

/// One parameter of a launch over a single shared byte arena.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArenaArg {
    Offset(usize),
    Word(u32),
}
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
use kir::interp::run_counted;
pub use kir::interp::{FloatMode, Launch};
use kir::ir::{Kernel, Module};
use std::borrow::Cow;
use std::time::Instant;

fn is_kir_source(src: &str) -> bool {
    src.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#') && !l.starts_with("//"))
        .is_some_and(|first| first.starts_with("kir "))
}

/// Parse and verify textual KIR, Apple AIR or PTX, returning the detected format.
pub fn parse_module_auto(src: &str) -> Result<(Module, &'static str), (&'static str, String)> {
    let (m, fmt) = if is_kir_source(src) {
        (src.parse().map_err(|e| ("parse", format!("{e}")))?, "kir")
    } else if kir::air::is_air_source(src) {
        (
            kir::air::lower(src).map_err(|e| ("air", e.to_string()))?,
            "air",
        )
    } else {
        (
            kir::ptx::lower(src).map_err(|e| ("ptx", e.to_string()))?,
            "ptx",
        )
    };
    // All three parsers verify their result, including SSA dominance.
    Ok((m, fmt))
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
    /// Generated code requires this case's scalar arguments and block dimensions.
    pub launch_specialized: bool,
    pub loads_reused: usize,
    pub stores_forwarded: usize,
    pub stores_removed: usize,
    pub schedule_search: Option<agx_codegen::ScheduleSearch>,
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
    compile_metrics(kernel, opt_level, tg_threads, None, Instant::now())
}

// These inputs are shared by specialization and its cache key. The current
// contents of buffers and the launch's expected output never enter codegen.
#[derive(Clone, PartialEq, Eq)]
struct Binding {
    launch: Launch,
    zero_shared: u32,
    params: Vec<u8>,
}

impl Binding {
    fn new(kernel: &Kernel, case: &CaseSpec) -> Result<Self, String> {
        Ok(Self {
            launch: case.launch(),
            zero_shared: case.zero_shared_bytes(kernel)?,
            params: pack_params_with_base(kernel, case, 0)?,
        })
    }
}

fn specialize(
    kernel: &Kernel,
    config: agx_codegen::LowerConfig,
    case: &Binding,
) -> Option<agx_codegen::lower_kir::LoweredSiliconKernel> {
    #[cfg(feature = "o3-canonical")]
    if let Some(normal) = canonical::pointwise(kernel, case)
        && let Ok(bundle) = agx_codegen::lower_kir_to_silicon_bundle(&normal, config)
    {
        return Some(bundle);
    }
    agx_codegen::lower_kir::specialize_launch(kernel, config, &case.params, case.launch.block)
}

fn compile_metrics(
    kernel: &Kernel,
    opt_level: OptLevel,
    tg_threads: u32,
    isolated: Option<&Binding>,
    t0: Instant,
) -> Result<CompileMetrics, String> {
    let mut launch_specialized = false;
    let bundle = if let Some(case) = isolated {
        let config = agx_codegen::LowerConfig {
            opt_level,
            ..Default::default()
        };
        let shared = case.zero_shared;
        if cfg!(feature = "o3-launch")
            && shared == 0
            && matches!(
                opt_level,
                OptLevel::O3 {
                    scoreboard: agx_codegen::ScoreboardPolicy::BatchSlotZero,
                    ..
                }
            )
            && let Some(bound) = specialize(kernel, config, case)
        {
            launch_specialized = true;
            bound
        } else {
            agx_codegen::lower_isolated_for_launch(kernel, config, shared, tg_threads)
                .map_err(|e| e.to_string())?
        }
    } else {
        kir_runtime::g13::compile(kernel, opt_level)?
    };
    let compile_us = t0.elapsed().as_micros() as u64;

    let cyc = estimate_binary_cycles(&bundle.tier1.binary).map_err(|e| e.to_string())?;
    let mix = classify_inst_mix(&bundle.tier1.binary).map_err(|e| e.to_string())?;

    let shared_bytes = agx_codegen::UscDescriptor::decode(&bundle.silicon.usc_descriptor)
        .map_err(|e| e.to_string())?
        .shared_bytes;
    let occ = g13_occupancy(bundle.silicon.reg_groups, shared_bytes, tg_threads);
    let code_hash = fnv1a64(&bundle.silicon.code);
    let si_bytes = bundle.silicon.code.len();
    let gprs = bundle.silicon.gpr_count;
    let uniform_regs = bundle.tier1.uniform_regs;
    let ntid_uniform_base = bundle.tier1.ntid_uniform_base;
    let fma_fused = bundle.tier1.opt_report.peephole.fmas_fused;
    let dce = bundle.tier1.opt_report.peephole.dead_insts_removed;

    Ok(CompileMetrics {
        launch_specialized,
        loads_reused: bundle.tier1.opt_report.loads_reused,
        stores_forwarded: bundle.tier1.opt_report.stores_forwarded,
        stores_removed: bundle.tier1.opt_report.stores_removed,
        schedule_search: bundle.tier1.opt_report.search,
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

/// Return the CPU result and expose the static part of the final memory
/// image for backends that compare global symbols or device printf records.
pub fn run_cpu_with_globals(
    module: &Module,
    kernel: &Kernel,
    case: &CaseSpec,
    mode: FloatMode,
    inspect: impl FnOnce(&[u8]),
) -> Result<CpuResult, String> {
    run_cpu_logged(module, kernel, case, mode, inspect).map(|(cpu, _)| cpu)
}

pub fn run_cpu_case(
    module: &Module,
    kernel: &Kernel,
    case: &CaseSpec,
    mode: FloatMode,
) -> Result<(Vec<u8>, u64), String> {
    let (cpu, _) = run_cpu_logged(module, kernel, case, mode, |_| {})?;
    Ok((cpu.output, cpu.int_us))
}

// Retain the launch binding so that compilation cannot drift from the
// reference case, and an ordered rendezvous needs only one CPU execution.
fn run_cpu_logged<'a>(
    module: &Module,
    kernel: &'a Kernel,
    case: &CaseSpec,
    mode: FloatMode,
    inspect_globals: impl FnOnce(&[u8]),
) -> Result<(CpuResult, Cow<'a, Kernel>), String> {
    let bound = case.bind_kernel(module, kernel)?;
    let kernel = bound.as_ref();
    let mut mem = case.static_memory(module)?;
    let dyn_base = mem.global.len().next_multiple_of(256);
    let params = pack_params_with_base(kernel, case, dyn_base as u64)?;
    mem.global.resize(dyn_base, 0);
    mem.global.extend_from_slice(case.initial_memory());
    let t0 = Instant::now();
    let mut issued_steps = None;
    let specialized = if case.ordered_rendezvous() || case.collective_split() {
        let specialize = if case.collective_split() {
            kir::interp::collective_split
        } else {
            kir::interp::ordered_rendezvous
        };
        Some(
            specialize(
                kernel,
                case.launch,
                &params,
                &mut mem.global,
                &mem.constant,
                mode,
            )
            .map_err(|e| e.to_string())?,
        )
    } else {
        issued_steps = Some(
            run_counted(
                kernel,
                case.launch,
                &params,
                &mut mem.global,
                &mem.constant,
                mode,
            )
            .map_err(|e| e.to_string())?,
        );
        None
    };
    let int_us = t0.elapsed().as_micros() as u64;
    case.verify_globals(module, &mem.global[..dyn_base])?;
    inspect_globals(&mem.global[..dyn_base]);
    let messages = kir::printf::messages(kernel, &mem.global).map_err(|e| e.to_string())?;
    let output = if dyn_base == 0 {
        mem.global
    } else {
        mem.global.split_off(dyn_base)
    };
    Ok((
        CpuResult {
            issued_steps,
            output,
            int_us,
            messages,
            check: None,
        },
        specialized.map(Cow::Owned).unwrap_or(bound),
    ))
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
    /// Number of reference issues, absent for instrumented rendezvous passes.
    pub issued_steps: Option<u64>,
    pub messages: Vec<String>,
    pub output: Vec<u8>,
    pub int_us: u64,
    /// Absent for a seed without an expected output or supplied reference.
    pub check: Option<CompareReport>,
}

#[derive(Debug, Clone)]
pub struct LaunchBindings(
    pub Vec<u8>,
    pub Vec<usize>,
    pub Option<agx_iogpu::transport::ModuleArena>,
);

#[derive(Debug)]
pub struct Evaluation {
    pub metrics: CompileMetrics,
    pub cpu: CpuResult,
    pub simulation: CompareReport,
    /// Uniform bytes and relocation offsets used for the simulation.
    pub uniforms: LaunchBindings,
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
    interpret(module, kernel, case, mode, baseline, |_| {}).map(|(cpu, _)| cpu)
}

fn interpret<'a>(
    module: &Module,
    kernel: &'a Kernel,
    case: &CaseSpec,
    mode: FloatMode,
    baseline: Option<&[u8]>,
    inspect_globals: impl FnOnce(&[u8]),
) -> Result<(CpuResult, Cow<'a, Kernel>), EvalError> {
    let (mut cpu, bound) = run_cpu_logged(module, kernel, case, mode, inspect_globals)
        .map_err(|e| EvalError::new("interp", e))?;
    if case.check().is_some() || baseline.is_some() {
        let report = verify_output_against_case(case, &cpu.output, baseline)
            .map_err(|e| EvalError::new("check", e))?;
        if !report.ok {
            return Err(EvalError::mismatch("interp", report));
        }
        cpu.check = Some(report);
    }
    Ok((cpu, bound))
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
    evaluate(
        module,
        entry,
        &case.with_launch(launch),
        mode,
        opt,
        baseline,
    )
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
    evaluate_with_readback(module, entry, case, mode, opt, baseline, |_| {})
}

/// Expose the simulator's dynamic arena after a successful differential check.
/// The callback borrows the original bytes, so ordinary evaluation needs no extra copy.
pub fn evaluate_with_readback(
    module: &Module,
    entry: Option<&str>,
    case: &CaseSpec,
    mode: FloatMode,
    opt: OptLevel,
    baseline: Option<&[u8]>,
    readback: impl FnOnce(&[u8]),
) -> Result<Evaluation, EvalError> {
    let kernel = select_kernel(module, entry).map_err(|e| EvalError::new("kernel", e))?;
    let (cpu, bound) = interpret(module, kernel, case, mode, baseline, |_| {})?;
    evaluate_bound(module, &bound, case, opt, cpu, |_, dynamic| {
        readback(dynamic)
    })
}

fn evaluate_bound(
    module: &Module,
    kernel: &Kernel,
    case: &CaseSpec,
    opt: OptLevel,
    cpu: CpuResult,
    readback: impl FnOnce(&[u8], &[u8]),
) -> Result<Evaluation, EvalError> {
    let start = Instant::now();
    let binding = Binding::new(kernel, case).map_err(|e| EvalError::new("codegen", e))?;
    let metrics = compile_metrics(
        kernel,
        opt,
        case_tg_threads(Some(case)),
        Some(&binding),
        start,
    )
    .map_err(|e| EvalError::new("codegen", e))?;
    finish_evaluation(module, kernel, case, cpu, metrics, readback)
}

fn finish_evaluation(
    module: &Module,
    kernel: &Kernel,
    case: &CaseSpec,
    cpu: CpuResult,
    metrics: CompileMetrics,
    readback: impl FnOnce(&[u8], &[u8]),
) -> Result<Evaluation, EvalError> {
    let binding_error = |e: String| EvalError::new("sim_diff", e);
    let (mut uniforms, device, dynamic) = if !metrics.silicon.requires_module_arena {
        let template = pack_uniform_template(
            kernel,
            metrics.uniform_regs,
            metrics.ntid_uniform_base,
            case,
        )
        .map_err(binding_error)?;
        (
            LaunchBindings(template.0, template.1, None),
            case.initial_memory().to_vec(),
            0,
        )
    } else {
        // Mirror the interpreter's global layout. Bind constants behind the
        // dynamic arena. Rebase only the arena and optional parameter pointers.
        let mem = case.static_memory(module).map_err(binding_error)?;
        let dynamic = mem.global.len().next_multiple_of(256);
        let params = pack_params_with_base(kernel, case, dynamic as u64).map_err(binding_error)?;
        let arena = agx_iogpu::transport::ModuleArena::pack(
            mem.global,
            &mem.constant,
            case.initial_memory(),
            params,
            metrics.silicon.scratch_stride != 0 || agx_codegen::dispatch_indirect_params(kernel),
        )
        .with_scratch(
            metrics.silicon.scratch_stride,
            metrics.silicon.cta_stride,
            case.launch.grid,
            case.launch.block,
        )
        .map_err(binding_error)?;
        let (fields, offsets) = arena.fields();
        let bytes = kir_runtime::g13::uniforms_for_launch(
            fields,
            metrics.uniform_regs,
            metrics.ntid_uniform_base,
            case.launch,
        )
        .map_err(binding_error)?;
        let device = arena.image().to_vec();
        (
            LaunchBindings(bytes, offsets.to_vec(), Some(arena)),
            device,
            dynamic,
        )
    };
    let launched_shared = kernel
        .shared_allocation(case.launch.dynamic_shared)
        .ok_or_else(|| EvalError::new("sim_diff", "shared size overflow"))?;
    let launched_shared = if metrics.silicon.cta_stride != 0 {
        if launched_shared > metrics.silicon.cta_stride as usize {
            return Err(EvalError::new("sim_diff", "launch exceeds CTA frame"));
        }
        metrics.shared_bytes as usize
    } else {
        launched_shared
    };
    if launched_shared > metrics.shared_bytes as usize
        && metrics.tier1_binary.report.uses_shared_memory
    {
        return Err(EvalError::new(
            "sim_diff",
            "launch exceeds compiled shared allocation",
        ));
    }
    let simulated = kir_runtime::g13::simulate(
        &metrics.tier1_binary,
        case.launch,
        launched_shared,
        &uniforms.0,
        &uniforms.1,
        device,
    )
    .map_err(binding_error)?;
    case.verify_globals(module, &simulated[..dynamic])
        .map_err(binding_error)?;
    let mut messages =
        kir::printf::messages(kernel, &simulated).map_err(|e| binding_error(e.to_string()))?;
    if messages != cpu.messages {
        // Device threads can reserve printf slots in a different order.
        messages.sort();
        let mut reference = cpu.messages.clone();
        reference.sort();
        if messages != reference {
            return Err(binding_error("device printf messages differ".into()));
        }
    }
    if let Some(arena) = &mut uniforms.2 {
        arena.record_simulation(&simulated).map_err(binding_error)?;
    }
    let globals = &simulated[..dynamic];
    let simulated = &simulated[dynamic..dynamic + case.initial_memory().len()];
    let simulation = if case.check().is_some() {
        verify_output_against_case(case, simulated, Some(&cpu.output))
    } else {
        compare_all_buffers(
            case,
            Some(&cpu.output),
            simulated,
            u32::from(metrics.fma_fused > 0),
        )
    }
    .map_err(|e| EvalError::new("sim_diff", e))?;
    if !simulation.ok {
        return Err(EvalError::mismatch("sim_diff", simulation));
    }
    readback(globals, simulated);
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
