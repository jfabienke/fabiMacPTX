// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline differential execution. Compare the entire dynamic arena, including
//! input buffers, inactive elements, padding and any guard bytes.
use crate::{
    CaseSpec, EvalError, FloatMode, OptLevel, compare_all_buffers, evaluate_bound, interpret,
    pack_params_with_base, select_kernel,
};
use agx_codegen::{FpPolicy, OptTune};
use kir::OptimizationTier;
use kir::interp::wave64;
use kir::ir::Module;
use kir_runtime::capability::{Support, TargetEnvironment};

#[derive(Debug)]
pub struct Wave64Evaluation {
    /// Full writable module prefix, including padding up to the dynamic arena.
    pub globals: Vec<u8>,
    pub output: Vec<u8>,
    pub messages: Vec<String>,
    pub stats: wave64::Stats,
    pub g13_checked: bool,
}

fn exact(output: &[u8], other: &[u8], target: &str) -> Result<(), EvalError> {
    if output != other {
        let byte = output
            .iter()
            .zip(other)
            .position(|(a, b)| a != b)
            .unwrap_or(output.len().min(other.len()));
        return Err(EvalError::new(
            "wave64_diff",
            format!("wave64 differs from {target} at arena byte {byte}"),
        ));
    }
    Ok(())
}

/// Execute KIR on the functional wave64 simulator and the reference interpreter.
/// Optionally require bitwise agreement with strict O2 G13 simulation as well.
/// Case tolerances apply only to the independently supplied expected output.
pub fn evaluate_wave64(
    module: &Module,
    entry: Option<&str>,
    case: &CaseSpec,
    mode: FloatMode,
    compare_g13: bool,
) -> Result<Wave64Evaluation, EvalError> {
    let kernel = select_kernel(module, entry).map_err(|e| EvalError::new("kernel", e))?;
    let unsupported = |s: String| EvalError::new("wave64_requirements", s);
    if case.collective_split() || case.ordered_rendezvous() {
        return Err(unsupported(
            "specialized rendezvous requires a different scheduler".into(),
        ));
    }
    let bound = case
        .bind_kernel(module, kernel)
        .map_err(|e| EvalError::new("case", e))?;
    let req = bound
        .requirements(mode)
        .map_err(|e| EvalError::new("verify", e.to_string()))?;
    let report = TargetEnvironment::wave64_simulator(mode).assess(&req, Some(case.launch()));
    if let Some(reason) = report.issues.first() {
        return Err(unsupported((*reason).into()));
    }
    for d in &report.decisions {
        if let Support::Unsupported(reason) = d.support {
            let site = d.requirement.sites[0];
            return Err(unsupported(format!(
                "{} ^{}:{} {}: {reason}",
                kernel.name, site.block, site.instruction, d.requirement.operation.op
            )));
        }
    }

    let mut mem = case
        .static_memory(module)
        .map_err(|e| EvalError::new("case", e))?;
    let base = mem.global.len().next_multiple_of(256);
    let params =
        pack_params_with_base(&bound, case, base as u64).map_err(|e| EvalError::new("case", e))?;
    mem.global.resize(base, 0);
    // Direct G13 bindings omit globals declared solely by sibling entries.
    // In that case the module state must remain byte-identical to its input.
    let unbound = (compare_g13 && base != 0 && bound.data.is_empty()).then(|| mem.global.clone());
    mem.global.extend_from_slice(case.initial_memory());
    let resources = case
        .buffers()
        .values()
        .map(|&(offset, len)| {
            let start = base + offset as usize;
            start..start + len
        })
        .collect::<Vec<_>>();
    let stats = wave64::run_with_resources(
        &req,
        case.launch(),
        &params,
        &mut mem.global,
        &mem.constant,
        &resources,
    )
    .map_err(|e| EvalError::new("wave64", e.to_string()))?;
    let messages = kir::printf::messages(&bound, &mem.global)
        .map_err(|e| EvalError::new("wave64", e.to_string()))?;
    let (globals, output) = mem.global.split_at(base);
    let mut comparison = Ok(());
    let (cpu, reference) = interpret(module, kernel, case, mode, None, |image| {
        comparison = exact(globals, image, "KIR reference globals");
    })?;
    comparison?;
    exact(output, &cpu.output, "KIR reference")?;
    if compare_g13 {
        let mut comparison = None;
        evaluate_bound(
            module,
            &reference,
            case,
            OptLevel::Custom(OptTune::for_tier(OptimizationTier::O2, FpPolicy::Strict)),
            cpu,
            |prefix, bytes| {
                let image = if prefix.is_empty() {
                    unbound.as_deref().unwrap_or(prefix)
                } else {
                    prefix
                };
                comparison = Some(
                    exact(globals, image, "G13 globals").and_then(|()| exact(output, bytes, "G13")),
                );
            },
        )?;
        comparison.ok_or_else(|| EvalError::new("wave64_diff", "missing G13 readback"))??;
    } else if case.check().is_none() {
        // Both engines can make the same stray write.
        compare_all_buffers(case, Some(&cpu.output), output, 0)
            .map_err(|e| EvalError::new("wave64_diff", e))?;
    }
    let globals = globals.to_vec();
    mem.global.drain(..base);
    Ok(Wave64Evaluation {
        output: mem.global,
        globals,
        messages,
        stats,
        g13_checked: compare_g13,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn exact_comparison_includes_padding_length_and_signed_zero() {
        assert!(super::exact(&[0; 8], &[0; 4], "test").is_err());
        assert!(super::exact(&0_f32.to_le_bytes(), &(-0_f32).to_le_bytes(), "test").is_err());
    }
}
