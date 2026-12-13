// SPDX-License-Identifier: MIT OR Apache-2.0
//! Parallel candidate evaluation, code deduplication and Pareto selection.
use crate::{LiveResult, parallel_map};
use kir_eval::{
    CaseSpec, CompileMetrics, EvalError, FloatMode, OptLevel, compile_for_g13, evaluate,
    parse_module_auto, select_kernel,
};
use std::collections::BTreeMap;

/// An in-memory candidate or an input error to count in the failure histogram.
#[derive(Clone, Debug)]
pub struct CandidateInput {
    pub id: String,
    pub thought: String,
    pub src: Result<String, (&'static str, String)>,
}

impl CandidateInput {
    pub fn new(id: impl Into<String>, source: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            thought: String::new(),
            src: Ok(source.into()),
        }
    }
}

#[derive(Debug)]
pub struct EvalSuccess {
    pub id: String,
    pub thought: String,
    pub order: usize,
    pub int_us: u64,
    pub max_ulp: u32,
    pub metrics: CompileMetrics,
    pub uniform_template: Option<kir_eval::LaunchBindings>,
    pub cpu_global: Option<Vec<u8>>,
    pub dup_count: usize,
    pub pareto: bool,
    pub live: Option<LiveResult>,
}

#[derive(Debug)]
pub struct BatchReport {
    pub survivors: Vec<EvalSuccess>,
    pub valid_count: usize,
    pub dups: usize,
    pub fail_hist: BTreeMap<&'static str, usize>,
    pub fail_samples: Vec<(String, &'static str, String)>,
}

/// Evaluate source strings without opening a device. Omitting the case requests
/// compilation only. Retain the output arena only for subsequent verification.
pub fn evaluate_batch(
    candidates: Vec<CandidateInput>,
    kernel_name: Option<&str>,
    case: Option<&CaseSpec>,
    mode: FloatMode,
    opt_level: OptLevel,
    retain_outputs: bool,
) -> Result<BatchReport, EvalError> {
    let outcomes = parallel_map(candidates, |cand| {
        let run = || -> Result<_, EvalError> {
            let src = cand
                .src
                .as_ref()
                .map_err(|(stage, msg)| EvalError::new(stage, msg))?;
            let (module, _) = parse_module_auto(src).map_err(|(s, m)| EvalError::new(s, m))?;
            if let Some(case) = case {
                let r = evaluate(&module, kernel_name, case, mode, opt_level, None)?;
                Ok((
                    r.metrics,
                    r.cpu.int_us,
                    r.cpu.check.map_or(0, |c| c.max_ulp),
                    retain_outputs.then_some(r.uniforms),
                    retain_outputs.then_some(r.cpu.output),
                ))
            } else {
                let kernel =
                    select_kernel(&module, kernel_name).map_err(|e| EvalError::new("kernel", e))?;
                let metrics = compile_for_g13(kernel, opt_level, kir_eval::case_tg_threads(None))
                    .map_err(|e| EvalError::new("codegen", e))?;
                Ok((metrics, 0, 0, None, None))
            }
        };
        let outcome = run();
        (cand.id, cand.thought, outcome)
    })?;
    let mut valid_count = 0usize;
    let mut fail_hist: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut fail_samples: Vec<(String, &'static str, String)> = Vec::new();
    let mut by_hash: BTreeMap<u64, EvalSuccess> = BTreeMap::new();
    let mut dups = 0usize;

    for (order, (id, thought, result)) in outcomes.into_iter().enumerate() {
        let (metrics, int_us, max_ulp, uniform_template, cpu_global) = match result {
            Ok(data) => data,
            Err(e) => {
                *fail_hist.entry(e.stage).or_insert(0) += 1;
                if fail_samples.len() < 3 {
                    fail_samples.push((id, e.stage, e.message));
                }
                continue;
            }
        };
        valid_count += 1;
        if let Some(first) = by_hash.get_mut(&metrics.code_hash) {
            first.dup_count += 1;
            dups += 1;
        } else {
            by_hash.insert(
                metrics.code_hash,
                EvalSuccess {
                    id,
                    thought,
                    order,
                    int_us,
                    max_ulp,
                    metrics,
                    uniform_template,
                    cpu_global,
                    dup_count: 1,
                    pareto: false,
                    live: None,
                },
            );
        }
    }

    let mut survivors: Vec<_> = by_hash.into_values().collect();
    survivors.sort_by_key(|s| {
        (
            s.metrics.est_cycles,
            s.metrics.gprs,
            s.metrics.si_bytes,
            s.order,
        )
    });
    mark_pareto_front(&mut survivors);
    Ok(BatchReport {
        survivors,
        valid_count,
        dups,
        fail_hist,
        fail_samples,
    })
}

/// Recompute the front after adding measurements. Measured nanoseconds and
/// estimated cycles form distinct fronts. Failed measurements cannot dominate.
pub fn mark_pareto_front(items: &mut [EvalSuccess]) {
    let cost = |item: &EvalSuccess| {
        let perf = match &item.live {
            Some(m) if !m.passed() => return None,
            Some(m) => m.p50_ns,
            None => item.metrics.est_cycles,
        };
        Some((perf, item.metrics.gprs, item.metrics.si_bytes))
    };
    for i in 0..items.len() {
        items[i].pareto = cost(&items[i]).is_some_and(|a| {
            !items.iter().any(|other| {
                other.live.is_some() == items[i].live.is_some()
                    && cost(other).is_some_and(|b| b != a && b.0 <= a.0 && b.1 <= a.1 && b.2 <= a.2)
            })
        });
    }
}
