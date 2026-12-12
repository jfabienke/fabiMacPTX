// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic offline search over KIR modules. Hardware measurements are
//! supplied by the caller. No command-line parsing or device access is required.

pub mod archive;
pub mod batch;
mod evolve;
pub mod mutate;
pub use evolve::{
    EvaluatedElite, NicheKey, SearchOptions, SearchReport, Seed, ValidationStatus, evolve,
    promote_elites,
};

use kir_eval::EvalError;

/// Timing and verification details supplied by a hardware runner.
#[derive(Clone, Debug)]
pub struct LiveResult {
    pub ok: bool,
    pub guards: bool,
    pub live_ulp: u32,
    pub mismatches: usize,
    pub min_ns: u64,
    pub p50_ns: u64,
    pub p90_ns: u64,
    pub wall_us: u64,
}

impl LiveResult {
    pub fn passed(&self) -> bool {
        self.ok && self.guards && self.mismatches == 0
    }
}

// Keep input order across thread counts so tie-breaking and bandit rewards
// remain deterministic. Never silently discard a failed worker's candidates.
fn parallel_map<T: Send, U: Send>(
    items: Vec<T>,
    f: impl Fn(T) -> U + Sync,
) -> Result<Vec<U>, EvalError> {
    let count = items.len();
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(count);
    if workers < 2 {
        return Ok(items.into_iter().map(f).collect());
    }
    let size = count.div_ceil(workers);
    let mut iter = items.into_iter();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let f = &f;
        while iter.len() > 0 {
            let chunk: Vec<_> = iter.by_ref().take(size).collect();
            handles.push(scope.spawn(move || chunk.into_iter().map(f).collect::<Vec<_>>()));
        }
        let mut out = Vec::with_capacity(count);
        let mut failed = false;
        for handle in handles {
            match handle.join() {
                Ok(chunk) => out.extend(chunk),
                Err(_) => failed = true,
            }
        }
        if failed {
            return Err(EvalError::new(
                "worker",
                "candidate evaluation worker failed",
            ));
        }
        Ok(out)
    })
}
