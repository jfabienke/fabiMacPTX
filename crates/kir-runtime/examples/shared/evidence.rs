//! Probe production caches and candidate gates outside control timing.
use super::{Case, Module, Program, Result};
use agx_codegen::{LoweredSiliconKernel, ScheduleTrial};
use amd_codegen::compose::{Inputs, PackageCache, Route};
use kir_runtime::{
    Binding::{InOut, Input, Scalar},
    Device,
    Dtype::{F32, I32, U32},
    OptimizationTier, Target, VerifiedKernel,
};
use std::{sync::Arc, time::Instant};

fn hits<T>(
    trials: usize,
    mut lookup: impl FnMut() -> Result<T>,
    same: impl Fn(&T, &T) -> bool,
) -> Result<(T, Vec<u128>)> {
    let first = lookup()?;
    // Amortize the clock tick. Check every handle outside the timed interval.
    let mut batch = Vec::with_capacity(32);
    let mut times = Vec::with_capacity(trials);
    for _ in 0..trials {
        let start = Instant::now();
        for _ in 0..32 {
            batch.push(lookup()?);
        }
        times.push(start.elapsed().as_nanos().div_ceil(32));
        if !batch.iter().all(|other| same(&first, other)) {
            return Err("cache returned a different handle".into());
        }
        batch.clear();
    }
    Ok((first, times))
}

fn g13_contract(p: &LoweredSiliconKernel) -> String {
    let t = &p.tier1;
    let s = &p.silicon;
    format!(
        "{:?}",
        (
            &t.param_offsets,
            t.uniform_regs,
            t.ntid_uniform_base,
            s.reg_groups,
            s.gpr_count,
            s.scratch_stride,
            s.cta_stride,
            s.requires_module_arena,
            s.contains_trap,
            t.binary.usc_descriptor
        )
    )
}

impl Program {
    pub fn contract(&self) -> String {
        match self {
            Self::G13(p) => g13_contract(p),
            Self::Cdna(p) => format!(
                "{:?}",
                (
                    p.artifact().contract(),
                    p.logical_block(),
                    p.physical_groups(),
                    p.ordered_dispatches(),
                    p.fault_bytes_per_group(),
                    p.requires_lds_audit()
                )
            ),
        }
    }

    pub fn evidence(&self, c: &Case, trials: usize, dir: &std::path::Path) -> Result<String> {
        let (times, experiment, family, recognition, gate, alternatives, replayed) = match self {
            Self::G13(p) => {
                let bindings = match c.kernel.name.as_str() {
                    "vec_add" => vec![Input(F32), Input(F32), InOut(F32)],
                    "saxpy" => vec![Scalar(I32), Scalar(F32), Input(F32), InOut(F32)],
                    "load_store_load" => vec![Input(U32), InOut(U32), InOut(U32), Scalar(U32)],
                    "tickets" => vec![InOut(U32); 2],
                    "logical_warps" => vec![InOut(U32)],
                    "shared_reverse" => vec![Input(F32), InOut(F32)],
                    "partial_down" => vec![Input(U32), InOut(U32)],
                    "tensor_wmma" => vec![Input(U32), Input(U32), Input(F32), InOut(F32)],
                    _ => return Err("unknown fixture interface".into()),
                };
                let k = VerifiedKernel::import(
                    Module {
                        kernels: vec![c.kernel.clone()],
                    },
                    &c.kernel.name,
                    bindings,
                )?;
                let device = Device::new(Target::G13Simulator);
                let (exe, times) = hits(
                    trials,
                    || {
                        Ok(device.compile_with_tier(
                            &k,
                            OptimizationTier::O3,
                            Default::default(),
                        )?)
                    },
                    kir_runtime::Executable::shares_code_with,
                )?;
                let cached = exe.binary().ok_or("missing G13 image")?;
                if g13_contract(cached) != self.contract()
                    || cached.silicon.code != p.silicon.code
                    || cached.silicon.usc_descriptor != p.silicon.usc_descriptor
                    || cached.tier1.binary.code != p.tier1.binary.code
                {
                    return Err("Device control differs from uncached G13".into());
                }
                let search = p.tier1.opt_report.search;
                let scored = search.map_or(0, |s| {
                    s.trials
                        .iter()
                        .filter(|t| matches!(t, ScheduleTrial::Scored { .. }))
                        .count()
                });
                (
                    times,
                    "schedule_search",
                    "o3",
                    if search.is_some() {
                        "matched"
                    } else {
                        "no_search"
                    },
                    if scored > 1 {
                        "eligible"
                    } else {
                        "no_distinct_schedule"
                    },
                    scored.saturating_sub(1),
                    0,
                )
            }
            Self::Cdna(p) => {
                let mut cache = PackageCache::new(1);
                let control = p.artifact();
                let (package, times) = hits(
                    trials,
                    || {
                        Ok(cache.compile(
                            &c.kernel,
                            control.target(),
                            c.launch.block,
                            Route::Reusable,
                        )?)
                    },
                    Arc::ptr_eq,
                )?;
                if package.control().hsaco_bytes() != control.hsaco_bytes()
                    || package.control().contract() != control.contract()
                {
                    return Err("Package control differs from uncached CDNA".into());
                }
                let candidates = package.candidates();
                let analysis = candidates.analysis();
                let input = Inputs {
                    launch: c.launch,
                    params: &c.params,
                    ranges: &c.allocations,
                    arena: &c.input,
                };
                let gate = candidates.eligible(&input).err().unwrap_or("eligible");
                let alternatives = candidates.artifacts().len();
                for (j, art) in candidates.artifacts().iter().enumerate() {
                    std::fs::write(dir.join(format!("candidate-{j}")), art.hsaco_bytes())?;
                }
                let mut replayed = 0;
                if gate == "eligible" {
                    for j in 0..alternatives {
                        if !c.expected.contains(&candidates.simulate(j, &input)?) {
                            return Err(format!("{} disagrees with host", candidates.id(j)).into());
                        }
                        replayed += 1;
                    }
                }
                (
                    times,
                    "composition",
                    analysis.family,
                    analysis.reason,
                    gate,
                    alternatives,
                    replayed,
                )
            }
        };
        let recognized = matches!(recognition, "matched" | "target" | "geometry");
        let eligible = gate == "eligible";
        Ok(format!(
            r#""cache_hit_ns":{times:?},"experiment":"{experiment}","family":"{family}","recognition":"{recognition}","recognized":{recognized},"gate":"{gate}","eligible":{eligible},"alternatives":{alternatives},"alternatives_replayed":{replayed}"#
        ))
    }
}

#[test]
fn cached_saxpy_rechecks_aliasing() -> Result<()> {
    let mut cache = PackageCache::new(1);
    let mut first = None;
    for (name, gate) in [
        ("saxpy", Ok(())),
        ("saxpy_alias", Err("alias")),
        ("saxpy", Ok(())),
    ] {
        let c = super::fixtures::fixture(name)?;
        let pkg = cache.compile(
            &c.kernel,
            amd_isa::AmdTarget::mi350x(),
            c.launch.block,
            Route::Reusable,
        )?;
        assert!(Arc::ptr_eq(first.get_or_insert_with(|| pkg.clone()), &pkg));
        let input = Inputs {
            launch: c.launch,
            params: &c.params,
            ranges: &c.allocations,
            arena: &c.input,
        };
        assert_eq!(pkg.candidates().eligible(&input), gate);
        let dispatch = pkg.bind(input, "offline", &Default::default())?;
        assert_eq!(
            dispatch.artifact().hsaco_bytes(),
            pkg.control().hsaco_bytes()
        );
        assert!(c.expected.contains(&dispatch.simulate()?));
    }
    Ok(())
}
