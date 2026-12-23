// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reproduce composition costs and compare decoded outputs. No GPU required.
use amd_codegen::{AmdArtifact, compose::Graph};
use amd_isa::AmdTarget;
use kir::builder::KernelBuilder;
use std::time::Instant;

fn measure<T>(mut build: impl FnMut() -> Result<T, String>) -> Result<(T, u128), String> {
    let program = build()?;
    let mut times = [0; 21];
    for t in &mut times {
        let start = Instant::now();
        let other = build()?;
        *t = start.elapsed().as_nanos();
        std::hint::black_box(other);
    }
    times.sort_unstable();
    Ok((program, times[10]))
}
fn report(label: &str, ns: u128, arts: &[AmdArtifact]) {
    let count = |f: fn(&AmdArtifact) -> usize| arts.iter().map(f).sum::<usize>();
    println!(
        "{label},{ns},{},{},{},{},{}",
        arts.len(),
        count(|a| a.report().inst_count),
        count(|a| a.report().code_bytes),
        count(|a| a.report().wait_count),
        arts.iter()
            .map(|a| a.report().vgpr_count)
            .max()
            .unwrap_or_default()
    );
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("variant,package_p50_ns,launches,static_instructions,code_bytes,waits,peak_vgprs");
    let target = AmdTarget::mi350x();
    let mut b = KernelBuilder::new("affine");
    let x = b.input::<f32>("x");
    let y = b.inout::<f32>("y");
    let i = b.global_id_x_i32();
    let a = b.load(x, i);
    let t = b.load(y, i);
    let product = b.mul(a, t);
    let sum = b.add(product, a);
    b.store(y, i, sum);
    let k = b.finish()?;
    let (graph, ns) = measure(|| Graph::compile(&[&k; 4], &[false; 3], target, 128))?;
    let x = vec![0.25; 1024];
    let y = vec![-3.0; 1024];
    let expected = graph.simulate(0, &x, &y)?;
    for (i, name) in ["separate", "fused_wide", "fused_packed"]
        .iter()
        .enumerate()
    {
        if graph.simulate(i, &x, &y)? != expected {
            return Err("graph mismatch".into());
        }
        report(name, ns, &graph.chains()[i]);
    }
    use amd_codegen::compose::{Layout, Matrices, Package, PackageCache, Reduction, Route};
    use kir::builder::{MatrixInput, MatrixPlan, SubgroupSum, SubgroupWidth};
    let m: kir::ir::Module = include_str!("../../../examples/kir/saxpy.kir").parse()?;
    let (baseline, baseline_ns) =
        measure(|| amd_codegen::general::compile_reusable(&m.kernels[0], target, [256, 1, 1]))?;
    report(
        "saxpy_compile_control",
        baseline_ns,
        std::slice::from_ref(baseline.artifact()),
    );
    let mut cache = PackageCache::new(4);
    let (cached, hit_ns) =
        measure(|| cache.compile(&m.kernels[0], target, [256, 1, 1], Route::Reusable))?;
    report(
        "saxpy_cache_hit",
        hit_ns,
        std::slice::from_ref(cached.control()),
    );
    let (maps, ns) =
        measure(|| Package::compile(&m.kernels[0], target, [256, 1, 1], Route::Reusable))?;
    report("saxpy_reusable", ns, std::slice::from_ref(maps.control()));
    for art in maps.candidates().artifacts() {
        report(
            &format!("saxpy_{}", art.report().schedule),
            ns,
            std::slice::from_ref(art),
        );
    }
    for width in [SubgroupWidth::Logical32, SubgroupWidth::Native] {
        let plan = SubgroupSum::plan(width, 64, 256)?;
        let (p, ns) = measure(|| Reduction::compile(plan, target))?;
        for a in p.variants() {
            report(
                &format!("sum{}_{}", plan.width(), a.report().schedule),
                ns,
                std::slice::from_ref(a),
            );
        }
    }
    for layout in [Layout::K8, Layout::RowMajor] {
        for input in [MatrixInput::F16, MatrixInput::Bf16] {
            let (p, ns) =
                measure(|| Matrices::compile(MatrixPlan { n: 2048, input }, layout, target))?;
            for (i, a) in p.variants().iter().enumerate() {
                report(
                    &format!(
                        "{input:?}_{layout:?}_{i}_{}",
                        a.artifact().report().schedule
                    ),
                    ns,
                    std::slice::from_ref(a.artifact()),
                );
            }
        }
    }
    Ok(())
}
