// SPDX-License-Identifier: MIT OR Apache-2.0
//! Export the exact structured C3–C5 shortlists for a paired MI350X run.
use amd_codegen::{
    AmdArtifact,
    compose::{Graph, Layout, Matrices, Reduction},
};
use amd_isa::AmdTarget;
use kir::builder::{KernelBuilder, MatrixInput, MatrixPlan, SubgroupSum, SubgroupWidth};
use std::path::{Path, PathBuf};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn save(dir: &Path, name: String, a: &AmdArtifact, grid: u32, launches: usize) -> Result<()> {
    let r = a.report();
    if r.spill_count != 0 || grid == 0 || grid > a.contract().max_grid_x {
        return Err(format!("invalid resource contract for {name}").into());
    }
    std::fs::write(dir.join(format!("{name}.hsaco")), a.hsaco_bytes())?;
    println!(
        "{name},{grid},{},{launches},{},{},{},{},{}",
        a.contract().block_x,
        r.code_bytes,
        r.inst_count,
        r.vgpr_count,
        r.wait_count,
        r.lds_bytes
    );
    Ok(())
}

fn main() -> Result<()> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected output directory")?,
    );
    std::fs::create_dir_all(&dir)?;
    let target = AmdTarget::mi350x();
    println!("name,grid,block,launches,bytes,instructions,vgprs,waits,lds");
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
    for count in [2, 4] {
        let graph = Graph::compile(&vec![&k; count], &vec![false; count - 1], target, 128)?;
        let x = vec![-1.0; 1024];
        let y = vec![5.0; 1024];
        let reference = graph.simulate(0, &x, &y)?;
        for (i, chain) in graph.chains().iter().enumerate() {
            let first = chain.first().ok_or("empty graph")?;
            if chain.iter().any(|a| a.hsaco_bytes() != first.hsaco_bytes())
                || graph.simulate(i, &x, &y)? != reference
            {
                return Err("unmatched repeated graph stage".into());
            }
            for n in [65536, 16777216] {
                let mode = ["separate", "wide", "packed"][i];
                save(
                    &dir,
                    format!("graph{count}_{n}_{mode}"),
                    first,
                    first.contract().grid_for_f32(n, 16)?,
                    chain.len(),
                )?;
            }
        }
    }
    for width in [SubgroupWidth::Logical32, SubgroupWidth::Native] {
        let plan = SubgroupSum::plan(width, 64, 256)?;
        let sum = Reduction::compile(plan, target)?;
        for a in sum.variants() {
            for n in [65536, 16777216] {
                save(
                    &dir,
                    format!("sum{}_{n}_{}", plan.width(), a.report().schedule),
                    a,
                    a.contract().grid_for_u32(n, 16)?,
                    1,
                )?;
            }
        }
    }
    for n in [512, 1024, 2048] {
        for (input, kind) in [(MatrixInput::F16, "f16"), (MatrixInput::Bf16, "bf16")] {
            for (layout, label) in [(Layout::K8, "k8"), (Layout::RowMajor, "row")] {
                let group = Matrices::compile(MatrixPlan { n, input }, layout, target)?;
                let bytes = 4 * (n as usize).pow(2);
                for (i, p) in group.variants().iter().enumerate() {
                    let variant = ["base", "pipe2", "pipe4"][i];
                    save(
                        &dir,
                        format!("gemm_{n}_{label}_{variant}_{kind}"),
                        p.artifact(),
                        p.grid(bytes, bytes)?,
                        1,
                    )?;
                }
            }
        }
    }
    Ok(())
}
