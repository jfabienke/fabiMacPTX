// SPDX-License-Identifier: MIT OR Apache-2.0
//! Generate the fixed MI350X P2 benchmark matrix, checking the decoded artifacts first.
use amd_codegen::{Fp64Schedule as S, compile_fp64, simulate_fp64};
use amd_isa::AmdTarget;
use kir::builder::Fp64Plan as P;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("expected output directory")?,
    );
    std::fs::create_dir_all(&dir)?;
    let target = AmdTarget::mi350x();
    let emit = |name: String, plan: P, s: S, n: usize| -> Result<(), Box<dyn std::error::Error>> {
        let p = compile_fp64(plan, target, 128, s)?;
        let x = match plan {
            P::Dgemm { .. } => 2 * n,
            P::Heat1d => n + 2,
            _ => n,
        };
        let grid = p.grid(x, n)?;
        let a = p.artifact();
        let r = a.report();
        std::fs::write(dir.join(format!("{name}.hsaco")), a.hsaco_bytes())?;
        println!(
            "{name},{grid},{x},{n},{},{},{},{},{}",
            r.code_bytes,
            r.vgpr_count,
            r.wait_count,
            r.spill_count,
            r.lower_us + r.encode_us + r.verify_us
        );
        Ok(())
    };
    println!("name,grid,input,output,bytes,vgprs,waits,spills,compile_us");
    for (name, plan) in [
        ("add", P::Add),
        ("multiply", P::Multiply),
        ("daxpy", P::Daxpy { alpha: 1.25 }),
        ("heat", P::Heat1d),
    ] {
        emit(name.into(), plan, S::Pointwise, 1 << 23)?;
    }
    for (chains, unroll, interleave) in [
        (4, 8, false),
        (4, 8, true),
        (8, 8, true),
        (16, 1, true),
        (16, 4, true),
        (16, 8, true),
        (16, 16, true),
        (24, 8, true),
        (32, 8, true),
    ] {
        let schedule = S::Chains { unroll, interleave };
        let plan = P::FmaChains {
            chains,
            steps: 1024,
        };
        let p = compile_fp64(plan, target, 128, schedule)?;
        let got = simulate_fp64(&p, &[1.0; 128], &[0.0; 128])?.0;
        let c = f64::from(chains);
        if got != vec![1024. * c + c * (c + 1.) / 2.; 128] {
            return Err("FMA simulation".into());
        }
        emit(
            format!(
                "fma_{chains}_{unroll}_{}",
                if interleave { "ilp" } else { "serial" }
            ),
            plan,
            schedule,
            1 << 20,
        )?;
    }
    for n in [512u32, 1024, 2048] {
        for (tile, pipeline) in [
            (1, false),
            (2, false),
            (4, false),
            (4, true),
            (8, false),
            (8, true),
        ] {
            let s = S::Matrix { tile, pipeline };
            emit(
                format!(
                    "gemm_{n}_{tile}_{}",
                    if pipeline { "pipe" } else { "plain" }
                ),
                P::Dgemm { n },
                s,
                (n * n) as usize,
            )?;
        }
    }
    Ok(())
}
