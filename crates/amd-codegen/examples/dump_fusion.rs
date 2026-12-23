// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matched multi-launch / single-launch FP32 chains.
use amd_codegen::{
    F32Schedule as S, compile_for_f32_launch, compile_fused_f32_launch, simulate_pointwise_f32,
};
use amd_isa::AmdTarget;
use kir::builder::KernelBuilder;
use std::{path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("missing output directory")?,
    );
    std::fs::create_dir_all(&dir)?;
    let mut b = KernelBuilder::new("affine");
    let x = b.input::<f32>("x");
    let y = b.inout::<f32>("y");
    let i = b.global_id_x_i32();
    let a = b.load(x, i);
    let v = b.load(y, i);
    let m = b.mul(a, v);
    let s = b.add(a, m);
    let r = b.fma(a, s, a);
    b.store(y, i, r);
    let k = b.finish()?;
    let target = AmdTarget::mi350x();
    println!("name,input,output,unit_bytes,block,grid,bytes,insts,vgprs,waits,compile_ns,launches");
    for mode in ["separate", "fused", "reuse"] {
        for count in [2, 4] {
            for size in [65536, 16777216] {
                let name = format!("chain{count}_{size}_{mode}");
                let chain = vec![&k; count];
                let build = || -> Result<_, Box<dyn std::error::Error>> {
                    Ok(match mode {
                        "separate" => compile_for_f32_launch(&k, target, 128, size, 16, S::Packed)?,
                        "fused" => compile_for_f32_launch(
                            &k.then_many(&chain[1..])?,
                            target,
                            128,
                            size,
                            16,
                            S::Packed,
                        )?,
                        _ => compile_fused_f32_launch(&chain, target, 128, size, 16, S::Packed)?,
                    })
                };
                let (art, grid) = build()?;
                let mut times = [0u128; 21];
                for ns in &mut times {
                    let t = Instant::now();
                    let (next, _) = build()?;
                    *ns = t.elapsed().as_nanos();
                    if next.hsaco_bytes() != art.hsaco_bytes() {
                        return Err("non-deterministic fusion".into());
                    }
                }
                times.sort_unstable();
                let x = (0..1024)
                    .map(|i| (i % 31) as f32 / 27.0 - 0.5)
                    .collect::<Vec<_>>();
                let y = (0..1024)
                    .map(|i| (i % 11) as f32 / 7.0 - 1.0)
                    .collect::<Vec<_>>();
                let mut got = y.clone();
                let launches = if mode == "separate" { count } else { 1 };
                for _ in 0..launches {
                    got = simulate_pointwise_f32(&art, &x, &got)?.0;
                }
                for ((a, v), r) in x.into_iter().zip(y).zip(got) {
                    if (0..count).fold(v, |t, _| a.mul_add(a + a * t, a)).to_bits() != r.to_bits() {
                        return Err("fusion mismatch".into());
                    }
                }
                let r = art.report();
                std::fs::write(dir.join(format!("{name}.hsaco")), art.hsaco_bytes())?;
                println!(
                    "{name},{size},{size},4,128,{grid},{},{},{},{},{},{launches}",
                    r.code_bytes, r.inst_count, r.vgpr_count, r.wait_count, times[10]
                );
            }
        }
    }
    Ok(())
}
