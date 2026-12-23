// SPDX-License-Identifier: MIT OR Apache-2.0
//! Matched pointwise FP32 sweeps for the gfx950 HIP harness.
use amd_codegen::{F32Schedule as S, compile_for_f32_launch, simulate_pointwise_f32};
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
    println!("name,input,output,unit_bytes,block,grid,bytes,insts,vgprs,waits,compile_ns");
    for op in ["add", "mul", "fma", "chain"] {
        let mut b = KernelBuilder::new(op);
        let x = b.input::<f32>("x");
        let y = b.inout::<f32>("y");
        let i = b.global_id_x_i32();
        let a = b.load(x, i);
        let v = b.load(y, i);
        let result = match op {
            "add" => b.add(a, v),
            "mul" => b.mul(a, v),
            "fma" => b.fma(a, v, a),
            _ => {
                let mut r = v;
                for _ in 0..12 {
                    r = b.fma(a, r, a);
                }
                r
            }
        };
        b.store(y, i, result);
        let kernel = b.finish()?;
        for size in [65536usize, 16777216] {
            for (mode, schedule) in [
                ("scalar", S::Scalar),
                ("wide", S::Wide),
                ("packed", S::Packed),
            ] {
                let name = format!("{op}_{size}_{mode}");
                let build = || {
                    compile_for_f32_launch(&kernel, AmdTarget::mi350x(), 128, size, 16, schedule)
                };
                let (art, grid) = build()?;
                let mut times = [0u128; 21];
                for t in &mut times {
                    let start = Instant::now();
                    let (next, _) = build()?;
                    *t = start.elapsed().as_nanos();
                    if next.hsaco_bytes() != art.hsaco_bytes() {
                        return Err("non-deterministic build".into());
                    }
                }
                times.sort_unstable();
                let input = (0..1024)
                    .map(|i| (i % 31) as f32 / 32.0)
                    .collect::<Vec<_>>();
                let init = (0..1024).map(|i| (i % 13) as f32 - 5.0).collect::<Vec<_>>();
                let (got, _) = simulate_pointwise_f32(&art, &input, &init)?;
                for ((x, y), z) in input.into_iter().zip(init).zip(got) {
                    let expect = match op {
                        "add" => x + y,
                        "mul" => x * y,
                        "fma" => x.mul_add(y, x),
                        _ => (0..12).fold(y, |v, _| x.mul_add(v, x)),
                    };
                    if z.to_bits() != expect.to_bits() {
                        return Err(format!("mismatch {name}").into());
                    }
                }
                let r = art.report();
                std::fs::write(dir.join(format!("{name}.hsaco")), art.hsaco_bytes())?;
                println!(
                    "{name},{size},{size},4,128,{grid},{},{},{},{},{}",
                    r.code_bytes, r.inst_count, r.vgpr_count, r.wait_count, times[10]
                );
            }
        }
    }
    Ok(())
}
