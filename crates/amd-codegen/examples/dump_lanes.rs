// SPDX-License-Identifier: MIT OR Apache-2.0
//! gfx950 full-wave and logical half-wave wrapping sums.
use amd_codegen::{SumSchedule as S, compile_sum, simulate_two_buffer_u32};
use amd_isa::AmdTarget;
use kir::builder::{SubgroupSum, SubgroupWidth};
use std::{path::PathBuf, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("missing output directory")?,
    );
    std::fs::create_dir_all(&dir)?;
    println!("name,input,output,unit_bytes,block,grid,bytes,insts,vgprs,sgprs,waits,compile_ns");
    for width in [SubgroupWidth::Logical32, SubgroupWidth::Native] {
        let plan = SubgroupSum::plan(width, 64, 256)?;
        for size in [65536usize, 16777216] {
            for s in [S::ReadLane, S::Butterfly, S::Dpp, S::Register] {
                let name = format!("sum{}_{}_{}", plan.width(), size, s.as_str());
                let build = || compile_sum(plan, s, AmdTarget::mi350x());
                let art = build()?;
                let mut times = [0u128; 21];
                for t in &mut times {
                    let start = Instant::now();
                    let next = build()?;
                    *t = start.elapsed().as_nanos();
                    if next.hsaco_bytes() != art.hsaco_bytes() {
                        return Err("non-deterministic build".into());
                    }
                }
                times.sort_unstable();
                let input = (0u32..1024)
                    .map(|i| i.wrapping_mul(123456789) ^ (i * i))
                    .collect::<Vec<_>>();
                let (got, _) = simulate_two_buffer_u32(&art, 4, &input, input.len())?;
                for (src, res) in input
                    .chunks(plan.width() as usize)
                    .zip(got.chunks(plan.width() as usize))
                {
                    let sum = src.iter().copied().fold(0u32, u32::wrapping_add);
                    if res.iter().any(|&v| v != sum) {
                        return Err(format!("mismatch {name}").into());
                    }
                }
                let r = art.report();
                std::fs::write(dir.join(format!("{name}.hsaco")), art.hsaco_bytes())?;
                println!(
                    "{name},{size},{size},4,256,{},{},{},{},{},{},{}",
                    size / 256,
                    r.code_bytes,
                    r.inst_count,
                    r.vgpr_count,
                    r.sgpr_count,
                    r.wait_count,
                    times[10]
                );
            }
        }
    }
    Ok(())
}
