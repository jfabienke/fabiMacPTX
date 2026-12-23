// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unscaled MFMA comparison on a common exactly representable workload.
use amd_codegen::{
    AmdArtifact, LowPrecision as F, MatrixSchedule, SimMemory, compile_low_precision,
    compile_matrix, execute_decoded,
};
use amd_isa::{AmdTarget, decode_program};
use kir::builder::{MatrixInput, MatrixPlan};
use std::{path::PathBuf, time::Instant};

type Error = Box<dyn std::error::Error>;

fn check(art: &AmdArtifact, x: &[u8], n: usize, integer: bool) -> Result<(), Error> {
    let info = art.hsaco_info();
    let start = info.code_file_offset;
    let code = decode_program(
        art.target().arch(),
        &art.hsaco_bytes()[start..start + info.code_bytes],
    )?;
    let mut mem = SimMemory::new();
    let a = mem.alloc("x", x, false);
    let mut expected = vec![0x5a; n * n * 4];
    let b = mem.alloc("y", &expected, true);
    let args = mem.alloc(
        "kernarg",
        &[a.to_le_bytes(), b.to_le_bytes()].concat(),
        false,
    );
    execute_decoded(art.target(), &info.descriptor, &code, 1, 64, args, &mut mem)?;
    for i in 0..16 {
        let k = (i * 131 + n - 1) % n;
        for j in 0..16 {
            let val = if (k * 71 + j * 13 + k * j) % 17 < 8 {
                -1i32
            } else {
                1
            };
            let word = if integer {
                val.to_le_bytes()
            } else {
                (val as f32).to_le_bytes()
            };
            let pos = (i * n + j) * 4;
            expected[pos..pos + 4].copy_from_slice(&word);
        }
    }
    if mem.payload_at(b) != Some(expected.as_slice()) {
        return Err("decoded product mismatch".into());
    }
    Ok(())
}

fn main() -> Result<(), Error> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("missing output directory")?,
    );
    std::fs::create_dir_all(&dir)?;
    let target = AmdTarget::mi350x();
    println!(
        "name,n,input,output,unit_bytes,block,grid,bytes,insts,vgprs,sgprs,waits,compile_ns,pack_ns"
    );
    for (id, fmt, one, neg) in [
        ("f16", None, 0, 0),
        ("i8", Some(F::I8), 1, 255),
        ("f8", Some(F::E4M3), 56, 184),
        ("f6", Some(F::E2M3), 8, 40),
        ("f4", Some(F::E2M1), 2, 10),
    ] {
        for n in [512usize, 1024, 2048] {
            let name = format!("gemm_{n}_{id}");
            let plan = MatrixPlan {
                n: n as u32,
                input: MatrixInput::F16,
            };
            let schedule = MatrixSchedule::WaveK32 {
                tiles: 1,
                depth: 1,
                prefetch: false,
            };
            let build = || -> Result<AmdArtifact, Error> {
                Ok(match fmt {
                    Some(f) => compile_low_precision(n as u32, f, target)?
                        .artifact()
                        .clone(),
                    None => compile_matrix(plan, target, 64, schedule)?
                        .artifact()
                        .clone(),
                })
            };
            let art = build()?;
            let mut times = [0u128; 21];
            for v in &mut times {
                let t = Instant::now();
                let next = build()?;
                *v = t.elapsed().as_nanos();
                if next.hsaco_bytes() != art.hsaco_bytes() {
                    return Err("nondeterministic build".into());
                }
            }
            times.sort_unstable();
            let mut a = vec![0u8; n * n];
            let mut b = vec![0u8; n * n];
            let mut ah = vec![0u16; n * n];
            let mut bh = vec![0u16; n * n];
            for i in 0..n {
                let k = (i * 131 + n - 1) % n;
                a[i * n + k] = one;
                ah[i * n + k] = 0x3c00;
                for j in 0..n {
                    let negative = (i * 71 + j * 13 + i * j) % 17 < 8;
                    b[i * n + j] = if negative { neg } else { one };
                    bh[i * n + j] = if negative { 0xbc00 } else { 0x3c00 };
                }
            }
            let p = fmt
                .map(|f| compile_low_precision(n as u32, f, target))
                .transpose()?;
            let mut prep = [0u128; 6];
            let mut data = Vec::new();
            for v in &mut prep {
                let t = Instant::now();
                let packed = if let Some(ref p) = p {
                    p.pack_inputs(&a, &b)?
                } else {
                    plan.pack_inputs_k8(&ah, &bh)?
                        .into_iter()
                        .flat_map(u16::to_le_bytes)
                        .collect()
                };
                *v = t.elapsed().as_nanos();
                data = packed;
            }
            prep[1..].sort_unstable();
            check(&art, &data, n, fmt == Some(F::I8))?;
            let r = art.report();
            if r.spill_count != 0 {
                return Err("spills".into());
            }
            std::fs::write(dir.join(format!("{name}.hsaco")), art.hsaco_bytes())?;
            std::fs::write(dir.join(format!("{name}.bin")), &data)?;
            println!(
                "{name},{n},{},{},1,64,{},{},{},{},{},{},{},{}",
                data.len(),
                4 * n * n,
                n * n / 256,
                r.code_bytes,
                r.inst_count,
                r.vgpr_count,
                r.sgpr_count,
                r.wait_count,
                times[10],
                prep[3]
            );
        }
    }
    Ok(())
}
