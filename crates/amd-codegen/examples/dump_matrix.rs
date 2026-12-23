// SPDX-License-Identifier: MIT OR Apache-2.0
//! MI350X wave and shared-memory sweep, or --p4 / --p5 / --p6 / --p7 / --p11 for packed matrix and LDS comparisons.
use amd_codegen::{AmdArtifact, Fp64Schedule, MatrixSchedule as S, compile_fp64, compile_matrix};
use amd_codegen::{MatrixProgram, PanelTransfer as P, SimMemory, execute_decoded};
use amd_isa::{AmdTarget, decode_program};
use kir::builder::{Fp64Plan, MatrixInput as T, MatrixPlan};
use std::path::PathBuf;

// Run every wave of the first workgroup using the actual size-specific object.
// A permutes rows of B across the whole K dimension, including the final panel.
fn check_first_group(p: &MatrixProgram) -> Result<(), Box<dyn std::error::Error>> {
    let edge = match p.schedule() {
        S::PanelK32 { tiles, .. } | S::Wave { tiles, .. } | S::WaveK32 { tiles, .. } => {
            usize::from(tiles) * 16
        }
        _ => return Err("unexpected matrix schedule".into()),
    };
    let n = p.plan().n as usize;
    let one = match p.plan().input {
        T::F16 => 0x3c00u16,
        T::Bf16 => 0x3f80u16,
        _ => return Err("unexpected matrix precision".into()),
    };
    let mut a = vec![0u16; n * n];
    let mut b = vec![0u16; n * n];
    let mut expected = vec![0x5a; 4 * n * n];
    let rows = if matches!(p.schedule(), S::PanelK32 { .. }) {
        2 * edge
    } else {
        edge
    };
    let cols = edge * edge * (p.artifact().contract().block_x as usize / 64) / rows;
    for row in 0..rows {
        let k = (n - 1 + row * 131) % n;
        a[row * n + k] = one;
        for col in 0..cols {
            let negative = (row * 71 + col * 13 + row * col) % 17 < 8;
            b[k * n + col] = if negative { one | 0x8000 } else { one };
            let index = 4 * (row * n + col);
            let value = if negative { -1f32 } else { 1f32 };
            expected[index..index + 4].copy_from_slice(&value.to_le_bytes());
        }
    }
    let input = p
        .pack_inputs(&a, &b)?
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect::<Vec<_>>();
    let art = p.artifact();
    let info = art.hsaco_info();
    let start = info.code_file_offset;
    let code = decode_program(
        art.target().arch(),
        &art.hsaco_bytes()[start..start + info.code_bytes],
    )?;
    let mut mem = SimMemory::new();
    let x = mem.alloc("x", &input, false);
    let y = mem.alloc("y", &vec![0x5a; expected.len()], true);
    let args = mem.alloc(
        "kernarg",
        &[x.to_le_bytes(), y.to_le_bytes()].concat(),
        false,
    );
    execute_decoded(
        art.target(),
        &info.descriptor,
        &code,
        1,
        art.contract().block_x,
        args,
        &mut mem,
    )?;
    if mem.payload_at(y) != Some(expected.as_slice()) {
        return Err(format!("first group mismatch for {:?} {:?}", p.plan(), p.schedule()).into());
    }
    Ok(())
}

// Time the public two-matrix input preparation API on resident row-major
// u16 arrays. Exclude initialization, freeing the result and host-to-device copies.
fn pack_ns(p: &MatrixProgram) -> Result<u64, Box<dyn std::error::Error>> {
    let count = (p.plan().n as usize).pow(2);
    let a = vec![0x3c00u16; count];
    let b = vec![0x3f80u16; count];
    std::hint::black_box(p.pack_inputs(&a, &b)?);
    let mut samples = [0u64; 11];
    for ns in &mut samples {
        let start = std::time::Instant::now();
        let data = std::hint::black_box(p.pack_inputs(&a, &b)?);
        *ns = start.elapsed().as_nanos() as u64;
        drop(data);
    }
    samples.sort_unstable();
    Ok(samples[5])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or("missing output directory")?,
    );
    let p11 = std::env::args().nth(2).as_deref() == Some("--p11");
    let p7 = p11 || std::env::args().nth(2).as_deref() == Some("--p7");
    let p6 = p7 || std::env::args().nth(2).as_deref() == Some("--p6");
    let p5 = std::env::args().nth(2).as_deref() == Some("--p5");
    let packed = match std::env::args().nth(2).as_deref() {
        Some("--p4" | "--p5" | "--p6" | "--p7" | "--p11") => true,
        None => false,
        _ => return Err("unknown matrix sweep".into()),
    };
    std::fs::create_dir_all(&dir)?;
    let target = AmdTarget::mi350x();
    println!(
        "name,n,input,output,grid,block,bytes,vgprs,lds,waits,spills,compile_us{}",
        if p6 { ",pack_ns" } else { "" }
    );
    for n in [512u32, 1024, 2048] {
        let emit = |id: &str,
                    plan: MatrixPlan,
                    a: &AmdArtifact,
                    grid: u32,
                    median_us: Option<(u64, u64)>|
         -> Result<(), Box<dyn std::error::Error>> {
            let (x, y) = plan.byte_lengths()?;
            let name = format!("gemm_{n}_{id}");
            let r = a.report();
            std::fs::write(dir.join(format!("{name}.hsaco")), a.hsaco_bytes())?;
            let (compile, prep) = median_us.unwrap_or((r.lower_us + r.encode_us + r.verify_us, 0));
            let suffix = if p6 {
                format!(",{prep}")
            } else {
                String::new()
            };
            println!(
                "{name},{n},{x},{y},{grid},{},{},{},{},{},{},{}{suffix}",
                a.contract().block_x,
                r.code_bytes,
                r.vgpr_count,
                r.lds_bytes,
                r.wait_count,
                r.spill_count,
                compile
            );
            Ok(())
        };
        if packed {
            for (suffix, input) in [("f16", T::F16), ("bf16", T::Bf16)] {
                let plan = MatrixPlan { n, input };
                let (x, y) = plan.byte_lengths()?;
                let k32 = |tiles, prefetch| S::WaveK32 {
                    tiles,
                    depth: 2,
                    prefetch,
                };
                let controls = [
                    (
                        "k16",
                        S::Wave {
                            tiles: 2,
                            depth: 4,
                            prefetch: true,
                        },
                    ),
                    ("k32", k32(2, true)),
                    ("k32single", k32(2, false)),
                    ("k32tile4", k32(4, true)),
                    ("k32tile4single", k32(4, false)),
                ];
                let panel = |tiles, transfer| S::PanelK32 { tiles, transfer };
                let panels = [
                    ("wave", panel(2, P::Wave)),
                    ("staged", panel(2, P::Registers)),
                    ("direct", panel(2, P::Direct)),
                    ("reuse", panel(2, P::Cooperative)),
                    ("wavetile4", panel(4, P::Wave)),
                    ("reusetile4", panel(4, P::Cooperative)),
                    ("row", panel(2, P::RowMajor)),
                    ("rowtile4", panel(4, P::RowMajor)),
                    ("pipe", panel(2, P::Pipelined { row_major: false })),
                    ("piperow", panel(2, P::Pipelined { row_major: true })),
                    ("pipetile4", panel(4, P::Pipelined { row_major: false })),
                    ("piperowtile4", panel(4, P::Pipelined { row_major: true })),
                    ("piperowgroup", panel(2, P::Grouped)),
                    ("piperowgrouptile4", panel(4, P::Grouped)),
                    ("piperowgroupxor", panel(2, P::GroupedXor)),
                    ("piperowgroupxortile4", panel(4, P::GroupedXor)),
                ];
                let sweep = controls
                    .into_iter()
                    .filter(|(id, _)| !p6 || *id == "k16")
                    .map(|(id, s)| (id, s, 128))
                    .chain(
                        panels
                            .into_iter()
                            .filter(|(id, _)| {
                                if id.contains("group") {
                                    return p11;
                                }
                                (p5 && !id.starts_with("row") && !id.starts_with("pipe"))
                                    || (p7 && id.starts_with("pipe"))
                                    || (p6 && (id.starts_with("reuse") || id.starts_with("row")))
                            })
                            .map(|(id, s)| (id, s, 256)),
                    );
                for (id, schedule, block) in sweep {
                    let p = compile_matrix(plan, target, block, schedule)?;
                    // Exclude the warm-up compile above, disk writes and input packing.
                    let mut times = [0u64; 21];
                    for us in &mut times {
                        let start = std::time::Instant::now();
                        let trial = compile_matrix(plan, target, block, schedule)?;
                        *us = start.elapsed().as_micros() as u64;
                        if trial.artifact().hsaco_bytes() != p.artifact().hsaco_bytes() {
                            return Err("nondeterministic matrix compilation".into());
                        }
                    }
                    times.sort_unstable();
                    check_first_group(&p)?;
                    emit(
                        &format!("{id}_{suffix}"),
                        plan,
                        p.artifact(),
                        p.grid(x, y)?,
                        Some((times[times.len() / 2], if p6 { pack_ns(&p)? } else { 0 })),
                    )?;
                }
            }
            continue;
        }
        let plan = MatrixPlan { n, input: T::F64 };
        let m = (n * n) as usize;
        let old = compile_fp64(
            Fp64Plan::Dgemm { n },
            target,
            128,
            Fp64Schedule::Matrix {
                tile: if n == 2048 { 8 } else { 2 },
                pipeline: n == 2048,
            },
        )?;
        emit("p2", plan, old.artifact(), old.grid(m * 2, m)?, None)?;
        let run = |id: &str, input, block, s| -> Result<(), Box<dyn std::error::Error>> {
            let plan = MatrixPlan { n, input };
            let p = compile_matrix(plan, target, block, s)?;
            let (x, y) = plan.byte_lengths()?;
            emit(id, plan, p.artifact(), p.grid(x, y)?, None)
        };
        let auto = amd_codegen::compile_matrix_auto(plan, target)?;
        let (x, y) = plan.byte_lengths()?;
        emit("auto", plan, auto.artifact(), auto.grid(x, y)?, None)?;
        for (id, panels, overlap_reads) in [
            ("blocked", 1, false),
            ("lds2", 2, false),
            ("lds4", 4, false),
            ("overlap", 1, true),
            ("overlap2", 2, true),
            ("overlap4", 4, true),
        ] {
            run(
                id,
                T::F64,
                256,
                S::SharedBlocked {
                    panels,
                    overlap_reads,
                },
            )?;
        }
        for padded in [false, true] {
            run(
                if padded { "pad" } else { "lds" },
                T::F64,
                128,
                S::Shared { padded },
            )?;
        }
        for (tiles, depth, prefetch, block) in [
            (1, 1, false, 128),
            (2, 1, false, 128),
            (4, 1, false, 128),
            (1, 8, true, 128),
            (2, 8, true, 128),
            (4, 8, true, 128),
            (2, 4, true, 128),
            (4, 4, true, 128),
            (2, 8, true, 64),
            (4, 8, true, 64),
            (4, 8, true, 256),
        ] {
            let id = format!("wave_{tiles}_{depth}_{block}");
            run(
                &id,
                T::F64,
                block,
                S::Wave {
                    tiles,
                    depth,
                    prefetch,
                },
            )?;
        }
        run("shared_mfma", T::F64, 256, S::SharedMfma)?;
        for (tiles, fragments, block) in [
            (1, 4, 128),
            (1, 8, 128),
            (1, 16, 128),
            (2, 2, 128),
            (2, 4, 128),
            (2, 8, 128),
            (2, 4, 64),
            (2, 8, 64),
            (4, 2, 64),
            (4, 2, 128),
            (4, 2, 256),
        ] {
            run(
                &format!("burst_{tiles}_{fragments}_{block}"),
                T::F64,
                block,
                S::Burst { tiles, fragments },
            )?;
        }
        for (id, input) in [("f32", T::F32), ("f16", T::F16), ("bf16", T::Bf16)] {
            run(
                id,
                input,
                128,
                S::Wave {
                    tiles: 2,
                    depth: 4,
                    prefetch: true,
                },
            )?;
        }
    }
    Ok(())
}
