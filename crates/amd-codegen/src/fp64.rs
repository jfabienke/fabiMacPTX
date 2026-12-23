// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded CDNA double-precision lowering. Workgroup sizes and schedules
//! are physical choices, independent of the logical KIR expansion.
use crate::lower::{emit_global_id, finalize_artifact};
use crate::{
    AbiLayout, AmdArtifact, CodegenError, SimError, SimMemory, SimReport, execute_decoded,
    verify_hsaco_against_contract,
};
use amd_isa::{
    AmdInst as I, AmdTarget, Cdna3WaitCnt, Fp64Op, ScalarSrc, Sgpr, SgprPair, VecSrc, Vgpr as V,
    decode_program, encode_program,
};
use kir::builder::Fp64Plan;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp64Schedule {
    Pointwise,
    Chains {
        unroll: u8,
        interleave: bool,
    },
    /// Square register tile, optionally prefetch the next K slice while computing.
    Matrix {
        tile: u8,
        pipeline: bool,
    },
}

#[derive(Debug, Clone)]
pub struct Fp64Program {
    artifact: AmdArtifact,
    plan: Fp64Plan,
    schedule: Fp64Schedule,
}
impl Fp64Program {
    pub fn artifact(&self) -> &AmdArtifact {
        &self.artifact
    }
    pub fn plan(&self) -> Fp64Plan {
        self.plan
    }
    pub fn schedule(&self) -> Fp64Schedule {
        self.schedule
    }

    /// Input and output lengths count doubles. All buffers must be disjoint
    /// and naturally aligned (16 bytes for vectorized matrix loads and stores).
    pub fn grid(&self, input: usize, output: usize) -> Result<u32, CodegenError> {
        let c = self.artifact.contract();
        let items = match (self.plan, self.schedule) {
            (Fp64Plan::Dgemm { n }, Fp64Schedule::Matrix { tile, .. }) => {
                let area = n as usize * n as usize;
                if input != 2 * area || output != area {
                    return Err(invalid(
                        "DGEMM requires packed A and B plus one output matrix",
                    ));
                }
                area / usize::from(tile).pow(2)
            }
            (Fp64Plan::Heat1d, _) => {
                if output.checked_add(2) != Some(input) {
                    return Err(invalid("heat input needs two halo elements"));
                }
                output
            }
            _ if input == output => output,
            _ => return Err(invalid("FP64 vector buffers must have identical lengths")),
        };
        if items == 0
            || !items.is_multiple_of(c.block_x as usize)
            || items / c.block_x as usize > c.max_grid_x as usize
        {
            return Err(invalid("FP64 launch exceeds grid or has a partial block"));
        }
        Ok((items / c.block_x as usize) as u32)
    }
}

pub(crate) fn invalid(message: &str) -> CodegenError {
    CodegenError::new("requirements", message)
}
pub(crate) fn mov(dst: u8, v: u32) -> I {
    I::VMovB32 {
        dst: V(dst),
        src: VecSrc::from_u32(v),
    }
}
fn constant(code: &mut Vec<I>, dst: u8, v: f64) {
    let bits = v.to_bits();
    code.extend([mov(dst, bits as u32), mov(dst + 1, (bits >> 32) as u32)]);
}
pub(crate) fn shift(dst: u8, src: u8, bits: u32) -> I {
    I::VLshlrevB32 {
        dst: V(dst),
        shift: VecSrc::from_u32(bits),
        src: V(src),
    }
}
pub(crate) fn bump(dst: u8, step: u8) -> I {
    I::VAddU32 {
        dst: V(dst),
        lhs: VecSrc::Vgpr(V(step)),
        rhs: V(dst),
    }
}
pub(crate) fn load(dst: u8, addr: u8, base: u8, offset: i32, wide: bool) -> I {
    if wide {
        I::GlobalLoadU32x4 {
            dst: V(dst),
            vaddr: V(addr),
            saddr: SgprPair(base),
            offset,
        }
    } else {
        I::GlobalLoadU32x2 {
            dst: V(dst),
            vaddr: V(addr),
            saddr: SgprPair(base),
            offset,
        }
    }
}
pub(crate) fn store(data: u8, addr: u8, offset: i32, wide: bool) -> I {
    if wide {
        I::GlobalStoreU32x4 {
            data: V(data),
            vaddr: V(addr),
            saddr: SgprPair(6),
            offset,
        }
    } else {
        I::GlobalStoreU32x2 {
            data: V(data),
            vaddr: V(addr),
            saddr: SgprPair(6),
            offset,
        }
    }
}
pub(crate) fn vm() -> I {
    I::SWaitCnt(Cdna3WaitCnt::vmcnt(0))
}
pub(crate) fn fp(op: Fp64Op, dst: u8, a: u8, b: u8) -> I {
    I::VF64 {
        op,
        dst: V(dst),
        a: V(a),
        b: V(b),
    }
}

pub(crate) fn counted(
    code: &mut Vec<I>,
    target: AmdTarget,
    count: u32,
    body: &[I],
) -> Result<(), CodegenError> {
    if count == 1 {
        code.extend_from_slice(body);
        return Ok(());
    }
    let bytes = encode_program(target.arch(), body)
        .map_err(|e| CodegenError::new("encode", e.to_string()))?;
    let span = i16::try_from(bytes.len() / 4 + 2).map_err(|_| invalid("loop body too large"))?;
    code.push(I::SMovB32 {
        dst: Sgpr(9),
        src: ScalarSrc::from_u32(count - 1),
    });
    code.extend_from_slice(body);
    code.push(I::SAddU32 {
        dst: Sgpr(9),
        lhs: ScalarSrc::Sgpr(Sgpr(9)),
        rhs: ScalarSrc::InlineInt(-1),
    });
    code.push(I::SBranchScc1(-span));
    Ok(())
}

pub fn compile_fp64(
    plan: Fp64Plan,
    target: AmdTarget,
    block: u32,
    schedule: Fp64Schedule,
) -> Result<Fp64Program, CodegenError> {
    let t = Instant::now();
    plan.validate().map_err(|e| invalid(&e.to_string()))?;
    if !target.arch().is_cdna() || !(64..=1024).contains(&block) || !block.is_multiple_of(64) {
        return Err(invalid("requires complete CDNA waves"));
    }
    let mut code = Vec::new();
    emit_global_id(block, &mut code);
    code.push(I::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)));
    let name = match (plan, schedule) {
        (Fp64Plan::FmaChains { chains, steps }, Fp64Schedule::Chains { unroll, interleave }) => {
            if !matches!(unroll, 1 | 2 | 4 | 8 | 16) || !steps.is_multiple_of(u32::from(unroll)) {
                return Err(invalid("unroll must divide the iteration count"));
            }
            code.extend([shift(2, 1, 3), load(4, 2, 4, 0, false)]);
            constant(&mut code, 6, 0.0);
            for j in 0..chains {
                constant(&mut code, 8 + j * 2, f64::from(j + 1));
            }
            code.push(vm());
            let mut body = Vec::new();
            for index in 0..u16::from(chains) * u16::from(unroll) {
                let j = if interleave {
                    index % u16::from(chains)
                } else {
                    index / u16::from(unroll)
                };
                let acc = 8 + j as u8 * 2;
                body.push(fp(Fp64Op::Fma(V(4)), acc, acc, 4));
            }
            counted(&mut code, target, steps / u32::from(unroll), &body)?;
            for j in 0..chains {
                code.push(fp(Fp64Op::Add, 6, 6, 8 + 2 * j));
            }
            code.push(store(6, 2, 0, false));
            if interleave {
                "fp64_interleaved"
            } else {
                "fp64_serial"
            }
        }
        (Fp64Plan::Dgemm { n }, Fp64Schedule::Matrix { tile, pipeline }) => {
            if !matches!(tile, 1 | 2 | 4 | 8) || !(n / u32::from(tile)).pow(2).is_multiple_of(block)
            {
                return Err(invalid("invalid matrix tile or partial block"));
            }
            matrix(&mut code, target, n, tile, pipeline)?;
            if pipeline {
                "dgemm_pipeline"
            } else {
                "dgemm_tile"
            }
        }
        (Fp64Plan::Heat1d, Fp64Schedule::Pointwise) => {
            code.extend([
                shift(2, 1, 3),
                load(4, 2, 4, 0, false),
                load(6, 2, 4, 8, false),
                load(8, 2, 4, 16, false),
            ]);
            constant(&mut code, 10, 0.25);
            code.extend([
                vm(),
                fp(Fp64Op::Add, 4, 4, 8),
                fp(Fp64Op::Add, 6, 6, 6),
                fp(Fp64Op::Add, 4, 4, 6),
                fp(Fp64Op::Mul, 4, 4, 10),
                store(4, 2, 0, false),
            ]);
            "fp64_heat1d"
        }
        (Fp64Plan::Add | Fp64Plan::Multiply | Fp64Plan::Daxpy { .. }, Fp64Schedule::Pointwise) => {
            code.extend([
                shift(2, 1, 3),
                load(4, 2, 4, 0, false),
                load(6, 2, 6, 0, false),
            ]);
            let op = if let Fp64Plan::Daxpy { alpha } = plan {
                constant(&mut code, 8, alpha);
                fp(Fp64Op::Fma(V(6)), 6, 8, 4)
            } else {
                fp(
                    if plan == Fp64Plan::Add {
                        Fp64Op::Add
                    } else {
                        Fp64Op::Mul
                    },
                    6,
                    4,
                    6,
                )
            };
            code.extend([vm(), op, store(6, 2, 0, false)]);
            "fp64_pointwise"
        }
        _ => return Err(invalid("schedule does not match FP64 plan")),
    };
    code.extend([vm(), I::SEndpgm]);
    let artifact = finalize_artifact(
        target,
        "kir_main",
        block,
        AbiLayout::two_f64_buffers(),
        64,
        name,
        true,
        &code,
        t.elapsed().as_micros() as u64,
    )?;
    Ok(Fp64Program {
        artifact,
        plan,
        schedule,
    })
}

fn matrix(
    code: &mut Vec<I>,
    target: AmdTarget,
    n: u32,
    tile: u8,
    pipeline: bool,
) -> Result<(), CodegenError> {
    // v2 and v3 are byte offsets within one row/column. A and B share
    // the same base SGPR pair. v5 indexes C and v6 advances by one row.
    let tiles = n / u32::from(tile);
    let scale = tile.trailing_zeros() + 3;
    code.extend([
        I::VAndB32 {
            dst: V(2),
            lhs: VecSrc::from_u32(tiles - 1),
            rhs: V(1),
        },
        shift(2, 2, scale),
        I::VLshrrevB32 {
            dst: V(3),
            shift: VecSrc::from_u32(tiles.trailing_zeros()),
            src: V(1),
        },
        shift(3, 3, scale),
        I::VAddU32 {
            dst: V(4),
            lhs: VecSrc::from_u32(n * n * 8),
            rhs: V(2),
        },
        shift(5, 3, n.trailing_zeros()),
        bump(5, 2),
        mov(6, n * 8),
    ]);
    let acc = 8;
    let bank = acc + 2 * tile * tile;
    for r in acc..bank {
        code.push(mov(r, 0));
    }
    let wide = tile > 1;
    let stride = if wide { 2 } else { 1 };
    let fetch = |body: &mut Vec<I>, base: u8| {
        for j in (0..tile).step_by(stride) {
            let offset = 8 * i32::from(j);
            body.push(load(base + 2 * j, 3, 4, offset, wide));
            body.push(load(base + 2 * (tile + j), 4, 4, offset, wide));
        }
        body.extend([bump(3, 6), bump(4, 6)]);
    };
    let mut body = Vec::new();
    let banks = [bank, bank + 4 * tile];
    // Four K slices per trip. Finish the last slice before the back edge,
    // avoiding a speculative load beyond the final matrix.
    if pipeline {
        fetch(&mut body, bank);
    }
    for k in 0..4 {
        let base = if pipeline { banks[k % 2] } else { bank };
        if !pipeline {
            fetch(&mut body, base);
        }
        body.push(vm());
        if pipeline && k < 3 {
            fetch(&mut body, banks[(k + 1) % 2]);
        }
        for row in 0..tile {
            for col in 0..tile {
                let dst = acc + 2 * (row * tile + col);
                body.push(fp(
                    Fp64Op::Fma(V(dst)),
                    dst,
                    base + 2 * row,
                    base + 2 * (tile + col),
                ));
            }
        }
    }
    counted(code, target, n / 4, &body)?;
    for row in 0..tile {
        for col in (0..tile).step_by(stride) {
            code.push(store(
                acc + 2 * (row * tile + col),
                5,
                8 * i32::from(col),
                wide,
            ));
        }
        if row + 1 < tile {
            code.push(bump(5, 6));
        }
    }
    Ok(())
}

/// Execute the independently decoded object with guarded double buffers.
pub fn simulate_fp64(
    program: &Fp64Program,
    x: &[f64],
    y: &[f64],
) -> Result<(Vec<f64>, SimReport), SimError> {
    let grid = program
        .grid(x.len(), y.len())
        .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
    let art = &program.artifact;
    let info = verify_hsaco_against_contract(art.hsaco_bytes(), art.target(), art.contract())
        .map_err(|e| SimError::HsacoVerify(e.to_string()))?;
    let code = &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes];
    let insts =
        decode_program(art.target().arch(), code).map_err(|e| SimError::Decode(e.to_string()))?;
    let mut mem = SimMemory::new();
    let bytes = |a: &[f64]| a.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
    let a = mem.alloc("x", &bytes(x), false);
    let b = mem.alloc("y", &bytes(y), true);
    let args = mem.alloc(
        "kernarg",
        &[a.to_le_bytes(), b.to_le_bytes()].concat(),
        false,
    );
    let report = execute_decoded(
        art.target(),
        &info.descriptor,
        &insts,
        grid,
        art.contract().block_x,
        args,
        &mut mem,
    )?;
    let data = mem
        .payload_at(b)
        .ok_or_else(|| SimError::InvalidLaunch("missing y".into()))?;
    Ok((
        data.as_chunks::<8>()
            .0
            .iter()
            .map(|v| f64::from_le_bytes(*v))
            .collect(),
        report,
    ))
}
