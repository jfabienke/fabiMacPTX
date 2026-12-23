// SPDX-License-Identifier: MIT OR Apache-2.0
//! Map one 32-lane CUDA tile onto one CDNA wave, retaining all four buffer layouts.
use crate::fp64::{bump, invalid, shift, vm};
use crate::lower::finalize_artifact;
use crate::matrix::{lgkm, mask, shr};
use crate::{
    AbiArg, AbiLayout, AmdArtifact, CodegenError, SimError, SimMemory, SimReport, execute_decoded,
    verify_hsaco_against_contract,
};
use amd_isa::{
    AmdInst as I, AmdTarget, Mfma, SgprPair as S, SgprQuad, VecSrc, Vgpr as V, decode_program,
};
use kir::builder::{TensorLayout, TensorPlan};
use kir::ir::Matrix;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct TensorProgram {
    artifact: AmdArtifact,
    plan: TensorPlan,
}
impl TensorProgram {
    pub fn plan(&self) -> TensorPlan {
        self.plan
    }
    pub fn artifact(&self) -> &AmdArtifact {
        &self.artifact
    }
    /// Four disjoint device buffers, in A/B/C/D order. One tile per launch.
    pub fn grid(&self, bytes: [usize; 4], alignment: usize) -> Result<u32, CodegenError> {
        if bytes != self.plan.byte_lengths() || !alignment.is_power_of_two() || alignment < 32 {
            return Err(invalid(
                "expected one complete tensor tile with 32-byte alignment",
            ));
        }
        Ok(1)
    }
}

// Sum disjoint fields of the physical lane ID into a byte address.
// v0 = lane, v1 = temporary, v2..5 = byte offsets into A/B/C/D.
pub(crate) fn address(code: &mut Vec<I>, dst: u8, fields: &[(u32, i8)]) {
    for (index, &(bits, amount)) in fields.iter().enumerate() {
        let v = if index == 0 { dst } else { 1 };
        code.push(mask(v, 0, bits));
        if amount > 0 {
            code.push(shift(v, v, amount as u32));
        }
        if amount < 0 {
            code.push(shr(v, v, u32::from(amount.unsigned_abs())));
        }
        if index > 0 {
            code.push(bump(dst, v));
        }
    }
}

pub fn compile_tensor(
    plan: TensorPlan,
    target: AmdTarget,
    block: u32,
) -> Result<TensorProgram, CodegenError> {
    let start = Instant::now();
    if !target.arch().is_cdna() || block != 64 {
        return Err(invalid("tensor tiles require one CDNA wave64"));
    }
    let (input, output) = match plan.input() {
        Matrix::F16 => ("half*", "float*"),
        Matrix::Bf16 => ("bfloat16*", "float*"),
        Matrix::F64 => ("double*", "double*"),
        Matrix::Tf32 => ("float*", "float*"),
        Matrix::U8 => ("uchar*", "uint*"),
    };
    let dense = plan.layout() != TensorLayout::Fragments16x8;
    let abi = AbiLayout {
        args: ["a", "b", "c", "d"]
            .into_iter()
            .enumerate()
            .map(|(i, name)| AbiArg {
                name: name.into(),
                offset: 8 * i as u32,
                size: 8,
                is_global_buffer: true,
                is_const: i < 3,
                type_name: if !dense && i < 2 {
                    "uint*"
                } else if i < 2 {
                    input
                } else {
                    output
                }
                .into(),
            })
            .collect(),
        kernarg_size: 32,
        kernarg_align: 8,
        enable_kernarg_ptr: true,
        enable_workgroup_id_x: false,
        enable_workitem_id_x: true,
    };
    let mut code = vec![
        I::SLoad128 {
            dst: SgprQuad(4),
            base: S(0),
            offset: 0,
        },
        I::SLoad128 {
            dst: SgprQuad(8),
            base: S(0),
            offset: 16,
        },
    ];
    let schedule = match plan.input() {
        Matrix::F64 => {
            double_tile(&mut code, plan);
            "wmma_f64_mfma"
        }
        Matrix::Tf32 => {
            tf32_tile(&mut code, plan);
            "wmma_tf32_mfma"
        }
        Matrix::U8 => {
            byte_tile(&mut code, plan);
            "wmma_u8_dot4"
        }
        Matrix::F16 | Matrix::Bf16 => {
            let kind = if plan.input() == Matrix::F16 {
                Mfma::F16
            } else {
                Mfma::Bf16
            };
            half_tile(&mut code, plan, kind, dense);
            if dense { "wmma_mfma" } else { "mma_mfma" }
        }
    };
    code.extend([vm(), I::SEndpgm]);
    let artifact = finalize_artifact(
        target,
        "kir_main",
        block,
        abi,
        32,
        schedule,
        true,
        &code,
        start.elapsed().as_micros() as u64,
    )?;
    Ok(TensorProgram { artifact, plan })
}

fn half_tile(code: &mut Vec<I>, plan: TensorPlan, kind: Mfma, dense: bool) {
    // Each MFMA input lane owns four consecutive K values. Each output
    // lane owns rows 4*(lane/16)..+3 of column lane%16.
    if dense {
        let shift = (plan.leading_dimension() * 2).trailing_zeros() as i8;
        address(code, 2, &[(15, shift), (48, -1)]);
        address(code, 4, &[(15, 2), (48, 4)]);
        code.push(lgkm());
        for (dst, s) in [(8, 4), (10, 6)] {
            code.push(I::GlobalLoadU32x2 {
                dst: V(dst),
                vaddr: V(2),
                saddr: S(s),
                offset: 0,
            });
        }
    } else {
        // CUDA packs two consecutive K values per 32-bit register. A spans
        // four words per lane and B two. Duplicate B/C in the upper columns.
        address(code, 2, &[(7, 6), (16, 1), (8, -1), (32, -2)]);
        address(code, 3, &[(7, 5), (16, 0), (32, -3)]);
        address(code, 4, &[(16, 4), (6, 3), (32, -2), (1, 2)]);
        code.extend([mask(5, 0, 8), shift(5, 5, 4), bump(5, 4), lgkm()]);
        for (dst, v, s, offset) in [(8, 2, 4, 0), (9, 2, 4, 16), (10, 3, 6, 0), (11, 3, 6, 8)] {
            code.push(I::GlobalLoadU32 {
                dst: V(dst),
                vaddr: V(v),
                saddr: S(s),
                offset,
            });
        }
    }
    for j in 0..4 {
        code.push(I::GlobalLoadU32 {
            dst: V(12 + j),
            vaddr: V(4),
            saddr: S(8),
            offset: 64 * i32::from(j),
        });
    }
    for panel in 0..i32::from(plan.panels()) {
        // Keep C/D resident across the entire K chain. Panel zero was
        // prefetched alongside C, later panels reuse the A/B registers.
        if panel > 0 {
            if dense {
                for (dst, s) in [(8, 4), (10, 6)] {
                    code.push(I::GlobalLoadU32x2 {
                        dst: V(dst),
                        vaddr: V(2),
                        saddr: S(s),
                        offset: plan.panel_step() as i32 * panel,
                    });
                }
            } else {
                for (dst, v, s, offset) in
                    [(8, 2, 4, 0), (9, 2, 4, 16), (10, 3, 6, 0), (11, 3, 6, 8)]
                {
                    code.push(I::GlobalLoadU32 {
                        dst: V(dst),
                        vaddr: V(v),
                        saddr: S(s),
                        offset: offset + panel * if s == 4 { 512 } else { 256 },
                    });
                }
            }
        }
        code.extend([
            vm(),
            I::Matrix {
                kind,
                acc: V(12),
                a: V(8),
                b: V(10),
            },
            I::SNop { count: 15 },
            I::SNop { count: 3 },
        ]);
    }
    if !dense {
        // Columns 0..7 write rows 0/1 of each group. Columns 8..15 write
        // rows 2/3. Every CUDA output has exactly one physical writer.
        code.extend([
            mask(1, 0, 8),
            I::VCmpNeU32 {
                lhs: VecSrc::from_u32(0),
                rhs: V(1),
            },
        ]);
        for j in 0..2 {
            code.push(I::VCndMaskB32 {
                dst: V(6 + j),
                false_src: VecSrc::Vgpr(V(12 + j)),
                true_src: V(14 + j),
            });
        }
    }
    for j in 0..if dense { 4 } else { 2 } {
        code.push(I::GlobalStoreU32 {
            data: V(if dense { 12 + j } else { 6 + j }),
            vaddr: V(if dense { 4 } else { 5 }),
            saddr: S(10),
            offset: 64 * i32::from(j),
        });
    }
}

fn load_word(dst: u8, v: u8, s: u8, offset: i32) -> I {
    I::GlobalLoadU32 {
        dst: V(dst),
        vaddr: V(v),
        saddr: S(s),
        offset,
    }
}
fn store_word(data: u8, v: u8, offset: i32) -> I {
    I::GlobalStoreU32 {
        data: V(data),
        vaddr: V(v),
        saddr: S(10),
        offset,
    }
}
fn accumulate(code: &mut Vec<I>, kind: Mfma) {
    code.extend([
        vm(),
        I::Matrix {
            kind,
            acc: V(if kind == Mfma::F64 { 16 } else { 12 }),
            a: V(8),
            b: V(10),
        },
        I::SNop { count: 15 },
        I::SNop { count: 3 },
    ]);
}

// TF32 WMMA consumes already converted input words. Two 16x16x4
// FP32 operations cover the eight K positions in their original order.
fn tf32_tile(code: &mut Vec<I>, plan: TensorPlan) {
    let shift = (4 * plan.leading_dimension()).trailing_zeros() as i8;
    address(code, 2, &[(15, shift), (48, -2)]);
    address(code, 4, &[(15, 2), (48, 4)]);
    code.push(lgkm());
    for j in 0..4 {
        code.push(load_word(12 + j, 4, 8, i32::from(j) * 64));
    }
    for panel in 0..plan.panels() {
        for sub in [0, 16] {
            let off = plan.panel_step() as i32 * i32::from(panel) + sub;
            code.extend([load_word(8, 2, 4, off), load_word(10, 2, 6, off)]);
            accumulate(code, Mfma::F32);
        }
    }
    for j in 0..4 {
        code.push(store_word(12 + j, 4, i32::from(j) * 64));
    }
}

// Repeat A/B and C into quadrants of a 16x16 MFMA. For columns 8..15
// select rows 4..7, giving one distinct output element per physical lane.
fn double_tile(code: &mut Vec<I>, plan: TensorPlan) {
    let stride = (8 * plan.leading_dimension()).trailing_zeros() as i8;
    address(code, 2, &[(7, stride), (48, -1)]);
    address(code, 4, &[(7, 3), (48, 2)]);
    address(code, 5, &[(7, 3), (48, 2), (8, 5)]);
    code.push(lgkm());
    for j in 0..4 {
        code.push(I::GlobalLoadU32x2 {
            dst: V(16 + 2 * j),
            vaddr: V(4),
            saddr: S(8),
            offset: i32::from(j % 2) * 256,
        });
    }
    for panel in 0..plan.panels() {
        for (dst, s) in [(8, 4), (10, 6)] {
            code.push(I::GlobalLoadU32x2 {
                dst: V(dst),
                vaddr: V(2),
                saddr: S(s),
                offset: i32::from(panel) * plan.panel_step() as i32,
            });
        }
        accumulate(code, Mfma::F64);
    }
    code.extend([
        mask(1, 0, 8),
        I::VCmpNeU32 {
            lhs: VecSrc::from_u32(0),
            rhs: V(1),
        },
    ]);
    for j in 0..2 {
        code.push(I::VCndMaskB32 {
            dst: V(6 + j),
            false_src: VecSrc::Vgpr(V(16 + j)),
            true_src: V(18 + j),
        });
    }
    code.push(I::GlobalStoreU32x2 {
        data: V(6),
        vaddr: V(5),
        saddr: S(10),
        offset: 0,
    });
}

// Each lane owns one column and four rows. Packed unsigned dot products
// keep all eight bits of both inputs and wrap the accumulator modulo 2^32.
fn byte_tile(code: &mut Vec<I>, plan: TensorPlan) {
    let shift = plan.leading_dimension().trailing_zeros() as i8;
    address(code, 2, &[(48, shift - 4)]);
    address(code, 3, &[(15, shift)]);
    address(code, 4, &[(15, 2), (48, 2)]);
    code.push(lgkm());
    for j in 0..4 {
        code.push(load_word(12 + j, 4, 8, i32::from(j) * 256));
    }
    for panel in 0..plan.panels() {
        for off in [0, 4, 8, 12] {
            let off = off + plan.panel_step() as i32 * i32::from(panel);
            code.push(load_word(6, 3, 6, off));
            for j in 0..4 {
                code.push(load_word(
                    8 + j,
                    2,
                    4,
                    off + i32::from(j) * 4 * plan.leading_dimension() as i32,
                ));
            }
            code.push(vm());
            for j in 0..4 {
                code.push(I::VDot4U8 {
                    dst: V(12 + j),
                    a: V(8 + j),
                    b: V(6),
                    c: V(12 + j),
                });
            }
        }
    }
    for j in 0..4 {
        code.push(store_word(12 + j, 4, i32::from(j) * 256));
    }
}

/// Run the verified machine bytes using the original CUDA buffers.
pub fn simulate_tensor(
    program: &TensorProgram,
    a: &[u8],
    b: &[u8],
    c: &[u8],
) -> Result<(Vec<u8>, SimReport), SimError> {
    let d_len = program.plan.byte_lengths()[3];
    let grid = program
        .grid([a.len(), b.len(), c.len(), d_len], 32)
        .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
    let art = program.artifact();
    let info = verify_hsaco_against_contract(art.hsaco_bytes(), art.target(), art.contract())
        .map_err(|e| SimError::HsacoVerify(e.to_string()))?;
    let code = &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes];
    let insts =
        decode_program(art.target().arch(), code).map_err(|e| SimError::Decode(e.to_string()))?;
    let mut mem = SimMemory::new();
    let ptrs = [
        mem.alloc("a", a, false),
        mem.alloc("b", b, false),
        mem.alloc("c", c, false),
        mem.alloc("d", &vec![0x5a; d_len], true),
    ];
    let args = mem.alloc("kernarg", &ptrs.map(u64::to_le_bytes).concat(), false);
    let report = execute_decoded(
        art.target(),
        &info.descriptor,
        &insts,
        grid,
        64,
        args,
        &mut mem,
    )?;
    let d = mem
        .payload_at(ptrs[3])
        .ok_or_else(|| SimError::InvalidLaunch("missing tensor output".into()))?;
    Ok((d.to_vec(), report))
}
