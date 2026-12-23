// SPDX-License-Identifier: MIT OR Apache-2.0
//! Four logical invocations per physical lane. Checked host binding supplies
//! the active quad count, never a specialization constant.
use super::analysis::Map;
use crate::{
    AbiArg, AbiLayout, AmdArtifact, SimMemory, execute_decoded,
    lower::{emit_global_id, finalize_artifact},
};
use amd_isa::{
    AmdInst as I, AmdTarget, Cdna3WaitCnt as Wait, PackedF32Op, ScalarSrc, Sgpr, SgprPair as Pair,
    SgprQuad, VecSrc, Vgpr as V,
};
use std::time::Instant;

pub(super) fn emit(
    map: Map,
    block: u32,
    target: AmdTarget,
    packed: bool,
) -> Result<AmdArtifact, String> {
    let now = Instant::now();
    // With no observable CTA/lane identity, only the flattened index
    // matters. Pad to complete wave64s, masking against the original domain.
    let physical = block.div_ceil(256) * 64;
    let code = instructions(physical, map.alpha.is_some(), packed);
    let abi = layout();
    finalize_artifact(
        target,
        "kir_main",
        physical,
        abi,
        64,
        if packed { "map_packed" } else { "map_wide" },
        false,
        &code,
        now.elapsed().as_micros() as u64,
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn layout() -> AbiLayout {
    let mut abi = AbiLayout::two_f32_buffers();
    abi.args[1].is_const = true;
    abi.args[1].name = "rhs".into();
    for (name, offset, size) in [
        ("output", 16, 8),
        ("quads", 24, 4),
        ("alpha_bits", 28, 4),
        ("tail_bytes", 32, 4),
        ("remaining", 36, 4),
    ] {
        abi.args.push(AbiArg {
            name: name.into(),
            offset,
            size,
            is_global_buffer: size == 8,
            is_const: false,
            type_name: if size == 8 { "float*" } else { "uint" }.into(),
        });
    }
    abi.kernarg_size = 40;
    abi
}

pub(crate) fn instructions(physical: u32, saxpy: bool, packed: bool) -> Vec<I> {
    let mut code = vec![I::SLoad128 {
        dst: SgprQuad(12),
        base: Pair(0),
        offset: 16,
    }];
    emit_global_id(physical, &mut code);
    let scalar = |s| VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(s)));
    // Only lanes 0..remaining of the entire grid access the suffix.
    // Every memory operation drains before EXEC is restored. The vector
    // body subsequently narrows EXEC until termination.
    code.extend([
        I::SLoad64 {
            dst: Pair(16),
            base: Pair(0),
            offset: 32,
        },
        I::VLshlrevB32 {
            dst: V(2),
            shift: VecSrc::from_u32(2),
            src: V(1),
        },
        I::SWaitCnt(Wait::lgkmcnt(0)),
        I::VAddU32 {
            dst: V(2),
            lhs: scalar(16),
            rhs: V(2),
        },
        I::VMovB32 {
            dst: V(3),
            src: scalar(17),
        },
    ]);
    let access = |op| {
        [
            I::ExecMove {
                pair: Pair(10),
                restore: false,
            },
            I::VCmpLt {
                lhs: VecSrc::Vgpr(V(1)),
                rhs: V(3),
                signed: false,
                mask: true,
            },
            I::SNop { count: 4 },
            op,
            I::SWaitCnt(Wait::vmcnt(0)),
            I::ExecMove {
                pair: Pair(10),
                restore: true,
            },
        ]
    };
    for r in [4, 8] {
        code.extend(access(I::GlobalLoadU32 {
            dst: V(r),
            vaddr: V(2),
            saddr: Pair(if r == 4 { 4 } else { 6 }),
            offset: 0,
        }));
    }
    if saxpy {
        code.push(I::VMovB32 {
            dst: V(12),
            src: scalar(15),
        });
        code.push(I::VFmaF32 {
            dst: V(4),
            a: V(12),
            b: V(4),
            c: V(8),
        });
    } else {
        code.push(I::VAddF32 {
            dst: V(4),
            lhs: VecSrc::Vgpr(V(4)),
            rhs: V(8),
        });
    }
    code.extend(access(I::GlobalStoreU32 {
        vaddr: V(2),
        data: V(4),
        saddr: Pair(12),
        offset: 0,
    }));
    code.extend([
        I::VLshlrevB32 {
            dst: V(2),
            shift: VecSrc::from_u32(4),
            src: V(1),
        },
        I::SWaitCnt(Wait::lgkmcnt(0)),
        I::VMovB32 {
            dst: V(3),
            src: scalar(14),
        },
        I::VCmpLt {
            lhs: VecSrc::Vgpr(V(1)),
            rhs: V(3),
            signed: false,
            mask: true,
        },
        I::SNop { count: 4 },
        I::GlobalLoadU32x4 {
            dst: V(4),
            vaddr: V(2),
            saddr: Pair(4),
            offset: 0,
        },
        I::GlobalLoadU32x4 {
            dst: V(8),
            vaddr: V(2),
            saddr: Pair(6),
            offset: 0,
        },
    ]);
    if saxpy {
        for j in 0..2 {
            code.push(I::VMovB32 {
                dst: V(12 + j),
                src: scalar(15),
            });
        }
    }
    code.push(I::SWaitCnt(Wait::vmcnt(0)));
    for j in (0..4).step_by(if packed { 2 } else { 1 }) {
        let (x, y) = (V(4 + j), V(8 + j));
        code.push(match (packed, saxpy) {
            (true, false) => I::PackedF32 {
                op: PackedF32Op::Add,
                dst: x,
                a: x,
                b: y,
            },
            (true, true) => I::PackedF32 {
                op: PackedF32Op::Fma(y),
                dst: x,
                a: V(12),
                b: x,
            },
            (false, false) => I::VAddF32 {
                dst: x,
                lhs: VecSrc::Vgpr(x),
                rhs: y,
            },
            (false, true) => I::VFmaF32 {
                dst: x,
                a: V(12),
                b: x,
                c: y,
            },
        });
    }
    code.extend([
        I::GlobalStoreU32x4 {
            vaddr: V(2),
            data: V(4),
            saddr: Pair(12),
            offset: 0,
        },
        I::SWaitCnt(Wait::vmcnt(0)),
        I::SEndpgm,
    ]);
    code
}

pub(super) struct Bound {
    pub offsets: [usize; 3],
    pub bytes: usize,
    alpha: u32,
}

impl Map {
    pub(super) fn bind(
        self,
        grid: [u32; 3],
        block: u32,
        params: &[u8],
        ranges: &[(usize, usize)],
        len: usize,
    ) -> Result<Bound, &'static str> {
        if grid[1..] != [1, 1] || grid[0] == 0 {
            return Err("geometry");
        }
        if grid[0] > (i32::MAX as u32 / 16) / (block.div_ceil(256) * 64) {
            return Err("physical_grid");
        }
        let total = grid[0]
            .checked_mul(block)
            .filter(|n| *n <= i32::MAX as u32 / 4)
            .ok_or("signed_index_range")?;
        let word = |off: usize| {
            params
                .get(off..off + 4)
                .and_then(|b| b.try_into().ok())
                .map(u32::from_le_bytes)
                .ok_or("parameter_size")
        };
        let active = total.min((word(self.bound)? as i32).max(0) as u32);
        if active == 0 {
            return Err("empty_domain");
        }

        let bytes = active as usize * 4;
        let mut offsets = [0; 3];
        for (off, p) in offsets.iter_mut().zip([self.a, self.b, self.out]) {
            let raw = params
                .get(p..p + 8)
                .and_then(|b| b.try_into().ok())
                .map(u64::from_le_bytes)
                .ok_or("parameter_size")?;
            *off = usize::try_from(raw).map_err(|_| "offset")?;
            if *off % 16 != 0 {
                return Err("alignment");
            }
            let end = off.checked_add(bytes).ok_or("span")?;
            if end > len
                || !ranges.iter().any(|&(base, n)| {
                    base <= *off && base.checked_add(n).is_some_and(|e| end <= e && e <= len)
                })
            {
                return Err("span");
            }
        }
        let [a, b, out] = offsets;
        if a.abs_diff(out) < bytes || (self.alpha.is_none() && b.abs_diff(out) < bytes) {
            return Err("alias");
        }
        Ok(Bound {
            offsets,
            bytes,
            alpha: self.alpha.map(word).transpose()?.unwrap_or_default(),
        })
    }
}
impl Bound {
    pub(super) fn simulate(
        &self,
        art: &AmdArtifact,
        grid: u32,
        arena: &mut [u8],
    ) -> Result<(), String> {
        let mut mem = SimMemory::new();
        let [a, b, c] = self.offsets;
        let x = mem.alloc("x", &arena[a..a + self.bytes], false);
        let z = mem.alloc("z", &arena[c..c + self.bytes], true);
        let y = if b == c {
            z
        } else {
            mem.alloc("y", &arena[b..b + self.bytes], false)
        };
        let mut args = Vec::new();
        for p in [x, y, z] {
            args.extend(p.to_le_bytes());
        }
        args.extend(((self.bytes / 16) as u32).to_le_bytes());
        args.extend(self.alpha.to_le_bytes());
        args.extend(((self.bytes & !15) as u32).to_le_bytes());
        args.extend(((self.bytes % 16 / 4) as u32).to_le_bytes());
        let addr = mem.alloc("kernarg", &args, false);
        let info = art.hsaco_info();
        let insts = amd_isa::decode_program(
            art.target().arch(),
            &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
        )
        .map_err(|e| e.to_string())?;
        execute_decoded(
            art.target(),
            &info.descriptor,
            &insts,
            grid,
            art.contract().block_x,
            addr,
            &mut mem,
        )
        .map_err(|e| e.to_string())?;
        mem.verify_all_guards().map_err(|e| e.to_string())?;
        arena[c..c + self.bytes].copy_from_slice(mem.payload_at(z).ok_or("missing output")?);
        Ok(())
    }
}
