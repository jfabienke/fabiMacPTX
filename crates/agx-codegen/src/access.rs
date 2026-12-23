//! Conservative global-memory bounds for the reviewed three-buffer X/Y/Z ABI.
//! Work on the selected instructions, including all scheduled memory accesses.
//! This does not establish hardware write protection or numerical correctness.

use crate::{
    AgxBinary, AgxInst as I, BaseAddr, MemFormat, Reg, RegSize, SiliconBinary, Src, SysReg,
    UniformReg, WordOp,
};

/// Exclusive maximum byte offsets from the three independently relocated bases.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AccessBounds {
    pub read_x: u64,
    pub read_y: u64,
    pub write_z: u64,
}

impl AccessBounds {
    #[must_use]
    pub fn fits(self, [x, y, z]: [u64; 3]) -> bool {
        self.read_x <= x && self.read_y <= y && self.write_z <= z
    }
}

// A dynamic definition may be compared with itself, even in a loop.
// For linear launch coordinates we can also recognize recomputation
// across fresh special-register reads and distributed multiplies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Source {
    Definition(u32),
    Linear { group: u32, thread: u32, bias: u32 },
}

impl Source {
    fn scaled_sum(self, scale: u32, add: Self) -> Option<Self> {
        let Self::Linear {
            group,
            thread,
            bias,
        } = self
        else {
            return None;
        };
        let Self::Linear {
            group: g,
            thread: t,
            bias: b,
        } = add
        else {
            return None;
        };
        Some(Self::Linear {
            group: group.checked_mul(scale)?.checked_add(g)?,
            thread: thread.checked_mul(scale)?.checked_add(t)?,
            bias: bias.checked_mul(scale)?.checked_add(b)?,
        })
    }

    // Prove that the minuend is scale * source + a nonnegative constant.
    fn excess(self, scale: u32, minuend: Self) -> Option<u32> {
        if scale == 1 && self == minuend {
            return Some(0);
        }
        let Self::Linear {
            group,
            thread,
            bias,
        } = minuend
        else {
            return None;
        };
        let Self::Linear {
            group: g,
            thread: t,
            bias: b,
        } = self.scaled_sum(scale, Self::constant(0))?
        else {
            return None;
        };
        (group == g && thread == t).then_some(())?;
        bias.checked_sub(b)
    }

    const fn constant(bias: u32) -> Self {
        Self::Linear {
            group: 0,
            thread: 0,
            bias,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Unknown,
    // Preserve identity, never the temporary numeric value of a relocated
    // pointer word. Only a bit-preserving Mov can propagate this tag.
    Relocated(u8),
    Literal(u32),
    Bounded {
        max: u32,
        source: Source,
    },
    Low {
        mask: u32,
        source: Source,
        scale: u32,
    },
}

use Value::{Bounded, Literal, Low, Unknown};

impl Value {
    fn max(self) -> Option<u32> {
        match self {
            Unknown | Self::Relocated(_) => None,
            Literal(x) | Bounded { max: x, .. } => Some(x),
            Low { mask, scale, .. } => mask.checked_mul(scale),
        }
    }

    fn source(self) -> Option<Source> {
        match self {
            Literal(x) => Some(Source::constant(x)),
            Bounded { source, .. } => Some(source),
            _ => None,
        }
    }

    fn mad(self, b: Self, c: Self, generation: u32) -> Self {
        if let (Literal(a), Literal(b), Literal(c)) = (self, b, c) {
            return Literal(a.wrapping_mul(b).wrapping_add(c));
        }
        // GEMM and its multi-row versions compute
        // (scale * id + bias) - scale * (id & mask).
        // Clearing contiguous low bits is monotone. Round the maximum
        // down to the row boundary, then restore scale and bias.
        if let (
            Low {
                mask,
                source,
                scale,
            },
            Literal(u32::MAX),
            Bounded { max, source: dst },
        ) = (self, b, c)
            && mask.checked_add(1).is_some_and(u32::is_power_of_two)
            && let Some(bias) = source.excess(scale, dst)
            && let Some(span) = max.checked_sub(bias)
        {
            return Bounded {
                max: ((span / scale) & !mask) * scale + bias,
                source: Source::Definition(generation),
            };
        }
        let bound = || self.max()?.checked_mul(b.max()?)?.checked_add(c.max()?);
        let Some(max) = bound() else { return Unknown };
        let linear = match (self, b) {
            (a, Literal(scale)) | (Literal(scale), a) => a
                .source()
                .zip(c.source())
                .and_then(|(src, add)| src.scaled_sum(scale, add)),
            _ => None,
        };
        Bounded {
            max,
            source: linear.unwrap_or(Source::Definition(generation)),
        }
    }

    fn word(self, op: WordOp, b: Self, c: Self, generation: u32) -> Self {
        match (self, b, c) {
            (Literal(a), Literal(b), Literal(c)) => Literal(crate::sim::word_result(op, a, b, c)),
            (Literal(mask), Bounded { source, .. }, _)
            | (Bounded { source, .. }, Literal(mask), _)
                if op == WordOp::And =>
            {
                Low {
                    mask,
                    source,
                    scale: 1,
                }
            }
            (
                Low {
                    mask,
                    source,
                    scale,
                },
                Literal(shift),
                _,
            ) if op == WordOp::Shl && shift < 32 => {
                let Some(scale) = scale.checked_mul(1 << shift) else {
                    return Unknown;
                };
                if mask.checked_mul(scale).is_none() {
                    return Unknown;
                }
                Low {
                    mask,
                    source,
                    scale,
                }
            }
            // Unsigned right shifts are monotone. Truncation loses the
            // original affine relationship, so give the result a fresh identity.
            (a, Literal(shift), _) if op == WordOp::Shr && shift < 32 => {
                a.max().map_or(Unknown, |max| Bounded {
                    max: max >> shift,
                    source: Source::Definition(generation),
                })
            }
            (a, Literal(shift), _) if op == WordOp::Shl && shift < 32 => {
                a.mad(Literal(1 << shift), Literal(0), generation)
            }
            _ => Unknown,
        }
    }
}

/// Prove the device access roles and byte bounds of a verified flat program.
/// Device bases must originate at u0, u2 or u4, directly or through copies
/// of both words. These words are unknown as scalars until driver relocation.
/// Returns None for unsupported control flow, ambiguous indices, non-uniform
/// loop counts, mismatched native code, or exhausted analysis budget.
pub fn prove_xyz_access(
    tier1: &AgxBinary,
    silicon: &SiliconBinary,
    uniforms: &[u8],
    groups_x: u32,
    threads_x: u32,
) -> Option<AccessBounds> {
    if silicon.contains_trap
        || silicon.requires_module_arena
        || silicon.scratch_stride != 0
        || silicon.cta_stride != 0
        || groups_x == 0
        || threads_x == 0
    {
        return None;
    }
    let instructions = crate::decode_program(&tier1.code).ok()?;
    if crate::encode_silicon_g13(&instructions).ok()?.0 != silicon.code {
        return None;
    }
    analyze(&instructions, uniforms, groups_x, threads_x)
}

fn analyze(insts: &[I], uniforms: &[u8], groups: u32, threads: u32) -> Option<AccessBounds> {
    let links = crate::flow::links(insts).ok()?;
    let uniform = |u: u8| {
        let start = usize::from(u) * 4;
        if u < 6 {
            return Value::Relocated(u);
        }
        uniforms
            .get(start..)
            .and_then(|b| b.first_chunk::<4>())
            .map_or(Unknown, |word| Literal(u32::from_le_bytes(*word)))
    };
    let mut regs = [Unknown; 128];
    let mut joins = Vec::new();
    let mut bounds = AccessBounds::default();
    let mut early_exit = false;
    let mut pc = 0;
    for generation in 1..=65536 {
        let read = |reg: Reg| {
            if reg.size == RegSize::Bits32 {
                regs.get(usize::from(reg.index)).copied().unwrap_or(Unknown)
            } else {
                Unknown
            }
        };
        let src = |s| match s {
            Src::Reg(reg) => read(reg),
            Src::Uniform(UniformReg(u)) => uniform(u),
            Src::Imm16(val) => Literal(u32::from(val)),
        };
        let origin = |base| match base {
            BaseAddr::UniformPair(UniformReg(u)) => Some(u),
            BaseAddr::RegPair(r) => {
                let lo = read(Reg::r32(r));
                let hi = read(Reg::r32(r.checked_add(1)?));
                match (lo, hi) {
                    (Value::Relocated(u), Value::Relocated(v)) if v == u + 1 => Some(u),
                    _ => None,
                }
            }
        };
        let extent = |index| {
            let max = read(index).max()?;
            (max <= i32::MAX as u32).then_some((u64::from(max) + 1) * 4)
        };
        let at = pc;
        pc += 1;
        let (dst, value) = match *insts.get(at)? {
            I::Stop if pc == insts.len() && joins.is_empty() && bounds.write_z != 0 => {
                return Some(bounds);
            }
            I::Wait { .. }
            | I::MemoryBarrier { .. }
            | I::ThreadgroupBarrier
            | I::LoopHead
            | I::LocalStore { .. } => continue,
            // A single jump to the final Stop can only remove lanes. Bound
            // the entire fallthrough as if every lane executed every access.
            // flow::links rejects mixing branches with loops or masks.
            I::ICmpGeBranch { rel_bytes, .. } if !early_exit && links.is_empty() => {
                let (last, prefix) = insts.split_last()?;
                let distance: usize = prefix.get(at..)?.iter().map(|i| i.byte_len()).sum();
                if *last != I::Stop || distance != usize::try_from(rel_bytes).ok()? {
                    return None;
                }
                early_exit = true;
                continue;
            }
            I::Mask { test, zero } => {
                match read(test) {
                    Literal(x) if (x == 0) != zero => pc = links[at] + 1,
                    Literal(_) => (),
                    _ if joins.len() < 32 => joins.push((links[at], regs)),
                    _ => return None,
                }
                continue;
            }
            I::EndMask => {
                // A predicated write may leave any subset of lanes unchanged.
                if joins.last().is_some_and(|(end, _)| *end == at) {
                    for (dst, old) in regs.iter_mut().zip(joins.pop()?.1) {
                        if *dst != old {
                            *dst = Unknown;
                        }
                    }
                }
                continue;
            }
            I::Repeat { test } => {
                let Literal(again) = read(test) else {
                    return None;
                };
                if again != 0 {
                    pc = links[at];
                }
                continue;
            }
            I::GetSr { dst, sr } => {
                let (max, group, thread) = match sr {
                    SysReg::ThreadgroupPosX => (groups.checked_sub(1)?, 1, 0),
                    SysReg::ThreadPosInThreadgroupX => (threads.checked_sub(1)?, 0, 1),
                    _ => return None,
                };
                (
                    dst,
                    Bounded {
                        max,
                        source: Source::Linear {
                            group,
                            thread,
                            bias: 0,
                        },
                    },
                )
            }
            I::MovImm32 { dst, imm } => (dst, Literal(imm)),
            I::Mov { dst, src: s } => (dst, src(s)),
            I::IMad { dst, a, b, c } => (dst, read(a).mad(read(b), read(c), generation)),
            I::IAdd { dst, a, b } => (dst, src(a).mad(Literal(1), src(b), generation)),
            I::Word { dst, op, a, b, c } => (dst, read(a).word(op, read(b), read(c), generation)),
            I::FAdd { dst, .. }
            | I::FFma { dst, .. }
            | I::FMul { dst, .. }
            | I::Warp { dst, .. }
            | I::LocalLoad {
                dst,
                format: MemFormat::U32,
                ..
            } => (dst, Unknown),
            I::DeviceLoad {
                dst,
                base,
                index,
                shift: 2,
                format: MemFormat::U32,
                ..
            } => {
                let limit = match origin(base)? {
                    0 => &mut bounds.read_x,
                    2 => &mut bounds.read_y,
                    _ => return None,
                };
                *limit = (*limit).max(extent(index)?);
                (dst, Unknown)
            }
            I::DeviceStore {
                base,
                index,
                shift: 2,
                format: MemFormat::U32,
                ..
            } if origin(base) == Some(4) => {
                bounds.write_z = bounds.write_z.max(extent(index)?);
                continue;
            }
            _ => return None,
        };
        if dst.size != RegSize::Bits32 {
            return None;
        }
        *regs.get_mut(usize::from(dst.index))? = value;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{AccessBounds, Bounded, I, Literal, Source, Unknown, analyze};
    use crate::{BaseAddr, MemFormat, Reg, Src, SysReg, UniformReg, WordOp};

    fn store(base: BaseAddr) -> I {
        I::DeviceStore {
            src: Reg::r32(3),
            base,
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        }
    }

    #[test]
    fn ambiguous_bases_and_unbounded_indices_are_rejected() {
        let dst = Reg::r32(0);
        let tid = I::GetSr {
            dst,
            sr: SysReg::ThreadPosInThreadgroupX,
        };
        let z = store(BaseAddr::UniformPair(UniformReg(4)));
        let check = |code: &[I]| analyze(code, &[0; 32], 1, 256);
        let bounds = check(&[tid, z, I::Stop]).expect("bounded");
        assert_eq!(
            bounds,
            AccessBounds {
                read_x: 0,
                read_y: 0,
                write_z: 1024
            }
        );
        assert!(!bounds.fits([0, 0, 1023]));
        for base in [
            BaseAddr::RegPair(0),
            BaseAddr::UniformPair(UniformReg(0)),
            BaseAddr::UniformPair(UniformReg(2)),
        ] {
            assert!(check(&[tid, store(base), I::Stop]).is_none());
        }
        let source = I::Mov {
            dst,
            src: Src::Uniform(UniformReg(1)),
        };
        assert!(check(&[source, z, I::Stop]).is_none());
        assert!(check(&[I::MovImm32 { dst, imm: u32::MAX }, z, I::Stop]).is_none());
        assert!(
            check(&[
                tid,
                I::Mask {
                    test: dst,
                    zero: false
                },
                source,
                I::EndMask,
                z,
                I::Stop
            ])
            .is_none()
        );
        assert!(check(&[tid, I::LoopHead, z, I::Repeat { test: dst }, I::Stop]).is_none());
        assert!(check(&[tid, I::Trap, z, I::Stop]).is_none());
    }

    #[test]
    fn copied_bases_require_matching_unchanged_halves_and_correct_access_role() {
        let reg = Reg::r32;
        let copy = |dst, src| I::Mov { dst: reg(dst), src };
        let load = |dst, u| copy(dst, Src::Uniform(UniformReg(u)));
        let index = I::GetSr {
            dst: reg(0),
            sr: SysReg::ThreadPosInThreadgroupX,
        };
        let read = I::DeviceLoad {
            dst: reg(6),
            base: BaseAddr::RegPair(2),
            index: reg(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        };
        let write = store(BaseAddr::RegPair(2));
        let check = |ops: &[I]| analyze(ops, &[0; 32], 1, 32);
        for u in [0, 2] {
            let code = [
                index,
                load(4, u),
                load(5, u + 1),
                copy(2, Src::Reg(reg(4))),
                copy(3, Src::Reg(reg(5))),
                read,
                I::Wait { slot: 0 },
                load(2, 4),
                load(3, 5),
                write,
                I::Stop,
            ];
            let b = check(&code).expect("two copies of the input base");
            assert_eq!(
                [b.read_x, b.read_y, b.write_z],
                if u == 0 { [128, 0, 128] } else { [0, 128, 128] }
            );
        }
        // Identical template bytes do not make distinct relocations interchangeable.
        for (lo, hi) in [(0, 1), (2, 3), (4, 1), (5, 4), (3, 4), (4, 4), (6, 7)] {
            assert!(check(&[index, load(2, lo), load(3, hi), write, I::Stop]).is_none());
        }
        for change in [
            I::MovImm32 {
                dst: reg(3),
                imm: 0,
            },
            I::IAdd {
                dst: reg(2),
                a: Src::Reg(reg(2)),
                b: Src::Imm16(0),
            },
            load(0, 0),
            read,
        ] {
            assert!(check(&[index, load(2, 4), load(3, 5), change, write, I::Stop]).is_none());
        }
        assert!(
            check(&[
                index,
                load(2, 4),
                load(3, 5),
                I::Mask {
                    test: reg(0),
                    zero: false
                },
                load(3, 1),
                I::EndMask,
                write,
                I::Stop
            ])
            .is_none()
        );
    }

    #[test]
    fn scaled_row_base_matches_explicit_threads_and_rejects_mismatched_terms() {
        let linear = |group, thread, bias, max| Bounded {
            max,
            source: Source::Linear {
                group,
                thread,
                bias,
            },
        };
        let g = linear(1, 0, 0, 3);
        let t = linear(0, 1, 0, 255);
        let tid = g.mad(Literal(256), t, 1);
        let scale = |v: super::Value| v.word(WordOp::Shl, Literal(2), Unknown, 2);
        let distributed = g.mad(Literal(1024), scale(t), 3);
        for width in [1u32, 32, 64, 128, 256] {
            let col = scale(tid.word(WordOp::And, Literal(width - 1), Unknown, 4));
            for row in 0..4 {
                let base = Literal(row).mad(Literal(width), distributed, 5);
                let actual = col.mad(Literal(u32::MAX), base, 6);
                let expected = (0..1024)
                    .map(|id| 4 * (id - (id & (width - 1))) + row * width)
                    .max();
                assert_eq!(actual.max(), expected);
            }
        }
        let col = scale(tid.word(WordOp::And, Literal(63), Unknown, 7));
        for other in [tid, linear(1024, 3, 0, 3837), linear(1023, 4, 0, 4089)] {
            assert_eq!(col.mad(Literal(u32::MAX), other, 8), Unknown);
        }
        let wrong_bias = scale(linear(256, 1, 1, 1024).word(WordOp::And, Literal(63), Unknown, 9));
        let holes = scale(tid.word(WordOp::And, Literal(62), Unknown, 10));
        for bad in [wrong_bias, holes] {
            assert_eq!(bad.mad(Literal(u32::MAX), distributed, 11), Unknown);
        }
        assert_eq!(
            scale(tid.word(WordOp::And, Literal(u32::MAX), Unknown, 12)),
            Unknown
        );
        assert_eq!(scale(linear(u32::MAX, 0, 0, 0)).max(), Some(0));
        assert_eq!(scale(linear(1, 0, 0, u32::MAX)), Unknown);
    }

    #[test]
    fn early_return_requires_final_stop_and_bounds_all_lanes() {
        let dst = Reg::r32(0);
        let tid = I::GetSr {
            dst,
            sr: SysReg::ThreadPosInThreadgroupX,
        };
        let z = store(BaseAddr::UniformPair(UniformReg(4)));
        let branch = |rel_bytes| I::ICmpGeBranch {
            a: dst,
            b: dst,
            rel_bytes,
        };
        let distance = (branch(0).byte_len() + z.byte_len()) as i32;
        let check = |jump| analyze(&[tid, branch(jump), z, I::Stop], &[0; 32], 1, 256);
        let bounds = check(distance).expect("direct return");
        assert_eq!(bounds.write_z, 1024);
        assert!(!bounds.fits([0, 0, 1023]));
        for bad in [-8, 0, 8, distance - 2, distance + 2] {
            assert!(check(bad).is_none());
        }
        let unknown = I::Mov {
            dst,
            src: Src::Uniform(UniformReg(0)),
        };
        assert!(analyze(&[unknown, branch(distance), z, I::Stop], &[0; 32], 1, 256).is_none());
    }

    #[test]
    fn logical_shift_bounds_do_not_preserve_the_original_definition() {
        let tid = Bounded {
            max: 1023,
            source: Source::Definition(1),
        };
        let row = tid.word(WordOp::Shr, Literal(5), Unknown, 2);
        assert_eq!(row.max(), Some(31));
        let low = tid.word(WordOp::And, Literal(31), Unknown, 3);
        assert_eq!(low.mad(Literal(u32::MAX), row, 4), Unknown);
        for shift in [Unknown, Literal(32), Literal(128)] {
            assert_eq!(tid.word(WordOp::Shr, shift, Unknown, 2), Unknown);
        }
        assert_eq!(Unknown.word(WordOp::Shr, Literal(2), Unknown, 2), Unknown);
    }

    #[test]
    fn masked_subtraction_requires_the_same_definition_and_cannot_wrap() {
        let tid = Bounded {
            max: 4095,
            source: Source::Definition(1),
        };
        let column = tid.word(WordOp::And, Literal(63), Unknown, 2);
        assert_eq!(column.mad(Literal(u32::MAX), tid, 3).max(), Some(4032));
        let other = Bounded {
            max: 4095,
            source: Source::Definition(4),
        };
        assert_eq!(column.mad(Literal(u32::MAX), other, 5), Unknown);
        assert_eq!(tid.mad(Literal(u32::MAX), Literal(0), 6), Unknown);
        assert_eq!(tid.word(WordOp::Shl, Literal(24), Unknown, 7), Unknown);
    }
}
