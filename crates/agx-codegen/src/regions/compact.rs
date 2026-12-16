// SPDX-License-Identifier: MIT OR Apache-2.0
//! Recycle scratch words within one straight-line KIR expansion. The emitter
//! reserves all inputs and block state. Only the result words can escape.
use super::{I, LIMIT, Reg, Src, Words};
use crate::isa::RegSize;

fn operands(inst: &mut I, mut read: impl FnMut(&mut Reg)) -> Option<&mut Reg> {
    Some(match inst {
        I::MovImm32 { dst, .. } | I::GetSr { dst, .. } => dst,
        I::Mov { dst, src } => {
            if let Src::Reg(r) = src {
                read(r);
            }
            dst
        }
        I::IAdd { dst, a, b } => {
            for s in [a, b] {
                if let Src::Reg(r) = s {
                    read(r);
                }
            }
            dst
        }
        I::IShl { dst, a, .. } | I::FUnary { dst, src: a, .. } | I::Warp { dst, src: a, .. } => {
            read(a);
            dst
        }
        I::FAdd { dst, a, b } | I::FMul { dst, a, b } => {
            read(a);
            read(b);
            dst
        }
        I::Word { dst, a, b, c, .. } | I::IMad { dst, a, b, c } | I::FFma { dst, a, b, c } => {
            read(a);
            read(b);
            read(c);
            dst
        }
        // Never rename through masks, memory, or synchronization.
        _ => return None,
    })
}

pub(super) fn recycle(code: &mut [I], reserved: u128, results: &mut [Words]) -> Option<()> {
    let valid = |r: &Reg| r.size == RegSize::Bits32 && r.index < LIMIT;
    let mut live = 0u128;
    for r in results.iter().flatten() {
        if !valid(r) {
            return None;
        }
        live |= 1 << r.index;
    }
    // Per-definition lifetimes also handle in-place updates and scratch
    // indices reused by the original expansion.
    let mut candidate = code.to_vec();
    let mut through = Vec::with_capacity(code.len());
    for inst in candidate.iter_mut().rev() {
        let mut reads = 0u128;
        let mut scalar = true;
        let dst = operands(inst, |r| {
            if valid(r) {
                reads |= 1 << r.index;
            } else {
                scalar = false;
            }
        })?;
        if !scalar || !valid(dst) || reserved & (1 << dst.index) != 0 {
            return None;
        }
        live &= !(1 << dst.index);
        through.push(live & !reserved);
        live |= reads;
    }
    if live & !reserved != 0 {
        return None;
    }

    let mut map: [u8; 128] = std::array::from_fn(|i| i as u8);
    for (inst, mut carried) in candidate.iter_mut().zip(through.into_iter().rev()) {
        let mut taken = reserved;
        while carried != 0 {
            taken |= 1 << map[carried.trailing_zeros() as usize];
            carried &= carried - 1;
        }
        // Keep the sources distinct from this destination, including for
        // cross-lane operations. Release them at the next instruction.
        let dst = operands(inst, |r| {
            r.index = map[r.index as usize];
            taken |= 1 << r.index;
        })?;
        let index = taken.trailing_ones() as u8;
        if index >= LIMIT {
            return None;
        }
        map[dst.index as usize] = index;
        dst.index = index;
    }
    for r in results.iter_mut().flatten() {
        r.index = map[r.index as usize];
    }
    code.copy_from_slice(&candidate);
    Some(())
}

#[cfg(test)]
mod tests {
    use super::{I, Reg, Src, recycle};

    #[test]
    fn reuses_dead_words_and_preserves_return_aliases_and_in_place_reads() {
        let r = Reg::r32;
        let mut code = [
            I::MovImm32 { dst: r(80), imm: 7 },
            I::IAdd {
                dst: r(80),
                a: Src::Reg(r(80)),
                b: Src::Reg(r(80)),
            },
            I::FAdd {
                dst: r(81),
                a: r(80),
                b: r(2),
            },
            I::Mov {
                dst: r(82),
                src: Src::Reg(r(81)),
            },
        ];
        let mut outputs = [vec![r(81), r(82)], vec![r(81), r(2)]];
        recycle(&mut code, 0b111, &mut outputs).expect("scalar expansion");
        assert_eq!(
            code,
            [
                I::MovImm32 { dst: r(3), imm: 7 },
                I::IAdd {
                    dst: r(4),
                    a: Src::Reg(r(3)),
                    b: Src::Reg(r(3))
                },
                I::FAdd {
                    dst: r(3),
                    a: r(4),
                    b: r(2)
                },
                I::Mov {
                    dst: r(4),
                    src: Src::Reg(r(3))
                },
            ]
        );
        assert_eq!(outputs, [vec![r(3), r(4)], vec![r(3), r(2)]]);
    }

    #[test]
    fn unsupported_expansions_are_unchanged() {
        let r = Reg::r32;
        for inst in [
            I::Mask {
                test: r(1),
                zero: true,
            },
            I::ThreadgroupBarrier,
            I::Wait { slot: 0 },
            I::MovImm32 { dst: r(1), imm: 9 },
            I::Mov {
                dst: r(7),
                src: Src::Reg(r(6)),
            },
            I::Mov {
                dst: r(7),
                src: Src::Reg(Reg::r64(0)),
            },
        ] {
            let original = [I::MovImm32 { dst: r(9), imm: 1 }, inst];
            let mut code = original;
            let mut outputs = [vec![r(9)]];
            assert_eq!(recycle(&mut code, 3, &mut outputs), None);
            assert_eq!(code, original);
            assert_eq!(outputs, [vec![r(9)]]);
        }
    }
}
