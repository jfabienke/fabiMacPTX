// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lower two-tile reserved LDS elections using static lane identities.
//! The schedule orders arrivals by increasing warp ID. It never needs a
//! reference run, a particular grid, or a particular payload.
use super::{Alu, Cell, Cmp, Inst, Kind, Memory, Num, Op, Result, State, bytes};
use kir::ir::{Atomic, Ordering, RESERVED_SHARED_1, Scope};

#[derive(Default, PartialEq, Eq)]
pub(in crate::general::specialize) enum Phase {
    #[default]
    Idle,
    Clear,
    Published,
    Arrived,
    Read,
    Reduced,
    Released,
    Polled,
    Complete,
}
impl State<'_> {
    pub(super) fn reserved(
        &mut self,
        lanes: &[usize],
        i: &Inst,
        args: &[Vec<Cell>],
        offsets: &[usize],
    ) -> Result<()> {
        let warps = self.width / 32;
        if !matches!(warps, 4 | 8 | 16 | 32)
            || self.width != warps * 32
            || self.condition.is_some()
            || !self.direct
        {
            return Err("unsupported reserved warp topology".into());
        }
        let size = warps / 2;
        let leader = |lane: usize| (lane / 32) % size == size - 1;
        let flag = RESERVED_SHARED_1 + 4 * (size.ilog2() as usize - 1);
        let all_flags = offsets.iter().all(|&x| x == flag);
        let first = lanes.len() == warps && lanes.iter().enumerate().all(|(j, &l)| l == 32 * j);
        let next;
        let mut value = None;
        let mut sync = false;
        match (&self.phase, &i.op) {
            (
                Phase::Idle,
                Op::Atomic {
                    kind: Atomic::And,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order: Ordering::Release,
                        },
                    ..
                },
            ) if first && all_flags && i.results.is_empty() => {
                for (j, &x) in args[1].iter().enumerate() {
                    if x != Num(u64::from(!(1u32 << j))) {
                        return Err("invalid election initialization".into());
                    }
                }
                next = Phase::Clear;
            }
            (
                Phase::Published,
                Op::Atomic {
                    kind: Atomic::Or,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order: Ordering::AcqRel,
                        },
                    ..
                },
            ) if first && all_flags && i.results.len() == 1 => {
                for (j, &x) in args[1].iter().enumerate() {
                    let bit = 1u32 << j;
                    if x != Num(u64::from(bit)) {
                        return Err("invalid arrival bit".into());
                    }
                    self.put(i.results[0].id, lanes[j], Num((bit - 1).into()))?;
                }
                next = Phase::Arrived;
                sync = true;
            }
            (
                Phase::Reduced,
                Op::Atomic {
                    kind: Atomic::And,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order: Ordering::Release,
                        },
                    ..
                },
            ) if all_flags && lanes.len() == 2 && i.results.is_empty() => {
                for (tile, &l) in lanes.iter().enumerate() {
                    let field = ((1u32 << size) - 1) << (tile * size);
                    if l != ((tile + 1) * size - 1) * 32 || args[1][tile] != Num(u64::from(!field))
                    {
                        return Err("invalid election release".into());
                    }
                }
                next = Phase::Released;
                sync = true;
            }
            (
                Phase::Released,
                Op::Load(Memory {
                    scope: Scope::Cta,
                    order: Ordering::Acquire,
                }),
            ) if all_flags
                && lanes.len() == self.width - 64
                && lanes.iter().all(|&l| !leader(l)) =>
            {
                next = Phase::Polled;
                value = Some(Num(0));
            }
            (_, Op::Store(m) | Op::Load(m)) if *m == Memory::default() => {
                let data = args.get(1);
                let ty = i
                    .results
                    .first()
                    .map_or_else(|| self.types[&i.args[1]], |r| r.ty);
                let n = bytes(ty)?;
                if !matches!(n, 4 | 8) {
                    return Err("unsupported subtotal width".into());
                }
                let at = |warp: usize| RESERVED_SHARED_1 + 32 + warp * 8;
                let slots = lanes
                    .iter()
                    .map(|&l| l / 32 / size * size + l % 32)
                    .collect::<Vec<_>>();
                let elected = lanes.len() == warps
                    && lanes.iter().enumerate().all(|(j, &l)| {
                        leader(l) && l % 32 < size && slots[j] == j && offsets[j] == at(j)
                    });
                let ptr = offsets.iter().map(|&n| Num(n as u64)).collect::<Vec<_>>();
                match (&self.phase, data) {
                    (Phase::Clear, Some(values))
                        if lanes.len() == self.width
                            && offsets.iter().enumerate().all(|(l, &n)| n == at(l / 32)) =>
                    {
                        // Require bit-identical warp partials dynamically
                        // before publishing one representative per warp.
                        let mask = self.imm(32);
                        let base = self.alu(Alu::And, self.tid, mask);
                        for word in 0..n / 4 {
                            let x = self.word(lanes, values, word == 1)?;
                            let ref_word = self.b.push(Kind::Permute, &[base, x]);
                            let mismatch = self.cmp(Cmp::Ne, x, ref_word);
                            self.runtime_fault(lanes, mismatch)?;
                        }
                        let reps = |v: &[Cell]| v.iter().step_by(32).copied().collect::<Vec<_>>();
                        let senders = lanes.iter().step_by(32).copied().collect::<Vec<_>>();
                        self.direct_shared(&senders, &reps(&ptr), Some(&reps(values)), ty)?;
                        self.partial_size = n;
                        next = Phase::Published;
                    }
                    (Phase::Arrived, None) if elected && n == self.partial_size => {
                        value = Some(self.direct_shared(lanes, &ptr, None, ty)?);
                        next = Phase::Read;
                    }
                    (Phase::Read, Some(values)) if elected && n == self.partial_size => {
                        self.direct_shared(lanes, &ptr, Some(values), ty)?;
                        next = Phase::Reduced;
                    }
                    (Phase::Polled, None)
                        if lanes == [0, size * 32]
                            && offsets == [at(0), at(size)]
                            && n == self.partial_size =>
                    {
                        value = Some(self.direct_shared(lanes, &ptr, None, ty)?);
                        next = Phase::Complete;
                    }
                    _ => return Err("unexpected reserved subtotal access".into()),
                }
            }
            _ => return Err("unproven warp rendezvous".into()),
        }
        if sync {
            self.b.push(Kind::SharedSync, &[]);
            self.access
                .retain(|&(s, _, off), _| s != 0 || off < RESERVED_SHARED_1);
            self.warp_access
                .retain(|&(_, _, off), _| off < RESERVED_SHARED_1);
        }
        if let Some(v) = value {
            for &l in lanes {
                self.put(i.results[0].id, l, v)?;
            }
        }
        self.phase = next;
        Ok(())
    }
}
