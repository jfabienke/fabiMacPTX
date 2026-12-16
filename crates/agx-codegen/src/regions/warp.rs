// SPDX-License-Identifier: MIT OR Apache-2.0
//! CUDA's segmented lane addressing mapped to G13 SIMD-group operations.
use super::{Emitter, I, Reg, Result, W, Words, ZERO, unsupported};
use crate::isa::WarpOp;
use kir::ir::{Alu, Inst, Op, Shuffle, Special, Vote};

impl Emitter {
    // Only the data operand needs a register when participation and
    // segment bounds are proven and the lane is in the instruction.
    pub(super) fn immediate_exchange(&self, inst: &Inst) -> Option<WarpOp> {
        let Op::Shuffle(mode) = inst.op else {
            return None;
        };
        if !cfg!(feature = "o3-immediates")
            || !self.o3
            || !self.full_warp
            || self.literals.get(&inst.args[2]) != Some(&31)
            || self.literals.get(&inst.args[3]) != Some(&u64::from(u32::MAX))
        {
            return None;
        }
        let &lane @ 0..=31 = self.literals.get(&inst.args[1])? else {
            return None;
        };
        match mode {
            Shuffle::Idx => Some(WarpOp::Broadcast(lane as u8)),
            Shuffle::Bfly => Some(WarpOp::Xor(lane as u8)),
            _ => None,
        }
    }

    pub(super) fn exchange(&mut self, op: WarpOp, src: Reg) -> Result<Reg> {
        let dst = self.temp()?;
        self.emit(I::Warp { op, dst, src });
        Ok(dst)
    }

    pub(super) fn active_mask(&mut self) -> Result<Reg> {
        let one = self.imm(1)?;
        self.exchange(WarpOp::Ballot, one)
    }

    pub(super) fn vote(&mut self, kind: Vote, pred: Reg, mask: Reg) -> Result<Reg> {
        let bits = self.exchange(WarpOp::Ballot, pred)?;
        let voted = self.word(W::And, bits, mask)?;
        if kind == Vote::Ballot {
            return Ok(voted);
        }
        if kind == Vote::Any {
            return self.word(W::Ne, voted, ZERO);
        }
        let active = self.active_mask()?;
        let members = self.word(W::And, mask, active)?;
        let all = self.word(W::Eq, voted, members)?;
        if kind == Vote::All {
            return Ok(all);
        }
        let none = self.word(W::Eq, voted, ZERO)?;
        self.word(W::Or, all, none)
    }

    // G13's register-indexed shuffle combines low index bits within a
    // quad. Use immediate broadcasts for truly lane-varying indices.
    fn gather(&mut self, src: Reg, index: Reg) -> Result<Reg> {
        let result = self.temp()?;
        self.mov(result, src);
        let saved = self.occupied;
        for i in 0..32 {
            let lane = self.imm(i)?;
            let choose = self.word(W::Eq, index, lane)?;
            let v = self.exchange(WarpOp::Broadcast(i as u8), src)?;
            self.emit(I::Word {
                op: W::Select,
                dst: result,
                a: choose,
                b: v,
                c: result,
            });
            self.occupied = saved;
        }
        Ok(result)
    }

    pub(super) fn shuffle(
        &mut self,
        mode: Shuffle,
        inst: &Inst,
        args: &[Words],
    ) -> Result<Vec<Words>> {
        let (src, delta, ctrl, mask) = (args[0][0], args[1][0], args[2][0], args[3][0]);
        if cfg!(feature = "o3-tile")
            && self.o3
            && self.full_warp
            && mode == Shuffle::Idx
            && self.literals.get(&inst.args[2]) == Some(&31)
            && self.literals.get(&inst.args[3]) == Some(&u64::from(u32::MAX))
            && let Some(&lane @ 0..=31) = self.literals.get(&inst.args[1])
        {
            return Ok(vec![
                vec![self.exchange(WarpOp::Broadcast(lane as u8), src)?],
                vec![self.imm(1)?],
            ]);
        }
        // XOR of two five-bit values is in range for every lane when
        // clamp=31 and the segment mask is empty. Source participation
        // still depends on the executing lanes, including in partial CTAs.
        if cfg!(feature = "o3-butterfly")
            && self.o3
            && mode == Shuffle::Bfly
            && self.literals.get(&inst.args[2]) == Some(&31)
            && let Some(&offset @ 0..=31) = self.literals.get(&inst.args[1])
        {
            // Place the predicate after the exchange so dead-code elimination
            // can discard it when the kernel only uses the data result.
            if cfg!(feature = "o3-packet")
                && self.full_warp
                && self.literals.get(&inst.args[3]) == Some(&u64::from(u32::MAX))
            {
                return Ok(vec![
                    vec![self.exchange(WarpOp::Xor(offset as u8), src)?],
                    vec![self.imm(1)?],
                ]);
            }
            let valid = self.imm(1)?;
            if self.full_warp && self.literals.get(&inst.args[3]) == Some(&u64::from(u32::MAX)) {
                return Ok(vec![
                    vec![self.exchange(WarpOp::Xor(offset as u8), src)?],
                    vec![valid],
                ]);
            }
            let active = self.exchange(WarpOp::Ballot, valid)?;
            let members = if self.literals.get(&inst.args[3]) == Some(&u64::from(u32::MAX)) {
                active
            } else {
                self.word(W::And, active, mask)?
            };
            let lane = self.special(Special::LaneId)?;
            let target = self.word(W::Xor, lane, delta)?;
            let bit = self.word(W::Shl, valid, target)?;
            let present = self.word(W::And, members, bit)?;
            let remote = self.exchange(WarpOp::Xor(offset as u8), src)?;
            let result = self.select(present, remote, src)?;
            return Ok(vec![vec![result], vec![valid]]);
        }
        let lane = self.special(Special::LaneId)?;
        let low = self.imm(31)?;
        let eight = self.imm(8)?;
        let segment = self.word(W::Shr, ctrl, eight)?;
        let segment = self.word(W::And, segment, low)?;
        let base = self.word(W::And, lane, segment)?;
        let varying = self.word(W::Xor, segment, low)?;
        let limit = self.word(W::And, ctrl, varying)?;
        let limit = self.word(W::Or, base, limit)?;
        let offset = self.word(W::And, delta, low)?;
        let target = match mode {
            Shuffle::Idx => {
                let local = self.word(W::And, offset, varying)?;
                self.word(W::Or, base, local)?
            }
            Shuffle::Down | Shuffle::DownZero => self.add(lane, offset)?,
            Shuffle::Up => self.sub(lane, offset)?,
            Shuffle::Bfly => self.word(W::Xor, lane, offset)?,
        };
        let valid = if mode == Shuffle::Up {
            self.word(W::Sge, target, limit)?
        } else {
            self.word(W::Uge, limit, target)?
        };
        let immediate = self.literals.get(&inst.args[1]).and_then(|v| {
            let n = (v & 31) as u8;
            match mode {
                Shuffle::Bfly => Some(WarpOp::Xor(n)),
                Shuffle::Up => Some(WarpOp::Up(n)),
                Shuffle::Down | Shuffle::DownZero => Some(WarpOp::Down(n)),
                Shuffle::Idx
                    if self
                        .literals
                        .get(&inst.args[2])
                        .is_some_and(|c| c & 0x1f00 == 0) =>
                {
                    Some(WarpOp::Broadcast(n))
                }
                _ => None,
            }
        });
        let value = if let Some(op) = immediate {
            self.exchange(op, src)?
        } else {
            self.gather(src, target)?
        };
        // Keep the segment predicate separate from source participation.
        // Only the explicit KIR zero-fill mode changes the absent-lane result.
        let active = self.active_mask()?;
        let members = self.word(W::And, active, mask)?;
        let one = self.imm(1)?;
        let bit = self.word(W::Shl, one, target)?;
        let present = self.word(W::And, members, bit)?;
        let result = if mode == Shuffle::DownZero {
            let remote = self.select(present, value, ZERO)?;
            self.select(valid, remote, src)?
        } else {
            let use_remote = self.select(valid, present, ZERO)?;
            self.select(use_remote, value, src)?
        };
        Ok(vec![vec![result], vec![valid]])
    }

    pub(super) fn reduce(&mut self, kind: Alu, signed: bool, src: Reg, mask: Reg) -> Result<Reg> {
        // Disjoint subgroups can execute the same PTX instruction with
        // different masks. Sum only the selected source lanes per result.
        let active = self.active_mask()?;
        let members = self.word(W::And, active, mask)?;
        let acc = self.temp()?;
        let initial = match kind {
            Alu::Add | Alu::Or | Alu::Xor => 0,
            Alu::And => u32::MAX,
            Alu::Min if signed => i32::MAX as u32,
            Alu::Max if signed => i32::MIN as u32,
            Alu::Min => u32::MAX,
            Alu::Max => 0,
            _ => return Err(unsupported("unsupported reduction")),
        };
        self.set(acc, initial);
        let saved = self.occupied;
        for n in 0..32 {
            let bit = self.imm(1 << n)?;
            let included = self.word(W::And, members, bit)?;
            let v = self.exchange(WarpOp::Broadcast(n), src)?;
            let next = match kind {
                Alu::Add => self.add(acc, v)?,
                Alu::And => self.word(W::And, acc, v)?,
                Alu::Or => self.word(W::Or, acc, v)?,
                Alu::Xor => self.word(W::Xor, acc, v)?,
                Alu::Min => self.word(if signed { W::MinS } else { W::MinU }, acc, v)?,
                Alu::Max => self.word(if signed { W::MaxS } else { W::MaxU }, acc, v)?,
                _ => unreachable!(),
            };
            self.emit(I::Word {
                op: W::Select,
                dst: acc,
                a: included,
                b: next,
                c: acc,
            });
            self.occupied = saved;
        }
        Ok(acc)
    }
}

impl Emitter {
    /// Compare bit patterns, including the high word of 64-bit keys.
    pub(super) fn match_lanes(&mut self, all: bool, key: &[Reg], mask: Reg) -> Result<Vec<Words>> {
        let active = self.active_mask()?;
        let members = self.word(W::And, mask, active)?;
        let result = self.temp()?;
        self.set(result, 0);
        let saved = self.occupied;
        for i in 0..32 {
            let bit = self.imm(1 << i)?;
            let mut matching = self.word(W::And, bit, members)?;
            for &word in key {
                let other = self.exchange(WarpOp::Broadcast(i), word)?;
                let equal = self.word(W::Eq, other, word)?;
                matching = self.select(equal, matching, ZERO)?;
            }
            self.emit(I::Word {
                op: W::Or,
                dst: result,
                a: result,
                b: matching,
                c: result,
            });
            self.occupied = saved;
        }
        if all {
            let uniform = self.word(W::Eq, result, members)?;
            Ok(vec![
                vec![self.select(uniform, result, ZERO)?],
                vec![uniform],
            ])
        } else {
            Ok(vec![vec![result]])
        }
    }
}
