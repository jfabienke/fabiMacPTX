// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dynamic subgroup membership in a predicated, single-warp dispatch.
//! VALU instructions run on all lanes, while memory uses the enclosing mask.
use super::{Alu, Cell, Cmp, Data, Kind, Num, Op, Reg, Result, Shuffle, State, Vote};

impl State<'_> {
    pub(super) fn masked_warp(&self, lanes: &[usize]) -> bool {
        self.condition.is_some()
            && self.count == 32
            && self.width == 32
            && lanes.len() == 32
            && self.spec.groups() == 1
            && !self.spec.serial
            && self.spec.log.is_none()
    }

    fn shuffle_word(&mut self, src: Reg, index: Reg) -> Reg {
        self.b.push(Kind::Permute, &[index, src])
    }

    pub(super) fn subgroup(
        &mut self,
        lanes: &[usize],
        op: &Op,
        args: &[Vec<Cell>],
    ) -> Result<Vec<Vec<Cell>>> {
        let active = self.condition.ok_or("missing subgroup mask")?;
        let participants = self.b.push(Kind::Ballot, &[active]);
        let result = |r| vec![vec![Data(r, None); 32]];
        if matches!(op, Op::ActiveMask) {
            return Ok(result(participants));
        }
        let members = self.word(lanes, args.last().ok_or("missing subgroup members")?, false)?;
        let value = self.word(lanes, &args[0], false)?;
        let zero = self.imm(0);
        let one = self.imm(1);
        let own = self.alu(Alu::Shl, one, self.tid);
        let caller = self.alu(Alu::And, own, members);
        let mut bad = self.cmp(Cmp::Eq, caller, zero);
        let present = self.alu(Alu::And, members, participants);
        let missing = self.cmp(Cmp::Ne, present, members);
        bad = self.alu(Alu::Or, bad, missing);
        // Every named peer must supply the same mask, even when two
        // independent partitions execute the same KIR instruction.
        let mut partial = if matches!(op, Op::Redux { kind: Alu::Max, .. }) {
            value
        } else {
            zero
        };
        for lane in 0..32 {
            let at = self.imm(lane);
            let bit = self.imm(1 << lane);
            let included = self.alu(Alu::And, members, bit);
            let named = self.cmp(Cmp::Ne, included, zero);
            let other = self.shuffle_word(members, at);
            let mismatch = self.cmp(Cmp::Ne, other, members);
            let conflict = self.alu(Alu::And, mismatch, named);
            bad = self.alu(Alu::Or, bad, conflict);
            match op {
                Op::Match { all: false } => {
                    let peer = self.shuffle_word(value, at);
                    let eq = self.cmp(Cmp::Eq, peer, value);
                    let word = self.select(eq, included, zero);
                    partial = self.alu(Alu::Or, partial, word);
                }
                Op::Redux { kind, signed, .. } => {
                    let peer = self.shuffle_word(value, at);
                    let v = match kind {
                        Alu::Add => self.alu(Alu::Add, partial, peer),
                        Alu::Max => {
                            let gt = self
                                .b
                                .push(Kind::Compare(Cmp::Gt, *signed), &[peer, partial]);
                            self.select(gt, peer, partial)
                        }
                        _ => return Err("unsupported partition reduction".into()),
                    };
                    partial = self.select(named, v, partial);
                }
                _ => (),
            }
        }
        let failed = self.alu(Alu::And, bad, active);
        self.fault = Some(if let Some(prev) = self.fault {
            self.alu(Alu::Or, prev, failed)
        } else {
            failed
        });
        match op {
            Op::Match { all: false } | Op::Redux { .. } => Ok(result(partial)),
            Op::Vote(Vote::Ballot) => {
                let votes = self.b.push(Kind::Ballot, &[value]);
                Ok(result(self.alu(Alu::And, votes, members)))
            }
            Op::Shuffle(Shuffle::Idx) if args[2].iter().all(|v| *v == Num(31)) => {
                let index = self.word(lanes, &args[1], false)?;
                let low = self.imm(31);
                let idx = self.alu(Alu::And, index, low);
                let peer = self.shuffle_word(value, idx);
                let bit = self.alu(Alu::Shl, one, idx);
                let in_set = self.alu(Alu::And, bit, members);
                let valid = self.cmp(Cmp::Ne, in_set, zero);
                Ok(vec![
                    vec![Data(self.select(valid, peer, value), None); 32],
                    vec![Num(1); 32],
                ])
            }
            _ => Err("unsupported masked subgroup operation".into()),
        }
    }
}
