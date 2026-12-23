// SPDX-License-Identifier: MIT OR Apache-2.0
//! Predicated SSA joins for irregular backedges and KIR virtual clocks.
//! Each issued instruction and terminator costs one tick. Failed convergence
//! or an exhausted visit budget invalidates the entire dispatch.
use super::super::{Cmp, Data, Kind, Special};
use super::{Alu, Cell, Kernel, Op, Reg, Result, State, Terminator};
use std::collections::BTreeMap;

impl State<'_> {
    pub(in crate::general::specialize) fn predicated_graph(
        &mut self,
        k: &Kernel,
        clock: bool,
    ) -> Result<()> {
        if self.spec.log.is_some()
            || k.layout.local > 0
            || clock && (self.count > 32 || self.spec.shared > 0)
        {
            return Err("virtual clock needs one converged warp".into());
        }
        let bound = if clock {
            128
        } else {
            let cost = k.blocks.iter().map(|b| b.insts.len() + 1).sum::<usize>();
            (self.step_limit() / (16 * cost)).clamp(4, 32)
        };
        let lanes = (0..self.count).collect::<Vec<_>>();
        let mut ticks = self.imm(0);
        let zero = self.imm(0);
        let one = self.imm(1);
        let mut exits = zero;
        let mut pending = BTreeMap::from([(0usize, (one, Vec::<Vec<Cell>>::new()))]);
        let mut visits = vec![0; k.blocks.len()];
        while let Some((pc, (active, args))) = pending.pop_first() {
            if self.b.steps.len() > self.step_limit() {
                return Err("predicated graph instruction budget".into());
            }
            visits[pc] += 1;
            if visits[pc] > bound {
                self.condition = None;
                self.runtime_fault(&lanes, active)?;
                continue;
            }
            self.condition = Some(active);
            self.bind(k, &lanes, pc, args)?;
            let block = &k.blocks[pc];
            for i in &block.insts {
                if clock {
                    ticks = self.alu(Alu::Add, ticks, active);
                }
                if matches!(i.op, Op::Special(Special::Clock64 | Special::GlobalTimer)) {
                    for &lane in &lanes {
                        self.put(i.results[0].id, lane, Data(ticks, Some(zero)))?;
                    }
                } else {
                    self.issue(k, &lanes, i)?;
                }
            }
            if clock {
                ticks = self.alu(Alu::Add, ticks, active);
            }
            let edges = match &block.term {
                Terminator::Return => {
                    exits = self.alu(Alu::Or, exits, active);
                    continue;
                }
                Terminator::Branch(e) => vec![(e, active)],
                Terminator::Cond { pred, yes, no } => {
                    let col = lanes
                        .iter()
                        .map(|&l| self.get(*pred, l))
                        .collect::<Result<Vec<_>>>()?;
                    let p = self.word(&lanes, &col, false)?;
                    if clock && self.count > 1 {
                        let votes = self.b.push(Kind::Ballot, &[p]);
                        let all = self.imm(u32::MAX >> (32 - self.count));
                        let any = self.cmp(Cmp::Ne, votes, zero);
                        let missing = self.cmp(Cmp::Ne, votes, all);
                        let mixed = self.alu(Alu::And, any, missing);
                        self.runtime_fault(&lanes, mixed)?;
                    }
                    let y = self.alu(Alu::And, active, p);
                    let n = self.alu(Alu::Xor, active, y);
                    vec![(yes, y), (no, n)]
                }
                _ => return Err("unsupported clock terminator".into()),
            };
            for (edge, mask) in edges {
                let target = edge.target.0;
                let values = self.columns(&lanes, edge)?;
                let incoming: (Reg, _) = if let Some((other, cols)) = pending.remove(&target) {
                    let mix =
                        self.select_columns(&lanes, &k.blocks[target].args, mask, values, cols)?;
                    (self.alu(Alu::Or, mask, other), mix)
                } else {
                    (mask, values)
                };
                pending.insert(target, incoming);
            }
        }
        self.condition = None;
        let unfinished = self.cmp(Cmp::Eq, exits, zero);
        self.runtime_fault(&lanes, unfinished)?;
        if !clock {
            return Ok(());
        }
        let four = self.imm(4);
        let bytes = self.imm((4 * self.count) as u32);
        let offset = self.alu(Alu::Mul, self.tid, four);
        let at = self.alu(Alu::Add, bytes, offset);
        self.b.push(Kind::Store(10, 4), &[at, ticks]);
        Ok(())
    }
}
