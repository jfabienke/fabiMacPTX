// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded uniform CFG for large scalar kernels. All blocks are compiled.
//! The selector and simultaneous edge arguments live in private LDS above
//! the local stack. Each native forward branch skips exactly one body.
use super::{Cell, Cmp, Kernel, Kind, Reg, Result, State, Type};
use kir::ir::{Edge, Terminator};

impl State<'_> {
    fn read_slot(&mut self, byte: u32) -> Reg {
        let at = self.imm(byte);
        self.b.push(Kind::SharedWord(false, 4), &[at])
    }
    fn write_slot(&mut self, byte: u32, value: Reg) {
        let at = self.imm(byte);
        self.b.push(Kind::SharedWord(true, 4), &[at, value]);
    }
    fn edge_words(&mut self, k: &Kernel, e: &Edge) -> Result<Vec<Reg>> {
        let mut out = Vec::new();
        for (def, &id) in k.blocks[e.target.0].args.iter().zip(&e.args) {
            let value = self.get(id, 0)?;
            for w in 0..super::bytes(def.ty)?.div_ceil(4) {
                out.push(self.word(&[0], &[value], w != 0)?);
            }
        }
        Ok(out)
    }
    pub(in crate::general::specialize) fn scalar_blocks(&mut self, k: &Kernel) -> Result<()> {
        if self.count != 1
            || self.private_bytes == 0
            || self.spec.shared != 0
            || k.blocks.len() > 1024
        {
            return Err("unsupported scalar graph".into());
        }
        let base = self.private_bytes.next_multiple_of(16) as u32;
        let mut required = base + 4;
        self.b.push(Kind::Repeat(128), &[]);
        for (pc, block) in k.blocks.iter().enumerate() {
            self.values.clear();
            self.fault = None;
            let current = self.read_slot(base);
            let want = self.imm(pc as u32);
            let skip = self.cmp(Cmp::Ne, current, want);
            self.b.push(Kind::SkipIf, &[skip]);
            self.tid = self.imm(0);
            self.global_id = self.b.push(Kind::Scalar(2), &[]);
            let mut slot = base + 4;
            for d in &block.args {
                if !matches!(d.ty, Type::Scalar(_)) {
                    return Err("non-scalar edge".into());
                }
                let lo = self.read_slot(slot);
                slot += 4;
                let hi = if super::bytes(d.ty)? > 4 {
                    let hi = self.read_slot(slot);
                    slot += 4;
                    Some(hi)
                } else {
                    None
                };
                self.put(d.id, 0, Cell::Data(lo, hi))?;
            }
            required = required.max(slot);
            for i in &block.insts {
                if i.op == kir::ir::Op::Trap {
                    self.fault = Some(self.imm(1));
                    continue;
                }
                self.issue(k, &[0], i).map_err(|e| {
                    format!(
                        "{e} pc={pc} {:?} {:?}",
                        i.results.first().map(|d| d.id),
                        i.op
                    )
                })?;
            }
            let (mut next, words) = match &block.term {
                Terminator::Return => (self.imm(u32::MAX), Vec::new()),
                Terminator::Unreachable => (self.imm(u32::MAX - 1), Vec::new()),
                Terminator::Branch(e) => (self.imm(e.target.0 as u32), self.edge_words(k, e)?),
                Terminator::Cond { pred, yes, no } => {
                    let flag = self.word(&[0], &[self.get(*pred, 0)?], false)?;
                    let y = self.imm(yes.target.0 as u32);
                    let n = self.imm(no.target.0 as u32);
                    let mut a = self.edge_words(k, yes)?;
                    let mut b = self.edge_words(k, no)?;
                    let len = a.len().max(b.len());
                    let zero = self.imm(0);
                    a.resize(len, zero);
                    b.resize(len, zero);
                    (
                        self.select(flag, y, n),
                        a.into_iter()
                            .zip(b)
                            .map(|(x, y)| self.select(flag, x, y))
                            .collect(),
                    )
                }
            };
            if let Some(bad) = self.fault {
                let failed = self.imm(u32::MAX - 1);
                next = self.select(bad, failed, next);
            }
            self.write_slot(base, next);
            for (j, w) in words.into_iter().enumerate() {
                self.write_slot(base + 4 + 4 * j as u32, w);
            }
            self.b.push(Kind::EndSkip, &[]);
            if self.b.steps.len() > 500_000 {
                return Err("scalar graph instruction budget".into());
            }
        }
        if required > 65536 {
            return Err("private LDS frame too large".into());
        }
        self.b.zero_lds = required as usize;
        self.b.push(Kind::Latch, &[]);
        let done = self.imm(u32::MAX);
        let current = self.read_slot(base);
        self.fault = Some(self.cmp(Cmp::Ne, current, done));
        self.global_id = self.b.push(Kind::Scalar(2), &[]);
        Ok(())
    }
}
