// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linearize complex cyclic CFGs. One sweep visits each block at most once.
//! Forward edges merge immediately. Backedges carry simultaneous SSA values
//! and an active mask to the next sweep. Accumulate exits until reconvergence.
use super::{Alu, Cell, Kernel, Kind, Op, Reg, Result, State, Terminator, Type};
use std::collections::{BTreeMap, BTreeSet};

type Path = (Reg, Vec<Vec<Cell>>);
type Paths = BTreeMap<usize, Path>;

fn edges(t: &Terminator) -> impl Iterator<Item = usize> {
    match t {
        Terminator::Cond { yes, no, .. } => [Some(yes.target.0), Some(no.target.0)],
        Terminator::Branch(e) => [Some(e.target.0), None],
        _ => [None, None],
    }
    .into_iter()
    .flatten()
}

pub(in crate::general::specialize) fn use_regions(k: &Kernel) -> bool {
    if super::super::runtime::timed_poll(k) {
        return true;
    }
    if k.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i.op, Op::Matrix(..)))
    {
        return true;
    }
    if k.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i.op, Op::Matrix(..) | Op::AsyncCopy { .. }))
        || k.uses_reserved_shared()
    {
        return false;
    }
    // Prefer structured lowering for short latches, large unrolled
    // basic blocks and collective/atomic protocols with static lane masks.
    let mut back = 0;
    let mut span = 0;
    let mut jumps = 0;
    for (ix, b) in k.blocks.iter().enumerate() {
        for dest in edges(&b.term).filter(|&j| j <= ix) {
            back += 1;
            span = span.max(ix - dest);
            jumps += usize::from(matches!(b.term, Terminator::Branch(_)));
        }
    }
    let count = k.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
    let ops = || k.blocks.iter().flat_map(|b| &b.insts);
    if k.blocks.len() > 450
        || (back >= 6
            && ops().any(|i| matches!(i.op, Op::Shuffle(_)))
            && span >= 5
            && count >= 500
            && jumps == 0)
    {
        return true;
    }
    if jumps > 0
        && ops().any(|i| {
            matches!(
                i.op,
                Op::Atomic {
                    kind: kir::ir::Atomic::Exch,
                    ..
                }
            )
        })
    {
        return true;
    }
    (k.layout.shared == 0 || jumps == 1 && back >= 3)
        && span >= 5
        && jumps <= 1
        && count <= 1024
        && (jumps == 1 || ops().filter(|i| matches!(i.op, Op::Atomic { .. })).count() <= 1)
        && (k.layout.local == 0 || back >= 4 && k.layout.local <= 64)
}

impl State<'_> {
    fn merge_path(
        &mut self,
        k: &Kernel,
        lanes: &[usize],
        pending: &mut Paths,
        dst: usize,
        (mask, args): Path,
    ) -> Result<()> {
        let merged = if let Some((other, prev)) = pending.remove(&dst) {
            let vals = self.select_columns(lanes, &k.blocks[dst].args, mask, args, prev)?;
            (self.alu(Alu::Or, mask, other), vals)
        } else {
            (mask, args)
        };
        pending.insert(dst, merged);
        Ok(())
    }

    fn emit_path(
        &mut self,
        k: &Kernel,
        lanes: &[usize],
        pc: usize,
        (active, args): Path,
        time: &mut Option<Reg>,
    ) -> Result<Vec<(usize, Path)>> {
        self.condition = Some(active);
        self.bind(k, lanes, pc, args)?;
        let block = &k.blocks[pc];
        for i in &block.insts {
            if let Some(t) = time {
                *t = self.alu(Alu::Add, *t, active);
                match i.op {
                    Op::Special(kir::ir::Special::GlobalTimer) => {
                        let zero = self.imm(0);
                        for &lane in lanes {
                            self.put(i.results[0].id, lane, Cell::Data(*t, Some(zero)))?;
                        }
                        continue;
                    }
                    Op::NanoSleep => continue,
                    _ => {}
                }
            }
            self.issue(k, lanes, i).map_err(|e| {
                format!(
                    "{e} pc={pc} {:?} {:?}",
                    i.results.first().map(|d| d.id),
                    i.op
                )
            })?;
            if self.b.steps.len() > self.step_limit() {
                return Err("cyclic graph instruction budget".into());
            }
        }
        if let Some(t) = time {
            *t = self.alu(Alu::Add, *t, active);
        }
        let mut out = Vec::new();
        match &block.term {
            Terminator::Return => {}
            Terminator::Branch(e) => out.push((e.target.0, (active, self.columns(lanes, e)?))),
            Terminator::Cond { pred, yes, no } => {
                let flags = lanes
                    .iter()
                    .map(|&l| self.get(*pred, l))
                    .collect::<Result<Vec<_>>>()?;
                let p = self.word(lanes, &flags, false)?;
                let y = self.alu(Alu::And, active, p);
                let n = self.alu(Alu::Xor, active, y);
                out.push((yes.target.0, (y, self.columns(lanes, yes)?)));
                out.push((no.target.0, (n, self.columns(lanes, no)?)));
            }
            _ => return Err("unsupported cyclic terminator".into()),
        }
        Ok(out)
    }

    // Each lane can take at most one backedge per sweep. Overlay
    // mutually exclusive parameter lists in a single register bank.
    fn stage_edge(
        &mut self,
        lanes: &[usize],
        defs: &[kir::ir::Def],
        p: &Path,
        bank: &mut Vec<Reg>,
        zero: Reg,
    ) -> Result<()> {
        let mut offset = 0;
        for (def, col) in defs.iter().zip(&p.1) {
            let width = super::super::runtime::bytes(def.ty)?.div_ceil(4);
            if width == 1 && self.nullable.contains(&def.id) {
                for word in self.nullable_word(lanes, col)? {
                    if bank.len() == offset {
                        bank.push(zero);
                    }
                    bank[offset] = self.select(p.0, word, bank[offset]);
                    offset += 1;
                }
                continue;
            }
            for j in 0..width {
                let parts = col
                    .iter()
                    .map(|v| v.component(j))
                    .collect::<Result<Vec<_>>>()?;
                let word = self.word(lanes, &parts, false)?;
                if offset == bank.len() {
                    bank.push(zero);
                }
                bank[offset] = self.select(p.0, word, bank[offset]);
                offset += 1;
            }
        }
        Ok(())
    }

    fn capture(
        &mut self,
        k: &Kernel,
        lanes: &[usize],
        pc: usize,
        p: &mut Path,
        regs: &mut Vec<Reg>,
    ) -> Result<()> {
        p.0 = self.b.push(Kind::Copy, &[p.0]);
        regs.push(p.0);
        let n = p.1.len();
        self.snapshots(lanes, &k.blocks[pc].args, &mut p.1, regs, &vec![false; n])?;
        Ok(())
    }

    pub(in crate::general::specialize) fn regions(&mut self, k: &Kernel) -> Result<()> {
        if k.layout.local > 0 && self.private_bytes == 0 {
            return Err("cyclic kernel needs private storage".into());
        }
        // Carry a validity flag only for parameters reachable from
        // undef through SSA edges, including cyclic block arguments.
        let mut successors = std::collections::HashMap::<_, Vec<_>>::new();
        let mut work = Vec::new();
        for b in &k.blocks {
            for i in &b.insts {
                if i.op == Op::Undef {
                    work.extend(i.results.iter().map(|d| d.id));
                }
            }
            let outgoing = match &b.term {
                Terminator::Branch(e) => [Some(e), None],
                Terminator::Cond { yes, no, .. } => [Some(yes), Some(no)],
                _ => [None, None],
            };
            for e in outgoing.into_iter().flatten() {
                for (&id, def) in e.args.iter().zip(&k.blocks[e.target.0].args) {
                    successors.entry(id).or_default().push(def.id);
                }
            }
        }
        while let Some(id) = work.pop() {
            if self.nullable.insert(id)
                && let Some(next) = successors.get(&id)
            {
                work.extend_from_slice(next);
            }
        }
        let lanes = (0..self.count).collect::<Vec<_>>();
        let mut time = super::super::runtime::timed_poll(k).then(|| self.imm(0));
        let mut ranges = BTreeMap::new();
        for (ip, b) in k.blocks.iter().enumerate() {
            for dst in edges(&b.term).filter(|&d| d <= ip) {
                ranges.insert(dst, ip);
            }
        }
        let mut pending = Paths::from([(0, (self.imm(1), vec![]))]);
        let mut pc = 0;
        while pc < k.blocks.len() {
            let Some(mut end) = ranges.get(&pc).copied() else {
                if let Some(path) = pending.remove(&pc) {
                    for (dst, result) in self.emit_path(k, &lanes, pc, path, &mut time)? {
                        self.merge_path(k, &lanes, &mut pending, dst, result)?;
                    }
                }
                pc += 1;
                continue;
            };
            let mut j = pc;
            while j <= end {
                if let Some(&next) = ranges.get(&j) {
                    end = end.max(next);
                }
                j += 1;
            }
            Self::verify_loop_outputs(k, pc, end)?;
            let mut headers = ranges
                .range(pc..=end)
                .map(|(&dst, _)| dst)
                .collect::<BTreeSet<_>>();
            headers.extend(pending.range(pc..=end).map(|(&dst, _)| dst));
            let exits = k.blocks[pc..=end]
                .iter()
                .flat_map(|b| edges(&b.term))
                .filter(|&dst| dst > end)
                .collect::<BTreeSet<_>>();
            let zero = self.imm(0);
            let mut initial = Paths::new();
            let mut captures = vec![];
            let packed = headers.len() > 1;
            let mut bank = Vec::new();
            for &dst in headers.iter().chain(&exits) {
                let mut path = if let Some(incoming) = pending.remove(&dst) {
                    incoming
                } else {
                    let cols = k.blocks[dst]
                        .args
                        .iter()
                        .map(|d| {
                            let v = if matches!(d.ty, Type::Vector(..)) {
                                Cell::from_words([zero; 4], super::words(d.ty)?)
                            } else {
                                Cell::Num(0)
                            };
                            Ok(vec![v; lanes.len()])
                        })
                        .collect::<Result<_>>()?;
                    (zero, cols)
                };
                if packed && dst <= end {
                    self.stage_edge(&lanes, &k.blocks[dst].args, &path, &mut bank, zero)?;
                    path.0 = self.b.push(Kind::Copy, &[path.0]);
                    captures.push(path.0);
                } else {
                    self.capture(k, &lanes, dst, &mut path, &mut captures)?;
                }
                initial.insert(dst, path);
            }
            if packed {
                for word in &mut bank {
                    *word = self.b.push(Kind::Copy, &[*word]);
                    captures.push(*word);
                }
                for &dst in &headers {
                    let mut offset = 0;
                    let path = initial.get_mut(&dst).ok_or("missing cyclic input")?;
                    for (def, col) in k.blocks[dst].args.iter().zip(&mut path.1) {
                        let width = super::super::runtime::bytes(def.ty)?.div_ceil(4);
                        if width == 1 && self.nullable.contains(&def.id) {
                            col.fill(Cell::MaybeWord(bank[offset], bank[offset + 1]));
                            offset += 2;
                            continue;
                        }
                        let mut regs = [zero; 4];
                        regs[..width].copy_from_slice(&bank[offset..offset + width]);
                        col.fill(Cell::from_words(regs, width));
                        offset += width;
                    }
                }
                bank.fill(zero);
            }
            let flag = self.b.push(Kind::Copy, &[self.fault.unwrap_or(zero)]);
            let clock = time.map(|r| self.b.push(Kind::Copy, &[r]));
            if let Some(t) = clock {
                captures.push(t);
                time = clock;
            }
            captures.push(flag);
            self.fault = Some(flag);
            self.b.push(
                Kind::Repeat(
                    if headers.len() > 1
                        && k.blocks[pc..=end]
                            .iter()
                            .flat_map(|b| &b.insts)
                            .any(|i| matches!(i.op, Op::Sample(_)))
                    {
                        512
                    } else {
                        128
                    },
                ),
                &[],
            );
            let mut current = initial.clone();
            let mut next = Paths::new();
            for ix in pc..=end {
                let Some(path) = current.remove(&ix) else {
                    continue;
                };
                for (dst, result) in self.emit_path(k, &lanes, ix, path, &mut time)? {
                    if packed && dst <= ix {
                        self.stage_edge(&lanes, &k.blocks[dst].args, &result, &mut bank, zero)?;
                        let p = next.entry(dst).or_insert((zero, vec![]));
                        p.0 = self.alu(Alu::Or, p.0, result.0);
                        continue;
                    }
                    let paths = if dst <= ix { &mut next } else { &mut current };
                    self.merge_path(k, &lanes, paths, dst, result)?;
                }
            }
            let mut out = Vec::new();
            for &dst in headers.iter().chain(&exits) {
                let mut p = if dst <= end {
                    next.remove(&dst)
                        .unwrap_or_else(|| (zero, initial[&dst].1.clone()))
                } else {
                    current.remove(&dst).ok_or("lost cyclic exit")?
                };
                if packed && dst <= end {
                    out.push(self.b.push(Kind::Copy, &[p.0]));
                } else {
                    self.capture(k, &lanes, dst, &mut p, &mut out)?;
                }
            }
            for word in bank {
                out.push(self.b.push(Kind::Copy, &[word]));
            }
            if let Some(t) = time {
                out.push(self.b.push(Kind::Copy, &[t]));
                time = clock;
            }
            out.push(
                self.b
                    .push(Kind::Copy, &[self.fault.ok_or("lost cyclic fault")?]),
            );
            if captures.len() != out.len() || !next.is_empty() || !current.is_empty() {
                return Err("invalid cyclic transfer".into());
            }
            let copies = captures
                .into_iter()
                .zip(out)
                .flat_map(|(d, s)| [d, s])
                .collect::<Vec<_>>();
            self.b.push(Kind::Latch, &copies);
            self.condition = None;
            self.fault = Some(flag);
            for (dst, path) in initial {
                if dst <= end {
                    self.runtime_fault(&lanes, path.0)?;
                } else {
                    pending.insert(dst, path);
                }
            }
            pc = end + 1;
        }
        self.condition = None;
        if !pending.is_empty() {
            return Err("unfinished cyclic flow".into());
        }
        Ok(())
    }
}
