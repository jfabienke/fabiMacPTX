// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded if-conversion of forward branch regions. Never speculate a
//! barrier or a collective. Memory effects are guarded by hardware EXEC.
use super::Kind;
use super::{Alu, Cell, Kernel, Op, Reg, Result, Space, State, Terminator, Type, ValueId, words};
use kir::ir::Edge;
mod clock;
pub(super) mod regions;
use std::collections::BTreeSet;

// The earliest common successor of all paths is the join. Advance the
// lowest outstanding block until the frontier converges. Retry edges are
// permitted only if their condition folds to false or a bounded
// masked replay can prove every active lane exited.
fn reconverge(
    k: &Kernel,
    pc: usize,
    yes: &Edge,
    no: &Edge,
    runtime: bool,
    cycle_join: &mut Option<usize>,
) -> Result<Option<usize>> {
    let mut frontier = BTreeSet::from([yes.target.0, no.target.0]);
    if frontier.first().is_none_or(|&b| b <= pc) {
        return Err("unsupported runtime-dependent loop".into());
    }
    let mut cyclic = false;
    for _ in 0..if runtime { k.blocks.len() + 1 } else { 256 } {
        let Some(b) = frontier.pop_first() else { break };
        if frontier.is_empty() {
            if cyclic {
                *cycle_join = Some(b);
            }
            return Ok((!cyclic).then_some(b));
        }
        let edges = match &k.blocks[b].term {
            Terminator::Branch(e) => [None, Some(e)],
            Terminator::Cond { yes, no, .. } => [(yes.target.0 != b).then_some(yes), Some(no)],
            _ => return Err("unsupported conditional exit".into()),
        };
        for e in edges.into_iter().flatten() {
            if e.target.0 <= b {
                if runtime && e.target.0 > pc {
                    cyclic = true;
                    continue;
                }
                return Ok(None);
            }
            frontier.insert(e.target.0);
        }
    }
    Err("conditional region budget".into())
}

impl State<'_> {
    pub(super) fn mem_predicate(&mut self, lanes: &[usize]) -> Result<Option<Reg>> {
        let mut mask = self.condition;
        if let Some(fault) = self.fault {
            let one = self.imm(1);
            let live = self.alu(Alu::Xor, fault, one);
            mask = Some(if let Some(p) = mask {
                self.alu(Alu::And, live, p)
            } else {
                live
            });
        }
        if lanes.len() == self.count {
            return Ok(mask);
        }
        let active = self.predicate(lanes)?;
        Ok(Some(if let Some(p) = mask {
            self.alu(Alu::And, active, p)
        } else {
            active
        }))
    }

    fn columns(&self, lanes: &[usize], edge: &Edge) -> Result<Vec<Vec<Cell>>> {
        edge.args
            .iter()
            .map(|&id| lanes.iter().map(|&lane| self.get(id, lane)).collect())
            .collect()
    }
    fn bind(&mut self, k: &Kernel, lanes: &[usize], pc: usize, cols: Vec<Vec<Cell>>) -> Result<()> {
        for (def, col) in k.blocks[pc].args.iter().zip(cols) {
            for (&lane, v) in lanes.iter().zip(col) {
                self.put(def.id, lane, v)?;
            }
        }
        Ok(())
    }

    fn arm(
        &mut self,
        k: &Kernel,
        lanes: &[usize],
        entry: &Edge,
        join: usize,
        mask: Reg,
        budget: &mut usize,
    ) -> Result<Vec<Vec<Cell>>> {
        let mut pc = entry.target.0;
        if pc == join {
            return self.columns(lanes, entry);
        }
        self.bind(k, lanes, pc, self.columns(lanes, entry)?)?;
        loop {
            if pc == join {
                return k.blocks[pc]
                    .args
                    .iter()
                    .map(|def| lanes.iter().map(|&l| self.get(def.id, l)).collect())
                    .collect();
            }
            let block = &k.blocks[pc];
            *budget = budget
                .checked_sub((1 + block.insts.len()).saturating_mul(lanes.len()))
                .ok_or("specialization work budget")?;
            self.condition = Some(mask);
            for i in &block.insts {
                match &i.op {
                    Op::Load(_) | Op::Store(_) => match self.types[&i.args[0]] {
                        Type::Ptr(
                            Space::Global
                            | Space::Generic
                            | Space::Const
                            | Space::Param
                            | Space::Local,
                        ) => (),
                        Type::Ptr(Space::Shared) if self.direct => (),
                        Type::Ptr(Space::Shared) if self.spec.runtime => {
                            self.b.needs_private_lds = true;
                            return Err("conditional shared access".into());
                        }
                        _ => return Err("unsupported conditional memory space".into()),
                    },
                    Op::Atomic { .. } | Op::Fence(_)
                        if self.spec.runtime && self.spec.log.is_none() => {}
                    Op::Fence(kir::ir::Memory {
                        scope: kir::ir::Scope::Sys,
                        ..
                    })
                    | Op::Atomic {
                        kind: kir::ir::Atomic::Cas | kir::ir::Atomic::Add,
                        ..
                    } if !self.spec.serial && self.spec.log.is_none() => (),
                    Op::ActiveMask
                    | Op::Vote(_)
                    | Op::Redux { .. }
                    | Op::Shuffle(_)
                    | Op::Match { .. }
                    | Op::Atomic {
                        kind: kir::ir::Atomic::Max,
                        ..
                    } if self.masked_warp(lanes) => (),
                    Op::Trap
                    | Op::Const(_)
                    | Op::Undef
                    | Op::Special(_)
                    | Op::Alu { .. }
                    | Op::Cmp { .. }
                    | Op::Convert { .. }
                    | Op::Bitcast
                    | Op::Pack
                    | Op::Extract(_)
                    | Op::Select
                    | Op::Address
                    | Op::AddrBits
                    | Op::SpaceCast
                    | Op::Sample(_)
                    | Op::SurfaceAddress(_) => (),
                    Op::Barrier {
                        kind: kir::ir::Barrier::Sync,
                        counted: false,
                        ..
                    } if self.spec.runtime && self.spec.shared > 0 => (),
                    Op::Shuffle(_)
                    | Op::ActiveMask
                    | Op::Vote(_)
                    | Op::Redux { .. }
                    | Op::Match { .. }
                    | Op::WarpBarrier
                        if self.spec.runtime => {}
                    Op::AsyncCopy { .. } | Op::AsyncCommit | Op::AsyncWait(_) | Op::NanoSleep
                        if self.spec.runtime => {}
                    _ => return Err("unsupported conditional side effect".into()),
                }
                self.issue(k, lanes, i)?;
            }
            let exit = match &block.term {
                Terminator::Branch(e) => e,
                Terminator::Cond { yes, no, pred } if yes.target.0 == pc => {
                    if self.spec.runtime
                        && lanes
                            .iter()
                            .all(|&l| self.get(*pred, l) == Ok(Cell::Num(1)))
                    {
                        self.bind(k, lanes, pc, self.columns(lanes, yes)?)?;
                        continue;
                    }
                    if !lanes
                        .iter()
                        .all(|&l| self.get(*pred, l) == Ok(Cell::Num(0)))
                    {
                        pc = self.masked_loop(k, pc, lanes, budget)?;
                        if pc > join {
                            return Err("loop escapes conditional".into());
                        }
                        continue;
                    }
                    no
                }
                Terminator::Cond { pred, .. } => {
                    pc = self.diamond(k, pc, lanes, *pred, budget)?;
                    if pc > join {
                        return Err("conditional escapes join".into());
                    }
                    continue;
                }
                _ => return Err("unsupported conditional exit".into()),
            };
            if exit.target.0 <= pc || exit.target.0 > join {
                return Err("unsupported branch in conditional".into());
            }
            pc = exit.target.0;
            self.bind(k, lanes, pc, self.columns(lanes, exit)?)?;
        }
    }

    fn verify_loop_outputs(k: &Kernel, head: usize, tail: usize) -> Result<()> {
        // Outside consumers must use the exit arguments. Otherwise an
        // inactive lane could see a definition from a later iteration.
        let mut local = std::collections::HashSet::new();
        for block in &k.blocks[head..=tail] {
            local.extend(
                block
                    .args
                    .iter()
                    .chain(block.insts.iter().flat_map(|i| &i.results))
                    .map(|d| d.id),
            );
        }
        for block in k.blocks[..head].iter().chain(&k.blocks[tail + 1..]) {
            let escapes = |e: &Edge| e.args.iter().any(|id| local.contains(id));
            if block
                .insts
                .iter()
                .flat_map(|i| &i.args)
                .any(|id| local.contains(id))
                || match &block.term {
                    Terminator::Branch(e) => escapes(e),
                    Terminator::Cond { pred, yes, no } => {
                        local.contains(pred) || escapes(yes) || escapes(no)
                    }
                    _ => false,
                }
            {
                return Err("loop values escape exit arguments".into());
            }
        }
        Ok(())
    }

    // A chain of early exits to one successor followed by a single
    // latch. Each lane publishes its own exit arguments exactly once.
    fn early_loop(
        &mut self,
        k: &Kernel,
        head: usize,
        lanes: &[usize],
        budget: &mut usize,
    ) -> Result<Option<usize>> {
        let Terminator::Cond { yes, .. } = &k.blocks[head].term else {
            return Ok(None);
        };
        let exit = yes.target.0;
        if exit <= head + 1
            || exit - head > 32
            || self.spec.serial
            || self.spec.log.is_some()
            || self.spec.affine_grid
        {
            return Ok(None);
        }
        for (pc, block) in k.blocks.iter().enumerate().take(exit).skip(head) {
            let Terminator::Cond { yes, no, .. } = &block.term else {
                return Ok(None);
            };
            if no.target.0 != pc + 1 || yes.target.0 != if pc + 1 == exit { head } else { exit } {
                return Ok(None);
            }
        }
        Self::verify_loop_outputs(k, head, exit - 1)?;
        let outer = self.condition;
        let mut active = self.predicate(lanes)?;
        if let Some(p) = outer {
            active = self.alu(Alu::And, active, p);
        }
        let mut saved = None;
        let one = self.imm(1);
        for _ in 0..64 {
            for (pc, b) in k.blocks.iter().enumerate().take(exit).skip(head) {
                self.condition = Some(active);
                *budget = budget
                    .checked_sub((1 + b.insts.len()).saturating_mul(lanes.len()))
                    .ok_or("specialization work budget")?;
                for i in &b.insts {
                    if !matches!(
                        i.op,
                        Op::Sample(_)
                            | Op::Extract(_)
                            | Op::Alu { .. }
                            | Op::Cmp { .. }
                            | Op::Const(_)
                            | Op::Convert { .. }
                            | Op::Select
                            | Op::Bitcast
                    ) {
                        return Err("unsupported early exit loop effect".into());
                    }
                    self.issue(k, lanes, i)?;
                    if self.b.steps.len() > self.step_limit() {
                        return Err("specialized instruction budget".into());
                    }
                }
                let Terminator::Cond { pred, yes, no } = &b.term else {
                    return Err("missing early exit".into());
                };
                let flags = lanes
                    .iter()
                    .map(|&l| self.get(*pred, l))
                    .collect::<Result<Vec<_>>>()?;
                let p = self.word(lanes, &flags, false)?;
                let inverse = self.alu(Alu::Xor, p, one);
                let (leave, done, keep, next) = if pc + 1 == exit {
                    (no, inverse, p, yes)
                } else {
                    (yes, p, inverse, no)
                };
                let here = self.columns(lanes, leave)?;
                saved = Some(if let Some(prev) = saved {
                    let publish = self.alu(Alu::And, active, done);
                    self.select_columns(lanes, &k.blocks[exit].args, publish, here, prev)?
                } else {
                    here
                });
                active = self.alu(Alu::And, active, keep);
                self.bind(k, lanes, next.target.0, self.columns(lanes, next)?)?;
            }
        }
        self.condition = outer;
        self.fault = Some(if let Some(prev) = self.fault {
            self.alu(Alu::Or, prev, active)
        } else {
            active
        });
        self.bind(k, lanes, exit, saved.ok_or("empty early exit")?)?;
        Ok(Some(exit))
    }

    // Follow launch-known edges per lane up to the proposed join.
    // Nested runtime branches and loops compose their masks with the
    // enclosing guard. Reject any path that misses the join.
    fn guarded_arm(
        &mut self,
        k: &Kernel,
        lanes: &[usize],
        entry: &Edge,
        join: usize,
        mask: Reg,
        budget: &mut usize,
    ) -> Result<Vec<Vec<Cell>>> {
        if entry.target.0 == join {
            return self.columns(lanes, entry);
        }
        let mut pending = std::collections::BTreeMap::from([(entry.target.0, lanes.to_vec())]);
        self.bind(k, lanes, entry.target.0, self.columns(lanes, entry)?)?;
        self.condition = Some(mask);
        let mut visits = 0;
        while let Some((pc, mut group)) = pending.pop_first() {
            group.sort_unstable();
            if pc == join {
                continue;
            }
            if pc > join || visits >= 4096 {
                return Err("unsupported conditional loop region".into());
            }
            visits += 1;
            if let Some(exit) = self.early_loop(k, pc, &group, budget)? {
                pending.entry(exit).or_default().extend(group);
                continue;
            }
            let block = &k.blocks[pc];
            *budget = budget
                .checked_sub((1 + block.insts.len()).saturating_mul(group.len()))
                .ok_or("specialization work budget")?;
            for i in &block.insts {
                match &i.op {
                    Op::Load(_) | Op::Store(_)
                        if matches!(
                            self.types[&i.args[0]],
                            Type::Ptr(Space::Global | Space::Param | Space::Const)
                        ) || (self.direct
                            && matches!(i.op, Op::Load(_))
                            && matches!(self.types[&i.args[0]], Type::Ptr(Space::Shared))) => {}
                    Op::Const(_)
                    | Op::Undef
                    | Op::Special(_)
                    | Op::Alu { .. }
                    | Op::Cmp { .. }
                    | Op::Convert { .. }
                    | Op::Bitcast
                    | Op::Pack
                    | Op::Extract(_)
                    | Op::Select
                    | Op::Address
                    | Op::AddrBits
                    | Op::Sample(_)
                    | Op::SpaceCast => (),
                    Op::Atomic {
                        kind: kir::ir::Atomic::Cas,
                        ..
                    }
                    | Op::Trap
                        if self.count == 1 && !self.spec.serial => {}
                    Op::Fence(_) | Op::Atomic { .. }
                        if self.spec.runtime && self.spec.log.is_none() => {}
                    Op::Load(_) | Op::Store(_) if self.spec.runtime => (),
                    Op::Barrier {
                        kind: kir::ir::Barrier::Sync,
                        counted: false,
                        ..
                    } if self.spec.runtime && self.spec.shared > 0 => (),
                    Op::Shuffle(_)
                    | Op::ActiveMask
                    | Op::Vote(_)
                    | Op::Redux { .. }
                    | Op::Match { .. }
                    | Op::WarpBarrier
                        if self.spec.runtime => {}
                    Op::AsyncCopy { .. } | Op::AsyncCommit | Op::AsyncWait(_) | Op::NanoSleep
                        if self.spec.runtime => {}
                    _ => return Err("unsupported conditional loop effect".into()),
                }
                self.issue(k, &group, i)?;
                if self.b.steps.len() > self.step_limit() {
                    return Err("specialized instruction budget".into());
                }
            }
            if let Terminator::Cond { pred, yes, no } = &block.term
                && group
                    .iter()
                    .any(|&l| matches!(self.get(*pred, l), Ok(Cell::Data(..))))
            {
                let next = if yes.target.0 <= pc && no.target.0 > pc {
                    self.masked_loop(k, pc, &group, budget)?
                } else {
                    self.diamond(k, pc, &group, *pred, budget)?
                };
                if next <= pc || next > join {
                    return Err("nested branch escapes region".into());
                }
                pending.entry(next).or_default().extend(group);
                continue;
            }
            for lane in group {
                let edge = match &block.term {
                    Terminator::Branch(e) => e,
                    Terminator::Cond { pred, yes, no } => {
                        if self.get(*pred, lane)?.number()? != 0 {
                            yes
                        } else {
                            no
                        }
                    }
                    _ => return Err("unsupported conditional loop exit".into()),
                };
                self.bind(k, &[lane], edge.target.0, self.columns(&[lane], edge)?)?;
                pending.entry(edge.target.0).or_default().push(lane);
            }
        }
        k.blocks[join]
            .args
            .iter()
            .map(|def| lanes.iter().map(|&l| self.get(def.id, l)).collect())
            .collect()
    }

    pub(super) fn diamond(
        &mut self,
        k: &Kernel,
        pc: usize,
        lanes: &[usize],
        pred: ValueId,
        budget: &mut usize,
    ) -> Result<usize> {
        let Terminator::Cond { yes, no, .. } = &k.blocks[pc].term else {
            return Err("expected branch".into());
        };
        // A nested arm can carry a uniform, launch-known mode bit.
        // Do not dereference arguments from an unreachable mode.
        if let Ok(Cell::Num(flag)) = self.get(pred, lanes[0])
            && lanes
                .iter()
                .all(|&l| self.get(pred, l) == Ok(Cell::Num(flag)))
        {
            let selected = if flag == 0 { no } else { yes };
            if selected.target.0 > pc {
                self.bind(k, lanes, selected.target.0, self.columns(lanes, selected)?)?;
                return Ok(selected.target.0);
            }
        }
        if self.depth >= if self.count == 1 { 16 } else { 12 } {
            return Err("conditional nesting budget".into());
        }
        self.depth += 1;
        let mut cycle_join = None;
        let join = reconverge(k, pc, yes, no, self.spec.runtime, &mut cycle_join)?;
        let walk = join.is_none();
        let join = join
            .or(cycle_join)
            .unwrap_or_else(|| yes.target.0.max(no.target.0));
        // A single converged warp enters this guarded region as one
        // physical wave. Earlier global loads have all completed (vmcnt=0)
        // before any arm issues. Keep every writer and all LDS ownership.
        if walk
            && !self.spec.runtime
            && lanes.len() == self.count
            && self.width == self.count
            && self.width <= 32
            && self.spec.groups() == 1
            && self.condition.is_none()
            && !self.spec.serial
        {
            self.access
                .retain(|&(s, _, _), entry| s == 0 || entry.writer.is_some());
            self.b.exclusive = true;
        }
        let cond = lanes
            .iter()
            .map(|&lane| self.get(pred, lane))
            .collect::<Result<Vec<_>>>()?;
        let p = self.word(lanes, &cond, false)?;
        let one = self.imm(1);
        let inverse = self.alu(Alu::Xor, p, one);
        let outer = self.condition;
        let (positive, negative) = if let Some(active) = outer {
            (
                self.alu(Alu::And, active, p),
                self.alu(Alu::And, active, inverse),
            )
        } else {
            (p, inverse)
        };
        // Lane-private words need the same selects as SSA parameters.
        // A trapping path cannot contribute a value to a successful launch.
        let prior = self.local.clone();
        let arm = if walk { Self::guarded_arm } else { Self::arm };
        let left = arm(self, k, lanes, yes, join, positive, budget)?;
        let after_left = std::mem::replace(&mut self.local, prior);
        let right = arm(self, k, lanes, no, join, negative, budget)?;
        self.condition = outer;
        self.depth -= 1;
        let traps = |edge: &Edge| {
            edge.target.0 != join
                && k.blocks[edge.target.0]
                    .insts
                    .iter()
                    .any(|i| i.op == Op::Trap)
        };
        if traps(no) {
            self.local = after_left;
        } else if !traps(yes) {
            let mut changed = std::collections::BTreeMap::<usize, Vec<(usize, Cell, Cell)>>::new();
            // KIR initializes lane-private storage to zero. A first
            // write on just one arm must merge with that original zero.
            for &key in after_left.keys() {
                self.local.entry(key).or_insert(Cell::Num(0));
            }
            self.local.retain(|&(lane, off), y| {
                let x = after_left
                    .get(&(lane, off))
                    .copied()
                    .unwrap_or(Cell::Num(0));
                if x == *y {
                    return true;
                }
                if matches!(x, Cell::Num(_) | Cell::Data(_, None))
                    && matches!(*y, Cell::Num(_) | Cell::Data(_, None))
                {
                    changed.entry(off).or_default().push((lane, x, *y));
                }
                false
            });
            for (off, mut updates) in changed {
                updates.sort_unstable_by_key(|r| r.0);
                let ids = updates.iter().map(|r| r.0).collect::<Vec<_>>();
                let x = self.word(
                    &ids,
                    &updates.iter().map(|r| r.1).collect::<Vec<_>>(),
                    false,
                )?;
                let y = self.word(
                    &ids,
                    &updates.iter().map(|r| r.2).collect::<Vec<_>>(),
                    false,
                )?;
                let r = self.select(p, x, y);
                for lane in ids {
                    self.local.insert((lane, off), Cell::Data(r, None));
                }
            }
        }
        let merged = self.select_columns(lanes, &k.blocks[join].args, p, left, right)?;
        self.bind(k, lanes, join, merged)?;
        Ok(join)
    }

    fn select_columns(
        &mut self,
        lanes: &[usize],
        defs: &[kir::ir::Def],
        p: Reg,
        left: Vec<Vec<Cell>>,
        right: Vec<Vec<Cell>>,
    ) -> Result<Vec<Vec<Cell>>> {
        let mut merged = Vec::new();
        for ((x, y), def) in left.into_iter().zip(right).zip(defs) {
            if x == y {
                merged.push(x);
                continue;
            }
            let width = match def.ty {
                Type::Scalar(kir::ir::Scalar::I8 | kir::ir::Scalar::I16) => 1,
                _ => words(def.ty)?,
            };
            if width == 1
                && x.iter()
                    .chain(&y)
                    .any(|v| matches!(v, Cell::Undef | Cell::MaybeWord(..)))
            {
                let mut pair = |values: &[Cell]| -> Result<(Reg, Reg)> {
                    let (data, invalid): (Vec<_>, Vec<_>) = values
                        .iter()
                        .map(|v| match *v {
                            Cell::Undef => (Cell::Num(0), Cell::Num(1)),
                            Cell::MaybeWord(r, f) => (Cell::Data(r, None), Cell::Data(f, None)),
                            v => (v, Cell::Num(0)),
                        })
                        .unzip();
                    Ok((
                        self.word(lanes, &data, false)?,
                        self.word(lanes, &invalid, false)?,
                    ))
                };
                let (a, af) = pair(&x)?;
                let (b, bf) = pair(&y)?;
                let v = self.select(p, a, b);
                let invalid = self.select(p, af, bf);
                merged.push(vec![Cell::MaybeWord(v, invalid); lanes.len()]);
                continue;
            }
            let mut regs = [0; 4];
            for (j, r) in regs.iter_mut().enumerate().take(width) {
                let mut reg = |values: &[Cell]| {
                    let v = values
                        .iter()
                        .map(|v| v.component(j))
                        .collect::<Result<Vec<_>>>()?;
                    self.word(lanes, &v, false)
                };
                let a = reg(&x)?;
                let b = reg(&y)?;
                *r = self.select(p, a, b);
            }
            merged.push(vec![Cell::from_words(regs, width); lanes.len()]);
        }
        Ok(merged)
    }

    // Follow unchanged header parameters through nested block arguments.
    // Unknown phi cycles start at bottom and conflicting inputs become
    // varying. Instruction results are conservatively varying.
    fn forwarded(
        k: &Kernel,
        head: usize,
        tail: usize,
        yes: &Edge,
        no: &Edge,
    ) -> (Vec<bool>, Vec<bool>) {
        let mut sources = std::collections::HashMap::<ValueId, Option<usize>>::new();
        for (i, d) in k.blocks[head].args.iter().enumerate() {
            sources.insert(d.id, Some(i));
        }
        for (ix, b) in k.blocks.iter().enumerate() {
            if ix < head || ix > tail {
                for d in &b.args {
                    sources.insert(d.id, None);
                }
            }
            for d in b.insts.iter().flat_map(|i| &i.results) {
                sources.insert(d.id, None);
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for b in &k.blocks[head..=tail] {
                let edges = match &b.term {
                    Terminator::Branch(e) => [Some(e), None],
                    Terminator::Cond { yes, no, .. } => [Some(yes), Some(no)],
                    _ => [None, None],
                };
                for e in edges.into_iter().flatten() {
                    if e.target.0 <= head || e.target.0 > tail {
                        continue;
                    }
                    for (id, d) in e.args.iter().zip(&k.blocks[e.target.0].args) {
                        let Some(&v) = sources.get(id) else {
                            continue;
                        };
                        let joined = match sources.get(&d.id) {
                            Some(w) if *w != v => None,
                            _ => v,
                        };
                        if sources.insert(d.id, joined) != Some(joined) {
                            changed = true;
                        }
                    }
                }
            }
        }
        let stable = yes
            .args
            .iter()
            .enumerate()
            .map(|(i, id)| sources.get(id) == Some(&Some(i)))
            .collect::<Vec<_>>();
        let output = no
            .args
            .iter()
            .map(|id| matches!(sources.get(id),Some(Some(i)) if stable[*i]))
            .collect();
        (stable, output)
    }

    pub(super) fn nullable_word(&mut self, lanes: &[usize], col: &[Cell]) -> Result<[Reg; 2]> {
        let (data, invalid): (Vec<_>, Vec<_>) = col
            .iter()
            .map(|&v| match v {
                Cell::Undef => (Cell::Num(0), Cell::Num(1)),
                Cell::MaybeWord(r, f) => (Cell::Data(r, None), Cell::Data(f, None)),
                _ => (v, Cell::Num(0)),
            })
            .unzip();
        Ok([
            self.word(lanes, &data, false)?,
            self.word(lanes, &invalid, false)?,
        ])
    }
    // Dedicated snapshots implement a parallel SSA transfer even for
    // permutations of the previous iteration's parameters.
    fn snapshots(
        &mut self,
        lanes: &[usize],
        defs: &[kir::ir::Def],
        cols: &mut [Vec<Cell>],
        regs: &mut Vec<Reg>,
        invariants: &[bool],
    ) -> Result<()> {
        for ((def, col), &fixed) in defs.iter().zip(cols).zip(invariants) {
            if fixed {
                continue;
            }
            let width = match def.ty {
                Type::Scalar(kir::ir::Scalar::I8 | kir::ir::Scalar::I16) => 1,
                _ => words(def.ty)?,
            };
            if width == 1 && self.nullable.contains(&def.id) {
                let [r, f] = self
                    .nullable_word(lanes, col)?
                    .map(|src| self.b.push(Kind::Copy, &[src]));
                regs.extend([r, f]);
                col.fill(Cell::MaybeWord(r, f));
                continue;
            }
            let mut dst = [0; 4];
            for (j, slot) in dst.iter_mut().enumerate().take(width) {
                let parts = col
                    .iter()
                    .map(|v| v.component(j))
                    .collect::<Result<Vec<_>>>()?;
                let src = self.word(lanes, &parts, false)?;
                *slot = self.b.push(Kind::Copy, &[src]);
                regs.push(*slot);
            }
            col.fill(Cell::from_words(dst, width));
        }
        Ok(())
    }

    // The first iteration reached its latch normally. Replay a bounded
    // region under a per-lane continuation mask. Save each
    // lane's exit columns before binding the next simultaneous SSA copy.
    pub(super) fn masked_loop(
        &mut self,
        k: &Kernel,
        tail: usize,
        lanes: &[usize],
        budget: &mut usize,
    ) -> Result<usize> {
        let Terminator::Cond { pred, yes, no } = &k.blocks[tail].term else {
            return Err("missing loop latch".into());
        };
        let head = yes.target.0;
        let exit = no.target.0;
        if head > tail
            || exit <= tail
            || self.spec.serial
            || self.spec.affine_grid
            || self.spec.log.is_some()
            || k.blocks[head..=tail].iter().any(|block| {
                block.insts.iter().any(|i| {
                    if self.spec.runtime
                        && matches!(
                            i.op,
                            Op::Special(_)
                                | Op::AsyncCopy { .. }
                                | Op::AsyncCommit
                                | Op::AsyncWait(_)
                                | Op::Atomic { .. }
                                | Op::Fence(_)
                                | Op::Store(_)
                                | Op::Load(_)
                                | Op::Trap
                        )
                    {
                        return false;
                    }
                    if self.spec.runtime
                        && self.spec.shared > 0
                        && matches!(
                            i.op,
                            Op::Barrier {
                                kind: kir::ir::Barrier::Sync,
                                counted: false,
                                ..
                            }
                        )
                    {
                        return false;
                    }
                    if self.spec.runtime
                        && matches!(
                            i.op,
                            Op::Shuffle(_)
                                | Op::ActiveMask
                                | Op::Vote(_)
                                | Op::Redux { .. }
                                | Op::Match { .. }
                                | Op::WarpBarrier
                                | Op::NanoSleep
                                | Op::Undef
                        )
                    {
                        return false;
                    }
                    // A lane can publish successive vector results. Guarded
                    // loops may also store to proven disjoint addresses.
                    // Indirect stores retain the scatter and bounds audits.
                    if (self.count == 1 || self.condition.is_some())
                        && matches!(
                            i.op,
                            Op::Store(kir::ir::Memory {
                                order: kir::ir::Ordering::Relaxed,
                                ..
                            })
                        )
                        && self.types[&i.args[0]] == Type::Ptr(Space::Global)
                    {
                        return false;
                    }
                    !matches!(
                        i.op,
                        Op::Alu { .. }
                            | Op::Cmp { .. }
                            | Op::Convert { .. }
                            | Op::Const(_)
                            | Op::Bitcast
                            | Op::Extract(_)
                            | Op::Pack
                            | Op::Select
                            | Op::Address
                            | Op::SpaceCast
                            | Op::AddrBits
                            | Op::Sample(_)
                            | Op::Load(kir::ir::Memory {
                                order: kir::ir::Ordering::Relaxed | kir::ir::Ordering::Acquire,
                                ..
                            })
                    )
                })
            })
        {
            return Err("unsupported runtime-dependent loop".into());
        }
        Self::verify_loop_outputs(k, head, tail)?;
        let mut saved = self.columns(lanes, no)?;
        let outer = self.condition;
        let mut active = self.predicate(lanes)?;
        if let Some(mask) = outer {
            active = self.alu(Alu::And, active, mask);
        }
        // Charge predicated iterations against a static instruction budget.
        // Never consult runtime arguments for the bound. Exhaustion sets the
        // per-thread fault flag and the checked dispatch rejects all writes.
        let body = k.blocks[head..=tail]
            .iter()
            .map(|b| b.insts.len() + 1)
            .sum::<usize>();
        let bound = if self.spec.runtime {
            (self.step_limit() / (12 * body)).clamp(4, 32)
        } else {
            32
        };
        let native = self.spec.runtime
            && body <= 2048
            && k.layout.local == 0
            && !k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(
                    i.op,
                    Op::Shuffle(_)
                        | Op::ActiveMask
                        | Op::Vote(_)
                        | Op::Redux { .. }
                        | Op::Match { .. }
                )
            })
            && (self.spec.shared == 0 || self.direct)
            && (body >= 12
                || k.blocks
                    .iter()
                    .enumerate()
                    .filter(
                        |(ix, b)| matches!(&b.term,Terminator::Cond{yes,..} if yes.target.0<=*ix),
                    )
                    .count()
                    > 1)
            && !k.blocks[head..=tail]
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, Op::Undef));
        for iter in 1..=bound {
            let flags = lanes
                .iter()
                .map(|&l| self.get(*pred, l))
                .collect::<Result<Vec<_>>>()?;
            let again = self.word(lanes, &flags, false)?;
            active = self.alu(Alu::And, active, again);
            if iter == bound {
                break;
            }
            let mut header = self.columns(lanes, yes)?;
            let mut carries = Vec::new();
            let repeat = native
                && iter == 1
                && header
                    .iter()
                    .chain(&saved)
                    .flatten()
                    .all(|c| matches!(c, Cell::Num(_) | Cell::Data(..) | Cell::Quad(_)));
            let (stable, pass) = if repeat {
                Self::forwarded(k, head, tail, yes, no)
            } else {
                Default::default()
            };
            if repeat {
                self.snapshots(
                    lanes,
                    &k.blocks[head].args,
                    &mut header,
                    &mut carries,
                    &stable,
                )?;
                self.snapshots(lanes, &k.blocks[exit].args, &mut saved, &mut carries, &pass)?;
                active = self.b.push(Kind::Copy, &[active]);
                carries.push(active);
                let initial = self.fault.unwrap_or_else(|| self.imm(0));
                let flag = self.b.push(Kind::Copy, &[initial]);
                self.fault = Some(flag);
                carries.push(flag);
                self.b.push(Kind::Repeat((bound - iter) as u32), &[]);
            }
            self.condition = Some(active);
            self.bind(k, lanes, head, header)?;
            let mut pc = head;
            loop {
                let block = &k.blocks[pc];
                *budget = budget
                    .checked_sub((1 + block.insts.len()).saturating_mul(lanes.len()))
                    .ok_or("specialization work budget")?;
                for i in &block.insts {
                    self.issue(k, lanes, i)?;
                    if self.b.steps.len() > self.step_limit() {
                        return Err("specialized instruction budget".into());
                    }
                }
                if pc == tail {
                    break;
                }
                let next = match &block.term {
                    Terminator::Branch(e) => {
                        self.bind(k, lanes, e.target.0, self.columns(lanes, e)?)?;
                        e.target.0
                    }
                    Terminator::Cond { yes, no, .. }
                        if self.spec.runtime
                            && yes.target.0 >= head
                            && yes.target.0 <= pc
                            && no.target.0 > pc =>
                    {
                        self.masked_loop(k, pc, lanes, budget)?
                    }
                    Terminator::Cond { pred, .. } => self.diamond(k, pc, lanes, *pred, budget)?,
                    _ => return Err("unsupported loop exit".into()),
                };
                if next <= pc || next > tail {
                    return Err("unsupported nested backedge".into());
                }
                pc = next;
            }
            let mut updated = self.select_columns(
                lanes,
                &k.blocks[exit].args,
                active,
                self.columns(lanes, no)?,
                if repeat {
                    saved.clone()
                } else {
                    std::mem::take(&mut saved)
                },
            )?;
            if repeat {
                let mut out = Vec::new();
                let mut back = self.columns(lanes, yes)?;
                self.snapshots(lanes, &k.blocks[head].args, &mut back, &mut out, &stable)?;
                self.snapshots(lanes, &k.blocks[exit].args, &mut updated, &mut out, &pass)?;
                let flags = lanes
                    .iter()
                    .map(|&l| self.get(*pred, l))
                    .collect::<Result<Vec<_>>>()?;
                let again = self.word(lanes, &flags, false)?;
                let still = self.alu(Alu::And, active, again);
                out.push(self.b.push(Kind::Copy, &[still]));
                out.push(
                    self.b
                        .push(Kind::Copy, &[self.fault.ok_or("lost fault state")?]),
                );
                self.fault = carries.last().copied();
                if carries.len() != out.len() {
                    return Err("inconsistent loop parameters".into());
                }
                let copies = carries
                    .into_iter()
                    .zip(out)
                    .flat_map(|(d, s)| [d, s])
                    .collect::<Vec<_>>();
                self.b.push(Kind::Latch, &copies);
                break;
            }
            saved = updated;
        }
        self.condition = outer;
        self.fault = Some(if let Some(prev) = self.fault {
            self.alu(Alu::Or, prev, active)
        } else {
            active
        });
        self.bind(k, lanes, exit, saved)?;
        Ok(exit)
    }
}

/// Each mask describes which lanes are ordered after an earlier access.
/// A subgroup barrier propagates visibility only among its participants.
#[derive(Default)]
pub(super) struct WarpAccess {
    writer: u32,
    readers: Vec<u32>,
}
impl WarpAccess {
    pub(super) fn record(&mut self, lane: usize, write: bool) -> Result<()> {
        let bit = 1 << lane;
        if self.writer != 0 && self.writer & bit == 0
            || write && self.readers.iter().any(|r| r & bit == 0)
        {
            return Err("unsynchronized cross-lane memory access".into());
        }
        if write {
            self.writer = bit;
            self.readers.clear();
        } else if !self.readers.contains(&bit) {
            self.readers.push(bit);
        }
        Ok(())
    }
    // A single wave drains LDS reads before the next write issues.
    // Only retire readers from a fully reconverged, published segment.
    pub(super) fn complete_reads(&mut self, lanes: &[usize], lane: usize) {
        let base = lane & !31;
        let mask = lanes
            .iter()
            .filter(|&&id| id & !31 == base)
            .fold(0u32, |bits, &id| bits | (1 << (id - base)));
        if mask == self.writer && mask.count_ones() > 1 {
            self.readers.retain(|&v| v & mask == 0);
        }
    }
    fn sync(&mut self, group: u32) {
        let spread = |mask: &mut u32| {
            if *mask & group != 0 {
                *mask |= group
            }
        };
        spread(&mut self.writer);
        for reader in &mut self.readers {
            spread(reader);
        }
        self.readers.sort_unstable();
        self.readers.dedup();
    }
}

impl State<'_> {
    pub(super) fn warp_barrier(&mut self, lanes: &[usize], masks: &[Cell]) -> Result<()> {
        let mut groups = std::collections::BTreeMap::<(usize, usize), Vec<u32>>::new();
        for (&lane, &v) in lanes.iter().zip(masks) {
            let base = lane - lane % self.width % 32;
            let width = (self.width - base % self.width).min(32);
            let participating = v.number()? as u32 & (u32::MAX >> (32 - width));
            let segments = groups
                .entry((lane / self.width, lane % self.width / 32))
                .or_default();
            if participating & (1 << (lane - base)) == 0 {
                return Err("barrier excludes caller".into());
            }
            if segments.contains(&participating) {
                continue;
            }
            for offset in 0..width {
                if participating & (1 << offset) != 0 {
                    let i = lanes
                        .binary_search(&(base + offset))
                        .map_err(|_| "divergent warp synchronization")?;
                    if masks[i] != v {
                        return Err("inconsistent subgroup barrier masks".into());
                    }
                }
            }
            segments.push(participating);
        }
        for (&(cta, warp, _), word) in &mut self.warp_access {
            if let Some(segments) = groups.get(&(cta, warp)) {
                for &mask in segments {
                    word.sync(mask);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::WarpAccess;

    #[test]
    fn disjoint_subgroups_cannot_publish_each_others_writes() -> Result<(), String> {
        let mut word = WarpAccess::default();
        word.record(2, true)?;
        word.sync(0xffff);
        word.sync(0xffff0000);
        word.record(15, false)?;
        assert!(word.record(16, false).is_err());
        word.sync(0xffffffff);
        word.record(16, false)?;
        word.sync(0xffff);
        assert!(word.record(3, true).is_err());
        word.sync(0xffffffff);
        word.record(3, true)
    }
}
