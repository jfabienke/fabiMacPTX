// SPDX-License-Identifier: MIT OR Apache-2.0
//! Remove straight-line entry control proven by a private dispatch. Only
//! exact scalar parameters and thread indices participate in the proof.
//! Buffer arguments and contents are always unknown.
use super::{
    Alu, Cmp, Inst, Kernel, Op, Ordering, Space, Special, Terminator, Type, ValueId, edges,
};
use kir::ir::{Block, Def, Edge};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy)]
enum Known {
    Bits(u64),
    Wide(u64),
    Param(u64),
}

#[derive(Default)]
struct Facts(BTreeMap<ValueId, Known>);

impl Facts {
    fn bits(&self, id: ValueId) -> Option<u64> {
        match self.0.get(&id)? {
            Known::Bits(v) => Some(*v),
            _ => None,
        }
    }

    fn eval(&self, i: &Inst, d: Def, inputs: &BTreeMap<u64, u32>, x: Option<u32>) -> Option<Known> {
        let word = |n: usize| self.bits(i.args[n]).map(|v| v as u32);
        let value = match i.op {
            Op::Const(v) if matches!(d.ty, Type::I32 | Type::PRED) => u64::from(v as u32),
            Op::Const(v) if d.ty == Type::I64 => return Some(Known::Wide(v)),
            Op::Special(Special::TidX) => u64::from(x?),
            Op::Address if d.ty == Type::Ptr(Space::Param) => {
                let Known::Wide(v) = self.0.get(&i.args[0])? else {
                    return None;
                };
                return Some(Known::Param(*v));
            }
            Op::Load(m) if m.order == Ordering::Relaxed && d.ty == Type::I32 => {
                let Known::Param(offset) = self.0.get(&i.args[0])? else {
                    return None;
                };
                u64::from(*inputs.get(offset)?)
            }
            Op::Alu { kind, .. } if d.ty == Type::I32 => {
                let a = word(0)?;
                u64::from(match kind {
                    Alu::Add => a.wrapping_add(word(1)?),
                    Alu::And => a & word(1)?,
                    _ => return None,
                })
            }
            Op::Cmp { kind, signed, .. } => {
                // Both operands must be known i32s. A 64-bit constant can
                // only enter the proof as a parameter address.
                u64::from(kind.eval_i32(signed, word(0)?, word(1)?)?)
            }
            _ => return None,
        };
        Some(Known::Bits(value))
    }
    fn observe(&mut self, inst: &Inst, params: &BTreeMap<u64, u32>, x: Option<u32>) {
        if let [def] = inst.results[..]
            && let Some(val) = self.eval(inst, def, params, x)
        {
            self.0.insert(def.id, val);
        }
    }
    fn edge<'a>(&self, term: &'a Terminator) -> Option<&'a Edge> {
        match term {
            Terminator::Branch(e) => Some(e),
            Terminator::Cond { pred, yes, no } => {
                Some(if self.bits(*pred)? != 0 { yes } else { no })
            }
            _ => None,
        }
    }
}

// Convert a guarded unsigned loop to the stream scheduler's signed
// counted form only for an exact, positive, non-overflowing trip range.
// The new comparison controls the latch only. The original predicate
// may have other uses, including on the exit edge.
fn counted_prefix(k: &Kernel, params: &BTreeMap<u64, u32>) -> Option<Kernel> {
    // A pure arithmetic loop needs no launch information. Leave it to
    // the generic compiler and avoid expanding the same body twice.
    if !matches!(k.blocks[0].term, Terminator::Cond { .. }) {
        return None;
    }
    let mut out = super::loops::normalize(k)?;
    let mut facts = Facts::default();
    let first = &out.blocks[0];
    for inst in &first.insts {
        facts.observe(inst, params, None);
    }
    let entry = facts.edge(&first.term)?.clone();
    if entry.target.0 != 1 {
        return None;
    }
    out.blocks[0].term = Terminator::Branch(entry);
    let pos = if matches!(out.blocks.get(1)?.term, Terminator::Branch(_)) {
        2
    } else {
        1
    };
    let b = out.blocks.get(pos)?;
    let Terminator::Cond { pred, yes, no } = &b.term else {
        return None;
    };
    let test = b
        .insts
        .iter()
        .find(|i| i.results.first().is_some_and(|d| d.id == *pred))?;
    let Op::Cmp {
        kind,
        signed: false,
        ftz: false,
    } = test.op
    else {
        return None;
    };
    let (back, exit) = match kind {
        Cmp::Eq => (no, yes),
        Cmp::Lt | Cmp::Ne => (yes, no),
        _ => return None,
    };
    if back.target.0 != pos || exit.target.0 != pos + 1 {
        return None;
    }
    let (counter, bound) = (test.args[0], test.args[1]);
    let limit = facts.bits(bound)? as u32;
    let fresh = super::loops::next_id(&out)?;
    let arg = Def::new(fresh, Type::I32);
    let cmp = Def::new(fresh.checked_add(1)?, Type::PRED);
    let mut repeat = back.clone();
    repeat.args.push(arg.id);
    let term = Terminator::Cond {
        pred: cmp.id,
        yes: repeat,
        no: exit.clone(),
    };
    let body = &mut out.blocks[pos];
    body.args.push(arg);
    body.insts.push(Inst {
        op: Op::Cmp {
            kind: Cmp::Lt,
            signed: true,
            ftz: false,
        },
        args: vec![counter, arg.id],
        results: vec![cmp],
    });
    body.term = term;
    let Terminator::Branch(edge) = &mut out.blocks[pos - 1].term else {
        return None;
    };
    edge.args.push(bound);
    let (_, step) = super::stream::counted(&out, pos)?;
    if (limit as i32) <= 0 || !limit.is_multiple_of(step) {
        return None;
    }
    out.verify().ok()?;
    Some(out)
}

fn prefix(k: &Kernel, params: &BTreeMap<u64, u32>) -> Option<Kernel> {
    let mut facts = Facts::default();
    let mut rename = BTreeMap::new();
    let mut insts = Vec::new();
    let mut single = false;
    let mut expanded = None;
    for (p, b) in k.blocks.iter().enumerate() {
        let straight = expanded.take();
        let b = straight.as_ref().unwrap_or(b);
        let id = |v: &ValueId| rename.get(v).copied().unwrap_or(*v);
        for mut i in b.insts.clone() {
            for arg in &mut i.args {
                *arg = id(arg);
            }
            facts.observe(&i, params, None);
            insts.push(i);
        }
        let mut term = b.term.clone();
        let substitute = |e: &mut Edge| {
            for v in &mut e.args {
                *v = id(v)
            }
        };
        match &mut term {
            Terminator::Branch(e) => substitute(e),
            Terminator::Cond { pred, yes, no } => {
                *pred = id(pred);
                substitute(yes);
                substitute(no);
            }
            _ => {}
        }
        if let Some(edge) = facts.edge(&term) {
            if edge.target.0 != p + 1 {
                return None;
            }
            // A scalar bound and zero initial counter make every lane take
            // exactly the same number of iterations. Remove both the guard
            // and the remainder loop only when the trip count is exact.
            if cfg!(feature = "o3-pipeline")
                && !single
                && let Some((bound, _)) = super::stream::counted(k, p + 1)
                && let Some(n) = facts.bits(id(&bound))
                && let Some(body) = super::stream::expand(k, p + 1, n as u32)
            {
                expanded = Some(body);
                single = true;
            } else if cfg!(feature = "o3-uniform")
                && p + 3 == k.blocks.len()
                && k.blocks[p + 2].term == Terminator::Return
                && let Some((bound, _)) = super::stream::counted(k, p + 1)
                && let Some(n) = facts.bits(id(&bound))
                && let Some(mut out) = super::stream::version(k, Some((p + 1, n as u32)))
            {
                out.blocks.drain(..p);
                let mut init = edge.clone();
                init.target.0 = 1;
                out.blocks[0] = Block {
                    args: Vec::new(),
                    insts,
                    term: Terminator::Branch(init),
                };
                let Terminator::Cond { yes, no, .. } = &mut out.blocks[1].term else {
                    return None;
                };
                yes.target.0 = 1;
                no.target.0 = 2;
                out.verify().ok()?;
                return Some(out);
            }
            single |= edges(&term).iter().any(|e| e.target.0 == p);
            let block = expanded.as_ref().unwrap_or(&k.blocks[p + 1]);
            for (arg, &v) in block.args.iter().zip(&edge.args) {
                rename.insert(arg.id, v);
            }
            continue;
        }
        if !single {
            return None;
        }
        let mut out = k.clone();
        out.blocks.drain(..p);
        out.blocks[0] = Block {
            args: Vec::new(),
            insts,
            term,
        };
        for (j, block) in out.blocks.iter_mut().enumerate() {
            let shift = |e: &mut Edge| {
                e.target.0 = e.target.0.checked_sub(p)?;
                (e.target.0 > j).then_some(())
            };
            match &mut block.term {
                Terminator::Branch(e) => shift(e)?,
                Terminator::Cond { yes, no, .. } => {
                    shift(yes)?;
                    shift(no)?;
                }
                _ => {}
            }
        }
        out.verify().ok()?;
        return Some(out);
    }
    None
}

// On this forward CFG one reverse walk finds every operand that can
// affect control. Avoid re-evaluating the unrolled arithmetic per lane.
fn control_slice(k: &Kernel) -> Vec<Vec<&Inst>> {
    let mut needed = BTreeSet::new();
    let mut slice = vec![vec![]; k.blocks.len()];
    for (p, b) in k.blocks.iter().enumerate().rev() {
        if let Terminator::Cond { pred, .. } = b.term {
            needed.insert(pred);
        }
        for edge in edges(&b.term) {
            for (dst, &src) in k.blocks[edge.target.0].args.iter().zip(&edge.args) {
                if needed.contains(&dst.id) {
                    needed.insert(src);
                }
            }
        }
        for inst in b.insts.iter().rev() {
            if inst.results.iter().any(|d| needed.contains(&d.id)) {
                needed.extend(inst.args.iter().copied());
                slice[p].push(inst);
            }
        }
        slice[p].reverse();
    }
    slice
}

// Enumerate only thread indices, never user data. All decisions must be
// known for all lanes and the prefix pass has excluded every backedge.
fn full_blocks(k: &Kernel, params: &BTreeMap<u64, u32>, width: u32) -> Option<Vec<bool>> {
    if width == 0 || width > 1024 || !width.is_multiple_of(32) {
        return None;
    }
    if k.blocks.len() == 1 {
        return Some(vec![true]);
    }
    let slice = control_slice(k);
    let mut counts = vec![0u32; k.blocks.len()];
    let mut full = vec![true; k.blocks.len()];
    for x in 0..width {
        let mut facts = Facts::default();
        let mut p = 0;
        loop {
            let b = &k.blocks[p];
            counts[p] += 1;
            for i in &slice[p] {
                facts.observe(i, params, Some(x));
            }
            if b.term == Terminator::Return {
                break;
            }
            let edge = facts.edge(&b.term)?;
            p = edge.target.0;
            for (&src, dst) in edge.args.iter().zip(&k.blocks[p].args) {
                if let Some(v) = facts.0.get(&src).copied() {
                    facts.0.insert(dst.id, v);
                }
            }
        }
        if x % 32 == 31 {
            for (all, n) in full.iter_mut().zip(&mut counts) {
                *all &= *n == 0 || *n == 32;
                *n = 0;
            }
        }
    }
    Some(full)
}

pub(super) fn specialize(k: &Kernel, bytes: &[u8], width: u32) -> Option<(Kernel, Vec<bool>)> {
    if k.blocks.len() > 64 || k.blocks.iter().map(|b| b.insts.len()).sum::<usize>() > 1024 {
        return None;
    }
    let mut params = BTreeMap::new();
    for p in &k.params {
        if p.ty == Type::I32 && p.size == 4 {
            let start = usize::try_from(p.offset).ok()?;
            params.insert(
                p.offset,
                u32::from_le_bytes(bytes.get(start..start.checked_add(4)?)?.try_into().ok()?),
            );
        }
    }
    let counted = if cfg!(feature = "o3-loops") {
        counted_prefix(k, &params)
    } else {
        None
    };
    let k = counted.as_ref().unwrap_or(k);
    // A cooperative loop already contains an unrolled tile. Its only
    // branch tests a zero-based induction variable against a scalar.
    // A whole number of physical warps therefore participates throughout.
    if cfg!(feature = "o3-tile")
        && width > 0
        && width.is_multiple_of(32)
        && uniform_loop(k)
        && k.blocks[2].term == Terminator::Return
        && k.blocks[1]
            .insts
            .iter()
            .any(|i| matches!(i.op, Op::Shuffle(_)))
        && let Some((bound, step)) = super::stream::counted(k, 1)
    {
        let mut facts = Facts::default();
        for i in &k.blocks[0].insts {
            facts.observe(i, &params, None);
        }
        if let Some(n) = facts.bits(bound)
            && (n as i32) > 0
            && (n as u32).is_multiple_of(step)
        {
            if cfg!(feature = "o3-pair")
                && n == u64::from(step)
                && let Some(single) = prefix(k, &params)
                && single.blocks.len() == 1
            {
                return Some((single, vec![true]));
            }
            return Some((k.clone(), vec![true; 3]));
        }
    }
    // A forward-only shuffle kernel also benefits from proving which
    // blocks have full participation. Never enumerate a cyclic CFG.
    let kernel = if k
        .blocks
        .iter()
        .enumerate()
        .any(|(i, b)| edges(&b.term).iter().any(|e| e.target.0 == i))
    {
        prefix(k, &params)?
    } else if cfg!(feature = "o3-compact")
        && k.blocks
            .iter()
            .enumerate()
            .all(|(i, b)| edges(&b.term).iter().all(|e| e.target.0 > i))
        && k.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, Op::Shuffle(_)))
    {
        k.clone()
    } else {
        return None;
    };
    if uniform_loop(&kernel) {
        // The backedge is uniform, but a final physical warp may be partial.
        return Some((kernel, vec![false; 3]));
    }
    let full = full_blocks(&kernel, &params, width)?;
    Some((kernel, full))
}

pub(super) fn uniform_loop(k: &Kernel) -> bool {
    k.blocks.len() == 3 && matches!(&k.blocks[1].term,Terminator::Cond{yes,..} if yes.target.0==1)
}

// A forward conditional can open one hardware mask until its join, as
// long as no branch crosses another region. Trivial block parameters
// become direct SSA references and use the emitter's pinned registers.
pub(super) fn structured(k: &Kernel) -> Option<Kernel> {
    let mut out = k.clone();
    let mut rename = BTreeMap::new();
    let mut ends = Vec::new();
    for (p, b) in out.blocks.iter_mut().enumerate() {
        while ends.last() == Some(&p) {
            ends.pop();
        }
        b.args.clear();
        let id = |v: &ValueId| rename.get(v).copied().unwrap_or(*v);
        for inst in &mut b.insts {
            for arg in &mut inst.args {
                *arg = id(arg);
            }
        }
        match &mut b.term {
            Terminator::Branch(e) if e.target.0 == p + 1 => {}
            Terminator::Return if p + 1 == k.blocks.len() && ends.is_empty() => {}
            Terminator::Cond { pred, yes, no }
                if (no.target.0 == p + 1 && yes.target.0 > p + 1)
                    || (cfg!(feature = "o3-loops")
                        && yes.target.0 == p + 1
                        && no.target.0 > p + 1) =>
            {
                *pred = id(pred);
                let join = yes.target.0.max(no.target.0);
                if ends.last().is_some_and(|&end| join > end) {
                    return None;
                }
                ends.push(join);
            }
            _ => return None,
        }
        let mut promote = |edge: &mut Edge| {
            for (arg, d) in edge.args.drain(..).zip(&k.blocks[edge.target.0].args) {
                let v = rename.get(&arg).copied().unwrap_or(arg);
                if rename.insert(d.id, v).is_some_and(|old| old != v) {
                    return None;
                }
            }
            Some(())
        };
        match &mut b.term {
            Terminator::Branch(e) => promote(e)?,
            Terminator::Cond { yes, no, .. } => {
                promote(yes)?;
                promote(no)?;
            }
            _ => {}
        }
    }
    out.verify().ok()?;
    Some(out)
}

#[test]
fn known_cmp_requires_two_word_facts() {
    let a = ValueId(0);
    let b = ValueId(1);
    let mut facts = Facts::default();
    facts.0.insert(a, Known::Bits(0x8000_0000));
    let dst = Def::new(2, Type::PRED);
    for signed in [true, false] {
        let cmp = Inst {
            op: Op::Cmp {
                kind: Cmp::Lt,
                signed,
                ftz: false,
            },
            args: vec![a, b],
            results: vec![dst],
        };
        for unknown in [Known::Wide(1), Known::Param(1)] {
            facts.0.insert(b, unknown);
            assert!(facts.eval(&cmp, dst, &BTreeMap::new(), None).is_none());
        }
        facts.0.insert(b, Known::Bits(1));
        facts.observe(&cmp, &BTreeMap::new(), None);
        assert_eq!(facts.bits(dst.id), Some(u64::from(signed)));
    }
}
