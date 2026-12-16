// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonicalize single-block SSA loops before register allocation. AIR
//! frequently lays out the exit before the body, even for a do-while loop.
use super::{
    Alu, Cmp, Edge, Float, Inst, Kernel, Op, Scalar, Terminator, Type, ValueId, edges, term_inputs,
};
use kir::ir::{Block, Def};
use std::collections::{BTreeMap, BTreeSet};

fn visit_edges(t: &mut Terminator, mut f: impl FnMut(&mut Edge)) {
    match t {
        Terminator::Branch(e) => f(e),
        Terminator::Cond { yes, no, .. } => {
            f(yes);
            f(no);
        }
        _ => {}
    }
}

fn incoming(k: &Kernel, target: usize) -> usize {
    k.blocks
        .iter()
        .flat_map(|b| edges(&b.term))
        .filter(|e| e.target.0 == target)
        .count()
}

// Move the body immediately before its exit. A loop with a single entry
// executes to completion before its exit, even with divergent lane counts.
fn order(k: &mut Kernel) -> bool {
    let mut changed = false;
    for pos in 2..k.blocks.len() {
        let Terminator::Cond { yes, no, .. } = &k.blocks[pos].term else {
            continue;
        };
        let exit = pos - 1;
        if !((yes.target.0 == pos && no.target.0 == exit)
            || (yes.target.0 == exit && no.target.0 == pos))
            || incoming(k, pos) != 2
            || !k.blocks[..pos - 1]
                .iter()
                .any(|b| edges(&b.term).iter().any(|e| e.target.0 == pos))
        {
            continue;
        }
        k.blocks.swap(exit, pos);
        for b in &mut k.blocks {
            visit_edges(&mut b.term, |e| {
                if e.target.0 == pos {
                    e.target.0 = exit;
                } else if e.target.0 == exit {
                    e.target.0 = pos;
                }
            });
        }
        changed = true;
    }
    changed
}

fn merge(k: &mut Kernel, pos: usize) {
    let tail = k.blocks.remove(pos);
    let head = &mut k.blocks[pos - 1];
    head.insts.extend(tail.insts);
    head.term = tail.term;
    for b in &mut k.blocks {
        visit_edges(&mut b.term, |e| {
            if e.target.0 > pos {
                e.target.0 -= 1;
            }
        });
    }
}

fn constant(d: Def, v: u64) -> Option<u32> {
    match d.ty {
        Type::I32 => Some(v as u32),
        Type::Scalar(Scalar::I16) => Some(u32::from(v as u16)),
        _ => None,
    }
}

// Evaluate only unsigned integer control. Keep the hardware's FP order,
// masks, and all shuffle results, including the validity predicate.
fn fold(i: &Inst, bits: &BTreeMap<ValueId, u32>) -> Option<u32> {
    let [d] = i.results[..] else { return None };
    let get = |n: usize| bits.get(&i.args[n]).copied();
    match i.op {
        Op::Const(v) => constant(d, v),
        Op::Convert {
            from_signed: false,
            to_signed: false,
            integral: false,
            float,
        } if d.ty == Type::I32 && float == Float::default() => get(0),
        Op::Alu {
            kind,
            signed: false,
            float,
            ..
        } if float == Float::default() => {
            let a = get(0)?;
            let v = match kind {
                Alu::Add => a.wrapping_add(get(1)?),
                Alu::Shr => a.checked_shr(get(1)?).unwrap_or(0),
                _ => return None,
            };
            constant(d, u64::from(v))
        }
        Op::Cmp {
            kind,
            signed: false,
            ftz: false,
        } => Some(u32::from(match kind {
            Cmp::Eq => get(0)? == get(1)?,
            Cmp::Ne => get(0)? != get(1)?,
            Cmp::Lt => get(0)? < get(1)?,
            Cmp::Gt => get(0)? > get(1)?,
            _ => return None,
        })),
        _ => None,
    }
}

fn expand(k: &mut Kernel, pos: usize, next: &mut u32) -> Option<()> {
    let b = &k.blocks[pos];
    let prev = &k.blocks[pos - 1];
    let Terminator::Branch(entry) = &prev.term else {
        return None;
    };
    let Terminator::Cond { pred, yes, no } = &b.term else {
        return None;
    };
    if entry.target.0 != pos
        || incoming(k, pos) != 2
        || (yes.target.0 == pos) == (no.target.0 == pos)
        || !b.insts.iter().all(|i| {
            matches!(
                i.op,
                Op::Const(_)
                    | Op::Alu {
                        kind: Alu::Add | Alu::Shr | Alu::Fma | Alu::Mul,
                        ..
                    }
                    | Op::Cmp { .. }
                    | Op::Bitcast
                    | Op::Convert { .. }
                    | Op::Shuffle(_)
            )
        })
    {
        return None;
    }
    let mut bits = BTreeMap::new();
    for i in &prev.insts {
        if let Op::Const(v) = i.op
            && let Some(n) = constant(i.results[0], v)
        {
            bits.insert(i.results[0].id, n);
        }
    }
    let mut values = entry.args.clone();
    let mut body = Vec::new();
    let mut names = BTreeMap::new();
    let rename = |id: &ValueId, map: &BTreeMap<_, _>| map.get(id).copied().unwrap_or(*id);
    for _ in 0..128 {
        if body.len() + b.insts.len() > 1024 {
            return None;
        }
        names.extend(b.args.iter().map(|d| d.id).zip(values));
        for inst in &b.insts {
            let mut i = inst.clone();
            for a in &mut i.args {
                *a = rename(a, &names);
            }
            for d in &mut i.results {
                let fresh = ValueId(*next);
                *next = next.checked_add(1)?;
                names.insert(d.id, fresh);
                d.id = fresh;
            }
            if let Some(v) = fold(&i, &bits) {
                bits.insert(i.results[0].id, v);
                i.op = Op::Const(u64::from(v));
                i.args.clear();
            }
            body.push(i);
        }
        let edge = if *bits.get(&rename(pred, &names))? != 0 {
            yes
        } else {
            no
        };
        values = edge.args.iter().map(|a| rename(a, &names)).collect();
        if edge.target.0 == pos {
            continue;
        }
        let exit = Terminator::Branch(Edge {
            target: edge.target,
            args: values,
        });
        // Dominating references outside the loop observe the *last*
        // iteration, including the incoming values of the last phi nodes.
        let mut used: BTreeSet<_> = term_inputs(&exit).into_iter().collect();
        for (index, block) in k.blocks.iter_mut().enumerate() {
            if index == pos {
                continue;
            }
            let mut fix = |arg: &mut ValueId| {
                if let Some(&v) = names.get(arg) {
                    *arg = v;
                    used.insert(v);
                }
            };
            for i in &mut block.insts {
                i.args.iter_mut().for_each(&mut fix);
            }
            if let Terminator::Cond { pred, .. } = &mut block.term {
                fix(pred);
            }
            visit_edges(&mut block.term, |e| e.args.iter_mut().for_each(&mut fix));
        }
        body.reverse();
        body.retain(|i| {
            let keep = !matches!(i.op, Op::Const(_)) || used.contains(&i.results[0].id);
            if keep {
                used.extend(i.args.iter().copied());
            }
            keep
        });
        body.reverse();
        k.blocks[pos] = Block {
            args: vec![],
            insts: body,
            term: exit,
        };
        merge(k, pos);
        return Some(());
    }
    None
}

pub(super) fn next_id(k: &Kernel) -> Option<u32> {
    k.blocks
        .iter()
        .flat_map(|b| b.args.iter().chain(b.insts.iter().flat_map(|i| &i.results)))
        .map(|d| d.id.0)
        .max()?
        .checked_add(1)
}

pub(super) fn normalize(k: &Kernel) -> Option<Kernel> {
    if k.blocks.len() > 64 || k.blocks.iter().map(|b| b.insts.len()).sum::<usize>() > 1024 {
        return None;
    }
    let has_loop = k.blocks.iter().enumerate().any(|(i, b)| {
        matches!(&b.term, Terminator::Cond { yes, no, .. }
            if yes.target.0 == i || no.target.0 == i)
    });
    if !has_loop {
        return None;
    }
    let mut out = k.clone();
    let mut next = next_id(k)?;
    let mut changed = order(&mut out);
    // Only self edges may remain backward. Never rotate nested loops.
    if out
        .blocks
        .iter()
        .enumerate()
        .any(|(p, b)| edges(&b.term).iter().any(|e| e.target.0 < p))
    {
        return None;
    }
    for p in (1..out.blocks.len()).rev() {
        if expand(&mut out, p, &mut next).is_some() {
            changed = true;
            while let Terminator::Branch(e) = &out.blocks[p - 1].term {
                if e.target.0 != p || !out.blocks[p].args.is_empty() || incoming(&out, p) != 1 {
                    break;
                }
                merge(&mut out, p);
            }
        }
    }
    if !changed {
        return None;
    }
    out.verify().ok()?;
    Some(out)
}
