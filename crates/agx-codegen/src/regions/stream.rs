// SPDX-License-Identifier: MIT OR Apache-2.0
//! Version a self-loop over relaxed global loads. Only take the widened
//! path when the signed, zero-based iteration space contains whole groups.
use super::{
    Alu, Cmp, Edge, Float, Inst, Kernel, Op, Ordering, Scalar, Space, Terminator, Type, ValueId,
    term_inputs,
};
use kir::ir::{Block, BlockId, Def};
use std::collections::{BTreeMap, BTreeSet};

fn defs(b: &Block) -> impl Iterator<Item = &Def> {
    b.args.iter().chain(b.insts.iter().flat_map(|i| &i.results))
}

fn find(b: &Block, id: ValueId) -> Option<&Inst> {
    b.insts
        .iter()
        .find(|i| i.results.len() == 1 && i.results[0].id == id)
}

fn argument(b: &Block, id: ValueId) -> Option<usize> {
    b.args.iter().position(|a| a.id == id && a.ty == Type::I32)
}

pub(super) fn counted(k: &Kernel, pos: usize) -> Option<(ValueId, u32)> {
    let b = &k.blocks[pos];
    let prev = &k.blocks[pos - 1];
    let Terminator::Branch(entry) = &prev.term else {
        return None;
    };
    let Terminator::Cond { pred, yes, no } = &b.term else {
        return None;
    };
    if entry.target.0 != pos || yes.target.0 != pos || no.target.0 <= pos {
        return None;
    }
    let test = find(b, *pred)?;
    if !matches!(
        test.op,
        Op::Cmp {
            kind: Cmp::Lt,
            signed: true,
            ftz: false
        }
    ) {
        return None;
    }
    let bound = argument(b, test.args[1])?;
    if yes.args[bound] != test.args[1] {
        return None;
    }
    let inc = find(b, test.args[0])?;
    if !matches!(inc.op, Op::Alu { kind: Alu::Add, .. }) {
        return None;
    }
    let counter = argument(b, inc.args[0])?;
    if yes.args[counter] != test.args[0] || find(prev, entry.args[counter])?.op != Op::Const(0) {
        return None;
    }
    let Op::Const(step) = find(b, inc.args[1])?.op else {
        return None;
    };
    let step = u32::try_from(step).ok()?;
    step.is_power_of_two().then_some((entry.args[bound], step))
}

fn load_count(b: &Block, expand: bool) -> Option<usize> {
    let pairs = cfg!(feature = "o3-pair") && expand;
    let mut count = 0;
    for i in &b.insts {
        match i.op {
            Op::Alu {
                kind: Alu::Add | Alu::Mul | Alu::Fma,
                float,
                ..
            } if float == Float::default() => {}
            Op::Const(_) | Op::Cmp { .. } | Op::Convert { .. } | Op::Address => {}
            Op::Extract(_) | Op::Bitcast | Op::Select | Op::Shuffle(kir::ir::Shuffle::Bfly)
                if pairs => {}
            Op::Load(m)
                if m.order == Ordering::Relaxed
                    && (i.results[0].ty == Type::Scalar(Scalar::F32)
                        || (pairs && i.results[0].ty == Type::Vector(2, Scalar::F32)))
                    && find(b, i.args[0])?.results[0].ty == Type::Ptr(Space::Global) =>
            {
                count += 1
            }
            _ => return None,
        }
    }
    (1..=8).contains(&count).then_some(count)
}

// Keep all reductions in their original order. If an address or control
// operand depends on an accumulator, leave the loop untouched.
fn widen(b: &Block, factor: usize, group: usize, next: &mut u32) -> Option<Block> {
    let Terminator::Cond { pred, yes, no } = &b.term else {
        return None;
    };
    let mut map = BTreeMap::new();
    let mut fresh = |d: &Def| {
        let id = *next;
        *next += 1;
        Def::new(id, d.ty)
    };
    let args: Vec<_> = b.args.iter().map(&mut fresh).collect();
    let mut values: Vec<_> = args.iter().map(|d| d.id).collect();
    let mut body = Vec::new();
    let mut deferred = Vec::new();
    let prefetch = cfg!(feature = "o3-prefetch") && group == 8 && factor >= 24;
    let pairs = b
        .insts
        .iter()
        .any(|i| matches!(i.op, Op::Load(_)) && i.results[0].ty == Type::Vector(2, Scalar::F32));
    let interleave =
        cfg!(feature = "o3-interleave") && prefetch && !(cfg!(feature = "o3-packet") && pairs);
    let packet = if interleave { 1 } else { group };
    let ahead = if prefetch { 2 * group / packet } else { 1 };
    let mut queue = std::collections::VecDeque::new();
    let mut late = BTreeSet::new();
    let rename = |id: &ValueId, map: &BTreeMap<_, _>| map.get(id).copied().unwrap_or(*id);
    for iteration in 1..=factor {
        map.extend(b.args.iter().map(|a| a.id).zip(values));
        for i in &b.insts {
            // A literal stride needs just one register across all copies.
            if prefetch && iteration > 1 && matches!(i.op, Op::Const(_)) {
                continue;
            }
            let mut inst = i.clone();
            for a in &mut inst.args {
                *a = rename(a, &map);
            }
            for d in &mut inst.results {
                let def = fresh(d);
                map.insert(d.id, def.id);
                *d = def;
            }
            if (matches!(i.op, Op::Alu { .. }) && i.results[0].ty == Type::Scalar(Scalar::F32))
                || matches!(
                    i.op,
                    Op::Extract(_) | Op::Bitcast | Op::Select | Op::Shuffle(_)
                )
            {
                late.extend(inst.results.iter().map(|d| d.id));
                deferred.push(inst);
            } else if inst.args.iter().any(|a| late.contains(a)) {
                return None;
            } else {
                body.push(inst);
            }
        }
        values = yes.args.iter().map(|v| rename(v, &map)).collect();
        // The prefetch schedule refills a retired slot before consuming
        // its results. Only two groups are ever pending on the device.
        if iteration.is_multiple_of(packet) {
            queue.push_back(std::mem::take(&mut deferred));
            if queue.len() > ahead {
                body.extend(queue.pop_front()?);
            }
        }
    }
    if late.is_empty() {
        return None;
    }
    body.extend(queue.into_iter().flatten());
    body.extend(deferred);
    Some(Block {
        args,
        insts: body,
        term: Terminator::Cond {
            pred: rename(pred, &map),
            yes: Edge {
                target: yes.target,
                args: values,
            },
            no: Edge {
                target: no.target,
                args: no.args.iter().map(|v| rename(v, &map)).collect(),
            },
        },
    })
}

fn duplicate(k: &Kernel, pos: usize, factor: usize, group: usize) -> Option<(Block, u32)> {
    let b = &k.blocks[pos];
    let ids: BTreeSet<_> = defs(b).map(|d| d.id).collect();
    for (j, other) in k.blocks.iter().enumerate() {
        if j != pos
            && other
                .insts
                .iter()
                .flat_map(|i| i.args.iter().copied())
                .chain(term_inputs(&other.term))
                .any(|v| ids.contains(&v))
        {
            return None;
        }
    }
    let mut next = k
        .blocks
        .iter()
        .flat_map(defs)
        .map(|d| d.id.0)
        .max()?
        .checked_add(1)?;
    next.checked_add((defs(b).count() * factor + 8).try_into().ok()?)?;
    Some((widen(b, factor, group, &mut next)?, next))
}

// Bound code growth independently of user-provided trip counts. The
// counter starts at zero and the exact positive bound fits signed i32,
// so every intermediate increment is representable.
pub(super) fn expand(k: &Kernel, pos: usize, n: u32) -> Option<Block> {
    let (_, step) = counted(k, pos)?;
    if (n as i32) <= 0 || !n.is_multiple_of(step) {
        return None;
    }
    let trips = (n / step) as usize;
    let b = &k.blocks[pos];
    if !(2..=128).contains(&trips) || b.insts.len() * trips > 8192 {
        return None;
    }
    let loads = load_count(b, true)?;
    // Keep multi-stream loops compact. Full expansion of even a 128-step
    // dot product with five streams creates a 26 KiB straight-line shader.
    if cfg!(feature = "o3-compact") && loads > 1 {
        return None;
    }
    let (mut block, next) = duplicate(k, pos, trips, 8 / loads)?;
    let Terminator::Cond { no, .. } = block.term else {
        return None;
    };
    if no.target.0 != pos + 1 {
        return None;
    }
    // Drop dead increments and comparisons, but preserve every load.
    let mut live: BTreeSet<_> = no.args.iter().copied().collect();
    block.insts.reverse();
    block.insts.retain(|i| {
        let keep = matches!(i.op, Op::Load(_)) || i.results.iter().any(|d| live.contains(&d.id));
        if keep {
            live.extend(&i.args);
        }
        keep
    });
    block.insts.reverse();
    block.term = Terminator::Branch(no);
    if cfg!(feature = "o3-stride") && trips >= 24 {
        split_stride(&mut block, step, next);
    }
    Some(block)
}

// Break the dependence between adjacent address calculations. For wrapping
// i32 addition an index advanced eight times equals index + 8 * stride.
fn split_stride(block: &mut Block, step: u32, next: u32) {
    let Some(stride) = block.insts.iter().find_map(|i| {
        (i.op == Op::Const(u64::from(step)) && i.results[0].ty == Type::I32)
            .then(|| i.results[0].id)
    }) else {
        return;
    };
    let wide = Def::new(next, Type::I32);
    let mut previous = BTreeMap::new();
    let mut changed = false;
    for inst in &mut block.insts {
        if matches!(inst.op, Op::Alu { kind: Alu::Add, .. })
            && inst.results[0].ty == Type::I32
            && inst.args[1] == stride
        {
            previous.insert(inst.results[0].id, inst.args[0]);
            if let Some(base) = (0..7).try_fold(inst.args[0], |v, _| previous.get(&v).copied()) {
                inst.args = vec![base, wide.id];
                changed = true;
            }
        }
    }
    if changed {
        block.insts.insert(
            0,
            Inst {
                op: Op::Const(u64::from(step.wrapping_mul(8))),
                args: vec![],
                results: vec![wide],
            },
        );
    }
}

pub(super) fn version(k: &Kernel, known: Option<(usize, u32)>) -> Option<Kernel> {
    let pos = match known {
        Some((pos, _)) => pos,
        None => (1..k.blocks.len()).find(|&p| counted(k, p).is_some())?,
    };
    let (bound, step) = counted(k, pos)?;
    let b = &k.blocks[pos];
    let loads = load_count(b, false)?;
    let capacity = if cfg!(feature = "o3-window") || (cfg!(feature = "o3-wide") && loads > 4) {
        16
    } else {
        8
    };
    let mut factor = 1 << (capacity / loads).ilog2();
    // Keep the backedge but overlap multiple packets within a known
    // trip count. Never round up or issue a load past the final element.
    let (group, budget) = if cfg!(feature = "o3-strip")
        && loads > 1
        && let Some((_, n)) = known
        && (n as i32) > 0
    {
        // Limit instruction footprint independently of the two eight-load
        // hardware slots. Earlier packets drain before those slots refill.
        while factor * 2 * loads <= 48
            && b.insts.len() * factor * 2 <= 768
            && (n / step).is_multiple_of((factor * 2) as u32)
        {
            factor *= 2;
        }
        (8 / loads, 768)
    } else {
        (factor, 384)
    };
    let span = step.checked_mul(factor as u32)?;
    if span > i32::MAX as u32 || b.insts.len() * factor > budget {
        return None;
    }
    if let Some((_, n)) = known
        && ((n as i32) <= 0 || !n.is_multiple_of(span))
    {
        return None;
    }
    let (fast, mut next) = duplicate(k, pos, factor, group)?;
    let mut out = k.clone();
    if factor == 1 || known.is_some() {
        out.blocks[pos] = fast;
    } else {
        out.blocks.insert(pos, fast);
        for (j, block) in out.blocks.iter_mut().enumerate() {
            let fix = |e: &mut Edge| {
                if e.target.0 > pos || (e.target.0 == pos && j != pos) {
                    e.target.0 += 1;
                }
            };
            match &mut block.term {
                Terminator::Branch(e) => fix(e),
                Terminator::Cond { yes, no, .. } => {
                    fix(yes);
                    fix(no);
                }
                _ => {}
            }
        }
        let prev = &mut out.blocks[pos - 1];
        let Terminator::Branch(entry) = prev.term.clone() else {
            return None;
        };
        let mut emit = |ty, op, args| {
            let d = Def::new(next, ty);
            next += 1;
            prev.insts.push(Inst {
                results: vec![d],
                op,
                args,
            });
            d.id
        };
        let zero = emit(Type::I32, Op::Const(0), vec![]);
        let mask = emit(Type::I32, Op::Const(u64::from(span - 1)), vec![]);
        let rem = emit(
            Type::I32,
            Op::Alu {
                kind: Alu::And,
                signed: false,
                signed_rhs: false,
                float: Float::default(),
            },
            vec![bound, mask],
        );
        let aligned = emit(
            Type::PRED,
            Op::Cmp {
                kind: Cmp::Eq,
                signed: false,
                ftz: false,
            },
            vec![rem, zero],
        );
        let n = emit(Type::I32, Op::Select, vec![aligned, bound, zero]);
        let pred = emit(
            Type::PRED,
            Op::Cmp {
                kind: Cmp::Gt,
                signed: true,
                ftz: false,
            },
            vec![n, zero],
        );
        prev.term = Terminator::Cond {
            pred,
            yes: Edge {
                target: BlockId(pos),
                args: entry.args.clone(),
            },
            no: entry,
        };
    }
    out.verify().ok()?;
    Some(out)
}
