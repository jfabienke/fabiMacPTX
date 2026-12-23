// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonicalize verified launches independently of source syntax.
pub(crate) mod rows;
use super::Binding;
use kir::ir::{
    Alu, Block, BlockId, Cmp, Edge, Inst, Kernel, Op, Space, Special, Terminator, Type, ValueId,
};

fn definition(block: &Block, id: ValueId) -> Option<&Inst> {
    block
        .insts
        .iter()
        .find(|i| matches!(&i.results[..], [d] if d.id == id))
}

fn global_x(head: &Block, id: ValueId) -> Option<()> {
    let mad = definition(head, id)?;
    if !matches!(mad.op, Op::Alu { kind: Alu::Mad, .. }) || mad.results[0].ty != Type::I32 {
        return None;
    }
    let special = |v| match definition(head, v)?.op {
        Op::Special(s) => Some(s),
        _ => None,
    };
    let [a, b, t] = *mad.args.as_slice() else {
        return None;
    };
    use Special::{CtaidX, NtidX, TidX};
    matches!(
        (special(a)?, special(b)?, special(t)?),
        (CtaidX, NtidX, TidX) | (NtidX, CtaidX, TidX)
    )
    .then_some(())
}

fn parameter(k: &Kernel, head: &Block, load: &Inst) -> Option<usize> {
    let ptr = definition(head, *load.args.first()?)?;
    let ty = load.results[0].ty;
    let size = match ty {
        Type::I64 => 8,
        Type::I32 | Type::Scalar(kir::ir::Scalar::F32) => 4,
        _ => return None,
    };
    if load.op != Op::Load(Default::default())
        || ptr.op != Op::Address
        || ptr.results[0].ty != Type::Ptr(Space::Param)
    {
        return None;
    }
    let Op::Const(offset) = definition(head, ptr.args[0])?.op else {
        return None;
    };
    if !offset.is_multiple_of(size)
        || !k
            .params
            .iter()
            .any(|p| p.offset == offset && p.ty == ty && p.size == size as usize)
    {
        return None;
    }
    usize::try_from(offset).ok()
}

// The straight-line backend represents global word addresses as a uniform
// base and a scaled i32 index. Do not route arbitrary wide arithmetic or
// memory with stronger ordering through this specialization.
fn word_accesses(
    k: &Kernel,
    head: &Block,
    body: &Block,
    work: &Edge,
    index: ValueId,
) -> Option<()> {
    use std::collections::BTreeMap;
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Kind {
        Base,
        Index,
        Four,
        Offset,
        Address,
        Pointer,
        Scalar,
    }
    use Kind::{Address, Base, Four, Index, Offset, Pointer, Scalar};
    let mut values = BTreeMap::new();
    for i in &head.insts {
        let [d] = i.results[..] else { return None };
        match i.op {
            Op::Const(_)
            | Op::Address
            | Op::Special(Special::TidX | Special::NtidX | Special::CtaidX)
            | Op::Cmp { .. } => {}
            Op::Alu { .. } if d.id == index => {
                values.insert(d.id, Index);
            }
            Op::Load(_) => {
                parameter(k, head, i)?;
                values.insert(d.id, if d.ty == Type::I64 { Base } else { Scalar });
            }
            _ => return None,
        }
    }
    for (arg, src) in body.args.iter().zip(&work.args) {
        values.insert(arg.id, *values.get(src)?);
    }
    for i in &body.insts {
        let arg = |p: usize| values.get(i.args.get(p)?).copied();
        let ty = i.results.first().map(|d| d.ty);
        let kind = match i.op {
            Op::Const(4) if matches!(ty, Some(Type::I32 | Type::I64)) => Four,
            Op::Convert { .. } if ty == Some(Type::I64) && matches!(arg(0)?, Index | Four) => {
                arg(0)?
            }
            Op::Address if ty == Some(Type::Ptr(Space::Generic)) && arg(0)? == Base => Base,
            Op::SpaceCast if ty == Some(Type::Ptr(Space::Global)) && arg(0)? == Base => Base,
            Op::AddrBits if arg(0)? == Base => Base,
            Op::Alu { kind: Alu::Mul, .. }
                if ty == Some(Type::I64) && arg(0)? == Index && arg(1)? == Four =>
            {
                Offset
            }
            Op::Alu { kind: Alu::Add, .. }
                if ty == Some(Type::I64) && arg(0)? == Base && arg(1)? == Offset =>
            {
                Address
            }
            Op::Address if ty == Some(Type::Ptr(Space::Global)) && arg(0)? == Address => Pointer,
            Op::Load(m) if m == Default::default() && arg(0)? == Pointer => Scalar,
            Op::Store(m) if m == Default::default() && arg(0)? == Pointer && arg(1)? == Scalar => {
                continue;
            }
            Op::Const(_) | Op::Alu { .. }
                if matches!(ty, Some(Type::I32 | Type::Scalar(kir::ir::Scalar::F32))) =>
            {
                Scalar
            }
            _ => return None,
        };
        values.insert(i.results[0].id, kind);
    }
    Some(())
}

// Put adjacent independent relaxed reads in their consumer's operand order.
// Only move their private address instructions with them. Never commute an FP op.
fn order_reads(body: &mut Block) {
    for (p, seq) in body.insts.windows(5).enumerate() {
        let [pa, a, pb, b, use_site] = seq else {
            continue;
        };
        let read = |ptr: &Inst, load: &Inst| {
            ptr.op == Op::Address
                && ptr.results[0].ty == Type::Ptr(Space::Global)
                && load.op == Op::Load(Default::default())
                && load.args[0] == ptr.results[0].id
        };
        if read(pa, a)
            && read(pb, b)
            && matches!(use_site.op, Op::Alu { .. })
            && use_site.args == [b.results[0].id, a.results[0].id]
            && !pb.args.contains(&a.results[0].id)
            && !pb.args.contains(&pa.results[0].id)
        {
            body.insts[p..p + 4].rotate_left(2);
            break;
        }
    }
}

fn order_index(head: &mut Block, index: ValueId) {
    // Normalize the commutative factors of the integer MAD, including the
    // order of the adjacent special-register reads used by allocation.
    for (p, seq) in head.insts.windows(2).enumerate() {
        if seq[0].op == Op::Special(Special::NtidX) && seq[1].op == Op::Special(Special::CtaidX) {
            head.insts.swap(p, p + 1);
            break;
        }
    }
    let Some(mad) = definition(head, index) else {
        return;
    };
    if definition(head, mad.args[0]).is_some_and(|i| i.op == Op::Special(Special::NtidX))
        && let Some(mad) = head
            .insts
            .iter_mut()
            .find(|i| i.results.first().is_some_and(|d| d.id == index))
    {
        mad.args.swap(0, 1);
    }
}

// A single entry guard, one fallthrough body and an empty return. PTX may
// have an extra empty entry and carry values to the body as SSA arguments.
pub(super) fn pointwise(k: &Kernel, case: &Binding) -> Option<Kernel> {
    let (pos, head, body, exit) = match k.blocks.as_slice() {
        [h, b, e] => (0, h, b, e),
        [p, h, b, e]
            if p.insts.is_empty()
                && matches!(&p.term,
            Terminator::Branch(edge) if edge.target.0 == 1 && edge.args.is_empty()) =>
        {
            (1, h, b, e)
        }
        _ => return None,
    };
    let Terminator::Cond { pred, yes, no } = &head.term else {
        return None;
    };
    if !exit.insts.is_empty()
        || !exit.args.is_empty()
        || exit.term != Terminator::Return
        || !matches!(&body.term, Terminator::Branch(edge) if edge.target.0 == pos + 2)
        || head.insts.len() > 128
        || body.insts.len() > 512
        || k.layout.shared != 0
        || k.layout.local != 0
        || !k.data.is_empty()
        || case.params.len() != k.layout.param
    {
        return None;
    }
    k.verify().ok()?;
    let cmp = head.insts.last()?;
    let Op::Cmp {
        kind, ftz: false, ..
    } = cmp.op
    else {
        return None;
    };
    if cmp.results[0].id != *pred || body.insts.iter().any(|i| i.args.contains(pred)) {
        return None;
    }
    let [a, b] = *cmp.args.as_slice() else {
        return None;
    };
    let (index, bound, work, done) = match kind {
        Cmp::Ge => (a, b, no, yes),
        Cmp::Le => (b, a, no, yes),
        Cmp::Lt => (a, b, yes, no),
        Cmp::Gt => (b, a, yes, no),
        _ => return None,
    };
    if work.target.0 != pos + 1 || done.target.0 != pos + 2 || work.args.contains(pred) {
        return None;
    }
    global_x(head, index)?;
    let load = definition(head, bound)?;
    if load.results[0].ty != Type::I32 {
        return None;
    }
    let offset = parameter(k, head, load)?;
    let n = u32::from_le_bytes(
        case.params
            .get(offset..offset.checked_add(4)?)?
            .try_into()
            .ok()?,
    );
    let [groups, 1, 1] = case.launch.grid else {
        return None;
    };
    let [width, 1, 1] = case.launch.block else {
        return None;
    };
    let lanes = groups.checked_mul(width)?;
    // Both sides must be nonnegative i32s before using G13's signed branch.
    // The full launch and packed parameters participate in the code cache key.
    if lanes == 0 || width > 1024 || lanes - 1 > i32::MAX as u32 || n > i32::MAX as u32 {
        return None;
    }

    word_accesses(k, head, body, work, index)?;
    let mut out = k.clone();
    if pos == 1 {
        out.blocks.remove(0);
    }
    let [head, body, _] = out.blocks.as_mut_slice() else {
        return None;
    };
    order_index(head, index);
    order_reads(body);
    let fallthrough = Edge {
        target: BlockId(1),
        args: work.args.clone(),
    };
    let stop = Edge {
        target: BlockId(2),
        args: Vec::new(),
    };
    body.term = Terminator::Branch(stop.clone());
    if lanes <= n {
        head.insts.pop();
        head.term = Terminator::Branch(fallthrough);
    } else {
        let cmp = head.insts.last_mut()?;
        cmp.op = Op::Cmp {
            kind: Cmp::Ge,
            signed: true,
            ftz: false,
        };
        cmp.args = vec![index, bound];
        head.term = Terminator::Cond {
            pred: *pred,
            yes: stop,
            no: fallthrough,
        };
    }
    Some(out)
}
