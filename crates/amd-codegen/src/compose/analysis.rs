// SPDX-License-Identifier: MIT OR Apache-2.0
//! Closed, symbolic proof of one signed range guard and one elementwise store.
use kir::ir::{Alu, Cmp, Kernel, Op, Scalar, Space, Special, Terminator, Type, ValueId};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Map {
    pub a: usize,
    pub b: usize,
    pub out: usize,
    pub bound: usize,
    pub alpha: Option<usize>,
}

#[derive(Clone, Copy, PartialEq)]
enum Fact {
    Constant(u64),
    Param(usize),
    Base(usize),
    Generic(usize),
    Global(usize),
    Tid,
    Block,
    Width,
    Index,
    Limit(usize),
    Guard(usize),
    Extended,
    Bytes,
    Address(usize),
    Pointer(usize),
    Word(usize),
    Uniform(usize),
    Add(usize, usize),
    Saxpy(usize, usize, usize),
}

pub(super) fn pointwise(k: &Kernel) -> Option<Map> {
    use Fact::{
        Add, Address, Base, Block, Bytes, Constant, Extended, Generic, Global, Guard, Index, Limit,
        Param, Pointer, Saxpy, Tid, Uniform, Width, Word,
    };
    let (pos, h, b, e) = match &k.blocks[..] {
        [h, b, e] => (0, h, b, e),
        [p, h, b, e]
            if p.insts.is_empty()
                && matches!(&p.term,Terminator::Branch(x) if x.target.0==1 && x.args.is_empty()) =>
        {
            (1, h, b, e)
        }
        _ => return None,
    };
    let Terminator::Cond { pred, yes, no } = &h.term else {
        return None;
    };
    if !k.data.is_empty()
        || k.layout.shared != 0
        || k.layout.local != 0
        || !h.args.is_empty()
        || !e.insts.is_empty()
        || !e.args.is_empty()
        || e.term != Terminator::Return
        || !matches!(&b.term,Terminator::Branch(x) if x.target.0==pos+2)
        || yes.target.0 != pos + 2
        || no.target.0 != pos + 1
    {
        return None;
    }
    let mut values = HashMap::<ValueId, Fact>::new();
    let mut reads = Vec::new();
    let f32 = Type::Scalar(Scalar::F32);
    for (body, block) in [(false, h), (true, b)] {
        if body {
            for (dest, src) in b.args.iter().zip(&no.args) {
                values.insert(dest.id, *values.get(src)?);
            }
        }
        for (ip, i) in block.insts.iter().enumerate() {
            let arg = |j: usize| values.get(i.args.get(j)?).copied();
            if let Op::Store(m) = i.op {
                if !body || m != Default::default() || ip + 1 != b.insts.len() {
                    return None;
                }
                let Pointer(out) = arg(0)? else { return None };
                let Guard(bound) = *values.get(pred)? else {
                    return None;
                };
                let (a, b, alpha) = match arg(1)? {
                    Add(a, b) if a != out && b != out => (a, b, None),
                    Saxpy(c, a, b) if b == out && a != out => (a, b, Some(c)),
                    _ => return None,
                };
                if reads.len() != 2 || a == b || !reads.contains(&a) || !reads.contains(&b) {
                    return None;
                }
                return Some(Map {
                    a,
                    b,
                    out,
                    bound,
                    alpha,
                });
            }
            let [d] = i.results[..] else { return None };
            let t = d.ty;
            let v = match i.op {
                Op::Const(n) if matches!(t, Type::I32 | Type::I64) => Constant(n),
                Op::Address if t == Type::Ptr(Space::Param) => {
                    let Constant(n) = arg(0)? else { return None };
                    Param(usize::try_from(n).ok()?)
                }
                Op::Load(m) if m == Default::default() => match arg(0)? {
                    Param(off)
                        if k.params.iter().any(|p| {
                            p.offset == off as u64
                                && p.ty == t
                                && p.size == if t == Type::I64 { 8 } else { 4 }
                        }) =>
                    {
                        match t {
                            Type::I64 => Base(off),
                            Type::I32 => Limit(off),
                            _ if t == f32 => Uniform(off),
                            _ => return None,
                        }
                    }
                    Pointer(off) if body && t == f32 => {
                        reads.push(off);
                        Word(off)
                    }
                    _ => return None,
                },
                Op::Special(Special::TidX) => Tid,
                Op::Special(Special::CtaidX) => Block,
                Op::Special(Special::NtidX) => Width,
                Op::Cmp {
                    kind: Cmp::Ge,
                    signed: true,
                    ftz: false,
                } if !body && arg(0)? == Index => {
                    let Limit(off) = arg(1)? else { return None };
                    Guard(off)
                }
                Op::Convert {
                    from_signed: true,
                    to_signed: true,
                    integral: false,
                    float,
                } if t == Type::I64 && float == Default::default() => match arg(0)? {
                    Index => Extended,
                    Constant(4) => Constant(4),
                    _ => return None,
                },
                Op::Address if t == Type::Ptr(Space::Generic) => {
                    let Base(x) = arg(0)? else { return None };
                    Generic(x)
                }
                Op::SpaceCast if t == Type::Ptr(Space::Global) => {
                    let Generic(x) = arg(0)? else { return None };
                    Global(x)
                }
                Op::AddrBits if t == Type::I64 => {
                    let Global(x) = arg(0)? else { return None };
                    Base(x)
                }
                Op::Address if t == Type::Ptr(Space::Global) => {
                    let Address(x) = arg(0)? else { return None };
                    Pointer(x)
                }
                Op::Alu { kind, float, .. } if float == Default::default() => {
                    match (kind, t, arg(0)?, arg(1)?) {
                        (Alu::Mad, Type::I32, Block, Width)
                        | (Alu::Mad, Type::I32, Width, Block)
                            if arg(2)? == Tid =>
                        {
                            Index
                        }
                        (Alu::Mul, Type::I64, Extended, Constant(4)) => Bytes,
                        (Alu::Add, Type::I64, Base(x), Bytes) => Address(x),
                        (Alu::Add, ty, Word(a), Word(b)) if ty == f32 => Add(a, b),
                        (Alu::Fma, ty, Uniform(c), Word(a)) if ty == f32 => {
                            let Word(b) = arg(2)? else { return None };
                            Saxpy(c, a, b)
                        }
                        _ => return None,
                    }
                }
                _ => return None,
            };
            values.insert(d.id, v);
        }
    }
    None
}
