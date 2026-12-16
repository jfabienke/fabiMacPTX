// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fold base + zext(i32) * 4 into the unsigned index of a word transfer.
//! Only private, single-use address expressions can disappear. The base and
//! index stay live through the transfer, even across intervening instructions.
use super::{Alu, Emitter, Float, Inst, Op, Scalar, Space, Type, ValueId, term_inputs};
use kir::ir::Block;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct Plan {
    pub skip: BTreeSet<usize>,
    pub transfers: BTreeMap<usize, (ValueId, ValueId)>,
}

impl Plan {
    pub fn build(b: &Block, e: &Emitter) -> Self {
        let mut defs = BTreeMap::new();
        let mut uses = BTreeMap::new();
        for (pos, inst) in b.insts.iter().enumerate() {
            if let [def] = &inst.results[..] {
                defs.insert(def.id, pos);
            }
            for &id in &inst.args {
                *uses.entry(id).or_insert(0usize) += 1;
            }
        }
        let external: BTreeSet<_> = term_inputs(&b.term).into_iter().collect();
        let private = |id: ValueId| {
            uses.get(&id) == Some(&1) && !external.contains(&id) && !e.pinned.contains_key(&id)
        };
        let mut plan = Self::default();
        for (pos, inst) in b.insts.iter().enumerate() {
            let access = match inst.op {
                Op::Load(_) => inst.results[0].ty,
                Op::Store(_) => e.types[&inst.args[1]],
                _ => continue,
            };
            let ptr = inst.args[0];
            let pair = cfg!(feature = "o3-pair")
                && e.full_warp
                && matches!(inst.op, Op::Load(_))
                && access == Type::Vector(2, Scalar::F32);
            if !(pair || matches!(access, Type::Scalar(Scalar::I32 | Scalar::F32)))
                || e.types[&ptr] != Type::Ptr(Space::Global)
            {
                continue;
            }
            let mut chain = Vec::new();
            let mut take = |id| {
                let &p = defs.get(&id)?;
                if !private(id) {
                    return None;
                }
                chain.push(p);
                Some(&b.insts[p])
            };
            let Some(Inst {
                op: Op::Address,
                args,
                ..
            }) = take(ptr)
            else {
                continue;
            };
            let Some([base, offset]) = take(args[0]).and_then(|i| binary(i, Alu::Add)) else {
                continue;
            };
            let Some([index, scale]) = take(offset).and_then(|i| binary(i, Alu::Mul)) else {
                continue;
            };
            // A common widened index can feed several independent byte
            // offsets. Keep its definition for other uses in that case.
            let extended = if cfg!(feature = "o3-loops") && !private(index) {
                defs.get(&index).map(|&p| &b.insts[p])
            } else {
                take(index)
            };
            let Some(index) = extended.and_then(|i| zero_extend(i, e)) else {
                continue;
            };
            // AIR uses an i64 constant directly. The PTX path usually
            // widens a u32 constant instead. Neither form can sign extend.
            let literal = cfg!(feature = "o3-loops")
                && e.types[&scale] == Type::I64
                && e.literals.get(&scale) == Some(&4);
            if e.types[&base] != Type::I64
                || !(literal
                    || take(scale)
                        .and_then(|i| zero_extend(i, e))
                        .is_some_and(|id| e.literals.get(&id) == Some(&4)))
            {
                continue;
            }
            plan.skip.extend(chain);
            plan.transfers.insert(pos, (base, index));
        }
        plan
    }
}

fn binary(inst: &Inst, wanted: Alu) -> Option<[ValueId; 2]> {
    if let Op::Alu { kind, float, .. } = inst.op
        && kind == wanted
        && float == Float::default()
        && inst.results[0].ty == Type::I64
    {
        inst.args.as_slice().try_into().ok()
    } else {
        None
    }
}

fn zero_extend(inst: &Inst, e: &Emitter) -> Option<ValueId> {
    if let Op::Convert {
        from_signed: false,
        to_signed: false,
        integral: false,
        float,
    } = inst.op
        && float == Float::default()
        && inst.results[0].ty == Type::I64
        && e.types[&inst.args[0]] == Type::I32
    {
        Some(inst.args[0])
    } else {
        None
    }
}
