//! Target-independent local common subexpressions and opt-in f32 contraction.
use crate::ir::{Alu, Float, Kernel, Op, Scalar, Terminator, Type, ValueId};
use std::collections::{HashMap, HashSet};

pub(super) fn optimize(kernel: &mut Kernel, contract: bool) {
    // Limit substitution to the defining block. A value used outside the block
    // (including edge arguments) must keep its definition.
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    for block in &kernel.blocks {
        for arg in block
            .insts
            .iter()
            .flat_map(|i| &i.args)
            .chain(block.term.edges().flat_map(|edge| &edge.args))
        {
            *uses.entry(*arg).or_default() += 1;
        }
        if let Terminator::Cond { pred, .. } = &block.term {
            *uses.entry(*pred).or_default() += 1;
        }
    }
    for block in &mut kernel.blocks {
        let mut exprs = HashMap::new();
        let mut aliases = HashMap::new();
        let mut products = HashMap::new();
        let mut remove = HashSet::new();
        for inst in &mut block.insts {
            for arg in &mut inst.args {
                if let Some(&v) = aliases.get(arg) {
                    if let Some(count) = uses.get_mut(arg) {
                        *count -= 1;
                        if *count == 0 {
                            remove.insert(*arg);
                        }
                    }
                    *uses.entry(v).or_default() += 1;
                    *arg = v;
                }
            }
            let [def] = inst.results.as_slice() else {
                continue;
            };
            if !matches!(
                inst.op,
                Op::Const(_)
                    | Op::Address
                    | Op::Convert { .. }
                    | Op::Alu {
                        kind: Alu::Add | Alu::Mul | Alu::Mad | Alu::Fma,
                        ..
                    }
            ) {
                continue;
            }
            if contract && def.ty == Type::Scalar(Scalar::F32) {
                let plain = |kind| Op::Alu {
                    kind,
                    signed: false,
                    signed_rhs: false,
                    float: Float::default(),
                };
                if inst.op == plain(Alu::Mul) && uses.get(&def.id) == Some(&1) {
                    products.insert(def.id, (inst.args[0], inst.args[1]));
                    // Preserve the single-use property until we process its consumer.
                    continue;
                }
                if inst.op == plain(Alu::Add) {
                    for pos in 0..2 {
                        let id = inst.args[pos];
                        if let Some(&(a, b)) = products.get(&id) {
                            inst.op = plain(Alu::Fma);
                            inst.args = vec![a, b, inst.args[1 - pos]];
                            remove.insert(id);
                            break;
                        }
                    }
                }
            }
            let key = (def.ty, def.uniformity, inst.op.clone(), inst.args.clone());
            let first = *exprs.entry(key).or_insert(def.id);
            if first != def.id {
                aliases.insert(def.id, first);
                if !uses.contains_key(&def.id) {
                    remove.insert(def.id);
                }
            }
        }
        block
            .insts
            .retain(|i| !matches!(i.results.as_slice(),[d] if remove.contains(&d.id)));
    }
}

/// Builder-only kernels have a linear sequence of dominating blocks, no
/// divergent side effects before the guard, and no inter-lane communication.
/// Number pure expressions across all stages. A store forwards to the next
/// read of that same element. Distinct writable arguments cannot alias.
pub(super) fn fuse(
    first: &mut Kernel,
    rest: &[&crate::builder::VerifiedKernel],
) -> Result<(), crate::Error> {
    let mut ids = vec![HashMap::new(); rest.len() + 1];
    let mut expressions = HashMap::new();
    let mut memory = HashMap::new();
    let mut last_store = HashMap::new();
    let mut next = 0u32;
    for (block, out) in first.blocks.iter_mut().enumerate() {
        let lhs = std::mem::take(&mut out.insts);
        let mut redundant = HashSet::new();
        let sources = std::iter::once(&lhs)
            .chain(rest.iter().map(|stage| &stage.kernel().blocks[block].insts));
        for (map, src) in ids.iter_mut().zip(sources) {
            for inst in src {
                let mut inst = inst.clone();
                for arg in &mut inst.args {
                    *arg = map[arg];
                }
                if matches!(inst.op, Op::Store(_)) {
                    let ptr = inst.args[0];
                    memory.insert(ptr, inst.args[1]);
                    if let Some(previous) = last_store.insert(ptr, out.insts.len()) {
                        redundant.insert(previous);
                    }
                } else {
                    let def = &mut inst.results[0];
                    let key = (def.ty, inst.op.clone(), inst.args.clone());
                    let prior = if matches!(inst.op, Op::Load(_)) {
                        memory.get(&inst.args[0])
                    } else {
                        expressions.get(&key)
                    };
                    if let Some(&v) = prior {
                        map.insert(def.id, v);
                        continue;
                    }
                    let v = ValueId(next);
                    next = next
                        .checked_add(1)
                        .ok_or_else(|| crate::error("fused SSA overflow"))?;
                    map.insert(def.id, v);
                    def.id = v;
                    if matches!(inst.op, Op::Load(_)) {
                        memory.insert(inst.args[0], v);
                    } else {
                        expressions.insert(key, v);
                    }
                }
                out.insts.push(inst);
            }
        }
        last_store.clear();
        let mut idx = 0;
        out.insts.retain(|_| {
            idx += 1;
            !redundant.contains(&(idx - 1))
        });
        if let Terminator::Cond { pred, .. } = &mut out.term {
            *pred = ids[0][pred];
        }
    }
    Ok(())
}
