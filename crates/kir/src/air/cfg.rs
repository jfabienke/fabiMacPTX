//! Translate LLVM phi operands to KIR edge arguments. The disassembler can
//! print a loop exit before its header, so resolve uses in dominance order.

use std::collections::{HashMap, HashSet};

use crate::error;
use crate::ir::{Block, BlockId, Edge, Kernel, Layout, Terminator, Type, ValueId};

use super::lower::{Builder, scalar_type};
use super::{Arg, Function, Result, identifier};

struct Phi<'a> {
    ty: Type,
    incoming: HashMap<BlockId, &'a str>,
}

fn target(labels: &HashMap<&str, BlockId>, name: &str) -> Result<BlockId> {
    name.strip_prefix('%')
        .and_then(|n| labels.get(n))
        .copied()
        .ok_or_else(|| error(format!("unknown block {name}")))
}

fn phi<'a>(s: &'a str, labels: &HashMap<&str, BlockId>) -> Result<Phi<'a>> {
    let (ty, args) = s
        .split_once(' ')
        .ok_or_else(|| error("missing phi operands"))?;
    let ty = scalar_type(ty)?;
    let mut incoming = HashMap::new();
    let pairs = args
        .strip_prefix('[')
        .and_then(|v| v.strip_suffix(']'))
        .ok_or_else(|| error("invalid phi operands"))?;
    for pair in pairs.split("], [") {
        let (value, label) = pair
            .split_once(',')
            .ok_or_else(|| error("invalid phi pair"))?;
        let pred = target(labels, label.trim())?;
        if incoming.insert(pred, value.trim()).is_some() {
            return Err(error("duplicate phi predecessor"));
        }
    }
    Ok(Phi { ty, incoming })
}

fn terminator<'a>(
    s: &'a str,
    labels: &HashMap<&str, BlockId>,
) -> Result<(Terminator, Option<&'a str>)> {
    let edge = |label| -> Result<_> {
        Ok(Edge {
            target: target(labels, label)?,
            args: vec![],
        })
    };
    let words: Vec<_> = s
        .split_whitespace()
        .map(|w| w.trim_end_matches(','))
        .collect();
    match words.as_slice() {
        ["ret", "void"] => Ok((Terminator::Return, None)),
        ["br", "label", dest] => Ok((Terminator::Branch(edge(dest)?), None)),
        ["br", "i1", pred, "label", yes, "label", no] => Ok((
            Terminator::Cond {
                pred: ValueId(0), // resolved once this block's instructions have been lowered
                yes: edge(yes)?,
                no: edge(no)?,
            },
            Some(pred),
        )),
        _ => Err(error(format!("unsupported terminator: {s}"))),
    }
}

pub(super) fn translate<'a>(
    name: &str,
    f: &Function<'a>,
    args: &[Arg<'a>],
    globals: &HashMap<&'a str, &'a str>,
) -> Result<Kernel> {
    let mut kernel = Kernel {
        name: name.into(),
        params: vec![],
        data: vec![],
        layout: Layout::default(),
        blocks: vec![],
    };
    let mut b = Builder::default();
    for a in args {
        b.parameter(a, &mut kernel)?;
    }

    // An implicit entry label takes the next unnamed LLVM value number.
    let entry = args
        .iter()
        .filter(|a| a.ssa[1..].parse::<usize>().is_ok())
        .count()
        .to_string();
    let mut labels = HashMap::new();
    let mut bodies = Vec::<Vec<&str>>::new();
    for &line in &f.body {
        let label = line.strip_suffix(':');
        if label.is_some() || bodies.is_empty() {
            let key = identifier(label.unwrap_or(&entry))?;
            if labels.insert(key, BlockId(bodies.len())).is_some() {
                return Err(error(format!("duplicate label {key}")));
            }
            bodies.push(vec![]);
        }
        if label.is_none() {
            let op = line.split_once(", !").map_or(line, |(op, _)| op);
            bodies
                .last_mut()
                .ok_or_else(|| error("missing block"))?
                .push(op);
        }
    }
    if bodies.is_empty() {
        return Err(error("empty function"));
    }

    let mut predicates = Vec::new();
    let mut phis = Vec::new();
    let mut preds = vec![HashSet::new(); bodies.len()];
    for (i, body) in bodies.iter_mut().enumerate() {
        let last = body.pop().ok_or_else(|| error("empty block"))?;
        let (term, pred) = terminator(last, &labels)?;
        for e in term.edges() {
            preds[e.target.0].insert(BlockId(i));
        }
        predicates.push(pred);
        let mut block = Block {
            args: vec![],
            insts: vec![],
            term,
        };
        let mut inputs = Vec::new();
        for line in body.iter() {
            let Some((id, operands)) = line.split_once(" = phi ") else {
                break;
            };
            let p = phi(operands, &labels)?;
            block.args.push(b.block_argument(id, p.ty)?);
            inputs.push(p);
        }
        body.drain(..inputs.len());
        phis.push(inputs);
        kernel.blocks.push(block);
    }
    for (params, incoming) in phis.iter().zip(&preds) {
        for p in params {
            if p.incoming.len() != incoming.len()
                || !incoming.iter().all(|i| p.incoming.contains_key(i))
            {
                return Err(error("phi inputs do not match CFG predecessors"));
            }
        }
    }
    let order = crate::verify::reverse_postorder(&kernel);
    if order.len() != bodies.len() {
        return Err(error("unreachable AIR block"));
    }
    for i in order {
        for &line in &bodies[i] {
            b.instruction(line, globals, &mut kernel.layout)
                .map_err(|e| error(format!("{e} in `{line}`")))?;
        }
        let block = &mut kernel.blocks[i];
        let attach = |b: &mut Builder<'a>, e: &mut Edge| -> Result<()> {
            for p in &phis[e.target.0] {
                let v = p.incoming[&BlockId(i)];
                e.args.push(b.scalar(v, p.ty)?.id);
            }
            Ok(())
        };
        match &mut block.term {
            Terminator::Branch(edge) => attach(&mut b, edge)?,
            Terminator::Cond { pred, yes, no } => {
                *pred = b
                    .scalar(
                        predicates[i].ok_or_else(|| error("missing condition"))?,
                        Type::PRED,
                    )?
                    .id;
                attach(&mut b, yes)?;
                attach(&mut b, no)?;
            }
            _ => {}
        }
        block.insts = std::mem::take(&mut b.insts);
    }
    Ok(kernel)
}
