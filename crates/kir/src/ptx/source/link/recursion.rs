// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded stack for void functions with one self-call. The same continuation
//! is used at every depth, so the stack stores values but no return PCs.
use super::{Entry, Error, Guard, Item, Register, Signature, Space, Type, emit, error, list};
use crate::ptx::Object;
use std::collections::{BTreeMap, BTreeSet};

fn live_after(func: &Entry, site: usize) -> Result<BTreeSet<String>, Error> {
    let labels: BTreeMap<_, _> = func
        .body
        .iter()
        .enumerate()
        .filter_map(|(i, item)| {
            if let Item::Label(l) = item {
                Some((l, i))
            } else {
                None
            }
        })
        .collect();
    let mut live = vec![BTreeSet::new(); func.body.len() + 1];
    loop {
        let mut changed = false;
        for (i, item) in func.body.iter().enumerate().rev() {
            let mut vars = live[i + 1].clone();
            if let Item::Inst(inst) = item {
                let base = inst.opcode.split('.').next().unwrap_or("");
                if matches!(base, "bra" | "ret") {
                    if inst.guard.is_none() {
                        vars.clear();
                    }
                    if base == "bra" {
                        let target = inst
                            .operands
                            .first()
                            .and_then(|l| labels.get(l))
                            .ok_or_else(|| error("invalid recursive branch"))?;
                        vars.extend(live[*target].iter().cloned());
                    }
                } else if base != "call" {
                    let dest = match base {
                        "st" | "bar" | "barrier" | "membar" | "fence" | "trap" => false,
                        "ld" | "mov" | "cvta" | "cvt" | "setp" | "selp" | "add" | "sub" | "mul"
                        | "mad" | "div" | "fma" | "shr" | "shl" | "neg" | "abs" | "and" | "or"
                        | "xor" | "not" | "min" | "max" => true,
                        _ => return Err(error(format!("unsupported recursive opcode {base}"))),
                    };
                    if dest && inst.guard.is_none() {
                        let dst = inst
                            .operands
                            .first()
                            .ok_or_else(|| error("missing destination"))?;
                        if dst.contains(['{', '|']) {
                            return Err(error("recursive operation needs scalar destination"));
                        }
                        vars.remove(dst);
                    }
                    for arg in inst.operands.iter().skip(usize::from(dest)) {
                        for token in arg.split(['[', ']', '+', '-', '!', ',', '{', '}']) {
                            if func.registers.iter().any(|r| r.name == token) {
                                vars.insert(token.to_owned());
                            }
                        }
                    }
                }
                if let Some(g) = &inst.guard {
                    vars.insert(g.register.clone());
                }
            }
            if live[i] != vars {
                live[i] = vars;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Ok(live.swap_remove(site + 1))
}

pub(super) fn expand(func: &mut Entry, sig: &Signature) -> Result<(), Error> {
    let calls = func
        .body
        .iter()
        .enumerate()
        .filter_map(|(n, item)| match item {
            Item::Inst(i)
                if matches!(i.opcode.as_str(), "call" | "call.uni")
                    && i.operands.first() == Some(&sig.name) =>
            {
                Some((n, i))
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    if calls.is_empty() {
        return Ok(());
    }
    let [(site, call)] = calls.as_slice() else {
        return Err(error("multiple recursive call sites"));
    };
    let site = *site;
    if call.guard.is_some()
        || !sig.result.is_empty()
        || call.operands.len() != 2
        || func.objects.iter().any(|o| o.space != Space::Param)
    {
        return Err(error("unsupported recursive frame"));
    }
    let inputs = list(&call.operands[1])?
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    if inputs.len() != sig.params.len()
        || inputs.iter().zip(&sig.params).any(|(s, p)| {
            !matches!(p.size, 4 | 8)
                || !func
                    .objects
                    .iter()
                    .any(|o| o.name == *s && o.size == p.size && o.align >= p.align)
        })
    {
        return Err(error("recursive argument layout mismatch"));
    }
    let live = live_after(func, site)?;
    let mut saved = Vec::new();
    for reg in &func.registers {
        if live.contains(&reg.name) {
            if !matches!(reg.ty.bits(), 16 | 32 | 64) {
                return Err(error("unsupported recursive register type"));
            }
            saved.push((reg.name.clone(), reg.ty.bits()));
        }
    }
    const LIMIT: usize = 128;
    let stride = 8 * (saved.len() + inputs.len()).max(1);
    func.objects.push(Object {
        name: "__frames".into(),
        space: Space::Local,
        ty: Type::I64,
        size: stride * LIMIT,
        align: 8,
        external: false,
        initializer: None,
    });
    for (name, ty) in [
        ("%depth", Type::I32),
        ("%check", Type::PRED),
        ("%frame", Type::I64),
        ("%word32", Type::I32),
        ("%word64", Type::I64),
    ] {
        func.registers.push(Register {
            name: name.into(),
            ty,
        });
    }
    let mut out = vec![];
    let guard = || {
        Some(Guard {
            register: "%check".into(),
            inverted: false,
        })
    };
    let slot = |i: usize| format!("[%frame+{}]", i * 8);
    emit(&mut out, "mov.u32", &["%depth", "0"], None);
    emit(&mut out, "mov.u64", &["%frame", "__frames"], None);
    out.push(Item::Label("$begin".into()));
    for (n, item) in std::mem::take(&mut func.body).into_iter().enumerate() {
        if n == site {
            emit(
                &mut out,
                "setp.ge.u32",
                &["%check", "%depth", &LIMIT.to_string()],
                None,
            );
            emit(&mut out, "trap", &[], guard());
            for (j, (reg, bits)) in saved.iter().enumerate() {
                emit(
                    &mut out,
                    &format!("st.local.b{bits}"),
                    &[&slot(j), reg],
                    None,
                );
            }
            for (j, (p, src)) in sig.params.iter().zip(&inputs).enumerate() {
                let bits = p.size * 8;
                let reg = format!("%word{bits}");
                let dest = format!("[{}]", p.name);
                emit(&mut out, &format!("ld.param.b{bits}"), &[&reg, &dest], None);
                emit(
                    &mut out,
                    &format!("st.local.b{bits}"),
                    &[&slot(saved.len() + j), &reg],
                    None,
                );
                emit(
                    &mut out,
                    &format!("ld.param.b{bits}"),
                    &[&reg, &format!("[{src}]")],
                    None,
                );
                emit(&mut out, &format!("st.param.b{bits}"), &[&dest, &reg], None);
            }
            emit(&mut out, "add.u32", &["%depth", "%depth", "1"], None);
            emit(
                &mut out,
                "add.u64",
                &["%frame", "%frame", &stride.to_string()],
                None,
            );
            emit(&mut out, "bra", &["$begin"], None);
            out.push(Item::Label("$resume".into()));
        } else if let Item::Inst(i) = &item
            && matches!(i.opcode.as_str(), "ret" | "ret.uni")
        {
            emit(&mut out, "bra", &["$pop"], i.guard.clone());
        } else {
            out.push(item);
        }
    }
    out.push(Item::Label("$pop".into()));
    emit(&mut out, "setp.eq.u32", &["%check", "%depth", "0"], None);
    emit(&mut out, "ret", &[], guard());
    emit(&mut out, "sub.u32", &["%depth", "%depth", "1"], None);
    emit(
        &mut out,
        "sub.u64",
        &["%frame", "%frame", &stride.to_string()],
        None,
    );
    for (j, (reg, bits)) in saved.iter().enumerate() {
        emit(
            &mut out,
            &format!("ld.local.b{bits}"),
            &[reg, &slot(j)],
            None,
        );
    }
    for (j, p) in sig.params.iter().enumerate() {
        let bits = p.size * 8;
        let reg = format!("%word{bits}");
        emit(
            &mut out,
            &format!("ld.local.b{bits}"),
            &[&reg, &slot(saved.len() + j)],
            None,
        );
        emit(
            &mut out,
            &format!("st.param.b{bits}"),
            &[&format!("[{}]", p.name), &reg],
            None,
        );
    }
    emit(&mut out, "bra", &["$resume"], None);
    func.body = out;
    Ok(())
}
