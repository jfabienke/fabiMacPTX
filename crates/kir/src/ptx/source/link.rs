// SPDX-License-Identifier: MIT OR Apache-2.0
//! Closed-module device calls. A function handle is the one-based definition
//! index, never a host or GPU code address. Inline before SSA construction so
//! existing dominance, memory and register checks apply to every call arm.
pub(super) mod heap;
mod recursion;
use super::{
    Entry, Error, Guard, HashMap, Instruction, Item, Object, Space, TextEntry, Type, closing,
    error, object, split,
};
use crate::ptx::Register;

pub(super) struct Signature {
    result: Vec<Object>,
    params: Vec<Object>,
    name: String,
}

fn params(t: &[&str]) -> Result<Vec<Object>, Error> {
    split(t, ",")
        .into_iter()
        .map(|p| object(p, Space::Param))
        .collect()
}

pub(super) fn signature(t: &[&str]) -> Result<Signature, Error> {
    let (result, t) = if t.first() == Some(&"(") {
        let end = closing(t, 0, "(", ")")?;
        (params(&t[1..end])?, &t[end + 1..])
    } else {
        (vec![], t)
    };
    let [name, "(", rest @ .., ")"] = t else {
        return Err(error("invalid function signature"));
    };
    Ok(Signature {
        result,
        params: params(rest)?,
        name: name.to_string(),
    })
}

fn abi(formals: &[Object], actual: &[Object]) -> bool {
    formals.len() == actual.len()
        && formals
            .iter()
            .zip(actual)
            .all(|(a, b)| a.size == b.size && a.align <= b.align && a.ty.bits() == b.ty.bits())
}

fn list(arg: &str) -> Result<Vec<&str>, Error> {
    let s = arg
        .strip_prefix('(')
        .and_then(|v| v.strip_suffix(')'))
        .ok_or_else(|| error("expected parameter tuple"))?;
    Ok(if s.is_empty() {
        vec![]
    } else {
        s.split(',').collect()
    })
}

fn emit(body: &mut Vec<Item>, op: &str, operands: &[&str], guard: Option<Guard>) {
    body.push(Item::Inst(Instruction {
        opcode: op.into(),
        operands: operands.iter().map(|s| s.to_string()).collect(),
        guard,
    }));
}

fn rename(arg: &str, map: &HashMap<String, String>) -> String {
    let mut out = String::new();
    let mut start = 0;
    for (i, c) in arg.char_indices() {
        if "()[]{},+!|-".contains(c) {
            let name = &arg[start..i];
            out.push_str(map.get(name).map_or(name, String::as_str));
            out.push(c);
            start = i + 1;
        }
    }
    let name = &arg[start..];
    out.push_str(map.get(name).map_or(name, String::as_str));
    out
}

fn inline(
    entry: &mut Entry,
    func: Entry,
    sig: &Signature,
    actual: &[&str],
    prefix: &str,
    done: &str,
) -> Result<(), Error> {
    let mut names: HashMap<_, _> = sig
        .result
        .iter()
        .chain(&sig.params)
        .zip(actual)
        .map(|(p, a)| (p.name.clone(), a.to_string()))
        .collect();
    for mut reg in func.registers {
        let name = format!("{prefix}{}", reg.name);
        names.insert(reg.name, name.clone());
        reg.name = name;
        entry.registers.push(reg);
    }
    for mut obj in func.objects {
        if !matches!(obj.space, Space::Local | Space::Param) {
            return Err(error("unsupported function static storage"));
        }
        let name = format!("{prefix}{}", obj.name);
        names.insert(obj.name, name.clone());
        obj.name = name;
        entry.objects.push(obj);
    }
    for item in &func.body {
        if let Item::Label(l) = item {
            names.insert(l.clone(), format!("{prefix}{l}"));
        }
    }
    for item in func.body {
        match item {
            Item::Label(l) => entry.body.push(Item::Label(names[&l].clone())),
            Item::Inst(mut i) => {
                if let Some(g) = &mut i.guard {
                    g.register = rename(&g.register, &names);
                }
                if matches!(i.opcode.as_str(), "ret" | "ret.uni") {
                    emit(&mut entry.body, "bra", &[done], i.guard);
                } else {
                    for arg in &mut i.operands {
                        *arg = rename(arg, &names);
                    }
                    entry.body.push(Item::Inst(i));
                }
            }
            rejected => entry.body.push(rejected),
        }
    }
    Ok(())
}

pub(super) fn resolve(
    entry: &mut Entry,
    functions: &[Vec<&str>],
    prototypes: &HashMap<String, Signature>,
) -> Result<(), Error> {
    // Bind function addresses in data and mov instructions even in entries
    // that only construct objects and never call through the table themselves.
    let mut handles = HashMap::new();
    for (i, tokens) in functions.iter().enumerate() {
        let start = if tokens.first() == Some(&"(") {
            closing(tokens, 0, "(", ")")? + 1
        } else {
            0
        };
        if let Some(&name) = tokens.get(start) {
            handles.insert(name, (i + 1).to_string());
        }
    }
    for obj in &mut entry.objects {
        if let Some(init) = &mut obj.initializer
            && init.split_whitespace().any(|t| handles.contains_key(t))
        {
            *init = init
                .split_whitespace()
                .map(|t| handles.get(t).map_or(t, String::as_str))
                .collect::<Vec<_>>()
                .join(" ")
                .into();
        }
    }
    let has_calls = entry
        .body
        .iter()
        .any(|i| matches!(i,Item::Inst(op) if matches!(op.opcode.as_str(),"call"|"call.uni")));
    if has_calls {
        resolve_calls(entry, functions, prototypes)?;
    }
    for item in &mut entry.body {
        if let Item::Inst(i) = item
            && matches!(i.opcode.as_str(), "mov.u64" | "mov.b64")
            && let [_, src] = &mut i.operands[..]
            && let Some(id) = handles.get(src.as_str())
        {
            src.clone_from(id);
        }
    }
    Ok(())
}

fn resolve_calls(
    entry: &mut Entry,
    functions: &[Vec<&str>],
    prototypes: &HashMap<String, Signature>,
) -> Result<(), Error> {
    let mut defs = Vec::new();
    for tokens in functions {
        let start = tokens
            .iter()
            .position(|&s| s == "{")
            .ok_or_else(|| error("missing function body"))?;
        let sig = signature(&tokens[..start])?;
        defs.push((sig, &tokens[start + 1..tokens.len() - 1]));
    }
    for (site, item) in std::mem::take(&mut entry.body).into_iter().enumerate() {
        let Item::Inst(inst) = &item else {
            entry.body.push(item);
            continue;
        };
        if !matches!(inst.opcode.as_str(), "call" | "call.uni") {
            entry.body.push(item);
            continue;
        }
        let mut args = &inst.operands[..];
        let results = if args.first().is_some_and(|s| s.starts_with('(')) {
            let names = list(&args[0])?;
            args = &args[1..];
            names
        } else {
            vec![]
        };
        let (target, inputs, proto, indirect) = match args {
            [target, inputs, label] => (
                target,
                inputs,
                prototypes
                    .get(label)
                    .ok_or_else(|| error("unknown call prototype"))?,
                true,
            ),
            [target, inputs]
                if let Some((sig, _)) = defs.iter().find(|(s, _)| s.name == *target) =>
            {
                (target, inputs, sig, false)
            }
            _ => {
                entry.body.push(item);
                continue;
            }
        };
        let inputs = list(inputs)?;
        if results.len() != proto.result.len()
            || inputs.len() != proto.params.len()
            || indirect
                && !entry
                    .registers
                    .iter()
                    .any(|r| r.name == *target && r.ty == Type::I64)
        {
            return Err(error("invalid indirect call signature"));
        }
        let actual: Vec<_> = results.into_iter().chain(inputs).collect();
        for (obj, name) in proto.result.iter().chain(&proto.params).zip(&actual) {
            if !entry.objects.iter().any(|p| {
                p.name == *name
                    && p.space == Space::Param
                    && p.size == obj.size
                    && p.align >= obj.align
            }) {
                return Err(error("call parameter layout mismatch"));
            }
        }
        let done = format!("$link{site}_done");
        let test = format!("%link{site}_match");
        entry.registers.push(Register {
            name: test.clone(),
            ty: Type::PRED,
        });
        if let Some(mut g) = inst.guard.clone() {
            g.inverted = !g.inverted;
            emit(&mut entry.body, "bra", &[&done], Some(g));
        }
        let mut candidates = 0;
        for (id, (sig, body)) in defs.iter().enumerate() {
            if (!indirect && sig.name != *target)
                || !abi(&sig.result, &proto.result)
                || !abi(&sig.params, &proto.params)
            {
                continue;
            }
            candidates += 1;
            let prefix = format!("$link{site}_{id}_");
            let next = format!("{prefix}skip");
            if indirect {
                emit(
                    &mut entry.body,
                    "setp.ne.u64",
                    &[&test, target, &(id + 1).to_string()],
                    None,
                );
                emit(
                    &mut entry.body,
                    "bra",
                    &[&next],
                    Some(Guard {
                        register: test.clone(),
                        inverted: false,
                    }),
                );
            }
            let mut func = TextEntry {
                name: &sig.name,
                address_bits: entry.address_bits,
                params: vec![],
                body: body.to_vec(),
                objects: vec![],
                functions: Default::default(),
            }
            .parse_body()?;
            recursion::expand(&mut func, sig)?;
            inline(entry, func, sig, &actual, &prefix, &done)?;
            if indirect {
                entry.body.push(Item::Label(next));
            }
        }
        if candidates == 0 {
            return Err(error("no linked function matches prototype"));
        }
        if indirect {
            emit(&mut entry.body, "trap", &[], None);
        }
        entry.body.push(Item::Label(done));
    }
    Ok(())
}
