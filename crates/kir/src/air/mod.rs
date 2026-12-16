//! Import the scalar compute subset of Apple AIR from `metal -S -emit-llvm` or `llvm-dis`.
//! Entry points and resources come from AIR metadata, never from function names.

mod cfg;
mod lower;

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{Module, Scalar, Special, Type};
use crate::{Error, error};

const F32: Type = Type::Scalar(Scalar::F32);
const I16: Type = Type::Scalar(Scalar::I16);

type Result<T> = std::result::Result<T, Error>;

/// Recognize a disassembly before falling back to the PTX parser.
pub fn is_air_source(src: &str) -> bool {
    src.lines()
        .map(str::trim)
        .find(|l| {
            !l.is_empty()
                && !l.starts_with(';')
                && !l.starts_with("source_filename =")
                && !l.starts_with("target datalayout =")
        })
        .is_some_and(|l| l.starts_with("target triple = \"air") || l.starts_with("!air.kernel ="))
}

#[derive(Clone, Copy)]
enum Binding {
    Device { tag: usize, read: bool, write: bool },
    Constant,
    GridIndex,
    Special(Special),
}

struct Arg<'a> {
    ssa: &'a str,
    name: &'a str,
    ty: Type,
    binding: Binding,
    unused: bool,
}

struct Function<'a> {
    signature: &'a str,
    body: Vec<&'a str>,
}

#[derive(Default)]
struct Source<'a> {
    functions: HashMap<&'a str, Function<'a>>,
    metadata: HashMap<&'a str, &'a str>,
    globals: HashMap<&'a str, &'a str>,
}

fn identifier(s: &str) -> Result<&str> {
    if s.is_empty()
        || !s
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.$-".contains(&c))
    {
        return Err(error(format!("unsupported AIR identifier {s}")));
    }
    Ok(s)
}

fn list(s: &str) -> Vec<&str> {
    if s.is_empty() {
        vec![]
    } else {
        s.split(',').map(str::trim).collect()
    }
}

fn field<'a>(fields: &[&'a str], key: &str) -> Result<&'a str> {
    fields
        .windows(2)
        .find(|p| p[0] == key)
        .map(|p| p[1])
        .ok_or_else(|| error(format!("missing AIR metadata {key}")))
}

// Xcode emits typed pointers. Modern llvm-dis upgrades the same object to
// opaque pointers. In either spelling AIR metadata fixes the element type.
fn pointer<'a>(s: &'a str, element: &str) -> Result<(usize, &'a str)> {
    let (tail, suffix) = if let Some(tail) = s.strip_prefix("ptr addrspace(") {
        (tail, ") ")
    } else {
        let tail = s
            .strip_prefix(element)
            .and_then(|v| v.strip_prefix(" addrspace("))
            .ok_or_else(|| error(format!("expected {element} pointer, got {s}")))?;
        (tail, ")* ")
    };
    let (space, value) = tail
        .split_once(suffix)
        .ok_or_else(|| error("invalid pointer"))?;
    Ok((
        space.parse().map_err(|_| error("invalid address space"))?,
        value,
    ))
}

fn element_name(ty: Type) -> Result<&'static str> {
    match ty {
        F32 => Ok("float"),
        Type::I32 => Ok("i32"),
        _ => Err(error(format!("unsupported memory element {ty}"))),
    }
}

fn number(s: &str) -> Result<usize> {
    s.strip_prefix("i32 ")
        .and_then(|n| n.parse().ok())
        .ok_or_else(|| error(format!("expected i32 metadata, got {s}")))
}

impl<'a> Source<'a> {
    fn parse(src: &'a str) -> Result<Self> {
        let mut m = Self::default();
        let mut triple = None;
        let mut lines = src.lines().map(str::trim);
        while let Some(line) = lines.next() {
            if let Some(t) = line.strip_prefix("target triple = ") {
                if triple.replace(t).is_some() {
                    return Err(error("duplicate target triple"));
                }
            } else if let Some(def) = line.strip_prefix("define void @") {
                let (name, rest) = def
                    .split_once('(')
                    .ok_or_else(|| error("missing AIR arguments"))?;
                let (signature, _) = rest
                    .rsplit_once(')')
                    .ok_or_else(|| error("bad AIR signature"))?;
                let mut body = Vec::new();
                loop {
                    let l = lines
                        .next()
                        .ok_or_else(|| error(format!("unterminated function {name}")))?;
                    if l == "}" {
                        break;
                    }
                    let op = l.split(';').next().unwrap_or_default().trim();
                    if !op.is_empty() {
                        body.push(op);
                    }
                }
                if m.functions
                    .insert(name, Function { signature, body })
                    .is_some()
                {
                    return Err(error(format!("duplicate function {name}")));
                }
            } else if let Some((key, value)) = line.split_once(" = ") {
                if key.starts_with('!') && m.metadata.insert(key, value).is_some() {
                    return Err(error(format!("duplicate metadata {key}")));
                }
                if key.starts_with('@') && m.globals.insert(key, value).is_some() {
                    return Err(error(format!("duplicate global {key}")));
                }
            }
        }
        let triple = triple.ok_or_else(|| error("missing AIR target triple"))?;
        let arch = triple
            .trim_matches('"')
            .split_once("-apple-")
            .map(|(arch, _)| arch);
        if !arch.is_some_and(|a| {
            a == "air64"
                || a.strip_prefix("air64_v")
                    .is_some_and(|v| v.parse::<u32>().is_ok())
        }) {
            return Err(error(format!("expected air64 Apple target, got {triple}")));
        }
        Ok(m)
    }

    fn tuple(&self, key: &str) -> Result<&'a str> {
        self.metadata
            .get(key)
            .and_then(|v| v.strip_prefix("!{")?.strip_suffix('}'))
            .ok_or_else(|| error(format!("missing or invalid AIR node {key}")))
    }

    fn node(&self, key: &str) -> Result<Vec<&'a str>> {
        Ok(list(self.tuple(key)?))
    }

    fn arguments(&self, signature: &'a str, nodes: &str) -> Result<Vec<Arg<'a>>> {
        let params = list(signature);
        let mut seen = HashSet::new();
        let mut buffers = BTreeMap::new();
        let mut builtins = Vec::new();
        for id in self.node(nodes)? {
            let fields = self.node(id)?;
            let [index, kind, attrs @ ..] = fields.as_slice() else {
                return Err(error("short AIR argument record"));
            };
            let index = number(index)?;
            let param = *params
                .get(index)
                .ok_or_else(|| error("AIR argument index out of range"))?;
            if !seen.insert(index) {
                return Err(error("duplicate AIR argument index"));
            }
            let ssa = param
                .split_whitespace()
                .last()
                .filter(|v| v.starts_with('%'))
                .ok_or_else(|| error("expected named LLVM argument"))?;
            let name = field(attrs, "!\"air.arg_name\"")?
                .strip_prefix("!\"")
                .and_then(|v| v.strip_suffix('"'))
                .ok_or_else(|| error("invalid AIR argument name"))?;
            identifier(name)?;
            let ty = match field(attrs, "!\"air.arg_type_name\"")? {
                "!\"float\"" => F32,
                "!\"uint\"" | "!\"int\"" => Type::I32,
                other => return Err(error(format!("unsupported AIR type {other}"))),
            };
            let unused = attrs.contains(&"!\"air.arg_unused\"");
            if *kind == "!\"air.buffer\"" {
                let slot = attrs
                    .iter()
                    .position(|k| *k == "!\"air.location_index\"")
                    .ok_or_else(|| error("missing air.location_index"))?;
                let [index, "i32 1", ..] = &attrs[slot + 1..] else {
                    return Err(error("expected a single AIR buffer slot"));
                };
                let slot = number(index)?;
                let space = number(field(attrs, "!\"air.address_space\"")?)?;
                if pointer(param, element_name(ty)?)?.0 != space
                    || number(field(attrs, "!\"air.arg_type_size\"")?)? != 4
                {
                    return Err(error(format!(
                        "incompatible pointer or element size for {name}"
                    )));
                }
                let rw = attrs.contains(&"!\"air.read_write\"");
                let read = rw || attrs.contains(&"!\"air.read\"");
                let write = rw || attrs.contains(&"!\"air.write\"");
                let no_read = param
                    .split_whitespace()
                    .any(|w| matches!(w, "writeonly" | "readnone"));
                let no_write = param
                    .split_whitespace()
                    .any(|w| matches!(w, "readonly" | "readnone"));
                let binding = match space {
                    1 if read || write => Binding::Device {
                        tag: 1,
                        read: read && !no_read,
                        write: write && !no_write,
                    },
                    // A pointer into a constant array has no fixed buffer_size.
                    // Keep the address as a read-only arena binding. Unlike a
                    // scalar reference, it may be indexed by the shader.
                    2 if read && !write && !attrs.contains(&"!\"air.buffer_size\"") => {
                        Binding::Device {
                            tag: 2,
                            read: !no_read,
                            write: false,
                        }
                    }
                    2 if read
                        && !write
                        && (!no_read || unused)
                        && field(attrs, "!\"air.buffer_size\"")? == "i32 4" =>
                    {
                        Binding::Constant
                    }
                    _ => return Err(error(format!("unsupported AIR buffer {name}"))),
                };
                if buffers
                    .insert(
                        slot,
                        Arg {
                            ssa,
                            name,
                            ty,
                            binding,
                            unused,
                        },
                    )
                    .is_some()
                {
                    return Err(error(format!("duplicate AIR buffer slot {slot}")));
                }
            } else {
                if !param.starts_with("i32 ") || ty != Type::I32 {
                    return Err(error(format!("expected scalar thread index {name}")));
                }
                let binding = match *kind {
                    "!\"air.thread_position_in_grid\"" => Binding::GridIndex,
                    "!\"air.thread_position_in_threadgroup\"" => Binding::Special(Special::TidX),
                    "!\"air.threadgroup_position_in_grid\"" => Binding::Special(Special::CtaidX),
                    "!\"air.threads_per_threadgroup\"" => Binding::Special(Special::NtidX),
                    _ => return Err(error(format!("unsupported AIR argument {kind}"))),
                };
                builtins.push(Arg {
                    ssa,
                    name,
                    ty,
                    binding,
                    unused,
                });
            }
        }
        if seen.len() != params.len() {
            return Err(error("missing AIR argument metadata"));
        }
        if buffers.keys().copied().ne(0..buffers.len()) {
            return Err(error("AIR buffer slots must be contiguous from zero"));
        }
        Ok(buffers.into_values().chain(builtins).collect())
    }
}

/// Translate every entry in `!air.kernel` in order. Unsupported kernels fail the
/// whole import. The returned module has passed [Module::verify].
pub fn lower(src: &str) -> Result<Module> {
    let source = Source::parse(src)?;
    let mut kernels = Vec::new();
    for entry in source.node("!air.kernel")? {
        // A typed function pointer itself contains commas. Split it off before
        // decoding the three metadata fields that follow the @ sign.
        let (signature, fields) = source
            .tuple(entry)?
            .split_once(" @")
            .ok_or_else(|| error("missing AIR function pointer"))?;
        let fields = list(fields);
        let [name, outputs, args] = fields.as_slice() else {
            return Err(error("unsupported AIR entry metadata"));
        };
        let name = identifier(name)?;
        if !source.node(outputs)?.is_empty() {
            return Err(error("unexpected AIR kernel outputs"));
        }
        let f = source
            .functions
            .get(name)
            .ok_or_else(|| error(format!("missing definition for {name}")))?;
        if signature != "ptr" {
            let types = signature
                .strip_prefix("void (")
                .and_then(|v| v.strip_suffix(")*"))
                .ok_or_else(|| error("invalid AIR function pointer"))?;
            let types = list(types);
            let params = list(f.signature);
            if types.len() != params.len()
                || types
                    .iter()
                    .zip(params)
                    .any(|(t, p)| !p.strip_prefix(t).is_some_and(|rest| rest.starts_with(' ')))
            {
                return Err(error(format!("AIR function signature mismatch for {name}")));
            }
        }
        let kernel = source
            .arguments(f.signature, args)
            .and_then(|a| cfg::translate(name, f, &a, &source.globals))
            .map_err(|e| error(format!("{name}: {e}")))?;
        kernels.push(kernel);
    }
    if kernels.is_empty() {
        return Err(error("empty !air.kernel"));
    }
    let module = Module { kernels };
    module.verify()?;
    Ok(module)
}
