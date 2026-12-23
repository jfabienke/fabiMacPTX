mod link;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::{Entry, Guard, Instruction, Item, Object, Register};
use crate::ir::{Scalar, Space, Type};
use crate::{Error, error};

/// A source entry with enough module context to parse it independently.
pub struct TextEntry<'a> {
    pub name: &'a str,
    address_bits: u32,
    params: Vec<&'a str>,
    body: Vec<&'a str>,
    objects: Vec<Object>,
    functions: Arc<Vec<Vec<&'a str>>>,
}

impl TextEntry<'_> {
    /// Parses this entry into normalized declarations and instructions.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid declaration or unsupported source syntax.
    pub fn parse(&self) -> Result<Entry, Error> {
        let mut entry = self.parse_body()?;
        // Reserve storage once, including calls inside inlined destructors.
        link::heap::lower(&mut entry)?;
        Ok(entry)
    }

    fn parse_body(&self) -> Result<Entry, Error> {
        let params = split(&self.params)
            .map(|param| object(param, Space::Param))
            .collect::<Result<Vec<_>, _>>()?;
        let mut prototypes = HashMap::new();
        let mut objects = self.objects.clone();
        let mut registers = Vec::new();
        let mut body = Vec::new();
        let mut cursor = 0;
        let mut names = Scopes::new();
        while cursor < self.body.len() {
            let tokens = &self.body[cursor..];
            match tokens {
                ["{", ..] => {
                    names.push();
                    cursor += 1;
                }
                ["}", ..] => {
                    names.pop()?;
                    cursor += 1;
                }
                [label, ":", ..] => {
                    body.push(Item::Label((*label).to_owned()));
                    cursor += 2;
                }
                [".loc" | ".file" | ".pragma", _, ..] => {
                    // Lexing removes line-based debug directives; pragmas are statements.
                    let end = tokens
                        .iter()
                        .position(|&s| s == ";")
                        .ok_or_else(|| error("unterminated pragma"))?;
                    cursor += end + 1;
                }
                _ => {
                    let end = tokens.iter().position(|&s| s == ";").ok_or_else(|| {
                        error(format!(
                            "unterminated statement starting with {}",
                            tokens[0]
                        ))
                    })?;
                    let stmt = &tokens[..end];
                    cursor += end + 1;
                    if stmt.is_empty() {
                        continue;
                    }
                    if stmt[0] == ".callprototype" {
                        let Some(Item::Label(name)) = body.pop() else {
                            return Err(error("missing call prototype label"));
                        };
                        if prototypes
                            .insert(name, link::signature(&stmt[1..])?)
                            .is_some()
                        {
                            return Err(error("duplicate call prototype"));
                        }
                    } else if stmt[0] == ".reg" {
                        for mut reg in parse_registers(&stmt[1..])? {
                            reg.name = names.declare(reg.name)?;
                            registers.push(reg);
                        }
                    } else if let Some(space) = statement_space(stmt) {
                        let mut object = object(stmt, space)?;
                        object.name = names.declare(object.name)?;
                        objects.push(object);
                    } else {
                        body.push(Item::Inst(instruction(stmt, &names)?));
                    }
                }
            }
        }
        let mut entry = Entry {
            name: self.name.to_owned(),
            address_bits: self.address_bits,
            params,
            objects,
            registers,
            body,
        };
        if !self.functions.is_empty() {
            link::resolve(&mut entry, &self.functions, &prototypes)?;
        }
        Ok(entry)
    }
}

/// Finds kernel entries in PTX source, retaining enough context for per-entry diagnostics.
///
/// # Errors
///
/// Returns an error if an entry header or enclosing delimiter is incomplete.
pub fn text_entries(source: &str) -> Result<Vec<TextEntry<'_>>, Error> {
    let tokens = lex(source)?;
    let address_bits = tokens
        .windows(2)
        .find(|pair| pair[0] == ".address_size")
        .map_or(Ok(64), |pair| number(pair[1]))?;
    let mut entries = Vec::new();
    let mut functions = Vec::new();
    let mut objects = Vec::new();
    let mut cursor = 0;
    while let Some(&token) = tokens.get(cursor) {
        if token == ".entry" {
            let name = *tokens
                .get(cursor + 1)
                .ok_or_else(|| error("missing entry name"))?;
            let start = cursor + 2;
            if tokens.get(start) != Some(&"(") {
                return Err(error(format!("{name}: expected parameter list")));
            }
            let params_end = closing(&tokens, start, "(", ")")?;
            let body_start = (params_end + 1..tokens.len())
                .find(|&index| matches!(tokens[index], "{" | ";" | ".entry"))
                .filter(|&index| tokens[index] == "{")
                .ok_or_else(|| error(format!("{name}: expected entry body")))?;
            let end = closing(&tokens, body_start, "{", "}")?;
            entries.push(TextEntry {
                name,
                address_bits,
                params: tokens[start + 1..params_end].to_vec(),
                body: tokens[body_start + 1..end].to_vec(),
                objects: Vec::new(),
                functions: Arc::default(),
            });
            cursor = end + 1;
        } else if token == ".func" {
            if let Some(offset) = tokens[cursor..]
                .iter()
                .position(|&s| matches!(s, "{" | ";"))
            {
                let begin = cursor + 1;
                cursor += offset;
                if tokens[cursor] == "{" {
                    cursor = closing(&tokens, cursor, "{", "}")?;
                    functions.push(tokens[begin..=cursor].to_vec());
                }
            }
            cursor += 1;
        } else if matches!(
            token,
            ".shared" | ".global" | ".const" | ".local" | ".extern"
        ) {
            if let Some(offset) = tokens[cursor..].iter().position(|&s| s == ";") {
                let stmt = &tokens[cursor..cursor + offset];
                if let Some(space) = statement_space(stmt)
                    && let Ok(object) = object(stmt, space)
                {
                    objects.push(object);
                    cursor += offset;
                }
            }
            cursor += 1;
        } else {
            cursor += 1;
        }
    }
    let functions = Arc::new(functions);
    for entry in &mut entries {
        entry.objects = objects.clone();
        entry.functions = Arc::clone(&functions);
    }
    Ok(entries)
}

fn lex(source: &str) -> Result<Vec<&str>, Error> {
    let mut tokens = Vec::new();
    let input = source.as_bytes();
    const DELIMITERS: [bool; 256] = {
        let bytes = b"()[]{}<>;,:|=+!@";
        let mut table = [false; 256];
        let mut pos = 0;
        while pos < bytes.len() {
            table[bytes[pos] as usize] = true;
            pos += 1;
        }
        table
    };
    let mut i = 0;
    while i < input.len() {
        let start = i;
        let byte = input[i];
        if byte.is_ascii_whitespace() {
            i += 1;
        } else if input[start..].starts_with(b"//") {
            i += source[i..].find('\n').unwrap_or(input.len() - i);
        } else if input[start..].starts_with(b"/*") {
            i += 2
                + source[i + 2..]
                    .find("*/")
                    .ok_or_else(|| error("unterminated PTX comment"))?
                + 2;
        } else if byte == b'"' {
            i += 1;
            while i < input.len() && input[i] != b'"' {
                i += if input[i] == b'\\' && i + 1 < input.len() {
                    2
                } else {
                    1
                };
            }
            if i == input.len() {
                return Err(error("unterminated PTX string"));
            }
            i += 1;
            tokens.push(&source[start..i]);
        } else if DELIMITERS[byte as usize] {
            i += 1;
            tokens.push(&source[start..i]);
        } else {
            i += 1;
            while i < input.len() && !input[i].is_ascii_whitespace() {
                // PTX scoped-space modifiers such as shared::cta belong to one token.
                if input[i] == b':' && input.get(i + 1) == Some(&b':') {
                    i += 2;
                } else if DELIMITERS[input[i] as usize]
                    || (input[i] == b'/' && matches!(input.get(i + 1), Some(b'/' | b'*')))
                {
                    break;
                } else {
                    i += 1;
                }
            }
            let word = &source[start..i];
            if matches!(word, ".loc" | ".file") {
                i += source[i..].find('\n').unwrap_or(input.len() - i);
            } else {
                tokens.push(word);
            }
        }
    }
    Ok(tokens)
}

fn closing(tokens: &[&str], start: usize, open: &str, close: &str) -> Result<usize, Error> {
    let mut depth = 1;
    for (index, token) in tokens.iter().enumerate().skip(start + 1) {
        if *token == open {
            depth += 1;
        } else if *token == close {
            depth -= 1;
            if depth == 0 {
                return Ok(index);
            }
        }
    }
    Err(error(format!("unclosed {open}")))
}

fn split<'a, 'b>(tokens: &'a [&'b str]) -> impl Iterator<Item = &'a [&'b str]> {
    let mut depth: i32 = 0;
    tokens
        .split(move |&token| {
            match token {
                "{" | "(" | "[" => depth += 1,
                "}" | ")" | "]" => depth -= 1,
                "," => return depth == 0,
                _ => {}
            }
            false
        })
        .filter(|_| !tokens.is_empty())
}

fn instruction(tokens: &[&str], names: &Scopes) -> Result<Instruction, Error> {
    let (guard, rest) = match tokens {
        ["@", "!", register, rest @ ..] => (
            Some(Guard {
                register: names.resolve(register).to_owned(),
                inverted: true,
            }),
            rest,
        ),
        ["@", register, rest @ ..] => (
            Some(Guard {
                register: names.resolve(register).to_owned(),
                inverted: false,
            }),
            rest,
        ),
        _ => (None, tokens),
    };
    let (opcode, operands) = rest.split_first().ok_or_else(|| error("missing opcode"))?;
    let operands = split(operands)
        .map(|operand| names.operand(operand))
        .collect();
    Ok(Instruction {
        opcode: (*opcode).to_owned(),
        operands,
        guard,
    })
}

pub(super) fn statement_space(tokens: &[&str]) -> Option<Space> {
    tokens
        .iter()
        .take_while(|token| token.starts_with('.'))
        .find_map(|token| space(&token[1..]))
}

pub(super) fn space(token: &str) -> Option<Space> {
    match token {
        "shared::cta" => Some(Space::Shared),
        "param::entry" | "param::func" => Some(Space::Param),
        _ => Space::from_token(token),
    }
}

#[derive(Clone, Copy)]
pub(super) struct PtxType {
    pub ty: Type,
    pub signed: bool,
}

impl PtxType {
    pub fn raw(ty: impl Into<Type>) -> Self {
        Self {
            ty: ty.into(),
            signed: false,
        }
    }
}

pub(super) fn ptx_type(token: &str) -> Option<PtxType> {
    if let Some(scalar) = match token {
        "pred" => Some(Scalar::Pred),
        "b8" | "s8" | "u8" => Some(Scalar::I8),
        "b16" | "s16" | "u16" => Some(Scalar::I16),
        "b32" | "s32" | "u32" => Some(Scalar::I32),
        "b64" | "s64" | "u64" => Some(Scalar::I64),
        "f16" => Some(Scalar::F16),
        "bf16" => Some(Scalar::Bf16),
        "f32" => Some(Scalar::F32),
        "f64" => Some(Scalar::F64),
        _ => None,
    } {
        Some(PtxType {
            ty: scalar.into(),
            signed: token.starts_with('s'),
        })
    } else {
        match token {
            "f16x2" => Some(PtxType::raw(Type::Vector(2, Scalar::F16))),
            "bf16x2" => Some(PtxType::raw(Type::Vector(2, Scalar::Bf16))),
            _ => None,
        }
    }
}

fn object(stmt: &[&str], space: Space) -> Result<Object, Error> {
    let index = stmt
        .iter()
        .position(|token| token.starts_with('.') && ptx_type(&token[1..]).is_some())
        .ok_or_else(|| error(format!("missing type in declaration {stmt:?}")))?;
    let mut ty = ptx_type(&stmt[index][1..])
        .ok_or_else(|| error("invalid storage type"))?
        .ty;
    if index > 0
        && let Some(width) = stmt[index - 1].strip_prefix(".v")
    {
        let element = ty.scalar().ok_or_else(|| error("invalid storage vector"))?;
        ty = Type::Vector(number(width)?, element);
    }
    let mut trailer = &stmt[index + 1..];
    let mut align = stmt[..index]
        .windows(2)
        .find(|pair| pair[0] == ".align")
        .map(|pair| number(pair[1]))
        .transpose()?
        .unwrap_or(ty.bits().div_ceil(8) as usize);
    if trailer.first() == Some(&".ptr") {
        trailer = &trailer[1..];
        if trailer
            .first()
            .is_some_and(|s| s.starts_with('.') && self::space(&s[1..]).is_some())
        {
            trailer = &trailer[1..];
        }
        if trailer.starts_with(&[".align"]) && trailer.len() >= 2 {
            // This alignment belongs to the pointed-to storage.
            trailer = &trailer[2..];
        }
        align = ty.bits().div_ceil(8) as usize;
    }
    let name = trailer
        .first()
        .ok_or_else(|| error("missing object name"))?;
    let mut count = 1usize;
    trailer = &trailer[1..];
    while let Some(rest) = trailer.strip_prefix(&["["]) {
        match rest {
            ["]", tail @ ..] => {
                count = 0;
                trailer = tail;
            }
            [extent, "]", tail @ ..] => {
                count = count
                    .checked_mul(number(extent)?)
                    .ok_or_else(|| error("array size overflow"))?;
                trailer = tail;
            }
            _ => return Err(error("invalid array declaration")),
        }
    }
    let initializer = trailer
        .strip_prefix(&["="])
        .map(|tokens| Arc::from(tokens.join(" ")));
    if initializer.is_none() && !trailer.is_empty() {
        return Err(error(format!(
            "unsupported declaration trailer {trailer:?}"
        )));
    }
    let size = count
        .checked_mul(ty.bits().div_ceil(8) as usize)
        .ok_or_else(|| error("storage size overflow"))?;
    Ok(Object {
        name: (*name).to_owned(),
        space,
        ty,
        size,
        align,
        external: stmt.contains(&".extern"),
        initializer,
    })
}

fn parse_registers(tokens: &[&str]) -> Result<Vec<Register>, Error> {
    let (ty, names) = tokens
        .split_first()
        .ok_or_else(|| error("empty register declaration"))?;
    let ty = ty
        .strip_prefix('.')
        .and_then(ptx_type)
        .ok_or_else(|| error(format!("unknown register type {ty}")))?
        .ty;
    let mut regs = Vec::new();
    for spec in split(names) {
        match spec {
            [name] => regs.push(Register {
                name: (*name).to_owned(),
                ty,
            }),
            [name, "<", count, ">"] => {
                let count = number::<u32>(count)?;
                if count > 100_000 {
                    return Err(error("register group too large"));
                }
                regs.extend((0..count).map(|id| Register {
                    name: format!("{name}{id}"),
                    ty,
                }));
            }
            _ => return Err(error(format!("invalid register declaration {spec:?}"))),
        }
    }
    Ok(regs)
}

fn number<T: std::str::FromStr>(token: &str) -> Result<T, Error> {
    token
        .parse()
        .map_err(|_| error(format!("invalid PTX number {token}")))
}

pub(super) struct Scopes {
    root: HashSet<String>,
    scopes: Vec<HashMap<String, String>>,
    serial: usize,
}

impl Scopes {
    pub fn new() -> Self {
        Self {
            root: HashSet::new(),
            scopes: Vec::new(),
            serial: 0,
        }
    }

    pub fn push(&mut self) {
        self.scopes.push(HashMap::new());
    }

    pub fn pop(&mut self) -> Result<(), Error> {
        if self.scopes.is_empty() {
            return Err(error("unbalanced PTX block scope"));
        }
        self.scopes.pop();
        Ok(())
    }

    fn declare(&mut self, name: String) -> Result<String, Error> {
        // Root names never change. Only nested scopes need a substitution map.
        let Some(scope) = self.scopes.last_mut() else {
            if !self.root.insert(name.clone()) {
                return Err(error(format!("duplicate declaration {name}")));
            }
            return Ok(name);
        };
        self.serial += 1;
        let renamed = format!("{name}:kir{}", self.serial);
        if scope.insert(name.clone(), renamed.clone()).is_some() {
            return Err(error(format!("duplicate declaration {name}")));
        }
        Ok(renamed)
    }

    pub fn resolve<'a>(&'a self, name: &'a str) -> &'a str {
        self.scopes
            .iter()
            .rev()
            .find_map(|scope| scope.get(name))
            .map_or(name, String::as_str)
    }

    fn operand(&self, tokens: &[&str]) -> String {
        if self.scopes.is_empty() {
            return tokens.concat();
        }
        let mut result = String::new();
        for &token in tokens {
            if let Some((base, rest)) = token.split_once('-')
                && !base.is_empty()
            {
                result.push_str(self.resolve(base));
                result.push('-');
                result.push_str(rest);
            } else {
                result.push_str(self.resolve(token));
            }
        }
        result
    }
}
