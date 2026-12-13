use std::fmt;
use std::str::FromStr;

use crate::ir::{
    Block, BlockId, Def, Edge, Float, Inst, Kernel, Layout, Memory, Module, Op, Param, StaticData,
    Terminator, Type, Uniformity, ValueId,
};
use crate::{Error, error};

impl fmt::Display for Type {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Scalar(ty) => write!(out, "{ty}"),
            Self::Vector(size, ty) => write!(out, "v{size}.{ty}"),
            Self::Ptr(space) => write!(out, "ptr.{space}"),
            Self::Fragment(size, ty) => write!(out, "frag{size}.{ty}"),
        }
    }
}

impl FromStr for Type {
    type Err = Error;

    fn from_str(token: &str) -> Result<Self, Error> {
        if let Some((head, tail)) = token.split_once('.') {
            if head == "ptr" {
                return Ok(Self::Ptr(tail.parse()?));
            }
            if let Some(size) = head.strip_prefix('v') {
                return Ok(Self::Vector(parse(size)?, tail.parse()?));
            }
            if let Some(size) = head.strip_prefix("frag") {
                return Ok(Self::Fragment(parse(size)?, tail.parse()?));
            }
        }
        Ok(Self::Scalar(token.parse()?))
    }
}

impl fmt::Display for Module {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(out, "kir 1")?;
        for kernel in &self.kernels {
            writeln!(
                out,
                "kernel {} {} {} {}",
                kernel.name, kernel.layout.shared, kernel.layout.local, kernel.layout.param
            )?;
            for param in &kernel.params {
                writeln!(
                    out,
                    "param {} {} {} {}",
                    param.name, param.ty, param.offset, param.size
                )?;
            }
            for object in &kernel.data {
                write!(
                    out,
                    "data {} {} {} {} {} ",
                    object.space, object.name, object.offset, object.size, object.alignment
                )?;
                if object.initial.is_empty() {
                    out.write_str("-")?;
                } else {
                    for byte in &object.initial {
                        write!(out, "{byte:02x}")?;
                    }
                }
                writeln!(out)?;
            }
            for (index, block) in kernel.blocks.iter().enumerate() {
                write!(out, "block ^{index}")?;
                defs(out, &block.args)?;
                writeln!(out)?;
                for inst in &block.insts {
                    write!(out, " ")?;
                    defs(out, &inst.results)?;
                    write!(out, " = {}", inst.op)?;
                    for id in &inst.args {
                        write!(out, " %{}", id.0)?;
                    }
                    writeln!(out)?;
                }
                match &block.term {
                    Terminator::Return => write!(out, "  ret")?,
                    Terminator::Unreachable => write!(out, "  unreachable")?,
                    Terminator::Branch(branch) => {
                        write!(out, "  br ")?;
                        edge(out, branch)?;
                    }
                    Terminator::Cond { pred, yes, no } => {
                        write!(out, "  cond %{} ", pred.0)?;
                        edge(out, yes)?;
                        write!(out, " | ")?;
                        edge(out, no)?;
                    }
                }
                writeln!(out)?;
            }
            writeln!(out, "end")?;
        }
        Ok(())
    }
}

fn defs(out: &mut fmt::Formatter<'_>, defs: &[Def]) -> fmt::Result {
    for def in defs {
        write!(out, " %{}:{}", def.id.0, def.ty)?;
        if def.uniformity != Uniformity::Unknown {
            write!(out, ":{}", def.uniformity)?;
        }
    }
    Ok(())
}

fn edge(out: &mut fmt::Formatter<'_>, edge: &Edge) -> fmt::Result {
    write!(out, "^{}", edge.target.0)?;
    for arg in &edge.args {
        write!(out, " %{}", arg.0)?;
    }
    Ok(())
}

impl fmt::Display for Op {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Const(bits) => write!(out, "const 0x{bits:x}"),
            Self::Undef => out.write_str("undef"),
            Self::Special(reg) => write!(out, "special {reg}"),
            Self::EnvReg(index) => write!(out, "envreg {index}"),
            Self::Trap => write!(out, "trap"),
            Self::NanoSleep => write!(out, "nanosleep"),
            Self::SurfaceAddress(n) => write!(out, "surface_address {n}"),
            Self::Sample(kind) => write!(out, "sample {kind}"),
            Self::OpaqueTexture(opcode) => write!(out, "texture {opcode}"),
            Self::Alu {
                kind,
                signed,
                signed_rhs,
                float,
            } => {
                write!(out, "alu {kind} {signed} {signed_rhs} {float}")
            }
            Self::Cmp { kind, signed, ftz } => write!(out, "cmp {kind} {signed} {ftz}"),
            Self::Convert {
                from_signed,
                to_signed,
                integral,
                float,
            } => {
                write!(out, "cvt {from_signed} {to_signed} {integral} {float}")
            }
            Self::Tf32(round) => write!(out, "tf32 {round}"),
            Self::UnpackE4m3 => out.write_str("unpack_e4m3"),
            Self::UnpackE5m2 => write!(out, "unpack_e5m2"),
            Self::PackE5m2 => write!(out, "pack_e5m2"),
            Self::PackE4m3 => out.write_str("pack_e4m3"),
            Self::Bitcast => out.write_str("bitcast"),
            Self::Pack => out.write_str("pack"),
            Self::Extract(index) => write!(out, "extract {index}"),
            Self::Select => out.write_str("select"),
            Self::Address => out.write_str("address"),
            Self::AddrBits => out.write_str("addrbits"),
            Self::SpaceCast => out.write_str("spacecast"),
            Self::IsSpace(space) => write!(out, "isspace {space}"),
            Self::Load(memory) => write!(out, "load {memory}"),
            Self::Store(memory) => write!(out, "store {memory}"),
            Self::Fence(memory) => write!(out, "fence {memory}"),
            Self::AsyncCopy { bytes, source } => write!(out, "async_copy {bytes} {source}"),
            Self::AsyncCommit => out.write_str("async_commit"),
            Self::AsyncWait(Some(count)) => write!(out, "async_wait {count}"),
            Self::AsyncWait(None) => out.write_str("async_wait_all"),
            Self::Atomic {
                kind,
                signed,
                memory,
            } => write!(out, "atomic {kind} {signed} {memory}"),
            Self::Barrier {
                kind,
                counted,
                aligned,
            } => {
                write!(out, "barrier {kind} {counted} {aligned}")
            }
            Self::Matrix(op, m) => write!(out, "matrix {op} {m}"),
            Self::MovMatrix => write!(out, "movmatrix"),
            Self::WarpBarrier => out.write_str("warpbarrier"),
            Self::Shuffle(mode) => write!(out, "shuffle {mode}"),
            Self::Vote(mode) => write!(out, "vote {mode}"),
            Self::ActiveMask => out.write_str("activemask"),
            Self::Match { all } => write!(out, "match {all}"),
            Self::Redux { kind, signed } => write!(out, "redux {kind} {signed}"),
            Self::Opaque { opcode, space } => {
                if let Some(space) = space {
                    write!(out, "opaque {opcode} {space}")
                } else {
                    write!(out, "opaque {opcode} -")
                }
            }
        }
    }
}

impl fmt::Display for Float {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{} {} {}", self.round, self.ftz, self.sat)
    }
}

impl fmt::Display for Memory {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(out, "{} {}", self.scope, self.order)
    }
}

impl FromStr for Module {
    type Err = Error;

    fn from_str(source: &str) -> Result<Self, Error> {
        let mut lines = Lines(source.lines().enumerate());
        if lines.next()?.1 != "kir 1" {
            return Err(error("expected kir 1 header"));
        }
        let mut kernels = Vec::new();
        while let Some((line, head)) = lines.optional() {
            kernels.push(
                parse_kernel(head, &mut lines)
                    .map_err(|why| error(format!("kernel starting at line {line}: {why}")))?,
            );
        }
        let module = Self { kernels };
        module.verify()?;
        Ok(module)
    }
}

struct Lines<'a>(std::iter::Enumerate<std::str::Lines<'a>>);

impl<'a> Lines<'a> {
    fn optional(&mut self) -> Option<(usize, &'a str)> {
        self.0.find_map(|(line, text)| {
            let text = text.trim();
            (!text.is_empty() && !text.starts_with("//")).then_some((line + 1, text))
        })
    }

    fn next(&mut self) -> Result<(usize, &'a str), Error> {
        self.optional()
            .ok_or_else(|| error("unexpected end of KIR"))
    }
}

fn parse_kernel(head: &str, lines: &mut Lines<'_>) -> Result<Kernel, Error> {
    let mut tokens = Tokens(head.split_whitespace());
    tokens.expect("kernel")?;
    let name = tokens.next()?.to_owned();
    let layout = Layout {
        shared: tokens.get()?,
        local: tokens.get()?,
        param: tokens.get()?,
    };
    tokens.finish()?;
    let mut params = Vec::new();
    let mut data = Vec::new();
    let mut blocks = Vec::new();
    loop {
        let (line, text) = lines.next()?;
        let mut tokens = Tokens(text.split_whitespace());
        match tokens.next()? {
            "param" if blocks.is_empty() => {
                params.push(Param {
                    name: tokens.next()?.to_owned(),
                    ty: tokens.get()?,
                    offset: tokens.get()?,
                    size: tokens.get()?,
                });
                tokens.finish()?;
            }
            "data" if blocks.is_empty() => {
                let space = tokens.get()?;
                let name = tokens.next()?.to_owned();
                let offset = tokens.get()?;
                let size = tokens.get()?;
                let alignment = tokens.get()?;
                let initial = decode_hex(tokens.next()?)?;
                tokens.finish()?;
                data.push(StaticData {
                    name,
                    space,
                    offset,
                    size,
                    alignment,
                    initial,
                });
            }
            "block" => {
                if block_id(tokens.next()?)?.0 != blocks.len() {
                    return Err(error(format!(
                        "line {line}: blocks must be numbered consecutively"
                    )));
                }
                let args = tokens.0.map(parse_def).collect::<Result<_, _>>()?;
                blocks.push(parse_block(lines, args)?);
            }
            "end" => {
                tokens.finish()?;
                return Ok(Kernel {
                    name,
                    layout,
                    params,
                    data,
                    blocks,
                });
            }
            _ => {
                return Err(error(format!(
                    "line {line}: expected param, data, block, or end"
                )));
            }
        }
    }
}

fn decode_hex(token: &str) -> Result<Vec<u8>, Error> {
    if token == "-" {
        return Ok(Vec::new());
    }
    let (pairs, rest) = token.as_bytes().as_chunks::<2>();
    if !rest.is_empty() {
        return Err(error("initializer must be pairs of hex digits"));
    }
    let digit = |byte: u8| {
        char::from(byte)
            .to_digit(16)
            .ok_or_else(|| error("invalid initializer byte"))
    };
    pairs
        .iter()
        .map(|&[a, b]| Ok(((digit(a)? << 4) | digit(b)?) as u8))
        .collect()
}

fn parse_block(lines: &mut Lines<'_>, args: Vec<Def>) -> Result<Block, Error> {
    let mut insts = Vec::new();
    loop {
        let (line, text) = lines.next()?;
        if let Some((defs, body)) = text.split_once('=') {
            insts.push(parse_inst(defs, body).map_err(|why| error(format!("line {line}: {why}")))?);
        } else {
            let term = parse_term(text).map_err(|why| error(format!("line {line}: {why}")))?;
            return Ok(Block { args, insts, term });
        }
    }
}

fn parse_term(text: &str) -> Result<Terminator, Error> {
    let mut parts = text.split_whitespace();
    match parts.next() {
        Some("ret") if parts.next().is_none() => Ok(Terminator::Return),
        Some("unreachable") if parts.next().is_none() => Ok(Terminator::Unreachable),
        Some("br") => Ok(Terminator::Branch(parse_edge(parts)?)),
        Some("cond") => {
            let pred = id(parts.next().ok_or_else(|| error("expected condition"))?)?;
            let yes = parse_edge(parts.by_ref().take_while(|token| *token != "|"))?;
            let no = parse_edge(parts)?;
            Ok(Terminator::Cond { pred, yes, no })
        }
        _ => Err(error("expected instruction or terminator")),
    }
}

fn parse_edge<'a>(mut tokens: impl Iterator<Item = &'a str>) -> Result<Edge, Error> {
    let target = block_id(
        tokens
            .next()
            .ok_or_else(|| error("expected block target"))?,
    )?;
    Ok(Edge {
        target,
        args: tokens.map(id).collect::<Result<_, _>>()?,
    })
}

fn parse_def(token: &str) -> Result<Def, Error> {
    let mut parts = token.split(':');
    let id = id(parts.next().unwrap_or_default())?;
    let ty = parse(
        parts
            .next()
            .ok_or_else(|| error("expected definition type"))?,
    )?;
    let uniformity = parts
        .next()
        .map(parse)
        .transpose()?
        .unwrap_or(Uniformity::Unknown);
    if parts.next().is_some() {
        return Err(error("extra definition attributes"));
    }
    Ok(Def { id, ty, uniformity })
}

fn id(token: &str) -> Result<ValueId, Error> {
    Ok(ValueId(parse(
        token
            .strip_prefix('%')
            .ok_or_else(|| error("expected SSA value"))?,
    )?))
}

fn block_id(token: &str) -> Result<BlockId, Error> {
    Ok(BlockId(parse(
        token
            .strip_prefix('^')
            .ok_or_else(|| error("expected block ID"))?,
    )?))
}

fn parse<T: FromStr>(token: &str) -> Result<T, Error> {
    token
        .parse()
        .map_err(|_| error(format!("invalid token {token}")))
}

struct Tokens<'a>(std::str::SplitWhitespace<'a>);

impl<'a> Tokens<'a> {
    fn next(&mut self) -> Result<&'a str, Error> {
        self.0.next().ok_or_else(|| error("expected another token"))
    }

    fn get<T: FromStr>(&mut self) -> Result<T, Error> {
        parse(self.next()?)
    }

    fn expect(&mut self, expected: &str) -> Result<(), Error> {
        if self.next()? != expected {
            return Err(error(format!("expected {expected}")));
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), Error> {
        if let Some(token) = self.0.next() {
            return Err(error(format!("unexpected token {token}")));
        }
        Ok(())
    }

    fn float(&mut self) -> Result<Float, Error> {
        Ok(Float {
            round: self.get()?,
            ftz: self.get()?,
            sat: self.get()?,
        })
    }

    fn memory(&mut self) -> Result<Memory, Error> {
        Ok(Memory {
            scope: self.get()?,
            order: self.get()?,
        })
    }
}

fn parse_inst(defs: &str, body: &str) -> Result<Inst, Error> {
    let results = defs
        .split_whitespace()
        .map(parse_def)
        .collect::<Result<_, _>>()?;
    let mut tokens = Tokens(body.split_whitespace());
    let op = match tokens.next()? {
        "const" => {
            let token = tokens.next()?;
            let bits = if let Some(hex) = token.strip_prefix("0x") {
                u64::from_str_radix(hex, 16).map_err(|_| error("invalid hex constant"))?
            } else {
                parse(token)?
            };
            Op::Const(bits)
        }
        "undef" => Op::Undef,
        "special" => Op::Special(tokens.get()?),
        "envreg" => Op::EnvReg(tokens.get()?),
        "trap" => Op::Trap,
        "nanosleep" => Op::NanoSleep,
        "surface_address" => Op::SurfaceAddress(tokens.get()?),
        "sample" => Op::Sample(tokens.get()?),
        "texture" => Op::OpaqueTexture(tokens.get()?),
        "alu" => Op::Alu {
            kind: tokens.get()?,
            signed: tokens.get()?,
            signed_rhs: tokens.get()?,
            float: tokens.float()?,
        },
        "cmp" => Op::Cmp {
            kind: tokens.get()?,
            signed: tokens.get()?,
            ftz: tokens.get()?,
        },
        "cvt" => Op::Convert {
            from_signed: tokens.get()?,
            to_signed: tokens.get()?,
            integral: tokens.get()?,
            float: tokens.float()?,
        },
        "tf32" => Op::Tf32(tokens.get()?),
        "unpack_e4m3" => Op::UnpackE4m3,
        "unpack_e5m2" => Op::UnpackE5m2,
        "pack_e5m2" => Op::PackE5m2,
        "pack_e4m3" => Op::PackE4m3,
        "bitcast" => Op::Bitcast,
        "pack" => Op::Pack,
        "extract" => Op::Extract(tokens.get()?),
        "select" => Op::Select,
        "address" => Op::Address,
        "addrbits" => Op::AddrBits,
        "spacecast" => Op::SpaceCast,
        "isspace" => Op::IsSpace(tokens.get()?),
        "load" => Op::Load(tokens.memory()?),
        "store" => Op::Store(tokens.memory()?),
        "fence" => Op::Fence(tokens.memory()?),
        "async_copy" => Op::AsyncCopy {
            bytes: tokens.get()?,
            source: tokens.get()?,
        },
        "async_commit" => Op::AsyncCommit,
        "async_wait" => Op::AsyncWait(Some(tokens.get()?)),
        "async_wait_all" => Op::AsyncWait(None),
        "atomic" => Op::Atomic {
            kind: tokens.get()?,
            signed: tokens.get()?,
            memory: tokens.memory()?,
        },
        "barrier" => Op::Barrier {
            kind: tokens.get()?,
            counted: tokens.get()?,
            aligned: tokens.get()?,
        },
        "warpbarrier" => Op::WarpBarrier,
        "matrix" => Op::Matrix(tokens.get()?, tokens.get()?),
        "movmatrix" => Op::MovMatrix,
        "shuffle" => Op::Shuffle(tokens.get()?),
        "vote" => Op::Vote(tokens.get()?),
        "activemask" => Op::ActiveMask,
        "match" => Op::Match { all: tokens.get()? },
        "redux" => Op::Redux {
            kind: tokens.get()?,
            signed: tokens.get()?,
        },
        "opaque" => {
            let opcode = tokens.next()?.to_owned();
            let space = match tokens.next()? {
                "-" => None,
                name => Some(parse(name)?),
            };
            Op::Opaque { opcode, space }
        }
        name => return Err(error(format!("unknown KIR operation {name}"))),
    };
    Ok(Inst {
        results,
        op,
        args: tokens.0.map(id).collect::<Result<_, _>>()?,
    })
}
