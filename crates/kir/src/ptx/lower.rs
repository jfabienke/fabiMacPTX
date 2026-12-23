use std::collections::{BTreeMap, HashMap, VecDeque};

use super::source::{PtxType, ptx_type, space};
use super::{Entry, Guard, Instruction, Item, LowerError, Object, PtxInput};
use crate::ir::{
    Alu, Atomic, Barrier, Block, BlockId, Cmp, CopySource, Def, Edge, Float, Inst, Kernel, Layout,
    Memory, Module, Op, Ordering, Param, Rounding, Scalar, Scope, Space, Special, StaticData,
    Terminator, Type,
};
use crate::softfloat::{self, mask};
use crate::{Error, error};

/// Lowers all kernel entries supplied by a PTX input adapter.
///
/// # Errors
///
/// Returns an error for an unsupported instruction, invalid PTX, or invalid generated KIR.
pub fn lower(input: &(impl PtxInput + ?Sized)) -> Result<Module, LowerError> {
    let entries = input
        .normalize()
        .map_err(|why| failure("PTX module", None, why))?;
    let kernels = entries.iter().map(lower_entry).collect::<Result<_, _>>()?;
    let module = Module { kernels };
    // lower_entry already verified each kernel with entry-specific diagnostics.
    module
        .verify_links()
        .map_err(|why| failure("PTX module", None, why))?;
    Ok(module)
}

/// Lowers a single normalized PTX entry to SSA.
///
/// # Errors
///
/// Returns an error identifying the first instruction that cannot be lowered.
pub fn lower_entry(entry: &Entry) -> Result<Kernel, LowerError> {
    let mut lower = Lowerer::new(entry).map_err(|why| failure(&entry.name, None, why))?;
    let (plan, labels) = plan(entry)?;
    lower.blocks.resize_with(plan.len(), State::default);
    let mut jumps = Vec::with_capacity(plan.len());
    let mut arg_types = Vec::new();
    for (index, block) in plan.iter().enumerate() {
        lower.cur = index;
        for item in &block.code {
            let inst = match item {
                Item::Inst(inst) => inst,
                Item::Rejected { opcode, reason } => {
                    return Err(failure(&entry.name, Some(opcode), reason.clone()));
                }
                Item::Label(_) => unreachable!("labels split planned blocks"),
            };
            let start = lower.blocks[index].code.len();
            lower
                .instruction(inst)
                .and_then(|()| lower.check_types(start, &mut arg_types))
                .map_err(|why| failure(&entry.name, Some(&inst.opcode), why))?;
        }
        let jump = lower
            .jump(&block.term, &labels)
            .map_err(|why| failure(&entry.name, block.term.opcode(), why))?;
        jumps.push(jump);
    }
    let kernel = lower
        .finish(jumps)
        .map_err(|why| failure(&entry.name, None, why))?;
    kernel
        .verify()
        .map_err(|why| failure(&entry.name, None, why))?;
    Ok(kernel)
}

fn failure(entry: &str, opcode: Option<&str>, reason: Error) -> LowerError {
    LowerError {
        entry: entry.to_owned(),
        opcode: opcode.map(str::to_owned),
        reason,
    }
}

#[derive(Clone, Copy)]
enum Target<'a> {
    Block(usize),
    Label(&'a str),
}

enum PlanTerm<'a> {
    Ret,
    Branch(Target<'a>, Option<&'a str>),
    Cond(&'a Guard, Target<'a>, Target<'a>, &'a str),
}

impl PlanTerm<'_> {
    fn opcode(&self) -> Option<&str> {
        match self {
            Self::Ret => None,
            Self::Branch(_, opcode) => *opcode,
            Self::Cond(_, _, _, opcode) => Some(opcode),
        }
    }
}

struct PlanBlock<'a> {
    code: Vec<&'a Item>,
    term: PlanTerm<'a>,
}

type Labels<'a> = HashMap<&'a str, usize>;

fn plan(entry: &Entry) -> Result<(Vec<PlanBlock<'_>>, Labels<'_>), LowerError> {
    let mut blocks = vec![PlanBlock {
        code: Vec::new(),
        term: PlanTerm::Branch(Target::Block(1), None),
    }];
    let mut code = Vec::new();
    let mut labels = HashMap::new();
    for item in &entry.body {
        let next = Target::Block(blocks.len() + 1);
        let inst = match item {
            Item::Label(label) => {
                if !code.is_empty() {
                    blocks.push(PlanBlock {
                        code: std::mem::take(&mut code),
                        term: PlanTerm::Branch(next, None),
                    });
                }
                if labels.insert(label.as_str(), blocks.len()).is_some() {
                    return Err(failure(
                        &entry.name,
                        None,
                        error(format!("duplicate label {label}")),
                    ));
                }
                continue;
            }
            Item::Inst(inst) => inst,
            Item::Rejected { .. } => {
                code.push(item);
                continue;
            }
        };
        match inst.opcode.as_str() {
            "bra" | "bra.uni" if inst.operands.len() == 1 => {
                let target = Target::Label(&inst.operands[0]);
                let term = if let Some(guard) = &inst.guard {
                    PlanTerm::Cond(guard, target, next, &inst.opcode)
                } else {
                    PlanTerm::Branch(target, Some(&inst.opcode))
                };
                blocks.push(PlanBlock {
                    code: std::mem::take(&mut code),
                    term,
                });
            }
            "ret" | "ret.uni" | "exit" if inst.operands.is_empty() => {
                if let Some(guard) = &inst.guard {
                    let after = Target::Block(blocks.len() + 2);
                    let term = PlanTerm::Cond(guard, next, after, &inst.opcode);
                    blocks.push(PlanBlock {
                        code: std::mem::take(&mut code),
                        term,
                    });
                }
                blocks.push(PlanBlock {
                    code: std::mem::take(&mut code),
                    term: PlanTerm::Ret,
                });
            }
            _ if inst.guard.is_some() => {
                let guard = inst
                    .guard
                    .as_ref()
                    .expect("guard present in this match arm");
                let after = Target::Block(blocks.len() + 2);
                let term = PlanTerm::Cond(guard, next, after, &inst.opcode);
                blocks.push(PlanBlock {
                    code: std::mem::take(&mut code),
                    term,
                });
                blocks.push(PlanBlock {
                    code: vec![item],
                    term: PlanTerm::Branch(after, None),
                });
            }
            _ => code.push(item),
        }
    }
    blocks.push(PlanBlock {
        code,
        term: PlanTerm::Ret,
    });
    Ok((blocks, labels))
}

#[derive(Clone, Copy)]
enum Jump {
    Ret,
    Br(usize),
    Cond(Def, usize, usize),
}

impl Jump {
    fn targets(self) -> impl Iterator<Item = usize> {
        match self {
            Self::Ret => [None, None],
            Self::Br(target) => [Some(target), None],
            Self::Cond(_, yes, no) => [Some(yes), Some(no)],
        }
        .into_iter()
        .flatten()
    }
}

#[derive(Default)]
struct State<'a> {
    incoming: BTreeMap<&'a str, Def>,
    current: HashMap<&'a str, Def>,
    code: Vec<Inst>,
}

#[derive(Clone, Copy)]
struct Symbol<'a> {
    offset: u64,
    space: Space,
    size: usize,
    object: &'a Object,
}

struct Lowerer<'a> {
    entry: &'a Entry,
    regs: HashMap<&'a str, Type>,
    symbols: HashMap<&'a str, Symbol<'a>>,
    data: BTreeMap<String, StaticData>,
    params: Vec<Param>,
    layout: Layout,
    blocks: Vec<State<'a>>,
    cur: usize,
    types: Vec<Type>,
}

impl<'a> Lowerer<'a> {
    fn new(entry: &'a Entry) -> Result<Self, Error> {
        if !matches!(entry.address_bits, 32 | 64) {
            return Err(error("address size must be 32 or 64"));
        }
        let mut lower = Self {
            entry,
            regs: HashMap::with_capacity(entry.registers.len()),
            symbols: HashMap::new(),
            data: BTreeMap::new(),
            params: Vec::with_capacity(entry.params.len()),
            layout: Layout::default(),
            blocks: Vec::new(),
            cur: 0,
            types: Vec::with_capacity(entry.body.len()),
        };
        for reg in &entry.registers {
            if lower.regs.insert(&reg.name, reg.ty).is_some() {
                return Err(error(format!("duplicate register {}", reg.name)));
            }
        }
        let mut global = 0;
        let mut constant = 0;
        let mut dynamic = Vec::new();
        for (object, is_arg) in entry
            .params
            .iter()
            .map(|object| (object, true))
            .chain(entry.objects.iter().map(|object| (object, false)))
        {
            if object.external && object.space == Space::Shared && object.size == 0 {
                dynamic.push(object);
                continue;
            }
            let cursor = match object.space {
                Space::Param if is_arg => &mut lower.layout.param,
                Space::Param => &mut lower.layout.local,
                Space::Shared => &mut lower.layout.shared,
                Space::Local => &mut lower.layout.local,
                Space::Global => &mut global,
                Space::Const => &mut constant,
                Space::Generic => return Err(error("generic static storage")),
            };
            let offset = align(*cursor, object.align)?;
            *cursor = offset
                .checked_add(object.size)
                .ok_or_else(|| error("storage layout overflow"))?;
            let state = if object.space == Space::Param && !is_arg {
                Space::Local
            } else {
                object.space
            };
            lower.symbol(object, offset, state)?;
            if is_arg {
                lower.params.push(Param {
                    name: object.name.clone(),
                    offset: offset as u64,
                    ty: object.ty,
                    size: object.size,
                });
            }
        }
        for object in dynamic {
            lower.layout.shared = align(lower.layout.shared, object.align)?;
        }
        for object in entry
            .objects
            .iter()
            .filter(|o| o.external && o.space == Space::Shared && o.size == 0)
        {
            lower.symbol(object, lower.layout.shared, Space::Shared)?;
        }
        Ok(lower)
    }

    fn symbol(&mut self, object: &'a Object, offset: usize, state: Space) -> Result<(), Error> {
        let symbol = Symbol {
            offset: offset as u64,
            space: state,
            size: object.size,
            object,
        };
        if self.symbols.insert(&object.name, symbol).is_some() {
            return Err(error(format!("duplicate memory object {}", object.name)));
        }
        Ok(())
    }

    fn def(&mut self, ty: Type) -> Def {
        let def = Def::new(self.types.len() as u32, ty);
        self.types.push(ty);
        def
    }

    fn emit(&mut self, op: Op, args: &[Def], types: &[Type]) -> Vec<Def> {
        let results: Vec<_> = types.iter().map(|&ty| self.def(ty)).collect();
        self.blocks[self.cur].code.push(Inst {
            results: results.clone(),
            op,
            args: args.iter().map(|def| def.id).collect(),
        });
        results
    }

    fn one(&mut self, op: Op, args: &[Def], ty: Type) -> Def {
        let result = self.def(ty);
        self.blocks[self.cur].code.push(Inst {
            results: vec![result],
            op,
            args: args.iter().map(|def| def.id).collect(),
        });
        result
    }

    fn check_types(&self, start: usize, args: &mut Vec<Type>) -> Result<(), Error> {
        for inst in &self.blocks[self.cur].code[start..] {
            args.clear();
            args.extend(inst.args.iter().map(|id| self.types[id.0 as usize]));
            if !crate::verify::signature(inst, args) {
                return Err(error(format!("unsupported operand types for {}", inst.op)));
            }
        }
        Ok(())
    }

    fn constant(&mut self, ty: Type, bits: u64) -> Def {
        self.one(Op::Const(bits & mask(ty.bits())), &[], ty)
    }

    fn register(&self, name: &str) -> Result<(&'a str, Type), Error> {
        self.regs
            .get_key_value(name)
            .map(|(&key, &ty)| (key, ty))
            .ok_or_else(|| error(format!("undeclared register {name}")))
    }

    fn read_reg(&mut self, name: &str) -> Result<Def, Error> {
        if let Some(def) = self.blocks[self.cur].current.get(name) {
            return Ok(*def);
        }
        let (name, ty) = self.register(name)?;
        let def = self.def(ty);
        self.blocks[self.cur].incoming.insert(name, def);
        self.blocks[self.cur].current.insert(name, def);
        Ok(def)
    }

    fn write(&mut self, name: &str, value: Def, signed: bool) -> Result<(), Error> {
        if name != "_" {
            let (name, ty) = self.register(name)?;
            let value = self.coerce(value, PtxType { ty, signed })?;
            self.blocks[self.cur].current.insert(name, value);
        }
        Ok(())
    }

    fn coerce(&mut self, value: Def, dst: PtxType) -> Result<Def, Error> {
        if dst.ty == value.ty {
            return Ok(value);
        }
        if dst.ty.bits() == value.ty.bits() {
            return Ok(self.one(Op::Bitcast, &[value], dst.ty));
        }
        if matches!(dst.ty, Type::Scalar(Scalar::Pred))
            || matches!(value.ty, Type::Scalar(Scalar::Pred))
        {
            return Err(error(
                "predicate is incompatible with a differently sized operand",
            ));
        }
        let from_bits = raw_int(value.ty.bits())?;
        let to_bits = raw_int(dst.ty.bits())?;
        let value = if value.ty == from_bits {
            value
        } else {
            self.one(Op::Bitcast, &[value], from_bits)
        };
        let value = self.one(
            Op::Convert {
                from_signed: dst.signed,
                to_signed: dst.signed,
                integral: false,
                float: Float::default(),
            },
            &[value],
            to_bits,
        );
        Ok(if to_bits == dst.ty {
            value
        } else {
            self.one(Op::Bitcast, &[value], dst.ty)
        })
    }

    fn operand(&mut self, name: &str, dst: PtxType) -> Result<Def, Error> {
        if let Some(reg) = name.strip_prefix('%').and_then(Special::from_token) {
            let value = self.one(Op::Special(reg), &[], reg.ty());
            return self.coerce(value, dst);
        }
        if let Some(index) = name
            .strip_prefix("%envreg")
            .and_then(|token| token.parse::<u8>().ok())
            .filter(|&index| index < 32)
        {
            let value = self.one(Op::EnvReg(index), &[], Type::I32);
            return self.coerce(value, dst);
        }
        if name == "WARP_SZ" {
            return Ok(self.constant(dst.ty, 32));
        }
        if self.regs.contains_key(name) {
            let value = self.read_reg(name)?;
            return self.coerce(value, dst);
        }
        if self.symbols.contains_key(name) {
            let symbol = self.lookup_symbol(name)?;
            if !dst.ty.scalar().is_some_and(Scalar::is_int) {
                return Err(error("symbol requires an integer address operand"));
            }
            return Ok(self.constant(dst.ty, symbol.offset));
        }
        if let Some(negated) = name.strip_prefix('!')
            && dst.ty == Type::PRED
        {
            let value = self.operand(negated, dst)?;
            return Ok(self.alu(Alu::Not, dst, &[value], Float::default()));
        }
        if name.starts_with('%') {
            return Err(error(format!("unknown register {name}")));
        }
        if let Some(items) = bundle(name) {
            let Type::Vector(width, element) = dst.ty else {
                return Err(error("a brace operand requires a vector type"));
            };
            if usize::from(width) != items.len() {
                return Err(error("vector operand count mismatch"));
            }
            let values = self.operands(&items, PtxType::raw(element))?;
            return Ok(self.one(Op::Pack, &values, dst.ty));
        }
        literal(name, dst.ty).map(|bits| {
            if dst.ty.scalar().is_some() {
                self.constant(dst.ty, bits)
            } else {
                let raw = self.constant(Type::I32, bits);
                self.one(Op::Bitcast, &[raw], dst.ty)
            }
        })
    }

    fn operands(&mut self, names: &[&str], ty: PtxType) -> Result<Vec<Def>, Error> {
        names.iter().map(|name| self.operand(name, ty)).collect()
    }

    fn lookup_symbol(&mut self, name: &str) -> Result<Symbol<'a>, Error> {
        let sym = *self
            .symbols
            .get(name)
            .ok_or_else(|| error(format!("unknown symbol {name}")))?;
        if sym.object.external && sym.space != Space::Shared {
            return Err(error(format!("unresolved external symbol {name}")));
        }
        if matches!(sym.space, Space::Global | Space::Const) {
            if !self.data.contains_key(name) {
                let initial = initializer(sym.object)?;
                self.data.insert(
                    name.to_owned(),
                    StaticData {
                        name: name.to_owned(),
                        space: sym.space,
                        offset: sym.offset,
                        size: sym.size,
                        alignment: sym.object.align,
                        initial,
                    },
                );
            }
        } else if sym.object.initializer.is_some() {
            return Err(error(format!(
                "unsupported {} initializer for {name}",
                sym.space
            )));
        }
        Ok(sym)
    }

    fn address(&mut self, address: &str, state: Space) -> Result<Def, Error> {
        let addr = address
            .strip_prefix('[')
            .and_then(|address| address.strip_suffix(']'))
            .ok_or_else(|| error(format!("expected bracketed address, got {address}")))?;
        let split = addr
            .char_indices()
            .find(|&(i, ch)| i != 0 && matches!(ch, '+' | '-'));
        let (base, offset) = if let Some((i, ch)) = split {
            let trailer = &addr[i..];
            let literal = trailer
                .strip_prefix("+-")
                .map_or(trailer, |_| &trailer[1..]);
            if let Some(value) = parse_integer(literal) {
                (&addr[..i], value)
            } else if ch == '+' && self.symbols.contains_key(&addr[i + 1..]) {
                let symbol = self.lookup_symbol(&addr[i + 1..])?;
                if state != symbol.space {
                    return Err(error(
                        "register plus symbol requires the symbol's explicit state space",
                    ));
                }
                (&addr[..i], symbol.offset)
            } else {
                return Err(error(format!("invalid address displacement {trailer}")));
            }
        } else {
            (addr, 0)
        };
        let mut value = if self.symbols.contains_key(base) {
            let symbol = self.lookup_symbol(base)?;
            if state != symbol.space && state != Space::Generic {
                return Err(error(format!(
                    "symbol {base} belongs to {} memory",
                    symbol.space
                )));
            }
            if state == Space::Param && offset >= symbol.size as u64 {
                return Err(error("parameter address outside object"));
            }
            let value = self.constant(Type::I64, symbol.offset.wrapping_add(offset));
            let addr = self.one(Op::Address, &[value], Type::Ptr(symbol.space));
            return Ok(if state == Space::Generic {
                self.one(Op::SpaceCast, &[addr], Type::Ptr(state))
            } else {
                addr
            });
        } else {
            let raw = match self.regs.get(base).copied() {
                Some(Type::I32) => Type::I32,
                Some(Type::I64) => Type::I64,
                _ => raw_int(self.entry.address_bits)?,
            };
            self.operand(base, PtxType::raw(raw))?
        };
        if offset != 0 {
            let addend = self.constant(value.ty, offset);
            value = self.alu(
                Alu::Add,
                PtxType::raw(value.ty),
                &[value, addend],
                Float::default(),
            );
        }
        Ok(self.one(Op::Address, &[value], Type::Ptr(state)))
    }

    fn parameter_address(
        &mut self,
        address: &str,
        ty: Type,
        op: &Opcode<'_>,
    ) -> Result<Def, Error> {
        let address = address
            .strip_prefix('[')
            .and_then(|name| name.strip_suffix(']'))
            .unwrap_or(address);
        let base = address.split(['+', '-']).next().unwrap_or_default();
        if self.regs.contains_key(base) && op.base == "ld" && !op.has("param::func") {
            return self.address(&format!("[{address}]"), Space::Param);
        }
        let (name, offset) = match address.split_once('+') {
            Some((name, offset)) => (
                name,
                parse_integer(offset).ok_or_else(|| error("invalid parameter displacement"))?,
            ),
            None => (address, 0),
        };
        let symbol = self.lookup_symbol(name)?;
        if symbol.object.space != Space::Param
            || op.has("param::entry") && symbol.space != Space::Param
            || op.has("param::func") && symbol.space != Space::Local
            || op.base == "st" && symbol.space == Space::Param
        {
            return Err(error("invalid parameter storage for instruction"));
        }
        let bytes = u64::from(ty.bits().div_ceil(8));
        if offset
            .checked_add(bytes)
            .is_none_or(|end| end > symbol.size as u64)
        {
            return Err(error("parameter access outside object"));
        }
        let offset = self.constant(Type::I64, symbol.offset + offset);
        Ok(self.one(Op::Address, &[offset], Type::Ptr(symbol.space)))
    }

    fn alu(&mut self, kind: Alu, ty: PtxType, args: &[Def], float: Float) -> Def {
        self.one(
            Op::Alu {
                kind,
                signed: ty.signed,
                signed_rhs: false,
                float,
            },
            args,
            ty.ty,
        )
    }

    fn jump(&mut self, term: &PlanTerm<'_>, labels: &Labels<'_>) -> Result<Jump, Error> {
        let resolve = |target: Target<'_>| match target {
            Target::Block(index) => Ok(index),
            Target::Label(label) => labels
                .get(label)
                .copied()
                .ok_or_else(|| error(format!("unknown label {label}"))),
        };
        match *term {
            PlanTerm::Ret => Ok(Jump::Ret),
            PlanTerm::Branch(target, _) => Ok(Jump::Br(resolve(target)?)),
            PlanTerm::Cond(guard, yes, no, _) => {
                let pred = self.operand(&guard.register, PtxType::raw(Scalar::Pred))?;
                let yes = resolve(yes)?;
                let no = resolve(no)?;
                Ok(if guard.inverted {
                    Jump::Cond(pred, no, yes)
                } else {
                    Jump::Cond(pred, yes, no)
                })
            }
        }
    }

    fn finish(mut self, jumps: Vec<Jump>) -> Result<Kernel, Error> {
        let mut reachable = vec![false; jumps.len()];
        let mut stack = vec![0];
        while let Some(block) = stack.pop() {
            if !reachable[block] {
                reachable[block] = true;
                stack.extend(jumps[block].targets());
            }
        }
        let mut preds = vec![Vec::new(); jumps.len()];
        let mut needs = VecDeque::new();
        for (index, jump) in jumps
            .iter()
            .enumerate()
            .filter(|(index, _)| reachable[*index])
        {
            for target in jump.targets() {
                preds[target].push(index);
            }
            needs.extend(
                self.blocks[index]
                    .incoming
                    .keys()
                    .map(|&name| (index, name)),
            );
        }

        // Grow each block's live-in set backwards until every incoming value has
        // a reaching definition. The synthetic entry supplies undef at the root.
        while let Some((block, name)) = needs.pop_front() {
            for &pred in &preds[block] {
                if self.blocks[pred].current.contains_key(name) {
                    continue;
                }
                self.cur = pred;
                if pred == 0 {
                    let ty = self.regs[name];
                    let value = self.one(Op::Undef, &[], ty);
                    self.blocks[0].current.insert(name, value);
                } else {
                    self.read_reg(name)?;
                    needs.push_back((pred, name));
                }
            }
        }
        let mut number = 0;
        let renamed: Vec<_> = reachable
            .iter()
            .map(|&live| {
                live.then(|| {
                    let id = BlockId(number);
                    number += 1;
                    id
                })
            })
            .collect();
        let mut blocks = Vec::new();
        for (index, jump) in jumps
            .into_iter()
            .enumerate()
            .filter(|(index, _)| reachable[*index])
        {
            let edge = |target: usize| {
                let args = self.blocks[target]
                    .incoming
                    .keys()
                    .map(|&name| self.blocks[index].current[name].id)
                    .collect();
                Edge {
                    target: renamed[target].expect("reachable successor"),
                    args,
                }
            };
            let term = match jump {
                Jump::Ret => Terminator::Return,
                Jump::Br(target) => Terminator::Branch(edge(target)),
                Jump::Cond(pred, yes, no) => Terminator::Cond {
                    pred: pred.id,
                    yes: edge(yes),
                    no: edge(no),
                },
            };
            blocks.push(Block {
                args: self.blocks[index].incoming.values().copied().collect(),
                insts: std::mem::take(&mut self.blocks[index].code),
                term,
            });
        }
        Ok(Kernel {
            name: self.entry.name.clone(),
            params: self.params,
            layout: self.layout,
            data: self.data.into_values().collect(),
            blocks,
        })
    }
}

fn initializer(object: &Object) -> Result<Vec<u8>, Error> {
    let Some(initializer) = &object.initializer else {
        return Ok(Vec::new());
    };
    let ty = match object.ty {
        Type::Vector(_, scalar) | Type::Scalar(scalar) => Type::Scalar(scalar),
        _ => return Err(error("unsupported static initializer type")),
    };
    let width = ty.bits().div_ceil(8) as usize;
    let mut bytes = Vec::new();
    let mut tokens = initializer.split_whitespace();
    while let Some(token) = tokens.next() {
        if matches!(token, "{" | "}" | ",") {
            continue;
        }
        let signed;
        let token = if matches!(token, "+" | "-") {
            signed = format!(
                "{token}{}",
                tokens
                    .next()
                    .ok_or_else(|| error("incomplete initializer"))?
            );
            signed.as_str()
        } else {
            token
        };
        let raw = literal(token, ty)?;
        bytes.extend_from_slice(&raw.to_le_bytes()[..width]);
        if bytes.len() > object.size {
            return Err(error(format!(
                "initializer exceeds declared size of {}",
                object.name
            )));
        }
    }
    Ok(bytes)
}

fn align(value: usize, align: usize) -> Result<usize, Error> {
    if !align.is_power_of_two() {
        return Err(error("invalid object alignment"));
    }
    value
        .checked_add(align - 1)
        .map(|value| value & !(align - 1))
        .ok_or_else(|| error("alignment overflow"))
}

fn raw_int(width: u32) -> Result<Type, Error> {
    Ok(match width {
        8 => Scalar::I8,
        16 => Scalar::I16,
        32 => Scalar::I32,
        64 => Scalar::I64,
        _ => return Err(error(format!("unsupported {width}-bit raw operand"))),
    }
    .into())
}

fn bundle(token: &str) -> Option<Vec<&str>> {
    token
        .strip_prefix('{')
        .and_then(|t| t.strip_suffix('}'))
        .map(|t| t.split(',').collect())
}

fn parse_integer(token: &str) -> Option<u64> {
    let negative = token.starts_with('-');
    let t = token.strip_prefix(['-', '+']).unwrap_or(token);
    let t = t.trim_end_matches(['U', 'u']);
    let value = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()?
    } else if let Some(binary) = t.strip_prefix("0b").or_else(|| t.strip_prefix("0B")) {
        u64::from_str_radix(binary, 2).ok()?
    } else if t.len() > 1 && t.starts_with('0') {
        u64::from_str_radix(t, 8).ok()?
    } else {
        t.parse().ok()?
    };
    Some(if negative {
        0u64.wrapping_sub(value)
    } else {
        value
    })
}

fn literal(token: &str, ty: Type) -> Result<u64, Error> {
    let bad = || error(format!("unsupported operand {token} for {ty}"));
    if token == "true" || token == "false" {
        return (ty == Type::PRED)
            .then_some(u64::from(token == "true"))
            .ok_or_else(bad);
    }
    let head = token.get(..2).unwrap_or_default().to_ascii_lowercase();
    if matches!(head.as_str(), "0f" | "0d" | "0h") {
        let width = match head.as_str() {
            "0f" => 32,
            "0d" => 64,
            _ => 16,
        };
        if ty.bits() != width || token.len() != 2 + width as usize / 4 {
            return Err(bad());
        }
        return u64::from_str_radix(&token[2..], 16).map_err(|_| bad());
    }
    if let Some(scalar) = ty.scalar().filter(|scalar| scalar.is_float()) {
        if scalar == Scalar::F32 {
            return token
                .parse::<f32>()
                .map(|f| u64::from(f.to_bits()))
                .map_err(|_| bad());
        }
        let value = token.parse::<f64>().map_err(|_| bad())?;
        return Ok(softfloat::convert(
            value.to_bits(),
            Scalar::F64,
            scalar,
            false,
            false,
            false,
            Float::default(),
        ));
    }
    parse_integer(token).ok_or_else(bad)
}

struct Opcode<'a> {
    full: &'a str,
    base: &'a str,
    suffix: Vec<&'a str>,
}

impl<'a> Opcode<'a> {
    fn new(full: &'a str) -> Self {
        let (base, suffix) = full.split_once('.').unwrap_or((full, ""));
        Self {
            full,
            base,
            suffix: suffix.split('.').filter(|s| !s.is_empty()).collect(),
        }
    }

    fn has(&self, token: &str) -> bool {
        self.suffix.contains(&token)
    }

    // PTX opcodes handled here carry either one or two trailing types.
    fn types(&self, count: usize) -> Result<[PtxType; 2], Error> {
        let start = self
            .suffix
            .len()
            .checked_sub(count)
            .ok_or_else(|| error("missing type suffix"))?;
        let parse =
            |name| ptx_type(name).ok_or_else(|| error(format!("unsupported PTX type {name}")));
        match &self.suffix[start..] {
            [name] => Ok([parse(name)?; 2]),
            [a, b] => Ok([parse(a)?, parse(b)?]),
            _ => Err(error("invalid type count")),
        }
    }

    fn modifiers(&self, types: usize) -> &[&str] {
        &self.suffix[..self.suffix.len().saturating_sub(types)]
    }

    fn allow(&self, types: usize, allowed: &[&str]) -> Result<(), Error> {
        if let Some(bad) = self
            .modifiers(types)
            .iter()
            .find(|tok| !allowed.contains(tok))
        {
            return Err(error(format!("unsupported PTX modifier {bad}")));
        }
        Ok(())
    }

    fn float(&self, default: Rounding) -> Float {
        let round = self
            .suffix
            .iter()
            .find_map(|&part| match part {
                "rn" | "rni" => Some(Rounding::Rne),
                "rz" | "rzi" => Some(Rounding::Rz),
                "rm" | "rmi" => Some(Rounding::Rm),
                "rp" | "rpi" => Some(Rounding::Rp),
                "rna" => Some(Rounding::Rna),
                _ => None,
            })
            .unwrap_or(default);
        Float {
            round,
            ftz: self.has("ftz"),
            sat: self.has("sat"),
        }
    }

    fn space(&self) -> Space {
        self.suffix
            .iter()
            .find_map(|token| space(token))
            .unwrap_or(Space::Generic)
    }

    fn memory(&self) -> Memory {
        let scope = self
            .suffix
            .iter()
            .find_map(|token| Scope::from_token(token))
            .unwrap_or(if self.space() == Space::Shared {
                Scope::Cta
            } else {
                Scope::Gpu
            });
        let order = self
            .suffix
            .iter()
            .find_map(|token| Ordering::from_token(token))
            .unwrap_or(if self.has("sc") {
                Ordering::Sc
            } else {
                Ordering::Relaxed
            });
        Memory { scope, order }
    }

    fn arity(&self, args: &[&str], n: usize) -> Result<(), Error> {
        if args.len() != n {
            return Err(error(format!("expected {n} operands, got {}", args.len())));
        }
        Ok(())
    }
}

impl Lowerer<'_> {
    fn instruction(&mut self, inst: &Instruction) -> Result<(), Error> {
        let op = Opcode::new(&inst.opcode);
        let args: Vec<_> = inst.operands.iter().map(String::as_str).collect();
        let args = args.as_slice();
        match op.base {
            "mov" => self.mov(&op, args),
            "cvt" => self.cvt(&op, args),
            "cvta" => self.cvta(&op, args),
            "ld" | "st" => self.memory_op(&op, args),
            "set" | "setp" => self.set(&op, args),
            "selp" => self.select(&op, args),
            "bar" | "barrier" => self.barrier(&op, args),
            "mbarrier" => self.split_barrier(&op, args),
            "cp" if op.full == "cp.async.mbarrier.arrive.shared.b64" => {
                op.arity(args, 1)?;
                self.address(args[0], Space::Shared)?;
                // Complete the implicit additional arrival immediately. The
                // copy and its arrival then cancel the extra pending count.
                self.emit(Op::AsyncCommit, &[], &[]);
                self.emit(Op::AsyncWait(Some(0)), &[], &[]);
                Ok(())
            }
            "shfl" | "vote" | "activemask" | "match" | "redux" => self.collective(&op, args),
            "atom" | "red" => self.atom(&op, args),
            "membar" | "fence" => self.fence(&op, args),
            "cp" => self.async_copy(&op, args),
            "call"
                if matches!(args, ["cudaGraphSetConditional", _])
                    && matches!(op.suffix.as_slice(), [] | ["uni"]) =>
            {
                self.graph_condition(args[1])
            }
            "call"
                if matches!(args, [_, "vprintf", _])
                    && matches!(op.suffix.as_slice(), [] | ["uni"]) =>
            {
                self.device_printf(args[0], args[2])
            }
            "call"
                if matches!(args,["__assertfail",params] if params.starts_with('(') && params.ends_with(')') && params.split(',').count()==5)
                    && matches!(op.suffix.as_slice(), [] | ["uni"]) =>
            {
                self.emit(Op::Trap, &[], &[]);
                Ok(())
            }
            "call" => {
                let target = args.iter().find(|arg| !arg.starts_with('('));
                let name = target.copied().unwrap_or("<missing>");
                Err(error(format!(
                    "device call requires a linked callee: {name}"
                )))
            }
            "trap" => {
                op.allow(0, &[])?;
                op.arity(args, 0)?;
                self.emit(Op::Trap, &[], &[]);
                Ok(())
            }
            "nanosleep" => {
                op.arity(args, 1)?;
                if op.suffix != ["u32"] {
                    return Err(error("expected nanosleep.u32"));
                }
                let duration = self.operand(args[0], PtxType::raw(Type::I32))?;
                self.emit(Op::NanoSleep, &[duration], &[]);
                Ok(())
            }
            "bfi" | "bfind" | "bmsk" => self.bit_field(&op, args),
            "shf" => self.funnel_shift(&op, args),
            "movmatrix" => {
                op.arity(args, 2)?;
                if op.suffix != ["sync", "aligned", "m8n8", "trans", "b16"] {
                    return Err(error("unsupported movmatrix form"));
                }
                let bits = self.operand(args[1], PtxType::raw(Type::I32))?;
                let result = self.one(Op::MovMatrix, &[bits], Type::I32);
                self.write(args[0], result, false)
            }
            "sust" | "suld" => self.surface(&op, args),
            "vabsdiff4" if op.suffix == ["u32", "u32", "u32", "add"] => self.byte_sad(&op, args),
            "tex" => self.texture(&op, args),
            "mma" | "ldmatrix" | "wmma" => self.fragment(&op, args),
            "isspacep" => {
                op.arity(args, 2)?;
                op.allow(0, &["global", "shared", "shared::cta", "local", "const"])?;
                let input = self.address(&format!("[{}]", args[1]), Space::Generic)?;
                let pred = self.one(Op::IsSpace(op.space()), &[input], Type::PRED);
                self.write(args[0], pred, false)
            }
            "rcp" => {
                op.arity(args, 2)?;
                let ty = op.types(1)?[0];
                op.allow(1, &["rn", "rz", "rp", "rm", "approx", "ftz"])?;
                let scalar = ty
                    .ty
                    .scalar()
                    .filter(|s| s.is_float())
                    .ok_or_else(|| error("invalid rcp type"))?;
                let one = self.constant(
                    ty.ty,
                    softfloat::convert(
                        1,
                        Scalar::I32,
                        scalar,
                        false,
                        false,
                        false,
                        Float::default(),
                    ),
                );
                let value = self.operand(args[1], ty)?;
                let result = self.alu(Alu::Div, ty, &[one, value], op.float(Rounding::Rne));
                self.write(args[0], result, false)
            }
            _ => self.alu_op(&op, args),
        }
    }

    fn bit_field(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let (kind, words, controls) = match op.suffix.as_slice() {
            ["b32" | "b64"] if op.base == "bfi" => (Alu::Bfi, 2, 2),
            ["s32" | "u32" | "s64" | "u64"] if op.base == "bfind" => (Alu::Bfind, 1, 0),
            ["shiftamt", "s32" | "u32" | "s64" | "u64"] if op.base == "bfind" => {
                (Alu::BfindShift, 1, 0)
            }
            ["clamp", "b32"] if op.base == "bmsk" => (Alu::BmskClamp, 0, 2),
            ["wrap", "b32"] if op.base == "bmsk" => (Alu::BmskWrap, 0, 2),
            _ => return Err(error("invalid bit-field form")),
        };
        op.arity(args, 1 + words + controls)?;
        let ty = op.types(1)?[0];
        let mut values = self.operands(&args[1..1 + words], ty)?;
        values.extend(self.operands(&args[1 + words..], PtxType::raw(Type::I32))?);
        let out = if kind == Alu::Bfi {
            ty
        } else {
            PtxType {
                ty: Type::I32,
                signed: ty.signed,
            }
        };
        let result = self.alu(kind, out, &values, Float::default());
        self.write(args[0], result, false)
    }

    fn funnel_shift(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 4)?;
        let [direction @ ("l" | "r"), mode @ ("clamp" | "wrap"), "b32"] = op.suffix.as_slice()
        else {
            return Err(error("invalid funnel shift form"));
        };
        let i32 = PtxType::raw(Type::I32);
        let i64 = PtxType::raw(Type::I64);
        let pair_type = Type::Vector(2, Scalar::I32);
        let words = self.operands(&args[1..3], i32)?;
        let pair = self.one(Op::Pack, &words, pair_type);
        let pair = self.one(Op::Bitcast, &[pair], Type::I64);
        let shift = self.operand(args[3], i32)?;
        let (bound, kind) = if *mode == "clamp" {
            (32, Alu::Min)
        } else {
            (31, Alu::And)
        };
        let bound = self.constant(Type::I32, bound);
        let shift = self.alu(kind, i32, &[shift, bound], Float::default());
        let left = *direction == "l";
        let kind = if left { Alu::Shl } else { Alu::Shr };
        let shifted = self.alu(kind, i64, &[pair, shift], Float::default());
        let words = self.one(Op::Bitcast, &[shifted], pair_type);
        let result = self.one(Op::Extract(u8::from(left)), &[words], Type::I32);
        self.write(args[0], result, false)
    }

    fn alu_op(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let mut kind = op
            .base
            .parse::<Alu>()
            .map_err(|_| error("unsupported PTX opcode"))?;
        let type_count = if kind == Alu::Dp4a { 2 } else { 1 };
        let types = op.types(type_count)?;
        let ty = types[0];
        let floating = match ty.ty {
            Type::Scalar(element) | Type::Vector(_, element) => element.is_float(),
            _ => false,
        };
        op.arity(args, kind.arity() + 1)?;
        match kind {
            Alu::Mul | Alu::Mad if !floating => op.allow(type_count, &["lo", "hi", "wide"])?,
            Alu::Lg2 | Alu::Sin | Alu::Cos | Alu::Tanh | Alu::Ex2 | Alu::Rsqrt => {
                let allowed = if kind == Alu::Tanh {
                    &["approx"][..]
                } else {
                    &["approx", "ftz"][..]
                };
                op.allow(type_count, allowed)?;
                let supported_type = ty.ty == Scalar::F32.into()
                    || kind == Alu::Rsqrt && ty.ty == Scalar::F64.into() && !op.has("ftz");
                if !op.has("approx") || !supported_type {
                    return Err(error("unsupported approximate operation type or mode"));
                }
            }
            Alu::Min | Alu::Max if floating => {
                op.allow(type_count, &["ftz", "NaN"])?;
                if op.has("NaN") {
                    kind = if kind == Alu::Min {
                        Alu::MinNan
                    } else {
                        Alu::MaxNan
                    };
                }
            }
            Alu::Div | Alu::Sqrt if floating => {
                op.allow(
                    type_count,
                    &["rn", "rz", "rp", "rm", "approx", "full", "ftz"],
                )?;
            }
            _ if floating => op.allow(type_count, &["rn", "rz", "rp", "rm", "ftz", "sat"])?,
            _ => op.allow(type_count, &[])?,
        }
        let mut out = ty;
        let mut values = Vec::new();
        if op.has("wide") && matches!(kind, Alu::Mul | Alu::Mad) {
            out.ty = raw_int(ty.ty.bits() * 2)?;
            for name in &args[1..3] {
                let value = self.operand(name, ty)?;
                values.push(self.coerce(value, out)?);
            }
            if kind == Alu::Mad {
                values.push(self.operand(args[3], out)?);
            }
        } else if kind == Alu::Shl || kind == Alu::Shr {
            values.push(self.operand(args[1], ty)?);
            values.push(self.operand(args[2], PtxType::raw(Type::I32))?);
        } else {
            values = self.operands(&args[1..], ty)?;
        }
        let float = op.float(Rounding::Rne);
        let result = if op.has("hi") && matches!(kind, Alu::Mul | Alu::Mad) {
            let product = self.alu(Alu::MulHi, ty, &values[..2], float);
            if kind == Alu::Mad {
                self.alu(Alu::Add, ty, &[product, values[2]], float)
            } else {
                product
            }
        } else if kind == Alu::Dp4a {
            self.one(
                Op::Alu {
                    kind,
                    signed: ty.signed,
                    signed_rhs: types[1].signed,
                    float,
                },
                &values,
                Type::I32,
            )
        } else if matches!(kind, Alu::Popc | Alu::Clz) {
            self.alu(kind, PtxType::raw(Type::I32), &values, float)
        } else {
            if kind == Alu::Mad && floating {
                // For modern PTX targets, mad.f32 uses fused semantics.
                kind = Alu::Fma;
            }
            self.alu(kind, out, &values, float)
        };
        self.write(args[0], result, out.signed)
    }

    fn write_bundle(&mut self, dst: &[&str], value: Def) -> Result<(), Error> {
        let (width, element) = match value.ty {
            Type::Vector(width, element) | Type::Fragment(width, element) => (width, element),
            _ => return Err(error("expected vector or fragment result")),
        };
        if usize::from(width) != dst.len() {
            return Err(error("aggregate result count mismatch"));
        }
        for (index, &reg) in dst.iter().enumerate() {
            let part = self.one(Op::Extract(index as u8), &[value], element.into());
            self.write(reg, part, false)?;
        }
        Ok(())
    }

    fn mov(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 2)?;
        op.allow(1, &[])?;
        let ty = op.types(1)?[0];
        if let Some(dst) = bundle(args[0]) {
            let vector = vector_for_words(ty.ty, dst.len())?;
            let value = self.operand(args[1], ty)?;
            let packed = self.one(Op::Bitcast, &[value], vector.ty);
            self.write_bundle(&dst, packed)
        } else if let Some(src) = bundle(args[1]) {
            let vector = vector_for_words(ty.ty, src.len())?;
            let value = self.operand(args[1], vector)?;
            let packed = self.one(Op::Bitcast, &[value], ty.ty);
            self.write(args[0], packed, ty.signed)
        } else {
            let value = self.operand(args[1], ty)?;
            self.write(args[0], value, ty.signed)
        }
    }

    fn cvt(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        if op.has("pack") {
            return self.cvt_pack(op, args);
        }
        if let Some(result) = self.cvt_low_precision(op, args)? {
            return self.write(args[0], result, false);
        }
        let types = op.types(2)?;
        op.allow(
            2,
            &[
                "rn", "rz", "rm", "rp", "rna", "rni", "rzi", "rmi", "rpi", "ftz", "sat",
            ],
        )?;
        let dst = types[0];
        let src = types[1];
        let default = if src.ty.scalar().is_some_and(Scalar::is_float)
            && dst.ty.scalar().is_some_and(Scalar::is_int)
        {
            Rounding::Rz
        } else {
            Rounding::Rne
        };
        let convert = Op::Convert {
            from_signed: src.signed,
            to_signed: dst.signed,
            integral: src.ty.scalar().is_some_and(Scalar::is_float)
                && dst.ty.scalar().is_some_and(Scalar::is_float)
                && ["rni", "rzi", "rmi", "rpi"].iter().any(|mode| op.has(mode)),
            float: op.float(default),
        };
        let value = match dst.ty {
            Type::Vector(2, element) if src.ty == Type::Scalar(Scalar::F32) => {
                op.arity(args, 3)?;
                let hi = self.operand(args[1], src)?;
                let lo = self.operand(args[2], src)?;
                let hi = self.one(convert.clone(), &[hi], element.into());
                let lo = self.one(convert, &[lo], element.into());
                self.one(Op::Pack, &[lo, hi], dst.ty)
            }
            Type::Scalar(_) if src.ty.scalar().is_some() => {
                op.arity(args, 2)?;
                let src = self.operand(args[1], src)?;
                self.one(convert, &[src], dst.ty)
            }
            _ => return Err(error("unsupported packed conversion")),
        };
        self.write(args[0], value, dst.signed)
    }

    fn cvt_pack(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let (width, format) = match op.suffix.as_slice() {
            ["pack", "sat", format @ ("u16" | "s16"), "s32"] => (16, *format),
            ["pack", "sat", format @ ("u8" | "s8"), "s32", "b32"] => (8, *format),
            ["pack", "sat", format @ ("u4" | "s4"), "s32", "b32"] => (4, *format),
            ["pack", "sat", format @ ("u2" | "s2"), "s32", "b32"] => (2, *format),
            _ => return Err(error("invalid saturating integer pack form")),
        };
        op.arity(args, 3 + usize::from(width < 16))?;
        let i32 = PtxType::raw(Type::I32);
        let signed = PtxType {
            signed: true,
            ..i32
        };
        let signed_output = format.starts_with('s');
        let min = if signed_output {
            0u64.wrapping_sub(1 << (width - 1))
        } else {
            0
        };
        let max = if signed_output {
            mask(width - 1)
        } else {
            mask(width)
        };
        let min = self.constant(Type::I32, min);
        let max = self.constant(Type::I32, max);
        let field = self.constant(Type::I32, mask(width));
        let shift = self.constant(Type::I32, u64::from(width));
        let float = Float::default();
        let mut clamp = |name| -> Result<_, Error> {
            let input = self.operand(name, signed)?;
            let input = self.alu(Alu::Max, signed, &[input, min], float);
            let input = self.alu(Alu::Min, signed, &[input, max], float);
            Ok(self.alu(Alu::And, i32, &[input, field], float))
        };
        let hi = clamp(args[1])?;
        let lo = clamp(args[2])?;
        let hi = self.alu(Alu::Shl, i32, &[hi, shift], float);
        let mut result = self.alu(Alu::Or, i32, &[hi, lo], float);
        if width < 16 {
            let tail = self.operand(args[3], i32)?;
            let shift = self.constant(Type::I32, u64::from(2 * width));
            let tail = self.alu(Alu::Shl, i32, &[tail, shift], float);
            result = self.alu(Alu::Or, i32, &[tail, result], float);
        }
        self.write(args[0], result, false)
    }

    fn cvt_low_precision(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<Option<Def>, Error> {
        let f32 = PtxType::raw(Scalar::F32);
        let half2 = Type::Vector(2, Scalar::F16);
        let i16 = Type::Scalar(Scalar::I16);
        let operation = match op.suffix.as_slice() {
            ["rna" | "rn" | "rz" | "rm" | "rp", "tf32", "f32"] => {
                op.arity(args, 2)?;
                let input = self.operand(args[1], f32)?;
                self.one(Op::Tf32(op.float(Rounding::Rne).round), &[input], Type::I32)
            }
            ["rn", "f16x2", format @ ("e4m3x2" | "e5m2x2")] => {
                op.arity(args, 2)?;
                let input = self.operand(args[1], PtxType::raw(i16))?;
                let unpack = if *format == "e4m3x2" {
                    Op::UnpackE4m3
                } else {
                    Op::UnpackE5m2
                };
                self.one(unpack, &[input], half2)
            }
            ["rn", "satfinite", format @ ("e4m3x2" | "e5m2x2"), "f32"] => {
                op.arity(args, 3)?;
                let high = self.operand(args[1], f32)?;
                let low = self.operand(args[2], f32)?;
                let pack = if *format == "e4m3x2" {
                    Op::PackE4m3
                } else {
                    Op::PackE5m2
                };
                self.one(pack, &[low, high], i16)
            }
            _ => return Ok(None),
        };
        Ok(Some(operation))
    }

    fn cvta(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 2)?;
        op.allow(
            1,
            &["to", "global", "shared", "shared::cta", "local", "const"],
        )?;
        let ty = op.types(1)?[0];
        let state = op.space();
        if state == Space::Generic || !matches!(ty.ty, Type::I32 | Type::I64) {
            return Err(error("invalid cvta space or width"));
        }
        let (src, dst) = if op.has("to") {
            (Space::Generic, state)
        } else {
            (state, Space::Generic)
        };
        let bits = self.operand(args[1], ty)?;
        let ptr = self.one(Op::Address, &[bits], Type::Ptr(src));
        let ptr = self.one(Op::SpaceCast, &[ptr], Type::Ptr(dst));
        let value = self.one(Op::AddrBits, &[ptr], ty.ty);
        self.write(args[0], value, false)
    }

    fn memory_op(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 2)?;
        op.allow(
            1,
            &[
                "global",
                "shared",
                "shared::cta",
                "local",
                "const",
                "param",
                "param::entry",
                "param::func",
                "volatile",
                "v2",
                "v4",
                "v8",
                "nc",
                "ca",
                "cg",
                "cs",
                "lu",
                "cv",
                "wb",
                "wt",
                "relaxed",
                "acquire",
                "release",
                "cta",
                "gpu",
                "sys",
                "cluster",
                "L1::no_allocate",
                "L1::evict_first",
                "L1::evict_last",
                "L1::evict_normal",
                "L2::64B",
                "L2::128B",
                "L2::256B",
            ],
        )?;
        let mut ty = op.types(1)?[0];
        if let Some(width) = [2, 4, 8]
            .into_iter()
            .find(|width| op.has(&format!("v{width}")))
        {
            let scalar = ty
                .ty
                .scalar()
                .ok_or_else(|| error("invalid vector memory scalar"))?;
            ty.ty = Type::Vector(width, scalar);
        }
        let load = op.base == "ld";
        let address = args[usize::from(load)];
        let ptr = match op.space() {
            Space::Param => self.parameter_address(address, ty.ty, op)?,
            Space::Const if !load => return Err(error("store to read-only constant memory")),
            state => self.address(address, state)?,
        };
        if load {
            let value = self.one(Op::Load(op.memory()), &[ptr], ty.ty);
            if let Some(dst) = bundle(args[0]) {
                self.write_bundle(&dst, value)
            } else {
                self.write(args[0], value, ty.signed)
            }
        } else {
            let value = self.operand(args[1], ty)?;
            self.emit(Op::Store(op.memory()), &[ptr, value], &[]);
            Ok(())
        }
    }

    fn set(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let predicate = op.base == "setp";
        let type_count = if predicate { 1 } else { 2 };
        let comparison = match *op
            .suffix
            .first()
            .ok_or_else(|| error("missing comparison"))?
        {
            "lo" => Cmp::Lt,
            "ls" => Cmp::Le,
            "hi" => Cmp::Gt,
            "hs" => Cmp::Ge,
            other => other.parse::<Cmp>()?,
        };
        let types = op.types(type_count)?;
        let ty = types[type_count - 1];
        let combine = op
            .modifiers(type_count)
            .iter()
            .skip(1)
            .find_map(|word| match *word {
                "and" => Some(Alu::And),
                "or" => Some(Alu::Or),
                "xor" => Some(Alu::Xor),
                _ => None,
            });
        if op
            .modifiers(type_count)
            .iter()
            .skip(1)
            .any(|s| !matches!(*s, "ftz" | "and" | "or" | "xor"))
        {
            return Err(error("unsupported comparison modifier"));
        }
        op.arity(args, 3 + usize::from(combine.is_some()))?;
        let values = self.operands(&args[1..3], ty)?;
        let pred_ty = PtxType::raw(Scalar::Pred);
        let cond = self.one(
            Op::Cmp {
                kind: comparison,
                signed: ty.signed,
                ftz: op.has("ftz"),
            },
            &values,
            Type::PRED,
        );
        let (a, b) = args[0]
            .split_once('|')
            .map_or((args[0], None), |(a, b)| (a, Some(b)));
        let extra = combine
            .map(|kind| self.operand(args[3], pred_ty).map(|p| (kind, p)))
            .transpose()?;
        let yes = extra.map_or(cond, |(kind, p)| {
            self.alu(kind, pred_ty, &[cond, p], Float::default())
        });
        if !predicate {
            let output = types[0];
            let truth = match output.ty.scalar() {
                Some(element) if element.is_float() => literal("1.0", output.ty)?,
                Some(element) if element.is_int() => mask(output.ty.bits()),
                _ => return Err(error("invalid set destination type")),
            };
            let on = self.constant(output.ty, truth);
            let off = self.constant(output.ty, 0);
            let value = self.one(Op::Select, &[yes, on, off], output.ty);
            return self.write(args[0], value, output.signed);
        }
        self.write(a, yes, false)?;
        if let Some(b) = b {
            let no = self.alu(Alu::Not, pred_ty, &[cond], Float::default());
            let no = extra.map_or(no, |(kind, p)| {
                self.alu(kind, pred_ty, &[no, p], Float::default())
            });
            self.write(b, no, false)?;
        }
        Ok(())
    }

    fn select(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 4)?;
        op.allow(1, &[])?;
        let ty = op.types(1)?[0];
        let a = self.operand(args[1], ty)?;
        let b = self.operand(args[2], ty)?;
        let pred = self.operand(args[3], PtxType::raw(Scalar::Pred))?;
        let value = self.one(Op::Select, &[pred, a, b], ty.ty);
        self.write(args[0], value, ty.signed)
    }
}

fn vector_for_words(ty: Type, count: usize) -> Result<PtxType, Error> {
    let count = u8::try_from(count).map_err(|_| error("word bundle too large"))?;
    if !(2..=8).contains(&count) || !ty.bits().is_multiple_of(u32::from(count)) {
        return Err(error("invalid word bundle width"));
    }
    let element = raw_int(ty.bits() / u32::from(count))?
        .scalar()
        .ok_or_else(|| error("expected word type"))?;
    Ok(PtxType::raw(Type::Vector(count, element)))
}

impl Lowerer<'_> {
    // A barrier occupies two shared words. The counter cycles over [0,2N),
    // so comparing it with N gives the phase even across the 1 -> 0 wrap.
    // The returned token records the phase *before* this thread arrived.
    fn split_barrier(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let form = match op.suffix.as_slice() {
            [
                name @ ("init" | "arrive" | "inval" | "test_wait"),
                "shared",
                "b64",
            ] => *name,
            ["test_wait", "parity", "shared", "b64"] => "parity",
            _ => return Err(error("unsupported split-phase barrier")),
        };
        op.arity(
            args,
            match form {
                "inval" => 1,
                "init" | "arrive" => 2,
                _ => 3,
            },
        )?;
        let i32 = PtxType::raw(Type::I32);
        let first = usize::from(!matches!(form, "init" | "inval"));
        let counter = self.address(args[first], Space::Shared)?;
        let base = self.one(Op::AddrBits, &[counter], Type::I64);
        let four = self.constant(Type::I64, 4);
        let offset = self.alu(
            Alu::Add,
            PtxType::raw(Type::I64),
            &[base, four],
            Float::default(),
        );
        let count = self.one(Op::Address, &[offset], Type::Ptr(Space::Shared));
        let mem = Memory {
            scope: Scope::Cta,
            order: Ordering::Relaxed,
        };
        let zero = self.constant(Type::I32, 0);
        if matches!(form, "init" | "inval") {
            let n = if form == "init" {
                self.operand(args[1], i32)?
            } else {
                zero
            };
            self.emit(Op::Store(mem), &[counter, zero], &[]);
            self.emit(Op::Store(mem), &[count, n], &[]);
            return Ok(());
        }
        let n = self.one(Op::Load(mem), &[count], Type::I32);
        let one = self.constant(Type::I32, 1);
        let (kind, order, operand) = if form == "arrive" {
            let twice = self.alu(Alu::Add, i32, &[n, n], Float::default());
            let limit = self.alu(Alu::Sub, i32, &[twice, one], Float::default());
            (Atomic::Inc, Ordering::Release, limit)
        } else {
            (Atomic::Or, Ordering::Acquire, zero)
        };
        let prev = self.one(
            Op::Atomic {
                kind,
                signed: false,
                memory: Memory { order, ..mem },
            },
            &[counter, operand],
            Type::I32,
        );
        let high = self.one(
            Op::Cmp {
                kind: Cmp::Ge,
                signed: false,
                ftz: false,
            },
            &[prev, n],
            Type::PRED,
        );
        let phase = self.one(Op::Select, &[high, one, zero], Type::I32);
        if form == "arrive" {
            return self.write(args[0], phase, false);
        }
        let token = self.operand(args[2], i32)?;
        let ready = self.one(
            Op::Cmp {
                kind: Cmp::Ne,
                signed: false,
                ftz: false,
            },
            &[phase, token],
            Type::PRED,
        );
        self.write(args[0], ready, false)
    }

    fn barrier(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let i32 = PtxType::raw(Type::I32);
        if matches!(op.suffix.as_slice(), ["warp", "sync"]) {
            op.arity(args, 1)?;
            let mask = self.operand(args[0], i32)?;
            self.emit(Op::WarpBarrier, &[mask], &[]);
            return Ok(());
        }
        let aligned = op.base == "bar" || op.has("aligned");
        let suffix = op.suffix.strip_prefix(&["cta"]).unwrap_or(&op.suffix);
        let (kind, out) = match suffix {
            ["sync"] | ["sync", "aligned"] => (Barrier::Sync, None),
            ["arrive"] | ["arrive", "aligned"] => (Barrier::Arrive, None),
            ["red", "popc", "u32"]
            | ["red", "popc", "aligned", "u32"]
            | ["red", "aligned", "popc", "u32"] => (Barrier::Popc, Some(Type::I32)),
            ["red", "and", "pred"]
            | ["red", "and", "aligned", "pred"]
            | ["red", "aligned", "and", "pred"] => (Barrier::And, Some(Type::PRED)),
            ["red", "or", "pred"]
            | ["red", "or", "aligned", "pred"]
            | ["red", "aligned", "or", "pred"] => (Barrier::Or, Some(Type::PRED)),
            _ => return Err(error("unsupported CTA barrier form")),
        };
        let minimum = if out.is_some() { 3 } else { 1 };
        let counted = kind == Barrier::Arrive || args.len() > minimum;
        op.arity(args, minimum + usize::from(counted))?;
        let index = usize::from(out.is_some());
        let mut values = vec![self.operand(args[index], i32)?];
        if counted {
            values.push(self.operand(args[index + 1], i32)?);
        }
        let operation = Op::Barrier {
            kind,
            counted,
            aligned,
        };
        if let Some(out) = out {
            values.push(self.operand(args[args.len() - 1], PtxType::raw(Type::PRED))?);
            let result = self.one(operation, &values, out);
            self.write(args[0], result, false)
        } else {
            self.emit(operation, &values, &[]);
            Ok(())
        }
    }

    fn collective(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let i32 = PtxType::raw(Type::I32);
        if op.base == "activemask" {
            op.arity(args, 1)?;
            if op.suffix != ["b32"] {
                return Err(error("expected activemask.b32"));
            }
            let value = self.one(Op::ActiveMask, &[], Type::I32);
            return self.write(args[0], value, false);
        }
        if op.base == "vote" && !op.has("sync") {
            op.arity(args, 2)?;
            let [mode, ty] = op.suffix.as_slice() else {
                return Err(error("invalid legacy vote form"));
            };
            let expected = if *mode == "ballot" { "b32" } else { "pred" };
            if *ty != expected {
                return Err(error("invalid legacy vote result type"));
            }
            let pred = self.operand(args[1], PtxType::raw(Type::PRED))?;
            let active = self.one(Op::ActiveMask, &[], Type::I32);
            let out = op.types(1)?[0].ty;
            let result = self.one(Op::Vote(mode.parse()?), &[pred, active], out);
            return self.write(args[0], result, false);
        }
        if !op.has("sync") {
            return Err(error("collective requires an explicit sync member mask"));
        }
        let mode = op
            .suffix
            .iter()
            .copied()
            .find(|&token| token != "sync")
            .ok_or_else(|| error("missing collective mode"))?;
        match op.base {
            "shfl" => {
                op.arity(args, 5)?;
                if !matches!(mode, "idx" | "up" | "down" | "bfly")
                    || op.suffix.as_slice() != ["sync", mode, "b32"]
                {
                    return Err(error("invalid shuffle modifiers"));
                }
                let values = self.operands(&args[1..], i32)?;
                let results = self.emit(
                    Op::Shuffle(mode.parse()?),
                    &values,
                    &[Type::I32, Type::PRED],
                );
                self.write_pair(args[0], &results)
            }
            "vote" => {
                op.arity(args, 3)?;
                let expected = if mode == "ballot" { "b32" } else { "pred" };
                if op.suffix != ["sync", mode, expected] && op.suffix != [mode, "sync", expected] {
                    return Err(error("invalid vote form"));
                }
                let pred = self.operand(args[1], PtxType::raw(Type::PRED))?;
                let mask = self.operand(args[2], i32)?;
                let ty = op.types(1)?[0];
                let result = self.one(Op::Vote(mode.parse()?), &[pred, mask], ty.ty);
                self.write(args[0], result, false)
            }
            "match" => {
                op.arity(args, 3)?;
                if !matches!(mode, "all" | "any")
                    || !matches!(op.suffix.as_slice(), [_, "sync", "b32" | "b64"])
                {
                    return Err(error("invalid match form"));
                }
                let key = self.operand(args[1], op.types(1)?[0])?;
                let mask = self.operand(args[2], i32)?;
                let all = mode == "all";
                let types = if all {
                    &[Type::I32, Type::PRED][..]
                } else {
                    &[Type::I32][..]
                };
                let results = self.emit(Op::Match { all }, &[key, mask], types);
                self.write_pair(args[0], &results)
            }
            "redux" => {
                op.arity(args, 3)?;
                let kind = match op.suffix.as_slice() {
                    ["sync", kind, "b32" | "s32" | "u32"]
                    | ["sync", kind @ ("min" | "max"), "f32"] => kind.parse()?,
                    ["sync", "min", "NaN", "f32"] => Alu::MinNan,
                    ["sync", "max", "NaN", "f32"] => Alu::MaxNan,
                    _ => return Err(error("invalid redux form")),
                };
                let ty = op.types(1)?[0];
                let value = self.operand(args[1], ty)?;
                let mask = self.operand(args[2], i32)?;
                let def = self.one(
                    Op::Redux {
                        kind,
                        signed: ty.signed,
                    },
                    &[value, mask],
                    ty.ty,
                );
                self.write(args[0], def, false)
            }
            _ => Err(error("unsupported collective")),
        }
    }

    fn write_pair(&mut self, target: &str, values: &[Def]) -> Result<(), Error> {
        if let Some((main, pred)) = target.split_once('|') {
            if values.len() != 2 {
                return Err(error("unexpected predicate result"));
            }
            self.write(main, values[0], false)?;
            self.write(pred, values[1], false)
        } else {
            self.write(target, values[0], false)
        }
    }

    fn atom(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let kind = op
            .suffix
            .iter()
            .find_map(|s| Atomic::from_token(s))
            .ok_or_else(|| error("missing atomic kind"))?;
        op.allow(
            1,
            &[
                "global",
                "shared",
                "shared::cta",
                "relaxed",
                "acquire",
                "release",
                "acq_rel",
                "cta",
                "gpu",
                "sys",
                "cluster",
                "noftz",
                "add",
                "min",
                "max",
                "inc",
                "dec",
                "and",
                "or",
                "xor",
                "exch",
                "cas",
            ],
        )?;
        let ty = op.types(1)?[0];
        let keep = op.base == "atom";
        let index = usize::from(keep);
        op.arity(args, index + 2 + usize::from(kind == Atomic::Cas))?;
        let ptr = self.address(args[index], op.space())?;
        let mut values = vec![ptr];
        values.extend(self.operands(&args[index + 1..], ty)?);
        let operation = Op::Atomic {
            kind,
            signed: ty.signed,
            memory: op.memory(),
        };
        if keep {
            let result = self.one(operation, &values, ty.ty);
            self.write(args[0], result, ty.signed)
        } else {
            self.emit(operation, &values, &[]);
            Ok(())
        }
    }

    fn async_copy(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let i32 = PtxType::raw(Type::I32);
        let operation = match op.suffix.as_slice() {
            ["async", "commit_group"] => {
                op.arity(args, 0)?;
                Op::AsyncCommit
            }
            ["async", "wait_all"] => {
                op.arity(args, 0)?;
                Op::AsyncWait(None)
            }
            ["async", "wait_group"] => {
                op.arity(args, 1)?;
                let count = parse_integer(args[0])
                    .filter(|count| *count <= 8)
                    .ok_or_else(|| error("async wait_group requires an immediate in 0..=8"))?;
                Op::AsyncWait(Some(count as u8))
            }
            [
                "async",
                cache @ ("ca" | "cg"),
                "shared" | "shared::cta",
                "global",
            ]
            | [
                "async",
                cache @ ("ca" | "cg"),
                "shared" | "shared::cta",
                "global",
                "L2::64B" | "L2::128B" | "L2::256B",
            ] => {
                if !matches!(args.len(), 3 | 4) {
                    return Err(error("async copy requires three or four operands"));
                }
                let bytes = parse_integer(args[2])
                    .filter(|bytes| matches!(*bytes, 4 | 8 | 16))
                    .filter(|bytes| *cache == "ca" || *bytes == 16)
                    .ok_or_else(|| error("invalid async copy size"))?;
                let dest = self.address(args[0], Space::Shared)?;
                let src = self.address(args[1], Space::Global)?;
                let mut values = vec![dest, src];
                let source = if let Some(extra) = args.get(3) {
                    if self.regs.get(extra.trim_start_matches('!')) == Some(&Type::PRED) {
                        values.push(self.operand(extra, PtxType::raw(Type::PRED))?);
                        CopySource::Ignore
                    } else {
                        values.push(self.operand(extra, i32)?);
                        CopySource::Size
                    }
                } else {
                    CopySource::Full
                };
                self.emit(
                    Op::AsyncCopy {
                        bytes: bytes as u8,
                        source,
                    },
                    &values,
                    &[],
                );
                return Ok(());
            }
            _ => return Err(error("unsupported asynchronous copy form")),
        };
        self.emit(operation, &[], &[]);
        Ok(())
    }

    fn fence(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 0)?;
        let memory = match op.suffix.as_slice() {
            ["gl"] if op.base == "membar" => Memory {
                scope: Scope::Gpu,
                order: Ordering::Sc,
            },
            ["cta"] if op.base == "membar" => Memory {
                scope: Scope::Cta,
                order: Ordering::Sc,
            },
            ["sys"] if op.base == "membar" => Memory {
                scope: Scope::Sys,
                order: Ordering::Sc,
            },
            ["acq_rel" | "sc", "cta" | "gpu" | "sys" | "cluster"] if op.base == "fence" => {
                op.memory()
            }
            _ => return Err(error("unsupported fence form")),
        };
        self.emit(Op::Fence(memory), &[], &[]);
        Ok(())
    }

    /// Unsigned packed sum of absolute differences. Accumulate in
    /// the full word so that byte differences cannot wrap independently.
    fn byte_sad(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 4)?;
        let ty = PtxType::raw(Type::I32);
        let x = self.operand(args[1], ty)?;
        let y = self.operand(args[2], ty)?;
        let mut acc = self.operand(args[3], ty)?;
        let mask = self.constant(Type::I32, 255);
        let controls = Float::default();
        for shift in [0, 8, 16, 24] {
            let count = self.constant(Type::I32, shift);
            let [a, b] = [x, y].map(|v| {
                let word = self.alu(Alu::Shr, ty, &[v, count], controls);
                self.alu(Alu::And, ty, &[word, mask], controls)
            });
            let hi = self.alu(Alu::Max, ty, &[a, b], controls);
            let lo = self.alu(Alu::Min, ty, &[a, b], controls);
            let diff = self.alu(Alu::Sub, ty, &[hi, lo], controls);
            acc = self.alu(Alu::Add, ty, &[acc, diff], controls);
        }
        self.write(args[0], acc, false)
    }

    fn surface(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        op.arity(args, 2)?;
        let (geometry, vector, bits) = match op.suffix.as_slice() {
            ["b", g, "v4", b, "trap"] => (*g, true, *b),
            ["b", g, b, "trap"] => (*g, false, *b),
            _ => return Err(error("unsupported surface mode")),
        };
        let scalar = match bits {
            "b8" => Scalar::I8,
            "b32" => Scalar::I32,
            _ => return Err(error("unsupported surface component")),
        };
        let ty = if vector {
            Type::Vector(4, scalar)
        } else {
            Type::Scalar(scalar)
        };
        let load = op.base == "suld";
        let (handle, coords) = args[usize::from(load)]
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .and_then(|s| s.split_once(','))
            .ok_or_else(|| error("expected surface handle and coordinates"))?;
        let coordinates = bundle(coords).ok_or_else(|| error("expected coordinate bundle"))?;
        let xyz = match (geometry, coordinates.as_slice()) {
            ("1d", [x]) => [*x, "0", "0"],
            ("2d", [x, y]) => [*x, *y, "0"],
            ("3d", [x, y, z, _]) => [*x, *y, *z],
            ("a2d", [z, x, y, _]) => [*x, *y, *z],
            _ => return Err(error("unsupported surface coordinates")),
        };
        let mut inputs = vec![self.operand(handle, PtxType::raw(Type::I64))?];
        inputs.extend(self.operands(&xyz, PtxType::raw(Type::I32))?);
        let width = (scalar.bits() / 8) as u8 * if vector { 4 } else { 1 };
        let ptr = self.one(Op::SurfaceAddress(width), &inputs, Type::Ptr(Space::Global));
        let regs = args[usize::from(!load)];
        let regs = if vector {
            regs
        } else {
            match bundle(regs) {
                Some(xs) if xs.len() == 1 => xs[0],
                None => regs,
                _ => return Err(error("expected a single surface component")),
            }
        };
        if load {
            let value = self.one(Op::Load(Memory::default()), &[ptr], ty);
            if vector {
                self.write_bundle(
                    &bundle(regs).ok_or_else(|| error("expected destination bundle"))?,
                    value,
                )
            } else {
                self.write(regs, value, false)
            }
        } else {
            let value = self.operand(regs, PtxType::raw(ty))?;
            self.emit(Op::Store(Memory::default()), &[ptr, value], &[]);
            Ok(())
        }
    }

    fn texture(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        let level = op.has("level");
        op.arity(args, 2 + usize::from(level))?;
        let modifiers = op.modifiers(2);
        let coords = match modifiers.strip_prefix(&["level"]).unwrap_or(modifiers) {
            ["1d", "v4"] => 1,
            ["2d" | "a1d", "v4"] => 2,
            ["3d" | "a2d" | "cube" | "acube", "v4"] => 4,
            _ => return Err(error("unsupported texture geometry or vector width")),
        };
        let types = op.types(2)?;
        let result_type = match types[0].ty.scalar() {
            Some(element @ (Scalar::I32 | Scalar::F32)) => Type::Vector(4, element),
            _ => return Err(error("invalid texture result type")),
        };
        let destination = bundle(args[0]).ok_or_else(|| error("expected texture destination"))?;
        let source = args[1]
            .strip_prefix('[')
            .and_then(|source| source.strip_suffix(']'))
            .ok_or_else(|| error("expected bracketed texture operands"))?;
        let (handle, coordinates) = source
            .split_once(',')
            .ok_or_else(|| error("missing texture coordinates"))?;
        let coordinates =
            bundle(coordinates).ok_or_else(|| error("expected texture coordinates"))?;
        if coordinates.len() != coords {
            return Err(error("texture coordinate count mismatch"));
        }
        let mut values = vec![self.operand(handle, PtxType::raw(Type::I64))?];
        if op.full == "tex.a2d.v4.f32.f32" {
            // KIR coordinates follow storage order, with an unfiltered layer.
            values.extend(self.operands(&coordinates[1..3], types[1])?);
            values.push(self.operand(coordinates[0], PtxType::raw(Type::I32))?);
        } else {
            values.extend(self.operands(&coordinates, types[1])?);
        }
        if level {
            values.push(self.operand(args[2], PtxType::raw(Scalar::F32))?);
        }
        let operation = match op.full.parse::<crate::ir::Sample>() {
            Ok(kind) => Op::Sample(kind),
            Err(_) => Op::OpaqueTexture(op.full.to_owned()),
        };
        let result = self.one(operation, &values, result_type);
        self.write_bundle(&destination, result)
    }

    fn fragment(&mut self, op: &Opcode<'_>, args: &[&str]) -> Result<(), Error> {
        if !op.has("sync") || !op.has("aligned") {
            return Err(error("unsupported fragment operation"));
        }
        let store = op.base == "wmma" && op.has("store");
        let load = op.base == "ldmatrix" || op.has("load");
        if args.is_empty() || (load || store) && args.len() < 2 {
            return Err(error("missing fragment operands"));
        }
        let dst = if store {
            None
        } else {
            Some(bundle(args[0]).ok_or_else(|| error("expected a fragment destination"))?)
        };
        let mut values = Vec::new();
        let mut memory = None;
        for &arg in &args[usize::from(!store)..] {
            if let Some(regs) = bundle(arg) {
                let ty = self.fragment_type(&regs)?;
                let Type::Fragment(_, element) = ty else {
                    return Err(error("expected a fragment type"));
                };
                let parts = self.operands(&regs, PtxType::raw(element))?;
                values.push(self.one(Op::Pack, &parts, ty));
            } else if arg.starts_with('[') {
                let ptr = self.address(arg, op.space())?;
                memory = Some(op.space());
                values.push(ptr);
            } else {
                values.push(self.operand(arg, PtxType::raw(Type::I32))?);
            }
        }
        use crate::ir::{Matrix as M, MatrixOp as T};
        let canonical = op.full.replace(".global.", ".").replace(".shared.", ".");
        let tile = match canonical.as_str() {
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32" if canonical == op.full => {
                Some((T::Mma16816, M::F16))
            }
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" if canonical == op.full => {
                Some((T::Mma16816, M::Bf16))
            }
            "wmma.mma.sync.aligned.row.col.m16n16k16.f32.f32" => Some((T::Mma, M::F16)),
            "wmma.mma.sync.aligned.row.col.m16n16k16.s32.u8.u8.s32" => Some((T::Mma, M::U8)),
            "wmma.mma.sync.aligned.row.col.m16n16k16.f32.bf16.bf16.f32" => Some((T::Mma, M::Bf16)),
            "wmma.mma.sync.aligned.row.col.m16n16k8.f32.tf32.tf32.f32" => Some((T::Mma, M::Tf32)),
            "wmma.mma.sync.aligned.row.col.m8n8k4.f64.f64.f64.f64.rn" => Some((T::Mma, M::F64)),
            name => [
                ("wmma.load.a.sync.aligned.row.", T::LoadA),
                ("wmma.load.b.sync.aligned.col.", T::LoadB),
                ("wmma.load.c.sync.aligned.row.", T::LoadC),
                ("wmma.store.d.sync.aligned.row.", T::StoreD),
            ]
            .into_iter()
            .find_map(|(prefix, t)| {
                let acc = matches!(t, T::LoadC | T::StoreD);
                Some((
                    t,
                    match (name.strip_prefix(prefix)?, acc) {
                        ("m16n16k16.f16", false) | ("m16n16k16.f32", true) => M::F16,
                        ("m16n16k16.bf16", false) => M::Bf16,
                        ("m16n16k16.u8", false) | ("m16n16k16.s32", true) => M::U8,
                        ("m16n16k8.tf32", false) | ("m16n16k8.f32", true) => M::Tf32,
                        ("m8n8k4.f64", _) => M::F64,
                        _ => return None,
                    },
                ))
            }),
        };
        let operation = if let Some((kind, m)) = tile {
            if !matches!(kind, T::Mma | T::Mma16816) && values.len() == 1 + usize::from(store) {
                let stride = if matches!(kind, T::LoadA | T::LoadB) {
                    m.depth()
                } else {
                    m.side()
                };
                values.push(self.operand(&stride.to_string(), PtxType::raw(Type::I32))?);
            }
            Op::Matrix(kind, m)
        } else {
            Op::Opaque {
                opcode: op.full.to_owned(),
                space: memory,
            }
        };
        if let Some(dst) = dst {
            let ty = self.fragment_type(&dst)?;
            let result = self.one(operation, &values, ty);
            self.write_bundle(&dst, result)
        } else {
            self.emit(operation, &values, &[]);
            Ok(())
        }
    }

    fn fragment_type(&self, regs: &[&str]) -> Result<Type, Error> {
        let width = u8::try_from(regs.len()).map_err(|_| error("fragment too wide"))?;
        let &first = regs.first().ok_or_else(|| error("empty fragment"))?;
        let element = self
            .register(first)?
            .1
            .scalar()
            .ok_or_else(|| error("fragment requires scalar registers"))?;
        if regs
            .iter()
            .any(|reg| self.regs.get(reg) != Some(&Type::Scalar(element)))
        {
            return Err(error("mixed fragment register types"));
        }
        Ok(Type::Fragment(width, element))
    }
}

impl Lowerer<'_> {
    /// Resolve a static format address through the same-block PTX call
    /// parameter stores. Never infer a format from the name of the kernel.
    fn format_offset(&self, slot: u64) -> Result<u64, Error> {
        let mut known = HashMap::new();
        let mut address = None;
        for inst in &self.blocks[self.cur].code {
            match inst.op {
                Op::Const(x) => {
                    known.insert(inst.results[0].id, x);
                }
                Op::Bitcast | Op::Address | Op::SpaceCast | Op::AddrBits => {
                    if let Some(&v) = known.get(&inst.args[0]) {
                        known.insert(inst.results[0].id, v);
                    }
                }
                Op::Store(_)
                    if self.types[inst.args[0].0 as usize] == Type::Ptr(Space::Local)
                        && known.get(&inst.args[0]) == Some(&slot) =>
                {
                    address = known.get(&inst.args[1]).copied();
                }
                _ => (),
            }
        }
        address.ok_or_else(|| error("vprintf requires a static format in a call parameter"))
    }

    fn call_parameter(&mut self, name: &str, bytes: usize) -> Result<Def, Error> {
        let sym = self.lookup_symbol(name)?;
        if sym.object.space != Space::Param || sym.space != Space::Local || sym.size != bytes {
            return Err(error("invalid device call parameter"));
        }
        let offset = self.constant(Type::I64, sym.offset);
        Ok(self.one(Op::Address, &[offset], Type::Ptr(Space::Local)))
    }

    // Standalone ABI: the host binds a condition handle to a writable
    // global u32. The graph executor consumes it after kernel completion.
    fn graph_condition(&mut self, params: &str) -> Result<(), Error> {
        let (handle, value) = params
            .strip_prefix('(')
            .and_then(|s| s.strip_suffix(')'))
            .and_then(|s| s.split_once(','))
            .ok_or_else(|| error("expected condition handle and value"))?;
        let handle = self.call_parameter(handle.trim(), 8)?;
        let value = self.call_parameter(value.trim(), 4)?;
        let mem = Memory::default();
        let addr = self.one(Op::Load(mem), &[handle], Type::I64);
        let target = self.one(Op::Address, &[addr], Type::Ptr(Space::Global));
        let word = self.one(Op::Load(mem), &[value], Type::I32);
        self.emit(Op::Store(mem), &[target, word], &[]);
        Ok(())
    }

    fn device_printf(&mut self, result: &str, params: &str) -> Result<(), Error> {
        use crate::printf::{BYTES, CAPACITY, NAME, format_string};
        let group = |x: &str| x.starts_with('(') && x.ends_with(')');
        if !group(result) || !group(params) {
            return Err(error("expected parenthesized vprintf parameters"));
        }
        let (fmt, args) = params[1..params.len() - 1]
            .split_once(',')
            .ok_or_else(|| error("expected two vprintf parameters"))?;
        let result = &result[1..result.len() - 1];
        let dest = self.call_parameter(result, 4)?;
        self.call_parameter(fmt, 8)?;
        let slot = self.lookup_symbol(fmt)?.offset;
        let offset = self.format_offset(slot)?;
        let format = self
            .data
            .values()
            .find(|d| d.space == Space::Global && d.offset == offset)
            .ok_or_else(|| error("unknown vprintf format address"))?;
        let count = format_string(format)?.matches("%d").count();
        let end = self
            .symbols
            .values()
            .filter(|s| s.space == Space::Global)
            .map(|s| s.offset as usize + s.size)
            .max()
            .unwrap_or(0);
        let base = align(end, 16)?;
        if self.symbols.contains_key(NAME) || (base as u64) + BYTES as u64 > u64::from(u32::MAX) {
            return Err(error("cannot reserve printf output"));
        }
        self.data
            .entry(NAME.to_owned())
            .or_insert_with(|| StaticData {
                name: NAME.to_owned(),
                space: Space::Global,
                offset: base as u64,
                size: BYTES,
                alignment: 16,
                initial: Vec::new(),
            });
        let mem = Memory::default();
        let param = self.call_parameter(args, 8)?;
        let ptr = self.one(Op::Load(mem), &[param], Type::I64);
        let mut fields = vec![self.constant(Type::I32, offset)];
        for i in 0..count {
            let off = self.constant(Type::I64, (i * 4) as u64);
            let addr = self.one(
                Op::Alu {
                    kind: Alu::Add,
                    signed: false,
                    signed_rhs: false,
                    float: Float::default(),
                },
                &[ptr, off],
                Type::I64,
            );
            let p = self.one(Op::Address, &[addr], Type::Ptr(Space::Generic));
            fields.push(self.one(Op::Load(mem), &[p], Type::I32));
        }
        let addr = self.constant(Type::I64, base as u64);
        let counter = self.one(Op::Address, &[addr], Type::Ptr(Space::Global));
        let one = self.constant(Type::I32, 1);
        let index = self.one(
            Op::Atomic {
                kind: Atomic::Add,
                signed: false,
                memory: mem,
            },
            &[counter, one],
            Type::I32,
        );
        let word = PtxType::raw(Type::I32);
        let mask = self.constant(Type::I32, (CAPACITY - 1) as u64);
        let index = self.alu(Alu::And, word, &[index, mask], Float::default());
        let four = self.constant(Type::I32, 4);
        let record = self.alu(Alu::Shl, word, &[index, four], Float::default());
        for (i, field) in fields.into_iter().enumerate() {
            let off = self.constant(Type::I32, (base + 4 + i * 4) as u64);
            let addr = self.alu(Alu::Add, word, &[record, off], Float::default());
            let p = self.one(Op::Address, &[addr], Type::Ptr(Space::Global));
            self.emit(Op::Store(mem), &[p, field], &[]);
        }
        let n = self.constant(Type::I32, count as u64);
        self.emit(Op::Store(mem), &[dest, n], &[]);
        Ok(())
    }
}
