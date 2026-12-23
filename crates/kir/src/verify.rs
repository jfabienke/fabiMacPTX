use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ir::{
    Alu, Atomic, Barrier, BlockId, Cmp, CopySource, Def, Inst, Kernel, Module, Op, Ordering,
    Scalar, Space, StaticData, Terminator, Type, ValueId, Vote,
};
use crate::{Error, error};

#[derive(Clone, Copy)]
struct Location {
    block: usize,
    index: Option<usize>,
    ty: Type,
}

impl Module {
    /// Checks kernel names and verifies every kernel.
    ///
    /// # Errors
    ///
    /// Returns an error for duplicate names or an invalid kernel.
    pub fn verify(&self) -> Result<(), Error> {
        self.verify_with(Kernel::verify)
    }

    /// Check cross-entry invariants after each kernel passed verification individually.
    pub(crate) fn verify_links(&self) -> Result<(), Error> {
        self.verify_with(|_| Ok(()))
    }

    fn verify_with(&self, check: impl Fn(&Kernel) -> Result<(), Error>) -> Result<(), Error> {
        let mut names = HashSet::with_capacity(self.kernels.len());
        for kernel in &self.kernels {
            if !names.insert(&kernel.name) {
                return Err(error(format!("duplicate kernel {}", kernel.name)));
            }
            check(kernel)?;
        }
        verify_static(self.kernels.iter().flat_map(|kernel| &kernel.data))
    }
}

impl Kernel {
    /// Checks types, SSA dominance, control flow, and parameter layout.
    ///
    /// # Errors
    ///
    /// Returns an error identifying the invalid kernel or instruction.
    pub fn verify(&self) -> Result<(), Error> {
        verify_kernel(self).map_err(|e| error(format!("{}: {e}", self.name)))
    }
}

fn verify_static<'a>(objects: impl Iterator<Item = &'a StaticData>) -> Result<(), Error> {
    let mut names = HashMap::new();
    let mut ranges: BTreeMap<(u8, u64), u64> = BTreeMap::new();
    for object in objects {
        let which = match object.space {
            Space::Global => 0,
            Space::Const => 1,
            _ => return Err(error("static module data requires global or const memory")),
        };
        if object.name.is_empty()
            || object.name.chars().any(char::is_whitespace)
            || object.size == 0
            || object.initial.len() > object.size
            || !object.alignment.is_power_of_two()
            || !object.offset.is_multiple_of(object.alignment as u64)
        {
            return Err(error(format!("invalid static data {}", object.name)));
        }
        let end = object
            .offset
            .checked_add(object.size as u64)
            .ok_or_else(|| error("static data range overflow"))?;
        if let Some(previous) = names.insert(&object.name, object) {
            if previous != object {
                return Err(error(format!(
                    "inconsistent static data for {}",
                    object.name
                )));
            }
        } else if ranges.insert((which, object.offset), end).is_some() {
            return Err(error("overlapping static data"));
        }
    }
    let mut previous = None;
    for ((which, start), end) in ranges {
        if previous.is_some_and(|(space, old_end)| which == space && start < old_end) {
            return Err(error("overlapping static data"));
        }
        previous = Some((which, end));
    }
    Ok(())
}

fn verify_kernel(kernel: &Kernel) -> Result<(), Error> {
    let valid_name = |name: &str| !name.is_empty() && !name.chars().any(char::is_whitespace);
    if !valid_name(&kernel.name) {
        return Err(error("invalid kernel name"));
    }
    verify_static(kernel.data.iter())?;
    let mut names = HashSet::new();
    let mut ranges = Vec::new();
    for param in &kernel.params {
        // An array occupies its full declared extent, including every element.
        let end = param.offset.checked_add(param.size as u64);
        if !valid_name(&param.name)
            || !names.insert(&param.name)
            || param.size == 0
            || !param
                .size
                .is_multiple_of(param.ty.bits().div_ceil(8).max(1) as usize)
            || !memory_type(param.ty)
            || !valid_type(param.ty)
            || end.is_none_or(|end| end > kernel.layout.param as u64)
        {
            return Err(error(format!("invalid parameter {}", param.name)));
        }
        ranges.push((param.offset, end.unwrap_or_default()));
    }
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
        return Err(error("overlapping parameters"));
    }
    if kernel
        .blocks
        .first()
        .is_none_or(|entry| !entry.args.is_empty())
    {
        return Err(error("expected an entry block with no block arguments"));
    }

    // Most frontends number values consecutively. Bound the direct index by
    // input size, never by a user-supplied ID (text KIR permits sparse IDs).
    let slots = kernel
        .blocks
        .iter()
        .map(|b| b.args.len() + b.insts.len())
        .sum();
    let mut defs = Definitions {
        dense: vec![None; slots],
        sparse: HashMap::new(),
    };
    let mut preds = vec![Vec::new(); kernel.blocks.len()];
    for (block, data) in kernel.blocks.iter().enumerate() {
        for def in &data.args {
            define(&mut defs, *def, block, None)?;
        }
        for (index, inst) in data.insts.iter().enumerate() {
            for def in &inst.results {
                define(&mut defs, *def, block, Some(index))?;
            }
        }
        for edge in data.term.edges() {
            if edge.target == BlockId(0) {
                return Err(error("control flow into the entry block"));
            }
            preds
                .get_mut(edge.target.0)
                .ok_or_else(|| error("unknown block target"))?
                .push(block);
        }
    }

    let rpo = reverse_postorder(kernel);
    if rpo.len() != kernel.blocks.len() {
        return Err(error("unreachable block"));
    }
    let dominators = immediate_dominators(&rpo, &preds);
    let mut args = Vec::new();
    for (block, data) in kernel.blocks.iter().enumerate() {
        let use_type = |id: &ValueId, index| {
            let def = defs
                .get(id)
                .ok_or_else(|| error(format!("undefined value %{}", id.0)))?;
            let dominates = if block == def.block {
                def.index.is_none_or(|def_index| def_index < index)
            } else {
                let mut ancestor = dominators[block];
                while ancestor != def.block && ancestor != 0 {
                    ancestor = dominators[ancestor];
                }
                ancestor == def.block
            };
            if !dominates {
                return Err(error(format!(
                    "definition of %{} does not dominate ^{block}",
                    id.0
                )));
            }
            Ok(def.ty)
        };
        for (index, inst) in data.insts.iter().enumerate() {
            args.clear();
            for id in &inst.args {
                args.push(use_type(id, index)?);
            }
            if !signature(inst, &args) {
                return Err(error(format!(
                    "invalid signature in ^{block} at {index}: {:?}",
                    inst.op
                )));
            }
        }
        let index = data.insts.len();
        if let Terminator::Cond { pred, .. } = &data.term
            && use_type(pred, index)? != Type::PRED
        {
            return Err(error("branch condition must be pred"));
        }
        for edge in data.term.edges() {
            let params = &kernel.blocks[edge.target.0].args;
            if edge.args.len() != params.len() {
                return Err(error(format!(
                    "argument count mismatch on edge to ^{}",
                    edge.target.0
                )));
            }
            for (id, def) in edge.args.iter().zip(params) {
                if use_type(id, index)? != def.ty {
                    return Err(error(format!(
                        "argument type mismatch on edge to ^{}",
                        edge.target.0
                    )));
                }
            }
        }
    }
    Ok(())
}

struct Definitions {
    dense: Vec<Option<Location>>,
    sparse: HashMap<ValueId, Location>,
}

impl Definitions {
    fn get(&self, id: &ValueId) -> Option<&Location> {
        match self.dense.get(id.0 as usize) {
            Some(slot) => slot.as_ref(),
            None => self.sparse.get(id),
        }
    }

    fn insert(&mut self, id: ValueId, loc: Location) -> Option<Location> {
        match self.dense.get_mut(id.0 as usize) {
            Some(slot) => slot.replace(loc),
            None => self.sparse.insert(id, loc),
        }
    }
}

fn define(
    defs: &mut Definitions,
    def: Def,
    block: usize,
    index: Option<usize>,
) -> Result<(), Error> {
    if !valid_type(def.ty) {
        return Err(error(format!("invalid type for %{}", def.id.0)));
    }
    if defs
        .insert(
            def.id,
            Location {
                block,
                index,
                ty: def.ty,
            },
        )
        .is_some()
    {
        return Err(error(format!("duplicate definition %{}", def.id.0)));
    }
    Ok(())
}

fn valid_type(ty: Type) -> bool {
    match ty {
        Type::Vector(width, element) => (2..=16).contains(&width) && element != Scalar::Pred,
        Type::Fragment(width, element) => width != 0 && element != Scalar::Pred,
        _ => true,
    }
}

fn memory_type(ty: Type) -> bool {
    !matches!(ty, Type::Fragment(..) | Type::Scalar(Scalar::Pred))
}

pub(crate) fn reverse_postorder(kernel: &Kernel) -> Vec<usize> {
    let mut visited = vec![false; kernel.blocks.len()];
    let mut stack = vec![(0, false)];
    let mut order = Vec::new();
    while let Some((block, expanded)) = stack.pop() {
        if expanded {
            order.push(block);
        } else if !visited[block] {
            visited[block] = true;
            stack.push((block, true));
            stack.extend(
                kernel.blocks[block]
                    .term
                    .edges()
                    .map(|edge| (edge.target.0, false)),
            );
        }
    }
    order.reverse();
    order
}

fn immediate_dominators(rpo: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut rank = vec![0; rpo.len()];
    for (index, &block) in rpo.iter().enumerate() {
        rank[block] = index;
    }
    let mut idom = vec![usize::MAX; rpo.len()];
    idom[0] = 0;
    loop {
        let mut changed = false;
        for &block in &rpo[1..] {
            let mut dom = usize::MAX;
            for &pred in &preds[block] {
                if idom[pred] == usize::MAX {
                    continue;
                }
                if dom == usize::MAX {
                    dom = pred;
                }
                let mut other = pred;
                while dom != other {
                    if rank[dom] > rank[other] {
                        dom = idom[dom];
                    } else {
                        other = idom[other];
                    }
                }
            }
            changed |= dom != idom[block];
            idom[block] = dom;
        }
        if !changed {
            return idom;
        }
    }
}

pub(crate) fn signature(inst: &Inst, args: &[Type]) -> bool {
    let multiple: Vec<_>;
    let results = match inst.results.as_slice() {
        [] => &[][..],
        [one] => std::slice::from_ref(&one.ty),
        many => {
            multiple = many.iter().map(|def| def.ty).collect();
            multiple.as_slice()
        }
    };
    let int = |ty: Type| ty.scalar().is_some_and(Scalar::is_int);
    let aggregate = |ty| matches!(ty, Type::Fragment(..) | Type::Vector(..));
    let ptr = |ty| matches!(ty, Type::Ptr(_));
    let writable =
        |ty| matches!(ty, Type::Ptr(space) if !matches!(space, Space::Const | Space::Param));
    let i32 = Type::I32;
    let pred = Type::PRED;
    match (&inst.op, args, results) {
        (Op::Const(bits), [], [out]) => out
            .scalar()
            .is_some_and(|s| s.bits() == 64 || *bits < (1 << s.bits())),
        (Op::Undef, [], [_]) => true,
        (Op::Special(reg), [], [ty]) => *ty == reg.ty(),
        (Op::ActiveMask, [], [Type::I32]) => true,
        (Op::EnvReg(index), [], [Type::I32]) => *index < 32,
        (Op::Trap, [], []) => true,
        (Op::NanoSleep, [Type::I32], []) => true,
        (Op::Alu { kind, float, .. }, _, [out]) => alu(*kind, *out, args, *float),
        (Op::Cmp { kind, ftz, .. }, [a, b], [Type::PRED]) => {
            a == b
                && a.scalar().is_some_and(|s| {
                    s.is_float()
                        || (!ftz
                            && (s.is_int() || matches!(kind, Cmp::Eq | Cmp::Ne))
                            && matches!(
                                kind,
                                Cmp::Eq | Cmp::Ne | Cmp::Lt | Cmp::Le | Cmp::Gt | Cmp::Ge
                            ))
                })
        }
        (
            Op::Convert {
                integral, float, ..
            },
            [src],
            [dst],
        ) => {
            matches!((src.scalar(), dst.scalar()), (Some(a), Some(b))
                if (a.is_int() || a.is_float()) && (b.is_int() || b.is_float())
                    && (!integral || a.is_float() && b.is_float())
                    && (!float.ftz || a.is_float() || b.is_float()))
        }
        (Op::Tf32(_), [Type::Scalar(Scalar::F32)], [Type::I32]) => true,
        (
            Op::UnpackE4m3 | Op::UnpackE5m2,
            [Type::Scalar(Scalar::I16)],
            [Type::Vector(2, Scalar::F16)],
        ) => true,
        (
            Op::PackE4m3 | Op::PackE5m2,
            [Type::Scalar(Scalar::F32), Type::Scalar(Scalar::F32)],
            [Type::Scalar(Scalar::I16)],
        ) => true,
        (Op::Bitcast, [src], [dst]) => {
            !ptr(*src)
                && !ptr(*dst)
                && !matches!(src, Type::Fragment(..))
                && !matches!(dst, Type::Fragment(..))
                && src.bits() == dst.bits()
        }
        (Op::Pack, _, [Type::Vector(n, element) | Type::Fragment(n, element)]) => {
            args.len() == usize::from(*n) && args.iter().all(|arg| *arg == Type::Scalar(*element))
        }
        (Op::Extract(index), [Type::Vector(n, element) | Type::Fragment(n, element)], [out]) => {
            index < n && *out == Type::Scalar(*element)
        }
        (Op::Select, [p, a, b], [out]) => *p == pred && a == b && a == out,
        (Op::Address, [src], [dst]) => int(*src) && ptr(*dst),
        (Op::AddrBits, [src], [dst]) => ptr(*src) && int(*dst),
        (Op::SpaceCast, [src], [dst]) => {
            ptr(*src)
                && ptr(*dst)
                && (*src == Type::Ptr(Space::Generic) || *dst == Type::Ptr(Space::Generic))
        }
        (Op::IsSpace(space), [Type::Ptr(Space::Generic)], [Type::PRED]) => {
            !matches!(space, Space::Generic | Space::Param)
        }
        (Op::Load(memory), [addr], [out]) => {
            ptr(*addr)
                && memory_type(*out)
                && matches!(
                    memory.order,
                    Ordering::Relaxed | Ordering::Acquire | Ordering::Volatile
                )
        }
        (Op::Store(memory), [addr, data], []) => {
            writable(*addr)
                && memory_type(*data)
                && matches!(
                    memory.order,
                    Ordering::Relaxed | Ordering::Release | Ordering::Volatile
                )
        }
        (Op::Fence(memory), [], []) => matches!(memory.order, Ordering::AcqRel | Ordering::Sc),
        (
            Op::AsyncCopy { bytes, source },
            [
                Type::Ptr(Space::Shared),
                Type::Ptr(Space::Global),
                tail @ ..,
            ],
            [],
        ) => {
            matches!(bytes, 4 | 8 | 16)
                && tail
                    == match source {
                        CopySource::Full => None,
                        CopySource::Size => Some(i32),
                        CopySource::Ignore => Some(pred),
                    }
                    .as_slice()
        }
        (Op::AsyncCommit, [], []) => true,
        (Op::AsyncWait(count), [], []) => count.is_none_or(|count| count <= 8),
        (Op::Atomic { kind, memory, .. }, [addr, value, rest @ ..], []) => {
            writable(*addr)
                && !matches!(addr, Type::Ptr(Space::Local))
                && !matches!(kind, Atomic::Cas | Atomic::Exch)
                && matches!(memory.order, Ordering::Relaxed | Ordering::Release)
                && atomic(*kind, *value, rest)
        }
        (Op::Atomic { kind, memory, .. }, [addr, value, rest @ ..], [out]) => {
            writable(*addr)
                && !matches!(addr, Type::Ptr(Space::Local))
                && value == out
                && !matches!(memory.order, Ordering::Volatile | Ordering::Sc)
                && atomic(*kind, *value, rest)
        }
        (Op::Barrier { kind, counted, .. }, _, _) => {
            let mut expected = vec![i32];
            if *counted {
                expected.push(i32);
            }
            let out = match kind {
                Barrier::Arrive if !counted => return false,
                Barrier::Sync | Barrier::Arrive => None,
                Barrier::Popc => Some(i32),
                Barrier::And | Barrier::Or => Some(pred),
            };
            if out.is_some() {
                expected.push(pred);
            }
            args == expected && results == out.as_slice()
        }
        (Op::WarpBarrier, [Type::I32], []) => true,
        (Op::Matrix(op, m), inputs, outputs) => {
            use crate::ir::MatrixOp;
            let ptr = matches!(
                inputs.first(),
                Some(Type::Ptr(Space::Global | Space::Shared | Space::Generic))
            );
            match op {
                MatrixOp::Mma16816 => {
                    use crate::ir::{Matrix, Scalar};
                    let acc = Type::Fragment(4, Scalar::F32);
                    matches!(m, Matrix::F16 | Matrix::Bf16)
                        && inputs
                            == [
                                Type::Fragment(4, Scalar::I32),
                                Type::Fragment(2, Scalar::I32),
                                acc,
                            ]
                        && outputs == [acc]
                }
                MatrixOp::Mma => {
                    inputs == [m.input(), m.input(), m.output()] && outputs == [m.output()]
                }
                MatrixOp::StoreD => {
                    ptr && inputs[1..] == [m.output(), Type::I32] && outputs.is_empty()
                }
                _ => {
                    ptr && inputs[1..] == [Type::I32]
                        && outputs
                            == [if *op == MatrixOp::LoadC {
                                m.output()
                            } else {
                                m.input()
                            }]
                }
            }
        }
        (Op::MovMatrix, [Type::I32], [Type::I32]) => true,
        (Op::Shuffle(_), [Type::I32, Type::I32, Type::I32, Type::I32], [Type::I32, Type::PRED]) => {
            true
        }
        (Op::Vote(kind), [Type::PRED, Type::I32], [out]) => {
            *out == if *kind == Vote::Ballot { i32 } else { pred }
        }
        (Op::Match { all }, [key, Type::I32], [Type::I32]) => {
            !all && matches!(*key, Type::I32 | Type::I64)
        }
        (Op::Match { all }, [key, Type::I32], [Type::I32, Type::PRED]) => {
            *all && matches!(*key, Type::I32 | Type::I64)
        }
        (Op::Redux { kind, .. }, [Type::I32, Type::I32], [Type::I32]) => {
            matches!(
                kind,
                Alu::Add | Alu::Min | Alu::Max | Alu::And | Alu::Or | Alu::Xor
            )
        }
        (
            Op::Redux { kind, .. },
            [Type::Scalar(Scalar::F32), Type::I32],
            [Type::Scalar(Scalar::F32)],
        ) => matches!(kind, Alu::Min | Alu::Max | Alu::MinNan | Alu::MaxNan),
        (
            Op::SurfaceAddress(1 | 4 | 16),
            [Type::I64, Type::I32, Type::I32, Type::I32],
            [Type::Ptr(Space::Global)],
        ) => true,
        (Op::Sample(kind), [Type::I64, coords @ ..], [Type::Vector(4, out)]) => {
            if *kind == crate::ir::Sample::Layered2 {
                return *out == Scalar::F32
                    && coords
                        == [
                            Type::Scalar(Scalar::F32),
                            Type::Scalar(Scalar::F32),
                            Type::I32,
                        ];
            }
            let input = if kind.integer_coordinates() {
                Scalar::I32
            } else {
                Scalar::F32
            };
            let result = if kind.integer_channels() {
                Scalar::I32
            } else {
                Scalar::F32
            };
            *out == result
                && coords.len()
                    == kind.dimensions().next_power_of_two()
                        + usize::from(*kind == crate::ir::Sample::Level2)
                && coords.iter().all(|t| *t == Type::Scalar(input))
        }
        (Op::OpaqueTexture(opcode), [Type::I64, inputs @ ..], [Type::Vector(4, out)]) => {
            if !opcode.starts_with("tex.")
                || opcode.chars().any(char::is_whitespace)
                || !matches!(out, Scalar::I32 | Scalar::F32)
            {
                return false;
            }
            let coordinates = if opcode.starts_with("tex.level.") {
                match inputs {
                    [coordinates @ .., Type::Scalar(Scalar::F32)] => coordinates,
                    _ => return false,
                }
            } else {
                inputs
            };
            matches!(coordinates, [first, ..] if matches!(coordinates.len(), 1 | 2 | 4)
                && matches!(first, Type::Scalar(Scalar::I32 | Scalar::F32))
                && coordinates.iter().all(|coordinate| coordinate == first))
        }
        (Op::Opaque { opcode, space }, _, _) => {
            let family = opcode.split('.').next();
            !opcode.chars().any(char::is_whitespace)
                && matches!(family, Some("mma" | "wmma" | "ldmatrix"))
                && args
                    .iter()
                    .any(|arg| matches!(arg, Type::Fragment(..) | Type::Ptr(_)))
                && results.iter().all(|out| matches!(out, Type::Fragment(..)))
                && args
                    .iter()
                    .all(|arg| !aggregate(*arg) || matches!(arg, Type::Fragment(..)))
                && args.iter().all(|arg| match arg {
                    Type::Ptr(actual) => Some(*actual) == *space,
                    _ => true,
                })
        }
        _ => false,
    }
}

fn alu(kind: Alu, out: Type, args: &[Type], float: crate::ir::Float) -> bool {
    if args.len() != kind.arity() {
        return false;
    }
    let element = match out {
        Type::Scalar(element) | Type::Vector(_, element) => element,
        _ => return false,
    };
    if matches!(kind, Alu::Lg2 | Alu::Sin | Alu::Cos | Alu::Tanh) {
        return out == Scalar::F32.into() && args == [out];
    }
    if element.is_float() {
        return args.iter().all(|arg| *arg == out)
            && matches!(
                kind,
                Alu::Add
                    | Alu::Sub
                    | Alu::Mul
                    | Alu::Div
                    | Alu::Fma
                    | Alu::Min
                    | Alu::Max
                    | Alu::MinNan
                    | Alu::MaxNan
                    | Alu::Neg
                    | Alu::Abs
                    | Alu::Ex2
                    | Alu::Rsqrt
                    | Alu::Sqrt
                    | Alu::CopySign
            );
    }
    if float != crate::ir::Float::default() || !matches!(out, Type::Scalar(_)) {
        return false;
    }
    match kind {
        Alu::Bfi => {
            matches!(out, Type::I32 | Type::I64) && args == [out, out, Type::I32, Type::I32]
        }
        Alu::Bfind | Alu::BfindShift => {
            out == Type::I32 && matches!(args[0], Type::I32 | Type::I64)
        }
        Alu::BmskClamp | Alu::BmskWrap => out == Type::I32 && args == [Type::I32; 2],
        Alu::Shl | Alu::Shr => element.is_int() && args == [out, Type::I32],
        Alu::Popc | Alu::Clz => out == Type::I32 && args[0].scalar().is_some_and(Scalar::is_int),
        Alu::Prmt | Alu::Dp4a => out == Type::I32 && args == [out; 3],
        Alu::Not | Alu::And | Alu::Or | Alu::Xor => args.iter().all(|arg| *arg == out),
        Alu::Fma
        | Alu::Ex2
        | Alu::Rsqrt
        | Alu::Sqrt
        | Alu::CopySign
        | Alu::Sin
        | Alu::Cos
        | Alu::Lg2
        | Alu::Tanh
        | Alu::MinNan
        | Alu::MaxNan => false,
        _ => element.is_int() && args.iter().all(|arg| *arg == out),
    }
}

fn atomic(kind: Atomic, ty: Type, rest: &[Type]) -> bool {
    match kind {
        Atomic::Add => {
            rest.is_empty()
                && matches!(
                    ty,
                    Type::Scalar(
                        Scalar::I32
                            | Scalar::I64
                            | Scalar::F32
                            | Scalar::F64
                            | Scalar::F16
                            | Scalar::Bf16
                    ) | Type::Vector(2, Scalar::F16 | Scalar::Bf16)
                )
        }
        Atomic::Cas => {
            matches!(ty, Type::Scalar(Scalar::I16 | Scalar::I32 | Scalar::I64)) && rest == [ty]
        }
        Atomic::Inc | Atomic::Dec => ty == Type::I32 && rest.is_empty(),
        _ => matches!(ty, Type::I32 | Type::I64) && rest.is_empty(),
    }
}
