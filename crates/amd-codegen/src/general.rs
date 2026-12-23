// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verified KIR to CDNA. Track pointer provenance separately from 32-bit
//! values. A logical block is flattened into one or more physical waves.
use crate::fp64::{mov, shift, vm};
use crate::{
    AbiArg, AbiLayout, AmdArtifact, SimMemory, SimReport, execute_decoded,
    verify_hsaco_against_contract,
};
use amd_isa::{
    AmdInst as I, AmdTarget, Cdna3WaitCnt, ScalarSrc as S, Sgpr, SgprPair, VecSrc as X, Vgpr as V,
};
use kir::ir::{
    Alu, Barrier, Cmp, Float, Kernel, Memory, Op, Scope, Shuffle, Space, Special, Terminator, Type,
    ValueId, Vote,
};
use std::collections::{HashMap, HashSet};
use std::time::Instant;

mod combine;
mod opt;
mod schedule;
mod specialize;
pub(crate) use specialize::runtime::{
    RECOMPILE_LIMIT, abi as reusable_abi, compile_alternative, compile_comparison_control,
};
#[derive(Debug, Clone, Copy)]
pub(crate) enum SyncScope {
    WarpMask(u8, u32),
    Uniform(u8, u32),
    Groups(u64, bool),
    Segment(u64),
}
pub use specialize::runtime::{ReusableProgram, RuntimeGrid, compile_reusable};
pub use specialize::{
    compile_for_launch, compile_profiled, compile_with_descriptors, compile_with_relocations,
};

type Result<T> = std::result::Result<T, String>;
type Reg = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Index {
    Other,
    X,
    Y,
    Tid,
    Cta,
    Start,
    Global,
    Reverse,
    DoubleBytes,
    ReverseBytes,
    LocalBytes,
    Bytes,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Value {
    Constant(u64),
    Param(u64),
    Base(u8),
    Address(u8, Reg),
    DoubleAddress(u8, Reg),
    Double(Reg),
    Shared(Reg),
    Word(Reg, Index),
}
use Value::{Address, Base, Constant, Double, DoubleAddress, Param, Shared, Word};
const F64: Type = Type::Scalar(kir::ir::Scalar::F64);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    PanelScale(bool),
    SkipIf,
    EndSkip,
    Copy,
    Repeat(u32),
    Latch,
    Literal(u32),
    Scalar(u8),
    Thread,
    Binary(Alu, bool),
    ScalarBinary(Alu, S),
    Ternary(amd_isa::TernaryOp, [Option<S>; 3]),
    Unary(amd_isa::UnaryOp),
    Fma,
    Pair,
    High,
    Double(Alu),
    Directed(Alu, u8),
    Compare(Cmp, bool),
    InlineCompare(Cmp, bool, S),
    Select,
    SharedWord(bool, u8),
    SharedAdd,
    SharedAtomic(amd_isa::LdsAtomic),
    Fence,
    Atomic(u8, amd_isa::GlobalAtomicOp),
    SharedSync,
    ConditionalSync,
    ConditionalWarp,
    ScopedSync(u64, bool),
    SegmentSync(u64),
    LoadPair(u8),
    Load(u8, u8),
    Store(u8, u8),
    // High word of a checked global u64 store. The reusable compiler
    // normalizes its address before optimization and physical allocation.
    StoreHigh,
    Guard(bool),
    GuardLt(bool),
    Ballot,
    Permute,
    Exchange,
}
// Value numbering stays within a sweep. Latch copies mutate the
// destination registers, so expressions cannot cross that boundary.
fn number_expressions(steps: &mut [Step], distance: usize) {
    let mut aliases = (0..steps.len()).collect::<Vec<_>>();
    let mut common = HashMap::new();
    // The branch-span recovery pass has its own distance budget. In
    // straight-line code, sharing overlapping lifetimes adds no pressure.
    // Avoid bridging long dead intervals near the spill threshold.
    let pressure_aware = opt::level() >= 19 && matches!(distance, 48 | 96);
    let mut ends = Vec::new();
    let mut pressure = Vec::new();
    if pressure_aware {
        ends = aliases.clone();
        pressure.resize(steps.len() + 1, 0i32);
        for (i, s) in steps.iter().enumerate() {
            for &r in &s.inputs {
                ends[r] = i;
            }
        }
        let mut active = 0;
        for (i, &end) in ends.iter().enumerate() {
            active += pressure[i];
            if end > i {
                active += 1;
                pressure[end + 1] -= 1;
            }
            pressure[i] = active;
        }
    }
    for (i, s) in steps.iter_mut().enumerate() {
        for r in &mut s.inputs {
            *r = aliases[*r];
        }
        if matches!(
            s.kind,
            Kind::Repeat(..)
                | Kind::Latch
                | Kind::Guard(..)
                | Kind::GuardLt(..)
                | Kind::SkipIf
                | Kind::EndSkip
        ) {
            common.clear();
        }
        if matches!(
            s.kind,
            Kind::Literal(..)
                | Kind::Scalar(..)
                | Kind::Binary(..)
                | Kind::ScalarBinary(..)
                | Kind::Unary(..)
                | Kind::Compare(..)
                | Kind::InlineCompare(..)
                | Kind::Select
                | Kind::Fma
                | Kind::Pair
                | Kind::High
                | Kind::Double(..)
        ) {
            let mut args = [0usize; 3];
            args[..s.inputs.len()].copy_from_slice(&s.inputs);
            let representative = common.entry((s.kind, args)).or_insert(i);
            // Bound live range growth when compiling deeply unrolled bodies.
            let reuse = if pressure_aware {
                let gap = i.saturating_sub(ends[*representative]);
                gap == 0 || (i - *representative <= distance && (gap <= 8 || pressure[i] < 224))
            } else {
                i - *representative <= distance
            };
            if !reuse {
                *representative = i;
            } else if pressure_aware {
                ends[*representative] = ends[*representative].max(ends[i]);
            }
            aliases[i] = *representative;
        }
    }
}

#[derive(Clone)]
struct Step {
    kind: Kind,
    inputs: Vec<Reg>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OperandPolicy {
    Default,
    Bounds,
    Words,
    Clock,
}

struct Builder {
    operands: OperandPolicy,
    spans: Option<Vec<specialize::runtime::Span>>,
    compact_tile: Option<Vec<I>>,
    panel: Option<specialize::runtime::panel::Plan>,
    log_stride: Option<Reg>,
    required_shared: usize,
    grid_ids: Option<[Reg; 3]>,
    ticks: Option<u32>,
    ready_poll: bool,
    scatters: HashSet<u8>,
    idempotent: HashSet<u8>,
    tile_code: Vec<I>,
    tile_groups: Option<u32>,
    audit_lds: bool,
    needs_private_lds: bool,
    fault_bytes: usize,
    block: [u32; 3],
    parallel: bool,
    steps: Vec<Step>,
    exclusive: bool,
    checks: Vec<specialize::Check>,
    written: HashSet<u8>,
    local_index: bool,
    double_index: bool,
    collective: bool,
    narrowed: bool,
    zero_lds: usize,
    shared: Option<Reg>,
    published: bool,
    values: HashMap<ValueId, (Value, Type)>,
}

fn sg(offset: u64) -> u8 {
    4 + (offset / 4) as u8
}
fn word(t: Type) -> bool {
    matches!(
        t,
        Type::I32 | Type::Scalar(kir::ir::Scalar::F32) | Type::PRED
    )
}
fn bad(e: impl ToString) -> String {
    e.to_string()
}
impl Builder {
    fn new(block: [u32; 3], parallel: bool) -> Self {
        Self {
            operands: OperandPolicy::Default,
            spans: None,
            compact_tile: None,
            tile_code: Vec::new(),
            panel: None,
            tile_groups: None,
            log_stride: None,
            required_shared: 0,
            grid_ids: None,
            ticks: None,
            ready_poll: false,
            scatters: HashSet::new(),
            idempotent: HashSet::new(),
            audit_lds: false,
            needs_private_lds: false,
            block,
            parallel,
            steps: vec![],
            fault_bytes: 0,
            exclusive: false,
            checks: vec![],
            written: HashSet::new(),
            local_index: false,
            double_index: false,
            collective: false,
            narrowed: false,
            zero_lds: 0,
            shared: None,
            published: false,
            values: HashMap::new(),
        }
    }

    fn push(&mut self, kind: Kind, inputs: &[Reg]) -> Reg {
        let reg = self.steps.len();
        self.steps.push(Step {
            kind,
            inputs: inputs.to_vec(),
        });
        reg
    }
    fn reg(&mut self, v: Value) -> Result<Reg> {
        match v {
            Word(r, _) => Ok(r),
            Constant(n) if n <= u32::MAX as u64 => Ok(self.push(Kind::Literal(n as u32), &[])),
            _ => Err("expected a 32-bit scalar".into()),
        }
    }
    fn binary(&mut self, op: Alu, x: Value, y: Value) -> Result<Reg> {
        let a = self.reg(x)?;
        let b = self.reg(y)?;
        Ok(self.push(Kind::Binary(op, false), &[a, b]))
    }
    fn special(&mut self, s: Special) -> Result<Value> {
        use Special as T;
        let [x, y, _] = self.block;
        let thread = Word(self.push(Kind::Thread, &[]), Index::Tid);
        Ok(match s {
            T::TidX if y == 1 => thread,
            T::TidX => Word(
                self.binary(Alu::And, thread, Constant((x - 1).into()))?,
                Index::X,
            ),
            T::TidY if y != 1 => Word(
                self.binary(Alu::Shr, thread, Constant(x.trailing_zeros().into()))?,
                Index::Y,
            ),
            T::TidY | T::TidZ | T::CtaidY | T::CtaidZ => Constant(0),
            T::NtidX => Constant(x.into()),
            T::NtidY => Constant(y.into()),
            T::NtidZ | T::NctaidY | T::NctaidZ => Constant(1),
            T::CtaidX => Word(self.push(Kind::Scalar(2), &[]), Index::Cta),
            T::LaneId if self.parallel => {
                Word(self.binary(Alu::And, thread, Constant(31))?, Index::Other)
            }
            T::WarpId if self.parallel => {
                Word(self.binary(Alu::Shr, thread, Constant(5))?, Index::Other)
            }
            T::WarpSize if self.parallel => Constant(32),
            T::NWarpId if self.parallel => Constant((x * y).div_ceil(32).into()),
            _ => return Err(format!("unsupported special {s:?}")),
        })
    }

    fn double_words(&mut self, v: Value) -> Result<[Reg; 2]> {
        match v {
            Double(lo) => Ok([lo, self.push(Kind::High, &[lo])]),
            Constant(n) => Ok([
                self.push(Kind::Literal(n as u32), &[]),
                self.push(Kind::Literal((n >> 32) as u32), &[]),
            ]),
            _ => Err("expected FP64 pair".into()),
        }
    }

    fn select_value(&mut self, pred: Reg, x: Value, y: Value, t: Type) -> Result<Value> {
        if t == F64 {
            let [xl, xh] = self.double_words(x)?;
            let [yl, yh] = self.double_words(y)?;
            let lo = self.push(Kind::Select, &[pred, xl, yl]);
            let hi = self.push(Kind::Select, &[pred, xh, yh]);
            Ok(Double(self.push(Kind::Pair, &[lo, hi])))
        } else if word(t) {
            let regs = [pred, self.reg(x)?, self.reg(y)?];
            Ok(Word(self.push(Kind::Select, &regs), Index::Other))
        } else {
            Err("pointer or wide phi".into())
        }
    }

    fn arithmetic(&mut self, op: Alu, signed: bool, t: Type, args: &[Value]) -> Result<Value> {
        use Alu as A;
        use Index as J;
        if t == F64 && matches!(op, A::Add | A::Mul | A::Fma) {
            let mut regs = Vec::new();
            for &v in args {
                regs.push(if let Double(r) = v {
                    r
                } else {
                    let pair = self.double_words(v)?;
                    self.push(Kind::Pair, &pair)
                });
            }
            return Ok(Double(self.push(Kind::Double(op), &regs)));
        }
        if t == Type::I64 {
            return match (op, args) {
                (
                    A::Add,
                    [Base(s), Word(r, J::Bytes | J::LocalBytes)]
                    | [Word(r, J::Bytes | J::LocalBytes), Base(s)],
                ) => Ok(Address(*s, *r)),
                (
                    A::Add,
                    [Base(s), Word(r, J::DoubleBytes)] | [Word(r, J::DoubleBytes), Base(s)],
                ) => Ok(DoubleAddress(*s, *r)),
                (A::Mul, [v, Constant(8)] | [Constant(8), v]) | (A::Shl, [v, Constant(3)]) => {
                    let Word(_, idx @ (J::Global | J::Tid)) = *v else {
                        return Err("nonlinear FP64 index".into());
                    };
                    self.local_index |= idx == J::Tid;
                    self.double_index = true;
                    Ok(Word(self.binary(A::Shl, *v, Constant(3))?, J::DoubleBytes))
                }
                (A::Mul, [v, Constant(4)] | [Constant(4), v]) | (A::Shl, [v, Constant(2)]) => {
                    let Word(_, idx @ (J::Global | J::Tid | J::Reverse)) = *v else {
                        return Err("nonlinear memory index".into());
                    };
                    if idx != J::Global {
                        self.local_index = true;
                    }
                    let r = self.binary(A::Shl, *v, Constant(2))?;
                    Ok(Word(
                        r,
                        if idx == J::Reverse {
                            J::ReverseBytes
                        } else if idx == J::Tid {
                            J::LocalBytes
                        } else {
                            J::Bytes
                        },
                    ))
                }
                _ => Err(format!("unsupported 64-bit {op:?}")),
            };
        }
        // Fold constant induction variables so statically bounded loops can
        // take a single known successor at each unrolled iteration.
        if let (Type::I32, [Constant(a), Constant(b)]) = (t, args) {
            let (a, b) = (*a as u32, *b as u32);
            let folded = match op {
                A::Add => Some(a.wrapping_add(b)),
                A::Sub => Some(a.wrapping_sub(b)),
                A::Mul => Some(a.wrapping_mul(b)),
                A::Xor => Some(a ^ b),
                A::And => Some(a & b),
                A::Or => Some(a | b),
                _ => None,
            };
            if let Some(n) = folded {
                return Ok(Constant(n.into()));
            }
        }
        let fp = t == Type::Scalar(kir::ir::Scalar::F32);
        if !word(t) || (fp && !matches!(op, A::Add | A::Mul | A::Fma | A::Neg)) {
            return Err(format!("unsupported {t:?} {op:?}"));
        }
        if op == A::Neg {
            let r = if fp {
                self.binary(A::Xor, args[0], Constant(1 << 31))?
            } else {
                self.binary(A::Sub, Constant(0), args[0])?
            };
            return Ok(Word(r, J::Other));
        }
        if !fp && matches!(op, A::Min | A::Max) {
            let (a, b) = (self.reg(args[0])?, self.reg(args[1])?);
            let cmp = if op == A::Min { Cmp::Lt } else { Cmp::Gt };
            let p = self.push(Kind::Compare(cmp, signed), &[a, b]);
            return Ok(Word(self.push(Kind::Select, &[p, a, b]), J::Other));
        }
        if signed
            && op == A::Shr
            && let [v, Constant(n @ 1..=31)] = args
        {
            let x = self.reg(*v)?;
            let z = self.reg(Constant(0))?;
            let negative = self.push(Kind::Compare(Cmp::Lt, true), &[x, z]);
            let high = self.reg(Constant(u64::from(u32::MAX << (32 - *n))))?;
            let ext = self.push(Kind::Select, &[negative, high, z]);
            let lo = self.binary(A::Shr, *v, Constant(*n))?;
            return Ok(Word(
                self.push(Kind::Binary(A::Or, false), &[lo, ext]),
                J::Other,
            ));
        }
        if op == A::Not {
            return Ok(Word(
                self.binary(
                    A::Xor,
                    args[0],
                    Constant(if t == Type::PRED { 1 } else { 0xffffffff }),
                )?,
                J::Other,
            ));
        }
        if !matches!(
            op,
            A::Mul | A::Add | A::Sub | A::And | A::Or | A::Xor | A::Shl | A::Shr | A::Mad | A::Fma
        ) || (matches!(op, A::Shr | A::Shl) && (!matches!(args.get(1), Some(Constant(0..=31)))))
        {
            return Err(format!("unsupported 32-bit {op:?}"));
        }
        let x = u64::from(self.block[0]);
        let idx = match (op, args) {
            (
                A::Mad,
                [Word(_, J::Cta), Constant(n), Word(_, J::Tid)]
                | [Constant(n), Word(_, J::Cta), Word(_, J::Tid)],
            ) if *n == x && self.block[1] == 1 => J::Global,
            (
                A::Mad,
                [Word(_, J::Y), Constant(n), Word(_, J::X)]
                | [Constant(n), Word(_, J::Y), Word(_, J::X)],
            ) if *n == x => J::Tid,
            (A::Mul, [Word(_, J::Cta), Constant(n)] | [Constant(n), Word(_, J::Cta)])
                if *n == x && self.block[1] == 1 =>
            {
                J::Start
            }
            (
                A::Add,
                [Word(_, J::Start), Word(_, J::Tid)] | [Word(_, J::Tid), Word(_, J::Start)],
            ) => J::Global,
            (A::Sub, [Constant(n), Word(_, J::Tid)]) if *n == x - 1 && self.block[1] == 1 => {
                J::Reverse
            }
            _ => J::Other,
        };
        let regs = args
            .iter()
            .map(|&v| self.reg(v))
            .collect::<Result<Vec<_>>>()?;
        let r = match op {
            A::Fma if fp => self.push(Kind::Fma, &regs),
            A::Mad if !fp => {
                let m = self.push(Kind::Binary(A::Mul, false), &regs[..2]);
                self.push(Kind::Binary(A::Add, false), &[m, regs[2]])
            }
            A::Fma | A::Mad => return Err("unsupported multiply-add mode".into()),
            _ => self.push(Kind::Binary(op, fp), &regs),
        };
        Ok(Word(r, if fp { J::Other } else { idx }))
    }

    fn collective(&mut self) -> Result<()> {
        if !self.parallel || self.narrowed || !(self.block[0] * self.block[1]).is_multiple_of(32) {
            return Err("collective requires converged logical warps".into());
        }
        self.collective = true;
        Ok(())
    }
    fn lower(&mut self, k: &Kernel, i: &kir::ir::Inst) -> Result<()> {
        let inputs = i
            .args
            .iter()
            .map(|v| {
                self.values
                    .get(v)
                    .copied()
                    .ok_or("undefined SSA input".into())
            })
            .collect::<Result<Vec<_>>>()?;
        let a = inputs.iter().map(|v| v.0).collect::<Vec<_>>();
        let source = inputs.first().map(|v| v.1);
        let ty = i.results.first().map(|d| d.ty);
        let plain = Memory::default();
        let shared = Memory {
            scope: Scope::Cta,
            ..plain
        };
        let val = match (&i.op, a.as_slice(), ty) {
            (
                Op::Const(n),
                [],
                Some(Type::I64 | Type::I32 | F64 | Type::Scalar(kir::ir::Scalar::F32) | Type::PRED),
            ) => Constant(*n),
            (Op::Address, [Constant(n)], Some(Type::Ptr(Space::Param))) => Param(*n),
            (Op::Load(m), [Param(n)], Some(t))
                if *m == plain && k.params.iter().any(|p| p.offset == *n && p.ty == t) =>
            {
                if t == Type::I64 {
                    Base(sg(*n))
                } else {
                    Word(self.push(Kind::Scalar(sg(*n)), &[]), Index::Other)
                }
            }
            (Op::Special(s), [], _) => self.special(*s)?,
            (
                Op::Address | Op::SpaceCast,
                [v @ (Base(_) | Address(..) | DoubleAddress(..))],
                Some(Type::Ptr(Space::Global | Space::Generic)),
            )
            | (Op::AddrBits, [v @ (Base(_) | Address(..) | DoubleAddress(..))], Some(Type::I64)) => {
                *v
            }
            (Op::Bitcast, [v], Some(t)) if word(t) && source.is_some_and(word) => *v,
            (
                Op::Convert {
                    integral: false,
                    float,
                    ..
                },
                [
                    v @ (Word(_, Index::Global | Index::Tid | Index::Reverse)
                    | Constant(0..=0x7fffffff)),
                ],
                Some(Type::I64),
            ) if *float == Float::default() && source == Some(Type::I32) => *v,
            (
                Op::Alu {
                    kind,
                    float,
                    signed,
                    ..
                },
                args,
                Some(t),
            ) if *float == Float::default() => self.arithmetic(*kind, *signed, t, args)?,
            (
                Op::Load(m),
                [Address(s, r)],
                Some(Type::I32 | Type::Scalar(kir::ir::Scalar::F32)),
            ) if *m == plain => Word(self.push(Kind::Load(*s, 4), &[*r]), Index::Other),
            (Op::Load(m), [DoubleAddress(s, r)], Some(F64)) if *m == plain => {
                let high = self.binary(Alu::Add, Word(*r, Index::Other), Constant(4))?;
                let lo = self.push(Kind::Load(*s, 4), &[*r]);
                let hi = self.push(Kind::Load(*s, 4), &[high]);
                Double(self.push(Kind::Pair, &[lo, hi]))
            }
            (Op::Store(m), [DoubleAddress(s, r), v], None) if *m == plain && inputs[1].1 == F64 => {
                let high = self.binary(Alu::Add, Word(*r, Index::Other), Constant(4))?;
                let [lo, hi] = self.double_words(*v)?;
                self.written.insert(*s);
                self.push(Kind::Store(*s, 4), &[*r, lo]);
                self.push(Kind::Store(*s, 4), &[high, hi]);
                return Ok(());
            }
            (Op::Store(m), [Address(s, r), v], None)
                if *m == plain
                    && matches!(inputs[1].1, Type::I32 | Type::Scalar(kir::ir::Scalar::F32)) =>
            {
                let data = self.reg(*v)?;
                self.written.insert(*s);
                self.push(Kind::Store(*s, 4), &[*r, data]);
                return Ok(());
            }
            (
                Op::Cmp {
                    kind,
                    signed,
                    ftz: false,
                },
                [x, y],
                Some(Type::PRED),
            ) if source == Some(Type::I32) => {
                if let (Constant(a), Constant(b)) = (*x, *y) {
                    let value = kind
                        .eval_i32(*signed, a as u32, b as u32)
                        .ok_or("invalid integer predicate")?;
                    self.values
                        .insert(i.results[0].id, (Constant(value.into()), Type::PRED));
                    return Ok(());
                }
                let (l, r) = (self.reg(*x)?, self.reg(*y)?);
                Word(
                    self.push(Kind::Compare(*kind, *signed), &[l, r]),
                    Index::Other,
                )
            }
            (Op::Select, [p, x, y], Some(t)) if word(t) || t == F64 => {
                let pred = self.reg(*p)?;
                self.select_value(pred, *x, *y, t)?
            }
            (Op::ActiveMask, [], _) => {
                self.collective()?;
                Constant(0xffffffff)
            }
            (Op::Redux { kind, signed }, [v, Constant(0xffffffff)], Some(Type::I32)) => {
                self.collective()?;
                let tid = Word(self.push(Kind::Thread, &[]), Index::Tid);
                let lane = Word(self.binary(Alu::And, tid, Constant(63))?, Index::Other);
                let mut sum = self.reg(*v)?;
                for bit in [1, 2, 4, 8, 16] {
                    let neighbor = self.binary(Alu::Xor, lane, Constant(bit))?;
                    let other = self.push(Kind::Permute, &[neighbor, sum]);
                    sum = match kind {
                        Alu::Min | Alu::Max => {
                            let cmp = if *kind == Alu::Min { Cmp::Lt } else { Cmp::Gt };
                            let pred = self.push(Kind::Compare(cmp, *signed), &[sum, other]);
                            self.push(Kind::Select, &[pred, sum, other])
                        }
                        Alu::Add | Alu::And | Alu::Or | Alu::Xor => {
                            self.push(Kind::Binary(*kind, false), &[sum, other])
                        }
                        _ => return Err("unsupported integer redux".into()),
                    };
                }
                Word(sum, Index::Other)
            }
            (Op::Vote(mode), [p, Constant(0xffffffff)], _) => {
                self.collective()?;
                let r = self.reg(*p)?;
                let ballot = self.push(Kind::Ballot, &[r]);
                let zero = self.reg(Constant(0))?;
                let ones = self.reg(Constant(0xffffffff))?;
                let v = match mode {
                    Vote::Ballot => ballot,
                    Vote::Any => self.push(Kind::Compare(Cmp::Ne, false), &[ballot, zero]),
                    Vote::All => self.push(Kind::Compare(Cmp::Eq, false), &[ballot, ones]),
                    Vote::Uni => {
                        let a = self.push(Kind::Compare(Cmp::Eq, false), &[ballot, zero]);
                        let b = self.push(Kind::Compare(Cmp::Eq, false), &[ballot, ones]);
                        self.push(Kind::Binary(Alu::Or, false), &[a, b])
                    }
                };
                Word(v, Index::Other)
            }
            (Op::Shuffle(mode), [v, n, Constant(control), Constant(0xffffffff)], _)
                if word(inputs[0].1) =>
            {
                self.collective()?;
                // Mirror PTX's clamp and segment fields in logical lane space.
                // Reattach bit 5 only after resolving an invalid source to self.
                let raw = Word(self.push(Kind::Thread, &[]), Index::Tid);
                let lane = self.binary(Alu::And, raw, Constant(31))?;
                let half = self.binary(Alu::And, raw, Constant(32))?;
                let offset = self.binary(Alu::And, *n, Constant(31))?;
                let seg = (control >> 8) & 31;
                let local = |v| Word(v, Index::Other);
                let base = self.binary(Alu::And, local(lane), Constant(seg))?;
                let limit = self.binary(Alu::Or, local(base), Constant(control & 31 & !seg))?;
                let candidate = match mode {
                    Shuffle::Idx => {
                        let bits = self.binary(Alu::And, local(offset), Constant(31 & !seg))?;
                        self.binary(Alu::Or, local(base), local(bits))?
                    }
                    Shuffle::Up => self.binary(Alu::Sub, local(lane), local(offset))?,
                    Shuffle::Down | Shuffle::DownZero => {
                        self.binary(Alu::Add, local(lane), local(offset))?
                    }
                    Shuffle::Bfly => self.binary(Alu::Xor, local(lane), local(offset))?,
                };
                let cmp = if *mode == Shuffle::Up {
                    Cmp::Ge
                } else {
                    Cmp::Le
                };
                let valid = self.push(Kind::Compare(cmp, true), &[candidate, limit]);
                let chosen = self.push(Kind::Select, &[valid, candidate, lane]);
                let idx = self.binary(Alu::Or, local(half), local(chosen))?;
                let data = self.reg(*v)?;
                if let Some(pred) = i.results.get(1) {
                    self.values.insert(pred.id, (local(valid), pred.ty));
                }
                local(self.push(Kind::Permute, &[idx, data]))
            }
            (
                Op::Address,
                [Word(r, Index::LocalBytes | Index::ReverseBytes)],
                Some(Type::Ptr(Space::Shared)),
            ) if self.parallel
                && k.layout.shared >= 4 * self.block[0] as usize
                && self.block[1] == 1
                && (self.block[0] <= 64
                    || (self.block[0] <= 512 && self.block[0].is_multiple_of(64))) =>
            {
                Shared(*r)
            }
            (Op::Store(m), [Shared(r), v], None)
                if *m == shared
                    && self.shared.is_none()
                    && matches!(inputs[1].1, Type::I32 | Type::Scalar(kir::ir::Scalar::F32)) =>
            {
                if self.narrowed {
                    return Err("divergent shared write".into());
                }
                self.collective = true;
                let addr = self.steps[*r].inputs[0];
                if !matches!(self.steps[addr].kind, Kind::Thread) {
                    return Err("shared store must index tid".into());
                }
                self.shared = Some(self.reg(*v)?);
                return Ok(());
            }
            (
                Op::Barrier {
                    kind: Barrier::Sync,
                    counted: false,
                    aligned: true,
                },
                [Constant(0)],
                None,
            ) if self.shared.is_some() => {
                if self.narrowed {
                    return Err("divergent barrier".into());
                }
                self.published = true;
                return Ok(());
            }
            (Op::Load(m), [Shared(r)], Some(Type::I32 | Type::Scalar(kir::ir::Scalar::F32)))
                if *m == shared && self.published =>
            {
                if self.narrowed {
                    return Err("divergent shared read".into());
                }
                let src = self.shared.ok_or("uninitialized shared load")?;
                let idx = self.steps[*r].inputs[0];
                let kind = if self.block[0] > 64 {
                    Kind::Exchange
                } else {
                    Kind::Permute
                };
                Word(self.push(kind, &[idx, src]), Index::Other)
            }
            _ => return Err(format!("unsupported {:?} -> {ty:?}", i.op)),
        };
        let dst = i.results.first().ok_or("missing result")?;
        self.values.insert(dst.id, (val, dst.ty));
        Ok(())
    }

    fn arguments(&self, edge: &kir::ir::Edge) -> Result<Vec<(Value, Type)>> {
        edge.args
            .iter()
            .map(|id| {
                self.values
                    .get(id)
                    .copied()
                    .ok_or("undefined block argument".into())
            })
            .collect()
    }
    fn enter(&mut self, k: &Kernel, edge: &kir::ir::Edge) -> Result<usize> {
        let pc = edge.target.0;
        for (p, v) in k.blocks[pc].args.iter().zip(self.arguments(edge)?) {
            self.values.insert(p.id, v);
        }
        Ok(pc)
    }

    // Arithmetic is safe to speculate. Scope EXEC around each memory access
    // and merge the live lanes of each result at the join.
    fn arm(
        &mut self,
        k: &Kernel,
        e: &kir::ir::Edge,
        join: usize,
        mask: Reg,
    ) -> Result<Vec<(Value, Type)>> {
        if e.target.0 == join {
            return self.arguments(e);
        }
        let pc = self.enter(k, e)?;
        let b = &k.blocks[pc];
        for i in &b.insts {
            if !matches!(
                i.op,
                Op::Const(_)
                    | Op::Alu { .. }
                    | Op::Cmp { .. }
                    | Op::Select
                    | Op::Convert { .. }
                    | Op::Bitcast
                    | Op::Special(_)
                    | Op::Load(_)
                    | Op::Store(_)
                    | Op::AddrBits
                    | Op::SpaceCast
                    | Op::Address
            ) || i.results.iter().any(|d| d.ty == Type::Ptr(Space::Shared))
                || i.args
                    .iter()
                    .any(|id| matches!(self.values.get(id), Some((Shared(_), _))))
            {
                return Err("effectful branch arm".into());
            }
            let begin = self.steps.len();
            self.lower(k, i)?;
            for step in &mut self.steps[begin..] {
                if matches!(step.kind, Kind::Load(_, _) | Kind::Store(_, _)) {
                    step.inputs.push(mask);
                }
            }
        }
        let Terminator::Branch(next) = &b.term else {
            return Err("nested branch arm".into());
        };
        self.arguments(next)
    }
    fn diamond(
        &mut self,
        k: &Kernel,
        p: Value,
        yes: &kir::ir::Edge,
        no: &kir::ir::Edge,
    ) -> Result<usize> {
        let next = |e: &kir::ir::Edge| match &k.blocks[e.target.0].term {
            Terminator::Branch(out) => Some(out.target.0),
            _ => None,
        };
        let join = match (next(yes), next(no)) {
            _ if yes.target == no.target => yes.target.0,
            (Some(j), _) if j == no.target.0 => j,
            (_, Some(j)) if j == yes.target.0 => j,
            (Some(a), Some(b)) if a == b => a,
            _ => return Err("divergent join".into()),
        };
        let pred = self.reg(p)?;
        let complement = self.binary(Alu::Xor, p, Constant(1))?;
        let left = self.arm(k, yes, join, pred)?;
        let right = self.arm(k, no, join, complement)?;
        for (arg, ((x, _), (y, _))) in k.blocks[join].args.iter().zip(left.into_iter().zip(right)) {
            let v = if x == y {
                x
            } else {
                self.select_value(pred, x, y, arg.ty)?
            };
            self.values.insert(arg.id, (v, arg.ty));
        }
        Ok(join)
    }

    fn trace(&mut self, k: &Kernel) -> Result<()> {
        let mut visits = vec![0u32; k.blocks.len()];
        let mut pc = 0;
        let mut budget = 16384usize;
        loop {
            let b = &k.blocks[pc];
            visits[pc] += 1;
            if visits[pc] > 65 || b.insts.len() >= budget {
                return Err("static unroll limit".into());
            }
            budget -= 1 + b.insts.len();
            for i in &b.insts {
                self.lower(k, i)?;
            }
            let edge = match &b.term {
                Terminator::Return => break,
                Terminator::Branch(e) => e,
                Terminator::Cond { pred, yes, no } => {
                    let p = self.values.get(pred).ok_or("undefined branch")?.0;
                    if let Constant(n) = p {
                        if n == 0 { no } else { yes }
                    } else {
                        let exit = |n: usize| {
                            k.blocks[n].insts.is_empty() && k.blocks[n].term == Terminator::Return
                        };
                        let flip = exit(yes.target.0);
                        if !flip && !exit(no.target.0) {
                            pc = self.diamond(k, p, yes, no)?;
                            continue;
                        }
                        let r = self.reg(p)?;
                        match self.steps[r].kind {
                            Kind::Compare(cmp, signed)
                                if matches!(
                                    (cmp, flip),
                                    (Cmp::Ge, true)
                                        | (Cmp::Lt, false)
                                        | (Cmp::Le, true)
                                        | (Cmp::Gt, false)
                                ) =>
                            {
                                let input = &self.steps[r].inputs;
                                let mut args = [input[0], input[1]];
                                if matches!(cmp, Cmp::Le | Cmp::Gt) {
                                    args.swap(0, 1)
                                }
                                self.push(Kind::GuardLt(signed), &args);
                            }
                            _ => {
                                self.push(Kind::Guard(flip), &[r]);
                            }
                        }
                        self.narrowed = true;
                        if flip { no } else { yes }
                    }
                }
                _ => return Err("unreachable block".into()),
            };
            pc = self.enter(k, edge)?;
        }
        Ok(())
    }
}

fn lgkm() -> I {
    I::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0))
}
fn scalar(dst: V, s: S) -> I {
    I::VMovB32 {
        dst,
        src: X::Scalar(s),
    }
}
fn select(dst: V, yes: V, no: X) -> I {
    I::VCndMaskB32 {
        dst,
        false_src: no,
        true_src: yes,
    }
}
fn guard(code: &mut Vec<I>, lhs: X, rhs: V, signed: bool) {
    code.extend([
        I::VCmpLt {
            lhs,
            rhs,
            signed,
            mask: true,
        },
        I::SNop { count: 4 },
    ]);
}

// v0 is the work-item ID. v1..v3 hold transient operands. Linear scan
// releases each virtual register immediately after its last consumer.
struct RuntimeEmit<'a> {
    global_spills: bool,
    group_stores: bool,
    branches: Option<&'a mut Vec<(usize, usize)>>,
    pressure_limit: Option<usize>,
    pack: bool,
    prefetch: &'a [I],
    direct_tid: bool,
}

fn emit(
    target: AmdTarget,
    steps: &[Step],
    abi: &AbiLayout,
    threads: u32,
    zero_lds: usize,
    scoped_sync: &mut HashMap<usize, SyncScope>,
    mut runtime: Option<RuntimeEmit<'_>>,
) -> Result<(Vec<I>, crate::artifact::Allocation)> {
    let mut allocation = crate::artifact::Allocation::default();
    let mut last = (0..steps.len()).collect::<Vec<_>>();
    // Follow loop-carried edges as well as ordinary SSA uses. Preserve
    // memory accesses (including faulting loads), collectives and EXEC updates.
    let mut live = vec![false; steps.len()];
    let mut work = Vec::new();
    let mut updates = HashMap::new();
    for (i, s) in steps.iter().enumerate() {
        if matches!(s.kind, Kind::Latch) {
            live[i] = true;
            for &[to, from] in s.inputs.as_chunks::<2>().0 {
                updates.insert(to, (i, from));
            }
        } else if matches!(
            s.kind,
            Kind::PanelScale(_)
                | Kind::SkipIf
                | Kind::EndSkip
                | Kind::Repeat(_)
                | Kind::Latch
                | Kind::LoadPair(_)
                | Kind::Load(_, _)
                | Kind::SharedWord(..)
                | Kind::SharedAdd
                | Kind::SharedAtomic(_)
                | Kind::Atomic(..)
                | Kind::Fence
                | Kind::SharedSync
                | Kind::ConditionalSync
                | Kind::ConditionalWarp
                | Kind::ScopedSync(..)
                | Kind::SegmentSync(_)
                | Kind::Store(_, _)
                | Kind::StoreHigh
                | Kind::Guard(_)
                | Kind::GuardLt(_)
                | Kind::Exchange
                | Kind::Permute
                | Kind::Ballot
        ) {
            work.push(i);
        }
    }
    while let Some(i) = work.pop() {
        if live[i] {
            continue;
        }
        live[i] = true;
        if let Some(&(end, from)) = updates.get(&i) {
            last[i] = last[i].max(end);
            last[from] = last[from].max(end);
            work.push(from);
        }
        for &r in &steps[i].inputs {
            last[r] = last[r].max(i);
            work.push(r);
        }
    }
    // A value read inside a loop but defined outside it must survive
    // the backedge, even when the last textual read is near the header.
    let mut spans = Vec::new();
    let mut releases = HashMap::<usize, Vec<usize>>::new();
    for (end, step) in steps.iter().enumerate() {
        match step.kind {
            Kind::Repeat(_) => spans.push(end),
            Kind::Latch => {
                let begin = spans.pop().ok_or("missing repeat")?;
                for r in 0..begin {
                    if live[r] && last[r] > begin && last[r] < end {
                        last[r] = end;
                        releases.entry(end).or_default().push(r);
                    }
                }
            }
            _ => {}
        }
    }
    let mut loops = Vec::<(usize, Sgpr)>::new();
    let mut skipped = None;
    let mut relay_words = 0usize;
    let mut anchor = 0usize;
    let mut code = Vec::new();
    let mut tail = 0;
    if opt::level() >= 23 && runtime.is_some() {
        // Read only complete 16-byte groups. Keep ABI register numbering
        // and any trailing pair, including the reusable spill pointer.
        while tail + 16 <= abi.kernarg_size {
            code.push(I::SLoad128 {
                dst: amd_isa::SgprQuad(sg(tail.into())),
                base: SgprPair(0),
                offset: tail as i32,
            });
            tail += 16;
        }
    }
    for off in (tail..abi.kernarg_size).step_by(8) {
        code.push(I::SLoad64 {
            dst: SgprPair(sg(off.into())),
            base: SgprPair(0),
            offset: off as i32,
        });
    }
    code.push(lgkm());
    // KIR initializes CTA storage to zero. Use every physical thread to
    // fill it before narrowing EXEC, including padding lanes in short blocks.
    if zero_lds > 0 {
        let stride = threads.next_multiple_of(64) as usize * 4;
        if zero_lds.next_multiple_of(stride) > 65536 {
            return Err("LDS initialization exceeds allocation".into());
        }
        code.extend([shift(1, 0, 2), mov(2, 0)]);
        for off in (0..zero_lds).step_by(stride) {
            code.push(I::DsSingle {
                bytes: 4,
                write: true,
                addr: V(1),
                data: V(2),
                offset: off as u16,
            });
            if opt::level() < 6 || (off / stride + 1).is_multiple_of(8) || off + stride >= zero_lds
            {
                code.push(lgkm());
            }
        }
        code.push(I::SBarrier);
    }
    if let Some(RuntimeEmit { prefetch, .. }) = &runtime
        && !prefetch.is_empty()
    {
        code.extend_from_slice(prefetch);
        code.push(lgkm());
    }
    // Every wave must reach S_BARRIER with full EXEC. For partial
    // multi-wave blocks, narrow only around the actual memory transfers.
    let padded_sync = !threads.is_multiple_of(64)
        && steps.iter().any(|s| {
            matches!(
                s.kind,
                Kind::SharedSync
                    | Kind::ConditionalSync
                    | Kind::ConditionalWarp
                    | Kind::ScopedSync(..)
                    | Kind::SegmentSync(_)
            )
        });
    if padded_sync
        && steps
            .iter()
            .any(|s| matches!(s.kind, Kind::Exchange | Kind::Guard(_) | Kind::GuardLt(_)))
    {
        return Err("unsupported padded block operation".into());
    }
    if !threads.is_multiple_of(64) && !padded_sync {
        code.push(mov(1, threads));
        guard(&mut code, X::Vgpr(V(0)), V(1), false);
    }
    // Reserve v0..v3 and allocate pairs only to actual two-word values.
    // Even/odd bitmaps let scalar results fill unused halves of a pair.
    let wide = |s: &Step| {
        matches!(s.kind,Kind::Atomic(_,op) if op.wide())
            || matches!(
                s.kind,
                Kind::Pair | Kind::Double(_) | Kind::Directed(..) | Kind::LoadPair(_)
            )
            || matches!(s.kind, Kind::Unary(op) if op.wide_dst())
    };
    // Linear scan with interval splitting at definitions. Reserve v4..v6
    // for scalar reloads, v7 for results and v8 for the per-lane LDS index.
    // Immutable one-instruction values can be recreated in the reserved
    // reload registers. Never rematerialize a loop-carried initializer.
    let recipe = |r: usize| -> Option<X> {
        if opt::level() < 18 || updates.contains_key(&r) {
            return None;
        }
        match steps[r].kind {
            Kind::Thread => Some(X::Vgpr(V(0))),
            Kind::Literal(n) => Some(X::from_u32(n)),
            Kind::Scalar(n) => Some(X::Scalar(S::Sgpr(Sgpr(n)))),
            _ => None,
        }
    };
    // v0 is the immutable work-item ID supplied by the dispatch ABI.
    // Keep it out of both the pressure model and the free lists. A latch
    // destination is mutable even when initialized from the work-item ID.
    let pack = runtime.as_ref().is_some_and(|r| r.pack);
    let limit = runtime.as_ref().and_then(|r| r.pressure_limit);
    let pressure_aware = limit.is_some();
    let direct_tid = runtime.as_ref().is_some_and(|r| r.direct_tid);
    let pinned =
        |i: usize| direct_tid && matches!(steps[i].kind, Kind::Thread) && !updates.contains_key(&i);
    // Backedges often give many values the same end point. For equally
    // long intervals spill the least used value first, including phi copies.
    let mut uses = Vec::<u32>::new();
    if pressure_aware {
        uses.resize(steps.len(), 0);
        for (s, &needed) in steps.iter().zip(&live) {
            if needed {
                for &r in &s.inputs {
                    uses[r] += 1;
                }
            }
        }
    }
    let scan = |penalty: usize| -> Result<Vec<bool>> {
        let victim = |r: usize, end: usize| {
            let cost = uses.get(r).copied().unwrap_or_default();
            (
                recipe(r).is_some(),
                end.saturating_sub(penalty * cost as usize),
                std::cmp::Reverse(cost),
                r,
            )
        };
        let mut resident = std::collections::BTreeSet::new();
        let mut victims = std::collections::BTreeSet::new();
        let mut pressure = 0;
        let mut spilled = vec![false; steps.len()];
        for (i, s) in steps.iter().enumerate() {
            if !live[i] || pinned(i) {
                continue;
            }
            while let Some(&(end, r)) = resident.first() {
                if end >= i {
                    break;
                }
                pressure -= 1 + usize::from(wide(&steps[r]));
                resident.remove(&(end, r));
                victims.remove(&victim(r, end));
            }
            pressure += 1 + usize::from(wide(s));
            resident.insert((last[i], i));
            if !wide(s) && last[i] > i {
                victims.insert(victim(i, last[i]));
            }
            // At a copy or single-instruction ALU operation the allocator
            // can hand a dying source register directly to the result.
            // Count that overlap for this instruction only.
            let transfer = pressure_aware
                && opt::level() >= 17
                && pressure > 242
                && matches!(
                    s.kind,
                    Kind::Copy
                        | Kind::Binary(..)
                        | Kind::ScalarBinary(..)
                        | Kind::Ternary(..)
                        | Kind::Fma
                )
                && s.inputs
                    .iter()
                    .any(|&r| last[r] == i && !spilled[r] && !pinned(r) && !wide(&steps[r]));
            while pressure > 242 + usize::from(transfer) {
                let (_, _, _, r) = victims
                    .pop_last()
                    .ok_or("register pressure exceeds available VGPRs")?;
                resident.remove(&(last[r], r));
                spilled[r] = true;
                pressure -= 1;
            }
        }

        Ok(spilled)
    };
    // Balance lifetime against static uses, but stay within the control's
    // spill budget. A second linear scan only breaks exact ties by cost.
    let mut spilled = scan(16)?;
    if let Some(max) = limit
        && spilled
            .iter()
            .enumerate()
            .filter(|&(r, &flag)| flag && recipe(r).is_none())
            .count()
            > max
    {
        spilled = scan(0)?;
    }
    let stride = threads.next_multiple_of(64) as usize * 4;
    let mut slots = (zero_lds.max(8192).next_multiple_of(stride)..65536)
        .step_by(stride)
        .filter(|off| off + stride <= 65536)
        .map(|off| off as u16)
        .collect::<Vec<_>>();
    // A spill in the highest slot forces a full 64 KiB LDS reservation.
    // Reuse slots from the low end above shared and private allocations.
    if pressure_aware {
        slots.reverse();
    }
    let mut events = vec![0isize; steps.len() + 1];
    for (i, &spill) in spilled.iter().enumerate() {
        if spill && recipe(i).is_none() {
            allocation.spills += 1;
            events[i] += 1;
            events[last[i] + 1] -= 1;
        }
    }
    let mut used = 0;
    let peak = events
        .into_iter()
        .map(|delta| {
            used += delta;
            used
        })
        .max()
        .unwrap_or_default() as usize;
    let global = peak > slots.len();
    if global {
        if peak > 1024 {
            return Err("spill frame exceeds VMEM range".into());
        }
        let bytes = peak * 4;
        if !runtime.as_ref().is_some_and(|r| r.global_spills) {
            return Err("no spill pointer in ABI".into());
        }
        allocation.frame = bytes;
        slots = (0..bytes as u16).step_by(4).rev().collect();
        // One non-overlapping frame for every physical lane, including
        // padding. s2 is the physical workgroup even for ordered launches.
        code.extend([
            scalar(V(8), S::Sgpr(Sgpr(2))),
            mov(9, threads.next_multiple_of(64)),
            I::VMulLoU32 {
                dst: V(8),
                lhs: X::Vgpr(V(8)),
                rhs: X::Vgpr(V(9)),
            },
            I::VAddU32 {
                dst: V(8),
                lhs: X::Vgpr(V(8)),
                rhs: V(0),
            },
            mov(9, bytes as u32),
            I::VMulLoU32 {
                dst: V(8),
                lhs: X::Vgpr(V(8)),
                rhs: X::Vgpr(V(9)),
            },
        ]);
    }
    let mut scratch = vec![None; steps.len()];
    let spilling = spilled.iter().any(|&v| v);
    if spilling {
        if steps
            .iter()
            .any(|s| matches!(s.kind, Kind::Exchange | Kind::Guard(_) | Kind::GuardLt(_)))
        {
            return Err("spill storage conflicts with lane exchange".into());
        }
        if !global && peak != 0 {
            code.push(shift(8, 0, 2));
        }
    }
    let bytes_per_lane = allocation.frame as i32;
    let group_stores = runtime.as_ref().is_some_and(|r| r.group_stores);
    let mut access = |code: &mut Vec<I>, offset: u16, data: V, write: bool| {
        if write {
            allocation.stores += 1;
            allocation.store_drains += 1;
        } else {
            allocation.loads += 1;
        }
        if global {
            let offset = i32::from(offset);
            let saddr = SgprPair(20);
            let vaddr = V(8);
            if write && group_stores {
                if schedule::group_spill_store(code, data, offset, bytes_per_lane) {
                    allocation.store_drains -= 1;
                }
                return;
            }
            code.push(if write {
                I::GlobalStoreU32 {
                    data,
                    vaddr,
                    saddr,
                    offset,
                }
            } else {
                I::GlobalLoadU32 {
                    dst: data,
                    vaddr,
                    saddr,
                    offset,
                }
            });
            code.push(vm());
        } else {
            code.push(I::DsSingle {
                addr: V(8),
                data,
                offset,
                bytes: 4,
                write,
            });
            code.push(lgkm());
        }
    };
    let mut reload = |code: &mut Vec<I>, r: usize, dst: V| {
        if spilled[r]
            && let Some(src) = recipe(r)
        {
            allocation.recreated += 1;
            code.push(I::VMovB32 { dst, src });
            return true;
        }
        false
    };
    let mut even = u128::MAX << if spilling { 5 } else { 2 };
    let mut odd = even;
    // A parameter pair is immediately projected into independent words.
    // Transfer ownership of the odd register to the high word instead of
    // copying it and keeping a redundant half alive until the last low use.
    let split_pair = |r: usize| {
        opt::level() >= 9
            && matches!(steps[r].kind, Kind::LoadPair(_))
            && steps.get(r + 1).is_some_and(|s| {
                matches!(s.kind, Kind::High) && s.inputs == [r] && live[r + 1] && !spilled[r + 1]
            })
    };
    // v4..v6 are reserved for single-word reloads. Within a straight-line
    // region an SSA value is immutable even if its slot is later recycled.
    // Key by virtual register, never by scratch offset.
    // v9 is reserved for the global frame prologue and free after it.
    const RELOAD: [V; 4] = [V(4), V(5), V(6), V(9)];
    // Keep instruction indices alongside the dword displacements.
    let mut edge = |from, to| {
        if let Some(labels) = runtime.as_mut().and_then(|r| r.branches.as_deref_mut()) {
            labels.push((from, to));
        }
    };
    // A spill writes v7 to its backing slot. Retain the register fragment
    // until the next spill definition or execution boundary. Avoid aliasing
    // a source with v7 when the current operation has a spilled result.
    let mut recent = None;
    let mut cached = [None; RELOAD.len()];
    let next = if pressure_aware && spilling {
        schedule::next_reloads(steps, &live, &spilled)
    } else {
        Vec::new()
    };
    let mut needed = [usize::MAX; RELOAD.len()];
    let mut regs = vec![V(0); steps.len()];
    let zero = X::from_u32(0);
    let mut predicate = None;
    let mut vcc = None;
    let mut boolean_ready = [false; 2];
    // Reuse the reserved boolean temporaries for literal zero and one
    // only within a region with stable EXEC and no temporary clobbers.
    let mut boundaries = steps
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            matches!(
                s.kind,
                Kind::Ballot
                    | Kind::Exchange
                    | Kind::Guard(..)
                    | Kind::GuardLt(..)
                    | Kind::Repeat(..)
                    | Kind::Latch
                    | Kind::SkipIf
                    | Kind::EndSkip
            )
            .then_some(i)
        })
        .peekable();
    for (i, s) in steps.iter().enumerate() {
        if !live[i] {
            continue;
        }
        if pinned(i) {
            regs[i] = V(0);
            last[i] = usize::MAX;
            continue;
        }
        if spilled[i] && recipe(i).is_some() {
            last[i] = usize::MAX;
            continue;
        }
        let reuse = pressure_aware && spilling && schedule::reload_region(s);
        // The loop tail reads dedicated snapshots before the backedge.
        // Consume any still-resident snapshots here, then flush all state.
        let tail = matches!(s.kind, Kind::Latch);
        if !reuse && !tail {
            cached = [None; RELOAD.len()];
            recent = None;
        }
        let mut inline = None;
        let mut src = [V(0); 3];
        if !tail {
            for (j, (v, &r)) in src.iter_mut().zip(&s.inputs).enumerate() {
                if !spilled[r] {
                    *v = regs[r];
                    continue;
                }
                if recent == Some(r) && !spilled[i] {
                    *v = V(7);
                    continue;
                }
                let slot = if reuse {
                    if let Some(k) = cached.iter().position(|&value| value == Some(r)) {
                        needed[k] = next[i][j];
                        *v = RELOAD[k];
                        continue;
                    }
                    // On the last regional use, materialize a cache miss
                    // directly in SRC0. Never add a literal extension word.
                    if j == 0
                        && next[i][j] == usize::MAX
                        && matches!(
                            s.kind,
                            Kind::Copy
                                | Kind::Binary(
                                    Alu::Add | Alu::Sub | Alu::And | Alu::Or | Alu::Xor,
                                    _
                                )
                                | Kind::Compare(Cmp::Eq | Cmp::Ne | Cmp::Lt | Cmp::Ge, _)
                        )
                        && let Some(value) = recipe(r)
                        && value.literal_value().is_none()
                    {
                        inline = Some(value);
                        continue;
                    }
                    // Protect every operand, including those still to be read.
                    (0..RELOAD.len())
                        .filter(|&k| cached[k].is_none_or(|value| !s.inputs.contains(&value)))
                        .max_by_key(|&k| (cached[k].is_none(), needed[k]))
                        .ok_or("too many reload operands")?
                } else {
                    j
                };
                *v = RELOAD[slot];
                if !reload(&mut code, r, *v) {
                    access(
                        &mut code,
                        scratch[r].ok_or("missing spill slot")?,
                        *v,
                        false,
                    );
                }
                cached[slot] = reuse.then_some(r);
                if reuse {
                    needed[slot] = next[i][j];
                }
            }
        }
        // v2 and v3 are reserved temporaries. Their constants can be
        // reused within one straight-line region under the same EXEC.
        if matches!(
            s.kind,
            Kind::Ballot
                | Kind::Exchange
                | Kind::Guard(..)
                | Kind::GuardLt(..)
                | Kind::Repeat(..)
                | Kind::Latch
                | Kind::SkipIf
                | Kind::EndSkip
        ) {
            boolean_ready = [false; 2];
        }
        // Track the virtual value represented by VCC, including its
        // polarity. Only retain it through known VCC/EXEC-preserving steps.
        if !matches!(
            s.kind,
            Kind::Literal(_)
                | Kind::Scalar(_)
                | Kind::Thread
                | Kind::Copy
                | Kind::Binary(..)
                | Kind::ScalarBinary(..)
                | Kind::Ternary(..)
                | Kind::Unary(..)
                | Kind::Fma
                | Kind::Pair
                | Kind::High
                | Kind::Double(..)
                | Kind::Select
        ) {
            vcc = None;
        }
        let previous = predicate.take();
        let [a, b, c] = src;
        let pair = wide(s);
        // Transfer register ownership at a final use. The liveness
        // pass has already extended intervals through all backedges.
        let coalesce = opt::level() >= 16 && !spilled[i];
        let dies = |r: usize| last[r] == i && !spilled[r] && regs[r].0 >= 4;
        let inherit = coalesce
            && match (s.kind, s.inputs.as_slice()) {
                (Kind::Copy, &[r]) => dies(r) && !wide(&steps[r]),
                (Kind::Pair, &[lo, hi]) => {
                    a.0.is_multiple_of(2)
                        && b.0 == a.0 + 1
                        && dies(lo)
                        && dies(hi)
                        && !wide(&steps[lo])
                        && !wide(&steps[hi])
                }
                _ => false,
            };
        let take_high = matches!(s.kind, Kind::High) && {
            let r = s.inputs[0];
            split_pair(r) || (coalesce && dies(r) && wide(&steps[r]))
        };
        if inherit {
            for &r in &s.inputs {
                last[r] = usize::MAX;
            }
            regs[i] = a;
            // A live copy or pair always has a later use, including
            // the latch for a loop-carried destination.
            continue;
        }
        if opt::level() >= 12
            && !padded_sync
            && !spilled[i]
            && let Kind::Literal(n @ 0..=1) = s.kind
            && !updates.contains_key(&i)
        {
            while boundaries.peek().is_some_and(|&j| j < i) {
                boundaries.next();
            }
            if boundaries.peek().is_none_or(|&j| last[i] < j) {
                let v = 2 + n as u8;
                if !boolean_ready[n as usize] {
                    code.push(mov(v, n));
                    boolean_ready[n as usize] = true;
                }
                regs[i] = V(v);
                // Reserved registers never enter the free lists.
                last[i] = usize::MAX;
                continue;
            }
        }
        // Single-instruction VALU results can overwrite a dying source.
        // Return each eligible word once before choosing the lowest hole.
        if opt::level() >= 17
            && !spilled[i]
            && (matches!(
                s.kind,
                Kind::Binary(..) | Kind::ScalarBinary(..) | Kind::Ternary(..) | Kind::Fma
            ) || pack
                && matches!(
                    s.kind,
                    Kind::Compare(..) | Kind::InlineCompare(..) | Kind::Unary(_)
                )
                && !pair)
        {
            for &r in &s.inputs {
                if last[r] == i && !spilled[r] && !wide(&steps[r]) && regs[r].0 >= 4 {
                    let v = regs[r].0;
                    let free = if v.is_multiple_of(2) {
                        &mut even
                    } else {
                        &mut odd
                    };
                    *free |= 1u128 << (v / 2);
                    last[r] = usize::MAX;
                }
            }
        }
        let dst = if take_high {
            V(a.0 + 1)
        } else if spilled[i] {
            scratch[i] = Some(slots.pop().ok_or("LDS spill capacity exceeded")?);
            V(7)
        } else {
            let holes = even ^ odd;
            let free = if pair {
                even & odd
            } else if holes != 0 {
                holes
            } else {
                even | odd
            };
            if free == 0 {
                return Err("register pressure exceeds available VGPRs".into());
            }
            let bit = free.trailing_zeros();
            let mask = 1u128 << bit;
            let upper = even & mask == 0;
            if !upper {
                even &= !mask;
            }
            if pair || upper {
                odd &= !mask;
            }
            V((bit * 2) as u8 + u8::from(upper))
        };
        regs[i] = dst;
        let lhs = inline.unwrap_or(X::Vgpr(a));
        let rhs = b;
        match s.kind {
            Kind::PanelScale(wide) => {
                let lo = I::VMovB32 {
                    dst: V(14),
                    src: lhs,
                };
                if wide {
                    let hi = I::VMovB32 {
                        dst: V(15),
                        src: X::Vgpr(b),
                    };
                    if a.0 == 15 && b.0 == 14 {
                        return Err("overlapping scale outputs".into());
                    }
                    if b.0 == 14 {
                        code.extend([hi, lo]);
                    } else {
                        code.extend([lo, hi]);
                    }
                } else {
                    code.push(lo);
                }
            }
            Kind::Copy => code.push(I::VMovB32 { dst, src: lhs }),
            Kind::SkipIf => {
                code.extend([
                    I::SNop { count: 0 },
                    I::VReadlaneB32 {
                        dst: Sgpr(23),
                        src: a,
                        lane: S::InlineInt(0),
                    },
                    I::SNop { count: 4 },
                    I::SAddU32 {
                        dst: Sgpr(23),
                        lhs: S::Sgpr(Sgpr(23)),
                        rhs: S::InlineInt(-1),
                    },
                ]);
                skipped = Some(code.len());
                code.push(I::SBranchScc1(0));
            }
            Kind::EndSkip => {
                let branch = skipped.take().ok_or("missing forward condition")?;
                code.push(I::SNop { count: 4 });
                let size = amd_isa::encode_program(target.arch(), &code[branch + 1..])
                    .map_err(bad)?
                    .len()
                    / 4;
                edge(branch, code.len());
                code[branch] = I::SBranchScc1(
                    i16::try_from(size).map_err(|_| "scalar block exceeds SOPP span")?,
                );
                relay_words += amd_isa::encode_program(target.arch(), &code[anchor..])
                    .map_err(bad)?
                    .len()
                    / 4;
                if relay_words > 12000 {
                    // Fallthrough clears SCC. A taken backward edge lands
                    // directly on the relay branch with SCC still set.
                    let delta = i16::try_from(relay_words + 2)
                        .map_err(|_| "scalar relay exceeds SOPP span")?;
                    code.push(I::SAddU32 {
                        dst: Sgpr(23),
                        lhs: S::InlineInt(0),
                        rhs: S::InlineInt(0),
                    });
                    if loops.len() != 1 {
                        return Err("nested scalar relay".into());
                    }
                    edge(code.len(), loops[0].0);
                    loops[0].0 = code.len();
                    code.push(I::SBranchScc1(-delta));
                    relay_words = 1;
                }
                anchor = code.len();
            }
            Kind::Repeat(count) => {
                if loops.len() >= 8 || !(2..=512).contains(&count) {
                    return Err("invalid native loop count".into());
                }
                let counter = Sgpr(24 + loops.len() as u8);
                code.push(I::SMovB32 {
                    dst: counter,
                    src: S::from_u32(count - 1),
                });
                loops.push((code.len(), counter));
                anchor = code.len();
                relay_words = 0;
            }
            Kind::Latch => {
                // Each new value is a dedicated snapshot. The destinations
                // remain live through this parallel phi copy.
                for &[to, from] in s.inputs.as_chunks::<2>().0 {
                    if !live[to] {
                        continue;
                    }
                    let value = if recent == Some(from) {
                        V(7)
                    } else if let Some(slot) = cached.iter().position(|&r| r == Some(from)) {
                        RELOAD[slot]
                    } else if reload(&mut code, from, V(4)) {
                        cached[0] = None;
                        V(4)
                    } else if let Some(offset) = scratch[from] {
                        cached[0] = None;
                        access(&mut code, offset, V(4), false);
                        V(4)
                    } else {
                        regs[from]
                    };
                    if let Some(offset) = scratch[to] {
                        access(&mut code, offset, value, true);
                    } else {
                        code.push(I::VMovB32 {
                            dst: regs[to],
                            src: X::Vgpr(value),
                        });
                    }
                }
                cached = [None; RELOAD.len()];
                recent = None;
                let (begin, counter) = loops.pop().ok_or("missing countdown")?;
                code.push(I::SNop { count: 4 });
                let bytes = amd_isa::encode_program(target.arch(), &code[begin..]).map_err(bad)?;
                let span = i16::try_from(bytes.len() / 4 + 2).map_err(|_| {
                    format!(
                        "native backedge out of range ({} words)",
                        bytes.len() / 4 + 2
                    )
                })?;
                code.push(I::SAddU32 {
                    dst: counter,
                    lhs: S::Sgpr(counter),
                    rhs: S::InlineInt(-1),
                });
                edge(code.len(), begin);
                code.push(I::SBranchScc1(-span));
            }
            Kind::Literal(n) => code.push(mov(dst.0, n)),
            Kind::Scalar(n) => code.push(scalar(dst, S::Sgpr(Sgpr(n)))),
            Kind::Thread => code.push(I::VMovB32 {
                dst,
                src: X::Vgpr(V(0)),
            }),
            Kind::Binary(..) | Kind::ScalarBinary(..) => {
                let (op, fp, lhs, rhs, shift) = match s.kind {
                    Kind::Binary(op, fp) => (op, fp, lhs, rhs, X::Vgpr(b)),
                    Kind::ScalarBinary(op, src) => (op, false, X::Scalar(src), a, X::Scalar(src)),
                    _ => return Err("invalid binary step".into()),
                };
                code.push(match (op, fp) {
                    (Alu::Add, true) => I::VAddF32 { dst, lhs, rhs },
                    (Alu::Mul, true) => I::VMulF32 { dst, lhs, rhs },
                    (Alu::Add, false) => I::VAddU32 { dst, lhs, rhs },
                    (Alu::Sub, false) => I::VSubU32 { dst, lhs, rhs },
                    (Alu::Mul, false) => I::VMulLoU32 {
                        dst,
                        lhs,
                        rhs: X::Vgpr(rhs),
                    },
                    (Alu::And, false) => I::VAndB32 { dst, lhs, rhs },
                    (Alu::Or, false) => I::VOrB32 { dst, lhs, rhs },
                    (Alu::Xor, false) => I::VXorB32 { dst, lhs, rhs },
                    (Alu::Shl, false) => I::VLshlrevB32 { dst, shift, src: a },
                    (Alu::Shr, false) => I::VLshrrevB32 { dst, shift, src: a },
                    _ => return Err("unsupported ALU mode".into()),
                });
            }
            Kind::Unary(op) => {
                use amd_isa::UnaryOp as U;
                code.push(I::VUnary { op, dst, src: a });
                // MI350X hardware replay needs separation after these
                // special functions. Keep the workaround local to gfx950.
                if target.arch() == amd_isa::AmdArch::Cdna4
                    && matches!(
                        op,
                        U::RcpF64
                            | U::SqrtF64
                            | U::RsqrtF64
                            | U::Sqrt
                            | U::Rsqrt
                            | U::Exp2
                            | U::Log2
                    )
                {
                    code.push(I::SNop { count: 0 });
                }
            }
            Kind::Pair => code.extend([
                I::VMovB32 { dst, src: lhs },
                I::VMovB32 {
                    dst: V(dst.0 + 1),
                    src: X::Vgpr(b),
                },
            ]),
            Kind::High if take_high => {}
            Kind::High => code.push(I::VMovB32 {
                dst,
                src: X::Vgpr(V(a.0 + 1)),
            }),
            Kind::Directed(op, mode) => {
                let op = match op {
                    Alu::Add => amd_isa::Fp64Op::Add,
                    Alu::Mul => amd_isa::Fp64Op::Mul,
                    _ => return Err("invalid directed operation".into()),
                };
                code.extend([
                    I::SetRound64(mode),
                    I::SNop { count: 1 },
                    I::VF64 { op, dst, a, b },
                    I::SNop { count: 1 },
                    I::SetRound64(0),
                    I::SNop { count: 1 },
                ]);
            }
            Kind::Double(op) => {
                let op = match op {
                    Alu::Add => amd_isa::Fp64Op::Add,
                    Alu::Mul => amd_isa::Fp64Op::Mul,
                    Alu::Fma => amd_isa::Fp64Op::Fma(c),
                    _ => return Err("unsupported FP64 operation".into()),
                };
                code.push(I::VF64 { op, dst, a, b });
            }
            Kind::Ternary(op, scalars) => {
                let mut operands = src.into_iter();
                let mut src = [X::Vgpr(V(0)); 3];
                for (out, scalar) in src.iter_mut().zip(scalars) {
                    *out = match scalar {
                        Some(s) => X::Scalar(s),
                        None => X::Vgpr(operands.next().ok_or("missing ternary source")?),
                    };
                }
                code.push(I::VTernary { op, dst, src });
            }
            Kind::Fma => code.push(I::VFmaF32 { dst, a, b, c }),
            Kind::Compare(cmp, signed) | Kind::InlineCompare(cmp, signed, _) => {
                let (lhs, rhs) = if let Kind::InlineCompare(_, _, src) = s.kind {
                    (X::Scalar(src), a)
                } else {
                    (lhs, rhs)
                };
                let invert = matches!(cmp, Cmp::Ge | Cmp::Le);
                code.push(match cmp {
                    Cmp::Eq => I::VCmpEqU32 { lhs, rhs },
                    Cmp::Ne => I::VCmpNeU32 { lhs, rhs },
                    Cmp::Lt | Cmp::Ge => I::VCmpLt {
                        lhs,
                        rhs,
                        signed,
                        mask: false,
                    },
                    Cmp::Gt | Cmp::Le => I::VCmpLt {
                        lhs: X::Vgpr(b),
                        rhs: a,
                        signed,
                        mask: false,
                    },
                    _ => return Err("unsupported integer predicate".into()),
                });
                let start = code.len();
                let slot = usize::from(!invert);
                let temp = if opt::level() >= 3 { 2 + slot as u8 } else { 1 };
                let saved = boolean_ready;
                if !boolean_ready[slot] {
                    code.push(mov(temp, slot as u32));
                    boolean_ready[slot] = opt::level() >= 3;
                }
                code.push(select(dst, V(temp), X::from_u32(u32::from(invert))));
                if opt::level() >= 11 {
                    vcc = Some((i, invert));
                }
                if opt::level() >= 2 {
                    predicate = Some((i, invert, start, code.len(), saved));
                }
            }
            Kind::Select => {
                // A sole adjacent user can consume VCC directly. Keep
                // materialized predicates across spills, latches and joins.
                if let Some((r, invert, start, end, saved)) = previous
                    && code.len() == end
                    && last[r] == i
                    && s.inputs[0] == r
                    && !s.inputs[1..].contains(&r)
                {
                    code.truncate(start);
                    boolean_ready = saved;
                    let (yes, no) = if invert { (c, b) } else { (b, c) };
                    code.push(select(dst, yes, X::Vgpr(no)));
                } else if let Some((r, invert)) = vcc
                    && r == s.inputs[0]
                {
                    let (yes, no) = if invert { (c, b) } else { (b, c) };
                    code.push(select(dst, yes, X::Vgpr(no)));
                } else {
                    if opt::level() >= 11 {
                        vcc = Some((s.inputs[0], false));
                    }
                    code.extend([
                        I::VCmpNeU32 { lhs: zero, rhs: a },
                        select(dst, b, X::Vgpr(c)),
                    ]);
                }
            }
            Kind::GuardLt(signed) => guard(&mut code, lhs, rhs, signed),
            Kind::Guard(flip) => {
                if flip {
                    code.push(mov(1, 1));
                    guard(&mut code, lhs, V(1), false);
                } else {
                    guard(&mut code, zero, a, false);
                }
            }
            Kind::Fence => code.extend([vm(), lgkm()]),
            Kind::SharedSync => code.push(I::SBarrier),
            Kind::ConditionalWarp => {
                scoped_sync.insert(code.len(), SyncScope::WarpMask(a.0, threads));
                code.push(I::SBarrier);
            }
            Kind::ConditionalSync => {
                scoped_sync.insert(code.len(), SyncScope::Uniform(a.0, threads));
                code.push(I::SBarrier);
            }
            Kind::ScopedSync(groups, warp) => {
                scoped_sync.insert(code.len(), SyncScope::Groups(groups, warp));
                code.push(I::SBarrier);
            }
            Kind::SegmentSync(mask) => {
                scoped_sync.insert(code.len(), SyncScope::Segment(mask));
                code.push(I::SBarrier);
            }
            Kind::LoadPair(n) => code.extend([
                I::GlobalLoadU32x2 {
                    dst,
                    vaddr: a,
                    saddr: SgprPair(n),
                    offset: 0,
                },
                vm(),
            ]),
            Kind::Load(_, _)
            | Kind::Store(_, _)
            | Kind::StoreHigh
            | Kind::SharedWord(..)
            | Kind::SharedAdd
            | Kind::SharedAtomic(_)
            | Kind::Atomic(..) => {
                let high = matches!(s.kind, Kind::StoreHigh);
                let kind = if high { Kind::Store(4, 4) } else { s.kind };
                let store = matches!(
                    kind,
                    Kind::Store(_, _)
                        | Kind::SharedWord(true, _)
                        | Kind::SharedAdd
                        | Kind::SharedAtomic(_)
                        | Kind::Atomic(..)
                );
                let mask = if store {
                    s.inputs.get(2)
                } else {
                    s.inputs.get(1)
                };
                let pair = SgprPair(sg(abi.kernarg_size.into()));
                let mask = mask.map(|_| if store { c } else { b });
                let mask = if padded_sync {
                    code.push(mov(1, threads));
                    let enabled = if let Some(pred) = mask {
                        pred
                    } else {
                        // The padded-lane mask overwrites the cached zero.
                        boolean_ready[0] = false;
                        code.push(mov(2, 1));
                        V(2)
                    };
                    code.extend([
                        I::VCmpLt {
                            lhs: X::Vgpr(V(0)),
                            rhs: V(1),
                            signed: false,
                            mask: false,
                        },
                        select(V(1), enabled, zero),
                    ]);
                    Some(V(1))
                } else {
                    mask
                };
                if let Some(m) = mask {
                    if !store
                        || (matches!(
                            kind,
                            Kind::SharedAdd | Kind::SharedAtomic(_) | Kind::Atomic(..)
                        ) && last[i] > i)
                    {
                        code.push(mov(dst.0, 0));
                        if matches!(kind,Kind::Atomic(_,op) if op.wide()) {
                            code.push(mov(dst.0 + 1, 0));
                        }
                    }
                    code.push(I::ExecMove {
                        pair,
                        restore: false,
                    });
                    guard(&mut code, zero, m, false);
                }
                if let Kind::Load(n, bytes) | Kind::Store(n, bytes) = kind {
                    let saddr = SgprPair(n);
                    code.push(if bytes == 1 && store {
                        I::GlobalStoreU8 {
                            data: b,
                            vaddr: a,
                            saddr,
                            offset: 0,
                        }
                    } else if bytes == 2 && store {
                        I::GlobalStoreU16 {
                            data: b,
                            vaddr: a,
                            saddr,
                            offset: 0,
                        }
                    } else if bytes == 1 {
                        I::GlobalLoadU8 {
                            dst,
                            vaddr: a,
                            saddr,
                            offset: 0,
                        }
                    } else if bytes == 2 {
                        I::GlobalLoadU16 {
                            dst,
                            vaddr: a,
                            saddr,
                            offset: 0,
                        }
                    } else if store {
                        I::GlobalStoreU32 {
                            data: b,
                            vaddr: a,
                            saddr,
                            offset: if high { 4 } else { 0 },
                        }
                    } else {
                        I::GlobalLoadU32 {
                            dst,
                            vaddr: a,
                            saddr,
                            offset: 0,
                        }
                    });
                    code.push(vm());
                } else if let Kind::Atomic(n, op) = kind {
                    code.push(I::GlobalAtomic {
                        op,
                        dst,
                        vaddr: a,
                        data: b,
                        saddr: SgprPair(n),
                    });
                    code.push(vm());
                } else if let Kind::SharedAtomic(op) = kind {
                    code.push(I::DsAtomic {
                        op,
                        dst,
                        addr: a,
                        data: b,
                    });
                    code.push(lgkm());
                } else if matches!(kind, Kind::SharedAdd) {
                    code.push(if last[i] > i {
                        I::DsAddReturn {
                            dst,
                            addr: a,
                            data: b,
                        }
                    } else {
                        I::DsAdd { addr: a, data: b }
                    });
                    code.push(lgkm());
                } else if let Kind::SharedWord(_, bytes) = kind {
                    code.push(I::DsSingle {
                        bytes,
                        write: store,
                        addr: a,
                        data: if store { b } else { dst },
                        offset: 0,
                    });
                    code.push(lgkm());
                }
                if mask.is_some() {
                    code.push(I::ExecMove {
                        pair,
                        restore: true,
                    });
                    if opt::level() >= 13 && matches!(kind, Kind::Load(_, 4) | Kind::Store(_, 4)) {
                        opt::merge_guarded(&mut code, store);
                    }
                }
            }
            Kind::Ballot => code.extend([
                I::VCmpNeU32 { lhs: zero, rhs: a },
                I::SNop { count: 1 },
                scalar(V(1), S::VccLo),
                scalar(V(2), S::VccHi),
                I::VAndB32 {
                    dst: V(3),
                    lhs: X::from_u32(32),
                    rhs: V(0),
                },
                I::VCmpNeU32 {
                    lhs: zero,
                    rhs: V(3),
                },
                select(dst, V(2), X::Vgpr(V(1))),
            ]),
            // Use one padded 64-bit LDS slot per word. Each wave publishes
            // to a distinct interval and reads only after the CTA rendezvous.
            Kind::Exchange => code.extend([
                shift(1, 0, 3),
                I::VMovB32 {
                    dst: V(2),
                    src: X::Vgpr(b),
                },
                mov(3, 0),
                I::Ds64 {
                    write: true,
                    addr: V(1),
                    data: V(2),
                    offset: 0,
                },
                lgkm(),
                I::SBarrier,
                shift(1, a.0, 3),
                I::Ds64 {
                    write: false,
                    addr: V(1),
                    data: V(2),
                    offset: 0,
                },
                lgkm(),
                I::SBarrier,
                I::VMovB32 {
                    dst,
                    src: X::Vgpr(V(2)),
                },
            ]),
            Kind::Permute => {
                // Inactive padding threads still issue VALU operations.
                // Keep their extrapolated table indices inside this wave.
                if padded_sync {
                    code.push(I::VAndB32 {
                        dst: V(1),
                        lhs: X::from_u32(63),
                        rhs: a,
                    });
                }
                code.extend([
                    shift(1, if padded_sync { 1 } else { a.0 }, 2),
                    I::DsBpermuteB32 {
                        dst,
                        addr: V(1),
                        data: b,
                        offset: 0,
                    },
                    lgkm(),
                ]);
            }
        }
        if let Some(offset) = scratch[i] {
            access(&mut code, offset, dst, true);
            recent = reuse.then_some(i);
        }
        for &r in s
            .inputs
            .iter()
            .chain(std::iter::once(&i))
            .chain(releases.get(&i).into_iter().flatten())
        {
            if last[r] == i {
                if let Some(offset) = scratch[r].take() {
                    slots.push(offset);
                    last[r] = usize::MAX;
                    continue;
                }
                let mask = 1u128 << (regs[r].0 / 2);
                if regs[r].0.is_multiple_of(2) {
                    even |= mask;
                }
                if !regs[r].0.is_multiple_of(2)
                    || (wide(&steps[r]) && !split_pair(r) && !(take_high && r == s.inputs[0]))
                {
                    odd |= mask;
                }
                last[r] = usize::MAX;
            }
        }
    }
    code.push(I::SEndpgm);
    Ok((code, allocation))
}

#[derive(Debug)]
pub struct Program {
    scoped_sync: HashMap<usize, SyncScope>,
    ticks: Option<u32>,
    // Buffer slot -> whether separate issues may repeat identical words.
    scatters: HashMap<u8, bool>,
    audit_lds: bool,
    fault_bytes: usize,
    exclusive: bool,
    checks: Vec<specialize::Check>,
    artifact: AmdArtifact,
    logical_block: [u32; 3],
    param_size: usize,
    binding: Option<Box<specialize::Binding>>,
}
impl Program {
    /// Expected KIR issue count, checked by decoded virtual-clock programs.
    pub fn virtual_ticks(&self) -> Option<u32> {
        self.ticks
    }
    /// Size of the private, zeroed fault array, when required. Never publish
    /// any output from a dispatch with a nonzero fault word.
    pub fn fault_bytes(&self) -> usize {
        self.fault_bytes
    }
    /// No other device or host agent may access the allocations while
    /// a single-owner atomic has been reduced to regular memory operations.
    pub fn requires_exclusive_buffers(&self) -> bool {
        self.exclusive
    }
    /// A runtime LDS index needs a byte ownership check on decoded execution.
    /// These objects may only run through the checked simulator.
    pub fn requires_lds_audit(&self) -> bool {
        self.audit_lds
    }
    /// Conditional scatter requires a decoded check of actual active stores.
    pub fn requires_scatter_audit(&self) -> bool {
        !self.scatters.is_empty()
    }
    pub fn requires_index_check(&self) -> bool {
        !self.checks.is_empty()
    }
    /// Run before every indirect launch. The checked buffers must remain
    /// unchanged from validation until device execution completes.
    pub fn validate_indices(&self, arena: &[u8]) -> Result<()> {
        specialize::Check::validate(&self.checks, arena)
    }
    pub fn artifact(&self) -> &AmdArtifact {
        &self.artifact
    }
    pub fn max_grid_x(&self) -> u32 {
        self.artifact.contract().max_grid_x
    }
    /// Number of physical workgroups for the required logical grid.
    pub fn physical_groups(&self) -> Option<u32> {
        self.binding.as_ref().map(|b| b.groups())
    }
    /// Offset of the device printf counter that must start at zero.
    pub fn printf_counter(&self) -> Option<usize> {
        self.binding.as_ref().and_then(|b| b.log)
    }
    pub fn requires_zero_counter(&self) -> bool {
        self.binding.as_ref().is_some_and(|b| b.serial)
    }
    /// A launch-specialized object requires this exact logical grid.
    pub fn required_grid(&self) -> Option<[u32; 3]> {
        self.binding.as_ref().map(|b| b.grid)
    }
    pub fn logical_block(&self) -> [u32; 3] {
        self.logical_block
    }
    /// Rebase disjoint, aligned host arena slices into guarded simulator allocations.
    /// No modifications are committed to the caller until execution succeeds.
    pub fn simulate(
        &self,
        grid: [u32; 3],
        params: &[u8],
        arena: &mut [u8],
        buffers: &[(usize, usize)],
    ) -> Result<SimReport> {
        self.simulate_with_static(
            grid,
            params,
            arena,
            buffers,
            &kir::interp::StaticMemory::default(),
        )
    }
    /// Supply the original module images for kernels referencing static memory.
    /// Use simulate_with_module to retain writes to module globals.
    pub fn simulate_with_static(
        &self,
        grid: [u32; 3],
        params: &[u8],
        arena: &mut [u8],
        buffers: &[(usize, usize)],
        images: &kir::interp::StaticMemory,
    ) -> Result<SimReport> {
        let mut copy = kir::interp::StaticMemory {
            global: images.global.clone(),
            constant: images.constant.clone(),
        };
        self.simulate_with_module(grid, params, arena, buffers, &mut copy)
    }
    /// Run with independently guarded module globals and constants. Commit
    /// the writable global image only after successful decoded execution.
    pub fn simulate_with_module(
        &self,
        grid: [u32; 3],
        params: &[u8],
        arena: &mut [u8],
        buffers: &[(usize, usize)],
        images: &mut kir::interp::StaticMemory,
    ) -> Result<SimReport> {
        let groups = if let Some(spec) = &self.binding {
            if let Some(offset) = spec.log
                && images.global.get(offset..offset + 4) != Some(&[0; 4])
            {
                return Err("printf requires an empty record log".into());
            }
            spec.validate(grid, params, buffers, arena)?;
            self.validate_indices(arena)?;
            if spec.serial && images.global.get(..4) != Some(&[0; 4]) {
                return Err("serialized ticket requires a zero module counter".into());
            }
            spec.groups()
        } else if grid[1..] == [1, 1] {
            grid[0]
        } else {
            return Err("general AMD kernels require a 1D grid".into());
        };
        if groups == 0 || groups > self.max_grid_x() || params.len() != self.param_size {
            return Err("invalid AMD grid or parameter layout".into());
        }

        let art = &self.artifact;
        let info = verify_hsaco_against_contract(art.hsaco_bytes(), art.target(), art.contract())
            .map_err(bad)?;
        let code =
            &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes];
        let insts = amd_isa::decode_program(art.target().arch(), code).map_err(bad)?;
        let abi = &art.contract().abi;
        let mut bytes = if let Some(spec) = &self.binding {
            spec.regions
                .iter()
                .flat_map(|&(base, _)| (base as u64).to_le_bytes())
                .collect::<Vec<_>>()
        } else {
            params.to_vec()
        };
        bytes.resize(abi.kernarg_size as usize, 0);
        let mut mem = SimMemory::new();
        mem.separate_word_arrays();
        if self.audit_lds {
            mem.audit_lds(info.descriptor.group_segment_fixed_size, &self.scoped_sync);
        }
        let mut regions = Vec::new();
        let mut module = None;
        let mut faults = None;
        for arg in abi.args.iter().filter(|a| a.is_global_buffer) {
            let slot = &mut bytes[arg.offset as usize..][..8];
            if let Some(spec) = &self.binding
                && let Some(i) = (arg.offset as usize / 8).checked_sub(spec.regions.len())
            {
                if i == spec.images.len() && self.fault_bytes > 0 {
                    let ptr = mem.alloc("faults", &vec![0; self.fault_bytes], true);
                    faults = Some(ptr);
                    slot.copy_from_slice(&ptr.to_le_bytes());
                    continue;
                }
                let &(space, len) = spec.images.get(i).ok_or("unknown module image")?;
                let data = if space == Space::Global {
                    &images.global
                } else {
                    &images.constant
                };
                let ptr = mem.alloc(
                    "module",
                    data.get(..len).ok_or("missing static data")?,
                    !arg.is_const && space == Space::Global,
                );
                if space == Space::Global {
                    module = Some((ptr, len));
                }
                slot.copy_from_slice(&ptr.to_le_bytes());
                continue;
            }
            let base = usize::try_from(u64::from_le_bytes((&*slot).try_into().map_err(bad)?))
                .map_err(bad)?;
            let &(_, len) = buffers
                .iter()
                .find(|&&(off, _)| off == base)
                .ok_or("unknown buffer address")?;
            let end = base.checked_add(len).ok_or("invalid buffer length")?;
            if !base.is_multiple_of(4)
                || len == 0
                || end > arena.len()
                || regions.iter().any(|&(a, b, _)| a < end && base < b)
            {
                return Err("expected disjoint aligned buffers".into());
            }
            let ptr = mem.alloc("buffer", &arena[base..end], !arg.is_const);
            if let Some(&repeated) = self.scatters.get(&sg(arg.offset.into())) {
                mem.audit_scatter(ptr, repeated);
            }
            slot.copy_from_slice(&ptr.to_le_bytes());
            regions.push((base, end, ptr));
        }
        let ptr = mem.alloc("kernarg", &bytes, false);
        let report = execute_decoded(
            art.target(),
            &info.descriptor,
            &insts,
            groups,
            art.contract().block_x,
            ptr,
            &mut mem,
        )
        .map_err(bad)?;
        if let Some(ptr) = faults
            && mem
                .payload_at(ptr)
                .ok_or("missing fault array")?
                .iter()
                .any(|&v| v != 0)
        {
            return Err("AMD dispatch trapped".into());
        }
        if let Some((ptr, len)) = module {
            images.global[..len]
                .copy_from_slice(mem.payload_at(ptr).ok_or("missing global output")?);
        }
        for (start, end, ptr) in regions {
            arena[start..end].copy_from_slice(mem.payload_at(ptr).ok_or("missing output")?);
        }
        Ok(report)
    }
}

/// Compile disjoint word arrays, with 64-bit pointer arguments and 32-bit scalars.
pub fn compile(k: &Kernel, target: AmdTarget, block: [u32; 3], parallel: bool) -> Result<Program> {
    compile_impl(k, target, block, parallel, None)
}

pub(crate) fn compact_general(k: &Kernel, block: [u32; 3]) -> Result<Program> {
    compile_variant(k, AmdTarget::mi350x(), block, true, None, true)
}

fn compile_impl(
    k: &Kernel,
    target: AmdTarget,
    block: [u32; 3],
    parallel: bool,
    binding: Option<specialize::Binding>,
) -> Result<Program> {
    compile_variant(k, target, block, parallel, binding, false)
}

fn compile_variant(
    k: &Kernel,
    target: AmdTarget,
    block: [u32; 3],
    parallel: bool,
    mut binding: Option<specialize::Binding>,
    compact: bool,
) -> Result<Program> {
    let now = Instant::now();
    // The specialized entry point verifies before inspecting parameter offsets.
    if binding.is_none() {
        k.verify().map_err(bad)?;
    }
    let [x, y, z] = block;
    let threads = x
        .checked_mul(y)
        .and_then(|n| n.checked_mul(z))
        .ok_or("block overflow")?;
    if !target.arch().is_cdna()
        || (binding.is_none() && z != 1)
        || !(1..=1024).contains(&threads)
        || (binding.is_none() && y != 1 && (!parallel || !x.is_power_of_two()))
    {
        return Err("requires CDNA and a 1D block or power-of-two row width".into());
    }
    let physical = threads.next_multiple_of(64);
    if (binding.is_none() && (k.layout.local != 0 || !k.data.is_empty()))
        || (k.layout.shared != 0 && !parallel)
        || (binding.is_none() && k.layout.param > 352)
    {
        return Err("unsupported static storage or parameter size".into());
    }
    let mut b = Builder::new(block, parallel);
    let mut abi = AbiLayout {
        args: vec![],
        kernarg_size: (k.layout.param as u32).next_multiple_of(8),
        kernarg_align: 8,
        enable_kernarg_ptr: true,
        enable_workgroup_id_x: true,
        enable_workitem_id_x: true,
    };
    if let Some(spec) = &binding {
        let count = spec.regions.len() + spec.images.len();
        abi.kernarg_size = 8 * count as u32;
        for i in 0..count {
            abi.args.push(AbiArg {
                name: if i < spec.regions.len() {
                    format!("buffer{i}")
                } else {
                    format!("module_{}", spec.images[i - spec.regions.len()].0)
                },
                offset: 8 * i as u32,
                size: 8,
                is_global_buffer: true,
                is_const: false,
                type_name: "uint*".into(),
            });
        }
    } else {
        for p in &k.params {
            let type_name = match (p.ty, p.size) {
                (Type::I64, 8) => "uint*",
                (Type::I32, 4) => "uint",
                (Type::Scalar(kir::ir::Scalar::F32), 4) => "float",
                _ => return Err("expected 64-bit pointers and 32-bit scalars".into()),
            };
            if p.offset % p.size as u64 != 0 {
                return Err("unaligned parameter".into());
            }
            abi.args.push(AbiArg {
                name: p.name.clone(),
                offset: p.offset as u32,
                size: p.size as u32,
                is_global_buffer: p.ty == Type::I64,
                is_const: false,
                type_name: type_name.into(),
            });
        }
    }
    if let Some(spec) = &mut binding {
        specialize::lower(k, &mut b, spec)?;
        spec.tile_groups = b.tile_groups;
        if b.fault_bytes > 0 {
            abi.args.push(AbiArg {
                name: "lane_faults".into(),
                offset: abi.kernarg_size,
                size: 8,
                is_global_buffer: true,
                is_const: false,
                type_name: "uint*".into(),
            });
            abi.kernarg_size += 8;
        }
    } else {
        b.trace(k)?;
        if compact {
            opt::select_operands(&mut b.steps);
            combine::select(&mut b.steps, opt::level());
        }
    }
    let mut scoped_sync = HashMap::new();
    let mut artifact = if b.steps.is_empty()
        && k.blocks.iter().all(|bl| bl.insts.is_empty())
        && k.params.is_empty()
        && k.layout.param == 0
    {
        crate::compile_minimal_exit(target, physical).map_err(bad)?
    } else {
        // A launch-constant branch can legitimately bypass every effect.
        // Require only pure setup steps and a conditional kernel. Reached
        // loads, stores, traps and synchronization cannot disappear here.
        let no_effect = binding.is_some()
            && b.written.is_empty()
            && b.tile_code.is_empty()
            && b.zero_lds == 0
            && !abi.args.is_empty()
            && k.blocks
                .iter()
                .any(|bl| matches!(bl.term, Terminator::Cond { .. }))
            && b.steps.iter().all(|s| {
                matches!(
                    s.kind,
                    Kind::Literal(_) | Kind::Thread | Kind::Scalar(_) | Kind::Binary(..)
                )
            });
        if b.written.is_empty() && !no_effect {
            return Err("no supported output stores".into());
        }
        for arg in &mut abi.args {
            arg.is_const = arg.is_global_buffer && !b.written.contains(&sg(arg.offset.into()));
        }
        let tiled = !b.tile_code.is_empty();
        let (code, allocation) = if tiled {
            abi.enable_workgroup_id_x = b.tile_groups.is_some();
            // The complete matrix graph is scheduled as consecutive full
            // waves, one logical warp per tile. Reject mixed memory effects.
            if b.steps.iter().any(|s| {
                !matches!(
                    s.kind,
                    Kind::Literal(_) | Kind::Thread | Kind::Scalar(_) | Kind::Binary(..)
                )
            }) || b.fault_bytes != 0
                || b.zero_lds != 0
                || b.exclusive
                || !b.checks.is_empty()
            {
                return Err("unsupported mixed matrix program".into());
            }
            let mut code = Vec::new();
            for off in (0..abi.kernarg_size).step_by(8) {
                code.push(I::SLoad64 {
                    dst: SgprPair(sg(off.into())),
                    base: SgprPair(0),
                    offset: off as i32,
                });
            }
            code.push(lgkm());
            code.append(&mut b.tile_code);
            code.push(I::SEndpgm);
            (code, Default::default())
        } else {
            let active = if binding.as_ref().is_some_and(|s| s.paired) {
                64
            } else {
                threads
            };
            emit(
                target,
                &b.steps,
                &abi,
                active,
                b.zero_lds,
                &mut scoped_sync,
                compact.then_some(RuntimeEmit {
                    global_spills: false,
                    group_stores: false,
                    branches: None,
                    pressure_limit: None,
                    pack: false,
                    prefetch: &[],
                    direct_tid: true,
                }),
            )?
        };
        crate::lower::finalize_artifact(
            target,
            "kir_main",
            if tiled { 64 } else { physical },
            abi,
            32,
            if b.tile_groups.is_some() {
                "direct_matrix_panels"
            } else if tiled {
                "serialized_matrix_tiles"
            } else if binding.is_some() {
                if b.ticks.is_some() {
                    "checked_virtual_clock"
                } else if no_effect {
                    "proven_no_effect"
                } else if b.ready_poll {
                    "checked_ready_poll"
                } else if binding.as_ref().is_some_and(|s| s.serial) {
                    "serialized_ticket"
                } else if binding.as_ref().is_some_and(|s| s.paired) {
                    "paired_terminal_vote"
                } else {
                    "launch_specialized"
                }
            } else if b.collective {
                "parallel"
            } else {
                "general"
            },
            true,
            &code,
            now.elapsed().as_micros() as u64,
        )
        .map_err(bad)?
        .with_allocation(allocation)
    };
    if let Some(spec) = &binding {
        artifact.restrict_grid(spec.groups());
    } else if b.local_index || y != 1 {
        artifact.restrict_to_one_group();
    }
    if b.double_index {
        artifact.restrict_grid(i32::MAX as u32 / 8 / physical);
    }
    Ok(Program {
        scoped_sync,
        fault_bytes: b.fault_bytes,
        ticks: b.ticks,
        scatters: b
            .scatters
            .into_iter()
            .map(|s| (s, b.idempotent.contains(&s)))
            .collect(),
        audit_lds: b.audit_lds,
        exclusive: b.exclusive,
        checks: b.checks,
        artifact,
        logical_block: block,
        param_size: k.layout.param,
        binding: binding.map(Box::new),
    })
}

#[test]
fn known_cmp_folds_signed_and_unsigned_without_machine_steps() -> Result<()> {
    for signed in [true, false] {
        let source = format!(
            "kir 1\nkernel guard 0 0 0\nblock ^0\n  %0:i32 = const 0x80000000\n  %1:i32 = const 0x1\n  %2:pred = cmp lt {signed} false %0 %1\n  ret\nend\n"
        );
        let m: kir::ir::Module = source.parse().map_err(bad)?;
        m.verify().map_err(bad)?;
        let k = &m.kernels[0];
        let mut builder = Builder::new([64, 1, 1], true);
        for inst in &k.blocks[0].insts {
            builder.lower(k, inst)?;
        }
        assert!(builder.steps.is_empty());
        assert!(
            matches!(builder.values.get(&ValueId(2)), Some((Constant(v), Type::PRED)) if *v == u64::from(signed))
        );
    }
    Ok(())
}
