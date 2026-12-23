// SPDX-License-Identifier: MIT OR Apache-2.0
//! Match the exact FP32 butterfly tree of one 256-element row per CTA.
//! Follow verified SSA with width fixed at 256. The only lane-dependent
//! predicates accepted partition the CTA by first warp and warp leader.
//! Thus four paths cover every lane, including the non-writing lanes.
use crate::{ArenaArg, Launch, OptLevel};
use agx_codegen::{FpPolicy, ScoreboardPolicy};
use kir::ir::{
    Alu, Barrier, Cmp, Float, Inst, Kernel, Layout, Memory, Module, Op, Scalar, Scope, Shuffle,
    Space, Special, Terminator, Type, ValueId,
};
use std::sync::OnceLock;

// The first three XOR stages (16,8,4) run in registers. A lane owns
// indices (lane / 4)*32 + lane%4 + 4*j, j=0..7. The remaining data
// distances (2,1,128,64,32) become lane distances (2,1,16,8,4).
static MODULE: OnceLock<Option<Module>> = OnceLock::new();

pub(crate) fn retained(k: &Kernel) -> Option<&'static Kernel> {
    MODULE
        .get()?
        .as_ref()?
        .kernels
        .first()
        .filter(|stored| std::ptr::eq(*stored, k))
}

pub(crate) fn implementation() -> Option<&'static Module> {
    MODULE
        .get_or_init(|| include_str!("warp_rows.kir").parse().ok())
        .as_ref()
}

pub(crate) fn physical(
    launch: Launch,
    length: usize,
    args: &[ArenaArg],
    opt: OptLevel,
) -> Option<Launch> {
    let [rows, 1, 1] = launch.grid else {
        return None;
    };
    let [
        ArenaArg::Offset(x),
        ArenaArg::Offset(_),
        ArenaArg::Offset(z),
        ArenaArg::Word(256),
    ] = *args
    else {
        return None;
    };
    if !matches!(
        opt,
        OptLevel::O3 {
            fp_policy: FpPolicy::Strict,
            scoreboard: ScoreboardPolicy::BatchSlotZero,
            ..
        }
    ) || launch.block != [256, 1, 1]
        || launch.dynamic_shared != 0
        || rows == 0
        || !rows.is_multiple_of(8)
        || rows > (1 << 23)
    {
        return None;
    }
    // Regrouping changes the relative order of writes and input reads.
    let input_end = x.checked_add((rows as usize).checked_mul(1024)?)?;
    let output_end = z.checked_add((rows as usize).checked_mul(4)?)?;
    if input_end > length || output_end > length || (x < output_end && z < input_end) {
        return None;
    }
    Some(Launch {
        grid: [rows / 8, 1, 1],
        ..launch
    })
}

const F32: Type = Type::Scalar(Scalar::F32);
const I16: Type = Type::Scalar(Scalar::I16);
const XOR: [u64; 8] = [16, 8, 4, 2, 1, 4, 2, 1];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Unknown,
    N(u64),
    Pred(bool),
    Param(u64),
    X,
    Z,
    Group,
    Thread,
    Row,
    Index,
    Next,
    InputBytes,
    OutputBytes,
    Input,
    Output,
    Lane,
    Warp,
    Slot,
    ShiftedThread,
    PartialWrite,
    PartialRead,
    Zero,
    Element,
    Partial,
    Sum(usize),
    Partner(usize),
}
use Value::{
    Element, Group, Index, Input, InputBytes, Lane, N, Next, Output, OutputBytes, Param, Partial,
    PartialRead, PartialWrite, Partner, Pred, Row, ShiftedThread, Slot, Sum, Thread, Unknown, Warp,
    X, Z, Zero,
};

fn alu(kind: Alu, ty: Type, args: &[Value]) -> Option<Value> {
    use Alu::{Add, And, Mad, Mul, Shl, Shr};
    const I32: Type = Type::I32;
    const I64: Type = Type::I64;
    Some(match (kind, ty, args) {
        (Mad, I32, [Group, N(256), Thread]) => Index,
        (Mul, I32, [N(256), Group] | [Group, N(256)]) => Row,
        (Add, I32, [Row, Thread] | [Index, N(0)]) => Index,
        (Add, I32, [Index, N(256)]) => Next,
        (Add, I32, [N(0), N(256)]) => N(256),
        (Mul, I64, [Index, N(4)]) => InputBytes,
        (Mul, I64, [Group, N(4)]) => OutputBytes,
        (Add, I64, [X, InputBytes]) => Input,
        (Add, I64, [Z, OutputBytes]) => Output,
        (And, I32, [Thread, N(31)]) => Lane,
        (Shr, I32, [Thread, N(5)]) => Warp,
        (Mul, I64, [Warp, N(4)]) => PartialWrite,
        // tid>>3 is a byte offset only on the warp leaders.
        (Shr, I32, [Thread, N(3)]) => PartialWrite,
        (And, I32, [PartialWrite, N(0x1fff_fffc)]) => PartialWrite,
        (And, I32, [Thread, N(7)]) => Slot,
        (Mul, I32 | I64, [Slot, N(4)]) => PartialRead,
        (Shl, I32, [Thread, N(2)]) => ShiftedThread,
        (And, I32, [ShiftedThread, N(28)]) => PartialRead,
        (Add, I32, [N(0), v @ (PartialRead | PartialWrite)]) => *v,
        (Shr, I16, [N(v), N(1)]) if *v <= 16 => N(v >> 1),
        (Add, F32, [Zero, Element]) => Sum(0),
        (Add, F32, [Sum(4), Partner(4)]) => Partial,
        (Add, F32, [Sum(a), Partner(b)]) if a == b => Sum(a + 1),
        _ => return None,
    })
}

struct Path {
    first: bool,
    leader: bool,
    input: bool,
    write: bool,
    barrier: bool,
    read: bool,
    output: bool,
    stage: usize,
}

// Each collective must run at the same program point for every participating
// lane. Keep the dynamic sequence as well as the SSA values passed between blocks.
type Sites = [Option<(usize, usize)>; 9];

impl Path {
    fn instruction(
        &mut self,
        inst: &Inst,
        args: &[Value],
        site: (usize, usize),
        sites: &mut Sites,
    ) -> Option<Value> {
        let ty = inst.results.first().map(|d| d.ty);
        let cta = Memory {
            scope: Scope::Cta,
            ..Memory::default()
        };
        let gpu = Memory::default();
        let mut same_site =
            |i: usize| (*sites.get_mut(i)?.get_or_insert(site) == site).then_some(());
        Some(match (&inst.op, args) {
            (Op::Const(0), []) if ty == Some(F32) => Zero,
            (Op::Const(n), [])
                if matches!(ty, Some(Type::I32 | Type::I64 | I16))
                    && (*n <= 0x7fff
                        || (ty == Some(Type::I32) && matches!(*n, 0xffff_ffff | 0x1fff_fffc))) =>
            {
                N(*n)
            }
            (Op::Special(Special::TidX), []) => Thread,
            (Op::Special(Special::CtaidX), []) => Group,
            (Op::Address, [N(n)]) if ty == Some(Type::Ptr(Space::Param)) => Param(*n),
            (Op::Load(m), [Param(0)]) if *m == gpu && ty == Some(Type::I64) => X,
            (Op::Load(m), [Param(16)]) if *m == gpu && ty == Some(Type::I64) => Z,
            (Op::Load(m), [Param(24)]) if *m == gpu && ty == Some(Type::I32) => N(256),
            (Op::Address, [v @ (X | Z)]) if ty == Some(Type::Ptr(Space::Generic)) => *v,
            (Op::SpaceCast, [v @ (X | Z)]) if ty == Some(Type::Ptr(Space::Global)) => *v,
            (Op::AddrBits, [v @ (X | Z)]) if ty == Some(Type::I64) => *v,
            (Op::Address, [v @ (Input | Output)]) if ty == Some(Type::Ptr(Space::Global)) => *v,
            (Op::Address, [v @ (PartialRead | PartialWrite)])
                if ty == Some(Type::Ptr(Space::Shared)) =>
            {
                *v
            }
            (
                Op::Convert {
                    from_signed: false,
                    to_signed: false,
                    integral: false,
                    float,
                },
                [v @ (Group | Index | Warp | Slot | N(4))],
            ) if *float == Float::default() && ty == Some(Type::I64) => *v,
            (
                Op::Convert {
                    from_signed: false,
                    to_signed: false,
                    integral: false,
                    float,
                },
                [N(n)],
            ) if *float == Float::default() && ty == Some(Type::I32) && *n <= 16 => N(*n),
            (Op::Bitcast, [v @ (Sum(_) | Partner(_))]) if matches!(ty, Some(Type::I32 | F32)) => *v,
            (Op::Alu { kind, float, .. }, _) if *float == Float::default() => {
                alu(*kind, ty?, args)?
            }
            (
                Op::Cmp {
                    kind, ftz: false, ..
                },
                [a, b],
            ) => Pred(match (kind, a, b) {
                (Cmp::Eq, N(256), N(0)) | (Cmp::Lt, N(256), N(1 | 256)) => false,
                (Cmp::Lt, N(n), N(2)) if *n <= 16 => *n < 2,
                (Cmp::Ne, Lane, N(0)) => !self.leader,
                (Cmp::Eq, Lane, N(0)) => self.leader,
                (Cmp::Gt, Thread, N(31)) => !self.first,
                (Cmp::Lt, Thread, N(32)) => self.first,
                (Cmp::Ne, Thread, N(0)) => !(self.first && self.leader),
                (Cmp::Eq, Thread, N(0)) => self.first && self.leader,
                _ => return None,
            }),
            (Op::Load(m), [Input])
                if *m == gpu && ty == Some(F32) && !self.input && !self.barrier =>
            {
                self.input = true;
                Element
            }
            (Op::Shuffle(Shuffle::Bfly), [Sum(level), N(distance), N(31), N(0xffff_ffff)])
                if *level == self.stage
                    && XOR.get(*level) == Some(distance)
                    && (*level < 5 || self.read) =>
            {
                same_site(*level)?;
                self.stage += 1;
                Partner(*level)
            }
            (Op::Store(m), [PartialWrite, Partial])
                if *m == cta && self.leader && !self.barrier && !self.write =>
            {
                self.write = true;
                Unknown
            }
            (
                Op::Barrier {
                    kind: Barrier::Sync,
                    counted: false,
                    aligned: true,
                },
                [N(0)],
            ) if !self.barrier && self.stage == 5 && self.write == self.leader => {
                same_site(8)?;
                self.barrier = true;
                Unknown
            }
            (Op::Load(m), [PartialRead])
                if *m == cta && ty == Some(F32) && self.first && self.barrier && !self.read =>
            {
                self.read = true;
                Sum(5)
            }
            (Op::Store(m), [Output, Sum(8)])
                if *m == gpu && self.first && self.leader && !self.output =>
            {
                self.output = true;
                Unknown
            }
            _ => return None,
        })
    }

    fn trace(mut self, kernel: &Kernel, sites: &mut Sites) -> Option<()> {
        let mut values = [Unknown; 256];
        let mut block = 0;
        for _ in 0..32 {
            let b = kernel.blocks.get(block)?;
            for (pc, inst) in b.insts.iter().enumerate() {
                let mut operands = [Unknown; 4];
                let args = operands.get_mut(..inst.args.len())?;
                for (slot, id) in args.iter_mut().zip(&inst.args) {
                    *slot = *values.get(id.0 as usize)?;
                }
                let result = self.instruction(inst, args, (block, pc), sites)?;
                for (i, d) in inst.results.iter().enumerate() {
                    *values.get_mut(d.id.0 as usize)? = if i == 0 { result } else { Unknown };
                }
            }
            let edge = match &b.term {
                Terminator::Branch(e) => e,
                Terminator::Cond { pred, yes, no } => match values.get(pred.0 as usize)? {
                    Pred(true) => yes,
                    Pred(false) => no,
                    _ => return None,
                },
                Terminator::Return => {
                    return (self.barrier
                        && self.read == self.first
                        && self.output == (self.first && self.leader)
                        && self.stage == if self.first { 8 } else { 5 })
                    .then_some(());
                }
                Terminator::Unreachable => return None,
            };
            block = edge.target.0;
            let mut incoming = [Unknown; 16];
            for (slot, ValueId(id)) in incoming
                .get_mut(..edge.args.len())?
                .iter_mut()
                .zip(&edge.args)
            {
                *slot = *values.get(*id as usize)?;
            }
            for (arg, value) in kernel.blocks.get(block)?.args.iter().zip(incoming) {
                *values.get_mut(arg.id.0 as usize)? = value;
            }
        }
        None
    }
}

pub(crate) fn matches(kernel: &Kernel) -> bool {
    if kernel.layout
        != (Layout {
            shared: 32,
            local: 0,
            param: 28,
        })
        || !kernel.data.is_empty()
        || kernel.blocks.len() > 16
        || kernel.params.len() != 4
        || !kernel
            .params
            .iter()
            .zip([
                (0, Type::I64, 8),
                (8, Type::I64, 8),
                (16, Type::I64, 8),
                (24, Type::I32, 4),
            ])
            .all(|(p, layout)| (p.offset, p.ty, p.size) == layout)
        || kernel.verify().is_err()
    {
        return false;
    }
    let mut sites = [None; 9];
    for first in [true, false] {
        for leader in [true, false] {
            let path = Path {
                first,
                leader,
                input: false,
                write: false,
                barrier: false,
                read: false,
                output: false,
                stage: 0,
            };
            if path.trace(kernel, &mut sites).is_none() {
                return false;
            }
        }
    }
    true
}
