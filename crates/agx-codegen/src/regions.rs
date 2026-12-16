// SPDX-License-Identifier: MIT OR Apache-2.0
//! Lower KIR control flow with a per-lane block number. Each block executes
//! under a mask, so memory effects never run on the wrong side of a branch.
//! Edge copies establish the target register layout before the next block.
//! Back edges repeat a range until every lane has left it.
use crate::isa::{AgxInst as I, BaseAddr, MemFormat, Reg, Src, SysReg, UniformReg, WordOp as W};
use crate::lower_kir::{LowerConfig, LowerError, LoweredKernel};
use crate::{AgxBinary, UscDescriptor, VerifyLimits};
use kir::ir::{
    Alu, Cmp, Edge, Float, Inst, Kernel, Op, Ordering, Scalar, Scope, Space, Special, Terminator,
    Type, ValueId,
};
use std::collections::BTreeMap;

mod atomic;
mod compact;
mod double;
mod float;
mod half;
mod indexed;
mod integer;
mod launch;
mod loops;
mod matrix;
mod optimize;
mod spill;
mod stream;
mod texture;
mod warp;

type Result<T> = std::result::Result<T, LowerError>;
type Words = Vec<Reg>;
fn unsupported(s: impl Into<String>) -> LowerError {
    LowerError::UnsupportedOp(s.into())
}

// Register numbers below are Tier-1 indices. The encoder reserves hardware
// r0/r1 for masked code, preserving even address pairs.
const PC: Reg = Reg::r32(0);
const TMP: Reg = Reg::r32(1);
const BASE: Reg = Reg::r32(2);
const HIGH: Reg = Reg::r32(3);
const ZERO: Reg = Reg::r32(4);
const PRED: Reg = Reg::r32(5);
const FIRST: u8 = 6;
const LIMIT: u8 = 122;

fn width(ty: Type) -> usize {
    match ty {
        Type::Ptr(_) => 2,
        Type::Scalar(s) => s.bits().div_ceil(32) as usize,
        Type::Vector(n, s) | Type::Fragment(n, s) => {
            (u32::from(n) * s.bits()).div_ceil(32) as usize
        }
    }
}

fn edges(t: &Terminator) -> Vec<&Edge> {
    match t {
        Terminator::Branch(e) => vec![e],
        Terminator::Cond { yes, no, .. } => vec![yes, no],
        _ => vec![],
    }
}

fn term_inputs(t: &Terminator) -> Vec<ValueId> {
    let mut ids = Vec::new();
    if let Terminator::Cond { pred, .. } = t {
        ids.push(*pred);
    }
    ids.extend(edges(t).into_iter().flat_map(|e| e.args.iter().copied()));
    ids
}

fn needs_grid(k: &Kernel) -> bool {
    k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Special(Special::NctaidX | Special::NctaidY | Special::NctaidZ)
        )
    })
}

fn uses_clock(k: &Kernel) -> bool {
    k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Special(
                Special::Clock
                    | Special::ClockHi
                    | Special::Clock64
                    | Special::GlobalTimer
                    | Special::GlobalTimerHi
                    | Special::GlobalTimerLo
            )
        )
    })
}

fn arena_storage(k: &Kernel) -> bool {
    if !k.data.is_empty()
        || k.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, Op::Sample(kir::ir::Sample::Level2)))
    {
        return true;
    }
    // Wide RMWs need a private, zero-initialized lock per dispatch.
    let operands: std::collections::BTreeSet<_> = k
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| matches!(i.op, Op::Atomic { .. }))
        .filter_map(|i| i.args.get(1))
        .collect();
    !operands.is_empty()
        && k.blocks
            .iter()
            .flat_map(|b| b.args.iter().chain(b.insts.iter().flat_map(|i| &i.results)))
            .any(|d| {
                matches!(d.ty, Type::I64 | Type::Scalar(Scalar::F64)) && operands.contains(&d.id)
            })
}

/// A private dispatch may report device exceptions through its status
/// word. The raw binary API has no such host contract and retains traps.
pub(super) fn needs_isolation(k: &Kernel) -> bool {
    if uses_clock(k) {
        return true;
    }
    k.blocks.iter().flat_map(|b| &b.insts).any(|i| match &i.op {
        Op::Trap | Op::SurfaceAddress(_) => true,
        Op::Load(m) | Op::Store(m) | Op::Atomic { memory: m, .. } | Op::Fence(m) => {
            m.scope == Scope::Sys
        }
        _ => false,
    })
}

pub fn dispatch_indirect_params(k: &Kernel) -> bool {
    if needs_isolation(k) {
        k.layout.param.div_ceil(4) + 4 + if needs_grid(k) { 6 } else { 3 } > 31
    } else {
        indirect_params(k)
    }
}

/// The module arena carries global and constant data, optional parameter
/// bytes, and a lock word immediately preceding the constant base.
pub fn requires_arena(k: &Kernel) -> bool {
    arena_storage(k) || indirect_params(k)
}

/// Region kernels with oversized by-value arguments load parameter
/// bytes from a read-only device allocation instead of USC uniforms.
pub fn indirect_params(k: &Kernel) -> bool {
    let extra = if arena_storage(k) { 4 } else { 0 };
    k.layout.param.div_ceil(4) + extra + if needs_grid(k) { 6 } else { 3 } > 31 && needs_regions(k)
}

pub(super) fn needs_regions(k: &Kernel) -> bool {
    if !k.data.is_empty()
        || k.params.iter().any(|p| p.size > 8)
        || k.layout.local != 0
        || k.uses_reserved_shared()
        || k.uses_barrier_word()
    {
        return true;
    }
    if k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        i.results.iter().any(|d| {
            (matches!(i.op, Op::Convert { .. }) && d.ty == Type::Scalar(Scalar::F32))
                || matches!(
                    d.ty,
                    Type::Ptr(Space::Shared)
                        | Type::Vector(..)
                        | Type::Scalar(Scalar::I8 | Scalar::I16 | Scalar::F16 | Scalar::F64)
                )
                || matches!(
                    i.op,
                    Op::Alu {
                        kind: Alu::Shr
                            | Alu::Shl
                            | Alu::Mad
                            | Alu::Neg
                            | Alu::Not
                            | Alu::Min
                            | Alu::Max,
                        ..
                    }
                ) && d.ty == Type::I64
        })
    }) {
        return true;
    }
    if k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Special(
                Special::LaneMaskEq
                    | Special::LaneMaskLt
                    | Special::LaneMaskLe
                    | Special::LaneMaskGe
                    | Special::LaneMaskGt
            ) | Op::Matrix(..)
                | Op::Tf32(_)
                | Op::Shuffle(_)
                | Op::ActiveMask
                | Op::Vote(_)
                | Op::Match { .. }
                | Op::AsyncCopy { .. }
                | Op::AsyncCommit
                | Op::AsyncWait(_)
                | Op::Barrier {
                    kind: kir::ir::Barrier::Sync,
                    counted: false,
                    aligned: false
                }
                | Op::NanoSleep
                | Op::EnvReg(_)
                | Op::Redux { .. }
                | Op::Load(kir::ir::Memory {
                    order: Ordering::Volatile,
                    ..
                })
                | Op::Store(kir::ir::Memory {
                    order: Ordering::Volatile,
                    ..
                })
                | Op::SurfaceAddress(_)
                | Op::Sample(_)
                | Op::Trap
                | Op::WarpBarrier
                | Op::Fence(_)
                | Op::Atomic { .. }
        )
    }) {
        return true;
    }
    if k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Alu {
                kind: Alu::Add,
                float: Float {
                    round: kir::ir::Rounding::Rz,
                    ftz: false,
                    sat: false
                },
                ..
            } | Op::Alu {
                kind: Alu::Fma,
                float: Float {
                    round: kir::ir::Rounding::Rm,
                    ftz: false,
                    sat: false
                },
                ..
            } | Op::Alu {
                kind: Alu::Ex2
                    | Alu::Sin
                    | Alu::Cos
                    | Alu::Lg2
                    | Alu::Rsqrt
                    | Alu::Div
                    | Alu::Sqrt
                    | Alu::Rem
                    | Alu::MulHi
                    | Alu::Abs
                    | Alu::Clz
                    | Alu::Bfi
                    | Alu::BmskClamp
                    | Alu::BmskWrap
                    | Alu::Bfind
                    | Alu::BfindShift
                    | Alu::CopySign,
                ..
            }
        )
    }) {
        return true;
    }
    let mut floats = std::collections::BTreeSet::new();
    for b in &k.blocks {
        for d in b.args.iter().chain(b.insts.iter().flat_map(|i| &i.results)) {
            if d.ty == Type::Scalar(Scalar::F32) {
                floats.insert(d.id);
            }
        }
    }
    if k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Cmp { .. }
                | Op::Convert { .. }
                | Op::Alu {
                    kind: Alu::Min | Alu::Max | Alu::MinNan | Alu::MaxNan,
                    ..
                }
        ) && floats.contains(&i.args[0])
    }) {
        return true;
    }
    if needs_grid(k) {
        return true;
    }
    let exit =
        |t: usize| k.blocks[t].insts.is_empty() && matches!(k.blocks[t].term, Terminator::Return);
    let mut incoming = vec![0; k.blocks.len()];
    for (i, b) in k.blocks.iter().enumerate() {
        for e in edges(&b.term) {
            let t = e.target.0;
            incoming[t] += 1;
            if t <= i
                || (t != i + 1 && !exit(t))
                || (incoming[t] > 1 && !e.args.is_empty() && !exit(t))
            {
                return true;
            }
        }
        if let Terminator::Cond { yes, no, .. } = &b.term
            && (!exit(yes.target.0) || no.target.0 != i + 1)
        {
            return true;
        }
    }
    false
}

pub(super) fn cta_stride(k: &Kernel) -> Result<u32> {
    if k.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i.op, Op::Matrix(..)))
        && k.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .flat_map(|i| &i.results)
            .any(|d| d.ty == Type::Ptr(Space::Shared))
    {
        return u32::try_from(k.layout.shared.max(96 * 1024))
            .ok()
            .and_then(|n| n.checked_next_multiple_of(256))
            .ok_or_else(|| unsupported("CTA storage overflow"));
    }
    if k.layout.shared > 32768 || (k.layout.shared > kir::ir::BARRIER_WORD && k.uses_barrier_word())
    {
        return u32::try_from(k.layout.shared.max(32768))
            .ok()
            .and_then(|n| n.checked_next_multiple_of(256))
            .ok_or_else(|| unsupported("CTA storage overflow"));
    }
    Ok(0)
}

struct Emitter {
    o3: bool,
    full_warp: bool,
    uniform_loop: bool,
    software_exp2: bool,
    cta_stride: u32,
    code: Vec<I>,
    boundaries: Vec<(usize, u128)>,
    isolated: bool,
    fault_masks: usize,
    types: BTreeMap<ValueId, Type>,
    values: BTreeMap<ValueId, Words>,
    literals: BTreeMap<ValueId, u64>,
    uniform_bases: BTreeMap<ValueId, UniformReg>,
    pinned: BTreeMap<ValueId, Words>,
    args: Vec<Vec<Words>>,
    tagged: Vec<Space>,
    local: Words,
    ticks: Words,
    frame: spill::Frame,
    dests: Vec<Vec<ValueId>>,
    first_free: u8,
    occupied: u128,
    param_words: u8,
    static_base: Option<u8>,
    indirect: bool,
    shared: u32,
}

impl Emitter {
    fn new(k: &Kernel, isolated: bool, spill: bool, software_exp2: bool) -> Result<Self> {
        let mut types = BTreeMap::new();
        let mut owners = BTreeMap::new();
        let mut literals = BTreeMap::new();
        for (i, b) in k.blocks.iter().enumerate() {
            for def in b
                .args
                .iter()
                .chain(b.insts.iter().flat_map(|inst| &inst.results))
            {
                types.insert(def.id, def.ty);
                owners.insert(def.id, i);
            }
            for inst in &b.insts {
                if let Op::Special(Special::WarpSize) = inst.op {
                    literals.insert(inst.results[0].id, 32);
                }
                if let Op::Const(x) = inst.op {
                    literals.insert(inst.results[0].id, x);
                }
                if matches!(inst.op, Op::Address | Op::AddrBits | Op::Bitcast)
                    && let Some(&v) = literals.get(&inst.args[0])
                {
                    literals.insert(inst.results[0].id, v);
                }
            }
        }
        // Direct dominating references in hand-written KIR keep a stable
        // location. PTX normally passes these as block arguments.
        let mut pinned = BTreeMap::new();
        let cta_stride = cta_stride(k)?;
        if cta_stride != 0 && !spill {
            return Err(unsupported("large CTA requires private dispatch"));
        }
        let mut next = FIRST
            + if cta_stride != 0 {
                4
            } else if spill {
                2
            } else {
                0
            };
        let ticks = if isolated && uses_clock(k) {
            slots(&mut next, 2)?
        } else {
            vec![]
        };
        let local = slots(
            &mut next,
            if spill { 0 } else { k.layout.local.div_ceil(4) },
        )
        .map_err(|_| LowerError::RegisterPressure("private storage exceeds register file"))?;
        for (i, b) in k.blocks.iter().enumerate() {
            for id in b
                .insts
                .iter()
                .flat_map(|inst| inst.args.iter().copied())
                .chain(term_inputs(&b.term))
            {
                if !spill && owners[&id] != i && !pinned.contains_key(&id) {
                    pinned.insert(id, slots(&mut next, width(types[&id]))?);
                }
            }
        }
        let mut args = Vec::new();
        for b in &k.blocks {
            let mut start = next;
            let mut registers = Vec::new();
            for def in &b.args {
                if spill {
                    break;
                }
                registers.push(if let Some(p) = pinned.get(&def.id) {
                    p.clone()
                } else {
                    slots(&mut start, width(def.ty))?
                });
            }
            args.push(registers);
        }
        let params = k.layout.param.div_ceil(4);
        // The module ABI keeps pointers as arena offsets, with two hidden
        // 64-bit bases for global and constant data before launch dimensions.
        let indirect = spill
            || if isolated {
                dispatch_indirect_params(k)
            } else {
                indirect_params(k)
            };
        let arena = isolated || indirect || arena_storage(k);
        let base = if indirect { 2 } else { params };
        let words = base
            + if spill {
                6
            } else if arena {
                4
            } else {
                0
            };
        let shared = u32::try_from(
            k.shared_allocation(0)
                .ok_or_else(|| unsupported("reserved shared overlap"))?,
        )
        .map_err(|_| unsupported("shared layout too large"))?;
        let mut tagged = Vec::new();
        for inst in k.blocks.iter().flat_map(|b| &b.insts) {
            if matches!(inst.op, Op::SpaceCast)
                && let Type::Ptr(space @ (Space::Shared | Space::Local)) = types[&inst.args[0]]
                && !tagged.contains(&space)
            {
                tagged.push(space);
            }
        }
        Ok(Self {
            o3: false,
            full_warp: false,
            uniform_loop: false,
            software_exp2,
            cta_stride,
            tagged,
            code: Vec::new(),
            boundaries: Vec::new(),
            isolated,
            fault_masks: 0,
            types,
            values: BTreeMap::new(),
            literals,
            uniform_bases: BTreeMap::new(),
            pinned,
            args,
            local,
            ticks,
            frame: if spill {
                spill::Frame::plan(k)?
            } else {
                spill::Frame::default()
            },
            dests: k
                .blocks
                .iter()
                .map(|b| b.args.iter().map(|d| d.id).collect())
                .collect(),
            first_free: next,
            occupied: 0,
            param_words: words as u8,
            static_base: arena.then_some(base as u8),
            indirect,
            shared: shared.min(32768),
        })
    }

    fn emit(&mut self, inst: I) {
        self.code.push(inst);
    }
    fn mov(&mut self, dst: Reg, src: Reg) {
        debug_assert_ne!(dst, ZERO);
        if dst != src {
            self.emit(I::Mov {
                dst,
                src: Src::Reg(src),
            });
        }
    }
    fn set(&mut self, dst: Reg, imm: u32) {
        self.emit(I::MovImm32 { dst, imm });
    }
    fn temp(&mut self) -> Result<Reg> {
        let index = self.occupied.trailing_ones() as u8;
        if index >= LIMIT {
            return Err(LowerError::RegisterPressure(
                "region register pressure exceeds G13 limit",
            ));
        }
        self.occupied |= 1u128 << index;
        Ok(Reg::r32(index))
    }
    fn imm(&mut self, imm: u32) -> Result<Reg> {
        if imm == 0 {
            return Ok(ZERO);
        }
        let dst = self.temp()?;
        self.set(dst, imm);
        Ok(dst)
    }
    fn word(&mut self, op: W, a: Reg, b: Reg) -> Result<Reg> {
        let dst = self.temp()?;
        self.emit(I::Word {
            op,
            dst,
            a,
            b,
            c: a,
        });
        Ok(dst)
    }
    fn select(&mut self, a: Reg, b: Reg, c: Reg) -> Result<Reg> {
        let dst = self.temp()?;
        self.emit(I::Word {
            op: W::Select,
            dst,
            a,
            b,
            c,
        });
        Ok(dst)
    }
    fn add(&mut self, a: Reg, b: Reg) -> Result<Reg> {
        if b == ZERO {
            return Ok(a);
        }
        if a == ZERO {
            return Ok(b);
        }
        let dst = self.temp()?;
        self.emit(I::IAdd {
            dst,
            a: Src::Reg(a),
            b: Src::Reg(b),
        });
        Ok(dst)
    }
    fn mad(&mut self, a: Reg, b: Reg, c: Reg) -> Result<Reg> {
        if a == ZERO || b == ZERO {
            return Ok(c);
        }
        let dst = self.temp()?;
        self.emit(I::IMad { dst, a, b, c });
        Ok(dst)
    }
    fn sub(&mut self, a: Reg, b: Reg) -> Result<Reg> {
        let minus_one = self.imm(u32::MAX)?;
        self.mad(b, minus_one, a)
    }
    fn compare(&mut self, kind: Cmp, signed: bool, a: Reg, b: Reg) -> Result<Reg> {
        let lt = if signed { W::Slt } else { W::Ult };
        let ge = if signed { W::Sge } else { W::Uge };
        match kind {
            Cmp::Eq => self.word(W::Eq, a, b),
            Cmp::Ne => self.word(W::Ne, a, b),
            Cmp::Lt => self.word(lt, a, b),
            Cmp::Gt => self.word(lt, b, a),
            Cmp::Ge => self.word(ge, a, b),
            Cmp::Le => self.word(ge, b, a),
            _ => Err(unsupported(format!("unsupported comparison {kind:?}"))),
        }
    }

    // Snapshot one source to break a cycle. Every other move is safe once
    // its destination is no longer needed by another pending copy.
    fn copies(&mut self, mut moves: Vec<(Reg, Reg)>) {
        moves.retain(|(dst, src)| dst != src);
        while !moves.is_empty() {
            if let Some(i) = moves
                .iter()
                .position(|(dst, _)| !moves.iter().any(|(_, src)| src == dst))
            {
                let (dst, src) = moves.swap_remove(i);
                self.mov(dst, src);
            } else {
                let save = moves[0].1;
                self.mov(TMP, save);
                for (_, src) in &mut moves {
                    if *src == save {
                        *src = TMP;
                    }
                }
            }
        }
    }
    fn edge(&mut self, e: &Edge) -> Result<()> {
        let target = e.target.0;
        if self.frame.stride != 0 {
            let mut moves = Vec::new();
            for (&arg, &dst) in e.args.iter().zip(&self.dests[target]) {
                moves.extend(
                    self.frame.slots[&arg]
                        .iter()
                        .copied()
                        .zip(self.frame.slots[&dst].iter().copied())
                        .filter(|(a, b)| a != b),
                );
            }
            let saved = (1u128 << self.first_free) - 1;
            for (i, &(src, _)) in moves.iter().enumerate() {
                self.occupied = saved;
                let value = self.frame_read(src)?;
                self.frame_write(self.frame.stage + i as u32, value);
            }
            for (i, &(_, dst)) in moves.iter().enumerate() {
                self.occupied = saved;
                let value = self.frame_read(self.frame.stage + i as u32)?;
                self.frame_write(dst, value);
            }
            self.set(PC, target as u32);
            return Ok(());
        }
        let mut moves = Vec::new();
        for (&arg, dsts) in e.args.iter().zip(&self.args[target]) {
            moves.extend(dsts.iter().copied().zip(self.values[&arg].iter().copied()));
        }
        self.copies(moves);
        self.set(PC, target as u32);
        Ok(())
    }

    // Logical time for isolated dispatches. Charge one tick per issued KIR
    // instruction (including branch/return), batching increments between reads.
    fn tick(&mut self, n: usize) -> Result<()> {
        if self.ticks.is_empty() {
            return Ok(());
        }
        let saved = self.occupied;
        let delta = self.imm(n as u32)?;
        let sum = self.wide(Alu::Add, &[self.ticks.clone(), vec![delta, ZERO]])?;
        self.mov(self.ticks[0], sum[0]);
        self.mov(self.ticks[1], sum[1]);
        self.occupied = saved;
        Ok(())
    }

    fn block(
        &mut self,
        i: usize,
        b: &kir::ir::Block,
        compact: bool,
        structured: bool,
    ) -> Result<()> {
        self.values.clone_from(&self.pinned);
        for (arg, regs) in b.args.iter().zip(&self.args[i]) {
            self.values.insert(arg.id, regs.clone());
        }
        let indexed = if cfg!(feature = "o3-indexed")
            && self.o3
            && self.frame.stride == 0
            && self.static_base.is_none()
            && self.ticks.is_empty()
        {
            indexed::Plan::build(b, self)
        } else {
            indexed::Plan::default()
        };
        let mut last = BTreeMap::new();
        for (pos, inst) in b.insts.iter().enumerate() {
            if indexed.skip.contains(&pos) {
                continue;
            }
            if let Some(&(base, index)) = indexed.transfers.get(&pos) {
                last.insert(base, pos);
                last.insert(index, pos);
            }
            let inputs = if self.immediate_exchange(inst).is_some() {
                &inst.args[..1]
            } else {
                &inst.args
            };
            for &id in inputs {
                last.insert(id, pos);
            }
        }
        for id in term_inputs(&b.term) {
            last.insert(id, b.insts.len());
        }
        if !structured && !self.uniform_loop {
            self.set(TMP, i as u32);
            self.emit(I::Word {
                op: W::Eq,
                dst: PRED,
                a: PC,
                b: TMP,
                c: PC,
            });
            self.emit(I::Mask {
                test: PRED,
                zero: false,
            });
        }
        let runs = self.matrix_runs(b);
        let counter = Reg::r32(self.first_free);
        self.first_free += u8::from(!runs.is_empty());
        let mut charged = 0;
        for (pos, inst) in b.insts.iter().enumerate() {
            if indexed.skip.contains(&pos) {
                continue;
            }
            self.values
                .retain(|id, _| last.get(id).is_some_and(|&n| n >= pos));
            self.occupied = (1u128 << self.first_free) - 1;
            for r in self.values.values().flatten() {
                self.occupied |= 1u128 << r.index;
            }
            if !self.ticks.is_empty() && matches!(inst.op, Op::Special(_)) {
                self.tick(pos + 1 - charged)?;
                charged = pos + 1;
            }
            if self.isolated && inst.op == Op::Trap {
                self.report_fault()?;
                self.end_block();
                return Ok(());
            }
            let run = runs.get(&pos);
            if matches!(run, Some((0, _))) {
                self.set(counter, 0);
                self.emit(I::LoopHead);
                self.iteration_mask(counter, 0);
            }
            let indexed_addr = indexed.transfers.get(&pos);
            let exchange = self.immediate_exchange(inst);
            let inputs = if exchange.is_some() {
                &inst.args[..1]
            } else {
                &inst.args
            };
            let args = inputs
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    if i == 0
                        && let Some((base, _)) = indexed_addr
                    {
                        return Ok(self.values[base].clone());
                    }
                    if self.frame.stride != 0 {
                        self.reload(*id)
                    } else {
                        Ok(self.values[id].clone())
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            if let Some((idx, ids)) = run {
                self.emit(I::EndMask);
                if idx + 1 != ids.len() {
                    self.iteration_mask(counter, idx + 1);
                    continue;
                }
            }
            let start = self.code.len();
            let reserved = self.occupied;
            let index = indexed_addr
                .map(|(base, id)| (self.values[id][0], self.uniform_bases.get(base).copied()));
            let mut results = if let Some(op) = exchange {
                vec![vec![self.exchange(op, args[0][0])?], vec![self.imm(1)?]]
            } else {
                self.instruction(inst, &args, index)?
            };
            if compact && run.is_none() && self.frame.stride == 0 {
                compact::recycle(&mut self.code[start..], reserved, &mut results);
            }
            if let Some((_, ids)) = run {
                self.finish_run(counter, ids, &results[0]);
                continue;
            }
            if results.len() != inst.results.len() {
                return Err(unsupported("region result count mismatch"));
            }
            for (def, mut regs) in inst.results.iter().zip(results) {
                if regs.len() != width(def.ty) {
                    return Err(unsupported("region result width mismatch"));
                }
                if let Some(dest) = self.pinned.get(&def.id).cloned() {
                    self.copies(dest.iter().copied().zip(regs).collect());
                    regs = dest;
                }
                if self.frame.stride != 0 {
                    if let Some(slots) = self.frame.slots.get(&def.id).cloned() {
                        for (slot, src) in slots.into_iter().zip(regs) {
                            self.frame_write(slot, src);
                        }
                    }
                } else {
                    self.values.insert(def.id, regs);
                }
            }
            let mut live = (1u128 << self.first_free) - 1;
            for (id, regs) in &self.values {
                if last.get(id).is_some_and(|&n| n > pos) {
                    for r in regs {
                        live |= 1u128 << r.index;
                    }
                }
            }
            self.boundaries.push((self.code.len(), live));
        }
        self.occupied = (1u128 << self.first_free) - 1;
        for r in self.values.values().flatten() {
            self.occupied |= 1u128 << r.index;
        }
        self.first_free -= u8::from(!runs.is_empty());
        self.tick(b.insts.len() + 1 - charged)?;
        if self.uniform_loop {
            match &b.term {
                Terminator::Branch(e) => self.edge(e)?,
                Terminator::Cond { pred, yes, no } => {
                    self.mov(PRED, self.values[pred][0]);
                    self.emit(I::Mask {
                        test: PRED,
                        zero: false,
                    });
                    self.edge(yes)?;
                    self.emit(I::EndMask);
                    self.emit(I::Repeat { test: PRED });
                    self.edge(no)?;
                }
                Terminator::Return => {}
                Terminator::Unreachable => return Err(unsupported("unreachable uniform loop")),
            }
            return Ok(());
        }
        if structured {
            if let Terminator::Cond { pred, no, .. } = &b.term {
                self.emit(I::Mask {
                    test: self.values[pred][0],
                    zero: no.target.0 == i + 1,
                });
            }
            return Ok(());
        }
        match &b.term {
            Terminator::Return => self.set(PC, u32::MAX),
            Terminator::Unreachable => return Err(unsupported("unreachable region")),
            Terminator::Branch(e) => self.edge(e)?,
            Terminator::Cond { pred, yes, no } => {
                let cond = if self.frame.stride != 0 {
                    self.reload(*pred)?[0]
                } else {
                    self.values[pred][0]
                };
                self.mov(PRED, cond);
                for (e, zero) in [(yes, false), (no, true)] {
                    self.emit(I::Mask { test: PRED, zero });
                    self.edge(e)?;
                    self.emit(I::EndMask);
                }
            }
        }
        self.end_block();
        Ok(())
    }

    fn end_block(&mut self) {
        for _ in 0..=self.fault_masks {
            self.emit(I::EndMask);
        }
        self.fault_masks = 0;
    }

    fn report_fault(&mut self) -> Result<()> {
        // Constant base -8 is separate from the wide-atomic lock (-4).
        // Atomic OR makes the failure sticky across all lanes and groups.
        let saved = self.occupied;
        let low = self.imm(0u32.wrapping_sub(8))?;
        let high = self.imm(u32::MAX)?;
        self.device_address(&[low, high], true)?;
        let one = self.imm(1)?;
        self.emit(I::Atomic {
            op: crate::AtomicOp::Or,
            address: Reg::r64(BASE.index),
            src: one,
            dst: TMP,
        });
        self.emit(I::Wait { slot: 0 });
        self.set(PC, u32::MAX);
        self.occupied = saved;
        Ok(())
    }
}

fn slots(start: &mut u8, n: usize) -> Result<Words> {
    let end = usize::from(*start) + n;
    if end > usize::from(LIMIT) {
        return Err(LowerError::RegisterPressure(
            "region block arguments exceed register limit",
        ));
    }
    let regs = (*start..end as u8).map(Reg::r32).collect();
    *start = end as u8;
    Ok(regs)
}

impl Emitter {
    fn uniform(&mut self, word: u8) -> Result<Reg> {
        let dst = self.temp()?;
        self.emit(I::Mov {
            dst,
            src: Src::Uniform(UniformReg(word)),
        });
        Ok(dst)
    }

    fn register_pair(&mut self) -> Result<Reg> {
        let start = (FIRST..LIMIT - 1)
            .step_by(2)
            .find(|n| self.occupied & (3u128 << n) == 0)
            .ok_or_else(|| unsupported("no aligned register pair"))?;
        self.occupied |= 3u128 << start;
        Ok(Reg::r64(start))
    }

    /// PTX inc/dec use an inclusive wrap limit. Retry failed CAS lanes only.
    fn atomic_retry(&mut self, address: Reg, limit: Reg, kind: kir::ir::Atomic) -> Result<Reg> {
        let pair = self.register_pair()?;
        let expected = Reg::r32(pair.index + 1);
        let old = self.temp()?;
        let retry = self.imm(1)?;
        let one = self.imm(1)?;
        self.set(old, 0);
        self.emit(I::LoopHead);
        self.emit(I::Mask {
            test: retry,
            zero: false,
        });
        self.mov(expected, old);
        let next = if kind == kir::ir::Atomic::Add {
            // Global f32 addition flushes subnormals. Compare the old
            // representation as integer bits, including signed zero and NaN.
            let dst = self.temp()?;
            self.emit(I::FAdd {
                dst,
                a: old,
                b: limit,
            });
            dst
        } else if kind == kir::ir::Atomic::Dec {
            let exceeds = self.word(W::Ult, limit, old)?;
            let empty = self.word(W::Eq, old, ZERO)?;
            let wrap = self.word(W::Or, empty, exceeds)?;
            let prev = self.sub(old, one)?;
            self.select(wrap, limit, prev)?
        } else {
            let wrap = self.word(W::Uge, old, limit)?;
            let next = self.add(old, one)?;
            self.select(wrap, ZERO, next)?
        };
        self.mov(Reg::r32(pair.index), next);
        self.emit(I::Atomic {
            op: crate::AtomicOp::CompareExchange,
            dst: old,
            address,
            src: pair,
        });
        self.emit(I::Wait { slot: 0 });
        self.emit(I::Word {
            op: W::Ne,
            dst: retry,
            a: old,
            b: expected,
            c: old,
        });
        self.emit(I::EndMask);
        self.emit(I::Repeat { test: retry });
        Ok(old)
    }

    /// Small PTX private arrays stay in per-lane registers. Select the
    /// addressed word dynamically and preserve adjacent subword stores.
    fn private_access(&mut self, addr: Reg, bits: u32, store: Option<&Words>) -> Result<Words> {
        let two = self.imm(2)?;
        let first = self.word(W::Shr, addr, two)?;
        let shift = if bits < 32 {
            let three = self.imm(3)?;
            let byte = self.word(W::And, addr, three)?;
            self.word(W::Shl, byte, three)?
        } else {
            ZERO
        };
        let saved = self.occupied;
        let mut result = Vec::new();
        for n in 0..bits.div_ceil(32) as usize {
            let delta = self.imm(n as u32)?;
            let index = self.add(first, delta)?;
            let value = self.temp()?;
            self.set(value, 0);
            let scratch = self.occupied;
            for i in 0..self.local.len() {
                let slot = self.local[i];
                let pos = self.imm(i as u32)?;
                let hit = self.word(W::Eq, index, pos)?;
                let (dst, src) = if let Some(words) = store {
                    let src = if bits < 32 {
                        let len = self.imm(bits)?;
                        self.field(
                            Alu::Bfi,
                            &[vec![words[n]], vec![slot], vec![shift], vec![len]],
                        )?
                    } else {
                        words[n]
                    };
                    (slot, src)
                } else {
                    (value, slot)
                };
                self.emit(I::Word {
                    op: W::Select,
                    dst,
                    a: hit,
                    b: src,
                    c: dst,
                });
                self.occupied = scratch;
            }
            if store.is_none() {
                let value = if bits < 32 {
                    let raw = self.word(W::Shr, value, shift)?;
                    self.extend(raw, bits, false)?
                } else {
                    value
                };
                result.push(value);
            }
            self.keep(saved, &result);
        }
        Ok(result)
    }

    fn device_address(&mut self, addr: &[Reg], constant: bool) -> Result<()> {
        if let Some(slot) = self.static_base {
            let slot = slot + if constant { 2 } else { 0 };
            return self.address_from_uniform(addr, slot);
        } else if constant {
            return Err(unsupported("constant access without module storage"));
        } else {
            self.mov(BASE, addr[0]);
            self.mov(HIGH, addr[1]);
        }
        Ok(())
    }

    fn address_from_uniform(&mut self, addr: &[Reg], slot: u8) -> Result<()> {
        let base = vec![self.uniform(slot)?, self.uniform(slot + 1)?];
        let full = self.wide(Alu::Add, &[base, addr.to_vec()])?;
        self.mov(BASE, full[0]);
        self.mov(HIGH, full[1]);
        Ok(())
    }

    fn special(&mut self, s: Special) -> Result<Reg> {
        let sr = match s {
            Special::NctaidX => return self.uniform(self.param_words + 3),
            Special::NctaidY => return self.uniform(self.param_words + 4),
            Special::NctaidZ => return self.uniform(self.param_words + 5),
            Special::NtidX => return self.uniform(self.param_words),
            Special::NtidY => return self.uniform(self.param_words + 1),
            Special::NtidZ => return self.uniform(self.param_words + 2),
            Special::WarpSize => return self.imm(32),
            Special::TidX => SysReg::ThreadPosInThreadgroupX,
            Special::TidY => SysReg::ThreadPosInThreadgroupY,
            Special::TidZ => SysReg::ThreadPosInThreadgroupZ,
            Special::CtaidX => SysReg::ThreadgroupPosX,
            Special::CtaidY => SysReg::ThreadgroupPosY,
            Special::CtaidZ => SysReg::ThreadgroupPosZ,
            Special::LaneMaskEq
            | Special::LaneMaskLt
            | Special::LaneMaskLe
            | Special::LaneMaskGe
            | Special::LaneMaskGt => {
                let lane = self.special(Special::LaneId)?;
                let one = self.imm(1)?;
                let bit = self.word(W::Shl, one, lane)?;
                if s == Special::LaneMaskEq {
                    return Ok(bit);
                }
                let lt = self.sub(bit, one)?;
                let mask = if matches!(s, Special::LaneMaskLe | Special::LaneMaskGt) {
                    self.word(W::Or, lt, bit)?
                } else {
                    lt
                };
                return if matches!(s, Special::LaneMaskGe | Special::LaneMaskGt) {
                    self.word(W::Not, mask, mask)
                } else {
                    Ok(mask)
                };
            }
            Special::ReservedShared1 => return self.imm(kir::ir::RESERVED_SHARED_1 as u32),
            Special::LaneId => SysReg::ThreadIndexInSimdgroup,
            _ => return Err(unsupported(format!("region special {s:?}"))),
        };
        // GET_SR has a short destination. Use the reserved low scratch.
        let dst = self.temp()?;
        self.emit(I::GetSr { dst: TMP, sr });
        self.mov(dst, TMP);
        Ok(dst)
    }

    fn instruction(
        &mut self,
        inst: &Inst,
        args: &[Words],
        index: Option<(Reg, Option<UniformReg>)>,
    ) -> Result<Vec<Words>> {
        // The isolated ABI owns a private allocation for one device and
        // synchronizes before host readback. Its entire set of concurrent
        // observers fits in GPU scope. Never do this for external mappings.
        let mut private_inst;
        let inst = if self.isolated {
            private_inst = inst.clone();
            match &mut private_inst.op {
                Op::Load(m) | Op::Store(m) | Op::Atomic { memory: m, .. } | Op::Fence(m)
                    if m.scope == Scope::Sys =>
                {
                    m.scope = Scope::Gpu
                }
                _ => {}
            }
            &private_inst
        } else {
            inst
        };
        let input = inst.args.first().map(|id| self.types[id]);
        let mem = match inst.op {
            Op::Load(mem) | Op::Store(mem) | Op::Atomic { memory: mem, .. } => mem,
            _ => return self.typed_instruction(inst, args, input, None),
        };
        let mut ordered = inst.clone();
        let scoped = matches!(mem.scope, Scope::Cta | Scope::Gpu);
        // Preserve each volatile transaction and wait for device visibility
        // on both sides. The region emitter never merges or forwards these.
        let volatile = scoped
            && mem.order == Ordering::Volatile
            && matches!(input, Some(Type::Ptr(Space::Global | Space::Generic)))
            && matches!(inst.op, Op::Load(_) | Op::Store(_));
        let acquire =
            volatile || scoped && matches!(mem.order, Ordering::Acquire | Ordering::AcqRel);
        let release =
            volatile || scoped && matches!(mem.order, Ordering::Release | Ordering::AcqRel);
        let scope = if mem.scope == Scope::Cta && self.cta_stride == 0 {
            crate::BarrierScope::Threadgroup
        } else {
            crate::BarrierScope::Device
        };
        if acquire || release {
            match &mut ordered.op {
                Op::Load(m) | Op::Store(m) | Op::Atomic { memory: m, .. } => {
                    m.order = Ordering::Relaxed
                }
                _ => unreachable!(),
            }
        }
        if release {
            self.emit(I::MemoryBarrier { scope });
        }
        let result = if input == Some(Type::Ptr(Space::Generic)) && !self.tagged.is_empty() {
            // The interpreter uses the top three bits as the generic pointer
            // tag. Predicate the access itself, including stores and RMWs.
            let shift = self.imm(29)?;
            let tag = self.word(W::Shr, args[0][1], shift)?;
            let mut merged = Vec::new();
            for def in &inst.results {
                merged.push(
                    (0..width(def.ty))
                        .map(|_| self.temp())
                        .collect::<Result<Words>>()?,
                );
            }
            let saved = self.occupied;
            for space in self.tagged.clone().into_iter().chain([Space::Global]) {
                let code = self.imm(match space {
                    Space::Shared => 1,
                    Space::Local => 2,
                    _ => 0,
                })?;
                let hit = self.word(W::Eq, code, tag)?;
                self.emit(I::Mask {
                    test: hit,
                    zero: false,
                });
                // Generic atomic instructions can only target global or shared
                // storage. A tagged local pointer is an execution error even
                // when the same kernel legitimately uses local loads/stores.
                if space == Space::Local && matches!(ordered.op, Op::Atomic { .. }) {
                    if self.isolated {
                        self.report_fault()?;
                    } else {
                        self.emit(I::Trap);
                    }
                    self.emit(I::EndMask);
                    self.occupied = saved;
                    continue;
                }
                let mut arm = ordered.clone();
                if let Op::Atomic { memory, .. } = &mut arm.op
                    && space == Space::Shared
                {
                    memory.scope = Scope::Cta;
                }
                let values = self.typed_instruction(&arm, args, Some(Type::Ptr(space)), None)?;
                for (&dst, src) in merged.iter().flatten().zip(values.into_iter().flatten()) {
                    self.mov(dst, src);
                }
                self.emit(I::EndMask);
                self.occupied = saved;
            }
            merged
        } else {
            self.typed_instruction(&ordered, args, input, index)?
        };
        if acquire {
            self.emit(I::MemoryBarrier { scope });
        }
        Ok(result)
    }

    fn typed_instruction(
        &mut self,
        inst: &Inst,
        args: &[Words],
        input: Option<Type>,
        device_index: Option<(Reg, Option<UniformReg>)>,
    ) -> Result<Vec<Words>> {
        let out = inst.results.first().map(|d| d.ty);
        let ty = out.unwrap_or(Type::I32);
        let result = match &inst.op {
            Op::Const(v) => {
                let mut words = vec![self.imm(*v as u32)?];
                if width(ty) == 2 {
                    words.push(self.imm((v >> 32) as u32)?);
                }
                words
            }
            Op::Special(
                s @ (Special::Clock
                | Special::ClockHi
                | Special::Clock64
                | Special::GlobalTimer
                | Special::GlobalTimerHi
                | Special::GlobalTimerLo),
            ) if !self.ticks.is_empty() => {
                let mut out = Vec::new();
                let start = usize::from(matches!(s, Special::ClockHi | Special::GlobalTimerHi));
                for idx in start..start + width(ty) {
                    let r = self.temp()?;
                    self.mov(r, self.ticks[idx]);
                    out.push(r);
                }
                out
            }
            Op::Special(s) => vec![self.special(*s)?],
            Op::Undef => vec![ZERO; width(ty)],
            Op::Address | Op::AddrBits => {
                let mut regs = args[0].clone();
                regs.resize(width(ty), ZERO);
                regs
            }
            Op::SpaceCast if matches!(input, Some(Type::Ptr(Space::Shared | Space::Local))) => {
                let tag = self.imm(if input == Some(Type::Ptr(Space::Shared)) {
                    1 << 29
                } else {
                    2 << 29
                })?;
                vec![args[0][0], self.word(W::Or, args[0][1], tag)?]
            }
            Op::SpaceCast if matches!(ty, Type::Ptr(Space::Shared | Space::Local)) => {
                let mask = self.imm((1 << 29) - 1)?;
                vec![args[0][0], self.word(W::And, args[0][1], mask)?]
            }
            Op::SpaceCast
                if matches!(
                    (input, ty),
                    (Some(Type::Ptr(Space::Global)), Type::Ptr(Space::Generic))
                        | (Some(Type::Ptr(Space::Generic)), Type::Ptr(Space::Global))
                ) =>
            {
                args[0].clone()
            }
            Op::Convert {
                integral: false,
                float,
                ..
            } if input == Some(Type::Scalar(Scalar::F32))
                && input == out
                && float.sat
                && !float.ftz =>
            {
                vec![self.saturate_single(args[0][0])?]
            }
            Op::Alu {
                kind: Alu::Add,
                float,
                ..
            } if ty == Type::Scalar(Scalar::F32)
                && float.round == kir::ir::Rounding::Rz
                && !float.ftz
                && !float.sat =>
            {
                vec![self.add_rz(args[0][0], args[1][0])?]
            }
            Op::Alu {
                kind: Alu::Fma,
                float:
                    Float {
                        round: kir::ir::Rounding::Rm,
                        ftz: false,
                        sat: false,
                    },
                ..
            } if ty == Type::Scalar(Scalar::F32) => {
                vec![self.fma_down(args[0][0], args[1][0], args[2][0])?]
            }
            Op::Alu {
                kind: Alu::Div,
                float:
                    Float {
                        round: kir::ir::Rounding::Rne,
                        ftz: true,
                        sat: false,
                    },
                ..
            } if ty == Type::Scalar(Scalar::F64) => {
                let saved = self.occupied;
                let a = self.flush_double(&args[0])?;
                let b = self.flush_double(&args[1])?;
                self.keep(saved, &[a[0], a[1], b[0], b[1]]);
                let q = self.double(Alu::Div, &[a, b])?;
                self.keep(saved, &q);
                self.flush_double(&q)?
            }
            Op::Alu {
                kind: Alu::Ex2,
                float:
                    Float {
                        round: kir::ir::Rounding::Rne,
                        ftz: true,
                        sat: false,
                    },
                ..
            } if ty == Type::Scalar(Scalar::F32) => {
                let src = self.flush_single(args[0][0])?;
                let dst = self.temp()?;
                self.emit(I::FUnary {
                    op: crate::FloatUnary::Exp2,
                    dst,
                    src,
                });
                vec![self.flush_single(dst)?]
            }
            Op::Alu {
                kind: Alu::Div,
                float,
                ..
            } if ty == Type::Scalar(Scalar::F32)
                && float.ftz
                && !float.sat
                && float.round == kir::ir::Rounding::Rne =>
            {
                let x = self.flush_single(args[0][0])?;
                let y = self.flush_single(args[1][0])?;
                let quotient = self.divide_single(x, y)?;
                vec![self.flush_single(quotient)?]
            }
            Op::Convert {
                integral: true,
                float,
                ..
            } if input == Some(Type::Scalar(Scalar::F64))
                && input == out
                && matches!(float.round, kir::ir::Rounding::Rne | kir::ir::Rounding::Rz)
                && !float.ftz
                && !float.sat =>
            {
                self.round_integral_double(&args[0], float.round == kir::ir::Rounding::Rne)?
            }
            Op::Convert {
                integral: false,
                to_signed: true,
                float,
                ..
            } if input == Some(Type::Scalar(Scalar::F64))
                && ty == Type::I64
                && float.round == kir::ir::Rounding::Rz
                && !float.ftz
                && !float.sat =>
            {
                self.truncate_signed_double(&args[0])?
            }
            Op::Convert {
                to_signed: false,
                integral: false,
                float,
                ..
            } if float.round == kir::ir::Rounding::Rz
                && !float.ftz
                && matches!(input, Some(Type::Scalar(Scalar::F32 | Scalar::F64)))
                && (ty == Type::I64
                    || (ty == Type::I32 && input == Some(Type::Scalar(Scalar::F64)))) =>
            {
                let x = if args[0].len() == 1 {
                    self.widen_single(args[0][0])?
                } else {
                    args[0].clone()
                };
                self.truncate_unsigned(&x, if ty == Type::I64 { 64 } else { 32 })?
            }
            Op::Convert {
                to_signed,
                integral: false,
                float,
                ..
            } if input == Some(Type::Scalar(Scalar::F32))
                && matches!(ty,Type::Scalar(t) if t.is_int() && t.bits()<=32) =>
            {
                let Type::Scalar(t) = ty else { unreachable!() };
                vec![self.single_to_integer(args[0][0], t.bits(), *to_signed, *float)?]
            }
            Op::Convert {
                integral: true,
                float,
                ..
            } if !float.sat && input == Some(Type::Scalar(Scalar::F32)) && input == out => {
                vec![self.round_integral(args[0][0], *float)?]
            }
            Op::Convert {
                from_signed, float, ..
            } if *float == Float::default()
                && matches!(input,Some(Type::Scalar(s)) if s.is_int())
                && matches!(ty,Type::Scalar(t) if t.is_int()) =>
            {
                let (Some(Type::Scalar(src)), Type::Scalar(dst)) = (input, ty) else {
                    unreachable!()
                };
                self.int_cast(src, dst, *from_signed, &args[0])?
            }
            Op::Convert {
                from_signed,
                integral: false,
                float,
                ..
            } if *float == Float::default() => match (input, ty) {
                (Some(Type::Scalar(s)), Type::Scalar(dst @ (Scalar::F32 | Scalar::F64)))
                    if s.is_int() && s.bits() <= 32 =>
                {
                    self.integer_to_float(args[0][0], s.bits(), *from_signed, dst)?
                }
                (Some(Type::I64), Type::Scalar(dst @ (Scalar::F32 | Scalar::F64))) => {
                    self.wide_to_float(&args[0], *from_signed, dst == Scalar::F32)?
                }
                (Some(Type::Scalar(Scalar::F16)), Type::Scalar(Scalar::F32)) => {
                    vec![self.widen_half(args[0][0])?]
                }
                (Some(Type::Scalar(Scalar::F32)), Type::Scalar(Scalar::F16)) => {
                    vec![self.narrow_half(args[0][0])?]
                }
                (Some(Type::Scalar(Scalar::F64)), Type::Scalar(Scalar::F32)) => {
                    vec![self.narrow_double(&args[0])?]
                }
                (Some(Type::Scalar(Scalar::F32)), Type::Scalar(Scalar::F64)) => {
                    self.widen_single(args[0][0])?
                }
                _ => return Err(unsupported(format!("region convert {input:?} to {ty:?}"))),
            },
            Op::Cmp {
                kind, ftz: false, ..
            } if input == Some(Type::Scalar(Scalar::F64)) => {
                vec![self.compare_double(*kind, &args[0], &args[1])?]
            }
            Op::Cmp { kind, ftz, .. } if input == Some(Type::Scalar(Scalar::F32)) => {
                vec![self.compare_float(*kind, *ftz, args[0][0], args[1][0])?]
            }
            Op::Alu { kind, float, .. }
                if ty == Type::Scalar(Scalar::F64)
                    && !float.sat
                    && !float.ftz
                    && matches!(float.round, kir::ir::Rounding::Rm | kir::ir::Rounding::Rp) =>
            {
                self.directed_double(*kind, args, float.round)?
            }
            Op::Matrix(op, m) => {
                let frag = self.matrix(*op, *m, input, args)?;
                if out.is_none() {
                    return Ok(vec![]);
                }
                frag
            }
            Op::Tf32(kir::ir::Rounding::Rna) => {
                let x = args[0][0];
                let mag = self.imm(0x7fff_ffff)?;
                let abs = self.word(W::And, x, mag)?;
                let inf = self.imm(0x7f80_0000)?;
                let nan = self.word(W::Ult, inf, abs)?;
                let bias = self.imm(0x1000)?;
                let rounded = self.add(x, bias)?;
                let clear = self.imm(0xffff_e000)?;
                let result = self.word(W::And, rounded, clear)?;
                let qnan = self.imm(0x7fc0_0000)?;
                vec![self.select(nan, qnan, result)?]
            }
            Op::Bitcast => args[0].clone(),
            Op::Pack if !word_aligned(ty) => {
                let Type::Vector(_, s) = ty else {
                    return Err(unsupported("subword fragment"));
                };
                let bits = s.bits();
                let mut packed = Vec::new();
                for chunk in args.chunks((32 / bits) as usize) {
                    let mut acc = self.extend(chunk[0][0], bits, false)?;
                    for (i, word) in chunk.iter().enumerate().skip(1) {
                        let shift = self.imm(i as u32 * bits)?;
                        let lane = self.extend(word[0], bits, false)?;
                        let part = self.word(W::Shl, lane, shift)?;
                        acc = self.word(W::Or, acc, part)?;
                    }
                    packed.push(acc);
                }
                packed
            }
            Op::Extract(index) if !word_aligned(ty) => {
                let Type::Scalar(s) = ty else { unreachable!() };
                let start = u32::from(*index) * s.bits();
                let shift = self.imm(start % 32)?;
                let word = self.word(W::Shr, args[0][(start / 32) as usize], shift)?;
                vec![self.extend(word, s.bits(), false)?]
            }
            Op::Pack if word_aligned(ty) => args.iter().flatten().copied().collect(),
            Op::Extract(index) if word_aligned(ty) => {
                let n = width(ty);
                let start = usize::from(*index) * n;
                args[0][start..start + n].to_vec()
            }
            Op::Cmp {
                kind,
                signed,
                ftz: false,
            } if input == Some(Type::I64) => {
                vec![self.compare_wide(*kind, *signed, &args[0], &args[1])?]
            }
            Op::Alu {
                kind: kind @ (Alu::Div | Alu::Rem),
                signed,
                float,
                ..
            } if *float == Float::default() && matches!(ty,Type::Scalar(s) if s.is_int()) => {
                if ty == Type::I64 {
                    self.divide_wide(*kind, *signed, &args[0], &args[1])?
                } else {
                    let known = self.literals.get(&inst.args[1]).map(|v| *v as u32);
                    vec![self.divide(*kind, ty, *signed, args[0][0], args[1][0], known)?]
                }
            }
            Op::Cmp {
                kind,
                signed,
                ftz: false,
            } if matches!(
                input,
                Some(Type::I32 | Type::PRED | Type::Scalar(Scalar::I8 | Scalar::I16))
            ) =>
            {
                let bits = match input {
                    Some(Type::Scalar(s)) => s.bits(),
                    _ => unreachable!(),
                };
                let a = self.extend(args[0][0], bits, *signed)?;
                let b = self.extend(args[1][0], bits, *signed)?;
                vec![self.compare(*kind, *signed, a, b)?]
            }
            Op::Select => args[1]
                .iter()
                .zip(&args[2])
                .map(|(&a, &b)| self.select(args[0][0], a, b))
                .collect::<Result<_>>()?,
            Op::Alu { kind: Alu::Mul, .. }
                if cfg!(feature = "o3-immediates")
                    && self.o3
                    && ty == Type::I64
                    && self
                        .literals
                        .get(&inst.args[1])
                        .is_some_and(|&n| n.is_power_of_two() && (2..=1 << 31).contains(&n)) =>
            {
                // Multiplying by 2^s transfers exactly the top s low-word
                // bits into the high word, including for negative inputs.
                let shift = self.literals[&inst.args[1]].trailing_zeros();
                let count = self.imm(32 - shift)?;
                let carry = self.word(W::Shr, args[0][0], count)?;
                vec![
                    self.mad(args[0][0], args[1][0], ZERO)?,
                    self.mad(args[0][1], args[1][0], carry)?,
                ]
            }
            Op::Alu {
                kind,
                signed,
                float,
                ..
            } if *float == Float::default() => self.alu(*kind, *signed, ty, input, args)?,
            Op::Match { all } => return self.match_lanes(*all, &args[0], args[1][0]),
            // KIR's environment words default to zero in the standalone ABI.
            Op::EnvReg(_) => vec![ZERO],
            // Bounded backoff for a timing hint. The loop count scales
            // with duration, without assuming a fixed GPU clock or adding
            // synchronization. Inactive lanes keep their outer mask.
            Op::NanoSleep => {
                let cap = self.imm(1024)?;
                let duration = self.word(W::MinU, args[0][0], cap)?;
                let bias = self.imm(31)?;
                let total = self.add(duration, bias)?;
                let n = self.imm(5)?;
                let count = self.word(W::Shr, total, n)?;
                let one = self.imm(1)?;
                self.emit(I::LoopHead);
                let dec = self.word(W::MinU, count, one)?;
                let next = self.sub(count, dec)?;
                self.mov(count, next);
                self.emit(I::Repeat { test: count });
                return Ok(vec![]);
            }
            Op::AsyncCopy { bytes, source } => {
                use kir::ir::CopySource;
                // Complete eagerly. Well-synchronized PTX cannot observe
                // the destination until its group has been waited on.
                // Device-backed CTA tiles already reserve the destination
                // in the arena. Only local stores need threadgroup memory.
                if self.cta_stride == 0 {
                    self.shared = self.shared.max(32768);
                }
                self.device_address(&args[1], false)?;
                let n = u32::from(*bytes);
                let full = *source == CopySource::Full
                    || (*source == CopySource::Size
                        && self.literals.get(&inst.args[2]) == Some(&u64::from(n)));
                let (format, shift, stride) = if full {
                    (MemFormat::U32, 2, 4)
                } else {
                    (MemFormat::U8, 0, 1)
                };
                let saved = self.occupied;
                for i in 0..n / stride {
                    let index = self.imm(i)?;
                    let offset = self.imm(i * stride)?;
                    let dest = self.add(args[0][0], offset)?;
                    let value = self.temp()?;
                    if !full {
                        self.set(value, 0);
                        let enabled = match source {
                            CopySource::Size => self.word(W::Ult, index, args[2][0])?,
                            CopySource::Ignore => self.word(W::Eq, args[2][0], ZERO)?,
                            CopySource::Full => unreachable!(),
                        };
                        self.emit(I::Mask {
                            test: enabled,
                            zero: false,
                        });
                    }
                    self.emit(I::DeviceLoad {
                        dst: value,
                        base: BaseAddr::RegPair(BASE.index),
                        index,
                        shift,
                        format,
                        scoreboard: 0,
                    });
                    self.emit(I::Wait { slot: 0 });
                    if !full {
                        self.emit(I::EndMask);
                    }
                    if self.cta_stride != 0 {
                        let amount = self.imm(shift as u32)?;
                        let index = self.word(W::Shr, dest, amount)?;
                        self.emit(I::DeviceStore {
                            src: value,
                            base: BaseAddr::RegPair(FIRST + 2),
                            index,
                            shift,
                            format,
                            scoreboard: 0,
                        });
                    } else {
                        self.emit(I::LocalStore {
                            src: value,
                            offset: dest,
                            format,
                        });
                    }
                    self.emit(I::Wait { slot: 0 });
                    self.occupied = saved;
                }
                return Ok(vec![]);
            }
            Op::AsyncCommit | Op::AsyncWait(_) => {
                self.emit(I::Wait { slot: 0 });
                if matches!(inst.op, Op::AsyncWait(_)) {
                    self.emit(I::MemoryBarrier {
                        scope: if self.cta_stride != 0 {
                            crate::BarrierScope::Device
                        } else {
                            crate::BarrierScope::Threadgroup
                        },
                    });
                }
                return Ok(vec![]);
            }
            Op::SurfaceAddress(n) => self.surface_address(*n, args)?,
            Op::Sample(kind) => self.sample(*kind, args)?,
            Op::Shuffle(mode) => return self.shuffle(*mode, inst, args),
            Op::Vote(kind) => vec![self.vote(*kind, args[0][0], args[1][0])?],
            Op::ActiveMask => vec![self.active_mask()?],
            Op::Redux { kind, signed } if ty == Type::I32 => {
                vec![self.reduce(*kind, *signed, args[0][0], args[1][0])?]
            }
            Op::Trap => {
                self.emit(I::Trap);
                return Ok(vec![]);
            }
            Op::WarpBarrier => {
                self.emit(I::WarpSync { mask: args[0][0] });
                return Ok(vec![]);
            }
            Op::Barrier {
                kind,
                counted: false,
                ..
            } if self.literals.get(&inst.args[0]) == Some(&0) && inst.args.len() == 2 => {
                use crate::AtomicOp;
                use kir::ir::Barrier;
                let (op, initial) = match kind {
                    Barrier::Popc => (AtomicOp::Add, ZERO),
                    Barrier::And => (AtomicOp::And, self.imm(1)?),
                    Barrier::Or => (AtomicOp::Or, ZERO),
                    _ => return Err(unsupported("invalid reduction barrier")),
                };
                let address = self.imm(kir::ir::BARRIER_WORD as u32)?;
                let dst = self.temp()?;
                // All participants initialize the word atomically so no
                // particular lane must survive. Rendezvous after reads too,
                // before a subsequent reduction can overwrite the result.
                for (op, src) in [
                    (AtomicOp::Exchange, initial),
                    (op, args[1][0]),
                    (AtomicOp::Or, ZERO),
                ] {
                    self.emit(I::Atomic {
                        op,
                        dst,
                        address,
                        src,
                    });
                    self.emit(I::Wait { slot: 0 });
                    self.emit(I::MemoryBarrier {
                        scope: if self.cta_stride != 0 {
                            crate::BarrierScope::Device
                        } else {
                            crate::BarrierScope::Threadgroup
                        },
                    });
                    self.emit(I::ThreadgroupBarrier);
                }
                vec![dst]
            }
            Op::Barrier {
                kind: kir::ir::Barrier::Sync,
                counted: false,
                ..
            } if self.literals.get(&inst.args[0]) == Some(&0) => {
                self.emit(I::MemoryBarrier {
                    scope: if self.cta_stride != 0 {
                        crate::BarrierScope::Device
                    } else {
                        crate::BarrierScope::Threadgroup
                    },
                });
                self.emit(I::ThreadgroupBarrier);
                return Ok(vec![]);
            }
            Op::Fence(mem)
                if matches!(mem.scope, Scope::Gpu | Scope::Cta)
                    && matches!(mem.order, Ordering::Sc | Ordering::AcqRel) =>
            {
                let scope = if mem.scope == Scope::Gpu {
                    crate::BarrierScope::Device
                } else {
                    crate::BarrierScope::Threadgroup
                };
                self.emit(I::MemoryBarrier { scope });
                if self.isolated && mem.order == Ordering::Sc {
                    // Establish a total order with one common RMW location
                    // for all SC fences. Keep the token zero on every replay.
                    let low = self.imm(0u32.wrapping_sub(12))?;
                    let high = self.imm(u32::MAX)?;
                    self.device_address(&[low, high], true)?;
                    self.emit(I::Atomic {
                        op: crate::AtomicOp::Exchange,
                        address: Reg::r64(BASE.index),
                        src: ZERO,
                        dst: TMP,
                    });
                    self.emit(I::Wait { slot: 0 });
                    self.emit(I::MemoryBarrier { scope });
                }
                return Ok(vec![]);
            }
            Op::Atomic {
                kind: kir::ir::Atomic::Add,
                memory,
                ..
            } if memory.order == Ordering::Relaxed
                && matches!(
                    self.types[&inst.args[1]],
                    Type::I64 | Type::Scalar(Scalar::F64)
                ) =>
            {
                let shared = match (input, memory.scope) {
                    (Some(Type::Ptr(Space::Global | Space::Generic)), Scope::Gpu | Scope::Cta) => {
                        false
                    }
                    (Some(Type::Ptr(Space::Shared)), Scope::Cta) if self.cta_stride == 0 => true,
                    _ => return Err(unsupported("unsupported wide atomic scope")),
                };
                let old =
                    self.wide_atomic_add(args, shared, self.types[&inst.args[1]] != Type::I64)?;
                if out.is_none() {
                    return Ok(vec![]);
                }
                old
            }
            Op::Atomic {
                kind,
                signed,
                memory,
            } if memory.order == Ordering::Relaxed
                && (self.types[&inst.args[1]] == Type::I32
                    || (*kind == kir::ir::Atomic::Add
                        && self.types[&inst.args[1]] == Type::Scalar(Scalar::F32)
                        && matches!(input, Some(Type::Ptr(Space::Global | Space::Generic))))) =>
            {
                use crate::AtomicOp as A;
                use kir::ir::Atomic as K;
                let op = match kind {
                    K::Add => A::Add,
                    K::Exch => A::Exchange,
                    K::Cas | K::Inc | K::Dec => A::CompareExchange,
                    K::And => A::And,
                    K::Or => A::Or,
                    K::Xor => A::Xor,
                    K::Min if *signed => A::MinS,
                    K::Max if *signed => A::MaxS,
                    K::Min => A::MinU,
                    K::Max => A::MaxU,
                };
                let address = match (input, memory.scope) {
                    (Some(Type::Ptr(Space::Global | Space::Generic)), Scope::Gpu | Scope::Cta) => {
                        self.device_address(&args[0], false)?;
                        Reg::r64(BASE.index)
                    }
                    (Some(Type::Ptr(Space::Shared)), Scope::Cta) if self.cta_stride != 0 => {
                        let ptr = self.wide(
                            Alu::Add,
                            &[
                                vec![Reg::r32(FIRST + 2), Reg::r32(FIRST + 3)],
                                vec![args[0][0], ZERO],
                            ],
                        )?;
                        self.mov(BASE, ptr[0]);
                        self.mov(HIGH, ptr[1]);
                        Reg::r64(BASE.index)
                    }
                    (Some(Type::Ptr(Space::Shared)), Scope::Cta) => {
                        self.shared = self.shared.max(32768);
                        args[0][0]
                    }
                    _ => return Err(unsupported(format!("atomic {input:?} {:?}", memory.scope))),
                };
                let dst = if matches!(kind, K::Inc | K::Dec)
                    || self.types[&inst.args[1]] == Type::Scalar(Scalar::F32)
                {
                    self.atomic_retry(address, args[1][0], *kind)?
                } else {
                    let src = if op == A::CompareExchange {
                        let pair = self.register_pair()?;
                        self.mov(Reg::r32(pair.index), args[2][0]);
                        self.mov(Reg::r32(pair.index + 1), args[1][0]);
                        pair
                    } else {
                        args[1][0]
                    };
                    let dst = self.temp()?;
                    self.emit(I::Atomic {
                        op,
                        dst,
                        address,
                        src,
                    });
                    self.emit(I::Wait { slot: 0 });
                    dst
                };
                if out.is_none() {
                    return Ok(vec![]);
                }
                vec![dst]
            }
            Op::Load(mem) | Op::Store(mem)
                if (mem.order == Ordering::Relaxed
                    || (mem.order == Ordering::Volatile
                        && input == Some(Type::Ptr(Space::Shared))))
                    && matches!(mem.scope, Scope::Gpu | Scope::Cta) =>
            {
                let access = out.unwrap_or_else(|| self.types[&inst.args[1]]);
                let bits = match access {
                    Type::Scalar(s) => s.bits(),
                    Type::Vector(n, s) => u32::from(n) * s.bits(),
                    Type::Ptr(_) => 64,
                    Type::Fragment(..) => return Err(unsupported("fragment memory access")),
                };
                let (format, shift) = match bits {
                    8 => (MemFormat::U8, 0),
                    16 => (MemFormat::U16, 1),
                    n if n.is_multiple_of(32) => (MemFormat::U32, 2),
                    _ => return Err(unsupported(format!("region memory width {access:?}"))),
                };
                match input {
                    Some(Type::Ptr(Space::Param)) if out.is_some() && !self.indirect => {
                        let off = *self
                            .literals
                            .get(&inst.args[0])
                            .ok_or_else(|| unsupported("dynamic parameter address"))?;
                        if !off.is_multiple_of(1 << shift)
                            || off / 4 + width(access) as u64
                                > u64::from(self.static_base.unwrap_or(self.param_words))
                        {
                            return Err(unsupported("invalid uniform offset"));
                        }
                        // Keep the original value for other uses. Only a
                        // direct, aligned i64 parameter can replace a base.
                        if cfg!(feature = "o3-compact")
                            && self.o3
                            && access == Type::I64
                            && off.is_multiple_of(8)
                            && self.static_base.is_none()
                        {
                            self.uniform_bases
                                .insert(inst.results[0].id, UniformReg((off / 4) as u8));
                        }
                        let mut words = (0..width(access))
                            .map(|n| self.uniform((off / 4) as u8 + n as u8))
                            .collect::<Result<Vec<_>>>()?;
                        if bits < 32 {
                            let n = self.imm((off % 4) as u32 * 8)?;
                            let raw = self.word(W::Shr, words[0], n)?;
                            words[0] = self.extend(raw, bits, false)?;
                        }
                        words
                    }
                    Some(Type::Ptr(Space::Local)) if self.frame.stride == 0 => {
                        if self.local.is_empty() {
                            return Err(unsupported("local access without storage"));
                        }
                        let result = self.private_access(args[0][0], bits, args.get(1))?;
                        if out.is_none() {
                            return Ok(vec![]);
                        }
                        result
                    }
                    Some(Type::Ptr(Space::Shared)) if self.cta_stride == 0 => {
                        // KIR records only the static prefix. External storage
                        // can follow even a nonempty prefix. Reserve the CTA
                        // limit until the caller specializes the launch size.
                        self.shared = self.shared.max(32768);
                        let mut result = Vec::new();
                        for n in 0..width(access) {
                            let delta = self.imm(n as u32 * 4)?;
                            let offset = self.add(args[0][0], delta)?;
                            if out.is_some() {
                                let dst = self.temp()?;
                                self.emit(I::LocalLoad {
                                    dst,
                                    offset,
                                    format,
                                });
                                result.push(dst);
                            } else {
                                self.emit(I::LocalStore {
                                    src: args[1][n],
                                    offset,
                                    format,
                                });
                            }
                            self.emit(I::Wait { slot: 0 });
                        }
                        if mem.order == Ordering::Volatile {
                            self.emit(I::MemoryBarrier {
                                scope: if self.cta_stride != 0 {
                                    crate::BarrierScope::Device
                                } else {
                                    crate::BarrierScope::Threadgroup
                                },
                            });
                        }
                        if out.is_none() {
                            return Ok(vec![]);
                        }
                        result
                    }
                    Some(Type::Ptr(
                        space @ (Space::Global
                        | Space::Generic
                        | Space::Const
                        | Space::Param
                        | Space::Local
                        | Space::Shared),
                    )) => {
                        if matches!(space, Space::Const | Space::Param) && out.is_none() {
                            return Err(unsupported("constant store"));
                        }
                        let mut base = BaseAddr::RegPair(BASE.index);
                        if let Some((_, Some(u))) = device_index {
                            base = BaseAddr::UniformPair(u);
                        } else if matches!(space, Space::Local | Space::Shared) {
                            let start = if space == Space::Shared {
                                FIRST + 2
                            } else {
                                FIRST
                            };
                            let ptr = self.wide(
                                Alu::Add,
                                &[
                                    vec![Reg::r32(start), Reg::r32(start + 1)],
                                    vec![args[0][0], ZERO],
                                ],
                            )?;
                            self.mov(BASE, ptr[0]);
                            self.mov(HIGH, ptr[1]);
                        } else if space == Space::Param {
                            self.address_from_uniform(&args[0], 0)?;
                        } else {
                            self.device_address(&args[0], space == Space::Const)?;
                        }
                        if cfg!(feature = "o3-pair")
                            && access == Type::Vector(2, Scalar::F32)
                            && out.is_some()
                            && let Some((index, _)) = device_index
                        {
                            let dst = self.register_pair()?;
                            self.emit(I::DeviceLoad {
                                dst,
                                base,
                                index,
                                shift,
                                format: MemFormat::U64,
                                scoreboard: 0,
                            });
                            self.emit(I::Wait { slot: 0 });
                            return Ok(vec![vec![Reg::r32(dst.index), Reg::r32(dst.index + 1)]]);
                        }
                        let mut result = Vec::new();
                        for n in 0..width(access) {
                            let index = match device_index {
                                Some((index, _)) => index,
                                None => self.imm(n as u32)?,
                            };
                            if out.is_some() {
                                let dst = self.temp()?;
                                self.emit(I::DeviceLoad {
                                    dst,
                                    base,
                                    index,
                                    shift,
                                    format,
                                    scoreboard: 0,
                                });
                                result.push(dst);
                            } else {
                                self.emit(I::DeviceStore {
                                    src: *args[1]
                                        .get(n)
                                        .ok_or_else(|| unsupported("store vector length"))?,
                                    base,
                                    index,
                                    shift,
                                    format,
                                    scoreboard: 0,
                                });
                            }
                            self.emit(I::Wait { slot: 0 });
                        }
                        if out.is_none() {
                            return Ok(vec![]);
                        }
                        result
                    }
                    _ => return Err(unsupported(format!("region memory space {input:?}"))),
                }
            }
            op => return Err(unsupported(format!("region {op:?} ({input:?} -> {out:?})"))),
        };
        Ok(vec![result])
    }

    fn alu(
        &mut self,
        kind: Alu,
        signed: bool,
        ty: Type,
        input: Option<Type>,
        args: &[Words],
    ) -> Result<Words> {
        let a = args[0][0];
        let b = args.get(1).map_or(ZERO, |v| v[0]);
        let c = args.get(2).map_or(ZERO, |v| v[0]);
        if matches!(ty, Type::Scalar(Scalar::F16) | Type::Vector(2, Scalar::F16)) {
            return Ok(vec![self.half_alu(
                kind,
                matches!(ty, Type::Vector(..)),
                args,
            )?]);
        }
        if matches!(kind, Alu::Bfind | Alu::BfindShift) {
            return Ok(vec![self.find_bit(kind, signed, &args[0])?]);
        }
        if let Some(Type::Scalar(s)) = input
            && s.is_int()
            && matches!(kind, Alu::Popc | Alu::Clz)
        {
            let count = self.bit_count(kind, &args[0], s.bits())?;
            return Ok(vec![count]);
        }
        if let Type::Scalar(s @ (Scalar::I8 | Scalar::I16)) = ty {
            return self.narrow(kind, signed, s.bits(), args);
        }
        if ty == Type::I64 {
            if matches!(kind, Alu::Shr | Alu::Shl) {
                return self.wide_shift(kind == Alu::Shl, signed, &args[0], b);
            }
            if matches!(kind, Alu::Min | Alu::Max) {
                let cmp = if kind == Alu::Min { Cmp::Lt } else { Cmp::Gt };
                let take = self.compare_wide(cmp, signed, &args[0], &args[1])?;
                return self.choose_pair(take, &args[0], &args[1]);
            }
            return self.wide(kind, args);
        }
        if ty == Type::Scalar(Scalar::F64) {
            return self.double(kind, args);
        }
        if ty == Type::Scalar(Scalar::F32) {
            let dst = self.temp()?;
            match kind {
                Alu::Min | Alu::Max | Alu::MinNan | Alu::MaxNan => {
                    return Ok(vec![self.min_max_float(kind, a, b)?]);
                }
                Alu::CopySign => {
                    let mask = self.imm(1 << 31)?;
                    let sign = self.word(W::And, a, mask)?;
                    let abs = self.imm(0x7fff_ffff)?;
                    let mag = self.word(W::And, b, abs)?;
                    return Ok(vec![self.word(W::Or, sign, mag)?]);
                }
                Alu::Ex2 if self.software_exp2 => return Ok(vec![self.polynomial_exp2(a)?]),
                Alu::Ex2 | Alu::Lg2 | Alu::Rsqrt => {
                    let op = match kind {
                        Alu::Ex2 => crate::FloatUnary::Exp2,
                        Alu::Lg2 => crate::FloatUnary::Log2,
                        _ => crate::FloatUnary::Rsqrt,
                    };
                    self.emit(I::FUnary { op, dst, src: a });
                }
                Alu::Sin | Alu::Cos => return Ok(vec![self.trig(a, kind == Alu::Cos)?]),
                Alu::Div => return Ok(vec![self.divide_single(a, b)?]),
                Alu::Sqrt => return Ok(vec![self.sqrt_single(a)?]),
                Alu::Add => self.emit(I::FAdd { dst, a, b }),
                Alu::Mul => self.emit(I::FMul { dst, a, b }),
                Alu::Abs => {
                    let mask = self.imm(0x7fff_ffff)?;
                    return Ok(vec![self.word(W::And, a, mask)?]);
                }
                Alu::Fma => self.emit(I::FFma { dst, a, b, c }),
                Alu::Neg | Alu::Sub => {
                    let sign = self.imm(1 << 31)?;
                    let neg = self.word(W::Xor, if kind == Alu::Neg { a } else { b }, sign)?;
                    if kind == Alu::Neg {
                        return Ok(vec![neg]);
                    }
                    self.emit(I::FAdd { dst, a, b: neg });
                }
                _ => return Err(unsupported(format!("region f32 {kind:?}"))),
            }
            return Ok(vec![dst]);
        }
        if !matches!(ty, Type::I32 | Type::PRED) || input != Some(ty) {
            return Err(unsupported(format!("region {ty:?} {kind:?}")));
        }
        let reg = match kind {
            Alu::Add => self.add(a, b)?,
            Alu::Sub => self.sub(a, b)?,
            Alu::Neg => self.sub(ZERO, a)?,
            Alu::Mul | Alu::Mad => self.mad(a, b, c)?,
            Alu::MulHi => self.high(a, b, signed)?,
            Alu::Bfi | Alu::BmskClamp | Alu::BmskWrap => self.field(kind, args)?,
            Alu::And => self.word(W::And, a, b)?,
            Alu::Or => self.word(W::Or, a, b)?,
            Alu::Xor => self.word(W::Xor, a, b)?,
            Alu::Not if ty == Type::PRED => self.word(W::Eq, a, ZERO)?,
            Alu::Not => self.word(W::Not, a, a)?,
            Alu::Brev => self.word(W::Reverse, a, a)?,
            Alu::Abs => {
                let neg = self.sub(ZERO, a)?;
                self.word(W::MaxS, a, neg)?
            }
            Alu::Min => self.word(if signed { W::MinS } else { W::MinU }, a, b)?,
            Alu::Max => self.word(if signed { W::MaxS } else { W::MaxU }, a, b)?,
            Alu::Shl | Alu::Shr => {
                let limit = self.imm(32)?;
                let shift = self.word(W::MinU, b, limit)?;
                self.word(
                    if kind == Alu::Shl {
                        W::Shl
                    } else if signed {
                        W::Asr
                    } else {
                        W::Shr
                    },
                    a,
                    shift,
                )?
            }
            _ => return Err(unsupported(format!("region i32 {kind:?}"))),
        };
        Ok(vec![reg])
    }

    /// High half of a 32x32 unsigned product, using four 16-bit products.
    /// Both intermediate sums fit in a word even for all-one inputs.
    fn mul_high(&mut self, a: Reg, b: Reg) -> Result<Reg> {
        let mask = self.imm(0xffff)?;
        let shift = self.imm(16)?;
        let al = self.word(W::And, a, mask)?;
        let bl = self.word(W::And, b, mask)?;
        let ah = self.word(W::Shr, a, shift)?;
        let bh = self.word(W::Shr, b, shift)?;
        let ll = self.mad(al, bl, ZERO)?;
        let carry = self.word(W::Shr, ll, shift)?;
        let left = self.mad(ah, bl, carry)?;
        let left_hi = self.word(W::Shr, left, shift)?;
        let left_lo = self.word(W::And, left, mask)?;
        let right = self.mad(al, bh, left_lo)?;
        let right_hi = self.word(W::Shr, right, shift)?;
        let cross = self.add(left_hi, right_hi)?;
        self.mad(ah, bh, cross)
    }

    fn wide(&mut self, kind: Alu, args: &[Words]) -> Result<Words> {
        let a = args[0][0];
        let ah = args[0][1];
        match kind {
            Alu::Add => {
                let lo = self.add(a, args[1][0])?;
                let carry = self.word(W::Ult, lo, a)?;
                let high = self.add(ah, args[1][1])?;
                Ok(vec![lo, self.add(high, carry)?])
            }
            Alu::Sub => {
                let lo = self.sub(a, args[1][0])?;
                let borrow = self.word(W::Ult, a, args[1][0])?;
                let high = self.sub(ah, args[1][1])?;
                Ok(vec![lo, self.sub(high, borrow)?])
            }
            Alu::Bfi => {
                let mask = self.imm(255)?;
                let start = self.word(W::And, args[2][0], mask)?;
                let len = self.word(W::And, args[3][0], mask)?;
                let all = self.imm(u32::MAX)?;
                let above = self.wide_shift(true, false, &[all, all], len)?;
                let ones = self.wide(Alu::Not, &[above])?;
                let field = self.wide_shift(true, false, &ones, start)?;
                let shifted = self.wide_shift(true, false, &args[0], start)?;
                let diff = self.wide(Alu::Xor, &[shifted, args[1].clone()])?;
                let masked = self.wide(Alu::And, &[diff, field])?;
                self.wide(Alu::Xor, &[args[1].clone(), masked])
            }
            Alu::Neg => self.wide(Alu::Sub, &[vec![ZERO, ZERO], args[0].clone()]),
            Alu::Not => Ok(vec![self.word(W::Not, a, a)?, self.word(W::Not, ah, ah)?]),
            Alu::Mad => {
                let product = self.wide(Alu::Mul, args)?;
                self.wide(Alu::Add, &[product, args[2].clone()])
            }
            Alu::Mul => {
                let b = args[1][0];
                let lo = self.mad(a, b, ZERO)?;
                let hi = self.mul_high(a, b)?;
                let hi = self.mad(ah, b, hi)?;
                Ok(vec![lo, self.mad(a, args[1][1], hi)?])
            }
            Alu::And | Alu::Or | Alu::Xor => {
                let op = match kind {
                    Alu::And => W::And,
                    Alu::Or => W::Or,
                    _ => W::Xor,
                };
                Ok(vec![
                    self.word(op, a, args[1][0])?,
                    self.word(op, ah, args[1][1])?,
                ])
            }
            _ => Err(unsupported(format!("region i64 {kind:?}"))),
        }
    }
}

fn word_aligned(ty: Type) -> bool {
    match ty {
        Type::Ptr(_) => true,
        Type::Scalar(s) | Type::Vector(_, s) | Type::Fragment(_, s) => s.bits() >= 32,
    }
}

/// Close each loop after its last back edge and all loops starting in its
/// range. If ranges cross, extending the earlier range to contain the later
/// one is safe because each lane keeps its own target PC. Lanes returning
/// to the outer header skip all extra blocks while the inner loop drains.
fn loops(k: &Kernel) -> BTreeMap<usize, usize> {
    let mut ends = BTreeMap::new();
    for (i, b) in k.blocks.iter().enumerate() {
        for e in edges(&b.term) {
            if e.target.0 <= i {
                ends.insert(e.target.0, i);
            }
        }
    }
    let mut nested = Vec::new();
    for (&start, end) in ends.iter_mut().rev() {
        while let Some(&(head, tail)) = nested.last() {
            if head > *end {
                break;
            }
            *end = (*end).max(tail);
            nested.pop();
        }
        nested.push((start, *end));
    }
    ends
}

pub(super) fn compile(k: &Kernel, config: LowerConfig) -> Result<LoweredKernel> {
    compile_frame(k, config, false, false, 0, false).map(|p| p.0)
}

impl Emitter {
    /// Clear a word-aligned prefix once per CTA. Stride in bytes by the whole
    /// 3D block, including inactive lanes of the final iteration only in the
    /// loop test. No lane enters the kernel before all stores are visible.
    fn init_shared(&mut self, bytes: u32) -> Result<()> {
        if !bytes.is_multiple_of(4) || bytes > 32_768 || self.cta_stride != 0 {
            return Err(unsupported(
                "zero_shared needs word-aligned on-chip storage",
            ));
        }
        self.shared = self.shared.max(bytes);
        self.occupied = (1u128 << FIRST) - 1;
        let mut lane = ZERO;
        let mut stride = self.imm(4)?;
        for (dim, tid) in [
            (Special::NtidZ, Special::TidZ),
            (Special::NtidY, Special::TidY),
            (Special::NtidX, Special::TidX),
        ] {
            let width = self.special(dim)?;
            let index = self.special(tid)?;
            lane = self.mad(lane, width, index)?;
            stride = self.mad(stride, width, ZERO)?;
        }
        let four = self.imm(4)?;
        let offset = self.mad(lane, four, ZERO)?;
        let end = self.imm(bytes)?;
        self.emit(I::LoopHead);
        let valid = self.word(W::Ult, offset, end)?;
        self.emit(I::Mask {
            test: valid,
            zero: false,
        });
        self.emit(I::LocalStore {
            src: ZERO,
            offset,
            format: MemFormat::U32,
        });
        self.emit(I::Wait { slot: 0 });
        let next = self.add(offset, stride)?;
        self.mov(offset, next);
        self.emit(I::EndMask);
        let more = self.word(W::Ult, offset, end)?;
        self.emit(I::Repeat { test: more });
        self.emit(I::MemoryBarrier {
            scope: crate::BarrierScope::Threadgroup,
        });
        self.emit(I::ThreadgroupBarrier);
        Ok(())
    }
}

pub(super) fn compile_frame(
    k: &Kernel,
    config: LowerConfig,
    isolated: bool,
    spill: bool,
    zero_shared: u32,
    compact: bool,
) -> Result<(LoweredKernel, u32)> {
    if cfg!(feature = "o3-loops")
        && matches!(config.opt_level, crate::OptLevel::O3 { .. })
        && !isolated
        && !spill
        && !requires_arena(k)
        && !uses_clock(k)
        && let Some(normal) = loops::normalize(k)
        && let Ok(result) = emit_frame(&normal, config, false, false, zero_shared, compact, &[])
    {
        return Ok(result);
    }
    emit_frame(k, config, isolated, spill, zero_shared, compact, &[])
}

pub(super) fn compile_bound(
    k: &Kernel,
    config: LowerConfig,
    params: &[u8],
    width: u32,
) -> Option<LoweredKernel> {
    if needs_isolation(k) || requires_arena(k) || !needs_regions(k) || cta_stride(k).ok()? != 0 {
        return None;
    }
    let (special, full) = launch::specialize(k, params, width)?;
    emit_frame(&special, config, false, false, 0, false, &full)
        .ok()
        .map(|r| r.0)
}

fn emit_frame(
    k: &Kernel,
    config: LowerConfig,
    isolated: bool,
    spill: bool,
    zero_shared: u32,
    compact: bool,
    full: &[bool],
) -> Result<(LoweredKernel, u32)> {
    let uniform_loop = !full.is_empty() && launch::uniform_loop(k);
    let version = if cfg!(feature = "o3-stream")
        && !uniform_loop
        && !isolated
        && !spill
        && matches!(
            config.opt_level,
            crate::OptLevel::O3 {
                scoreboard: crate::ScoreboardPolicy::BatchSlotZero,
                ..
            }
        )
        && !uses_clock(k)
        && !requires_arena(k)
    {
        stream::version(k, None)
    } else {
        None
    };
    let k = version.as_ref().unwrap_or(k);
    let structured = if cfg!(feature = "o3-structured") && !full.is_empty() {
        launch::structured(k)
    } else {
        None
    };
    let k = structured.as_ref().unwrap_or(k);
    let software_exp2 = match config.opt_level {
        crate::OptLevel::O3 { fp_policy, .. } => fp_policy == crate::FpPolicy::StrictExp2,
        crate::OptLevel::Custom(tune) => tune.fp_policy == crate::FpPolicy::StrictExp2,
        _ => false,
    };
    let mut e = Emitter::new(k, isolated, spill, software_exp2)?;
    e.uniform_loop = uniform_loop;
    e.o3 = matches!(config.opt_level, crate::OptLevel::O3 { .. });
    let loops = loops(k);
    let mut stack = Vec::new();
    if zero_shared != 0 {
        e.set(ZERO, 0);
        e.init_shared(zero_shared)?;
    }
    for i in 0..e.local.len() {
        e.set(e.local[i], 0);
    }
    for r in e.ticks.clone() {
        e.set(r, 0);
    }
    if structured.is_none() && !uniform_loop {
        e.set(PC, 0);
    }
    e.set(ZERO, 0);
    if spill {
        e.init_frame()?;
    }
    let mut joins = Vec::new();
    for (i, b) in k.blocks.iter().enumerate() {
        if structured.is_some() {
            while joins.last() == Some(&i) {
                joins.pop();
                e.emit(I::EndMask);
            }
            if let Terminator::Cond { yes, no, .. } = &b.term {
                joins.push(yes.target.0.max(no.target.0));
            }
        }
        if let Some(&end) = loops.get(&i) {
            if !uniform_loop {
                stack.push((i, end));
            }
            e.emit(I::LoopHead);
        }
        e.full_warp = full.get(i).copied().unwrap_or(false);
        e.block(i, b, compact, structured.is_some())?;
        while let Some(&(head, end)) = stack.last()
            && end == i
        {
            stack.pop();
            e.set(TMP, head as u32);
            e.emit(I::Word {
                op: W::Eq,
                dst: PRED,
                a: PC,
                b: TMP,
                c: PC,
            });
            e.emit(I::Repeat { test: PRED });
        }
    }
    e.emit(I::Stop);
    let uniform_regs = u16::from(e.param_words) + if spill || needs_grid(k) { 6 } else { 3 };
    let mut opt_report = optimize::run(
        &mut e.code,
        &e.boundaries,
        config.opt_level,
        structured.is_some()
            || (uniform_loop && (cfg!(feature = "o3-strip") || full.get(1) == Some(&true))),
    );
    let binary = AgxBinary::assemble(
        &k.name,
        &e.code,
        VerifyLimits {
            uniform_regs,
            shared_memory_bytes: e.shared,
        },
        UscDescriptor {
            uniform_gpu_va: config.uniform_gpu_va,
            uniform_start_half: 0,
            uniform_half_regs: (uniform_regs * 2) as u8,
            shared_bytes: e.shared,
            shader_pc_offset: config.shader_pc_offset,
            register_count: 2,
        },
    )?;
    opt_report.regalloc.physical_gprs_used = binary.report.gpr_count;
    Ok((
        LoweredKernel {
            binary,
            opt_report,
            param_offsets: k.params.iter().map(|p| p.offset).collect(),
            uniform_regs,
            ntid_uniform_base: e.param_words,
        },
        e.frame.stride,
    ))
}
