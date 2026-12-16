// SPDX-License-Identifier: MIT OR Apache-2.0
//! G13 lowering for verified KIR. Straight-line kernels use virtual-register
//! MIR and the optimization pipeline. Complex kernels use masked regions
//! with explicit SSA edge copies. Both paths verify Tier-1 code before
//! silicon encoding.

use std::collections::BTreeMap;
use std::fmt;

use kir::ir::{
    Alu, Barrier, Cmp, Float, Kernel, Op, Ordering as MemOrdering, Rounding, Scalar, Scope,
    Special, Terminator, Type as KirType, ValueId,
};

use crate::isa::{MemFormat, SysReg, UniformReg};
use crate::mir::{VBase, VBlock, VInst, VProgram, VReg, VSrc, VTerm};
use crate::opt::{OptLevel, OptReport, compile_candidates};
use crate::{AgxBinary, CodegenError, WordOp};

/// Options for lowering a [`kir::ir::Kernel`] into a verified [`AgxBinary`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LowerConfig {
    /// 4-byte-aligned GPU VA of the uniform buffer (written into the 23-byte USC descriptor).
    pub uniform_gpu_va: u64,
    /// Byte offset of this kernel inside the USC code heap.
    pub shader_pc_offset: u32,
    /// Optimization level (`O2` by default).
    pub opt_level: OptLevel,
}

impl Default for LowerConfig {
    fn default() -> Self {
        Self {
            uniform_gpu_va: 0x15_0000_0000,
            shader_pc_offset: 0,
            opt_level: OptLevel::O2 { unroll_factor: 4 },
        }
    }
}

/// Result of lowering a KIR kernel, including the uniform ABI layout and optimization stats.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoweredKernel {
    pub binary: AgxBinary,
    pub opt_report: OptReport,
    /// Byte offsets of each kernel parameter inside the uniform buffer (in declaration order).
    pub param_offsets: Vec<u64>,
    /// Total 32-bit uniform slots expected (kernel params + 3 slots for `ntid.{x,y,z}`).
    pub uniform_regs: u16,
    /// First 32-bit uniform register index where `[ntid.x, ntid.y, ntid.z]` must be placed.
    pub ntid_uniform_base: u8,
}

/// Errors returned when a KIR kernel uses constructs outside the Tier-1 G13 lowerer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LowerError {
    RequiresAddressPair,
    RegisterPressure(&'static str),
    InvalidKir(kir::Error),
    UnsupportedOp(String),
    Codegen(CodegenError),
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RegisterPressure(msg) => write!(f, "G13 register pressure: {msg}"),
            Self::RequiresAddressPair => write!(f, "indexed address requires a register pair"),
            Self::InvalidKir(e) => write!(f, "invalid KIR: {e}"),
            Self::UnsupportedOp(msg) => write!(f, "unsupported KIR op for G13 lowerer: {msg}"),
            Self::Codegen(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for LowerError {}

impl From<CodegenError> for LowerError {
    fn from(e: CodegenError) -> Self {
        Self::Codegen(e)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TrackedVal {
    Reg(VReg),
    Const(u64),
    ParamAddr(u32),
    UniformPtr {
        base: UniformReg,
    },
    IndexedPtr {
        base: UniformReg,
        index: VReg,
        shift: u8,
    },
    CmpGe {
        a: VReg,
        b: VReg,
    },
    ScaledIndex {
        reg: VReg,
        index: VReg,
        shift: u8,
    },
}

/// Validate KIR and check support in the selected G13 lowering path.
/// Region lowering also checks register demand and control-flow structure.
///
/// # Errors
/// Returns a lowering error for malformed IR, unsupported instructions
/// or resource limits. Silicon encoding is a separate check.
pub fn validate_g13_capabilities(kernel: &Kernel) -> Result<(), LowerError> {
    kernel.verify().map_err(LowerError::InvalidKir)?;
    if crate::regions::needs_regions(kernel) {
        return crate::regions::compile(kernel, LowerConfig::default()).map(|_| ());
    }
    check_target_support(kernel)
}

fn check_target_support(kernel: &Kernel) -> Result<(), LowerError> {
    let is_pure_exit = |target: usize| -> bool {
        kernel
            .blocks
            .get(target)
            .is_some_and(|b| b.insts.is_empty() && matches!(b.term, Terminator::Return))
    };

    let mut pred_count = vec![0usize; kernel.blocks.len()];
    for block in &kernel.blocks {
        match &block.term {
            Terminator::Branch(e) => {
                if let Some(c) = pred_count.get_mut(e.target.0) {
                    *c += 1;
                }
            }
            Terminator::Cond { yes, no, .. } => {
                if let Some(c) = pred_count.get_mut(yes.target.0) {
                    *c += 1;
                }
                if let Some(c) = pred_count.get_mut(no.target.0) {
                    *c += 1;
                }
            }
            Terminator::Return | Terminator::Unreachable => {}
        }
    }

    let mut val_types: BTreeMap<ValueId, KirType> = BTreeMap::new();
    for (bi, block) in kernel.blocks.iter().enumerate() {
        // Single-predecessor block arguments (emitted by PTX lowering on fallthrough blocks) are
        // unambiguous 1-to-1 aliases; pure `Return` exit blocks never read arguments. Any
        // multi-predecessor non-exit block with SSA arguments is a true phi join and must be
        // rejected until SSA destruction is implemented.
        if !block.args.is_empty() && pred_count[bi] > 1 && !is_pure_exit(bi) {
            return Err(LowerError::UnsupportedOp(
                "multi-predecessor SSA block arguments / phi joins are not yet supported by G13 lowerer"
                    .into(),
            ));
        }
        for def in &block.args {
            val_types.insert(def.id, def.ty);
        }
        for inst in &block.insts {
            for def in &inst.results {
                val_types.insert(def.id, def.ty);
            }
        }
    }

    for (bi, block) in kernel.blocks.iter().enumerate() {
        match &block.term {
            Terminator::Return => {}
            Terminator::Unreachable => {
                return Err(LowerError::UnsupportedOp(
                    "unreachable terminator is not supported by G13 lowerer".into(),
                ));
            }
            Terminator::Branch(edge) => {
                if !edge.args.is_empty()
                    && pred_count.get(edge.target.0).copied().unwrap_or(0) > 1
                    && !is_pure_exit(edge.target.0)
                {
                    return Err(LowerError::UnsupportedOp(
                        "multi-predecessor branch edge arguments are not supported by G13 lowerer"
                            .into(),
                    ));
                }
                if edge.target.0 != bi + 1 && !is_pure_exit(edge.target.0) {
                    return Err(LowerError::UnsupportedOp(format!(
                        "non-fallthrough branch from ^{bi} to ^{} is not supported by G13 lowerer",
                        edge.target.0
                    )));
                }
            }
            Terminator::Cond { yes, no, .. } => {
                if (!yes.args.is_empty()
                    && pred_count.get(yes.target.0).copied().unwrap_or(0) > 1
                    && !is_pure_exit(yes.target.0))
                    || (!no.args.is_empty()
                        && pred_count.get(no.target.0).copied().unwrap_or(0) > 1
                        && !is_pure_exit(no.target.0))
                {
                    return Err(LowerError::UnsupportedOp(
                        "multi-predecessor conditional branch edge arguments are not supported by G13 lowerer"
                            .into(),
                    ));
                }
                if !is_pure_exit(yes.target.0) || no.target.0 != bi + 1 {
                    return Err(LowerError::UnsupportedOp(format!(
                        "conditional branch at ^{bi} (yes=^{}, no=^{}) must be an early-exit guard to a pure return block",
                        yes.target.0, no.target.0
                    )));
                }
            }
        }

        for inst in &block.insts {
            let res_ty = inst.results.first().map(|d| d.ty);
            match &inst.op {
                Op::Const(_) | Op::Special(_) | Op::Address | Op::SpaceCast | Op::AddrBits => {}
                Op::Convert {
                    from_signed,
                    to_signed,
                    integral,
                    float,
                } => {
                    let src_ty = inst.args.first().and_then(|id| val_types.get(id).copied());
                    let supported = matches!(
                        (src_ty, res_ty),
                        (
                            Some(KirType::Scalar(Scalar::I32)),
                            Some(KirType::Scalar(Scalar::I64))
                        )
                    ) && !*integral
                        && *from_signed == *to_signed
                        && *float == Float::default();
                    if !supported {
                        return Err(LowerError::UnsupportedOp(format!(
                            "unsupported convert {src_ty:?} -> {res_ty:?} (from_s={from_signed}, to_s={to_signed}, integral={integral}, float={float:?})"
                        )));
                    }
                }
                Op::Bitcast => {
                    let src_ty = inst.args.first().and_then(|id| val_types.get(id).copied());
                    let supported = matches!(
                        (src_ty, res_ty),
                        (
                            Some(KirType::Scalar(Scalar::I32 | Scalar::F32)),
                            Some(KirType::Scalar(Scalar::I32 | Scalar::F32))
                        )
                    );
                    if !supported {
                        return Err(LowerError::UnsupportedOp(format!(
                            "unsupported bitcast {src_ty:?} -> {res_ty:?}"
                        )));
                    }
                }
                Op::Load(mem) => {
                    if mem.order != MemOrdering::Relaxed
                        || !matches!(mem.scope, Scope::Gpu | Scope::Cta)
                    {
                        return Err(LowerError::UnsupportedOp(format!(
                            "load only supports cta/gpu relaxed ordering (got scope={:?}, order={:?})",
                            mem.scope, mem.order
                        )));
                    }
                    let ptr_ty = inst.args.first().and_then(|id| val_types.get(id).copied());
                    match ptr_ty {
                        Some(KirType::Ptr(kir::ir::Space::Param)) => {
                            if !matches!(
                                res_ty,
                                Some(
                                    KirType::Scalar(Scalar::I32 | Scalar::F32 | Scalar::I64)
                                        | KirType::Ptr(_)
                                )
                            ) {
                                return Err(LowerError::UnsupportedOp(format!(
                                    "unsupported param load type {res_ty:?}"
                                )));
                            }
                        }
                        Some(KirType::Ptr(kir::ir::Space::Global | kir::ir::Space::Generic)) => {
                            if !matches!(res_ty, Some(KirType::Scalar(Scalar::I32 | Scalar::F32))) {
                                return Err(LowerError::UnsupportedOp(format!(
                                    "global load only supports 32-bit scalars (i32/f32), got {res_ty:?}"
                                )));
                            }
                        }
                        other => {
                            return Err(LowerError::UnsupportedOp(format!(
                                "unsupported load address space {other:?}"
                            )));
                        }
                    }
                }
                Op::Store(mem) => {
                    if mem.order != MemOrdering::Relaxed
                        || !matches!(mem.scope, Scope::Gpu | Scope::Cta)
                    {
                        return Err(LowerError::UnsupportedOp(format!(
                            "store only supports cta/gpu relaxed ordering (got scope={:?}, order={:?})",
                            mem.scope, mem.order
                        )));
                    }
                    let ptr_ty = inst.args.first().and_then(|id| val_types.get(id).copied());
                    let val_ty = inst.args.get(1).and_then(|id| val_types.get(id).copied());
                    if !matches!(
                        ptr_ty,
                        Some(KirType::Ptr(
                            kir::ir::Space::Global | kir::ir::Space::Generic
                        ))
                    ) {
                        return Err(LowerError::UnsupportedOp(format!(
                            "unsupported store address space {ptr_ty:?}"
                        )));
                    }
                    if !matches!(val_ty, Some(KirType::Scalar(Scalar::I32 | Scalar::F32))) {
                        return Err(LowerError::UnsupportedOp(format!(
                            "global store only supports 32-bit scalars (i32/f32), got {val_ty:?}"
                        )));
                    }
                }
                Op::Alu { kind, float, .. } => match res_ty {
                    Some(KirType::Scalar(Scalar::F32)) => {
                        if !matches!(kind, Alu::Add | Alu::Mul | Alu::Fma | Alu::Neg) {
                            return Err(LowerError::UnsupportedOp(format!(
                                "unsupported f32 alu {kind:?}"
                            )));
                        }
                        if float.round != Rounding::Rne || float.sat || float.ftz {
                            return Err(LowerError::UnsupportedOp(format!(
                                "unsupported f32 alu attributes (round={:?}, ftz={}, sat={})",
                                float.round, float.ftz, float.sat
                            )));
                        }
                    }
                    Some(KirType::PRED)
                        if matches!(kind, Alu::Not | Alu::And | Alu::Or | Alu::Xor) => {}
                    Some(KirType::Scalar(Scalar::I32)) => {
                        if !matches!(
                            kind,
                            Alu::Add
                                | Alu::Sub
                                | Alu::Neg
                                | Alu::Mul
                                | Alu::Mad
                                | Alu::Shl
                                | Alu::Shr
                                | Alu::And
                                | Alu::Or
                                | Alu::Xor
                                | Alu::Not
                                | Alu::Min
                                | Alu::Max
                                | Alu::Popc
                                | Alu::Brev
                        ) {
                            return Err(LowerError::UnsupportedOp(format!(
                                "unsupported i32 alu {kind:?}"
                            )));
                        }
                        if matches!(kind, Alu::Popc | Alu::Brev)
                            && val_types.get(&inst.args[0]) != Some(&KirType::I32)
                        {
                            return Err(LowerError::UnsupportedOp(
                                "bit operations require i32 input".into(),
                            ));
                        }
                        if float.sat {
                            return Err(LowerError::UnsupportedOp(
                                "saturating i32 alu is not supported by G13 lowerer".into(),
                            ));
                        }
                    }
                    Some(KirType::Scalar(Scalar::I64)) => {
                        if !matches!(kind, Alu::Add | Alu::Mul | Alu::Shl) {
                            return Err(LowerError::UnsupportedOp(format!(
                                "unsupported i64 alu {kind:?}"
                            )));
                        }
                    }
                    other => {
                        return Err(LowerError::UnsupportedOp(format!(
                            "unsupported alu type {other:?}"
                        )));
                    }
                },
                Op::Select
                    if matches!(
                        res_ty,
                        Some(KirType::Scalar(Scalar::I32 | Scalar::F32 | Scalar::Pred))
                    ) => {}
                Op::Cmp { kind, signed, ftz } => {
                    let a_ty = inst.args.first().and_then(|id| val_types.get(id).copied());
                    let b_ty = inst.args.get(1).and_then(|id| val_types.get(id).copied());
                    if *ftz
                        || a_ty != Some(KirType::Scalar(Scalar::I32))
                        || b_ty != Some(KirType::Scalar(Scalar::I32))
                    {
                        return Err(LowerError::UnsupportedOp(format!(
                            "cmp only supports i32 without ftz (got kind={kind:?}, signed={signed}, ftz={ftz}, types={a_ty:?}/{b_ty:?})"
                        )));
                    }
                }
                Op::Barrier {
                    kind,
                    counted,
                    aligned,
                } => {
                    if *kind != Barrier::Sync || *counted || !*aligned {
                        return Err(LowerError::UnsupportedOp(format!(
                            "barrier only supports uncounted aligned sync (got kind={kind:?}, counted={counted}, aligned={aligned})"
                        )));
                    }
                }
                other => {
                    return Err(LowerError::UnsupportedOp(format!("{other:?}")));
                }
            }
        }
    }
    Ok(())
}

/// Block-local value numbering for the checked, relaxed G13 word accesses.
/// Use exact SSA indices. No algebraic assumptions about overflow or alignment.
#[derive(Clone, Copy)]
struct Word {
    ptr: TrackedVal,
    memory: kir::ir::Memory,
    reg: VReg,
    store_at: Option<usize>,
}

#[derive(Default)]
struct MemoryFacts {
    words: Vec<Word>,
    disjoint_bindings: bool,
    reused: usize,
    forwarded: usize,
    removed: usize,
}

impl MemoryFacts {
    fn lookup(&mut self, ptr: TrackedVal, memory: kir::ir::Memory) -> Option<VReg> {
        let word = self
            .words
            .iter()
            .rev()
            .find(|w| w.ptr == ptr && w.memory == memory)?;
        if word.store_at.is_some() {
            self.forwarded += 1;
        } else {
            self.reused += 1;
        }
        Some(word.reg)
    }

    fn record(&mut self, word: Word, insts: &mut [VInst]) {
        let different_plane = |prior: &Word| {
            matches!(
                (prior.ptr, word.ptr),
                (TrackedVal::IndexedPtr {base:a,..}, TrackedVal::IndexedPtr {base:b,..}) if a != b
            )
        };
        if word.store_at.is_some() {
            if !self.disjoint_bindings {
                // Raw arguments can overlap even when their uniform slots differ.
                self.words.clear();
            } else {
                if let Some(at) = self
                    .words
                    .iter()
                    .find(|w| w.ptr == word.ptr && w.memory == word.memory)
                    .and_then(|w| w.store_at)
                {
                    // In a pointwise program, every intervening read of this word
                    // was forwarded. Other lanes cannot observe this write.
                    insts[at] = VInst::Nop;
                    self.removed += 1;
                }
                self.words.retain(different_plane);
            }
        } else if self.disjoint_bindings {
            // A load miss may use a different SSA index for the same binding.
            // Retire that binding's store before recording an actual read.
            self.words
                .retain(|prior| prior.store_at.is_none() || different_plane(prior));
        }
        // Bound both lookup work and storage even for large unrolled blocks.
        if self.words.len() == 16 {
            self.words.remove(0);
        }
        self.words.push(word);
    }
}

struct KirToMir<'a> {
    kernel: &'a Kernel,
    prog: VProgram,
    vals: BTreeMap<ValueId, TrackedVal>,
    ntid_uniform_base: u8,
    cur_insts: Vec<VInst>,
    memory: Option<MemoryFacts>,
}

impl<'a> KirToMir<'a> {
    fn new(kernel: &'a Kernel, total_uniforms: u16, shared_bytes: u32, ntid_base: u8) -> Self {
        Self {
            kernel,
            prog: VProgram::new(kernel.name.clone(), total_uniforms, shared_bytes),
            vals: BTreeMap::new(),
            ntid_uniform_base: ntid_base,
            cur_insts: Vec::new(),
            memory: None,
        }
    }

    fn fresh(&mut self) -> VReg {
        self.prog.fresh_vreg()
    }

    fn emit(&mut self, inst: VInst) {
        self.cur_insts.push(inst);
    }

    fn immediate(&mut self, imm: u32) -> VReg {
        let dst = self.fresh();
        self.emit(VInst::MovImm32 { dst, imm });
        dst
    }

    // Wrapping addition of 2^31 toggles exactly the high bit.
    fn flip_sign_bit(&mut self, src: VReg, mask: VReg) -> VReg {
        let dst = self.fresh();
        self.emit(VInst::IAdd {
            dst,
            a: VSrc::Reg(src),
            b: VSrc::Reg(mask),
        });
        dst
    }

    fn word(&mut self, op: WordOp, a: VReg, b: VReg) -> VReg {
        let dst = self.fresh();
        self.emit(VInst::Word {
            op,
            dst,
            a,
            b,
            c: a,
        });
        dst
    }

    fn materialize_vreg(&mut self, id: ValueId) -> Result<VReg, LowerError> {
        match self.vals.get(&id).copied() {
            Some(TrackedVal::Reg(r)) | Some(TrackedVal::ScaledIndex { reg: r, .. }) => Ok(r),
            Some(TrackedVal::CmpGe { a, b }) => {
                let dst = self.word(WordOp::Sge, a, b);
                self.vals.insert(id, TrackedVal::Reg(dst));
                Ok(dst)
            }
            Some(TrackedVal::Const(v)) => {
                let dst = self.immediate(v as u32);
                self.vals.insert(id, TrackedVal::Reg(dst));
                Ok(dst)
            }
            Some(TrackedVal::IndexedPtr { .. }) => Err(LowerError::RequiresAddressPair),
            other => Err(LowerError::UnsupportedOp(format!(
                "cannot materialize value {id:?} ({other:?}) as vreg"
            ))),
        }
    }

    fn resolve_ptr(&mut self, id: ValueId) -> Result<(VBase, VReg, u8), LowerError> {
        match self.vals.get(&id).copied() {
            Some(TrackedVal::IndexedPtr { base, index, shift }) => {
                if !(2..=4).contains(&shift) {
                    return Err(LowerError::UnsupportedOp(format!(
                        "32-bit global address requires element-scaled shift in 2..=4 (scale 4/8/16 B), got shift {shift}"
                    )));
                }
                Ok((VBase::UniformPair(base), index, shift))
            }
            Some(TrackedVal::UniformPtr { base }) => {
                let zero = self.fresh();
                self.emit(VInst::MovImm32 { dst: zero, imm: 0 });
                Ok((VBase::UniformPair(base), zero, 2))
            }
            other => Err(LowerError::UnsupportedOp(format!(
                "unsupported pointer operand {id:?}: {other:?}"
            ))),
        }
    }

    fn bind_edge_args(&mut self, edge: &kir::ir::Edge) {
        let Some(target) = self.kernel.blocks.get(edge.target.0) else {
            return;
        };
        for (def, &arg) in target.args.iter().zip(&edge.args) {
            if let Some(v) = self.vals.get(&arg).copied() {
                self.vals.insert(def.id, v);
            }
        }
    }

    fn lower(mut self) -> Result<(VProgram, Option<MemoryFacts>), LowerError> {
        for block in &self.kernel.blocks {
            self.cur_insts.clear();
            if let Some(facts) = &mut self.memory {
                facts.words.clear();
            }
            for inst in &block.insts {
                self.lower_inst(inst)?;
            }
            let term = match &block.term {
                kir::ir::Terminator::Return => VTerm::Stop,
                kir::ir::Terminator::Branch(edge) => {
                    self.bind_edge_args(edge);
                    VTerm::Jump(edge.target.0)
                }
                kir::ir::Terminator::Cond { pred, yes, no } => {
                    self.bind_edge_args(yes);
                    self.bind_edge_args(no);
                    let (a, b) = match self.vals.get(pred).copied() {
                        Some(TrackedVal::CmpGe { a, b }) => (a, b),
                        _ => (self.materialize_vreg(*pred)?, self.immediate(1)),
                    };
                    VTerm::BranchGe {
                        a,
                        b,
                        yes: yes.target.0,
                        no: no.target.0,
                    }
                }
                other => {
                    return Err(LowerError::UnsupportedOp(format!("terminator {other:?}")));
                }
            };
            let insts = std::mem::take(&mut self.cur_insts);
            self.prog.blocks.push(VBlock { insts, term });
        }
        Ok((self.prog, self.memory))
    }

    fn lower_inst(&mut self, inst: &kir::ir::Inst) -> Result<(), LowerError> {
        let res_id = inst.results.first().map(|d| d.id);
        let res_ty = inst.results.first().map(|d| d.ty);

        match &inst.op {
            Op::Const(val) => {
                if let Some(id) = res_id {
                    self.vals.insert(id, TrackedVal::Const(*val));
                }
            }
            Op::Special(sr) => {
                let id = res_id
                    .ok_or_else(|| LowerError::UnsupportedOp("special without result".into()))?;
                let dst = self.fresh();
                match sr {
                    Special::TidX => self.emit(VInst::GetSr {
                        dst,
                        sr: SysReg::ThreadPosInThreadgroupX,
                    }),
                    Special::TidY => self.emit(VInst::GetSr {
                        dst,
                        sr: SysReg::ThreadPosInThreadgroupY,
                    }),
                    Special::TidZ => self.emit(VInst::GetSr {
                        dst,
                        sr: SysReg::ThreadPosInThreadgroupZ,
                    }),
                    Special::CtaidX => self.emit(VInst::GetSr {
                        dst,
                        sr: SysReg::ThreadgroupPosX,
                    }),
                    Special::CtaidY => self.emit(VInst::GetSr {
                        dst,
                        sr: SysReg::ThreadgroupPosY,
                    }),
                    Special::CtaidZ => self.emit(VInst::GetSr {
                        dst,
                        sr: SysReg::ThreadgroupPosZ,
                    }),
                    Special::NtidX => self.emit(VInst::Mov {
                        dst,
                        src: VSrc::Uniform(UniformReg(self.ntid_uniform_base)),
                    }),
                    Special::NtidY => self.emit(VInst::Mov {
                        dst,
                        src: VSrc::Uniform(UniformReg(self.ntid_uniform_base + 1)),
                    }),
                    Special::NtidZ => self.emit(VInst::Mov {
                        dst,
                        src: VSrc::Uniform(UniformReg(self.ntid_uniform_base + 2)),
                    }),
                    Special::LaneId => self.emit(VInst::GetSr {
                        dst,
                        sr: SysReg::ThreadIndexInSimdgroup,
                    }),
                    other => {
                        return Err(LowerError::UnsupportedOp(format!("special {other:?}")));
                    }
                }
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Op::Address => {
                let id = res_id
                    .ok_or_else(|| LowerError::UnsupportedOp("address without result".into()))?;
                let ty = res_ty.ok_or_else(|| LowerError::UnsupportedOp("address type".into()))?;
                match ty {
                    KirType::Ptr(kir::ir::Space::Param) => {
                        let offset = match self.vals.get(&inst.args[0]).copied() {
                            Some(TrackedVal::Const(off)) => off as u32,
                            other => {
                                return Err(LowerError::UnsupportedOp(format!(
                                    "non-const param address offset {other:?}"
                                )));
                            }
                        };
                        self.vals.insert(id, TrackedVal::ParamAddr(offset));
                    }
                    KirType::Ptr(kir::ir::Space::Global | kir::ir::Space::Generic) => {
                        if let Some(v) = self.vals.get(&inst.args[0]).copied() {
                            self.vals.insert(id, v);
                        } else {
                            return Err(LowerError::UnsupportedOp(format!(
                                "untracked global address operand {:?}",
                                inst.args[0]
                            )));
                        }
                    }
                    other => {
                        return Err(LowerError::UnsupportedOp(format!(
                            "Address space {other:?}"
                        )));
                    }
                }
            }
            Op::SpaceCast | Op::AddrBits => {
                if let Some(id) = res_id
                    && let Some(v) = self.vals.get(&inst.args[0]).copied()
                {
                    self.vals.insert(id, v);
                }
            }
            Op::Convert { .. } | Op::Bitcast => {
                let id = res_id
                    .ok_or_else(|| LowerError::UnsupportedOp("convert without result".into()))?;
                if let Some(v) = self.vals.get(&inst.args[0]).copied() {
                    self.vals.insert(id, v);
                } else {
                    return Err(LowerError::UnsupportedOp(format!(
                        "untracked convert operand {:?}",
                        inst.args[0]
                    )));
                }
            }
            Op::Load(memory) => {
                let id = res_id
                    .ok_or_else(|| LowerError::UnsupportedOp("load without result".into()))?;
                let ty = res_ty.ok_or_else(|| LowerError::UnsupportedOp("load type".into()))?;
                let ptr_id = inst.args[0];
                if let Some(TrackedVal::ParamAddr(byte_off)) = self.vals.get(&ptr_id).copied() {
                    let u = UniformReg((byte_off / 4) as u8);
                    match ty {
                        KirType::Scalar(Scalar::I64) | KirType::Ptr(_) => {
                            self.vals.insert(id, TrackedVal::UniformPtr { base: u });
                        }
                        KirType::Scalar(Scalar::I32 | Scalar::F32) => {
                            let dst = self.fresh();
                            self.emit(VInst::Mov {
                                dst,
                                src: VSrc::Uniform(u),
                            });
                            self.vals.insert(id, TrackedVal::Reg(dst));
                        }
                        other => {
                            return Err(LowerError::UnsupportedOp(format!(
                                "param load type {other:?}"
                            )));
                        }
                    }
                } else {
                    if let Some(facts) = &mut self.memory
                        && let Some(&ptr) = self.vals.get(&ptr_id)
                        && let Some(reg) = facts.lookup(ptr, *memory)
                    {
                        self.vals.insert(id, TrackedVal::Reg(reg));
                        return Ok(());
                    }
                    let (base, index, shift) = self.resolve_ptr(ptr_id)?;
                    let dst = self.fresh();
                    if let Some(facts) = &mut self.memory {
                        facts.record(
                            Word {
                                ptr: self.vals[&ptr_id],
                                memory: *memory,
                                reg: dst,
                                store_at: None,
                            },
                            &mut self.cur_insts,
                        );
                    }
                    self.emit(VInst::DeviceLoad {
                        dst,
                        base,
                        index,
                        shift,
                        format: MemFormat::U32,
                    });
                    self.vals.insert(id, TrackedVal::Reg(dst));
                }
            }
            Op::Store(memory) => {
                let (base, index, shift) = self.resolve_ptr(inst.args[0])?;
                let src = self.materialize_vreg(inst.args[1])?;
                if let Some(facts) = &mut self.memory {
                    facts.record(
                        Word {
                            ptr: self.vals[&inst.args[0]],
                            memory: *memory,
                            reg: src,
                            store_at: Some(self.cur_insts.len()),
                        },
                        &mut self.cur_insts,
                    );
                }
                self.emit(VInst::DeviceStore {
                    src,
                    base,
                    index,
                    shift,
                    format: MemFormat::U32,
                });
            }
            Op::Alu { kind, signed, .. } => {
                let id =
                    res_id.ok_or_else(|| LowerError::UnsupportedOp("alu without result".into()))?;
                let ty = res_ty.ok_or_else(|| LowerError::UnsupportedOp("alu type".into()))?;
                self.lower_alu(id, ty, *kind, *signed, &inst.args)?;
            }
            Op::Select => {
                let id = res_id
                    .ok_or_else(|| LowerError::UnsupportedOp("select without result".into()))?;
                let a = self.materialize_vreg(inst.args[0])?;
                let b = self.materialize_vreg(inst.args[1])?;
                let c = self.materialize_vreg(inst.args[2])?;
                let dst = self.fresh();
                self.emit(VInst::Word {
                    op: WordOp::Select,
                    dst,
                    a,
                    b,
                    c,
                });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Op::Cmp { kind, signed, .. } => {
                let id =
                    res_id.ok_or_else(|| LowerError::UnsupportedOp("cmp without result".into()))?;
                let a = self.materialize_vreg(inst.args[0])?;
                let b = self.materialize_vreg(inst.args[1])?;
                if *kind != Cmp::Ge {
                    let (op, a, b) = match kind {
                        Cmp::Eq => (WordOp::Eq, a, b),
                        Cmp::Ne => (WordOp::Ne, a, b),
                        Cmp::Lt => (if *signed { WordOp::Slt } else { WordOp::Ult }, a, b),
                        Cmp::Gt => (if *signed { WordOp::Slt } else { WordOp::Ult }, b, a),
                        Cmp::Le => (if *signed { WordOp::Sge } else { WordOp::Uge }, b, a),
                        _ => {
                            return Err(LowerError::UnsupportedOp(format!(
                                "unsupported integer comparison {kind:?}"
                            )));
                        }
                    };
                    let dst = self.word(op, a, b);
                    self.vals.insert(id, TrackedVal::Reg(dst));
                    return Ok(());
                }
                // Map unsigned order to signed order for the existing signed branch.
                let (a, b) = if *signed {
                    (a, b)
                } else {
                    let mask = self.immediate(1 << 31);
                    (self.flip_sign_bit(a, mask), self.flip_sign_bit(b, mask))
                };
                self.vals.insert(id, TrackedVal::CmpGe { a, b });
            }
            Op::Barrier { .. } => {
                if let Some(facts) = &mut self.memory {
                    facts.words.clear();
                }
                self.emit(VInst::ThreadgroupBarrier);
            }
            other => {
                return Err(LowerError::UnsupportedOp(format!("{other:?}")));
            }
        }
        Ok(())
    }

    fn shift_count(&mut self, id: ValueId) -> Result<VReg, LowerError> {
        // KIR saturates oversized counts. G13 only reads seven bits.
        if let Some(TrackedVal::Const(count)) = self.vals.get(&id) {
            return Ok(self.immediate((*count).min(32) as u32));
        }
        let count = self.materialize_vreg(id)?;
        let limit = self.immediate(32);
        Ok(self.word(WordOp::MinU, count, limit))
    }

    fn lower_alu(
        &mut self,
        id: ValueId,
        ty: KirType,
        kind: Alu,
        signed: bool,
        args: &[ValueId],
    ) -> Result<(), LowerError> {
        let is_float = matches!(ty, KirType::Scalar(Scalar::F32));
        match kind {
            Alu::Not if ty == KirType::PRED => {
                let a = self.materialize_vreg(args[0])?;
                let one = self.immediate(1);
                let dst = self.word(WordOp::Xor, a, one);
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::And
            | Alu::Or
            | Alu::Xor
            | Alu::Not
            | Alu::Min
            | Alu::Max
            | Alu::Shr
            | Alu::Popc
            | Alu::Brev => {
                let op = match kind {
                    Alu::And => WordOp::And,
                    Alu::Or => WordOp::Or,
                    Alu::Xor => WordOp::Xor,
                    Alu::Not => WordOp::Not,
                    Alu::Brev => WordOp::Reverse,
                    Alu::Popc => WordOp::Popcount,
                    Alu::Min if signed => WordOp::MinS,
                    Alu::Min => WordOp::MinU,
                    Alu::Max if signed => WordOp::MaxS,
                    Alu::Max => WordOp::MaxU,
                    Alu::Shr if signed => WordOp::Asr,
                    Alu::Shr => WordOp::Shr,
                    _ => unreachable!(),
                };
                let a = self.materialize_vreg(args[0])?;
                let b = if kind == Alu::Shr {
                    self.shift_count(args[1])?
                } else if let Some(&v) = args.get(1) {
                    self.materialize_vreg(v)?
                } else {
                    a
                };
                let dst = self.word(op, a, b);
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Add if is_float => {
                let a = self.materialize_vreg(args[0])?;
                let b = self.materialize_vreg(args[1])?;
                let dst = self.fresh();
                self.emit(VInst::FAdd { dst, a, b });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Mul if is_float => {
                let a = self.materialize_vreg(args[0])?;
                let b = self.materialize_vreg(args[1])?;
                let dst = self.fresh();
                self.emit(VInst::FMul { dst, a, b });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Fma if is_float => {
                let a = self.materialize_vreg(args[0])?;
                let b = self.materialize_vreg(args[1])?;
                let c = self.materialize_vreg(args[2])?;
                let dst = self.fresh();
                self.emit(VInst::FFma { dst, a, b, c });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Neg if is_float => {
                // KIR negation preserves NaN payloads, signed zero and subnormals.
                let src = self.materialize_vreg(args[0])?;
                let mask = self.immediate(1 << 31);
                let dst = self.flip_sign_bit(src, mask);
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Sub | Alu::Neg => {
                // Low 32 bits of (-1 * b + a) implement wrapping subtraction.
                let c = if kind == Alu::Neg {
                    self.immediate(0)
                } else {
                    self.materialize_vreg(args[0])?
                };
                let a = self.materialize_vreg(args[args.len() - 1])?;
                let b = self.immediate(u32::MAX);
                let dst = self.fresh();
                self.emit(VInst::IMad { dst, a, b, c });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Add => {
                let lhs = self.vals.get(&args[0]).copied();
                let rhs = self.vals.get(&args[1]).copied();
                if let (
                    Some(TrackedVal::UniformPtr { base }),
                    Some(TrackedVal::ScaledIndex { index, shift, .. }),
                ) = (lhs, rhs)
                {
                    self.vals
                        .insert(id, TrackedVal::IndexedPtr { base, index, shift });
                    return Ok(());
                }
                if let (Some(TrackedVal::UniformPtr { base }), _) = (lhs, rhs) {
                    let index = self.materialize_vreg(args[1])?;
                    self.vals.insert(
                        id,
                        TrackedVal::IndexedPtr {
                            base,
                            index,
                            shift: 0,
                        },
                    );
                    return Ok(());
                }
                let a = self.materialize_vreg(args[0])?;
                let b_src = match rhs {
                    Some(TrackedVal::Const(v)) if v <= 0xff => VSrc::Imm16(v as u16),
                    _ => VSrc::Reg(self.materialize_vreg(args[1])?),
                };
                let dst = self.fresh();
                self.emit(VInst::IAdd {
                    dst,
                    a: VSrc::Reg(a),
                    b: b_src,
                });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Mul => {
                let rhs = self.vals.get(&args[1]).copied();
                if let Some(TrackedVal::Const(c)) = rhs
                    && matches!(c, 1 | 2 | 4 | 8)
                {
                    let shift = c.trailing_zeros() as u8;
                    let index = self.materialize_vreg(args[0])?;
                    let dst = self.fresh();
                    self.emit(VInst::IShl {
                        dst,
                        a: index,
                        shift,
                    });
                    self.vals.insert(
                        id,
                        TrackedVal::ScaledIndex {
                            reg: dst,
                            index,
                            shift,
                        },
                    );
                    return Ok(());
                }
                let a = self.materialize_vreg(args[0])?;
                let b = self.materialize_vreg(args[1])?;
                let zero = self.fresh();
                self.emit(VInst::MovImm32 { dst: zero, imm: 0 });
                let dst = self.fresh();
                self.emit(VInst::IMad { dst, a, b, c: zero });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Shl => {
                if let Some(TrackedVal::Const(sh)) = self.vals.get(&args[1]).copied()
                    && sh <= 3
                {
                    let index = self.materialize_vreg(args[0])?;
                    let dst = self.fresh();
                    self.emit(VInst::IShl {
                        dst,
                        a: index,
                        shift: sh as u8,
                    });
                    self.vals.insert(
                        id,
                        TrackedVal::ScaledIndex {
                            reg: dst,
                            index,
                            shift: sh as u8,
                        },
                    );
                    return Ok(());
                }
                if ty != KirType::I32 {
                    return Err(LowerError::UnsupportedOp("unsupported wide shift".into()));
                }
                let a = self.materialize_vreg(args[0])?;
                let b = self.shift_count(args[1])?;
                let dst = self.word(WordOp::Shl, a, b);
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            Alu::Mad => {
                let a = self.materialize_vreg(args[0])?;
                let b = self.materialize_vreg(args[1])?;
                let c = self.materialize_vreg(args[2])?;
                let dst = self.fresh();
                self.emit(VInst::IMad { dst, a, b, c });
                self.vals.insert(id, TrackedVal::Reg(dst));
            }
            other => {
                return Err(LowerError::UnsupportedOp(format!(
                    "alu {other:?} (ty={ty:?})"
                )));
            }
        }
        Ok(())
    }
}

/// Lowers a verified [`kir::ir::Kernel`] into a statically verified [`AgxBinary`] through the
/// `VProgram` optimizer pipeline (`config.opt_level`, defaulting to `-O2`).
///
/// # Errors
/// Returns [`LowerError`] if the kernel contains unsupported ops or fails verification.
pub fn lower_kir_kernel(kernel: &Kernel, config: LowerConfig) -> Result<LoweredKernel, LowerError> {
    kernel.verify().map_err(LowerError::InvalidKir)?;
    Ok(lower_verified_kernel(kernel, config, false)?.0)
}

fn lower_verified_kernel(
    kernel: &Kernel,
    config: LowerConfig,
    disjoint_bindings: bool,
) -> Result<(LoweredKernel, Option<crate::SiliconBinary>), LowerError> {
    if crate::regions::needs_regions(kernel) {
        return Ok((crate::regions::compile(kernel, config)?, None));
    }
    check_target_support(kernel)?;
    let param_u32s = kernel.layout.param.div_ceil(4);
    let total_uniforms_usize = param_u32s.saturating_add(3);
    if total_uniforms_usize > 31 {
        return Err(LowerError::Codegen(CodegenError::Usc(
            crate::UscError::InvalidUniformSize(
                u8::try_from(total_uniforms_usize.saturating_mul(2)).unwrap_or(u8::MAX),
            ),
        )));
    }
    let ntid_uniform_base = param_u32s as u8;
    let total_uniforms = total_uniforms_usize as u16;
    let shared_bytes = u32::try_from(kernel.layout.shared)
        .map_err(|_| LowerError::UnsupportedOp("shared layout > u32".into()))?;

    let mut lowerer = KirToMir::new(kernel, total_uniforms, shared_bytes, ntid_uniform_base);
    if matches!(config.opt_level, OptLevel::O3 { .. }) {
        lowerer.memory = Some(MemoryFacts {
            disjoint_bindings,
            ..Default::default()
        });
    }
    let (vprog, memory) = match lowerer.lower() {
        Err(LowerError::RequiresAddressPair) => {
            return Ok((crate::regions::compile(kernel, config)?, None));
        }
        result => result?,
    };
    let mut compiled = compile_candidates(
        &vprog,
        config.opt_level,
        config.uniform_gpu_va,
        config.shader_pc_offset,
    )?;

    if let Some(facts) = memory {
        compiled.report.loads_reused = facts.reused;
        compiled.report.stores_forwarded = facts.forwarded;
        compiled.report.stores_removed = facts.removed;
    }
    Ok((
        LoweredKernel {
            binary: compiled.binary,
            opt_report: compiled.report,
            param_offsets: kernel.params.iter().map(|p| p.offset).collect(),
            uniform_regs: total_uniforms,
            ntid_uniform_base,
        },
        compiled.silicon,
    ))
}

/// Single-pass compilation output retaining BOTH the verified Tier-1 intermediate [`LoweredKernel`]
/// (for offline simulation and static cycle/mix analysis) and the distinct [`crate::SiliconBinary`]
/// (encoded Apple G13 hardware machine code + 23-byte USC descriptor).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LoweredSiliconKernel {
    pub tier1: LoweredKernel,
    pub silicon: crate::SiliconBinary,
}

impl LoweredSiliconKernel {
    /// Produces a legacy [`LoweredKernel`] carrying the silicon bytes for `agx-iogpu` submission.
    #[must_use]
    pub fn to_live_lowered_kernel(&self) -> LoweredKernel {
        LoweredKernel {
            binary: self.silicon.to_wire_binary(self.tier1.binary.report),
            opt_report: self.tier1.opt_report,
            param_offsets: self.tier1.param_offsets.clone(),
            uniform_regs: self.tier1.uniform_regs,
            ntid_uniform_base: self.tier1.ntid_uniform_base,
        }
    }
}

/// Compiles a verified [`kir::ir::Kernel`] in a **single pass** into both its verified Tier-1
/// [`LoweredKernel`] and its distinct [`crate::SiliconBinary`].
///
/// # Errors
/// Returns [`LowerError`] if capability validation, KIR lowering, optimization, verification,
/// silicon G13 encoding, or USC descriptor packing fails.
pub fn lower_kir_to_silicon_bundle(
    kernel: &Kernel,
    config: LowerConfig,
) -> Result<LoweredSiliconKernel, LowerError> {
    kernel.verify().map_err(LowerError::InvalidKir)?;
    encode_bundle(lower_verified_kernel(kernel, config, false)?, kernel)
}

/// Compile for a private, host-checked dispatch. A fault retires the lane
/// and poisons the module status word. The caller must validate the entire
/// arena before exposing any output or recording timing samples. All
/// storage must be private to this dispatch, with no concurrent CPU or
/// peer-device access. System scope relies on that guarantee.
pub fn lower_isolated_to_silicon_bundle(
    kernel: &Kernel,
    config: LowerConfig,
) -> Result<LoweredSiliconKernel, LowerError> {
    lower_isolated_with_shared_init(kernel, config, 0)
}

/// Like [`lower_isolated_to_silicon_bundle`], with an explicit zero-filled
/// prefix of the launch's on-chip shared storage, in bytes. Zero disables it.
/// The caller must supply the actual group dimensions in the uniform ABI.
pub fn lower_isolated_with_shared_init(
    kernel: &Kernel,
    config: LowerConfig,
    zero_shared: u32,
) -> Result<LoweredSiliconKernel, LowerError> {
    let spill = |kernel: &Kernel| {
        let (lowered, stride) =
            crate::regions::compile_frame(kernel, config, true, true, zero_shared, false)?;
        let mut bundle = encode_bundle((lowered, None), kernel)?;
        bundle.silicon.requires_module_arena = true;
        bundle.silicon.scratch_stride = stride;
        bundle.silicon.cta_stride = crate::regions::cta_stride(kernel)?;
        Ok(bundle)
    };
    if crate::regions::cta_stride(kernel)? != 0 {
        kernel.verify().map_err(LowerError::InvalidKir)?;
        return spill(kernel);
    }
    let isolated = crate::regions::needs_isolation(kernel);
    let attempt = if isolated || zero_shared != 0 {
        kernel.verify().map_err(LowerError::InvalidKir)?;
        crate::regions::compile_frame(kernel, config, isolated, false, zero_shared, false).and_then(
            |(lowered, _)| {
                let mut bundle = encode_bundle((lowered, None), kernel)?;
                bundle.silicon.requires_module_arena |= isolated;
                Ok(bundle)
            },
        )
    } else {
        lower_kir_to_silicon_bundle(kernel, config)
    };
    match attempt {
        Err(LowerError::RegisterPressure(_)) => spill(kernel),
        other => other,
    }
}

/// Compile an isolated case for a known threadgroup. At O3, retry unspilled
/// regions with shorter temporary lifetimes only if the original register
/// footprint cannot accommodate the launch. Keep the original on any miss.
pub fn lower_isolated_for_launch(
    kernel: &Kernel,
    config: LowerConfig,
    zero_shared: u32,
    threads: u32,
) -> Result<LoweredSiliconKernel, LowerError> {
    let original = lower_isolated_with_shared_init(kernel, config, zero_shared)?;
    let fits = |groups| crate::g13_occupancy(groups, 0, threads).max_threads >= threads;
    if matches!(config.opt_level, OptLevel::O3 { .. })
        && threads <= 1024
        && !fits(original.silicon.reg_groups)
        && original.silicon.scratch_stride == 0
        && original.silicon.cta_stride == 0
        && crate::regions::needs_regions(kernel)
    {
        let isolated = crate::regions::needs_isolation(kernel);
        if let Ok((lowered, _)) =
            crate::regions::compile_frame(kernel, config, isolated, false, zero_shared, true)
            && let Ok(mut candidate) = encode_bundle((lowered, None), kernel)
            && fits(candidate.silicon.reg_groups)
        {
            candidate.silicon.requires_module_arena |= isolated;
            return Ok(candidate);
        }
    }
    Ok(original)
}

/// Specialize a private O3 dispatch. The returned program is valid only
/// for the supplied scalar parameters and exact threadgroup dimensions.
/// Buffer addresses remain relocatable. Returns None if no proof applies.
pub fn specialize_launch(
    kernel: &Kernel,
    config: LowerConfig,
    params: &[u8],
    block: [u32; 3],
) -> Option<LoweredSiliconKernel> {
    if !matches!(
        config.opt_level,
        OptLevel::O3 {
            scoreboard: crate::ScoreboardPolicy::BatchSlotZero,
            ..
        }
    ) || params.len() != kernel.layout.param
        || block.contains(&0)
    {
        return None;
    }
    let threads = block.into_iter().try_fold(1u32, u32::checked_mul)?;
    if threads > 1024 {
        return None;
    }
    kernel.verify().ok()?;
    let lowered = crate::regions::compile_bound(kernel, config, params, block[0])?;
    let bound = encode_bundle((lowered, None), kernel).ok()?;
    let occupancy = crate::g13_occupancy(
        bound.silicon.reg_groups,
        kernel.layout.shared.try_into().ok()?,
        threads,
    );
    (occupancy.max_threads >= threads).then_some(bound)
}

/// Compile immutable KIR without repeating structural verification. Target
/// capability checks and both encoding passes still apply. Pointwise builder
/// programs require non-overlapping writable bindings, as provided by the
/// native runtime. Use the raw kernel entry point for arbitrary aliasing.
///
/// # Errors
/// Returns [`LowerError`] for unsupported operations or compilation failures.
pub fn lower_verified_to_silicon_bundle(
    program: &kir::builder::VerifiedKernel,
    config: LowerConfig,
) -> Result<LoweredSiliconKernel, LowerError> {
    encode_bundle(
        lower_verified_kernel(program.kernel(), config, program.is_pointwise())?,
        program.kernel(),
    )
}

fn encode_bundle(
    (tier1, encoded): (LoweredKernel, Option<crate::SiliconBinary>),
    kernel: &Kernel,
) -> Result<LoweredSiliconKernel, LowerError> {
    let mut silicon = match encoded {
        Some(winner) => winner,
        None => encode_silicon(
            &tier1.binary,
            &crate::decode::decode_program(&tier1.binary.code).map_err(CodegenError::Codec)?,
        )?,
    };
    silicon.requires_module_arena = crate::requires_arena(kernel);
    Ok(LoweredSiliconKernel { tier1, silicon })
}

pub(crate) fn encode_silicon(
    binary: &AgxBinary,
    insts: &[crate::AgxInst],
) -> Result<crate::SiliconBinary, CodegenError> {
    let (silicon_code, reg_groups) =
        crate::hw_g13::encode_silicon_g13(insts).map_err(CodegenError::Codec)?;

    let mut usc =
        crate::usc::UscDescriptor::decode(&binary.usc_descriptor).map_err(CodegenError::Usc)?;
    usc.register_count = reg_groups;
    let usc_descriptor = usc.encode().map_err(CodegenError::Usc)?;

    let silicon = crate::SiliconBinary {
        requires_module_arena: false,
        scratch_stride: 0,
        cta_stride: 0,
        contains_trap: insts.contains(&crate::AgxInst::Trap),
        name: binary.name.clone(),
        code: silicon_code,
        usc_descriptor,
        reg_groups,
        gpr_count: binary.report.gpr_count,
    };
    Ok(silicon)
}

/// Lowers a verified [`kir::ir::Kernel`] through the optimizer pipeline AND encodes the resulting
/// verified [`crate::AgxInst`] program into silicon-verified Apple G13 hardware machine code
/// (`encode_silicon_g13`) with a matching 23-byte [`crate::UscDescriptor`].
///
/// # Errors
/// Returns [`LowerError`] if KIR lowering, optimization, verification, silicon G13 encoding, or
/// USC descriptor packing fails.
pub fn lower_kir_to_silicon(
    kernel: &Kernel,
    config: LowerConfig,
) -> Result<LoweredKernel, LowerError> {
    Ok(lower_kir_to_silicon_bundle(kernel, config)?.to_live_lowered_kernel())
}

/// Compiles the first `.entry` kernel in a PTX source string end-to-end into BOTH its verified
/// Tier-1 [`LoweredKernel`] and its distinct [`crate::SiliconBinary`].
///
/// # Errors
/// Returns [`LowerError`] if PTX parsing, KIR lowering, optimization, verification, or silicon G13
/// encoding fails.
pub fn compile_ptx_to_silicon_bundle(
    ptx: &str,
    config: LowerConfig,
) -> Result<LoweredSiliconKernel, LowerError> {
    let module =
        kir::ptx::lower(ptx).map_err(|e| LowerError::UnsupportedOp(format!("PTX lower: {e}")))?;
    let kernel = module
        .kernels
        .first()
        .ok_or_else(|| LowerError::UnsupportedOp("PTX module contains no kernels".to_owned()))?;
    lower_kir_to_silicon_bundle(kernel, config)
}

/// Compiles the first `.entry` kernel in a PTX source string end-to-end (`PTX -> KIR -> O2 ->
/// silicon G13 hardware machine code + 23-byte USC descriptor`).
///
/// # Errors
/// Returns [`LowerError`] if PTX parsing, KIR lowering, optimization, verification, or silicon G13
/// encoding fails.
pub fn compile_ptx_to_silicon(ptx: &str, config: LowerConfig) -> Result<LoweredKernel, LowerError> {
    Ok(compile_ptx_to_silicon_bundle(ptx, config)?.to_live_lowered_kernel())
}
