// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `KIR -> VProgram -> G13 AgxBinary` lowering.
//!
//! Translates verified [`kir::ir::Kernel`] SSA IR into virtual-register [`VProgram`] MIR and
//! runs the full [`crate::opt`] pipeline (loop unrolling, peephole/FMA-fusion/DCE, latency-aware
//! list scheduling, Chaitin-Briggs graph-coloring register allocation, static hazard verification,
//! and 23-byte USC descriptor packing).

use std::collections::BTreeMap;
use std::fmt;

use kir::ir::{
    Alu, Barrier, Cmp, Float, Kernel, Op, Ordering as MemOrdering, Rounding, Scalar, Scope,
    Special, Terminator, Type as KirType, ValueId,
};

use crate::isa::{MemFormat, SysReg, UniformReg};
use crate::mir::{VBase, VBlock, VInst, VProgram, VReg, VSrc, VTerm};
use crate::opt::{OptLevel, OptReport, compile_vprogram};
use crate::{AgxBinary, CodegenError};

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
    InvalidKir(kir::Error),
    UnsupportedOp(String),
    Codegen(CodegenError),
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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

#[derive(Clone, Copy, Debug)]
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

/// Explicit G13 Tier-1 capability and CFG-shape validator run before MIR construction.
///
/// Rejects every unsupported operation, type width, floating-point attribute (`sat`, `ftz`,
/// non-`rne` rounding), comparison signedness/kind, SSA block argument join, or non-early-exit
/// branch shape instead of silently discarding semantics.
///
/// # Errors
/// Returns [`LowerError::InvalidKir`] on malformed IR or [`LowerError::UnsupportedOp`]
/// if any instruction or control-flow edge falls outside
/// the exact semantics preserved by the Apple G13 lowerer and silicon encoder.
pub fn validate_g13_capabilities(kernel: &Kernel) -> Result<(), LowerError> {
    kernel.verify().map_err(LowerError::InvalidKir)?;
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
                        if !matches!(kind, Alu::Add | Alu::Mul | Alu::Fma) {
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
                    Some(KirType::Scalar(Scalar::I32)) => {
                        if !matches!(kind, Alu::Add | Alu::Mul | Alu::Mad | Alu::Shl) {
                            return Err(LowerError::UnsupportedOp(format!(
                                "unsupported i32 alu {kind:?}"
                            )));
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
                Op::Cmp { kind, signed, ftz } => {
                    let a_ty = inst.args.first().and_then(|id| val_types.get(id).copied());
                    let b_ty = inst.args.get(1).and_then(|id| val_types.get(id).copied());
                    if *kind != Cmp::Ge
                        || !*signed
                        || *ftz
                        || a_ty != Some(KirType::Scalar(Scalar::I32))
                        || b_ty != Some(KirType::Scalar(Scalar::I32))
                    {
                        return Err(LowerError::UnsupportedOp(format!(
                            "cmp only supports signed i32 `ge` without ftz (got kind={kind:?}, signed={signed}, ftz={ftz}, types={a_ty:?}/{b_ty:?})"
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

struct KirToMir<'a> {
    kernel: &'a Kernel,
    prog: VProgram,
    vals: BTreeMap<ValueId, TrackedVal>,
    ntid_uniform_base: u8,
    cur_insts: Vec<VInst>,
}

impl<'a> KirToMir<'a> {
    fn new(kernel: &'a Kernel, total_uniforms: u16, shared_bytes: u32, ntid_base: u8) -> Self {
        Self {
            kernel,
            prog: VProgram::new(kernel.name.clone(), total_uniforms, shared_bytes),
            vals: BTreeMap::new(),
            ntid_uniform_base: ntid_base,
            cur_insts: Vec::new(),
        }
    }

    fn fresh(&mut self) -> VReg {
        self.prog.fresh_vreg()
    }

    fn emit(&mut self, inst: VInst) {
        self.cur_insts.push(inst);
    }

    fn materialize_vreg(&mut self, id: ValueId) -> Result<VReg, LowerError> {
        match self.vals.get(&id).copied() {
            Some(TrackedVal::Reg(r)) | Some(TrackedVal::ScaledIndex { reg: r, .. }) => Ok(r),
            Some(TrackedVal::Const(v)) => {
                let dst = self.fresh();
                self.emit(VInst::MovImm32 { dst, imm: v as u32 });
                self.vals.insert(id, TrackedVal::Reg(dst));
                Ok(dst)
            }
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

    fn lower(mut self) -> Result<VProgram, LowerError> {
        for block in &self.kernel.blocks {
            self.cur_insts.clear();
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
                    match self.vals.get(pred).copied() {
                        Some(TrackedVal::CmpGe { a, b }) => VTerm::BranchGe {
                            a,
                            b,
                            yes: yes.target.0,
                            no: no.target.0,
                        },
                        other => {
                            return Err(LowerError::UnsupportedOp(format!(
                                "conditional branch predicate {pred:?} ({other:?})"
                            )));
                        }
                    }
                }
                other => {
                    return Err(LowerError::UnsupportedOp(format!("terminator {other:?}")));
                }
            };
            let insts = std::mem::take(&mut self.cur_insts);
            self.prog.blocks.push(VBlock { insts, term });
        }
        Ok(self.prog)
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
            Op::Load(_) => {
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
                    let (base, index, shift) = self.resolve_ptr(ptr_id)?;
                    let dst = self.fresh();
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
            Op::Store(_) => {
                let (base, index, shift) = self.resolve_ptr(inst.args[0])?;
                let src = self.materialize_vreg(inst.args[1])?;
                self.emit(VInst::DeviceStore {
                    src,
                    base,
                    index,
                    shift,
                    format: MemFormat::U32,
                });
            }
            Op::Alu { kind, .. } => {
                let id =
                    res_id.ok_or_else(|| LowerError::UnsupportedOp("alu without result".into()))?;
                let ty = res_ty.ok_or_else(|| LowerError::UnsupportedOp("alu type".into()))?;
                self.lower_alu(id, ty, *kind, &inst.args)?;
            }
            Op::Cmp { kind, signed, ftz } => {
                if *kind != Cmp::Ge || !*signed || *ftz {
                    return Err(LowerError::UnsupportedOp(format!(
                        "cmp only supports signed i32 ge without ftz (got {kind:?}, signed={signed}, ftz={ftz})"
                    )));
                }
                let id =
                    res_id.ok_or_else(|| LowerError::UnsupportedOp("cmp without result".into()))?;
                let a = self.materialize_vreg(inst.args[0])?;
                let b = self.materialize_vreg(inst.args[1])?;
                self.vals.insert(id, TrackedVal::CmpGe { a, b });
            }
            Op::Barrier { .. } => {
                self.emit(VInst::ThreadgroupBarrier);
            }
            other => {
                return Err(LowerError::UnsupportedOp(format!("{other:?}")));
            }
        }
        Ok(())
    }

    fn lower_alu(
        &mut self,
        id: ValueId,
        ty: KirType,
        kind: Alu,
        args: &[ValueId],
    ) -> Result<(), LowerError> {
        let is_float = matches!(ty, KirType::Scalar(Scalar::F32));
        match kind {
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
                    Some(TrackedVal::Const(v)) if v <= 0xffff => VSrc::Imm16(v as u16),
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
                return Err(LowerError::UnsupportedOp("non-const shift".into()));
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
    lower_verified_kernel(kernel, config)
}

fn lower_verified_kernel(
    kernel: &Kernel,
    config: LowerConfig,
) -> Result<LoweredKernel, LowerError> {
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

    let vprog = KirToMir::new(kernel, total_uniforms, shared_bytes, ntid_uniform_base).lower()?;
    let (binary, opt_report) = compile_vprogram(
        &vprog,
        config.opt_level,
        config.uniform_gpu_va,
        config.shader_pc_offset,
    )?;

    Ok(LoweredKernel {
        binary,
        opt_report,
        param_offsets: kernel.params.iter().map(|p| p.offset).collect(),
        uniform_regs: total_uniforms,
        ntid_uniform_base,
    })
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
    encode_bundle(lower_kir_kernel(kernel, config)?)
}

/// Compile immutable KIR without repeating structural verification. Target
/// capability checks and both encoding passes still apply.
///
/// # Errors
/// Returns [`LowerError`] for unsupported operations or compilation failures.
pub fn lower_verified_to_silicon_bundle(
    program: &kir::builder::VerifiedKernel,
    config: LowerConfig,
) -> Result<LoweredSiliconKernel, LowerError> {
    encode_bundle(lower_verified_kernel(program.kernel(), config)?)
}

fn encode_bundle(tier1: LoweredKernel) -> Result<LoweredSiliconKernel, LowerError> {
    let insts = crate::decode::decode_program(&tier1.binary.code).map_err(CodegenError::Codec)?;
    let (silicon_code, reg_groups) =
        crate::hw_g13::encode_silicon_g13(&insts).map_err(CodegenError::Codec)?;

    let mut usc = crate::usc::UscDescriptor::decode(&tier1.binary.usc_descriptor)
        .map_err(CodegenError::Usc)?;
    usc.register_count = reg_groups;
    let usc_descriptor = usc.encode().map_err(CodegenError::Usc)?;

    let silicon = crate::SiliconBinary {
        name: tier1.binary.name.clone(),
        code: silicon_code,
        usc_descriptor,
        reg_groups,
        gpr_count: tier1.binary.report.gpr_count,
    };
    Ok(LoweredSiliconKernel { tier1, silicon })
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
