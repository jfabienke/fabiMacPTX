// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `KIR -> VProgram -> G13 AgxBinary` lowering.
//!
//! Translates verified [`kir::ir::Kernel`] SSA IR into virtual-register [`VProgram`] MIR and
//! runs the full [`crate::opt`] pipeline (loop unrolling, peephole/FMA-fusion/DCE, latency-aware
//! list scheduling, Chaitin-Briggs graph-coloring register allocation, static hazard verification,
//! and 23-byte USC descriptor packing).

use std::collections::BTreeMap;
use std::fmt;

use kir::ir::{Alu, Cmp, Kernel, Op, Scalar, Space, Special, Type as KirType, ValueId};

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
    UnsupportedOp(String),
    Codegen(CodegenError),
}

impl fmt::Display for LowerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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
                Ok((VBase::UniformPair(base), index, shift))
            }
            Some(TrackedVal::UniformPtr { base }) => {
                let zero = self.fresh();
                self.emit(VInst::MovImm32 { dst: zero, imm: 0 });
                Ok((VBase::UniformPair(base), zero, 0))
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
                    KirType::Ptr(Space::Param) => {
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
                    KirType::Ptr(Space::Global | Space::Generic) => {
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
            Op::Cmp { kind, .. } => {
                let id =
                    res_id.ok_or_else(|| LowerError::UnsupportedOp("cmp without result".into()))?;
                let a = self.materialize_vreg(inst.args[0])?;
                let b = self.materialize_vreg(inst.args[1])?;
                match kind {
                    Cmp::Ge => {
                        self.vals.insert(id, TrackedVal::CmpGe { a, b });
                    }
                    Cmp::Lt => {
                        self.vals.insert(id, TrackedVal::CmpGe { a: b, b: a });
                    }
                    other => {
                        return Err(LowerError::UnsupportedOp(format!("cmp {other:?}")));
                    }
                }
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
    let param_u32s = kernel.layout.param.div_ceil(4);
    let ntid_uniform_base = u8::try_from(param_u32s)
        .map_err(|_| LowerError::UnsupportedOp("kernel parameter uniform count > 255".into()))?;
    let total_uniforms = u16::from(ntid_uniform_base) + 3;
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

/// Lowers a verified [`kir::ir::Kernel`] through the full `-O2` optimizer pipeline AND encodes the
/// resulting verified [`crate::AgxInst`] program into silicon-verified Apple G13 hardware machine
/// code (`encode_silicon_g13`) with a matching 23-byte [`crate::UscDescriptor`].
///
/// # Errors
/// Returns [`LowerError`] if KIR lowering, optimization, verification, silicon G13 encoding, or
/// USC descriptor packing fails.
pub fn lower_kir_to_silicon(
    kernel: &Kernel,
    config: LowerConfig,
) -> Result<LoweredKernel, LowerError> {
    let mut lowered = lower_kir_kernel(kernel, config)?;
    let insts = crate::decode::decode_program(&lowered.binary.code).map_err(CodegenError::Codec)?;
    let (silicon_code, reg_groups) =
        crate::hw_g13::encode_silicon_g13(&insts).map_err(CodegenError::Codec)?;

    let mut usc = crate::usc::UscDescriptor::decode(&lowered.binary.usc_descriptor)
        .map_err(CodegenError::Usc)?;
    usc.register_count = reg_groups;
    lowered.binary.code = silicon_code;
    lowered.binary.usc_descriptor = usc.encode().map_err(CodegenError::Usc)?;
    Ok(lowered)
}

/// Compiles the first `.entry` kernel in a PTX source string end-to-end (`PTX -> KIR -> O2 ->
/// silicon G13 hardware machine code + 23-byte USC descriptor`).
///
/// # Errors
/// Returns [`LowerError`] if PTX parsing, KIR lowering, optimization, verification, or silicon G13
/// encoding fails.
pub fn compile_ptx_to_silicon(ptx: &str, config: LowerConfig) -> Result<LoweredKernel, LowerError> {
    let module =
        kir::ptx::lower(ptx).map_err(|e| LowerError::UnsupportedOp(format!("PTX lower: {e}")))?;
    let kernel = module
        .kernels
        .first()
        .ok_or_else(|| LowerError::UnsupportedOp("PTX module contains no kernels".to_owned()))?;
    lower_kir_to_silicon(kernel, config)
}
