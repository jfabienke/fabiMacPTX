// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room offline Apple G13 AGX ISA encoder, decoder, 23-byte USC descriptor builder,
//! and static pre-submit hazard verifier for Apple Silicon G13 compute shaders.
//!
//! This crate performs zero GPU or IOKit calls and has zero runtime dependencies.

pub mod access;
pub mod decode;
pub mod encode;
mod flow;
pub mod hw_g13;
pub mod isa;
pub mod kernels;
pub mod lower_kir;
pub mod mir;
pub mod opt;
mod regions;
pub use regions::{dispatch_indirect_params, indirect_params, requires_arena};
pub mod sim;
pub mod usc;
pub mod verify;

use std::fmt;

pub use decode::{decode_inst, decode_program};
pub use encode::{encode_inst, encode_program};
pub use hw_g13::{
    HwAluSrc, HwG13Inst, HwReg, HwSysReg, MAX_MOV_IMM16, MAX_MOV_IMM24,
    assemble_hw_g13_write_magic, assemble_silicon_shared_reverse, assemble_silicon_vec_add,
    assemble_silicon_vec_mul, assemble_silicon_write_magic, decode_hw_g13, decode_hw_g13_inst,
    encode_hw_g13, encode_silicon_g13, lower_to_hw_g13,
};
pub use isa::{
    AgxInst, AtomicOp, BarrierScope, BaseAddr, CodecError, FloatUnary, MAX_GPR, MAX_SCOREBOARD,
    MAX_UNIFORM, MemFormat, Reg, RegSize, Src, SysReg, UniformReg, WordOp,
};
pub use lower_kir::{
    LowerConfig, LowerError, LoweredKernel, LoweredSiliconKernel, compile_ptx_to_silicon,
    compile_ptx_to_silicon_bundle, lower_isolated_for_launch, lower_isolated_to_silicon_bundle,
    lower_isolated_with_shared_init, lower_kir_kernel, lower_kir_to_silicon,
    lower_kir_to_silicon_bundle, lower_verified_to_silicon_bundle, validate_g13_capabilities,
};
pub use mir::{VBase, VBlock, VInst, VProgram, VReg, VSrc, VTerm};
pub use opt::{
    FpPolicy, OptLevel, OptReport, OptTune, PeepholeStats, RegAllocError, RegAllocStats,
    SchedulePolicy, ScheduleSearch, ScheduleStats, ScheduleTrial, ScoreboardPolicy, UnrollStats,
    compile_vprogram,
};
pub use sim::{
    CycleEstimate, G13Occupancy, InstMix, SimError, SimMemory, classify_inst_mix,
    estimate_binary_cycles, fnv1a64, g13_occupancy, simulate_binary,
};
pub use usc::{USC_DESCRIPTOR_LEN, UscDescriptor, UscError};
pub use verify::{VerifyError, VerifyLimits, VerifyReport, verify_program};

/// Combined error returned by [`AgxBinary::assemble`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CodegenError {
    Codec(CodecError),
    Verify(VerifyError),
    Usc(UscError),
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(e) => write!(f, "codec error: {e}"),
            Self::Verify(e) => write!(f, "static verifier rejected shader: {e}"),
            Self::Usc(e) => write!(f, "USC descriptor error: {e}"),
        }
    }
}

impl std::error::Error for CodegenError {}

impl From<CodecError> for CodegenError {
    fn from(e: CodecError) -> Self {
        Self::Codec(e)
    }
}

impl From<VerifyError> for CodegenError {
    fn from(e: VerifyError) -> Self {
        Self::Verify(e)
    }
}

impl From<UscError> for CodegenError {
    fn from(e: UscError) -> Self {
        Self::Usc(e)
    }
}

/// Silicon-encoded Apple G13 hardware compute binary plus its 23-byte USC descriptor.
///
/// Kept distinct from Tier-1 [`AgxBinary`] so offline Tier-1 instruction bytes (simulated by
/// [`simulate_binary`] and analyzed by [`estimate_binary_cycles`]) can never be confused with
/// silicon-encoded G13 hardware machine code submitted to `agx-iogpu`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SiliconBinary {
    /// This shader requires a module arena and relative pointer arguments.
    pub requires_module_arena: bool,
    /// Per-lane private frame stride in bytes (zero on register-only paths).
    pub scratch_stride: u32,
    /// Per-CTA backing for shared arrays beyond the native allocation.
    pub cta_stride: u32,
    pub contains_trap: bool,
    pub name: String,
    /// Encoded Apple G13 hardware machine code bytes.
    pub code: Vec<u8>,
    /// 23-byte G13 USC descriptor (where `register_count` is hardware 8-half-reg groups).
    pub usc_descriptor: [u8; USC_DESCRIPTOR_LEN],
    /// Hardware USC register allocation groups (`8` half-registers = `4` 32-bit GPRs per group).
    pub reg_groups: u8,
    /// Logical 32-bit GPR count from Tier-1 static verification.
    pub gpr_count: u8,
}

impl SiliconBinary {
    /// Converts this silicon binary into the legacy [`AgxBinary`] wire carrier for callers that
    /// submit through `agx_iogpu` pre-submit verifiers.
    #[must_use]
    pub fn to_wire_binary(&self, report: VerifyReport) -> AgxBinary {
        AgxBinary {
            name: self.name.clone(),
            code: self.code.clone(),
            usc_descriptor: self.usc_descriptor,
            report,
        }
    }
}

/// Verified, encoded Apple G13 Tier-1 intermediate compute shader binary plus its 23-byte USC
/// descriptor.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AgxBinary {
    pub name: String,
    pub code: Vec<u8>,
    pub usc_descriptor: [u8; USC_DESCRIPTOR_LEN],
    pub report: VerifyReport,
}

impl AgxBinary {
    /// Statically verifies `insts`, encodes them to G13 bytes, confirms bijective decode,
    /// and packs the 23-byte USC descriptor.
    ///
    /// # Errors
    /// Returns [`CodegenError`] if static verification, encoding, or USC packing fails.
    pub fn assemble(
        name: impl Into<String>,
        insts: &[AgxInst],
        limits: VerifyLimits,
        mut usc: UscDescriptor,
    ) -> Result<Self, CodegenError> {
        let report = verify_program(insts, limits)?;
        let code = encode_program(insts)?;
        // Enforce that the USC register count is at least what the verified program uses.
        usc.register_count = usc.register_count.max(report.gpr_count);
        let usc_descriptor = usc.encode()?;
        Ok(Self {
            name: name.into(),
            code,
            usc_descriptor,
            report,
        })
    }
}
