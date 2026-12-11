// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room offline Apple G13 AGX ISA encoder, decoder, 23-byte USC descriptor builder,
//! and static pre-submit hazard verifier for Apple Silicon G13 compute shaders.
//!
//! This crate performs zero GPU or IOKit calls and has zero runtime dependencies.

pub mod decode;
pub mod encode;
pub mod hw_g13;
pub mod isa;
pub mod kernels;
pub mod lower_kir;
pub mod mir;
pub mod opt;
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
    AgxInst, BarrierScope, BaseAddr, CodecError, MAX_GPR, MAX_SCOREBOARD, MAX_UNIFORM, MemFormat,
    Reg, RegSize, Src, SysReg, UniformReg,
};
pub use lower_kir::{
    LowerConfig, LowerError, LoweredKernel, compile_ptx_to_silicon, lower_kir_kernel,
    lower_kir_to_silicon,
};
pub use mir::{VBase, VBlock, VInst, VProgram, VReg, VSrc, VTerm};
pub use opt::{
    OptLevel, OptReport, OptTune, PeepholeStats, RegAllocError, RegAllocStats, SchedulePolicy,
    ScheduleStats, ScoreboardPolicy, UnrollStats, compile_vprogram,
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

/// Verified, encoded Apple G13 compute shader binary plus its 23-byte USC descriptor.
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
