// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native zero-LLVM AMD CDNA3/4 (`gfx942` and `gfx950`) and RDNA4 (`gfx1201`) compiler, HSACO V5 writer,
//! independent verifier, and decoded machine-code simulator.

#![forbid(unsafe_code)]

pub mod artifact;
pub mod compose;
pub mod fp64;
pub mod general;
pub mod hazards;
pub mod hsaco;
pub mod lower;
pub mod lowp;
pub mod matrix;
pub use lowp::{LowPrecision, LowPrecisionProgram, compile_low_precision};
pub mod tensor;
pub use matrix::{
    MatrixProgram, MatrixSchedule, PanelTransfer, compile_matrix, compile_matrix_auto,
    compile_measured_matrix, simulate_matrix,
};
pub use tensor::{TensorProgram, compile_tensor, simulate_tensor};
pub mod msgpack;
pub mod sim;

pub use artifact::{AmdArtifact, CodegenError, CompileReport, LaunchContract, SumSchedule};
pub use fp64::{Fp64Program, Fp64Schedule, compile_fp64, simulate_fp64};
pub use hazards::{AbiLiveIns, HazardError, verify_hazards_with_live_ins};
pub use hsaco::{
    AbiArg, AbiLayout, HsacoError, HsacoSpec, KernelDescriptor, TargetResources, VerifiedHsacoInfo,
    VerifiedMetadataArg, emit_hsaco, register_high_water, verify_hsaco,
    verify_hsaco_against_contract,
};
pub use lower::{
    AmdAdmission, F32Schedule, admit_sum, admit_verified_kernel, compile_copy_u32,
    compile_for_f32_launch, compile_for_u32_launch, compile_fused_f32_launch, compile_minimal_exit,
    compile_sum, compile_verified_kernel, verify_hazards,
};
pub use sim::{
    GUARD_BYTES, SimError, SimMemory, SimReport, execute_decoded, simulate_minimal_exit,
    simulate_pointwise_f32, simulate_two_buffer_inout_u32, simulate_two_buffer_u32,
};
