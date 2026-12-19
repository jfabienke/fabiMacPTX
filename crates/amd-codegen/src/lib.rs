// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native zero-LLVM AMD CDNA3 (`gfx942`) and RDNA4 (`gfx1201`) compiler, HSACO V5 writer,
//! independent verifier, and decoded machine-code simulator.

#![forbid(unsafe_code)]

pub mod artifact;
pub mod hazards;
pub mod hsaco;
pub mod lower;
pub mod msgpack;
pub mod sim;

pub use artifact::{AmdArtifact, CodegenError, CompileReport, LaunchContract, SumSchedule};
pub use hazards::{AbiLiveIns, HazardError, verify_hazards_with_live_ins};
pub use hsaco::{
    AbiArg, AbiLayout, HsacoError, HsacoSpec, KernelDescriptor, TargetResources, VerifiedHsacoInfo,
    VerifiedMetadataArg, emit_hsaco, register_high_water, verify_hsaco,
    verify_hsaco_against_contract,
};
pub use lower::{
    AmdAdmission, admit_sum, admit_verified_kernel, compile_copy_u32, compile_minimal_exit,
    compile_sum, compile_verified_kernel, verify_hazards,
};
pub use sim::{
    GUARD_BYTES, SimError, SimMemory, SimReport, execute_decoded, simulate_minimal_exit,
    simulate_two_buffer_u32,
};
