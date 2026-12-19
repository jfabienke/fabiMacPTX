// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verified AMD codegen artifact, launch contract, compile report, and structured error types.

use std::fmt;

use amd_isa::AmdTarget;

use crate::hsaco::{AbiLayout, HsacoError, VerifiedHsacoInfo};

/// Two explicit schedules for the structured wrapping `u32` subgroup sum.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SumSchedule {
    /// Baseline schedule: wave-uniform `v_readlane_b32` accumulation per logical half.
    ReadLane,
    /// 5-round XOR `ds_bpermute_b32` butterfly within each 32-lane half (+ 2-lane join for wave64).
    Butterfly,
}

impl SumSchedule {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadLane => "readlane",
            Self::Butterfly => "butterfly",
        }
    }
}

/// Checked launch contract bound to an [`AmdArtifact`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaunchContract {
    pub entry_name: String,
    pub block_x: u32,
    /// Maximum legal `grid_x` such that `grid_x * block_x * 4` fits inside 32-bit unsigned byte offset.
    pub max_grid_x: u32,
    pub abi: AbiLayout,
    pub requires_disjoint_buffers: bool,
    pub logical_width: u32,
    pub physical_width: u32,
}

/// Compilation diagnostics and resource accounting emitted for every verified artifact.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompileReport {
    pub logical_width: u32,
    pub physical_width: u32,
    pub schedule: &'static str,
    pub code_bytes: usize,
    pub inst_count: usize,
    pub sgpr_count: u16,
    pub vgpr_count: u16,
    pub lds_bytes: u32,
    pub scratch_bytes: u32,
    pub wait_count: usize,
    pub spill_count: usize,
    pub lower_us: u64,
    pub encode_us: u64,
    pub verify_us: u64,
}

/// Immutable, independently verified HSACO V5 code object.
///
/// Construction is private to `amd-codegen`, guaranteeing that every `AmdArtifact` has passed
/// admission, physical dependency/hazard checking, encoding, ELF/descriptor/metadata verification,
/// and decoded high-water validation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AmdArtifact {
    hsaco_bytes: Vec<u8>,
    target: AmdTarget,
    contract: LaunchContract,
    report: CompileReport,
    hsaco_info: VerifiedHsacoInfo,
}

impl AmdArtifact {
    pub(crate) fn new_verified(
        hsaco_bytes: Vec<u8>,
        target: AmdTarget,
        contract: LaunchContract,
        report: CompileReport,
        hsaco_info: VerifiedHsacoInfo,
    ) -> Self {
        Self {
            hsaco_bytes,
            target,
            contract,
            report,
            hsaco_info,
        }
    }

    #[must_use]
    pub fn hsaco_bytes(&self) -> &[u8] {
        &self.hsaco_bytes
    }

    #[must_use]
    pub const fn target(&self) -> AmdTarget {
        self.target
    }

    #[must_use]
    pub fn contract(&self) -> &LaunchContract {
        &self.contract
    }

    #[must_use]
    pub fn report(&self) -> &CompileReport {
        &self.report
    }

    #[must_use]
    pub fn hsaco_info(&self) -> &VerifiedHsacoInfo {
        &self.hsaco_info
    }
}

/// Structured compilation error carrying the stable pipeline stage name.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CodegenError {
    pub stage: &'static str,
    pub message: String,
}

impl CodegenError {
    #[must_use]
    pub fn new(stage: &'static str, message: impl Into<String>) -> Self {
        Self {
            stage,
            message: message.into(),
        }
    }
}

impl From<HsacoError> for CodegenError {
    fn from(err: HsacoError) -> Self {
        Self::new("hsaco", err.to_string())
    }
}

impl fmt::Display for CodegenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.stage, self.message)
    }
}

impl std::error::Error for CodegenError {}
