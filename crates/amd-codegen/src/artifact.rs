// SPDX-License-Identifier: MIT OR Apache-2.0
//! Verified AMD codegen artifact, launch contract, compile report, and structured error types.

use std::fmt;

use amd_isa::AmdTarget;

use crate::hsaco::{AbiLayout, HsacoError, VerifiedHsacoInfo};

/// Explicit schedules for the structured wrapping `u32` subgroup sum.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SumSchedule {
    /// Baseline schedule: wave-uniform `v_readlane_b32` accumulation per logical half.
    ReadLane,
    /// 5-round XOR `ds_bpermute_b32` butterfly within each 32-lane half (+ 2-lane join for wave64).
    Butterfly,
    /// gfx950 full-row DPP adds followed by one half-wave DS exchange.
    Dpp,
    /// gfx950 full-row DPP adds followed by register-only row swaps.
    Register,
}

impl SumSchedule {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ReadLane => "readlane",
            Self::Butterfly => "butterfly",
            Self::Dpp => "dpp",
            Self::Register => "register",
        }
    }
}

/// Checked launch contract bound to an [`AmdArtifact`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LaunchContract {
    pub entry_name: String,
    pub block_x: u32,
    /// Width of the widest memory operation in dwords (at least one).
    /// The u32 and f32 pointwise ABIs equate this with elements per physical work item.
    /// For doubles use [`crate::Fp64Program::grid`] to account for tiles and halos.
    pub elements_per_work_item: u32,
    /// Maximum legal physical grid within the signed byte offset range.
    pub max_grid_x: u32,
    pub abi: AbiLayout,
    pub requires_disjoint_buffers: bool,
    pub logical_width: u32,
    pub physical_width: u32,
}

impl LaunchContract {
    /// Resolve a packed, two-buffer u32 launch. The caller guarantees disjoint
    /// allocations and a common power-of-two minimum alignment in bytes.
    pub fn grid_for_u32(&self, elements: usize, alignment: u32) -> Result<u32, CodegenError> {
        self.grid_for_words(elements, alignment, AbiLayout::two_u32_buffers())
    }

    /// Check the two-buffer FP32 pointwise launch contract.
    pub fn grid_for_f32(&self, elements: usize, alignment: u32) -> Result<u32, CodegenError> {
        self.grid_for_words(elements, alignment, AbiLayout::two_f32_buffers())
    }

    fn grid_for_words(
        &self,
        elements: usize,
        alignment: u32,
        abi: AbiLayout,
    ) -> Result<u32, CodegenError> {
        let words = self.elements_per_work_item;
        if self.abi != abi
            || !matches!(words, 1 | 4)
            || !alignment.is_power_of_two()
            || alignment < 4 * words
        {
            return Err(CodegenError::new(
                "launch",
                "invalid pointwise ABI or buffer alignment",
            ));
        }
        let per_group = self
            .block_x
            .checked_mul(words)
            .ok_or_else(|| CodegenError::new("launch", "invalid workgroup size"))?
            as usize;
        if elements == 0
            || per_group == 0
            || !elements.is_multiple_of(per_group)
            || elements / per_group > self.max_grid_x as usize
        {
            return Err(CodegenError::new(
                "launch",
                "pointwise launch requires complete groups within the byte offset limit",
            ));
        }
        Ok((elements / per_group) as u32)
    }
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
    /// Virtual words assigned an actual spill slot, excluding rematerialization.
    pub spill_count: usize,
    /// Static spill traffic in 32-bit words, including loop backedge copies.
    pub spill_loads: usize,
    /// An aligned double-word store contributes two words.
    pub spill_stores: usize,
    pub rematerializations: usize,
    /// Per-lane global spill storage. LDS spills are included in lds_bytes.
    pub spill_frame_bytes: usize,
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

#[derive(Clone, Copy, Default)]
pub(crate) struct Allocation {
    pub spills: usize,
    pub loads: usize,
    pub stores: usize,
    pub store_drains: usize,
    pub recreated: usize,
    pub frame: usize,
}

impl AmdArtifact {
    pub(crate) fn with_allocation(mut self, a: Allocation) -> Self {
        self.report.spill_count = a.spills;
        self.report.spill_loads = a.loads;
        self.report.spill_stores = a.stores;
        self.report.rematerializations = a.recreated;
        self.report.spill_frame_bytes = a.frame;
        self
    }

    pub(crate) fn restrict_grid(&mut self, limit: u32) {
        self.contract.max_grid_x = self.contract.max_grid_x.min(limit);
    }
    pub(crate) fn restrict_to_one_group(&mut self) {
        self.contract.max_grid_x = 1;
    }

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
