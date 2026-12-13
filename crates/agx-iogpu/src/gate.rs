// SPDX-License-Identifier: MIT OR Apache-2.0
//! Direct IOGPU safety gate and per-OS-build kext UUID allow-list.
//!
//! By design, [`ARMED_STAGE_CEILING`] is hardcoded to [`Stage::S0`] (offline/unarmed). Every
//! selector and trap is default-deny at `S0`, and any unrecognized
//! `(macos_build, iogpu_uuid, agx_uuid, gpu_gen)` tuple is rejected before any user-client open.

use std::fmt;

/// Direct IOGPU bring-up stage ladder.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Stage {
    /// Pure offline validation only; zero IOKit/GPU calls permitted.
    S0 = 0,
    /// Read-only user-client open and capability queries (`sel 0, 5`).
    S1 = 1,
    /// Resource and queue creation without command submission (`sel 6, 7, 9, 10, 15, 16, 17, 28`).
    S2 = 2,
    /// Dedicated test-Mac compute submission (`trap 0, 1`, `sel 0x110`).
    S3 = 3,
}

/// Hard-coded stage ceiling: remains [`Stage::S0`] in default offline builds; live execution
/// requires explicit opt-in cargo features and runtime environment confirmation.
pub const ARMED_STAGE_CEILING: Stage = Stage::S0;

/// Allow-listed macOS + kext UUID profile for direct IOGPU compute.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BuildProfile {
    pub macos_build: &'static str,
    pub iogpu_version: &'static str,
    pub iogpu_uuid: &'static str,
    pub agx_version: &'static str,
    pub agx_uuid: &'static str,
    pub gpu_gen: &'static str,
    /// Models qualified for S3 on this specific driver profile.
    pub compute_models: &'static [&'static str],
}

/// Verified macOS `26B131` Apple Silicon G13 (`AGXG13X`) profile.
pub const ALLOWLIST: &[BuildProfile] = &[BuildProfile {
    macos_build: "26B131",
    iogpu_version: "162.16.1",
    iogpu_uuid: "D0326869-380C-3B31-89CD-77321899417E",
    agx_version: "362.5.1",
    agx_uuid: "575E0947-F306-3EBE-808F-9CD4ABBF37A3",
    gpu_gen: "G13",
    // Both models require the checked state layout for this driver build.
    compute_models: &["MacBookPro18,3", "Mac13,2"],
}];

/// Errors returned by the direct IOGPU safety gate.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GateError {
    /// Requested stage exceeds [`ARMED_STAGE_CEILING`].
    StageDisarmed { requested: Stage, ceiling: Stage },
    /// Host OS build or kext UUIDs are not in [`ALLOWLIST`].
    BuildNotAllowlisted {
        macos_build: String,
        iogpu_uuid: String,
        agx_uuid: String,
    },
    /// Driver identity alone does not qualify a machine for submission.
    ComputeModelDenied { model: String },
    /// Selector is not permitted at the active stage.
    SelectorDenied { selector: u32, stage: Stage },
    /// Trap index is not permitted at the active stage.
    TrapDenied { trap: u32, stage: Stage },
}

impl fmt::Display for GateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StageDisarmed { requested, ceiling } => write!(
                f,
                "IOGPU stage {requested:?} exceeds armed ceiling {ceiling:?} (offline only)"
            ),
            Self::BuildNotAllowlisted {
                macos_build,
                iogpu_uuid,
                agx_uuid,
            } => write!(
                f,
                "host build ({macos_build}, IOGPU={iogpu_uuid}, AGX={agx_uuid}) is not in the verified allow-list"
            ),
            Self::ComputeModelDenied { model } => write!(
                f,
                "direct compute suspended or unqualified on {model} for this driver profile"
            ),
            Self::SelectorDenied { selector, stage } => {
                write!(f, "IOGPU selector {selector:#x} denied at stage {stage:?}")
            }
            Self::TrapDenied { trap, stage } => {
                write!(f, "IOGPU trap {trap} denied at stage {stage:?}")
            }
        }
    }
}

impl std::error::Error for GateError {}

/// Checks whether a host `(macos_build, iogpu_uuid, agx_uuid, gpu_gen)` matches [`ALLOWLIST`].
///
/// # Errors
/// Returns [`GateError::BuildNotAllowlisted`] if no entry matches.
pub fn check_build_allowlist(
    macos_build: &str,
    iogpu_uuid: &str,
    agx_uuid: &str,
    gpu_gen: &str,
) -> Result<&'static BuildProfile, GateError> {
    ALLOWLIST
        .iter()
        .find(|p| {
            p.macos_build == macos_build
                && p.iogpu_uuid.eq_ignore_ascii_case(iogpu_uuid)
                && p.agx_uuid.eq_ignore_ascii_case(agx_uuid)
                && p.gpu_gen == gpu_gen
        })
        .ok_or_else(|| GateError::BuildNotAllowlisted {
            macos_build: macos_build.to_owned(),
            iogpu_uuid: iogpu_uuid.to_owned(),
            agx_uuid: agx_uuid.to_owned(),
        })
}

impl BuildProfile {
    /// Checks the actual hardware model before opening a compute client.
    ///
    /// # Errors
    /// Returns [`GateError::ComputeModelDenied`] for unqualified or suspended hosts.
    pub fn check_compute_model(&self, model: &str) -> Result<(), GateError> {
        if self.compute_models.contains(&model)
            && crate::wire::G13StateLayout::for_model(model).is_some()
        {
            Ok(())
        } else {
            Err(GateError::ComputeModelDenied {
                model: model.to_owned(),
            })
        }
    }
}

/// Checks whether `selector` is allowed at `requested_stage` under [`ARMED_STAGE_CEILING`].
///
/// # Errors
/// Returns [`GateError::StageDisarmed`] or [`GateError::SelectorDenied`].
pub fn check_selector_allowed(requested_stage: Stage, selector: u32) -> Result<(), GateError> {
    if requested_stage > ARMED_STAGE_CEILING {
        return Err(GateError::StageDisarmed {
            requested: requested_stage,
            ceiling: ARMED_STAGE_CEILING,
        });
    }
    let allowed = match requested_stage {
        Stage::S0 => false,
        Stage::S1 => matches!(selector, 0 | 5),
        Stage::S2 => matches!(selector, 0 | 5 | 6 | 7 | 8 | 9 | 10 | 15 | 16 | 17 | 28),
        Stage::S3 => matches!(
            selector,
            0 | 5 | 6 | 7 | 8 | 9 | 10 | 15 | 16 | 17 | 28 | 0x110
        ),
    };
    if !allowed {
        return Err(GateError::SelectorDenied {
            selector,
            stage: requested_stage,
        });
    }
    Ok(())
}

/// Checks whether `trap` is allowed at `requested_stage` under [`ARMED_STAGE_CEILING`].
///
/// # Errors
/// Returns [`GateError::StageDisarmed`] or [`GateError::TrapDenied`].
pub fn check_trap_allowed(requested_stage: Stage, trap: u32) -> Result<(), GateError> {
    if requested_stage > ARMED_STAGE_CEILING {
        return Err(GateError::StageDisarmed {
            requested: requested_stage,
            ceiling: ARMED_STAGE_CEILING,
        });
    }
    let allowed = match requested_stage {
        Stage::S0 | Stage::S1 | Stage::S2 => false,
        Stage::S3 => matches!(trap, 0 | 1),
    };
    if !allowed {
        return Err(GateError::TrapDenied {
            trap,
            stage: requested_stage,
        });
    }
    Ok(())
}
