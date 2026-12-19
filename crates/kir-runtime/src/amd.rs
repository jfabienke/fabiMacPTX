// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline native AMD compiler adapter (`Backend` with `Artifact = AmdArtifact`).
//!
//! Compiles verified KIR kernels and structured [`SubgroupSum`] plans directly to verified
//! standalone HSACO V5 code objects without Clang, LLVM, LLD, ROCm, Python, or a live GPU.

use crate::capability::{MAX_WORKGROUP_THREADS, TargetEnvironment, WarpBarriers};
use crate::cross::SumStrategy;
use crate::{Backend, Capabilities, CompileOptions, Error, SubgroupSum, VerifiedKernel};
use kir::interp::FloatMode;

pub use amd_codegen::{
    AmdAdmission, AmdArtifact, CodegenError, CompileReport, LaunchContract, SimError, SimReport,
    SumSchedule, TargetResources, admit_sum, admit_verified_kernel, simulate_minimal_exit,
    simulate_two_buffer_u32,
};
pub use amd_isa::{AmdArch, AmdTarget};

/// Result of running the shared AMD compiler admission pass without emitting code.
///
/// Guaranteed to agree with [`AmdCompiler::compile`] and [`AmdCompiler::compile_sum`] because
/// both paths execute the exact same admission checks in `amd-codegen`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AmdAssessment {
    pub target: AmdTarget,
    pub block_x: u32,
    pub admitted_pattern: Option<&'static str>,
    pub reason: Option<String>,
}

impl AmdAssessment {
    #[must_use]
    pub const fn supported(&self) -> bool {
        self.admitted_pattern.is_some()
    }
}

/// Explicit three-stage AMD capability view separating physical hardware limits, currently
/// implemented compiler lowering support, and live hardware-qualified support.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AmdCapabilityStages {
    /// Physical hardware limits of the target GPU architecture.
    pub device: TargetEnvironment,
    /// Conservative profile of what the native Rust compiler currently lowers offline.
    pub compiler: TargetEnvironment,
    /// Hardware-qualified profile (`None` until live MI300X / RX 9070 XT qualification passes).
    pub qualified: Option<TargetEnvironment>,
}

/// Offline native AMD compiler implementing [`Backend`] without invoking Clang or LLVM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AmdCompiler {
    pub target: AmdTarget,
    pub block_x: u32,
}

impl AmdCompiler {
    /// Targets Instinct MI300X (`gfx942:sramecc+`, CDNA3, physical wave64).
    #[must_use]
    pub const fn mi300x(block_x: u32) -> Self {
        Self {
            target: AmdTarget::mi300x(),
            block_x,
        }
    }

    /// Targets Radeon RX 9070 XT (`gfx1201`, RDNA4, physical wave32).
    #[must_use]
    pub const fn rx9070xt_wave32(block_x: u32) -> Self {
        Self {
            target: AmdTarget::rx9070xt_wave32(),
            block_x,
        }
    }

    /// Targets Radeon RX 9070 XT (`gfx1201`, RDNA4, explicit wave64).
    #[must_use]
    pub const fn rx9070xt_wave64(block_x: u32) -> Self {
        Self {
            target: AmdTarget::rx9070xt_wave64(),
            block_x,
        }
    }

    /// Physical device capabilities of the target GPU (NOT a claim of current compiler support).
    #[must_use]
    pub const fn device_profile(&self) -> TargetEnvironment {
        match (self.target.arch(), self.target.wave_size()) {
            (AmdArch::Cdna3, _) => TargetEnvironment {
                name: "amd-gfx942-device",
                physical_width: 64,
                partition_wave64: true,
                software_wave64: false,
                warp_barriers: WarpBarriers::Unavailable,
                emulation_words: 2,
                fp32: FloatMode::Ptx,
                fused_f32: true,
                device_scope: true,
                workgroup_barrier: true,
                max_parameter_bytes: 256,
                grid_size_bytes: 0,
                max_shared_bytes: 64 * 1024,
                max_threads: MAX_WORKGROUP_THREADS,
            },
            (AmdArch::Rdna4, 32) => TargetEnvironment {
                name: "amd-gfx1201-w32-device",
                physical_width: 32,
                partition_wave64: false,
                software_wave64: false,
                warp_barriers: WarpBarriers::Unavailable,
                emulation_words: 0,
                fp32: FloatMode::Ptx,
                fused_f32: true,
                device_scope: true,
                workgroup_barrier: true,
                max_parameter_bytes: 256,
                grid_size_bytes: 0,
                max_shared_bytes: 64 * 1024,
                max_threads: MAX_WORKGROUP_THREADS,
            },
            (AmdArch::Rdna4, _) => TargetEnvironment {
                name: "amd-gfx1201-w64-device",
                physical_width: 64,
                partition_wave64: true,
                software_wave64: false,
                warp_barriers: WarpBarriers::Unavailable,
                emulation_words: 2,
                fp32: FloatMode::Ptx,
                fused_f32: true,
                device_scope: true,
                workgroup_barrier: true,
                max_parameter_bytes: 256,
                grid_size_bytes: 0,
                max_shared_bytes: 64 * 1024,
                max_threads: MAX_WORKGROUP_THREADS,
            },
        }
    }

    /// Conservative capability profile of the currently implemented offline native compiler.
    ///
    /// Does not advertise unimplemented features (shared memory = 0, fused FP32 = false,
    /// workgroup barriers = false, direct parameter ABI = 16 B on `gfx942`, and RDNA4 lowering
    /// deferred to AMD10).
    #[must_use]
    pub const fn compiler_profile(&self) -> TargetEnvironment {
        match (self.target.arch(), self.target.wave_size()) {
            (AmdArch::Cdna3, _) => TargetEnvironment {
                name: "amd-gfx942-compiler",
                physical_width: 64,
                partition_wave64: false,
                software_wave64: false,
                warp_barriers: WarpBarriers::Unavailable,
                emulation_words: 0,
                fp32: FloatMode::Ptx,
                fused_f32: false,
                device_scope: true,
                workgroup_barrier: false,
                max_parameter_bytes: 16,
                grid_size_bytes: 0,
                max_shared_bytes: 0,
                max_threads: MAX_WORKGROUP_THREADS,
            },
            (AmdArch::Rdna4, 32) => TargetEnvironment {
                name: "amd-gfx1201-w32-compiler",
                physical_width: 32,
                partition_wave64: false,
                software_wave64: false,
                warp_barriers: WarpBarriers::Unavailable,
                emulation_words: 0,
                fp32: FloatMode::Ptx,
                fused_f32: false,
                device_scope: true,
                workgroup_barrier: false,
                max_parameter_bytes: 0,
                grid_size_bytes: 0,
                max_shared_bytes: 0,
                max_threads: 0,
            },
            (AmdArch::Rdna4, _) => TargetEnvironment {
                name: "amd-gfx1201-w64-compiler",
                physical_width: 64,
                partition_wave64: false,
                software_wave64: false,
                warp_barriers: WarpBarriers::Unavailable,
                emulation_words: 0,
                fp32: FloatMode::Ptx,
                fused_f32: false,
                device_scope: true,
                workgroup_barrier: false,
                max_parameter_bytes: 0,
                grid_size_bytes: 0,
                max_shared_bytes: 0,
                max_threads: 0,
            },
        }
    }

    /// Hardware-qualified profile (`None` until live MI300X / RX 9070 XT qualification passes).
    #[must_use]
    pub const fn qualified_profile(&self) -> Option<TargetEnvironment> {
        None
    }

    /// Returns all three capability stages together (`device`, `compiler`, `qualified`).
    #[must_use]
    pub const fn capability_stages(&self) -> AmdCapabilityStages {
        AmdCapabilityStages {
            device: self.device_profile(),
            compiler: self.compiler_profile(),
            qualified: self.qualified_profile(),
        }
    }

    /// Alias for [`Self::compiler_profile`] (coarse `TargetEnvironment` envelope).
    ///
    /// For exact per-kernel admission matching [`Backend::compile`], use [`Self::assess_kernel`]
    /// or [`Self::assess_sum`].
    #[must_use]
    pub const fn target_environment(&self) -> TargetEnvironment {
        self.compiler_profile()
    }

    /// Runs the exact AMD compiler admission pass on `kernel` without emitting machine code.
    ///
    /// Guaranteed to agree with [`Backend::compile`] for the same `(kernel, options)`.
    #[must_use]
    pub fn assess_kernel(&self, kernel: &VerifiedKernel, options: CompileOptions) -> AmdAssessment {
        if let Err(e) = self.target.validate() {
            return AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some(e.to_string()),
            };
        }
        if !options.optimize && options.contract {
            return AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some("contraction requires optimization".to_owned()),
            };
        }
        if options.contract {
            return AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some(
                    "AMD native backend does not admit floating-point contraction yet".to_owned(),
                ),
            };
        }
        let prepared = match options.prepare(kernel) {
            Ok(p) => p,
            Err(e) => {
                return AmdAssessment {
                    target: self.target,
                    block_x: self.block_x,
                    admitted_pattern: None,
                    reason: Some(e.to_string()),
                };
            }
        };
        match admit_verified_kernel(&prepared, self.target, self.block_x) {
            Ok(adm) => AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: Some(adm.pattern),
                reason: None,
            },
            Err(e) => AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some(e.to_string()),
            },
        }
    }

    /// Runs the exact AMD compiler admission pass on a structured [`SubgroupSum`] plan.
    ///
    /// Guaranteed to agree with [`Self::compile_sum`] for the same `(plan, options)`.
    #[must_use]
    pub fn assess_sum(&self, plan: SubgroupSum, options: CompileOptions) -> AmdAssessment {
        if let Err(e) = self.target.validate() {
            return AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some(e.to_string()),
            };
        }
        if !options.optimize && options.contract {
            return AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some("contraction requires optimization".to_owned()),
            };
        }
        if options.contract {
            return AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some(
                    "AMD native backend does not admit floating-point contraction yet".to_owned(),
                ),
            };
        }
        if plan.block_x() != self.block_x {
            return AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some(format!(
                    "subgroup plan block_x {} disagrees with compiler block_x {}",
                    plan.block_x(),
                    self.block_x
                )),
            };
        }
        match admit_sum(plan, self.target) {
            Ok(adm) => AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: Some(adm.pattern),
                reason: None,
            },
            Err(e) => AmdAssessment {
                target: self.target,
                block_x: self.block_x,
                admitted_pattern: None,
                reason: Some(e.to_string()),
            },
        }
    }

    /// Specializes a structured [`SubgroupSum`] plan directly to a verified native HSACO.
    ///
    /// Does not infer sums from arbitrary kernel names or barriers; consumes the typed plan
    /// explicitly alongside the requested [`SumStrategy`].
    pub fn compile_sum(
        &self,
        plan: SubgroupSum,
        strategy: SumStrategy,
        options: CompileOptions,
    ) -> Result<AmdArtifact, Error> {
        self.target
            .validate()
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        if !options.optimize && options.contract {
            return Err(Error::Unsupported(
                "contraction requires optimization".into(),
            ));
        }
        if options.contract {
            return Err(Error::Unsupported(
                "AMD native backend does not admit floating-point contraction yet".into(),
            ));
        }
        if plan.block_x() != self.block_x {
            return Err(Error::Unsupported(format!(
                "subgroup plan block_x {} disagrees with compiler block_x {}",
                plan.block_x(),
                self.block_x
            )));
        }
        let schedule = match strategy {
            SumStrategy::ReadLane => SumSchedule::ReadLane,
            SumStrategy::Butterfly => SumSchedule::Butterfly,
        };
        amd_codegen::compile_sum(plan, schedule, self.target).map_err(map_codegen_err)
    }

    /// Emits a verified minimal exit kernel (`s_endpgm`) for target loader bring-up.
    pub fn compile_minimal_exit(&self) -> Result<AmdArtifact, Error> {
        self.target
            .validate()
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        amd_codegen::compile_minimal_exit(self.target, self.block_x).map_err(map_codegen_err)
    }
}

impl Backend for AmdCompiler {
    type Artifact = AmdArtifact;

    fn capabilities(&self) -> Capabilities {
        let profile = self.compiler_profile();
        Capabilities {
            max_block_x: profile.max_threads,
            max_parameter_bytes: Some(profile.max_parameter_bytes),
            logical_warp_size: kir::requirements::LOGICAL_WARP_SIZE,
            accepts_raw_imports: false,
            hardware: false,
        }
    }

    fn compile(
        &self,
        kernel: &VerifiedKernel,
        options: CompileOptions,
    ) -> Result<AmdArtifact, Error> {
        self.target
            .validate()
            .map_err(|e| Error::Unsupported(e.to_string()))?;
        if options.contract {
            return Err(Error::Unsupported(
                "AMD native backend does not admit floating-point contraction yet".into(),
            ));
        }
        let prepared = options.prepare(kernel)?;
        amd_codegen::compile_verified_kernel(&prepared, self.target, self.block_x)
            .map_err(map_codegen_err)
    }
}

fn map_codegen_err(err: CodegenError) -> Error {
    match err.stage {
        "requirements" | "lower" => Error::Unsupported(err.to_string()),
        _ => Error::Compilation(err.to_string()),
    }
}
