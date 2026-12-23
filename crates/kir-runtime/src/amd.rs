// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline native AMD compiler adapter (`Backend` with `Artifact = AmdArtifact`).
//!
//! Compiles verified KIR kernels and structured [`SubgroupSum`] plans directly to verified
//! standalone HSACO V5 code objects without Clang, LLVM, LLD, ROCm, Python, or a live GPU.

mod client;
mod session;
pub use session::KfdSession;

use crate::capability::{MAX_WORKGROUP_THREADS, TargetEnvironment, WarpBarriers};
use crate::cross::SumStrategy;
use crate::{Backend, Capabilities, CompileOptions, Error, SubgroupSum, VerifiedKernel};
use kir::interp::FloatMode;

pub use amd_codegen::general::{Program as GeneralProgram, ReusableProgram};
pub use amd_codegen::{
    AmdAdmission, AmdArtifact, CodegenError, CompileReport, LaunchContract, SimError, SimReport,
    SumSchedule, TargetResources, admit_sum, admit_verified_kernel, simulate_minimal_exit,
    simulate_two_buffer_inout_u32, simulate_two_buffer_u32,
};
pub use amd_codegen::{F32Schedule, simulate_pointwise_f32};
pub use amd_codegen::{Fp64Program, Fp64Schedule, simulate_fp64};
pub use amd_codegen::{MatrixProgram, MatrixSchedule, PanelTransfer, simulate_matrix};
pub use amd_codegen::{TensorProgram, simulate_tensor};
pub use amd_isa::{AmdArch, AmdTarget};
pub use kir::builder::{Fp64Plan, MatrixInput, MatrixPlan};
pub use kir::builder::{TensorLayout, TensorPlan};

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
    /// Full-profile hardware qualification. The AMD08 fixture suite covers only a subset.
    pub qualified: Option<TargetEnvironment>,
}

/// Offline native AMD compiler implementing [`Backend`] without invoking Clang or LLVM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AmdCompiler {
    pub target: AmdTarget,
    pub block_x: u32,
}

impl AmdCompiler {
    /// Compile raw verified KIR through the bounded CDNA SSA compiler.
    /// The configured width is logical. Launch using the physical contract.
    pub fn compile_general(&self, kernel: &kir::ir::Kernel) -> Result<GeneralProgram, Error> {
        amd_codegen::general::compile(kernel, self.target, [self.block_x, 1, 1], true)
            .map_err(Error::Unsupported)
    }

    /// Compile for the selected block width with runtime grid, arguments and arena.
    pub fn compile_reusable(&self, kernel: &kir::ir::Kernel) -> Result<ReusableProgram, Error> {
        amd_codegen::general::compile_reusable(kernel, self.target, [self.block_x, 1, 1])
            .map_err(Error::Unsupported)
    }

    /// Specialize bounded control flow and addresses for one fixed logical launch.
    /// Buffer contents remain runtime inputs to the emitted program.
    pub fn compile_general_for_launch(
        &self,
        kernel: &kir::ir::Kernel,
        launch: kir::interp::Launch,
        params: &[u8],
        buffers: &[(usize, usize)],
    ) -> Result<GeneralProgram, Error> {
        if launch.block != [self.block_x, 1, 1] {
            return Err(Error::Unsupported(
                "logical launch width differs from compiler profile".into(),
            ));
        }
        amd_codegen::general::compile_for_launch(kernel, self.target, launch, params, buffers)
            .map_err(Error::Unsupported)
    }

    /// Targets Instinct MI300X (`gfx942:sramecc+`, CDNA3, physical wave64).
    #[must_use]
    pub const fn mi300x(block_x: u32) -> Self {
        Self {
            target: AmdTarget::mi300x(),
            block_x,
        }
    }

    /// Targets Instinct MI350X (`gfx950:sramecc+`, CDNA4, physical wave64).
    #[must_use]
    pub const fn mi350x(block_x: u32) -> Self {
        Self {
            target: AmdTarget::mi350x(),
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
            (AmdArch::Cdna3 | AmdArch::Cdna4, _) => TargetEnvironment {
                name: if matches!(self.target.arch(), AmdArch::Cdna4) {
                    "amd-gfx950-device"
                } else {
                    "amd-gfx942-device"
                },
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
                max_shared_bytes: if matches!(self.target.arch(), AmdArch::Cdna4) {
                    160 * 1024
                } else {
                    64 * 1024
                },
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
    /// workgroup barriers = false, direct parameter ABI = 16 B on CDNA, and RDNA4 lowering
    /// deferred to AMD10).
    #[must_use]
    pub const fn compiler_profile(&self) -> TargetEnvironment {
        match (self.target.arch(), self.target.wave_size()) {
            (AmdArch::Cdna3 | AmdArch::Cdna4, _) => TargetEnvironment {
                name: if matches!(self.target.arch(), AmdArch::Cdna4) {
                    "amd-gfx950-compiler"
                } else {
                    "amd-gfx942-compiler"
                },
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

    /// Full-profile hardware qualification. The AMD08 fixture suite covers only a subset.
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

    /// Compile a structured sum with an explicit target-specific schedule.
    pub fn compile_sum_schedule(
        &self,
        plan: SubgroupSum,
        schedule: SumSchedule,
    ) -> Result<AmdArtifact, Error> {
        if plan.block_x() != self.block_x {
            return Err(Error::Unsupported("subgroup block mismatch".into()));
        }
        amd_codegen::compile_sum(plan, schedule, self.target).map_err(map_codegen_err)
    }

    /// Select a physical grid and artifact for equal-length, disjoint u32 buffers.
    /// Alignment is the guaranteed minimum in bytes for both device addresses.
    pub fn compile_for_u32_launch(
        &self,
        kernel: &VerifiedKernel,
        options: CompileOptions,
        elements: usize,
        alignment: u32,
    ) -> Result<(AmdArtifact, u32), Error> {
        if !options.optimize {
            let art = self.compile(kernel, options)?;
            let grid = art
                .contract()
                .grid_for_u32(elements, alignment)
                .map_err(map_codegen_err)?;
            return Ok((art, grid));
        }
        if options.contract {
            return Err(Error::Unsupported(
                "AMD native backend does not admit floating-point contraction yet".into(),
            ));
        }
        let prepared = options.prepare(kernel)?;
        amd_codegen::compile_for_u32_launch(
            &prepared,
            self.target,
            self.block_x,
            elements,
            alignment,
        )
        .map_err(map_codegen_err)
    }

    /// Compile verified two-buffer FP32 arithmetic with an explicit schedule.
    pub fn compile_for_f32_launch(
        &self,
        kernel: &VerifiedKernel,
        elements: usize,
        alignment: u32,
        schedule: F32Schedule,
    ) -> Result<(AmdArtifact, u32), Error> {
        amd_codegen::compile_for_f32_launch(
            kernel,
            self.target,
            self.block_x,
            elements,
            alignment,
            schedule,
        )
        .map_err(map_codegen_err)
    }

    /// Fuse pointwise updates when intermediate Y values are unobservable.
    pub fn compile_fused_f32_launch(
        &self,
        stages: &[&VerifiedKernel],
        elements: usize,
        alignment: u32,
        schedule: F32Schedule,
    ) -> Result<(AmdArtifact, u32), Error> {
        amd_codegen::compile_fused_f32_launch(
            stages,
            self.target,
            self.block_x,
            elements,
            alignment,
            schedule,
        )
        .map_err(map_codegen_err)
    }

    /// Compile using the caller's block size and explicit cooperative schedule.
    pub fn compile_matrix(
        &self,
        plan: MatrixPlan,
        schedule: MatrixSchedule,
    ) -> Result<MatrixProgram, Error> {
        amd_codegen::compile_matrix(plan, self.target, self.block_x, schedule)
            .map_err(map_codegen_err)
    }

    /// One CUDA warp maps to one CDNA wave. The four pointers retain CUDA layouts.
    pub fn compile_tensor(&self, plan: TensorPlan) -> Result<TensorProgram, Error> {
        amd_codegen::compile_tensor(plan, self.target, self.block_x).map_err(map_codegen_err)
    }

    /// Lower and validate an entire PTX tile entry before emitting any machine code.
    pub fn compile_ptx_tensor(&self, source: &str, entry: &str) -> Result<TensorProgram, Error> {
        let module = kir::ptx::lower(source).map_err(|e| Error::Unsupported(e.to_string()))?;
        let kernel = module
            .kernel(entry)
            .ok_or_else(|| Error::Unsupported(format!("unknown PTX entry {entry}")))?;
        let plan =
            TensorPlan::from_kernel(kernel).map_err(|e| Error::Unsupported(e.to_string()))?;
        self.compile_tensor(plan)
    }

    /// The cooperative planner selects its own physical block size. Always
    /// read the compiled block from artifact().contract().block_x before launch.
    pub fn compile_matrix_auto(&self, plan: MatrixPlan) -> Result<MatrixProgram, Error> {
        amd_codegen::compile_matrix_auto(plan, self.target).map_err(map_codegen_err)
    }

    /// Rebuild the selected matrix schedule for a matching device profile.
    /// The measured object pins the block size together with the code and ABI.
    pub fn compile_measured_matrix(
        &self,
        plan: MatrixPlan,
        variant: &str,
        measured: &[u8],
    ) -> Result<MatrixProgram, Error> {
        amd_codegen::compile_measured_matrix(plan, self.target, variant, measured)
            .map_err(map_codegen_err)
    }

    /// Choose a double-precision schedule without compiling multiple candidates.
    /// The MI350X defaults use the measured 128-thread P2 sweep. Other shapes
    /// use scalar tiles and conservative unrolling. No arithmetic is reassociated.
    pub fn compile_fp64_auto(&self, plan: Fp64Plan) -> Result<Fp64Program, Error> {
        let measured = self.target == AmdTarget::mi350x() && self.block_x == 128;
        let schedule = match plan {
            Fp64Plan::Dgemm { n } => {
                let (tile, pipeline) = match (measured, n) {
                    (true, 2048) => (8, true),
                    (true, 512 | 1024) => (2, false),
                    _ => (1, false),
                };
                Fp64Schedule::Matrix { tile, pipeline }
            }
            Fp64Plan::FmaChains { chains, steps } => {
                let limit = if measured && chains == 16 { 16 } else { 8 };
                let unroll = (1u32 << steps.trailing_zeros().min(4)).min(limit) as u8;
                Fp64Schedule::Chains {
                    unroll,
                    interleave: true,
                }
            }
            _ => Fp64Schedule::Pointwise,
        };
        self.compile_fp64(plan, schedule)
    }

    /// Lower a validated double-precision plan. Scheduling never changes the summation order.
    pub fn compile_fp64(
        &self,
        plan: Fp64Plan,
        schedule: Fp64Schedule,
    ) -> Result<Fp64Program, Error> {
        amd_codegen::compile_fp64(plan, self.target, self.block_x, schedule)
            .map_err(map_codegen_err)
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
        "launch" => Error::InvalidBinding(err.to_string()),
        "requirements" | "lower" => Error::Unsupported(err.to_string()),
        _ => Error::Compilation(err.to_string()),
    }
}

pub use amd_codegen::compose;
impl AmdCompiler {
    /// Compile the requested native ABI once. Bind measurements separately.
    pub fn compile_composed(
        &self,
        kernel: &kir::ir::Kernel,
        block: [u32; 3],
        route: compose::Route,
    ) -> Result<compose::Package, Error> {
        if block[0] != self.block_x {
            return Err(Error::Unsupported(
                "logical X differs from compiler profile".into(),
            ));
        }
        compose::Package::compile(kernel, self.target, block, route).map_err(Error::Unsupported)
    }
}
impl AmdCompiler {
    /// Explicit graph ownership. One flag per edge prevents fusion across observations.
    pub fn compose_graph(
        &self,
        stages: &[&VerifiedKernel],
        observable: &[bool],
    ) -> Result<compose::Graph, Error> {
        compose::Graph::compile(stages, observable, self.target, self.block_x)
            .map_err(Error::Unsupported)
    }
}

impl AmdCompiler {
    pub fn compose_sum(&self, plan: SubgroupSum) -> Result<compose::Reduction, Error> {
        if self.block_x != plan.block_x() {
            return Err(Error::Unsupported(
                "logical X differs from reduction plan".into(),
            ));
        }
        compose::Reduction::compile(plan, self.target).map_err(Error::Unsupported)
    }
    /// Like compile_matrix_auto, the planner owns physical launch dimensions.
    pub fn compose_matrix(
        &self,
        plan: MatrixPlan,
        layout: compose::Layout,
    ) -> Result<compose::Matrices, Error> {
        compose::Matrices::compile(plan, layout, self.target).map_err(Error::Unsupported)
    }
}
