// SPDX-License-Identifier: MIT OR Apache-2.0
//! AMD CDNA3 (`gfx942`) admission, lowering, physical hazard verification, and HSACO emission
//! for minimal exit, builder-proven 32-bit copy, and structured `SubgroupSum` plans.

use std::time::Instant;

use amd_isa::{
    AmdArch, AmdInst, AmdTarget, Cdna3WaitCnt, ScalarSrc, Sgpr, SgprPair, SgprQuad, VecSrc, Vgpr,
    decode_program, encode_program,
};
use kir::builder::{Binding, Dtype, SubgroupSum, VerifiedKernel};
use kir::interp::FloatMode;
use kir::ir::{Alu, Memory, Op, Ordering, Scope, Space, Special, Terminator, Type};

use crate::artifact::{AmdArtifact, CodegenError, CompileReport, LaunchContract, SumSchedule};
use crate::hazards::{AbiLiveIns, verify_hazards_with_live_ins};
use crate::hsaco::{
    AbiLayout, HsacoSpec, emit_hsaco, register_high_water, verify_hsaco_against_contract,
};

/// Maximum `grid_x` such that `grid_x * block_x * 4 <= i32::MAX` (and `< u32::MAX`).
fn checked_max_grid_x(block_x: u32) -> Result<u32, CodegenError> {
    if block_x == 0 {
        return Err(CodegenError::new("requirements", "block_x must be nonzero"));
    }
    let bytes_per_group = u64::from(block_x) * 4;
    let max_bytes = u64::from(i32::MAX as u32);
    Ok((max_bytes / bytes_per_group) as u32)
}

/// Checks ABI live-ins, physical register def-before-use, implicit special registers
/// (`SCC`/`VCC`/`EXEC`/`M0`), asynchronous memory/DS wait hazards, CDNA3 Table 11 wait-state
/// separation rules, store completion before `S_ENDPGM`, and single terminal `S_ENDPGM`.
///
/// # Errors
/// Returns [`CodegenError`] at stage `"hazards"` if any physical hazard or undefined read is found.
pub fn verify_hazards(
    target: AmdTarget,
    abi: &AbiLayout,
    insts: &[AmdInst],
) -> Result<usize, CodegenError> {
    let live_ins = AbiLiveIns {
        enable_kernarg_ptr: abi.enable_kernarg_ptr,
        enable_workgroup_id_x: abi.enable_workgroup_id_x,
        enable_workitem_id_x: abi.enable_workitem_id_x,
    };
    verify_hazards_with_live_ins(target, live_ins, insts)
        .map_err(|e| CodegenError::new("hazards", e.to_string()))
}

fn emit_two_buffer_prologue(block_x: u32, insts: &mut Vec<AmdInst>) {
    // ABI live-ins on CDNA3 (gfx942):
    //   s[0:1] = kernarg_segment_ptr
    //   s2     = workgroup_id_x
    //   v0     = workitem_id_x
    // Load x -> s[4:5], y -> s[6:7] in a single 128-bit scalar load.
    insts.push(AmdInst::SLoad128 {
        dst: SgprQuad(4),
        base: SgprPair(0),
        offset: 0,
    });
    // s8 = workgroup_id_x * block_x (use shift for power-of-two block_x, else s_mul_i32).
    if block_x.is_power_of_two() {
        let sh = block_x.trailing_zeros() as i8;
        insts.push(AmdInst::SLshlB32 {
            dst: Sgpr(8),
            src: ScalarSrc::Sgpr(Sgpr(2)),
            shift: ScalarSrc::InlineInt(sh),
        });
    } else {
        insts.push(AmdInst::SMulI32 {
            dst: Sgpr(8),
            lhs: ScalarSrc::Sgpr(Sgpr(2)),
            rhs: ScalarSrc::from_u32(block_x),
        });
    }
    // v1 = global_id_x = s8 + v0 (keep v0 = tid_x intact for lane arithmetic)
    insts.push(AmdInst::VAddU32 {
        dst: Vgpr(1),
        lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(8))),
        rhs: Vgpr(0),
    });
    // v2 = byte_offset = global_id_x << 2
    insts.push(AmdInst::VLshlrevB32 {
        dst: Vgpr(2),
        shift: VecSrc::Scalar(ScalarSrc::InlineInt(2)),
        src: Vgpr(1),
    });
    // Wait for kernarg pointers s[4:7].
    insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)));
    // v3 = x[i]
    insts.push(AmdInst::GlobalLoadU32 {
        dst: Vgpr(3),
        vaddr: Vgpr(2),
        saddr: SgprPair(4),
        offset: 0,
    });
    // Wait for v3 before consuming it.
    insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)));
}

#[allow(clippy::too_many_arguments)]
fn finalize_artifact(
    target: AmdTarget,
    entry_name: &str,
    block_x: u32,
    abi: AbiLayout,
    logical_width: u32,
    schedule: &'static str,
    requires_disjoint_buffers: bool,
    insts: &[AmdInst],
    lower_us: u64,
) -> Result<AmdArtifact, CodegenError> {
    target
        .validate()
        .map_err(|e| CodegenError::new("requirements", e.to_string()))?;
    let max_grid_x = checked_max_grid_x(block_x)?;
    let wait_count = verify_hazards(target, &abi, insts)?;

    let t_enc = Instant::now();
    let code = encode_program(target.arch(), insts)
        .map_err(|e| CodegenError::new("encode", e.to_string()))?;
    let encode_us = t_enc.elapsed().as_micros() as u64;

    let t_ver = Instant::now();
    // Independently decode emitted bytes and re-check hazards + register high-water marks.
    let decoded = decode_program(target.arch(), &code)
        .map_err(|e| CodegenError::new("encode", format!("decode round-trip failed: {e}")))?;
    if decoded != insts {
        return Err(CodegenError::new(
            "encode",
            "decoded instructions do not match emitted instruction stream",
        ));
    }
    let _ = verify_hazards(target, &abi, &decoded)?;
    let (used_s, used_v) = register_high_water(&decoded);
    let min_abi_s = if abi.enable_kernarg_ptr && abi.enable_workgroup_id_x {
        3
    } else if abi.enable_kernarg_ptr {
        2
    } else {
        1
    };
    let sgpr_count = used_s.max(min_abi_s);
    let vgpr_count = used_v.max(1);
    if sgpr_count > u16::from(target.arch().max_sgpr()) + 1 {
        return Err(CodegenError::new(
            "allocate",
            format!(
                "SGPR demand {sgpr_count} exceeds target limit {}",
                u16::from(target.arch().max_sgpr()) + 1
            ),
        ));
    }
    if vgpr_count > u16::from(target.arch().max_vgpr()) + 1 {
        return Err(CodegenError::new(
            "allocate",
            format!("VGPR demand {vgpr_count} exceeds target limit 256"),
        ));
    }

    let contract = LaunchContract {
        entry_name: entry_name.to_owned(),
        block_x,
        max_grid_x,
        abi: abi.clone(),
        requires_disjoint_buffers,
        logical_width,
        physical_width: u32::from(target.wave_size()),
    };

    let hsaco_bytes = emit_hsaco(&HsacoSpec {
        target,
        entry_name: entry_name.to_owned(),
        block_x,
        abi,
        sgpr_count,
        vgpr_count,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        code: code.clone(),
    })?;
    let hsaco_info = verify_hsaco_against_contract(&hsaco_bytes, target, &contract)?;
    let verify_us = t_ver.elapsed().as_micros() as u64;

    let report = CompileReport {
        logical_width,
        physical_width: u32::from(target.wave_size()),
        schedule,
        code_bytes: code.len(),
        inst_count: decoded.len(),
        sgpr_count,
        vgpr_count,
        lds_bytes: 0,
        scratch_bytes: 0,
        wait_count,
        spill_count: 0,
        lower_us,
        encode_us,
        verify_us,
    };
    Ok(AmdArtifact::new_verified(
        hsaco_bytes,
        target,
        contract,
        report,
        hsaco_info,
    ))
}

/// Compiles a minimal exit kernel (`s_endpgm`) for MI300X bring-up testing.
///
/// # Errors
/// Returns [`CodegenError`] if geometry or target validation fails.
pub fn compile_minimal_exit(target: AmdTarget, block_x: u32) -> Result<AmdArtifact, CodegenError> {
    target
        .validate()
        .map_err(|e| CodegenError::new("requirements", e.to_string()))?;
    if block_x == 0 || block_x > 1024 || !block_x.is_multiple_of(u32::from(target.wave_size())) {
        return Err(CodegenError::new(
            "requirements",
            format!(
                "block_x {block_x} must be a positive multiple of wave_size {} in 1..=1024",
                target.wave_size()
            ),
        ));
    }
    let t0 = Instant::now();
    let insts = [AmdInst::SEndpgm];
    let lower_us = t0.elapsed().as_micros() as u64;
    finalize_artifact(
        target,
        "kir_main",
        block_x,
        AbiLayout::empty(),
        u32::from(target.wave_size()),
        "minimal_exit",
        false,
        &insts,
        lower_us,
    )
}

/// Compiles a standalone guarded 32-bit copy (`y[i] = x[i]`) for `gfx942` (CDNA3).
///
/// # Errors
/// Returns [`CodegenError`] if target or geometry is unsupported.
pub fn compile_copy_u32(target: AmdTarget, block_x: u32) -> Result<AmdArtifact, CodegenError> {
    target
        .validate()
        .map_err(|e| CodegenError::new("requirements", e.to_string()))?;
    if target.arch() != AmdArch::Cdna3 {
        return Err(CodegenError::new(
            "requirements",
            format!(
                "{} lowering awaits RDNA4 ttmp9 ABI qualification in AMD10",
                target.arch().processor()
            ),
        ));
    }
    if block_x == 0 || block_x > 1024 || !block_x.is_multiple_of(u32::from(target.wave_size())) {
        return Err(CodegenError::new(
            "requirements",
            format!(
                "block_x {block_x} must be a positive multiple of wave_size {} in 1..=1024",
                target.wave_size()
            ),
        ));
    }
    let t0 = Instant::now();
    let mut insts = Vec::with_capacity(12);
    emit_two_buffer_prologue(block_x, &mut insts);
    insts.push(AmdInst::GlobalStoreU32 {
        vaddr: Vgpr(2),
        data: Vgpr(3),
        saddr: SgprPair(6),
        offset: 0,
    });
    insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)));
    insts.push(AmdInst::SEndpgm);
    let lower_us = t0.elapsed().as_micros() as u64;

    finalize_artifact(
        target,
        "kir_main",
        block_x,
        AbiLayout::two_u32_buffers(),
        u32::from(target.wave_size()),
        "copy_u32",
        true,
        &insts,
        lower_us,
    )
}

/// Positive admission record returned by the shared AMD admission layer before code generation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AmdAdmission {
    pub target: AmdTarget,
    pub block_x: u32,
    pub pattern: &'static str,
}

/// Validates target legality, wave geometry, and logical subgroup width for a structured
/// [`SubgroupSum`] plan. Shared by both capability assessment and [`compile_sum`].
///
/// # Errors
/// Returns [`CodegenError`] at stage `"requirements"` if the plan/target combination is unsupported.
pub fn admit_sum(plan: SubgroupSum, target: AmdTarget) -> Result<AmdAdmission, CodegenError> {
    target
        .validate()
        .map_err(|e| CodegenError::new("requirements", e.to_string()))?;
    if target.arch() != AmdArch::Cdna3 {
        return Err(CodegenError::new(
            "requirements",
            format!(
                "{} lowering awaits RDNA4 ttmp9 ABI qualification in AMD10",
                target.arch().processor()
            ),
        ));
    }
    if plan.physical_width() != u32::from(target.wave_size()) {
        return Err(CodegenError::new(
            "requirements",
            format!(
                "subgroup plan physical_width {} disagrees with target wave_size {}",
                plan.physical_width(),
                target.wave_size()
            ),
        ));
    }
    let block_x = plan.block_x();
    if block_x == 0 || block_x > 1024 || !block_x.is_multiple_of(plan.physical_width()) {
        return Err(CodegenError::new(
            "requirements",
            format!("block_x {block_x} must be a positive multiple of wave width"),
        ));
    }
    let logical_w = plan.width();
    if logical_w != 32 && logical_w != 64 {
        return Err(CodegenError::new(
            "requirements",
            format!("unsupported logical subgroup width {logical_w}"),
        ));
    }
    Ok(AmdAdmission {
        target,
        block_x,
        pattern: if logical_w == 32 {
            "subgroup_sum_logical32"
        } else {
            "subgroup_sum_native64"
        },
    })
}

/// Compiles a structured wrapping `u32` [`SubgroupSum`] plan directly to native `gfx942` HSACO V5
/// without Clang, LLVM, or LLD.
///
/// Supports BOTH `Logical32` (two independent 32-lane sums per 64-lane wave) and `Native` (one
/// 64-lane sum per wave) under BOTH [`SumSchedule::ReadLane`] and [`SumSchedule::Butterfly`].
///
/// # Errors
/// Returns [`CodegenError`] if the plan/target combination is unsupported or verification fails.
pub fn compile_sum(
    plan: SubgroupSum,
    schedule: SumSchedule,
    target: AmdTarget,
) -> Result<AmdArtifact, CodegenError> {
    let _ = admit_sum(plan, target)?;
    let block_x = plan.block_x();
    let logical_w = plan.width();

    let t0 = Instant::now();
    let mut insts = Vec::with_capacity(160);
    emit_two_buffer_prologue(block_x, &mut insts);

    // At this point:
    //   v0 = tid_x, v2 = byte_offset (4 * i), v3 = x[i], s[6:7] = y pointer.
    let result_vgpr = match schedule {
        SumSchedule::ReadLane => {
            // Accumulate lower 32 lanes (0..32) into s10.
            insts.push(AmdInst::VReadlaneB32 {
                dst: Sgpr(10),
                src: Vgpr(3),
                lane: ScalarSrc::InlineInt(0),
            });
            for lane in 1..32i8 {
                insts.push(AmdInst::VReadlaneB32 {
                    dst: Sgpr(11),
                    src: Vgpr(3),
                    lane: ScalarSrc::InlineInt(lane),
                });
                insts.push(AmdInst::SAddU32 {
                    dst: Sgpr(10),
                    lhs: ScalarSrc::Sgpr(Sgpr(10)),
                    rhs: ScalarSrc::Sgpr(Sgpr(11)),
                });
            }
            if logical_w == 64 {
                // Continue accumulating upper 32 lanes (32..64) into s10.
                for lane in 32..64i8 {
                    insts.push(AmdInst::VReadlaneB32 {
                        dst: Sgpr(11),
                        src: Vgpr(3),
                        lane: ScalarSrc::InlineInt(lane),
                    });
                    insts.push(AmdInst::SAddU32 {
                        dst: Sgpr(10),
                        lhs: ScalarSrc::Sgpr(Sgpr(10)),
                        rhs: ScalarSrc::Sgpr(Sgpr(11)),
                    });
                }
                insts.push(AmdInst::VMovB32 {
                    dst: Vgpr(4),
                    src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(10))),
                });
                Vgpr(4)
            } else {
                // Logical32 on wave64: accumulate upper 32 lanes (32..64) independently into s12.
                insts.push(AmdInst::VReadlaneB32 {
                    dst: Sgpr(12),
                    src: Vgpr(3),
                    lane: ScalarSrc::InlineInt(32),
                });
                for lane in 33..64i8 {
                    insts.push(AmdInst::VReadlaneB32 {
                        dst: Sgpr(11),
                        src: Vgpr(3),
                        lane: ScalarSrc::InlineInt(lane),
                    });
                    insts.push(AmdInst::SAddU32 {
                        dst: Sgpr(12),
                        lhs: ScalarSrc::Sgpr(Sgpr(12)),
                        rhs: ScalarSrc::Sgpr(Sgpr(11)),
                    });
                }
                // Move both half sums to VGPRs (respecting CDNA3 single constant-bus port on V_CNDMASK).
                insts.push(AmdInst::VMovB32 {
                    dst: Vgpr(4),
                    src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(10))),
                });
                insts.push(AmdInst::VMovB32 {
                    dst: Vgpr(5),
                    src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(12))),
                });
                // v6 = tid_x & 32; vcc = (v6 != 0); v4 = vcc ? v5 (upper) : v4 (lower)
                insts.push(AmdInst::VAndB32 {
                    dst: Vgpr(6),
                    lhs: VecSrc::Scalar(ScalarSrc::InlineInt(32)),
                    rhs: Vgpr(0),
                });
                insts.push(AmdInst::VCmpNeU32 {
                    lhs: VecSrc::Scalar(ScalarSrc::InlineInt(0)),
                    rhs: Vgpr(6),
                });
                insts.push(AmdInst::VCndMaskB32 {
                    dst: Vgpr(4),
                    false_src: VecSrc::Vgpr(Vgpr(4)),
                    true_src: Vgpr(5),
                });
                Vgpr(4)
            }
        }
        SumSchedule::Butterfly => {
            // lane = tid_x & 63 (preserves bit 5 = half_base, so XOR with 1,2,4,8,16 stays in half!)
            insts.push(AmdInst::VAndB32 {
                dst: Vgpr(4),
                lhs: VecSrc::Scalar(ScalarSrc::InlineInt(63)),
                rhs: Vgpr(0),
            });
            for dist in [1i8, 2, 4, 8, 16] {
                insts.push(AmdInst::VXorB32 {
                    dst: Vgpr(5),
                    lhs: VecSrc::Scalar(ScalarSrc::InlineInt(dist)),
                    rhs: Vgpr(4),
                });
                insts.push(AmdInst::VLshlrevB32 {
                    dst: Vgpr(5),
                    shift: VecSrc::Scalar(ScalarSrc::InlineInt(2)),
                    src: Vgpr(5),
                });
                insts.push(AmdInst::DsBpermuteB32 {
                    dst: Vgpr(6),
                    addr: Vgpr(5),
                    data: Vgpr(3),
                    offset: 0,
                });
                insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)));
                insts.push(AmdInst::VAddU32 {
                    dst: Vgpr(3),
                    lhs: VecSrc::Vgpr(Vgpr(6)),
                    rhs: Vgpr(3),
                });
            }
            if logical_w == 64 {
                // CDNA3 ISA Section 4.5 Table 11: 1 mandatory wait state (`s_nop 0`) between the
                // VALU `v_add_u32` writing v3 and `v_readlane_b32` reading v3.
                insts.push(AmdInst::SNop { count: 0 });
                // Join the two independent 32-lane half sums via wave-uniform readlane.
                insts.push(AmdInst::VReadlaneB32 {
                    dst: Sgpr(10),
                    src: Vgpr(3),
                    lane: ScalarSrc::InlineInt(0),
                });
                insts.push(AmdInst::VReadlaneB32 {
                    dst: Sgpr(11),
                    src: Vgpr(3),
                    lane: ScalarSrc::InlineInt(32),
                });
                insts.push(AmdInst::SAddU32 {
                    dst: Sgpr(10),
                    lhs: ScalarSrc::Sgpr(Sgpr(10)),
                    rhs: ScalarSrc::Sgpr(Sgpr(11)),
                });
                insts.push(AmdInst::VMovB32 {
                    dst: Vgpr(3),
                    src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(10))),
                });
            }
            Vgpr(3)
        }
    };

    insts.push(AmdInst::GlobalStoreU32 {
        vaddr: Vgpr(2),
        data: result_vgpr,
        saddr: SgprPair(6),
        offset: 0,
    });
    insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)));
    insts.push(AmdInst::SEndpgm);
    let lower_us = t0.elapsed().as_micros() as u64;

    finalize_artifact(
        target,
        "kir_main",
        block_x,
        AbiLayout::two_u32_buffers(),
        logical_w,
        schedule.as_str(),
        true,
        &insts,
        lower_us,
    )
}

/// Shared admission layer checking whether `kernel` is admitted by the current native AMD
/// compiler for `(target, block_x)`.
///
/// Shared verbatim by both capability assessment (`kir_runtime::amd::AmdCompiler::assess_kernel`)
/// and [`compile_verified_kernel`], preventing false positives between reporting and compilation.
///
/// # Errors
/// Returns [`CodegenError`] at stage `"requirements"` or `"lower"` on any unsupported kernel,
/// operation, storage mode, geometry, or target.
pub fn admit_verified_kernel(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
) -> Result<AmdAdmission, CodegenError> {
    target
        .validate()
        .map_err(|e| CodegenError::new("requirements", e.to_string()))?;
    if target.arch() != AmdArch::Cdna3 {
        return Err(CodegenError::new(
            "requirements",
            format!(
                "{} lowering awaits RDNA4 ttmp9 ABI qualification in AMD10",
                target.arch().processor()
            ),
        ));
    }
    if block_x == 0 || block_x > 1024 || !block_x.is_multiple_of(u32::from(target.wave_size())) {
        return Err(CodegenError::new(
            "requirements",
            format!(
                "block_x {block_x} must be a positive multiple of wave_size {} in 1..=1024",
                target.wave_size()
            ),
        ));
    }
    if !kernel.is_pointwise() {
        return Err(CodegenError::new(
            "requirements",
            "only builder-proven pointwise kernels are admitted (raw imports rejected)",
        ));
    }
    let k = kernel.kernel();
    if k.layout.shared != 0 || k.layout.local != 0 || !k.data.is_empty() {
        return Err(CodegenError::new(
            "requirements",
            "nonzero shared/local/static module storage is unsupported in AMD06",
        ));
    }
    let reqs = kernel.requirements(FloatMode::Ptx);
    if reqs.logical_width().is_some() || reqs.possible_split_barrier().is_some() {
        return Err(CodegenError::new(
            "requirements",
            "subgroup observations must use structured compile_sum in AMD06",
        ));
    }
    for req in reqs.operations() {
        let op = req.operation.op;
        let allowed = match op {
            Op::Const(_) | Op::Address => true,
            Op::Special(Special::CtaidX | Special::NtidX | Special::TidX) => true,
            Op::Alu {
                kind: Alu::Add | Alu::Mul | Alu::Mad | Alu::Shl,
                ..
            } => req
                .operation
                .outputs
                .iter()
                .all(|&t| matches!(t, Type::I32 | Type::I64)),
            Op::Convert { .. } => req
                .operation
                .outputs
                .iter()
                .all(|&t| matches!(t, Type::I32 | Type::I64)),
            Op::Load(Memory {
                scope: Scope::Gpu | Scope::Cta,
                order: Ordering::Relaxed,
            }) => matches!(
                req.operation.inputs.first().map(|o| o.ty),
                Some(Type::Ptr(Space::Global | Space::Param))
            ),
            Op::Store(Memory {
                scope: Scope::Gpu | Scope::Cta,
                order: Ordering::Relaxed,
            }) => matches!(
                req.operation.inputs.first().map(|o| o.ty),
                Some(Type::Ptr(Space::Global))
            ),
            _ => false,
        };
        if !allowed {
            let site = req.sites[0];
            return Err(CodegenError::new(
                "requirements",
                format!(
                    "unsupported operation `{op:?}` at block ^{} inst {}",
                    site.block, site.instruction
                ),
            ));
        }
    }
    if k.blocks.len() != 1 || k.blocks[0].term != Terminator::Return {
        return Err(CodegenError::new(
            "requirements",
            "only straight-line single-exit kernels are admitted",
        ));
    }

    // Check bindings: exact two-buffer u32 copy `[Input(U32), InOut(U32)]`.
    let bindings = kernel.bindings();
    if bindings != [Binding::Input(Dtype::U32), Binding::InOut(Dtype::U32)] {
        return Err(CodegenError::new(
            "requirements",
            "only [Input(U32), InOut(U32)] typed copy kernels are admitted in AMD06",
        ));
    }

    // Verify parameter layout matches the two-pointer 16-byte ABI (`x` @ 0, `y` @ 8).
    if k.layout.param != 16
        || k.params.len() != 2
        || k.params[0].offset != 0
        || k.params[0].size != 8
        || k.params[1].offset != 8
        || k.params[1].size != 8
    {
        return Err(CodegenError::new(
            "lower",
            "parameter layout does not match [x@0:u64, y@8:u64]",
        ));
    }

    // Verify exact SSA dataflow: strictly `y[global_id_x] = x[global_id_x]` with relaxed global
    // 32-bit load from param offset 0 (`x`) and store to param offset 8 (`y`), no hidden effects.
    let mut val_types = std::collections::HashMap::new();
    let mut const_u64 = std::collections::HashMap::new();
    let mut param_ptrs = std::collections::HashMap::new();
    let mut param_bases = std::collections::HashMap::new();
    let mut special_vals = std::collections::HashMap::new();
    let mut gid_vals = std::collections::HashSet::new();
    let mut wide_gid_vals = std::collections::HashSet::new();
    let mut byte_off_vals = std::collections::HashSet::new();
    let mut addr_origins = std::collections::HashMap::new();
    let mut global_ptrs = std::collections::HashMap::new();

    let mut global_loads = 0usize;
    let mut global_stores = 0usize;
    let mut loaded_val = None;
    let mut stored_val = None;
    let mut load_slot = None;
    let mut store_slot = None;

    for inst in &k.blocks[0].insts {
        for r in &inst.results {
            val_types.insert(r.id, r.ty);
        }
        let def = inst.results.first().map(|r| (r.id, r.ty));
        match (&inst.op, def) {
            (Op::Const(v), Some((id, Type::I64))) => {
                const_u64.insert(id, *v);
            }
            (Op::Special(sp), Some((id, Type::I32))) => {
                special_vals.insert(id, *sp);
            }
            (Op::Address, Some((id, Type::Ptr(Space::Param)))) => {
                if let Some(&off) = inst.args.first().and_then(|a| const_u64.get(a)) {
                    param_ptrs.insert(id, off);
                }
            }
            (Op::Address, Some((id, Type::Ptr(Space::Global)))) => {
                if let Some(&slot) = inst.args.first().and_then(|a| addr_origins.get(a)) {
                    global_ptrs.insert(id, slot);
                }
            }
            (Op::Alu { kind: Alu::Mad, .. }, Some((id, Type::I32))) if inst.args.len() == 3 => {
                let s0 = special_vals.get(&inst.args[0]).copied();
                let s1 = special_vals.get(&inst.args[1]).copied();
                let s2 = special_vals.get(&inst.args[2]).copied();
                let mul_ok = matches!(
                    (s0, s1),
                    (Some(Special::CtaidX), Some(Special::NtidX))
                        | (Some(Special::NtidX), Some(Special::CtaidX))
                );
                if mul_ok && s2 == Some(Special::TidX) {
                    gid_vals.insert(id);
                }
            }
            (Op::Convert { .. }, Some((id, Type::I64))) if inst.args.len() == 1 => {
                if gid_vals.contains(&inst.args[0]) {
                    wide_gid_vals.insert(id);
                }
            }
            (Op::Alu { kind: Alu::Mul, .. }, Some((id, Type::I64))) if inst.args.len() == 2 => {
                let a = inst.args[0];
                let b = inst.args[1];
                let scaled = (wide_gid_vals.contains(&a) && const_u64.get(&b) == Some(&4))
                    || (wide_gid_vals.contains(&b) && const_u64.get(&a) == Some(&4));
                if scaled {
                    byte_off_vals.insert(id);
                }
            }
            (Op::Alu { kind: Alu::Shl, .. }, Some((id, Type::I64))) if inst.args.len() == 2 => {
                if wide_gid_vals.contains(&inst.args[0]) && const_u64.get(&inst.args[1]) == Some(&2)
                {
                    byte_off_vals.insert(id);
                }
            }
            (Op::Alu { kind: Alu::Add, .. }, Some((id, Type::I64))) if inst.args.len() == 2 => {
                let a = inst.args[0];
                let b = inst.args[1];
                if let Some(&slot) = param_bases.get(&a)
                    && byte_off_vals.contains(&b)
                {
                    addr_origins.insert(id, slot);
                } else if let Some(&slot) = param_bases.get(&b)
                    && byte_off_vals.contains(&a)
                {
                    addr_origins.insert(id, slot);
                }
            }
            (
                Op::Load(Memory {
                    scope: Scope::Gpu | Scope::Cta,
                    order: Ordering::Relaxed,
                }),
                Some((id, ty)),
            ) => {
                let ptr_id = inst.args.first().copied();
                let ptr_ty = ptr_id.and_then(|p| val_types.get(&p)).copied();
                if ptr_ty == Some(Type::Ptr(Space::Param)) && ty == Type::I64 {
                    if let Some(off) = ptr_id.and_then(|p| param_ptrs.get(&p)).copied() {
                        param_bases.insert(id, off);
                    }
                } else if ptr_ty == Some(Type::Ptr(Space::Global)) {
                    if inst.results.len() != 1 || ty != Type::I32 {
                        return Err(CodegenError::new(
                            "lower",
                            "only 32-bit global u32 loads are admitted",
                        ));
                    }
                    global_loads += 1;
                    loaded_val = Some(id);
                    load_slot = ptr_id.and_then(|p| global_ptrs.get(&p)).copied();
                }
            }
            (
                Op::Store(Memory {
                    scope: Scope::Gpu | Scope::Cta,
                    order: Ordering::Relaxed,
                }),
                None,
            ) => {
                if inst.args.len() != 2 {
                    return Err(CodegenError::new("lower", "malformed global store"));
                }
                global_stores += 1;
                store_slot = global_ptrs.get(&inst.args[0]).copied();
                stored_val = Some(inst.args[1]);
            }
            _ => {}
        }
    }
    if global_loads != 1
        || global_stores != 1
        || loaded_val != stored_val
        || load_slot != Some(0)
        || store_slot != Some(8)
    {
        return Err(CodegenError::new(
            "lower",
            "kernel does not match strict one-element-per-lane `y[gid] = x[gid]` u32 copy",
        ));
    }

    Ok(AmdAdmission {
        target,
        block_x,
        pattern: "copy_u32",
    })
}

/// Admits and compiles a verified builder-constructed KIR kernel for `gfx942`.
///
/// Uses [`admit_verified_kernel`] directly so admission and compilation cannot disagree.
///
/// # Errors
/// Returns [`CodegenError`] at stage `"requirements"` or `"lower"` on any unsupported kernel.
pub fn compile_verified_kernel(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
) -> Result<AmdArtifact, CodegenError> {
    let _ = admit_verified_kernel(kernel, target, block_x)?;
    compile_copy_u32(target, block_x)
}
