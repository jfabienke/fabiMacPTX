// SPDX-License-Identifier: MIT OR Apache-2.0
//! AMD CDNA3/4 (`gfx942` and `gfx950`) admission, lowering, physical hazard verification, and HSACO emission
//! for minimal exit, builder-proven 32-bit copy, and structured `SubgroupSum` plans.

use std::time::Instant;

use amd_isa::{
    AmdInst, AmdTarget, Cdna3WaitCnt, ScalarSrc, Sgpr, SgprPair, SgprQuad, VecSrc, Vgpr,
    decode_program, encode_program,
};
use kir::builder::{Binding, Dtype, SubgroupSum, VerifiedKernel};
use kir::interp::FloatMode;
use kir::ir::{Alu, Cmp, Memory, Op, Ordering, Scope, Space, Special, Terminator, Type};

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
/// (`SCC`/`VCC`/`EXEC`/`M0`), asynchronous memory/DS wait hazards, CDNA3/4 Table 11 wait-state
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
    emit_pointwise_prologue(block_x, insts, false, false);
}

pub(crate) fn emit_global_id(block_x: u32, insts: &mut Vec<AmdInst>) {
    // ABI live-ins on CDNA3/4 (gfx942 and gfx950):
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
}

fn emit_pointwise_prologue(block_x: u32, insts: &mut Vec<AmdInst>, wide: bool, reads_y: bool) {
    emit_global_id(block_x, insts);
    // Each work item owns either one u32 or four adjacent u32s.
    insts.push(AmdInst::VLshlrevB32 {
        dst: Vgpr(2),
        shift: VecSrc::Scalar(ScalarSrc::InlineInt(if wide { 4 } else { 2 })),
        src: Vgpr(1),
    });
    // Wait for kernarg pointers s[4:7].
    insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)));
    for (dst, saddr) in [
        (Vgpr(if wide { 4 } else { 3 }), SgprPair(4)),
        (Vgpr(if wide { 8 } else { 4 }), SgprPair(6)),
    ] {
        insts.push(if wide {
            AmdInst::GlobalLoadU32x4 {
                dst,
                vaddr: Vgpr(2),
                saddr,
                offset: 0,
            }
        } else {
            AmdInst::GlobalLoadU32 {
                dst,
                vaddr: Vgpr(2),
                saddr,
                offset: 0,
            }
        });
        if !reads_y {
            break;
        }
    }
    insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)));
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_artifact(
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
    let reusable = abi.kernarg_size == 72 && abi == crate::general::reusable_abi();
    let elements_per_work_item = u32::from(
        insts
            .iter()
            .map(|i| crate::hsaco::pointwise_width(i, reusable))
            .max()
            .unwrap_or(0)
            .max(1),
    );
    // The four-buffer tensor ABI computes one tile from the work-item ID alone.
    let max_grid_x = if abi.args.len() == 4 && !abi.enable_workgroup_id_x {
        1
    } else {
        checked_max_grid_x(block_x)? / elements_per_work_item
    };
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
        elements_per_work_item,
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
        group_segment_fixed_size: crate::hazards::lds_size(insts, block_x),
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
        lds_bytes: crate::hazards::lds_size(insts, block_x),
        scratch_bytes: 0,
        wait_count,
        spill_count: 0,
        spill_loads: 0,
        spill_stores: 0,
        rematerializations: 0,
        spill_frame_bytes: 0,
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

/// Compiles a minimal exit kernel (`s_endpgm`) for CDNA bring-up testing.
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

/// Compiles a standalone guarded 32-bit copy (`y[i] = x[i]`) for CDNA3/4.
///
/// # Errors
/// Returns [`CodegenError`] if target or geometry is unsupported.
pub fn compile_copy_u32(target: AmdTarget, block_x: u32) -> Result<AmdArtifact, CodegenError> {
    target
        .validate()
        .map_err(|e| CodegenError::new("requirements", e.to_string()))?;
    if !target.arch().is_cdna() {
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
    if !target.arch().is_cdna() {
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

/// Compiles a structured wrapping `u32` [`SubgroupSum`] plan directly to native CDNA3/4 HSACO V5
/// without Clang, LLVM, or LLD.
///
/// Supports BOTH `Logical32` (two independent 32-lane sums per 64-lane wave) and `Native` (one
/// 64-lane sum per wave) with additional gfx950 DPP and register variants.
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
                // Move both half sums to VGPRs (respecting CDNA single constant-bus port on V_CNDMASK).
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
        SumSchedule::Butterfly | SumSchedule::Dpp | SumSchedule::Register => {
            if schedule != SumSchedule::Butterfly {
                if target.arch() != amd_isa::AmdArch::Cdna4 {
                    return Err(CodegenError::new(
                        "requirements",
                        "register exchanges require gfx950",
                    ));
                }
                for perm in amd_isa::DppSum::ALL {
                    insts.extend([
                        AmdInst::SNop { count: 1 },
                        AmdInst::DppAdd { reg: Vgpr(3), perm },
                    ]);
                }
            }
            if schedule == SumSchedule::Register {
                // Copy the row sums, then exchange the upper and lower halves
                // between the two registers. The sum is broadcast to both halves.
                for half_wave in [false, true]
                    .into_iter()
                    .take(if logical_w == 64 { 2 } else { 1 })
                {
                    insts.extend([
                        AmdInst::VMovB32 {
                            dst: Vgpr(4),
                            src: VecSrc::Vgpr(Vgpr(3)),
                        },
                        AmdInst::SNop { count: 1 },
                        AmdInst::PermlaneSwap {
                            dst: Vgpr(3),
                            src: Vgpr(4),
                            half_wave,
                        },
                        AmdInst::VAddU32 {
                            dst: Vgpr(3),
                            lhs: VecSrc::Vgpr(Vgpr(4)),
                            rhs: Vgpr(3),
                        },
                    ]);
                }
            } else {
                // lane = tid_x & 63 (preserves bit 5 = half_base, so XOR with 1,2,4,8,16 stays in half!)
                insts.push(AmdInst::VAndB32 {
                    dst: Vgpr(4),
                    lhs: VecSrc::Scalar(ScalarSrc::InlineInt(63)),
                    rhs: Vgpr(0),
                });
                for dist in [1i8, 2, 4, 8, 16] {
                    if schedule == SumSchedule::Dpp && dist != 16 {
                        continue;
                    }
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
                    // CDNA3/4 ISA Section 4.5 Table 11: 1 mandatory wait state (`s_nop 0`) between the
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
    Ok(plan_pointwise(kernel, target, block_x, false, None, false)?.0)
}

// Generate a bounded straight-line register plan during admission. Address SSA is
// checked independently of value SSA so integers cannot become arbitrary pointers.
fn plan_pointwise(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
    prefer_wide: bool,
    fp: Option<F32Schedule>,
    reuse: bool,
) -> Result<(AmdAdmission, Vec<AmdInst>), CodegenError> {
    target
        .validate()
        .map_err(|e| CodegenError::new("requirements", e.to_string()))?;
    if !target.arch().is_cdna() {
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
    let elem = if fp.is_some() {
        Type::Scalar(kir::ir::Scalar::F32)
    } else {
        Type::I32
    };
    for req in reqs.operations() {
        let op = req.operation.op;
        let allowed = match op {
            Op::Const(_)
            | Op::Address
            | Op::Select
            | Op::Cmp {
                kind: Cmp::Eq,
                ftz: false,
                ..
            } => true,
            Op::Special(Special::CtaidX | Special::NtidX | Special::TidX) => true,
            Op::Alu {
                kind: Alu::Add | Alu::Mul | Alu::Fma,
                float,
                ..
            } if fp.is_some() && req.operation.outputs == [elem] => {
                *float == kir::ir::Float::default()
            }
            Op::Alu {
                kind: Alu::Add | Alu::Mul | Alu::Mad | Alu::Shl | Alu::And | Alu::Or | Alu::Xor,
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

    let dtype = if fp.is_some() { Dtype::F32 } else { Dtype::U32 };
    let bindings = kernel.bindings();
    if bindings != [Binding::Input(dtype), Binding::InOut(dtype)] {
        return Err(CodegenError::new(
            "requirements",
            format!("expected [Input({dtype:?}), InOut({dtype:?})]"),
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

    // Every memory access must use the exact global ID and the 4-byte stride.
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

    let mut values = std::collections::HashMap::new();
    let mut comparisons = std::collections::HashMap::new();
    let mut body = Vec::new();
    let mut output = None;
    let (mut reads_x, mut reads_y) = (false, false);
    // Each SSA value maps to a consecutive VGPR tuple. Preserve the scalar
    // register budget for longer expressions instead of spilling or rejecting.
    let wide = prefer_wide
        && (fp.is_some()
            || k.blocks[0]
                .insts
                .iter()
                .filter(|i| {
                    i.results.first().is_some_and(|r| r.ty == Type::I32)
                        && matches!(
                            i.op,
                            Op::Const(_)
                                | Op::Select
                                | Op::Alu {
                                    kind: Alu::Add | Alu::Mul | Alu::And | Alu::Or | Alu::Xor,
                                    ..
                                }
                        )
                })
                .count()
                <= (64 - 12) / 4);
    let (x_reg, y_reg, first, words) = if wide {
        (Vgpr(4), Vgpr(8), 12, 4u8)
    } else {
        (Vgpr(3), Vgpr(4), 5, 1u8)
    };
    let mut fresh = (first..64).step_by(usize::from(words)).map(Vgpr);
    let mut alloc = || {
        fresh
            .next()
            .ok_or_else(|| CodegenError::new("lower", "pointwise VGPR budget exceeded"))
    };
    let invalid = || CodegenError::new("lower", "unproven value or address in pointwise kernel");

    // FP32 temporaries own disjoint complete tuples. X and Y remain
    // reserved because multiple loads may name the same input register.
    let mut last = std::collections::HashMap::new();
    let mut free = Vec::new();
    if reuse {
        for (ip, inst) in k.blocks[0].insts.iter().enumerate() {
            for arg in &inst.args {
                last.insert(*arg, ip);
            }
        }
    }
    for (ip, inst) in k.blocks[0].insts.iter().enumerate() {
        for r in &inst.results {
            val_types.insert(r.id, r.ty);
        }
        let def = inst.results.first().map(|r| (r.id, r.ty));
        match (&inst.op, def) {
            (Op::Alu { kind, .. }, Some((id, Type::Scalar(kir::ir::Scalar::F32))))
                if fp.is_some() =>
            {
                if reuse {
                    // Reads precede writes for each independent pair. Consume
                    // each last use once, even when both operands are equal.
                    for arg in &inst.args {
                        if last.get(arg) == Some(&ip)
                            && let Some(&v) = values.get(arg)
                            && v != x_reg
                            && v != y_reg
                        {
                            last.remove(arg);
                            free.push(v);
                        }
                    }
                }
                let dst = match free.pop() {
                    Some(v) => v,
                    None => alloc()?,
                };
                let pair = fp == Some(F32Schedule::Packed);
                for w in (0..words).step_by(if pair { 2 } else { 1 }) {
                    let reg = |j: usize| {
                        values
                            .get(&inst.args[j])
                            .map(|v: &Vgpr| Vgpr(v.0 + w))
                            .ok_or_else(invalid)
                    };
                    let (dst, a, b) = (Vgpr(dst.0 + w), reg(0)?, reg(1)?);
                    if pair {
                        use amd_isa::PackedF32Op as Op;
                        let op = match kind {
                            Alu::Add => Op::Add,
                            Alu::Mul => Op::Mul,
                            Alu::Fma => Op::Fma(reg(2)?),
                            _ => return Err(invalid()),
                        };
                        body.push(AmdInst::PackedF32 { op, dst, a, b });
                        continue;
                    }
                    body.push(match kind {
                        Alu::Add => AmdInst::VAddF32 {
                            dst,
                            lhs: VecSrc::Vgpr(a),
                            rhs: b,
                        },
                        Alu::Mul => AmdInst::VMulF32 {
                            dst,
                            lhs: VecSrc::Vgpr(a),
                            rhs: b,
                        },
                        Alu::Fma => AmdInst::VFmaF32 {
                            dst,
                            a,
                            b,
                            c: reg(2)?,
                        },
                        _ => return Err(invalid()),
                    });
                }
                values.insert(id, dst);
            }
            (Op::Const(v), Some((id, Type::I32))) => {
                let dst = alloc()?;
                for w in 0..words {
                    body.push(AmdInst::VMovB32 {
                        dst: Vgpr(dst.0 + w),
                        src: VecSrc::from_u32(*v as u32),
                    });
                }
                values.insert(id, dst);
            }
            (
                Op::Alu {
                    kind: kind @ (Alu::Add | Alu::Mul | Alu::And | Alu::Or | Alu::Xor),
                    ..
                },
                Some((id, Type::I32)),
            ) => {
                let lhs = *values.get(&inst.args[0]).ok_or_else(invalid)?;
                let rhs = *values.get(&inst.args[1]).ok_or_else(invalid)?;
                let dst = alloc()?;
                for w in 0..words {
                    let lhs = VecSrc::Vgpr(Vgpr(lhs.0 + w));
                    let rhs = Vgpr(rhs.0 + w);
                    let dst = Vgpr(dst.0 + w);
                    body.push(match kind {
                        Alu::Add => AmdInst::VAddU32 { dst, lhs, rhs },
                        Alu::Mul => AmdInst::VMulLoU32 {
                            dst,
                            lhs,
                            rhs: VecSrc::Vgpr(rhs),
                        },
                        Alu::And => AmdInst::VAndB32 { dst, lhs, rhs },
                        Alu::Or => AmdInst::VOrB32 { dst, lhs, rhs },
                        Alu::Xor => AmdInst::VXorB32 { dst, lhs, rhs },
                        _ => return Err(invalid()),
                    });
                }
                values.insert(id, dst);
            }
            (Op::Cmp { kind: Cmp::Eq, .. }, Some((id, Type::PRED))) => {
                let lhs = *values.get(&inst.args[0]).ok_or_else(invalid)?;
                let rhs = *values.get(&inst.args[1]).ok_or_else(invalid)?;
                comparisons.insert(id, (lhs, rhs));
            }
            (Op::Select, Some((id, Type::I32))) => {
                // Materialize the predicate at the use, since all compares share VCC.
                let &(lhs, rhs) = comparisons.get(&inst.args[0]).ok_or_else(invalid)?;
                let true_src = *values.get(&inst.args[1]).ok_or_else(invalid)?;
                let false_src = *values.get(&inst.args[2]).ok_or_else(invalid)?;
                let dst = alloc()?;
                for w in 0..words {
                    body.push(AmdInst::VCmpEqU32 {
                        lhs: VecSrc::Vgpr(Vgpr(lhs.0 + w)),
                        rhs: Vgpr(rhs.0 + w),
                    });
                    body.push(AmdInst::VCndMaskB32 {
                        dst: Vgpr(dst.0 + w),
                        false_src: VecSrc::Vgpr(Vgpr(false_src.0 + w)),
                        true_src: Vgpr(true_src.0 + w),
                    });
                }
                values.insert(id, dst);
            }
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
                    if inst.results.len() != 1 || ty != elem {
                        return Err(CodegenError::new(
                            "lower",
                            "global load type must match the launch binding",
                        ));
                    }
                    if output.is_some() {
                        return Err(invalid());
                    }
                    let reg = match ptr_id.and_then(|p| global_ptrs.get(&p)).copied() {
                        Some(0) => {
                            reads_x = true;
                            x_reg
                        }
                        Some(8) => {
                            reads_y = true;
                            y_reg
                        }
                        _ => return Err(invalid()),
                    };
                    values.insert(id, reg);
                } else {
                    return Err(invalid());
                }
            }
            (Op::Store(_), None) => {
                if output.is_some() || global_ptrs.get(&inst.args[0]) != Some(&8) {
                    return Err(invalid());
                }
                output = Some(*values.get(&inst.args[1]).ok_or_else(invalid)?);
            }
            _ => return Err(invalid()),
        }
    }
    let data = output.ok_or_else(invalid)?;
    if !reads_x || data == y_reg {
        return Err(invalid());
    }
    let pattern = match (data == x_reg && !reads_y && body.is_empty(), wide) {
        (true, false) => "copy_u32",
        (true, true) => "copy_u32x4",
        (false, false) => "pointwise_u32",
        (false, true) => "pointwise_u32x4",
    };
    let mut insts = Vec::with_capacity(body.len() + 11);
    emit_pointwise_prologue(block_x, &mut insts, wide, reads_y);
    insts.extend(body);
    insts.push(if wide {
        AmdInst::GlobalStoreU32x4 {
            vaddr: Vgpr(2),
            data,
            saddr: SgprPair(6),
            offset: 0,
        }
    } else {
        AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(2),
            data,
            saddr: SgprPair(6),
            offset: 0,
        }
    });
    insts.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)));
    insts.push(AmdInst::SEndpgm);
    Ok((
        AmdAdmission {
            target,
            block_x,
            pattern,
        },
        insts,
    ))
}

/// Admits and compiles a verified builder-constructed KIR kernel for CDNA3/4.
///
/// Shares its plan with [`admit_verified_kernel`] so admission and compilation cannot disagree.
///
/// # Errors
/// Returns [`CodegenError`] at stage `"requirements"` or `"lower"` on any unsupported kernel.
pub fn compile_verified_kernel(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
) -> Result<AmdArtifact, CodegenError> {
    compile_pointwise(kernel, target, block_x, false)
}

/// Compile a builder-proven pointwise program for two disjoint buffers.
/// `alignment` is the minimum guaranteed byte alignment of both device pointers.
/// Fall back to scalar for incomplete vector groups or high register pressure.
/// The returned grid counts physical workgroups, not logical elements.
pub fn compile_for_u32_launch(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
    elements: usize,
    alignment: u32,
) -> Result<(AmdArtifact, u32), CodegenError> {
    let prefer_wide = alignment >= 16
        && (1..=1024).contains(&block_x)
        && elements.is_multiple_of(4 * block_x as usize);
    let art = compile_pointwise(kernel, target, block_x, prefer_wide)?;
    let grid = art.contract().grid_for_u32(elements, alignment)?;
    Ok((art, grid))
}

/// Explicit arithmetic and memory width for verified gfx950 pointwise kernels.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum F32Schedule {
    Scalar,
    Wide,
    Packed,
}

/// Compile equal-sized, disjoint FP32 buffers. The caller must guarantee
/// complete groups and a common power-of-two minimum alignment in bytes.
pub fn compile_for_f32_launch(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
    elements: usize,
    alignment: u32,
    schedule: F32Schedule,
) -> Result<(AmdArtifact, u32), CodegenError> {
    compile_f32(
        kernel, target, block_x, elements, alignment, schedule, false,
    )
}

/// Fuse an ordered chain over the same disjoint X and Y buffers. Only the
/// final Y may be observed. Preserve explicit rounding at every operator.
pub fn compile_fused_f32_launch(
    stages: &[&VerifiedKernel],
    target: AmdTarget,
    block_x: u32,
    elements: usize,
    alignment: u32,
    schedule: F32Schedule,
) -> Result<(AmdArtifact, u32), CodegenError> {
    let Some((first, rest)) = stages.split_first() else {
        return Err(CodegenError::new("fusion", "empty FP32 chain"));
    };
    let fused = first
        .then_many(rest)
        .map_err(|e| CodegenError::new("fusion", e.to_string()))?;
    compile_f32(&fused, target, block_x, elements, alignment, schedule, true)
}

fn compile_f32(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
    elements: usize,
    alignment: u32,
    schedule: F32Schedule,
    reuse: bool,
) -> Result<(AmdArtifact, u32), CodegenError> {
    let art = emit_f32(kernel, target, block_x, schedule, reuse)?;
    let grid = art.contract().grid_for_f32(elements, alignment)?;
    Ok((art, grid))
}

pub(crate) fn emit_f32(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
    schedule: F32Schedule,
    reuse: bool,
) -> Result<AmdArtifact, CodegenError> {
    if target.arch() != amd_isa::AmdArch::Cdna4 {
        return Err(CodegenError::new(
            "requirements",
            "FP32 pointwise schedules require gfx950",
        ));
    }
    let now = Instant::now();
    let (_, code) = plan_pointwise(
        kernel,
        target,
        block_x,
        schedule != F32Schedule::Scalar,
        Some(schedule),
        reuse,
    )?;
    let label = match schedule {
        F32Schedule::Scalar => "f32_scalar",
        F32Schedule::Wide => "f32_wide",
        F32Schedule::Packed => "f32_packed",
    };
    finalize_artifact(
        target,
        "kir_main",
        block_x,
        AbiLayout::two_f32_buffers(),
        64,
        label,
        true,
        &code,
        now.elapsed().as_micros() as u64,
    )
}

fn compile_pointwise(
    kernel: &VerifiedKernel,
    target: AmdTarget,
    block_x: u32,
    prefer_wide: bool,
) -> Result<AmdArtifact, CodegenError> {
    let t = Instant::now();
    let (plan, insts) = plan_pointwise(kernel, target, block_x, prefer_wide, None, false)?;
    finalize_artifact(
        target,
        "kir_main",
        block_x,
        AbiLayout::two_u32_buffers(),
        u32::from(target.wave_size()),
        plan.pattern,
        true,
        &insts,
        t.elapsed().as_micros() as u64,
    )
}
