// SPDX-License-Identifier: MIT OR Apache-2.0
//! AMD06: Lowering, admission, resource reporting, and hazard-rejection tests for `gfx942`.

use amd_codegen::{
    AbiLayout, SumSchedule, compile_copy_u32, compile_minimal_exit, compile_sum,
    compile_verified_kernel, verify_hazards,
};
use amd_isa::{
    AmdArch, AmdInst, AmdTarget, Cdna3WaitCnt, ScalarSrc, Sgpr, SgprPair, SgprQuad, VecSrc, Vgpr,
    decode_program,
};
use kir::builder::{KernelBuilder, SubgroupSum, SubgroupWidth};

#[test]
fn all_four_gfx942_sum_objects_and_copy_compile_without_llvm() {
    let target = AmdTarget::mi300x();

    let exit_art = compile_minimal_exit(target, 128).expect("minimal exit");
    assert_eq!(exit_art.report().code_bytes, 4);
    assert_eq!(exit_art.report().lds_bytes, 0);
    assert_eq!(exit_art.report().scratch_bytes, 0);

    // Builder-constructed typed u32 copy.
    let mut b = KernelBuilder::new("copy_u32");
    let x = b.input::<u32>("x");
    let y = b.inout::<u32>("y");
    let i = b.global_id_x_i32();
    let v = b.load(x, i);
    b.store(y, i, v);
    let copy_vk = b.finish().expect("verify copy");
    let copy_art = compile_verified_kernel(&copy_vk, target, 128).expect("compile copy");
    assert_eq!(copy_art.report().schedule, "copy_u32");
    assert_eq!(copy_art.report().spill_count, 0);

    // Direct copy matches builder copy byte-for-byte.
    let direct_copy = compile_copy_u32(target, 128).expect("direct copy");
    assert_eq!(copy_art.hsaco_bytes(), direct_copy.hsaco_bytes());

    // All 4 SubgroupSum variants on gfx942 (2 logical widths x 2 schedules).
    let plan32 = SubgroupSum::plan(SubgroupWidth::Logical32, 64, 128).expect("plan32");
    let plan64 = SubgroupSum::plan(SubgroupWidth::Native, 64, 128).expect("plan64");

    let l32_rl = compile_sum(plan32, SumSchedule::ReadLane, target).expect("l32 readlane");
    let l32_bf = compile_sum(plan32, SumSchedule::Butterfly, target).expect("l32 butterfly");
    let n64_rl = compile_sum(plan64, SumSchedule::ReadLane, target).expect("n64 readlane");
    let n64_bf = compile_sum(plan64, SumSchedule::Butterfly, target).expect("n64 butterfly");

    // Butterfly must be dramatically smaller than 64-round ReadLane on gfx942.
    assert!(l32_bf.report().code_bytes < l32_rl.report().code_bytes / 3);
    assert!(n64_bf.report().code_bytes < n64_rl.report().code_bytes / 3);
    assert_eq!(l32_bf.report().logical_width, 32);
    assert_eq!(n64_bf.report().logical_width, 64);

    // AMD-R02: Check emitted RSRC1 allocation fields match LLVM 23.1.5 controls for all 4 sums.
    //   l32_butterfly: 9 arch SGPR + 6 = 15 (sgran=1), 7 VGPR (vgran=0, step=8) -> RSRC1[9:0] = 0x040
    //   n64_butterfly: 12 arch SGPR + 6 = 18 (sgran=2), 7 VGPR (vgran=0, step=8) -> RSRC1[9:0] = 0x080
    //   l32_readlane:  13 arch SGPR + 6 = 19 (sgran=2), 7 VGPR (vgran=0, step=8) -> RSRC1[9:0] = 0x080
    //   n64_readlane:  12 arch SGPR + 6 = 18 (sgran=2), 5 VGPR (vgran=0, step=8) -> RSRC1[9:0] = 0x080
    assert_eq!(
        l32_bf.hsaco_info().descriptor.compute_pgm_rsrc1 & 0x3ff,
        0x040
    );
    assert_eq!(
        n64_bf.hsaco_info().descriptor.compute_pgm_rsrc1 & 0x3ff,
        0x080
    );
    assert_eq!(
        l32_rl.hsaco_info().descriptor.compute_pgm_rsrc1 & 0x3ff,
        0x080
    );
    assert_eq!(
        n64_rl.hsaco_info().descriptor.compute_pgm_rsrc1 & 0x3ff,
        0x080
    );
    assert_eq!(n64_bf.hsaco_info().descriptor.compute_pgm_rsrc3, 1);
    assert_eq!(n64_bf.hsaco_info().metadata_sgpr_count, 18);
    assert_eq!(l32_rl.hsaco_info().metadata_sgpr_count, 19);

    // AMD-R01: Verify n64_butterfly inserts `s_nop 0` immediately before `v_readlane_b32`.
    let n64_info = n64_bf.hsaco_info();
    let n64_insts = decode_program(
        AmdArch::Cdna3,
        &n64_bf.hsaco_bytes()
            [n64_info.code_file_offset..n64_info.code_file_offset + n64_info.code_bytes],
    )
    .expect("decode n64_bf");
    let first_rl = n64_insts
        .iter()
        .position(|i| matches!(i, AmdInst::VReadlaneB32 { .. }))
        .expect("n64_bf has v_readlane_b32");
    assert_eq!(n64_insts[first_rl - 1], AmdInst::SNop { count: 0 });
    for art in [&l32_rl, &l32_bf, &n64_rl, &n64_bf] {
        assert_eq!(art.report().physical_width, 64);
        assert_eq!(art.report().lds_bytes, 0);
        assert_eq!(art.report().scratch_bytes, 0);
        assert_eq!(art.report().spill_count, 0);
        assert!(art.report().wait_count >= 3);
    }
}

#[test]
fn admission_fails_closed_on_unsupported_kernels_and_targets() {
    let target = AmdTarget::mi300x();

    // Floating-point pointwise kernel must be rejected until FP numeric profile passes.
    let mut fb = KernelBuilder::new("fp_copy");
    let x = fb.input::<f32>("x");
    let y = fb.inout::<f32>("y");
    let i = fb.global_id_x_i32();
    let v = fb.load(x, i);
    let doubled = fb.add(v, v);
    fb.store(y, i, doubled);
    let fp_vk = fb.finish().expect("verify fp");
    let err = compile_verified_kernel(&fp_vk, target, 128).expect_err("fp must fail");
    assert_eq!(err.stage, "requirements");

    // Non-copy u32 arithmetic kernel rejected in AMD06.
    let mut ab = KernelBuilder::new("u32_add");
    let x = ab.input::<u32>("x");
    let y = ab.inout::<u32>("y");
    let i = ab.global_id_x_i32();
    let vx = ab.load(x, i);
    let vy = ab.load(y, i);
    let s = ab.add(vx, vy);
    ab.store(y, i, s);
    let add_vk = ab.finish().expect("verify u32_add");
    let err = compile_verified_kernel(&add_vk, target, 128).expect_err("u32_add must fail");
    assert_eq!(err.stage, "lower");

    // Self-copy `y[i] = y[i]` must be rejected (must load from `x` @ offset 0, store to `y` @ 8).
    let mut sb = KernelBuilder::new("self_copy");
    let _x = sb.input::<u32>("x");
    let y = sb.inout::<u32>("y");
    let i = sb.global_id_x_i32();
    let vy = sb.load(y, i);
    sb.store(y, i, vy);
    let self_vk = sb.finish().expect("verify self_copy");
    let err = compile_verified_kernel(&self_vk, target, 128).expect_err("self_copy must fail");
    assert_eq!(err.stage, "lower");

    // Physical wave mismatch rejected.
    let plan_w32 = SubgroupSum::plan(SubgroupWidth::Logical32, 32, 128).expect("plan w32");
    let err =
        compile_sum(plan_w32, SumSchedule::Butterfly, target).expect_err("wave mismatch must fail");
    assert_eq!(err.stage, "requirements");

    // RDNA4 compile_sum cleanly deferred to AMD10 (explicit rejection, no silent wrong ABI).
    let rdna4 = AmdTarget::rx9070xt_wave32();
    let err =
        compile_sum(plan_w32, SumSchedule::Butterfly, rdna4).expect_err("rdna4 deferred to AMD10");
    assert_eq!(err.stage, "requirements");
}

#[test]
fn deleting_a_required_wait_is_rejected_by_hazard_verifier() {
    let target = AmdTarget::mi300x();
    let abi = AbiLayout::two_u32_buffers();

    // Valid copy sequence passes hazard verifier.
    let valid = vec![
        AmdInst::SLoad128 {
            dst: SgprQuad(4),
            base: SgprPair(0),
            offset: 0,
        },
        AmdInst::SLshlB32 {
            dst: Sgpr(8),
            src: ScalarSrc::Sgpr(Sgpr(2)),
            shift: ScalarSrc::InlineInt(7),
        },
        AmdInst::VAddU32 {
            dst: Vgpr(1),
            lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(8))),
            rhs: Vgpr(0),
        },
        AmdInst::VLshlrevB32 {
            dst: Vgpr(2),
            shift: VecSrc::Scalar(ScalarSrc::InlineInt(2)),
            src: Vgpr(1),
        },
        AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)),
        AmdInst::GlobalLoadU32 {
            dst: Vgpr(3),
            vaddr: Vgpr(2),
            saddr: SgprPair(4),
            offset: 0,
        },
        AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)),
        AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(2),
            data: Vgpr(3),
            saddr: SgprPair(6),
            offset: 0,
        },
        AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)),
        AmdInst::SEndpgm,
    ];
    assert_eq!(verify_hazards(target, &abi, &valid).expect("valid"), 3);

    // Delete lgkmcnt(0) -> unwaited SMEM hazard on s4.
    let mut no_lgkm = valid.clone();
    no_lgkm.remove(4);
    let err = verify_hazards(target, &abi, &no_lgkm).expect_err("missing lgkmcnt must fail");
    assert_eq!(err.stage, "hazards");
    assert!(err.message.contains("SMEM"), "{}", err.message);

    // Delete load vmcnt(0) -> unwaited VMEM hazard on v3.
    let mut no_vm = valid.clone();
    no_vm.remove(6);
    let err = verify_hazards(target, &abi, &no_vm).expect_err("missing vmcnt must fail");
    assert_eq!(err.stage, "hazards");
    assert!(err.message.contains("VMEM"), "{}", err.message);

    // Delete store vmcnt(0) -> unwaited store at S_ENDPGM.
    let mut no_store_wait = valid.clone();
    no_store_wait.remove(8);
    let err = verify_hazards(target, &abi, &no_store_wait).expect_err("unwaited store must fail");
    assert_eq!(err.stage, "hazards");
    assert!(err.message.contains("store"), "{}", err.message);

    // Delete lgkmcnt(0) after ds_bpermute in Butterfly -> unwaited DS hazard.
    let plan32 = SubgroupSum::plan(SubgroupWidth::Logical32, 64, 128).expect("plan32");
    let bf = compile_sum(plan32, SumSchedule::Butterfly, target).expect("bf");
    let info = bf.hsaco_info();
    let mut decoded = decode_program(
        AmdArch::Cdna3,
        &bf.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
    )
    .expect("decode bf");
    let ds_pos = decoded
        .iter()
        .position(|i| matches!(i, AmdInst::DsBpermuteB32 { .. }))
        .expect("has ds_bpermute");
    // Remove the lgkmcnt(0) immediately following the first ds_bpermute.
    decoded.remove(ds_pos + 1);
    let err = verify_hazards(target, &abi, &decoded).expect_err("missing DS wait must fail");
    assert_eq!(err.stage, "hazards");
    assert!(err.message.contains("DS"), "{}", err.message);

    // AMD-R01 regression: removing the mandatory `s_nop 0` before `v_readlane_b32` in
    // n64_butterfly MUST fail hazard verification!
    let plan64 = SubgroupSum::plan(SubgroupWidth::Native, 64, 128).expect("plan64");
    let n64_bf = compile_sum(plan64, SumSchedule::Butterfly, target).expect("n64_bf");
    let n64_info = n64_bf.hsaco_info();
    let mut n64_decoded = decode_program(
        AmdArch::Cdna3,
        &n64_bf.hsaco_bytes()
            [n64_info.code_file_offset..n64_info.code_file_offset + n64_info.code_bytes],
    )
    .expect("decode n64_bf");
    let nop_pos = n64_decoded
        .iter()
        .position(|i| matches!(i, AmdInst::SNop { count: 0 }))
        .expect("has s_nop 0");
    n64_decoded.remove(nop_pos);
    let err = verify_hazards(target, &abi, &n64_decoded).expect_err("missing s_nop 0 must fail");
    assert_eq!(err.stage, "hazards");
    assert!(err.message.contains("wait_state"), "{}", err.message);

    // AMD-R07 regression: S_ADDC_U32 reading undefined SCC MUST fail (even after S_MUL_I32).
    let undef_scc = vec![
        AmdInst::SMovB32 {
            dst: Sgpr(4),
            src: ScalarSrc::InlineInt(1),
        },
        AmdInst::SMulI32 {
            dst: Sgpr(5),
            lhs: ScalarSrc::Sgpr(Sgpr(4)),
            rhs: ScalarSrc::InlineInt(2),
        },
        AmdInst::SAddcU32 {
            dst: Sgpr(6),
            lhs: ScalarSrc::Sgpr(Sgpr(4)),
            rhs: ScalarSrc::Sgpr(Sgpr(5)),
        },
        AmdInst::SEndpgm,
    ];
    let err =
        verify_hazards(target, &AbiLayout::empty(), &undef_scc).expect_err("undef SCC must fail");
    assert_eq!(err.stage, "hazards");
    assert!(err.message.contains("SCC"), "{}", err.message);

    // Valid S_ADD_U32 -> S_ADDC_U32 defines SCC and passes.
    let valid_scc = vec![
        AmdInst::SMovB32 {
            dst: Sgpr(4),
            src: ScalarSrc::InlineInt(1),
        },
        AmdInst::SAddU32 {
            dst: Sgpr(5),
            lhs: ScalarSrc::Sgpr(Sgpr(4)),
            rhs: ScalarSrc::InlineInt(2),
        },
        AmdInst::SAddcU32 {
            dst: Sgpr(6),
            lhs: ScalarSrc::Sgpr(Sgpr(4)),
            rhs: ScalarSrc::Sgpr(Sgpr(5)),
        },
        AmdInst::SEndpgm,
    ];
    assert!(verify_hazards(target, &AbiLayout::empty(), &valid_scc).is_ok());

    // AMD-R11 regression: VALU writes SGPR (`v_readlane_b32`) -> VALU reads SGPR as scalar
    // constant (`v_mov_b32`) requires 2 wait states on CDNA3 (0 -> reject, 1 -> reject, 2 -> accept).
    let mut base_live = AbiLayout::empty();
    base_live.enable_workitem_id_x = true;
    for (nops, expect_ok) in [(None, false), (Some(0u8), false), (Some(1u8), true)] {
        let mut seq = vec![AmdInst::VReadlaneB32 {
            dst: Sgpr(4),
            src: Vgpr(0),
            lane: ScalarSrc::InlineInt(0),
        }];
        if let Some(c) = nops {
            seq.push(AmdInst::SNop { count: c });
        }
        seq.push(AmdInst::VMovB32 {
            dst: Vgpr(2),
            src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(4))),
        });
        seq.push(AmdInst::SEndpgm);
        let res = verify_hazards(target, &base_live, &seq);
        assert_eq!(
            res.is_ok(),
            expect_ok,
            "v_readlane->v_mov nops={nops:?}: {res:?}"
        );
    }

    // AMD-R11 regression: VALU writes VCC (`v_cmp_eq_u32`) -> VALU reads explicit `vcc_lo`
    // requires 2 wait states on CDNA3 (0 -> reject, 1 -> reject, 2 -> accept), while implicit
    // `v_cndmask_b32` remains 0 wait states.
    for (nops, expect_ok) in [(None, false), (Some(0u8), false), (Some(1u8), true)] {
        let mut seq = vec![AmdInst::VCmpEqU32 {
            lhs: VecSrc::Scalar(ScalarSrc::InlineInt(0)),
            rhs: Vgpr(0),
        }];
        if let Some(c) = nops {
            seq.push(AmdInst::SNop { count: c });
        }
        seq.push(AmdInst::VMovB32 {
            dst: Vgpr(2),
            src: VecSrc::Scalar(ScalarSrc::VccLo),
        });
        seq.push(AmdInst::SEndpgm);
        let res = verify_hazards(target, &base_live, &seq);
        assert_eq!(
            res.is_ok(),
            expect_ok,
            "v_cmp->v_mov(vcc_lo) nops={nops:?}: {res:?}"
        );
    }
}
