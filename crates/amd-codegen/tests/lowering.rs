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

    // A second relaxed load may read the original y element.
    let mut ab = KernelBuilder::new("u32_add");
    let x = ab.input::<u32>("x");
    let y = ab.inout::<u32>("y");
    let i = ab.global_id_x_i32();
    let vx = ab.load(x, i);
    let vy = ab.load(y, i);
    let s = ab.add(vx, vy);
    ab.store(y, i, s);
    let add_vk = ab.finish().expect("verify u32_add");
    let art = compile_verified_kernel(&add_vk, target, 128).expect("u32_add");
    assert_eq!(art.report().schedule, "pointwise_u32");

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

#[test]
fn pointwise_word_expressions_match_kir_and_host() {
    use kir::interp::{FloatMode, Launch, run_with_float_mode};
    let mut b = KernelBuilder::new("conditional_accumulate");
    let x = b.input::<u32>("x");
    let y = b.inout::<u32>("y");
    let i = b.global_id_x_i32();
    let a = b.load(x, i);
    let z = b.load(y, i);
    let one = b.constant(1u32);
    let zero = b.constant(0u32);
    let factor = b.constant(0x9e37_79b9u32);
    let product = b.mul(a, factor);
    let updated = b.add(product, z);
    let parity = b.and_u32(a, one);
    let bits = b.or_u32(a, one);
    let odd = b.xor_u32(bits, z);
    let v = b.select_eq_u32(parity, zero, updated, odd);
    b.store(y, i, v);
    let vk = b.finish().expect("verify");
    let x: Vec<u32> = (0..384u32).map(|i| i.wrapping_mul(65537)).collect();
    let y: Vec<u32> = (0..384u32).map(|i| !i).collect();
    let reference: Vec<u32> = x
        .iter()
        .zip(&y)
        .map(|(&a, &z)| {
            if a & 1 == 0 {
                a.wrapping_mul(0x9e37_79b9).wrapping_add(z)
            } else {
                (a | 1) ^ z
            }
        })
        .collect();
    let mut global: Vec<u8> = x.iter().chain(&y).flat_map(|w| w.to_le_bytes()).collect();
    let params = [0u64.to_le_bytes(), 1536u64.to_le_bytes()].concat();
    run_with_float_mode(
        vk.kernel(),
        Launch {
            grid: [2, 1, 1],
            block: [192, 1, 1],
            dynamic_shared: 0,
            step_limit: 1_000_000,
        },
        &params,
        &mut global,
        &[],
        FloatMode::Ptx,
    )
    .expect("interpreter");
    let got: Vec<_> = global[1536..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    assert_eq!(got, reference);
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        for kernel in [&vk, &vk.optimized(false).expect("optimize")] {
            let art = compile_verified_kernel(kernel, target, 192).expect("lower");
            let (out, _) =
                amd_codegen::simulate_two_buffer_inout_u32(&art, 2, &x, &y).expect("simulate");
            assert_eq!(out, reference);
            let (wide, g) = amd_codegen::compile_for_u32_launch(kernel, target, 192, 1536, 16)
                .expect("vectorized");
            assert_eq!(g, 2);
            let (out, _) =
                amd_codegen::simulate_two_buffer_inout_u32(&wide, g, &x.repeat(4), &y.repeat(4))
                    .expect("wide simulate");
            assert_eq!(out, reference.repeat(4));
        }
    }
}

#[test]
fn pointwise_rejects_excess_registers_and_multiple_stores() {
    for overflow in [true, false] {
        let mut b = KernelBuilder::new("unadmitted");
        let x = b.input::<u32>("x");
        let y = b.inout::<u32>("y");
        let i = b.global_id_x_i32();
        let mut a = b.load(x, i);
        if overflow {
            for _ in 0..60 {
                a = b.add(a, a);
            }
        } else {
            b.store(y, i, a);
        }
        b.store(y, i, a);
        let kernel = b.finish().expect("verify");
        assert!(amd_codegen::admit_verified_kernel(&kernel, AmdTarget::mi350x(), 128).is_err());
        assert!(compile_verified_kernel(&kernel, AmdTarget::mi350x(), 128).is_err());
    }
}

#[test]
fn wide_launch_tracks_grid_tuple_hazards_and_last_word() {
    let mut b = KernelBuilder::new("copy");
    let x = b.input::<u32>("x");
    let y = b.inout::<u32>("y");
    let i = b.global_id_x_i32();
    let a = b.load(x, i);
    b.store(y, i, a);
    let vk = b.finish().expect("copy");
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let compile = |n, align| amd_codegen::compile_for_u32_launch(&vk, target, 128, n, align);
        let (art, grid) = compile(1024, 16).expect("wide copy");
        let c = art.contract();
        assert_eq!(
            (grid, c.elements_per_work_item, c.max_grid_x),
            (2, 4, 1_048_575)
        );
        assert_eq!(art.report().vgpr_count, 8);
        let input: Vec<_> = (0..1024).collect();
        let (out, _) =
            amd_codegen::simulate_two_buffer_u32(&art, grid, &input, 1024).expect("copy");
        assert_eq!(out, input);
        for (x, y) in [(1023, 1024), (1024, 1023)] {
            assert!(matches!(
                amd_codegen::simulate_two_buffer_u32(&art, grid, &input[..x], y),
                Err(amd_codegen::SimError::OutOfBounds { .. })
            ));
        }
        let info = art.hsaco_info();
        let mut insts = decode_program(
            target.arch(),
            &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
        )
        .expect("decode");
        let store = insts
            .iter()
            .position(|i| matches!(i, AmdInst::GlobalStoreU32x4 { .. }))
            .expect("store");
        let mut mixed = insts.clone();
        mixed[store] = AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(2),
            data: Vgpr(4),
            saddr: SgprPair(6),
            offset: 0,
        };
        let mut bytes = art.hsaco_bytes().to_vec();
        bytes[info.code_file_offset..info.code_file_offset + info.code_bytes]
            .copy_from_slice(&amd_isa::encode_program(target.arch(), &mixed).expect("mixed width"));
        assert!(amd_codegen::verify_hsaco_against_contract(&bytes, target, c).is_err());
        // Even a read of only the final VGPR must wait for the full load.
        insts[store - 1] = AmdInst::VMovB32 {
            dst: Vgpr(12),
            src: VecSrc::Vgpr(Vgpr(7)),
        };
        let err = verify_hazards(target, &c.abi, &insts).expect_err("missing wait");
        assert!(err.message.contains("v7"), "{err}");
        let mut bad = c.clone();
        bad.elements_per_work_item = 1;
        assert!(
            amd_codegen::verify_hsaco_against_contract(art.hsaco_bytes(), target, &bad).is_err()
        );
        for (n, align) in [(640, 16), (512, 4), (1024, 8)] {
            let (scalar, g) = compile(n, align).expect("scalar fallback");

            assert_eq!(
                scalar.hsaco_bytes(),
                compile_copy_u32(target, 128).expect("copy").hsaco_bytes()
            );
            assert_eq!(g as usize, n / 128);
            assert!(c.grid_for_u32(n, align).is_err());
        }
        for (n, align) in [(0, 16), (511, 16), (512, 2), (512, 24), (1 << 29, 16)] {
            assert!(compile(n, align).is_err());
        }
    }
}

#[test]
fn register_pressure_preserves_scalar_admission() {
    let mut b = KernelBuilder::new("many_adds");
    let x = b.input::<u32>("x");
    let y = b.inout::<u32>("y");
    let i = b.global_id_x_i32();
    let a = b.load(x, i);
    let mut sum = a;
    for _ in 0..14 {
        sum = b.add(a, sum);
    }
    b.store(y, i, sum);
    let vk = b.finish().expect("builder");
    let (a, g) = amd_codegen::compile_for_u32_launch(&vk, AmdTarget::mi350x(), 128, 512, 16)
        .expect("fallback");
    assert_eq!((a.contract().elements_per_work_item, g), (1, 4));
}
