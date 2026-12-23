// SPDX-License-Identifier: MIT OR Apache-2.0
//! AMD07: Offline decoded execution verification against independent host reference AND KIR
//! interpreter across all required wave patterns, multi-workgroup grids, and negative hazard/bounds cases.

use amd_codegen::{
    AbiLayout, KernelDescriptor, SimError, SimMemory, SumSchedule, compile_copy_u32,
    compile_minimal_exit, compile_sum, execute_decoded, simulate_minimal_exit,
    simulate_two_buffer_u32,
};
use amd_isa::{
    AmdInst, AmdTarget, Cdna3WaitCnt, ScalarSrc, Sgpr, SgprPair, SgprQuad, VecSrc, Vgpr,
    decode_program,
};
use kir::builder::{SubgroupSum, SubgroupWidth};
use kir::interp::{FloatMode, Launch, run_with_float_mode};

/// Independent host wrapping u32 subgroup sum reference.
fn host_subgroup_sum(input: &[u32], width: usize) -> Vec<u32> {
    let mut out = vec![0u32; input.len()];
    for chunk_start in (0..input.len()).step_by(width) {
        let mut acc = 0u32;
        for &v in &input[chunk_start..chunk_start + width] {
            acc = acc.wrapping_add(v);
        }
        out[chunk_start..chunk_start + width].fill(acc);
    }
    out
}

/// Independent KIR CPU reference execution of `plan.expand()`.
fn kir_expand_reference(plan: SubgroupSum, grid_x: u32, input: &[u32]) -> Vec<u32> {
    let vk = plan.expand().expect("expand subgroup sum");
    let k = vk.kernel();
    let n = input.len();
    let n_bytes = n * 4;
    let y_off = n_bytes.next_multiple_of(256);
    let mut global = vec![0u8; y_off + n_bytes];
    for (i, &v) in input.iter().enumerate() {
        global[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut params = vec![0u8; k.layout.param];
    params[0..8].copy_from_slice(&0u64.to_le_bytes());
    params[8..16].copy_from_slice(&(y_off as u64).to_le_bytes());
    let launch = Launch {
        grid: [grid_x, 1, 1],
        block: [plan.block_x(), 1, 1],
        dynamic_shared: 0,
        step_limit: 2_000_000,
    };
    run_with_float_mode(k, launch, &params, &mut global, &[], FloatMode::Ptx)
        .expect("kir interpreter run");
    let (chunks, _) = global[y_off..y_off + n_bytes].as_chunks::<4>();
    chunks.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn splitmix64(state: &mut u64) -> u32 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as u32
}

#[test]
fn decoded_sum_execution_agrees_with_host_and_kir_across_all_patterns() {
    check_decoded_sum_execution_agrees_with_host_and_kir_across_all_patterns(AmdTarget::mi300x());
    check_decoded_sum_execution_agrees_with_host_and_kir_across_all_patterns(AmdTarget::mi350x());
}

fn check_decoded_sum_execution_agrees_with_host_and_kir_across_all_patterns(target: AmdTarget) {
    let plan32 = SubgroupSum::plan(SubgroupWidth::Logical32, 64, 128).expect("plan32");
    let plan64 = SubgroupSum::plan(SubgroupWidth::Native, 64, 128).expect("plan64");

    let cases = [
        (
            "l32_readlane",
            plan32,
            compile_sum(plan32, SumSchedule::ReadLane, target).expect("compile"),
        ),
        (
            "l32_butterfly",
            plan32,
            compile_sum(plan32, SumSchedule::Butterfly, target).expect("compile"),
        ),
        (
            "n64_readlane",
            plan64,
            compile_sum(plan64, SumSchedule::ReadLane, target).expect("compile"),
        ),
        (
            "n64_butterfly",
            plan64,
            compile_sum(plan64, SumSchedule::Butterfly, target).expect("compile"),
        ),
    ];

    // Pattern 1: lane IDs (0..63 repeated) — verify exact design-doc numbers 496, 1520, and 2016!
    let lane_input: Vec<u32> = (0..128u32).map(|i| i % 64).collect();
    for (name, plan, art) in &cases {
        let (got, rep) = simulate_two_buffer_u32(art, 1, &lane_input, 128).expect(name);
        assert_eq!(rep.waves_executed, 2);
        let host = host_subgroup_sum(&lane_input, plan.width() as usize);
        let kir = kir_expand_reference(*plan, 1, &lane_input);
        assert_eq!(got, host, "{name} lane-id mismatch vs host");
        assert_eq!(got, kir, "{name} lane-id mismatch vs KIR");
        if plan.width() == 32 {
            assert_eq!(got[0], 496);
            assert_eq!(got[31], 496);
            assert_eq!(got[32], 1520);
            assert_eq!(got[63], 1520);
        } else {
            assert_eq!(got[0], 2016);
            assert_eq!(got[63], 2016);
        }
    }

    // Pattern 2: single-lane impulses on lanes 0, 31, 32, and 63 (verifies zero cross-half bleed).
    for impulse_lane in [0usize, 31, 32, 63] {
        let mut imp = vec![0u32; 128];
        imp[impulse_lane] = 0x1234_5678;
        imp[64 + impulse_lane] = 0x00ab_cdef;
        for (name, plan, art) in &cases {
            let (got, _) = simulate_two_buffer_u32(art, 1, &imp, 128).expect(name);
            let host = host_subgroup_sum(&imp, plan.width() as usize);
            let kir = kir_expand_reference(*plan, 1, &imp);
            assert_eq!(got, host, "{name} impulse {impulse_lane} vs host");
            assert_eq!(got, kir, "{name} impulse {impulse_lane} vs KIR");
        }
    }

    // Pattern 3: wrapping overflow at u32::MAX + multi-workgroup (grid_x = 2 -> 256 elements, W05 fixture).
    let wrap_input: Vec<u32> = (0..256u32)
        .map(|i| if i % 32 == 0 { u32::MAX } else { i + 1 })
        .collect();
    for (name, plan, art) in &cases {
        let (got, rep) = simulate_two_buffer_u32(art, 2, &wrap_input, 256).expect(name);
        assert_eq!(rep.workgroups, 2);
        assert_eq!(rep.waves_executed, 4);
        let host = host_subgroup_sum(&wrap_input, plan.width() as usize);
        let kir = kir_expand_reference(*plan, 2, &wrap_input);
        assert_eq!(got, host, "{name} wraparound vs host");
        assert_eq!(got, kir, "{name} wraparound vs KIR");
    }

    // Pattern 4: seeded random data across 4 workgroups (512 elements).
    let mut seed = 0x2026_1219_aabb_ccdd;
    let rand_input: Vec<u32> = (0..512).map(|_| splitmix64(&mut seed)).collect();
    for (name, plan, art) in &cases {
        let (got, rep) = simulate_two_buffer_u32(art, 4, &rand_input, 512).expect(name);
        assert_eq!(rep.waves_executed, 8);
        let host = host_subgroup_sum(&rand_input, plan.width() as usize);
        let kir = kir_expand_reference(*plan, 4, &rand_input);
        assert_eq!(got, host, "{name} random vs host");
        assert_eq!(got, kir, "{name} random vs KIR");
    }
}

#[test]
fn decoded_minimal_exit_copy_and_non_pow2_block_work_offline() {
    check_decoded_minimal_exit_copy_and_non_pow2_block_work_offline(AmdTarget::mi300x());
    check_decoded_minimal_exit_copy_and_non_pow2_block_work_offline(AmdTarget::mi350x());
}

fn check_decoded_minimal_exit_copy_and_non_pow2_block_work_offline(target: AmdTarget) {
    // Minimal exit.
    let exit_art = compile_minimal_exit(target, 128).expect("exit");
    let rep = simulate_minimal_exit(&exit_art, 2).expect("sim exit");
    assert_eq!(rep.waves_executed, 4);
    assert_eq!(rep.instructions_executed, 4);

    // Typed copy across 3 workgroups (384 elements).
    let copy_art = compile_copy_u32(target, 128).expect("copy");
    let mut seed = 42u64;
    let input: Vec<u32> = (0..384).map(|_| splitmix64(&mut seed)).collect();
    let (got, rep) = simulate_two_buffer_u32(&copy_art, 3, &input, 384).expect("sim copy");
    assert_eq!(rep.waves_executed, 6);
    assert_eq!(got, input);

    // Non-power-of-two complete wave block_x = 192 (uses s_mul_i32 for wg_x * 192).
    let plan192 = SubgroupSum::plan(SubgroupWidth::Native, 64, 192).expect("plan192");
    let art192 = compile_sum(plan192, SumSchedule::Butterfly, target).expect("compile 192");
    let input192: Vec<u32> = (0..384).map(|i| (i as u32).wrapping_mul(17) ^ 3).collect();
    let (got192, _) = simulate_two_buffer_u32(&art192, 2, &input192, 384).expect("sim 192");
    assert_eq!(got192, host_subgroup_sum(&input192, 64));
    assert_eq!(got192, kir_expand_reference(plan192, 2, &input192));
}

#[test]
fn simulator_catches_missing_waits_and_invalid_memory_addresses() {
    check_simulator_catches_missing_waits_and_invalid_memory_addresses(AmdTarget::mi300x());
    check_simulator_catches_missing_waits_and_invalid_memory_addresses(AmdTarget::mi350x());
}

fn check_simulator_catches_missing_waits_and_invalid_memory_addresses(target: AmdTarget) {
    let copy_art = compile_copy_u32(target, 128).expect("copy");

    // 1. Out-of-bounds output buffer (too short for 128 threads -> caught on store!).
    let input = vec![7u32; 128];
    for grid in [0, 1] {
        assert!(matches!(
            simulate_two_buffer_u32(&copy_art, grid, &input, usize::MAX),
            Err(SimError::InvalidLaunch(_))
        ));
    }
    let err = simulate_two_buffer_u32(&copy_art, 1, &input, 64).expect_err("short y must fail");
    assert!(matches!(err, SimError::OutOfBounds { .. }), "{err}");

    // 2. Out-of-bounds input buffer (too short for 128 threads -> caught on load!).
    let short_in = vec![7u32; 64];
    let err = simulate_two_buffer_u32(&copy_art, 1, &short_in, 128).expect_err("short x must fail");
    assert!(matches!(err, SimError::OutOfBounds { .. }), "{err}");

    // 3. Deliberately deleted waits fail offline simulation with UnwaitedHazard.
    let info = copy_art.hsaco_info();
    let decoded = decode_program(
        target.arch(),
        &copy_art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
    )
    .expect("decode");

    let run_mutated = |insts: &[AmdInst]| -> Result<(), SimError> {
        let mut mem = SimMemory::new();
        let x_va = mem.alloc("x", &vec![1u8; 128 * 4], false);
        let y_va = mem.alloc("y", &vec![0u8; 128 * 4], true);
        let mut ka = [0u8; 16];
        ka[0..8].copy_from_slice(&x_va.to_le_bytes());
        ka[8..16].copy_from_slice(&y_va.to_le_bytes());
        let ka_va = mem.alloc("kernarg", &ka, false);
        let kd = KernelDescriptor::from_spec(
            &amd_codegen::HsacoSpec {
                target,
                entry_name: "kir_main".to_owned(),
                block_x: 128,
                abi: AbiLayout::two_u32_buffers(),
                sgpr_count: 16,
                vgpr_count: 16,
                group_segment_fixed_size: 0,
                private_segment_fixed_size: 0,
                code: vec![0; 4],
            },
            0,
        )
        .expect("kd");
        execute_decoded(target, &kd, insts, 1, 128, ka_va, &mut mem).map(|_| ())
    };

    // Delete lgkmcnt(0) (SMEM hazard).
    let mut no_smem = decoded.clone();
    no_smem.remove(4);
    assert!(matches!(
        run_mutated(&no_smem),
        Err(SimError::UnwaitedHazard { kind: "SMEM", .. })
    ));

    // Delete load vmcnt(0) (VMEM hazard).
    let mut no_vmem = decoded.clone();
    no_vmem.remove(6);
    assert!(matches!(
        run_mutated(&no_vmem),
        Err(SimError::UnwaitedHazard { kind: "VMEM", .. })
    ));

    // Delete store vmcnt(0) (STORE hazard at S_ENDPGM).
    let mut no_store = decoded.clone();
    no_store.remove(8);
    assert!(matches!(
        run_mutated(&no_store),
        Err(SimError::UnwaitedHazard { kind: "STORE", .. })
    ));

    // Delete a DS lgkmcnt(0) from butterfly sum (DS hazard on subsequent v_add_u32).
    let plan32 = SubgroupSum::plan(SubgroupWidth::Logical32, 64, 128).expect("plan32");
    let bfly_art = compile_sum(plan32, SumSchedule::Butterfly, target).expect("bfly");
    let bfly_info = bfly_art.hsaco_info();
    let mut bfly_decoded = decode_program(
        target.arch(),
        &bfly_art.hsaco_bytes()
            [bfly_info.code_file_offset..bfly_info.code_file_offset + bfly_info.code_bytes],
    )
    .expect("decode bfly");
    let ds_wait_idx = bfly_decoded
        .iter()
        .position(|i| matches!(i, AmdInst::DsBpermuteB32 { .. }))
        .expect("has ds_bpermute")
        + 1;
    assert!(matches!(bfly_decoded[ds_wait_idx], AmdInst::SWaitCnt(_)));
    bfly_decoded.remove(ds_wait_idx);
    assert!(matches!(
        run_mutated(&bfly_decoded),
        Err(SimError::UnwaitedHazard { kind: "DS", .. })
    ));

    // AMD-R01 regression: delete mandatory `s_nop 0` in n64_butterfly -> WaitStateHazard in sim!
    let plan64 = SubgroupSum::plan(SubgroupWidth::Native, 64, 128).expect("plan64");
    let n64_art = compile_sum(plan64, SumSchedule::Butterfly, target).expect("n64 bfly");
    let n64_info = n64_art.hsaco_info();
    let mut n64_decoded = decode_program(
        target.arch(),
        &n64_art.hsaco_bytes()
            [n64_info.code_file_offset..n64_info.code_file_offset + n64_info.code_bytes],
    )
    .expect("decode n64");
    let nop_idx = n64_decoded
        .iter()
        .position(|i| matches!(i, AmdInst::SNop { count: 0 }))
        .expect("has s_nop 0");
    n64_decoded.remove(nop_idx);
    assert!(matches!(
        run_mutated(&n64_decoded),
        Err(SimError::WaitStateHazard { .. })
    ));

    // AMD-R07 regression: S_ADDC_U32 reading undefined SCC -> UndefinedRegister in simulator!
    let bad_scc = vec![
        AmdInst::SMovB32 {
            dst: Sgpr(4),
            src: ScalarSrc::InlineInt(1),
        },
        AmdInst::SAddcU32 {
            dst: Sgpr(5),
            lhs: ScalarSrc::Sgpr(Sgpr(4)),
            rhs: ScalarSrc::InlineInt(2),
        },
        AmdInst::SEndpgm,
    ];
    assert!(matches!(
        run_mutated(&bad_scc),
        Err(SimError::UndefinedRegister { ref reg, .. }) if reg == "scc"
    ));

    // AMD-R07 regression: V_CNDMASK_B32 reading undefined VCC -> UndefinedRegister in simulator!
    let bad_vcc = vec![
        AmdInst::VCndMaskB32 {
            dst: Vgpr(1),
            false_src: VecSrc::Vgpr(Vgpr(0)),
            true_src: Vgpr(0),
        },
        AmdInst::SEndpgm,
    ];
    assert!(matches!(
        run_mutated(&bad_vcc),
        Err(SimError::UndefinedRegister { ref reg, .. }) if reg == "vcc"
    ));

    // AMD-R11 regression: VALU writes SGPR (`v_readlane_b32`) -> VALU reads SGPR (`v_mov_b32`)
    // requires 2 wait states in simulator (0 -> WaitStateHazard, 1 -> WaitStateHazard, 2 -> Ok).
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
        let res = run_mutated(&seq);
        if expect_ok {
            assert!(res.is_ok(), "expected Ok with nops={nops:?}, got {res:?}");
        } else {
            assert!(
                matches!(res, Err(SimError::WaitStateHazard { .. })),
                "expected WaitStateHazard with nops={nops:?}, got {res:?}"
            );
        }
    }

    // AMD-R11 regression: VALU writes VCC -> VALU reads explicit `vcc_lo` requires 2 wait states.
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
        let res = run_mutated(&seq);
        if expect_ok {
            assert!(res.is_ok(), "expected Ok with nops={nops:?}, got {res:?}");
        } else {
            assert!(
                matches!(res, Err(SimError::WaitStateHazard { .. })),
                "expected WaitStateHazard with nops={nops:?}, got {res:?}"
            );
        }
    }

    // 4. Write to read-only input buffer x fails with WriteToReadOnly.
    let bad_write = vec![
        AmdInst::SLoad128 {
            dst: SgprQuad(4),
            base: SgprPair(0),
            offset: 0,
        },
        AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)),
        AmdInst::VLshlrevB32 {
            dst: Vgpr(1),
            shift: VecSrc::Scalar(ScalarSrc::InlineInt(2)),
            src: Vgpr(0),
        },
        // Deliberately store into s[4:5] (read-only x)!
        AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(1),
            data: Vgpr(0),
            saddr: SgprPair(4),
            offset: 0,
        },
        AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)),
        AmdInst::SEndpgm,
    ];
    assert!(matches!(
        run_mutated(&bad_write),
        Err(SimError::WriteToReadOnly { .. })
    ));
}

#[test]
fn gfx950_register_exchanges_preserve_subgroups_and_reject_short_waits() {
    let target = AmdTarget::mi350x();
    for width in [SubgroupWidth::Logical32, SubgroupWidth::Native] {
        let plan = SubgroupSum::plan(width, 64, 192).expect("plan");
        for schedule in [SumSchedule::Dpp, SumSchedule::Register] {
            assert!(compile_sum(plan, schedule, AmdTarget::mi300x()).is_err());
            let art = compile_sum(plan, schedule, target).expect("sum");
            let mut rng = 7;
            let data = (0..384).map(|_| splitmix64(&mut rng)).collect::<Vec<_>>();
            let (got, _) = simulate_two_buffer_u32(&art, 2, &data, data.len()).expect("simulate");
            assert_eq!(got, host_subgroup_sum(&data, plan.width() as usize));
            assert_eq!(got, kir_expand_reference(plan, 2, &data));
            for lane in [0, 15, 16, 31, 32, 47, 48, 63] {
                let mut x = vec![0; 192];
                x[lane] = u32::MAX;
                let (got, _) = simulate_two_buffer_u32(&art, 1, &x, 192).expect("impulse");
                assert_eq!(got, host_subgroup_sum(&x, plan.width() as usize));
            }
            let info = art.hsaco_info();
            let code = decode_program(
                target.arch(),
                &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes],
            )
            .expect("decode");
            for (ip, inst) in code.iter().enumerate() {
                if matches!(inst, AmdInst::DppAdd { .. } | AmdInst::PermlaneSwap { .. }) {
                    let mut bad = code.clone();
                    bad[ip - 1] = AmdInst::SNop { count: 0 };
                    assert!(
                        amd_codegen::verify_hazards(target, &art.contract().abi, &bad).is_err()
                    );
                }
            }
        }
    }
}
