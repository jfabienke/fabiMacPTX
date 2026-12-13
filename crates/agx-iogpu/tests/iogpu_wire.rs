// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline tests for `agx-iogpu` safety gate, wire layouts, segment list builder,
//! and pre-submit address/shader verifier (zero IOKit or GPU calls).

use agx_codegen::VerifyLimits;
use agx_codegen::kernels::build_write_magic;
use agx_iogpu::wire::{G13_STATE_BYTES, G13StateLayout};
use agx_iogpu::{
    ARMED_STAGE_CEILING, BuiltSegmentList, ComputeHardwareKernelCommand, GateError,
    HardwareKernelCommandHeader, MemoryRange, NewCommandQueueArgs, POOL1_USC_EXEC_BASE,
    POOL5_DATA_BASE, ResourceBinding, SEL_NEW_COMMAND_QUEUE, Stage, SubmitVerifyError,
    TRAP_SUBMIT_COMMAND_BUFFER, TrailingEntry24, check_build_allowlist, check_selector_allowed,
    check_trap_allowed, verify_compute_submission,
};

#[test]
fn safety_gate_is_unarmed_at_s0_and_enforces_build_allowlist() {
    assert_eq!(ARMED_STAGE_CEILING, Stage::S0);

    // Every selector and trap is denied while disarmed at S0.
    assert_eq!(
        check_selector_allowed(Stage::S0, 0),
        Err(GateError::SelectorDenied {
            selector: 0,
            stage: Stage::S0,
        })
    );
    assert_eq!(
        check_selector_allowed(Stage::S1, SEL_NEW_COMMAND_QUEUE),
        Err(GateError::StageDisarmed {
            requested: Stage::S1,
            ceiling: Stage::S0,
        })
    );
    assert_eq!(
        check_trap_allowed(Stage::S3, TRAP_SUBMIT_COMMAND_BUFFER),
        Err(GateError::StageDisarmed {
            requested: Stage::S3,
            ceiling: Stage::S0,
        })
    );

    // Verified 26B131 profile matches; any other OS build or UUID is rejected.
    let profile = check_build_allowlist(
        "26B131",
        "D0326869-380C-3B31-89CD-77321899417E",
        "575E0947-F306-3EBE-808F-9CD4ABBF37A3",
        "G13",
    )
    .expect("26B131 must be allow-listed");
    assert_eq!(profile.iogpu_version, "162.16.1");
    assert_eq!(profile.check_compute_model("MacBookPro18,3"), Ok(()));
    assert_eq!(profile.check_compute_model("Mac13,2"), Ok(()));
    for model in ["Mac13,1", "MacBookPro18,30", ""] {
        assert!(matches!(
            profile.check_compute_model(model),
            Err(GateError::ComputeModelDenied { .. })
        ));
    }

    assert!(matches!(
        check_build_allowlist(
            "26B999",
            "D0326869-380C-3B31-89CD-77321899417E",
            "575E0947-F306-3EBE-808F-9CD4ABBF37A3",
            "G13",
        ),
        Err(GateError::BuildNotAllowlisted { .. })
    ));
}

#[test]
fn queue_args_and_segment_list_pack_exact_a1_a2_sizes() {
    let q = NewCommandQueueArgs::new("fabiMacPTX-test", 2);
    assert_eq!(&q.name[..15], b"fabiMacPTX-test");
    assert_eq!(q.priority_or_qos, 2);

    // 7 bindings -> 2 groups (6 + 1), used_bytes = 0x30 + 2 * 0x40 = 0xb0.
    let bindings: Vec<_> = (1..=7)
        .map(|id| ResourceBinding {
            res_id: id,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        })
        .collect();
    let list = BuiltSegmentList::build(0x100_0000, 0x0ac, 0x40c, 0x4000, &bindings)
        .expect("build 2-group segment list");
    assert_eq!(list.groups.len(), 2);
    assert_eq!(list.groups[0].entry_count, 6);
    assert_eq!(list.groups[1].entry_count, 1);
    assert_eq!(list.used_bytes, 0xb0);
}

#[test]
fn pre_submit_verifier_accepts_valid_write_magic_and_rejects_unowned_va() {
    let code_va = POOL1_USC_EXEC_BASE + 0x1000;
    let cdm_va = POOL5_DATA_BASE + 0x1000;
    let uniform_va = POOL5_DATA_BASE + 0x2000;
    let out_va = POOL5_DATA_BASE + 0x4000;

    let shader = build_write_magic(0xdead_beef, uniform_va, 0x1000).expect("build write_magic");

    let owned = [
        MemoryRange {
            res_id: 10,
            gpu_va: code_va,
            size: 0x1000,
            is_code_heap: true,
        },
        MemoryRange {
            res_id: 11,
            gpu_va: cdm_va,
            size: 0x1000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 12,
            gpu_va: uniform_va,
            size: 0x1000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 13,
            gpu_va: out_va,
            size: 0x1000,
            is_code_heap: false,
        },
    ];
    let bindings = [
        ResourceBinding {
            res_id: 10,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 11,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 12,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 13,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RW,
        },
    ];
    let seg_list =
        BuiltSegmentList::build(0x100_0000, 0x0ac, 0x40c, 0x4000, &bindings).expect("seg_list");

    let hw_hdr = HardwareKernelCommandHeader::default();
    let compute_cmd = ComputeHardwareKernelCommand {
        cdm_stream_start_va: cdm_va,
        cdm_stream_end_va: cdm_va + 0x100,
        uniform_table_base_va: uniform_va,
        ..ComputeHardwareKernelCommand::default()
    };
    let trailing = [TrailingEntry24 {
        buffer_va: out_va,
        reserved: [0u8; 16],
    }];
    let limits = VerifyLimits {
        uniform_regs: 2,
        shared_memory_bytes: 0,
    };

    verify_compute_submission(
        &hw_hdr,
        &compute_cmd,
        &trailing,
        &seg_list,
        &owned,
        &shader,
        limits,
    )
    .expect("valid write_magic submission must pass pre-submit verifier");

    // Negative test 1: rogue trailing VA outside owned allocations -> rejected.
    let bad_trailing = [TrailingEntry24 {
        buffer_va: 0x15_9999_0000,
        reserved: [0u8; 16],
    }];
    assert_eq!(
        verify_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &bad_trailing,
            &seg_list,
            &owned,
            &shader,
            limits,
        ),
        Err(SubmitVerifyError::UnownedAddress {
            label: "trailing_entry",
            va: 0x15_9999_0000,
            len: 4,
        })
    );

    // Negative test 2: shader code placed in non-code-heap allocation -> rejected.
    let mut non_code_owned = owned;
    non_code_owned[0].is_code_heap = false;
    assert_eq!(
        verify_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &trailing,
            &seg_list,
            &non_code_owned,
            &shader,
            limits,
        ),
        Err(SubmitVerifyError::ShaderCodeNotInCodeHeap {
            va: code_va,
            len: shader.code.len() as u64,
        })
    );
}

#[test]
fn new_resource_args_and_return_data_match_26b131_offsets() {
    use agx_iogpu::{
        NewResourceArgs, NewResourceReturnData, RES_F14_DATA_BUFFER, RES_F14_PIPELINE_HEAP,
        RES_F14_USC_CODE_HEAP, RES_F58_DATA_BUFFER, RES_F58_PIPELINE_HEAP, RES_F58_USC_CODE_HEAP,
    };

    for (args, exp_flag13, exp_f14, exp_f58) in [
        (
            NewResourceArgs::data_buffer(0x4000),
            0u8,
            RES_F14_DATA_BUFFER,
            RES_F58_DATA_BUFFER,
        ),
        (
            NewResourceArgs::usc_code_heap(0x4000),
            1u8,
            RES_F14_USC_CODE_HEAP,
            RES_F58_USC_CODE_HEAP,
        ),
        (
            NewResourceArgs::pipeline_heap(0x4000),
            1u8,
            RES_F14_PIPELINE_HEAP,
            RES_F58_PIPELINE_HEAP,
        ),
    ] {
        let raw = args.to_bytes();
        assert_eq!(raw.len(), 0x68);
        assert_eq!(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]), 0);
        assert_eq!(raw[0x13], exp_flag13);
        assert_eq!(
            u32::from_le_bytes([raw[0x14], raw[0x15], raw[0x16], raw[0x17]]),
            exp_f14
        );
        assert_eq!(
            u64::from_le_bytes([
                raw[0x48], raw[0x49], raw[0x4a], raw[0x4b], raw[0x4c], raw[0x4d], raw[0x4e],
                raw[0x4f],
            ]),
            0x4000
        );
        assert_eq!(
            u64::from_le_bytes([
                raw[0x58], raw[0x59], raw[0x5a], raw[0x5b], raw[0x5c], raw[0x5d], raw[0x5e],
                raw[0x5f],
            ]),
            exp_f58
        );
    }

    let mut ret_raw = [0u8; 0x58];
    ret_raw[0x00..0x08].copy_from_slice(&0x15_0001_0000u64.to_le_bytes());
    ret_raw[0x08..0x10].copy_from_slice(&0x0001_0070_0000_u64.to_le_bytes());
    ret_raw[0x24..0x28].copy_from_slice(&7u32.to_le_bytes());
    ret_raw[0x28..0x30].copy_from_slice(&0x4000u64.to_le_bytes());
    ret_raw[0x30..0x38].copy_from_slice(&0x286f_fca3_9999_u64.to_le_bytes());
    ret_raw[0x50..0x58].copy_from_slice(&0x4000u64.to_le_bytes());
    let ret = NewResourceReturnData::from_bytes(&ret_raw);
    assert_eq!(ret.gpu_va, 0x15_0001_0000);
    assert_eq!(ret.cpu_va, 0x0001_0070_0000);
    assert_eq!(ret.resource_id, 7);
    assert_eq!(ret.resident_size, 0x4000);
    assert_eq!(ret.resource_gid, 0x286f_fca3_9999);
    assert_eq!(ret.gpu_mapping_size, 0x4000);
}

#[test]
fn silicon_s3_compute_bundle_verifies_offline_and_serializes_exact_bytes() {
    use agx_codegen::assemble_silicon_write_magic;
    use agx_iogpu::{
        KernelCommandHeader, SEG_CMD_TYPE_AGX_HW, SILICON_CDM_ACTIVE_BYTES,
        SILICON_CDM_BARRIER_WORD, SILICON_CDM_LAUNCH_WORD0, SILICON_CDM_TERMINATE_WORD,
        encode_silicon_single_dispatch, verify_silicon_compute_submission,
    };

    let out_va = POOL5_DATA_BASE;
    let uniform_va = POOL5_DATA_BASE + 0x8000;
    let cdm_va = POOL5_DATA_BASE + 0x1_0000;
    let aux_va = POOL5_DATA_BASE + 0x1_8000;
    let code_off = 0u32;
    let pipe_off = 0x8000u32;

    let shader =
        assemble_silicon_write_magic(0xcafe_f00d, uniform_va, code_off).expect("silicon shader");
    let cdm = encode_silicon_single_dispatch(pipe_off, [1, 1, 1], [1, 1, 1]).expect("silicon cdm");
    assert_eq!(
        u32::from_le_bytes([cdm[0], cdm[1], cdm[2], cdm[3]]),
        SILICON_CDM_LAUNCH_WORD0
    );
    assert_eq!(
        u32::from_le_bytes([cdm[4], cdm[5], cdm[6], cdm[7]]),
        pipe_off
    );
    assert_eq!(
        u32::from_le_bytes([cdm[32], cdm[33], cdm[34], cdm[35]]),
        SILICON_CDM_BARRIER_WORD
    );
    assert_eq!(
        u32::from_le_bytes([cdm[36], cdm[37], cdm[38], cdm[39]]),
        SILICON_CDM_TERMINATE_WORD
    );

    let bindings = [
        ResourceBinding {
            res_id: 1,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RW,
        },
        ResourceBinding {
            res_id: 2,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 3,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 4,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RW,
        },
        ResourceBinding {
            res_id: 5,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 6,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
    ];
    let seg_list = BuiltSegmentList::build(0x100_0002, 0, 0x338, 0x4000, &bindings).expect("seg");
    let mut seg_bytes = [0u8; 0x100];
    let used = seg_list
        .encode_into(0x100_0001, &mut seg_bytes)
        .expect("encode seg");
    assert_eq!(used, 0x70);
    assert_eq!(
        u32::from_le_bytes([seg_bytes[12], seg_bytes[13], seg_bytes[14], seg_bytes[15]]),
        0x8000_0070
    );

    let hw_hdr = HardwareKernelCommandHeader::default();
    let compute_cmd = ComputeHardwareKernelCommand {
        cdm_stream_start_va: cdm_va,
        cdm_stream_end_va: cdm_va + SILICON_CDM_ACTIVE_BYTES as u64,
        ..ComputeHardwareKernelCommand::default()
    }
    .with_state(G13StateLayout::M1Ultra, aux_va)
    .expect("state");
    assert_eq!(compute_cmd.compute_field_25c_lo, u32::MAX);
    assert_eq!(compute_cmd.compute_field_25c_hi, u32::MAX);
    assert_eq!(compute_cmd.compute_field_264, u32::MAX);

    let k_hdr = KernelCommandHeader {
        cmd_type: SEG_CMD_TYPE_AGX_HW,
        cmd_size: 0x338,
    };
    assert_eq!(
        k_hdr.to_bytes().len() + hw_hdr.to_bytes().len() + compute_cmd.to_bytes().len(),
        0x338
    );

    let owned = [
        MemoryRange {
            res_id: 1,
            gpu_va: out_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 2,
            gpu_va: uniform_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 3,
            gpu_va: cdm_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 4,
            gpu_va: aux_va,
            size: G13_STATE_BYTES,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 5,
            gpu_va: POOL1_USC_EXEC_BASE + u64::from(code_off),
            size: 0x4000,
            is_code_heap: true,
        },
        MemoryRange {
            res_id: 6,
            gpu_va: POOL1_USC_EXEC_BASE + u64::from(pipe_off),
            size: 0x4000,
            is_code_heap: false,
        },
    ];
    verify_silicon_compute_submission(
        &hw_hdr,
        &compute_cmd,
        &seg_list,
        &owned,
        &shader,
        &cdm,
        POOL1_USC_EXEC_BASE,
        out_va,
    )
    .expect("silicon S3 compute submission must pass offline verifier");

    // The historical HD submission listed only one writable 16 KiB page.
    // The fault address is outside it, even though its first four bytes fit.
    let mut short = owned;
    short[3].size = 0x4000;
    assert!(matches!(
        verify_silicon_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &seg_list,
            &short,
            &shader,
            &cdm,
            POOL1_USC_EXEC_BASE,
            out_va,
        ),
        Err(SubmitVerifyError::UnownedAddress {
            label: "aux_buf",
            ..
        })
    ));

    let mut broken = compute_cmd;
    broken.state_tail_rest[2] = uniform_va;
    assert_eq!(
        verify_silicon_compute_submission(
            &hw_hdr,
            &broken,
            &seg_list,
            &owned,
            &shader,
            &cdm,
            POOL1_USC_EXEC_BASE,
            out_va,
        ),
        Err(SubmitVerifyError::InvalidComputeState)
    );
    let mut read_only = seg_list.clone();
    read_only.groups[0].resource_flags[3] = agx_iogpu::RESOURCE_FLAG_COMPUTE_RO;
    assert!(matches!(
        verify_silicon_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &read_only,
            &owned,
            &shader,
            &cdm,
            POOL1_USC_EXEC_BASE,
            out_va,
        ),
        Err(SubmitVerifyError::InvalidResourceFlags { res_id: 4, .. })
    ));

    // Regression: Fragment-stage flags (0x0010/0x0030) are ignored by processComputeSetup and
    // would leave buffers unmapped in UAT (BIF0 page fault) — must be rejected offline.
    let frag_only = [ResourceBinding {
        res_id: 1,
        flags: 0x0030,
    }];
    let bad_seg = BuiltSegmentList::build(0x100_0002, 0, 0x338, 0x4000, &frag_only)
        .expect("fragment flags pass allocation-list syntax");
    assert_eq!(
        verify_silicon_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &bad_seg,
            &owned,
            &shader,
            &cdm,
            POOL1_USC_EXEC_BASE,
            out_va,
        ),
        Err(SubmitVerifyError::InvalidResourceFlags {
            res_id: 1,
            flags: 0x0030,
        })
    );
}

#[test]
fn silicon_d1_multi_buffer_two_group_bundle_verifies_offline() {
    use agx_codegen::{assemble_silicon_vec_add, assemble_silicon_vec_mul};
    use agx_iogpu::{
        RESOURCE_FLAG_COMPUTE_RO, RESOURCE_FLAG_COMPUTE_RW, SILICON_CDM_ACTIVE_BYTES,
        encode_silicon_single_dispatch, verify_silicon_compute_submission,
    };

    let a_va = POOL5_DATA_BASE;
    let b_va = POOL5_DATA_BASE + 0x8000;
    let c_va = POOL5_DATA_BASE + 0x1_0000;
    let uniform_va = POOL5_DATA_BASE + 0x1_8000;
    let cdm_va = POOL5_DATA_BASE + 0x2_0000;
    let aux_va = POOL5_DATA_BASE + 0x2_8000;
    let code_off = 0u32;
    let pipe_off = 0x8000u32;

    let add = assemble_silicon_vec_add(uniform_va, code_off).expect("vec_add");
    let mul = assemble_silicon_vec_mul(uniform_va, code_off).expect("vec_mul");
    let cdm = encode_silicon_single_dispatch(pipe_off, [1024, 1, 1], [64, 1, 1]).expect("cdm");

    let bindings = [
        ResourceBinding {
            res_id: 1,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 2,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 3,
            flags: RESOURCE_FLAG_COMPUTE_RW,
        },
        ResourceBinding {
            res_id: 4,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 5,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 6,
            flags: RESOURCE_FLAG_COMPUTE_RW,
        },
        ResourceBinding {
            res_id: 7,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 8,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
    ];
    let seg_list = BuiltSegmentList::build(0x100_0002, 0, 0x338, 0x4000, &bindings).expect("seg");
    assert_eq!(seg_list.groups.len(), 2);
    assert_eq!(seg_list.groups[0].entry_count, 6);
    assert_eq!(seg_list.groups[1].entry_count, 2);
    assert_eq!(seg_list.used_bytes, 0xb0);
    let mut seg_bytes = [0u8; 0x100];
    let used = seg_list
        .encode_into(0x100_0001, &mut seg_bytes)
        .expect("encode 2-group seg");
    assert_eq!(used, 0xb0);
    assert_eq!(
        u32::from_le_bytes([seg_bytes[12], seg_bytes[13], seg_bytes[14], seg_bytes[15]]),
        0x8000_00b0
    );

    let hw_hdr = HardwareKernelCommandHeader::default();
    let compute_cmd = ComputeHardwareKernelCommand {
        cdm_stream_start_va: cdm_va,
        cdm_stream_end_va: cdm_va + SILICON_CDM_ACTIVE_BYTES as u64,
        ..ComputeHardwareKernelCommand::default()
    }
    .with_state(G13StateLayout::M1Ultra, aux_va)
    .expect("state");
    let owned = [
        MemoryRange {
            res_id: 1,
            gpu_va: a_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 2,
            gpu_va: b_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 3,
            gpu_va: c_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 4,
            gpu_va: uniform_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 5,
            gpu_va: cdm_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 6,
            gpu_va: aux_va,
            size: G13_STATE_BYTES,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 7,
            gpu_va: POOL1_USC_EXEC_BASE + u64::from(code_off),
            size: 0x4000,
            is_code_heap: true,
        },
        MemoryRange {
            res_id: 8,
            gpu_va: POOL1_USC_EXEC_BASE + u64::from(pipe_off),
            size: 0x4000,
            is_code_heap: false,
        },
    ];
    for shader in [&add, &mul] {
        verify_silicon_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &seg_list,
            &owned,
            shader,
            &cdm,
            POOL1_USC_EXEC_BASE,
            c_va,
        )
        .expect("D1 compute submission must verify offline");
    }
}

#[test]
fn silicon_d2_ptx_saxpy_and_shared_reverse_verify_offline() {
    use agx_codegen::{LowerConfig, assemble_silicon_shared_reverse, compile_ptx_to_silicon};
    use agx_iogpu::{
        RESOURCE_FLAG_COMPUTE_RO, RESOURCE_FLAG_COMPUTE_RW, SILICON_CDM_ACTIVE_BYTES,
        encode_silicon_single_dispatch, verify_silicon_compute_submission,
    };

    let ptx = r#"
.version 8.0
.target sm_89
.address_size 64
.visible .entry saxpy(
    .param .u32 n, .param .f32 alpha, .param .u64 x_ptr, .param .u64 y_ptr
) {
    .reg .pred %p1; .reg .b32 %r<6>; .reg .f32 %f<4>; .reg .b64 %rd<7>;
    ld.param.u32 %r1, [n];
    ld.param.f32 %f1, [alpha];
    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [y_ptr];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.s32 %p1, %r5, %r1;
    @%p1 bra EXIT;
    cvta.to.global.u64 %rd3, %rd1;
    cvta.to.global.u64 %rd4, %rd2;
    mul.wide.s32 %rd5, %r5, 4;
    add.s64 %rd6, %rd3, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.s64 %rd6, %rd4, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    st.global.f32 [%rd6], %f3;
EXIT:
    ret;
}
"#;
    let x_va = POOL5_DATA_BASE;
    let y_va = POOL5_DATA_BASE + 0x5_0000;
    let uniform_va = POOL5_DATA_BASE + 0xa_0000;
    let cdm_va = POOL5_DATA_BASE + 0xb_0000;
    let aux_va = POOL5_DATA_BASE + 0xc_0000;
    let code_off = 0u32;
    let pipe_off = 0x8000u32;

    let saxpy = compile_ptx_to_silicon(
        ptx,
        LowerConfig {
            uniform_gpu_va: uniform_va,
            shader_pc_offset: code_off,
            ..LowerConfig::default()
        },
    )
    .expect("compile PTX saxpy to silicon G13");
    let shrev = assemble_silicon_shared_reverse(uniform_va, code_off).expect("shared_reverse");
    let cdm = encode_silicon_single_dispatch(pipe_off, [1024, 1, 1], [64, 1, 1]).expect("cdm");

    let bindings = [
        ResourceBinding {
            res_id: 1,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 2,
            flags: RESOURCE_FLAG_COMPUTE_RW,
        },
        ResourceBinding {
            res_id: 3,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 4,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 5,
            flags: RESOURCE_FLAG_COMPUTE_RW,
        },
        ResourceBinding {
            res_id: 6,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
        ResourceBinding {
            res_id: 7,
            flags: RESOURCE_FLAG_COMPUTE_RO,
        },
    ];
    let seg_list = BuiltSegmentList::build(0x100_0002, 0, 0x338, 0x4000, &bindings).expect("seg");
    let hw_hdr = HardwareKernelCommandHeader::default();
    let compute_cmd = ComputeHardwareKernelCommand {
        cdm_stream_start_va: cdm_va,
        cdm_stream_end_va: cdm_va + SILICON_CDM_ACTIVE_BYTES as u64,
        ..ComputeHardwareKernelCommand::default()
    }
    .with_state(G13StateLayout::M1Ultra, aux_va)
    .expect("state");
    let owned = [
        MemoryRange {
            res_id: 1,
            gpu_va: x_va,
            size: 0x4_4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 2,
            gpu_va: y_va,
            size: 0x4_4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 3,
            gpu_va: uniform_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 4,
            gpu_va: cdm_va,
            size: 0x4000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 5,
            gpu_va: aux_va,
            size: G13_STATE_BYTES,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 6,
            gpu_va: POOL1_USC_EXEC_BASE + u64::from(code_off),
            size: 0x4000,
            is_code_heap: true,
        },
        MemoryRange {
            res_id: 7,
            gpu_va: POOL1_USC_EXEC_BASE + u64::from(pipe_off),
            size: 0x4000,
            is_code_heap: false,
        },
    ];
    for shader in [&saxpy.binary, &shrev] {
        verify_silicon_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &seg_list,
            &owned,
            shader,
            &cdm,
            POOL1_USC_EXEC_BASE,
            y_va,
        )
        .expect("D2 submission must verify offline");
    }
}

#[test]
fn transport_refuses_without_go_env() {
    use agx_iogpu::transport::{
        TransportError, run_d1_vecadd_soak, run_d2_ptx_and_shared, run_live_kir_batch,
        run_s1_readonly, run_s2_objects_only, run_s2b_resources_only, run_s3_write_magic,
        verify_live_host,
    };
    // Never enter a live probe with an inherited opt-in.
    assert_ne!(std::env::var("FABIMACPTX_LIVE_GO").as_deref(), Ok("1"));
    assert_eq!(verify_live_host(), Err(TransportError::MissingGoEnv));
    let refusal = |enabled| {
        if cfg!(target_os = "macos") && enabled {
            TransportError::MissingGoEnv
        } else {
            TransportError::DisarmedBuild
        }
    };
    assert_eq!(
        run_s1_readonly(),
        Err(refusal(cfg!(feature = "live-iogpu-s1")))
    );
    assert_eq!(
        run_s2_objects_only(),
        Err(refusal(cfg!(feature = "live-iogpu-s2")))
    );
    assert_eq!(
        run_s2b_resources_only(),
        Err(refusal(cfg!(feature = "live-iogpu-s2b")))
    );
    let s3 = cfg!(feature = "live-iogpu-s3");
    assert_eq!(run_s3_write_magic(0xcafe_f00d), Err(refusal(s3)));
    assert_eq!(run_d1_vecadd_soak(16), Err(refusal(s3)));
    assert_eq!(run_d2_ptx_and_shared(), Err(refusal(s3)));
    let empty = run_live_kir_batch(&[], &[], 4, |_, _| false);
    if cfg!(target_os = "macos") && s3 {
        assert!(matches!(empty, Err(TransportError::PreSubmitRejected(_))));
    } else {
        assert_eq!(empty, Err(TransportError::DisarmedBuild));
    }
}

#[test]
fn prepare_live_kernel_slot_and_rebase_uniform_work_offline() {
    use agx_codegen::{LowerConfig, UscDescriptor};
    use agx_iogpu::transport::{prepare_live_kernel_slot, rebase_uniform_buffer};

    const VEC_ADD_PTX: &str = r"
        .version 7.8
        .target sm_80
        .address_size 64
        .visible .entry vadd(
            .param .u32 p_n,
            .param .u64 p_a,
            .param .u64 p_b
        ) {
            .reg .u32 %r<4>;
            .reg .u64 %rd<6>;
            .reg .f32 %f<4>;
            .reg .pred %p0;
            ld.param.u32 %r0, [p_n];
            mov.u32 %r1, %ctaid.x;
            mov.u32 %r2, %ntid.x;
            mov.u32 %r3, %tid.x;
            mad.lo.u32 %r1, %r1, %r2, %r3;
            setp.ge.s32 %p0, %r1, %r0;
            @%p0 bra DONE;
            ld.param.u64 %rd0, [p_a];
            ld.param.u64 %rd1, [p_b];
            cvt.u64.u32 %rd2, %r1;
            shl.b64 %rd2, %rd2, 2;
            add.u64 %rd3, %rd0, %rd2;
            add.u64 %rd4, %rd1, %rd2;
            ld.global.f32 %f0, [%rd3];
            ld.global.f32 %f1, [%rd4];
            add.f32 %f2, %f0, %f1;
            st.global.f32 [%rd4], %f2;
        DONE:
            ret;
        }
    ";

    let bundle = agx_codegen::compile_ptx_to_silicon_bundle(VEC_ADD_PTX, LowerConfig::default())
        .expect("compile");
    let live_u = POOL5_DATA_BASE + 0x8000;
    let (patched, cdm) = prepare_live_kernel_slot(
        &bundle.silicon,
        live_u,
        0x400,
        0x100,
        [16, 1, 1],
        [64, 1, 1],
    )
    .expect("prepare slot");
    let usc = UscDescriptor::decode(&patched.usc_descriptor).expect("decode patched usc");
    assert_eq!(usc.uniform_gpu_va, live_u);
    assert_eq!(usc.shader_pc_offset, 0x400);
    // CDM grid word 2 must hold total threads = 16 * 64 = 1024.
    assert_eq!(u32::from_le_bytes([cdm[8], cdm[9], cdm[10], cdm[11]]), 1024);
    assert_eq!(u32::from_le_bytes([cdm[20], cdm[21], cdm[22], cdm[23]]), 64);

    // Uniform buffer rebasing adds `global_gpu_va` to buffer pointer slots only.
    let mut tmpl = vec![0u8; 24];
    tmpl[0..4].copy_from_slice(&1024u32.to_le_bytes());
    tmpl[8..16].copy_from_slice(&0x0100u64.to_le_bytes());
    tmpl[16..24].copy_from_slice(&0x1200u64.to_le_bytes());
    let rebased = rebase_uniform_buffer(&tmpl, &[8, 16], POOL5_DATA_BASE).expect("rebase");
    assert_eq!(
        u32::from_le_bytes([rebased[0], rebased[1], rebased[2], rebased[3]]),
        1024
    );
    assert_eq!(
        u64::from_le_bytes([
            rebased[8],
            rebased[9],
            rebased[10],
            rebased[11],
            rebased[12],
            rebased[13],
            rebased[14],
            rebased[15],
        ]),
        POOL5_DATA_BASE + 0x0100
    );
    assert_eq!(
        u64::from_le_bytes([
            rebased[16],
            rebased[17],
            rebased[18],
            rebased[19],
            rebased[20],
            rebased[21],
            rebased[22],
            rebased[23],
        ]),
        POOL5_DATA_BASE + 0x1200
    );
}

#[test]
fn hd_reconstruction_covers_fault_and_serializes_model_tail_pointers() {
    let base = 0x15_01fc_0000;
    let fault = 0x15_01fc_7f80;
    let old = MemoryRange {
        res_id: 4,
        gpu_va: base,
        size: 0x4000,
        is_code_heap: false,
    };
    let new = MemoryRange {
        size: G13_STATE_BYTES,
        ..old
    };
    assert!(!old.contains_span(fault, 1));
    assert!(new.contains_span(fault, 128));
    for (model, off) in [("MacBookPro18,3", 0xf600), ("Mac13,2", 0x3bd00)] {
        let layout = G13StateLayout::for_model(model).expect("known model");
        let cmd = ComputeHardwareKernelCommand::default()
            .with_state(layout, base)
            .expect("state");
        let raw = cmd.to_bytes();
        assert_eq!(&raw[0x58..0x60], &base.to_le_bytes());
        for i in 0..4 {
            let tail = base + off + 8 * i;
            assert!(new.contains_span(tail, 8));
            let pos = 0x70 + 8 * i as usize;
            assert_eq!(&raw[pos..pos + 8], &tail.to_le_bytes());
        }
        assert!(cmd.with_state(layout, u64::MAX - 1).is_none());
    }
    assert!(G13StateLayout::for_model("Mac13,1").is_none());
}

#[test]
fn variable_shader_heap_checks_every_offset_and_full_mapping() {
    use agx_iogpu::transport::ShaderHeap;
    let heap = ShaderHeap::plan([2, 1026, 16384, 7621134]).expect("mixed sizes");
    assert_eq!(heap.offsets, [0, 256, 1536, 17920]);
    assert!(heap.bytes.is_multiple_of(16384));
    assert!(heap.bytes >= 17920 + 7621134);
    assert!(heap.check_base(256).is_ok());
    assert!(heap.check_base(2).is_err());
    assert!(heap.check_base(u32::MAX - 255).is_err());
    for bad in [
        vec![],
        vec![0],
        vec![3],
        vec![2; 17],
        vec![u32::MAX as usize - 1],
        vec![usize::MAX - 1],
    ] {
        assert!(ShaderHeap::plan(bad).is_err());
    }
    assert_eq!(
        ShaderHeap::plan([1024; 16]).expect("full batch").bytes,
        16384
    );
}

#[test]
fn module_slot_requires_exact_relocations_and_geometry() {
    use agx_iogpu::transport::{LiveKernelInput, ModuleArena, prepare_live_kernel_slot};
    let ptx = r".version 8.0
.target sm_80
.address_size 64
.const .align 4 .u32 factor = 3;
.visible .entry t(.param .u64 dst) {
.reg .b64 %ptr;
.reg .b32 %x;
ld.param.u64 %ptr,[dst];
ld.const.u32 %x,[factor];
st.global.u32 [%ptr],%x;
ret;
}";
    let binary =
        agx_codegen::compile_ptx_to_silicon_bundle(ptx, agx_codegen::LowerConfig::default())
            .expect("module")
            .silicon;
    let va = POOL5_DATA_BASE + 0x8000;
    assert!(prepare_live_kernel_slot(&binary, va, 0, 0x100, [1; 3], [1; 3]).is_err());
    let arena = ModuleArena::pack(vec![], &3u32.to_le_bytes(), &[0; 4], vec![0; 8], false);
    let (params, fields) = arena.fields();
    let mut uniform_template = params.to_vec();
    uniform_template.extend([1u32; 3].into_iter().flat_map(u32::to_le_bytes));
    let mut input = LiveKernelInput {
        id: "t".into(),
        binary,
        grid: [1; 3],
        block: [1; 3],
        uniform_template,
        rebase_offsets: fields.to_vec(),
        module_arena: Some(arena),
    };
    input.prepare_slot(va, 0, 0x100).expect("bound module");
    input.block[0] = 2;
    assert!(input.prepare_slot(va, 0, 0x100).is_err());
    input.block[0] = 1;
    input.rebase_offsets.pop();
    assert!(input.prepare_slot(va, 0, 0x100).is_err());
    input.rebase_offsets.push(16);
    input.uniform_template[16] ^= 4;
    assert!(input.prepare_slot(va, 0, 0x100).is_err());
}
