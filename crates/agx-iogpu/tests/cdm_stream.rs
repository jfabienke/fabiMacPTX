// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline tests for Apple G13 Compute Data Master (`CDM`) stream builder, decoder, verifier,
//! and integrated `verify_compute_submission_with_cdm` (zero IOKit or GPU calls).

use std::collections::BTreeSet;

use agx_codegen::kernels::build_write_magic;
use agx_codegen::{USC_DESCRIPTOR_LEN, VerifyLimits};
use agx_iogpu::{
    ARMED_STAGE_CEILING, BuiltSegmentList, CdmBarrier, CdmBlockType, CdmDispatchMode, CdmError,
    CdmPacket, CdmStreamBuilder, CdmVerifyReport, ComputeHardwareKernelCommand,
    ComputeKernelPacket, HardwareKernelCommandHeader, MAX_GPU_VA_EXCLUSIVE, MAX_PRESHADER_REGS,
    MAX_REGISTER_COUNT, MAX_SHARED_MEMORY_BYTES, MAX_THREADGROUP_THREADS, MemoryRange,
    POOL1_USC_EXEC_BASE, POOL5_DATA_BASE, ResourceBinding, Stage, SubmitVerifyError,
    TrailingEntry24, decode_cdm_stream, encode_cdm_packets, verify_cdm_stream,
    verify_compute_submission_with_cdm,
};

fn sample_kernel(usc_pipeline_ptr: u32) -> ComputeKernelPacket {
    ComputeKernelPacket {
        mode: CdmDispatchMode::Local,
        uniform_workgroup_size: true,
        usc_pipeline_ptr,
        grid_size: [1, 1, 1],
        threadgroup_size: [1, 1, 1],
        shared_memory_bytes: 0,
        register_count: 2,
        preshader_regs: 0,
    }
}

#[test]
fn single_dispatch_matches_a2_wire_layout_and_round_trips() {
    assert_eq!(ARMED_STAGE_CEILING, Stage::S0);

    let pipeline_offset = 0x1200;
    let kernel = sample_kernel(pipeline_offset);
    let mut builder = CdmStreamBuilder::new();
    builder.push_kernel(kernel).expect("push single kernel");
    let bytes = builder.finish().expect("finish CDM stream");

    // Standard single-dispatch G13 compute kernel + barrier + stream-terminate layout:
    // 1-dispatch stream is 0x24 bytes (36 B), with usc_pipeline_ptr at +0x04
    // and StreamTerminate (0xa000_0000) at +0x20.
    assert_eq!(bytes.len(), 0x24);
    let ptr_word = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    assert_eq!(ptr_word, pipeline_offset);
    let term_word = u32::from_le_bytes([bytes[0x20], bytes[0x21], bytes[0x22], bytes[0x23]]);
    assert_eq!(term_word, 0xa000_0000);

    let decoded = decode_cdm_stream(&bytes).expect("decode 1-dispatch stream");
    assert_eq!(
        decoded,
        vec![CdmPacket::ComputeKernel(kernel), CdmPacket::StreamTerminate]
    );
    assert_eq!(decoded[0].block_type(), CdmBlockType::ComputeKernel);
    assert_eq!(decoded[1].block_type(), CdmBlockType::StreamTerminate);

    let reencoded = encode_cdm_packets(&decoded).expect("re-encode decoded stream");
    assert_eq!(reencoded, bytes);
}

#[test]
fn multi_packet_stream_bijective_round_trip() {
    let k0 = ComputeKernelPacket {
        mode: CdmDispatchMode::Global,
        uniform_workgroup_size: false,
        usc_pipeline_ptr: 0x0,
        grid_size: [256, 4, 2],
        threadgroup_size: [32, 32, 1], // exact max 1024
        shared_memory_bytes: MAX_SHARED_MEMORY_BYTES,
        register_count: MAX_REGISTER_COUNT,
        preshader_regs: MAX_PRESHADER_REGS,
    };
    let k1 = ComputeKernelPacket {
        mode: CdmDispatchMode::IndirectLocal,
        uniform_workgroup_size: true,
        usc_pipeline_ptr: 0x400,
        grid_size: [8, 8, 8],
        threadgroup_size: [8, 8, 16], // exact max 1024
        shared_memory_bytes: 256,
        register_count: 16,
        preshader_regs: 4,
    };
    let k2 = ComputeKernelPacket {
        mode: CdmDispatchMode::IndirectGlobal,
        uniform_workgroup_size: false,
        usc_pipeline_ptr: 0x804,
        grid_size: [1024, 1, 1],
        threadgroup_size: [64, 1, 1],
        shared_memory_bytes: 16,
        register_count: 0,
        preshader_regs: 0,
    };
    let barrier0 = CdmBarrier {
        wait_for_completion: true,
        flush_caches: true,
    };
    let barrier1 = CdmBarrier {
        wait_for_completion: false,
        flush_caches: true,
    };
    let link_va = POOL5_DATA_BASE + 0x8000;

    let mut builder = CdmStreamBuilder::new();
    builder
        .push_kernel(k0)
        .expect("k0")
        .push_barrier(barrier0)
        .push_kernel(k1)
        .expect("k1")
        .push_barrier(barrier1)
        .push_kernel(k2)
        .expect("k2")
        .push_stream_link(link_va)
        .expect("link");
    let bytes = builder.finish().expect("finish multi-packet stream");

    // 3 kernels (96 B) + 2 barriers (8 B) + 1 link (8 B) + 1 terminate (4 B) = 116 B
    assert_eq!(bytes.len(), 3 * 32 + 2 * 4 + 8 + 4);

    let decoded = decode_cdm_stream(&bytes).expect("decode multi-packet stream");
    let expected = vec![
        CdmPacket::ComputeKernel(k0),
        CdmPacket::Barrier(barrier0),
        CdmPacket::ComputeKernel(k1),
        CdmPacket::Barrier(barrier1),
        CdmPacket::ComputeKernel(k2),
        CdmPacket::StreamLink { target_va: link_va },
        CdmPacket::StreamTerminate,
    ];
    assert_eq!(decoded, expected);

    let reencoded = encode_cdm_packets(&decoded).expect("re-encode multi-packet stream");
    assert_eq!(reencoded, bytes);
}

#[test]
fn builder_rejects_invalid_kernel_and_link_parameters() {
    let mut b = CdmStreamBuilder::new();

    // Zero grid dim.
    let mut k = sample_kernel(0x100);
    k.grid_size = [1, 0, 1];
    assert_eq!(
        b.push_kernel(k),
        Err(CdmError::ZeroGridDimension([1, 0, 1]))
    );

    // Zero threadgroup dim.
    let mut k = sample_kernel(0x100);
    k.threadgroup_size = [1, 1, 0];
    assert_eq!(
        b.push_kernel(k),
        Err(CdmError::ZeroThreadgroupDimension([1, 1, 0]))
    );

    // Threadgroup volume > 1024.
    let mut k = sample_kernel(0x100);
    k.threadgroup_size = [32, 32, 2];
    assert_eq!(
        b.push_kernel(k),
        Err(CdmError::ThreadgroupVolumeExceeded {
            size: [32, 32, 2],
            volume: 2048,
        })
    );

    // Saturating overflow check on huge dimensions.
    let mut k = sample_kernel(0x100);
    k.threadgroup_size = [65536, 65536, 1];
    assert!(matches!(
        b.push_kernel(k),
        Err(CdmError::ThreadgroupVolumeExceeded { volume, .. })
            if volume > u64::from(MAX_THREADGROUP_THREADS)
    ));

    // Shared memory out of range.
    let mut k = sample_kernel(0x100);
    k.shared_memory_bytes = MAX_SHARED_MEMORY_BYTES + 16;
    assert_eq!(
        b.push_kernel(k),
        Err(CdmError::SharedMemoryOutOfRange(
            MAX_SHARED_MEMORY_BYTES + 16
        ))
    );

    // Misaligned shared memory.
    let mut k = sample_kernel(0x100);
    k.shared_memory_bytes = 24;
    assert_eq!(b.push_kernel(k), Err(CdmError::MisalignedSharedMemory(24)));

    // Register count out of range.
    let mut k = sample_kernel(0x100);
    k.register_count = MAX_REGISTER_COUNT + 1;
    assert_eq!(
        b.push_kernel(k),
        Err(CdmError::InvalidRegisterCount(MAX_REGISTER_COUNT + 1))
    );

    // Preshader regs out of range.
    let mut k = sample_kernel(0x100);
    k.preshader_regs = MAX_PRESHADER_REGS + 1;
    assert_eq!(
        b.push_kernel(k),
        Err(CdmError::InvalidPreshaderRegs(MAX_PRESHADER_REGS + 1))
    );

    // Misaligned USC pipeline pointer.
    let k = sample_kernel(0x102);
    assert_eq!(
        b.push_kernel(k),
        Err(CdmError::MisalignedPipelinePtr(0x102))
    );

    // Invalid stream link VAs.
    assert_eq!(b.push_stream_link(0), Err(CdmError::InvalidStreamLinkVa(0)));
    assert_eq!(
        b.push_stream_link(POOL5_DATA_BASE + 2),
        Err(CdmError::InvalidStreamLinkVa(POOL5_DATA_BASE + 2))
    );
    assert_eq!(
        b.push_stream_link(MAX_GPU_VA_EXCLUSIVE),
        Err(CdmError::InvalidStreamLinkVa(MAX_GPU_VA_EXCLUSIVE))
    );
}

#[test]
fn decoder_and_verifier_reject_malformed_streams_and_unowned_targets() {
    let pipeline_heap_va = POOL1_USC_EXEC_BASE + 0x2000;
    let link_chunk_va = POOL5_DATA_BASE + 0x6000;

    let owned = [
        MemoryRange {
            res_id: 20,
            gpu_va: pipeline_heap_va,
            size: 0x1000,
            is_code_heap: false,
        },
        MemoryRange {
            res_id: 21,
            gpu_va: link_chunk_va,
            size: 0x1000,
            is_code_heap: false,
        },
    ];
    let listed: BTreeSet<u32> = [20, 21].into_iter().collect();

    // Empty & misaligned streams.
    assert_eq!(
        verify_cdm_stream(&[], pipeline_heap_va, &owned, &listed),
        Err(CdmError::EmptyStream)
    );
    assert_eq!(
        verify_cdm_stream(&[0u8; 6], pipeline_heap_va, &owned, &listed),
        Err(CdmError::MisalignedStreamLength(6))
    );

    // Unknown block type (tag = 2 -> 0x4000_0000).
    let bad_tag = (2u32 << 29).to_le_bytes();
    assert_eq!(
        decode_cdm_stream(&bad_tag),
        Err(CdmError::UnknownBlockType(2))
    );

    // Truncated ComputeKernel (only 4 words instead of 8).
    let trunc_kernel = [0u8; 16];
    assert_eq!(
        decode_cdm_stream(&trunc_kernel),
        Err(CdmError::TruncatedPacket {
            block_type: CdmBlockType::ComputeKernel,
            byte_offset: 0,
            expected_words: 8,
            available_words: 4,
        })
    );

    // Truncated StreamLink (only 1 word instead of 2).
    let trunc_link = (4u32 << 29).to_le_bytes();
    assert_eq!(
        decode_cdm_stream(&trunc_link),
        Err(CdmError::TruncatedPacket {
            block_type: CdmBlockType::StreamLink,
            byte_offset: 0,
            expected_words: 2,
            available_words: 1,
        })
    );

    // Non-zero reserved bits in StreamTerminate.
    let bad_term = ((5u32 << 29) | 1).to_le_bytes();
    assert_eq!(
        decode_cdm_stream(&bad_term),
        Err(CdmError::NonZeroReservedBits {
            byte_offset: 0,
            word: (5u32 << 29) | 1,
        })
    );

    // Missing terminator.
    let no_term =
        encode_cdm_packets(&[CdmPacket::Barrier(CdmBarrier::default())]).expect("encode barrier");
    assert_eq!(
        verify_cdm_stream(&no_term, pipeline_heap_va, &owned, &listed),
        Err(CdmError::MissingTerminator)
    );

    // Trailing packet after StreamTerminate.
    let trailing_after_term = encode_cdm_packets(&[
        CdmPacket::StreamTerminate,
        CdmPacket::Barrier(CdmBarrier::default()),
        CdmPacket::StreamTerminate,
    ])
    .expect("encode trailing");
    assert_eq!(
        verify_cdm_stream(&trailing_after_term, pipeline_heap_va, &owned, &listed),
        Err(CdmError::TrailingDataAfterTerminator { packet_index: 0 })
    );

    // Pipeline descriptor straddling end of pipeline_heap (needs 23 bytes, only 16 remain).
    let mut b = CdmStreamBuilder::new();
    b.push_kernel(sample_kernel(0x1000 - 16))
        .expect("push edge kernel");
    let edge_bytes = b.finish().expect("finish edge");
    assert_eq!(
        verify_cdm_stream(&edge_bytes, pipeline_heap_va, &owned, &listed),
        Err(CdmError::UnownedAddress {
            label: "usc_pipeline_descriptor",
            va: pipeline_heap_va + 0x1000 - 16,
            len: USC_DESCRIPTOR_LEN as u64,
        })
    );

    // Owned pipeline heap, but missing from segment resource list.
    let mut b = CdmStreamBuilder::new();
    b.push_kernel(sample_kernel(0x100)).expect("push kernel");
    let valid_kernel_bytes = b.finish().expect("finish valid kernel");
    let listed_without_pipeline: BTreeSet<u32> = [21].into_iter().collect();
    assert_eq!(
        verify_cdm_stream(
            &valid_kernel_bytes,
            pipeline_heap_va,
            &owned,
            &listed_without_pipeline,
        ),
        Err(CdmError::UnlistedResource {
            label: "usc_pipeline_descriptor",
            res_id: 20,
        })
    );

    // StreamLink to unowned VA.
    let rogue_va = POOL5_DATA_BASE + 0x99_0000;
    let mut b = CdmStreamBuilder::new();
    b.push_stream_link(rogue_va).expect("push rogue link");
    let rogue_link_bytes = b.finish().expect("finish rogue link");
    assert_eq!(
        verify_cdm_stream(&rogue_link_bytes, pipeline_heap_va, &owned, &listed),
        Err(CdmError::UnownedAddress {
            label: "cdm_stream_link",
            va: rogue_va,
            len: 4,
        })
    );

    // StreamLink to owned but unlisted resource.
    let mut b = CdmStreamBuilder::new();
    b.push_stream_link(link_chunk_va).expect("push valid link");
    let valid_link_bytes = b.finish().expect("finish valid link");
    let listed_without_link: BTreeSet<u32> = [20].into_iter().collect();
    assert_eq!(
        verify_cdm_stream(
            &valid_link_bytes,
            pipeline_heap_va,
            &owned,
            &listed_without_link,
        ),
        Err(CdmError::UnlistedResource {
            label: "cdm_stream_link",
            res_id: 21,
        })
    );
}

#[test]
fn integrated_compute_submission_with_cdm_verifier() {
    let code_va = POOL1_USC_EXEC_BASE + 0x1000;
    let pipeline_heap_va = POOL1_USC_EXEC_BASE + 0x2000;
    let cdm_va = POOL5_DATA_BASE + 0x1000;
    let uniform_va = POOL5_DATA_BASE + 0x2000;
    let out_va = POOL5_DATA_BASE + 0x4000;

    let shader = build_write_magic(0xdead_beef, uniform_va, 0x1000).expect("build write_magic");

    let mut cdm_builder = CdmStreamBuilder::new();
    cdm_builder
        .push_kernel(sample_kernel(0x100))
        .expect("push write_magic kernel");
    let cdm_bytes = cdm_builder.finish().expect("finish write_magic CDM");
    assert_eq!(cdm_bytes.len(), 0x24);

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
        MemoryRange {
            res_id: 14,
            gpu_va: pipeline_heap_va,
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
        ResourceBinding {
            res_id: 14,
            flags: agx_iogpu::RESOURCE_FLAG_COMPUTE_RO,
        },
    ];
    let seg_list =
        BuiltSegmentList::build(0x100_0000, 0x0ac, 0x40c, 0x4000, &bindings).expect("seg_list");

    let hw_hdr = HardwareKernelCommandHeader::default();
    let compute_cmd = ComputeHardwareKernelCommand {
        cdm_stream_start_va: cdm_va,
        cdm_stream_end_va: cdm_va + cdm_bytes.len() as u64,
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

    let report = verify_compute_submission_with_cdm(
        &hw_hdr,
        &compute_cmd,
        &trailing,
        &seg_list,
        &owned,
        &shader,
        limits,
        &cdm_bytes,
        pipeline_heap_va,
    )
    .expect("valid submission + CDM stream must pass");
    assert_eq!(
        report,
        CdmVerifyReport {
            byte_len: 0x24,
            packet_count: 2,
            kernel_count: 1,
            barrier_count: 0,
            stream_link_count: 0,
        }
    );

    // Negative: CDM byte length disagrees with cdm_stream_end_va - cdm_stream_start_va.
    let bad_range_cmd = ComputeHardwareKernelCommand {
        cdm_stream_end_va: cdm_va + 0x100,
        ..compute_cmd
    };
    assert_eq!(
        verify_compute_submission_with_cdm(
            &hw_hdr,
            &bad_range_cmd,
            &trailing,
            &seg_list,
            &owned,
            &shader,
            limits,
            &cdm_bytes,
            pipeline_heap_va,
        ),
        Err(SubmitVerifyError::CdmLengthMismatch {
            expected: 0x100,
            actual: 0x24,
        })
    );

    // Negative: pipeline_heap_va outside owned ranges -> CdmStreamInvalid(UnownedAddress).
    let rogue_heap = POOL1_USC_EXEC_BASE + 0x9_0000;
    assert_eq!(
        verify_compute_submission_with_cdm(
            &hw_hdr,
            &compute_cmd,
            &trailing,
            &seg_list,
            &owned,
            &shader,
            limits,
            &cdm_bytes,
            rogue_heap,
        ),
        Err(SubmitVerifyError::CdmStreamInvalid(
            CdmError::UnownedAddress {
                label: "usc_pipeline_descriptor",
                va: rogue_heap + 0x100,
                len: USC_DESCRIPTOR_LEN as u64,
            }
        ))
    );
}
