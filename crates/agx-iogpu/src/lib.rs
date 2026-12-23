// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Apple `IOGPUFamily`/`AGXG13X` compute wire structures, safety gate, CDM stream
//! builder, pre-submit address & shader verifier, and gated direct IOKit transport (zero Metal).
//!
//! Contains **zero** IOKit FFI calls and keeps [`ARMED_STAGE_CEILING`] pinned to [`Stage::S0`].

pub mod builder;
pub mod cdm;
pub mod gate;
#[cfg(all(target_os = "macos", feature = "session-registry"))]
mod registry;
#[cfg(any(test, all(target_os = "macos", feature = "session-registry")))]
pub mod resident;
pub mod session;
pub mod transport;
pub mod wire;

pub use builder::{
    BuiltSegmentList, MemoryRange, ResourceBinding, SubmitVerifyError, verify_compute_submission,
    verify_compute_submission_with_cdm, verify_silicon_binary_submission,
    verify_silicon_compute_submission,
};
pub use cdm::{
    CdmBarrier, CdmBlockType, CdmDispatchMode, CdmError, CdmPacket, CdmStreamBuilder,
    CdmVerifyReport, ComputeKernelPacket, MAX_GPU_VA_EXCLUSIVE, MAX_PRESHADER_REGS,
    MAX_REGISTER_COUNT, MAX_SHARED_MEMORY_BYTES, MAX_THREADGROUP_THREADS, SHARED_MEMORY_ALIGNMENT,
    SILICON_CDM_ACTIVE_BYTES, SILICON_CDM_BARRIER_WORD, SILICON_CDM_LAUNCH_WORD0,
    SILICON_CDM_PADDED_BYTES, SILICON_CDM_TERMINATE_WORD, decode_cdm_stream, encode_cdm_packets,
    encode_silicon_single_dispatch, verify_cdm_stream,
};
pub use gate::{
    ALLOWLIST, ARMED_STAGE_CEILING, BuildProfile, GateError, Stage, check_build_allowlist,
    check_selector_allowed, check_trap_allowed,
};
pub use wire::{
    COMPUTE_MAP_FLAG_MASK, ComputeHardwareKernelCommand, DeviceShmemData, GidGroupOut,
    HW_CMD_SUBTYPE_COMPUTE, HardwareKernelCommandHeader, KernelCommandHeader,
    MAX_ENTRIES_PER_RESOURCE_GROUP, MAX_FENCE_SLOT_ID, NewCommandQueueArgs, NewCommandQueueOut,
    NewResourceArgs, NewResourceReturnData, NotificationQueueData, NotificationRingEntry,
    POOL1_USC_EXEC_BASE, POOL1_USC_EXEC_SIZE, POOL5_DATA_BASE, POOL5_DATA_SIZE,
    RES_F14_DATA_BUFFER, RES_F14_PIPELINE_HEAP, RES_F14_USC_CODE_HEAP, RES_F58_DATA_BUFFER,
    RES_F58_PIPELINE_HEAP, RES_F58_USC_CODE_HEAP, RESOURCE_FLAG_COMPUTE_RO,
    RESOURCE_FLAG_COMPUTE_RW, RESOURCE_FLAG_GENERAL_RO, RESOURCE_FLAG_GENERAL_RW,
    SEG_CMD_TYPE_AGX_HW, SEL_CREATE_NOTIFICATION_QUEUE, SEL_CREATE_SHMEM, SEL_DELETE_COMMAND_QUEUE,
    SEL_DELETE_RESOURCE, SEL_DESTROY_NOTIFICATION_QUEUE, SEL_DESTROY_SHMEM, SEL_GET_NEXT_GID_GROUP,
    SEL_INVALIDATE_ICACHE, SEL_NEW_COMMAND_QUEUE, SEL_NEW_RESOURCE, SEL_SET_NOTIFICATION_QUEUE,
    SegmentListHeader, SegmentResourceDescGroup, SegmentResourceListHeader,
    SubmitCommandBufferArgs, TRAP_DELETE_RESOURCE, TRAP_SUBMIT_COMMAND_BUFFER, TrailingBlockHeader,
    TrailingEntry24, VALID_RESOURCE_FLAG_MASK,
};
