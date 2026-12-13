// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room `#[repr(C)]` wire structures for `IOGPUFamily 162.16.1` / `AGXG13X 362.5.1`
//! (macOS `26B131`), with compile-time byte-size assertions.

/// Pool 1 USC executable code aperture base (`4 GiB`).
pub const POOL1_USC_EXEC_BASE: u64 = 0x11_0000_0000;
/// Pool 1 USC executable code aperture size (`4 GiB`).
pub const POOL1_USC_EXEC_SIZE: u64 = 0x1_0000_0000;
/// Pool 5 general data aperture base (`364 GiB`).
pub const POOL5_DATA_BASE: u64 = 0x15_0000_0000;
/// Pool 5 general data aperture size (`364 GiB`).
pub const POOL5_DATA_SIZE: u64 = 364 * 1024 * 1024 * 1024;

/// Selector constants (`IOGPUDeviceUserClient` / `AGXDeviceUserClient`).
pub const SEL_GET_NEXT_GID_GROUP: u32 = 6;
pub const SEL_NEW_COMMAND_QUEUE: u32 = 7;
pub const SEL_DELETE_COMMAND_QUEUE: u32 = 8;
pub const SEL_NEW_RESOURCE: u32 = 9;
pub const SEL_DELETE_RESOURCE: u32 = 10;
pub const SEL_CREATE_SHMEM: u32 = 14;
pub const SEL_DESTROY_SHMEM: u32 = 15;
pub const SEL_CREATE_NOTIFICATION_QUEUE: u32 = 16;
pub const SEL_DESTROY_NOTIFICATION_QUEUE: u32 = 17;
pub const SEL_SET_NOTIFICATION_QUEUE: u32 = 28;
pub const SEL_INVALIDATE_ICACHE: u32 = 0x110;

/// Trap constants (`IOGPUDeviceUserClient`).
pub const TRAP_SUBMIT_COMMAND_BUFFER: u32 = 0;
pub const TRAP_DELETE_RESOURCE: u32 = 1;

/// Segment kernel command type for `AGXHardwareKernelCommand` (`0x10000`).
pub const SEG_CMD_TYPE_AGX_HW: u32 = 0x10000;
/// Subtype `3` = Compute inside `AGXHardwareKernelCommand` (`+0xa0`).
pub const HW_CMD_SUBTYPE_COMPUTE: u32 = 3;
/// Maximum allowed entries per `AGXSegmentResourceDescGroup`.
pub const MAX_ENTRIES_PER_RESOURCE_GROUP: usize = 6;
/// Maximum allowed fence/slot ID in `AGXHardwareKernelCommand::fence_or_slot_ids`.
pub const MAX_FENCE_SLOT_ID: u32 = 0x3ff;
/// Valid resource-flag bitmask union validated by `AGXAllocationList2::initWithSharedResourceList`.
pub const VALID_RESOURCE_FLAG_MASK: u16 = 0x415 | 0x82a | 0x80 | 0xc3f | 0xc00;
/// Compute stage read-only resource flag (bit 0 -> `AGXAllocationList2 +0x10`).
pub const RESOURCE_FLAG_COMPUTE_RO: u16 = 0x0001;
/// Compute stage read-write resource flag (bits 0+1 -> `AGXAllocationList2 +0x18`).
pub const RESOURCE_FLAG_COMPUTE_RW: u16 = 0x0003;
/// General/blit read-only resource flag (bit 10 -> `AGXAllocationList2 +0x60`).
pub const RESOURCE_FLAG_GENERAL_RO: u16 = 0x0400;
/// General/blit read-write resource flag (bits 10+11 -> `AGXAllocationList2 +0x68`).
pub const RESOURCE_FLAG_GENERAL_RW: u16 = 0x0c00;
/// Resource-flag bits consumed by `AGXCommandQueue::processComputeSetup` to bind resources into
/// `AGXCLCommandDescriptor` for UAT page-table commit (`+0x10`, `+0x18`, `+0x60`, `+0x68`).
pub const COMPUTE_MAP_FLAG_MASK: u16 = 0x0c03;

/// Observed `IOGPUNewResourceArgs::resource_flags` (`+0x14`) for Pool 5 data buffers.
pub const RES_F14_DATA_BUFFER: u32 = 0x4430;
/// Observed `IOGPUNewResourceArgs::resource_flags` (`+0x14`) for Pool 1 USC executable code heaps.
pub const RES_F14_USC_CODE_HEAP: u32 = 0x8430;
/// Observed `IOGPUNewResourceArgs::resource_flags` (`+0x14`) for Pool 1 pipeline heaps.
pub const RES_F14_PIPELINE_HEAP: u32 = 0xc430;

/// Observed `IOGPUNewResourceArgs::agx_vendor_options` (`+0x58`) for Pool 5 data buffers (`1 <<
/// 27`).
pub const RES_F58_DATA_BUFFER: u64 = 0x0800_0000;
/// Observed `IOGPUNewResourceArgs::agx_vendor_options` (`+0x58`) for Pool 1 USC code heaps (`7 <<
/// 27`).
pub const RES_F58_USC_CODE_HEAP: u64 = 0x3800_0000;
/// Observed `IOGPUNewResourceArgs::agx_vendor_options` (`+0x58`) for Pool 1 pipeline heaps (`9 <<
/// 27`).
pub const RES_F58_PIPELINE_HEAP: u64 = 0x4800_0000;

/// `sel 9` (`s_new_resource`) input struct (`0x68` = `104 B`, `IOGPUNewResourceArgs` on `26B131`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NewResourceArgs {
    pub resource_type: u32,
    pub cache_mode: u32,
    pub wire_flags_08: u32,
    pub reserved_0c: u32,
    pub reserved_10: [u8; 3],
    pub flag_13: u8,
    pub resource_flags: u32,
    pub protection_options: u64,
    pub arg_20: u64,
    pub arg_28: u64,
    pub alignment_or_min: u32,
    pub gpu_va_high_or_bits: u32,
    pub client_addr: u64,
    pub parent_cpu_base: u64,
    pub allocation_size: u64,
    pub parent_resource_id: u32,
    pub pad_54: u32,
    pub agx_vendor_options: u64,
    pub agx_vendor_ext_60: u64,
}

impl NewResourceArgs {
    /// Standalone Pool 5 CPU+GPU read-write data buffer (`0x15_0000_0000+`).
    ///
    /// Keeps `flag_13 = 0` so `AGXResource::getMappingOptions` uses the default Pool 5 RW mapping.
    #[must_use]
    pub const fn data_buffer(allocation_size: u64) -> Self {
        Self::standalone_buffer(allocation_size, 0, RES_F14_DATA_BUFFER, RES_F58_DATA_BUFFER)
    }

    /// Standalone Pool 1 USC executable code heap (`0x11_0000_0000+`, returned as 32-bit offset).
    ///
    /// Sets `flag_13 = 1` (`args+0x13`) so `AGXResource::getMappingOptions` decodes `f14` bit 15
    /// (`0x8000`) and `f58` (`0x3800_0000`) into Pool 1 + `relative_va_flag` (bit 36).
    #[must_use]
    pub const fn usc_code_heap(allocation_size: u64) -> Self {
        Self::standalone_buffer(
            allocation_size,
            1,
            RES_F14_USC_CODE_HEAP,
            RES_F58_USC_CODE_HEAP,
        )
    }

    /// Standalone Pool 1 pipeline heap (`0x11_0000_0000+`, returned as 32-bit offset).
    ///
    /// Sets `flag_13 = 1` (`args+0x13`) so `AGXResource::getMappingOptions` decodes `f14` bit 15
    /// (`0x8000`) and `f58` (`0x4800_0000`) into Pool 1 RW + `relative_va_flag` (bit 36).
    #[must_use]
    pub const fn pipeline_heap(allocation_size: u64) -> Self {
        Self::standalone_buffer(
            allocation_size,
            1,
            RES_F14_PIPELINE_HEAP,
            RES_F58_PIPELINE_HEAP,
        )
    }

    const fn standalone_buffer(
        allocation_size: u64,
        flag_13: u8,
        resource_flags: u32,
        agx_vendor_options: u64,
    ) -> Self {
        Self {
            resource_type: 0,
            cache_mode: 0,
            wire_flags_08: 0,
            reserved_0c: 0,
            reserved_10: [0; 3],
            flag_13,
            resource_flags,
            protection_options: 0,
            arg_20: 0,
            arg_28: 0,
            alignment_or_min: 0,
            gpu_va_high_or_bits: 0,
            client_addr: 0,
            parent_cpu_base: 0,
            allocation_size,
            parent_resource_id: 0,
            pad_54: 0,
            agx_vendor_options,
            agx_vendor_ext_60: 0,
        }
    }

    /// Encodes `self` into the exact `0x68`-byte little-endian `sel 9` input buffer.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0x68] {
        let mut out = [0u8; 0x68];
        out[0x00..0x04].copy_from_slice(&self.resource_type.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.cache_mode.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.wire_flags_08.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.reserved_0c.to_le_bytes());
        out[0x10..0x13].copy_from_slice(&self.reserved_10);
        out[0x13] = self.flag_13;
        out[0x14..0x18].copy_from_slice(&self.resource_flags.to_le_bytes());
        out[0x18..0x20].copy_from_slice(&self.protection_options.to_le_bytes());
        out[0x20..0x28].copy_from_slice(&self.arg_20.to_le_bytes());
        out[0x28..0x30].copy_from_slice(&self.arg_28.to_le_bytes());
        out[0x30..0x34].copy_from_slice(&self.alignment_or_min.to_le_bytes());
        out[0x34..0x38].copy_from_slice(&self.gpu_va_high_or_bits.to_le_bytes());
        out[0x38..0x40].copy_from_slice(&self.client_addr.to_le_bytes());
        out[0x40..0x48].copy_from_slice(&self.parent_cpu_base.to_le_bytes());
        out[0x48..0x50].copy_from_slice(&self.allocation_size.to_le_bytes());
        out[0x50..0x54].copy_from_slice(&self.parent_resource_id.to_le_bytes());
        out[0x54..0x58].copy_from_slice(&self.pad_54.to_le_bytes());
        out[0x58..0x60].copy_from_slice(&self.agx_vendor_options.to_le_bytes());
        out[0x60..0x68].copy_from_slice(&self.agx_vendor_ext_60.to_le_bytes());
        out
    }
}

/// `sel 9` (`s_new_resource`) output struct (`0x58` = `88 B`, `IOGPUNewResourceReturnData` on
/// `26B131`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NewResourceReturnData {
    pub gpu_va: u64,
    pub cpu_va: u64,
    pub client_shared_ro: u64,
    pub client_shared_rw: u64,
    pub return_flags: u32,
    pub resource_id: u32,
    pub resident_size: u64,
    pub resource_gid: u64,
    pub storage_gid: u64,
    pub reserved_40: u64,
    pub protection_options: u64,
    pub gpu_mapping_size: u64,
}

impl NewResourceReturnData {
    /// Decodes the exact `0x58`-byte little-endian `sel 9` output buffer.
    #[must_use]
    pub fn from_bytes(raw: &[u8; 0x58]) -> Self {
        let u64_at = |off: usize| -> u64 {
            u64::from_le_bytes([
                raw[off],
                raw[off + 1],
                raw[off + 2],
                raw[off + 3],
                raw[off + 4],
                raw[off + 5],
                raw[off + 6],
                raw[off + 7],
            ])
        };
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        Self {
            gpu_va: u64_at(0x00),
            cpu_va: u64_at(0x08),
            client_shared_ro: u64_at(0x10),
            client_shared_rw: u64_at(0x18),
            return_flags: u32_at(0x20),
            resource_id: u32_at(0x24),
            resident_size: u64_at(0x28),
            resource_gid: u64_at(0x30),
            storage_gid: u64_at(0x38),
            reserved_40: u64_at(0x40),
            protection_options: u64_at(0x48),
            gpu_mapping_size: u64_at(0x50),
        }
    }
}

/// `sel 7` (`s_new_command_queue`) input struct (`0x410` = `1040 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NewCommandQueueArgs {
    pub name: [u8; 1024],
    pub priority_or_qos: u32,
    pub flag_404: u8,
    pub flag_405: u8,
    pub pad_406: u16,
    pub agx_ext: u64,
}

impl NewCommandQueueArgs {
    /// Creates a zero-initialized `NewCommandQueueArgs` with `label` copied into `name` and
    /// validated `priority_or_qos < 5`.
    #[must_use]
    pub fn new(label: &str, priority_or_qos: u32) -> Self {
        let mut name = [0u8; 1024];
        let bytes = label.as_bytes();
        let copy_len = bytes.len().min(1023);
        name[..copy_len].copy_from_slice(&bytes[..copy_len]);
        Self {
            name,
            priority_or_qos: priority_or_qos.min(4),
            flag_404: 0,
            flag_405: 0,
            pad_406: 0,
            agx_ext: 0,
        }
    }
}

/// `sel 7` (`s_new_command_queue`) output struct (`16 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NewCommandQueueOut {
    pub queue_id: u32,
    pub pad_04: u32,
    pub queue_gid: u64,
}

/// `sel 16` (`s_create_notificationqueue`) output struct (`16 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NotificationQueueData {
    pub ring_cpu_va: u64,
    pub nq_id: u32,
    pub pad_0c: u32,
}

/// `sel 14` (`s_create_shmem`) output struct (`16 B`, verified live on Apple M1 Pro `26B131`).
///
/// Unlike legacy `IOAccelDeviceShmemData`, `IOGPUFamily 162.16.1` places `shmem_length` at `+0x08`
/// and `shmem_id` at `+0x0c`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DeviceShmemData {
    pub shmem_cpu_va: u64,
    pub shmem_length: u32,
    pub shmem_id: u32,
}

/// `0x28` = `40 B` notification ring payload enqueued by `IOGPUFenceMachine`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NotificationRingEntry {
    pub notify_token: u64,
    pub timestamp_0_ns: u64,
    pub timestamp_1_ns: u64,
    pub status: u32,
    pub pad_1c: u32,
    pub aux_u64: u64,
}

impl NotificationRingEntry {
    /// Decodes a `0x28`-byte little-endian `IOSharedDataQueue` completion record.
    #[must_use]
    pub fn from_bytes(raw: &[u8; 0x28]) -> Self {
        let u64_at = |off: usize| -> u64 {
            u64::from_le_bytes([
                raw[off],
                raw[off + 1],
                raw[off + 2],
                raw[off + 3],
                raw[off + 4],
                raw[off + 5],
                raw[off + 6],
                raw[off + 7],
            ])
        };
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]])
        };
        Self {
            notify_token: u64_at(0x00),
            timestamp_0_ns: u64_at(0x08),
            timestamp_1_ns: u64_at(0x10),
            status: u32_at(0x18),
            pad_1c: u32_at(0x1c),
            aux_u64: u64_at(0x20),
        }
    }
}

/// `trap 0` (`t_submit_command_buffer`) argument struct (`0x40` = `64 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SubmitCommandBufferArgs {
    pub cmd_buf_shmem_id: u32,
    pub seg_list_shmem_id: u32,
    pub aux_shmem_id: u32,
    pub pad_0c: u32,
    pub scheduled_notify_token: u64,
    pub completed_notify_token: u64,
    pub shmem_id_20: u32,
    pub field_24_2f: [u8; 12],
    pub agx_field_30: u32,
    pub pad_34: u32,
    pub agx_field_38: u64,
}

impl SubmitCommandBufferArgs {
    /// Encodes `self` into the exact `0x40`-byte little-endian `trap 0` argument buffer.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0x40] {
        let mut out = [0u8; 0x40];
        out[0x00..0x04].copy_from_slice(&self.cmd_buf_shmem_id.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.seg_list_shmem_id.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.aux_shmem_id.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.pad_0c.to_le_bytes());
        out[0x10..0x18].copy_from_slice(&self.scheduled_notify_token.to_le_bytes());
        out[0x18..0x20].copy_from_slice(&self.completed_notify_token.to_le_bytes());
        out[0x20..0x24].copy_from_slice(&self.shmem_id_20.to_le_bytes());
        out[0x24..0x30].copy_from_slice(&self.field_24_2f);
        out[0x30..0x34].copy_from_slice(&self.agx_field_30.to_le_bytes());
        out[0x34..0x38].copy_from_slice(&self.pad_34.to_le_bytes());
        out[0x38..0x40].copy_from_slice(&self.agx_field_38.to_le_bytes());
        out
    }
}

/// `sel 6` (`s_get_next_gid_group`) output struct (`16 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GidGroupOut {
    pub gid_start: u64,
    pub gid_end: u64,
}

/// `IOGPUSegmentListHeader` (`0x10` = `16 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SegmentListHeader {
    pub header_pad_or_id: u64,
    pub num_segments: u32,
    pub header_flags_or_pad: u32,
}

impl SegmentListHeader {
    /// Encodes `self` into the exact `0x10`-byte little-endian `IOGPUSegmentListHeader`.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0x10] {
        let mut out = [0u8; 0x10];
        out[0x00..0x08].copy_from_slice(&self.header_pad_or_id.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.num_segments.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.header_flags_or_pad.to_le_bytes());
        out
    }
}

/// `IOGPUSegmentResourceListHeader` (`0x20` = `32 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SegmentResourceListHeader {
    pub segment_gid: u64,
    pub cmd_buf_start_offset: u32,
    pub cmd_buf_end_offset: u32,
    pub aux_shmem_offset: u32,
    pub seg_hdr_pad: [u8; 8],
    pub num_resource_groups: u32,
}

impl SegmentResourceListHeader {
    /// Encodes `self` into the exact `0x20`-byte little-endian `IOGPUSegmentResourceListHeader`.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0x20] {
        let mut out = [0u8; 0x20];
        out[0x00..0x08].copy_from_slice(&self.segment_gid.to_le_bytes());
        out[0x08..0x0c].copy_from_slice(&self.cmd_buf_start_offset.to_le_bytes());
        out[0x0c..0x10].copy_from_slice(&self.cmd_buf_end_offset.to_le_bytes());
        out[0x10..0x14].copy_from_slice(&self.aux_shmem_offset.to_le_bytes());
        out[0x14..0x1c].copy_from_slice(&self.seg_hdr_pad);
        out[0x1c..0x20].copy_from_slice(&self.num_resource_groups.to_le_bytes());
        out
    }
}

/// `AGXSegmentResourceDescGroup` (`0x40` = `64 B`, up to 6 resource entries).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct SegmentResourceDescGroup {
    pub resource_ids: [u32; 6],
    pub group_mid_18_2f: [u8; 24],
    pub resource_flags: [u16; 6],
    pub group_pad_3c: u16,
    pub entry_count: u16,
}

impl SegmentResourceDescGroup {
    /// Encodes `self` into the exact `0x40`-byte little-endian `AGXSegmentResourceDescGroup`.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0x40] {
        let mut out = [0u8; 0x40];
        for (i, id) in self.resource_ids.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        out[0x18..0x30].copy_from_slice(&self.group_mid_18_2f);
        for (i, fl) in self.resource_flags.iter().enumerate() {
            out[0x30 + i * 2..0x30 + i * 2 + 2].copy_from_slice(&fl.to_le_bytes());
        }
        out[0x3c..0x3e].copy_from_slice(&self.group_pad_3c.to_le_bytes());
        out[0x3e..0x40].copy_from_slice(&self.entry_count.to_le_bytes());
        out
    }
}

/// `AGXKernelCommand` 8-byte envelope (`[0x0ac, 0x0b4)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct KernelCommandHeader {
    pub cmd_type: u32,
    pub cmd_size: u32,
}

impl KernelCommandHeader {
    /// Encodes `self` into the exact 8-byte little-endian `AGXKernelCommand` envelope.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0x08] {
        let mut out = [0u8; 0x08];
        out[0x00..0x04].copy_from_slice(&self.cmd_type.to_le_bytes());
        out[0x04..0x08].copy_from_slice(&self.cmd_size.to_le_bytes());
        out
    }
}

/// `AGXHardwareKernelCommand` fixed header (`0xc0` = `192 B`, `[0x0b4, 0x174)`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HardwareKernelCommandHeader {
    pub hw_cmd_prefix: [u8; 0x90],
    pub var_block_payload_bytes: u32,
    pub pad_94_9b: [u8; 8],
    pub subcmd_size: u32,
    pub subtype: u32,
    pub fence_or_slot_ids: [u32; 6],
    pub tail_bc_bf: u32,
}

impl Default for HardwareKernelCommandHeader {
    fn default() -> Self {
        Self {
            hw_cmd_prefix: [0u8; 0x90],
            var_block_payload_bytes: 0,
            pad_94_9b: [0u8; 8],
            subcmd_size: 0x270,
            subtype: HW_CMD_SUBTYPE_COMPUTE,
            fence_or_slot_ids: [0u32; 6],
            tail_bc_bf: 0,
        }
    }
}

impl HardwareKernelCommandHeader {
    /// Encodes `self` into the exact `0xc0`-byte little-endian `AGXHardwareKernelCommand` header.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0xc0] {
        let mut out = [0u8; 0xc0];
        out[0x00..0x90].copy_from_slice(&self.hw_cmd_prefix);
        out[0x90..0x94].copy_from_slice(&self.var_block_payload_bytes.to_le_bytes());
        out[0x94..0x9c].copy_from_slice(&self.pad_94_9b);
        out[0x9c..0xa0].copy_from_slice(&self.subcmd_size.to_le_bytes());
        out[0xa0..0xa4].copy_from_slice(&self.subtype.to_le_bytes());
        for (i, id) in self.fence_or_slot_ids.iter().enumerate() {
            out[0xa4 + i * 4..0xa4 + i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        out[0xbc..0xc0].copy_from_slice(&self.tail_bc_bf.to_le_bytes());
        out
    }
}

/// Conservative backing for G13 compute state on build 26B131. Reserve the
/// larger observed mapping for both models, independently of shader uniforms.
/// See benchmarks/metal/g13-recovery.md for the two observed tail offsets.
pub const G13_STATE_BYTES: u64 = 0x4_4000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum G13StateLayout {
    M1Pro,
    M1Ultra,
}

impl G13StateLayout {
    pub fn for_model(model: &str) -> Option<Self> {
        match model {
            "MacBookPro18,3" => Some(Self::M1Pro),
            "Mac13,2" => Some(Self::M1Ultra),
            _ => None,
        }
    }

    pub const fn tail_offset(self) -> u64 {
        match self {
            Self::M1Pro => 0xf600,
            Self::M1Ultra => 0x3_bd00,
        }
    }
}

/// `AGXComputeHardwareKernelCommand` (`0x270` = `624 B`, `[0x174, 0x3e4)`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ComputeHardwareKernelCommand {
    pub cdm_stream_start_va: u64,
    pub pad_008_057: [u8; 0x50],
    pub aux_buf_va: u64,
    pub cdm_stream_end_va: u64,
    pub pad_068_06f: u64,
    /// Legacy name for the first of four compute-state tail pointers.
    /// The shader reads its uniforms through the separate USC descriptor.
    pub uniform_table_base_va: u64,
    pub state_tail_rest: [u64; 3],
    pub pad_090_0df: [u8; 0x50],
    pub compute_copied_block: [u8; 0x78],
    pub pad_158_1fc: [u8; 0xa5],
    pub compute_flag_1fd: u8,
    pub pad_1fe_258: [u8; 0x5b],
    pub compute_flag_259: u8,
    pub pad_25a_25b: [u8; 2],
    pub compute_field_25c_lo: u32,
    pub compute_field_25c_hi: u32,
    pub compute_field_264: u32,
    pub pad_268_26f: [u8; 8],
}

impl Default for ComputeHardwareKernelCommand {
    fn default() -> Self {
        Self {
            cdm_stream_start_va: 0,
            pad_008_057: [0u8; 0x50],
            aux_buf_va: 0,
            cdm_stream_end_va: 0,
            pad_068_06f: 0,
            uniform_table_base_va: 0,
            state_tail_rest: [0; 3],
            pad_090_0df: [0u8; 0x50],
            compute_copied_block: [0u8; 0x78],
            pad_158_1fc: [0u8; 0xa5],
            compute_flag_1fd: 0,
            pad_1fe_258: [0u8; 0x5b],
            compute_flag_259: 0,
            pad_25a_25b: [0u8; 2],
            // `AGXMTLCounterSampler::fwTokenEncode` requires `-1` (`u32::MAX`) when no counter
            // sample buffer is attached; `0` would attempt to resolve resource ID 0 and fail!
            compute_field_25c_lo: u32::MAX,
            compute_field_25c_hi: u32::MAX,
            compute_field_264: u32::MAX,
            pad_268_26f: [0u8; 8],
        }
    }
}

impl ComputeHardwareKernelCommand {
    /// Bind one writable state area, with four consecutive 64-bit tail slots.
    pub fn with_state(mut self, layout: G13StateLayout, base: u64) -> Option<Self> {
        base.checked_add(G13_STATE_BYTES)?;
        let tail = base + layout.tail_offset();
        self.aux_buf_va = base;
        self.uniform_table_base_va = tail;
        self.state_tail_rest = [tail + 8, tail + 16, tail + 24];
        Some(self)
    }

    /// Encodes `self` into the exact `0x270`-byte little-endian `AGXComputeHardwareKernelCommand`.
    #[must_use]
    pub fn to_bytes(&self) -> [u8; 0x270] {
        let mut out = [0u8; 0x270];
        out[0x000..0x008].copy_from_slice(&self.cdm_stream_start_va.to_le_bytes());
        out[0x008..0x058].copy_from_slice(&self.pad_008_057);
        out[0x058..0x060].copy_from_slice(&self.aux_buf_va.to_le_bytes());
        out[0x060..0x068].copy_from_slice(&self.cdm_stream_end_va.to_le_bytes());
        out[0x068..0x070].copy_from_slice(&self.pad_068_06f.to_le_bytes());
        out[0x070..0x078].copy_from_slice(&self.uniform_table_base_va.to_le_bytes());
        for (dst, va) in out[0x078..0x090]
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(self.state_tail_rest)
        {
            dst.copy_from_slice(&va.to_le_bytes());
        }
        out[0x090..0x0e0].copy_from_slice(&self.pad_090_0df);
        out[0x0e0..0x158].copy_from_slice(&self.compute_copied_block);
        out[0x158..0x1fd].copy_from_slice(&self.pad_158_1fc);
        out[0x1fd] = self.compute_flag_1fd;
        out[0x1fe..0x259].copy_from_slice(&self.pad_1fe_258);
        out[0x259] = self.compute_flag_259;
        out[0x25a..0x25c].copy_from_slice(&self.pad_25a_25b);
        out[0x25c..0x260].copy_from_slice(&self.compute_field_25c_lo.to_le_bytes());
        out[0x260..0x264].copy_from_slice(&self.compute_field_25c_hi.to_le_bytes());
        out[0x264..0x268].copy_from_slice(&self.compute_field_264.to_le_bytes());
        out[0x268..0x270].copy_from_slice(&self.pad_268_26f);
        out
    }
}

/// Variable trailing block header (`0x10` = `16 B`, `[0x3e4, 0x3f4)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TrailingBlockHeader {
    pub u16_list_count: u32,
    pub entry24_count: u32,
    pub var_hdr_tail: [u8; 8],
}

/// Single 24-byte trailing entry (`0x18` = `24 B`, `[0x3f4, 0x40c)`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct TrailingEntry24 {
    pub buffer_va: u64,
    pub reserved: [u8; 16],
}

// Compile-time wire structure size proofs for macOS `26B131` `IOGPUFamily`.
const _: () = {
    assert!(core::mem::size_of::<NewResourceArgs>() == 0x68);
    assert!(core::mem::offset_of!(NewResourceArgs, resource_flags) == 0x14);
    assert!(core::mem::offset_of!(NewResourceArgs, protection_options) == 0x18);
    assert!(core::mem::offset_of!(NewResourceArgs, allocation_size) == 0x48);
    assert!(core::mem::offset_of!(NewResourceArgs, parent_resource_id) == 0x50);
    assert!(core::mem::offset_of!(NewResourceArgs, agx_vendor_options) == 0x58);
    assert!(core::mem::offset_of!(NewResourceArgs, agx_vendor_ext_60) == 0x60);
    assert!(core::mem::size_of::<NewResourceReturnData>() == 0x58);
    assert!(core::mem::offset_of!(NewResourceReturnData, gpu_va) == 0x00);
    assert!(core::mem::offset_of!(NewResourceReturnData, cpu_va) == 0x08);
    assert!(core::mem::offset_of!(NewResourceReturnData, resource_id) == 0x24);
    assert!(core::mem::offset_of!(NewResourceReturnData, resident_size) == 0x28);
    assert!(core::mem::offset_of!(NewResourceReturnData, resource_gid) == 0x30);
    assert!(core::mem::offset_of!(NewResourceReturnData, protection_options) == 0x48);
    assert!(core::mem::offset_of!(NewResourceReturnData, gpu_mapping_size) == 0x50);
    assert!(core::mem::size_of::<NewCommandQueueArgs>() == 0x410);
    assert!(core::mem::size_of::<NewCommandQueueOut>() == 0x10);
    assert!(core::mem::size_of::<NotificationQueueData>() == 0x10);
    assert!(core::mem::size_of::<DeviceShmemData>() == 0x10);
    assert!(core::mem::offset_of!(DeviceShmemData, shmem_length) == 0x08);
    assert!(core::mem::offset_of!(DeviceShmemData, shmem_id) == 0x0c);
    assert!(core::mem::size_of::<NotificationRingEntry>() == 0x28);
    assert!(core::mem::size_of::<SubmitCommandBufferArgs>() == 0x40);
    assert!(core::mem::size_of::<GidGroupOut>() == 0x10);
    assert!(core::mem::size_of::<SegmentListHeader>() == 0x10);
    assert!(core::mem::size_of::<SegmentResourceListHeader>() == 0x20);
    assert!(core::mem::size_of::<SegmentResourceDescGroup>() == 0x40);
    assert!(core::mem::size_of::<KernelCommandHeader>() == 0x08);
    assert!(core::mem::size_of::<HardwareKernelCommandHeader>() == 0xc0);
    assert!(core::mem::size_of::<ComputeHardwareKernelCommand>() == 0x270);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, aux_buf_va) == 0x58);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, cdm_stream_end_va) == 0x60);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, uniform_table_base_va) == 0x70);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, compute_copied_block) == 0xe0);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, compute_flag_1fd) == 0x1fd);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, compute_flag_259) == 0x259);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, compute_field_25c_lo) == 0x25c);
    assert!(core::mem::offset_of!(ComputeHardwareKernelCommand, compute_field_264) == 0x264);
    assert!(core::mem::size_of::<TrailingBlockHeader>() == 0x10);
    assert!(core::mem::size_of::<TrailingEntry24>() == 0x18);
};
