// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline segment resource list builder and pre-submit address & shader verifier.
//!
//! Enforces `docs/design/apple-silicon-backend.md` ("Safety and isolation"):
//! - Every GPU virtual address referenced in a compute command buffer, USC descriptor, or trailing
//!   entry must fall strictly inside an owned [`MemoryRange`].
//! - Every owned resource referenced by address must be declared in the segment resource list.
//! - The shader binary must decode bijectively and pass [`agx_codegen::verify_program`].

use std::collections::BTreeSet;
use std::fmt;

use agx_codegen::{
    AgxBinary, SiliconBinary, USC_DESCRIPTOR_LEN, UscDescriptor, VerifyLimits, decode_program,
    verify_program,
};

use crate::cdm::{
    CdmError, CdmVerifyReport, SILICON_CDM_ACTIVE_BYTES, SILICON_CDM_BARRIER_WORD,
    SILICON_CDM_LAUNCH_WORD0, SILICON_CDM_TERMINATE_WORD, verify_cdm_stream,
};
use crate::wire::{
    COMPUTE_MAP_FLAG_MASK, ComputeHardwareKernelCommand, G13_STATE_BYTES, G13StateLayout,
    HW_CMD_SUBTYPE_COMPUTE, HardwareKernelCommandHeader, MAX_ENTRIES_PER_RESOURCE_GROUP,
    MAX_FENCE_SLOT_ID, POOL1_USC_EXEC_BASE, RESOURCE_FLAG_COMPUTE_RW, SegmentListHeader,
    SegmentResourceDescGroup, SegmentResourceListHeader, TrailingEntry24, VALID_RESOURCE_FLAG_MASK,
};

/// An owned GPU memory allocation tracked by the direct IOGPU client.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MemoryRange {
    pub res_id: u32,
    pub gpu_va: u64,
    pub size: u64,
    pub is_code_heap: bool,
}

impl MemoryRange {
    /// Returns `true` if `[va, va + len)` lies completely within this allocation.
    #[must_use]
    pub fn contains_span(self, va: u64, len: u64) -> bool {
        let Some(end) = va.checked_add(len) else {
            return false;
        };
        let Some(range_end) = self.gpu_va.checked_add(self.size) else {
            return false;
        };
        va >= self.gpu_va && end <= range_end
    }
}

/// One resource binding inside a segment resource list.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ResourceBinding {
    pub res_id: u32,
    pub flags: u16,
}

/// Errors returned by the segment list builder or pre-submit verifier.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SubmitVerifyError {
    EmptyResourceList,
    InvalidComputeState,
    InvalidResourceFlags {
        res_id: u32,
        flags: u16,
    },
    InvalidCmdBufRange {
        start: u32,
        end: u32,
        shmem_size: u32,
    },
    InvalidHwSubtype(u32),
    FenceSlotOutOfRange(u32),
    InvalidCdmRange {
        start: u64,
        end: u64,
    },
    UnownedAddress {
        label: &'static str,
        va: u64,
        len: u64,
    },
    UnlistedResource {
        label: &'static str,
        res_id: u32,
    },
    ShaderCodeNotInCodeHeap {
        va: u64,
        len: u64,
    },
    InvalidUscDescriptor(String),
    ShaderVerifyFailed(String),
    CdmLengthMismatch {
        expected: u64,
        actual: usize,
    },
    CdmStreamInvalid(CdmError),
}

impl fmt::Display for SubmitVerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidComputeState => {
                write!(f, "invalid G13 compute state allocation or tail pointers")
            }
            Self::EmptyResourceList => write!(f, "segment resource list is empty"),
            Self::InvalidResourceFlags { res_id, flags } => {
                write!(f, "resource {res_id} has invalid flags {flags:#06x}")
            }
            Self::InvalidCmdBufRange {
                start,
                end,
                shmem_size,
            } => write!(
                f,
                "invalid cmd_buf range [{start:#x}, {end:#x}) for shmem size {shmem_size:#x}"
            ),
            Self::InvalidHwSubtype(s) => write!(f, "expected compute subtype 3, got {s}"),
            Self::FenceSlotOutOfRange(id) => {
                write!(
                    f,
                    "fence/slot ID {id:#x} exceeds max {MAX_FENCE_SLOT_ID:#x}"
                )
            }
            Self::InvalidCdmRange { start, end } => {
                write!(f, "invalid CDM stream range [{start:#x}, {end:#x})")
            }
            Self::UnownedAddress { label, va, len } => {
                write!(
                    f,
                    "{label} span [{va:#x}, +{len:#x}) not in any owned memory object"
                )
            }
            Self::UnlistedResource { label, res_id } => {
                write!(
                    f,
                    "{label} uses resource {res_id} missing from segment resource list"
                )
            }
            Self::ShaderCodeNotInCodeHeap { va, len } => {
                write!(
                    f,
                    "shader code [{va:#x}, +{len:#x}) is not inside an owned Pool 1 code heap"
                )
            }
            Self::InvalidUscDescriptor(msg) => write!(f, "invalid USC descriptor: {msg}"),
            Self::ShaderVerifyFailed(msg) => write!(f, "shader verification failed: {msg}"),
            Self::CdmLengthMismatch { expected, actual } => write!(
                f,
                "CDM stream byte length {actual} does not match command range length {expected}"
            ),
            Self::CdmStreamInvalid(err) => write!(f, "CDM stream verification failed: {err}"),
        }
    }
}

impl std::error::Error for SubmitVerifyError {}

/// Packed single-segment resource list ready to copy into `shmem_id = 1` (`+0x18`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BuiltSegmentList {
    pub list_header: SegmentListHeader,
    pub seg_header: SegmentResourceListHeader,
    pub groups: Vec<SegmentResourceDescGroup>,
    pub used_bytes: usize,
}

impl BuiltSegmentList {
    /// Builds and validates a single-segment resource list from `bindings`.
    ///
    /// # Errors
    /// Returns [`SubmitVerifyError`] if `bindings` is empty, any flags are invalid, or the
    /// command-buffer offset range is invalid.
    pub fn build(
        segment_gid: u64,
        cmd_buf_start: u32,
        cmd_buf_end: u32,
        cmd_buf_shmem_size: u32,
        bindings: &[ResourceBinding],
    ) -> Result<Self, SubmitVerifyError> {
        if bindings.is_empty() {
            return Err(SubmitVerifyError::EmptyResourceList);
        }
        if cmd_buf_start >= cmd_buf_end || cmd_buf_end > cmd_buf_shmem_size {
            return Err(SubmitVerifyError::InvalidCmdBufRange {
                start: cmd_buf_start,
                end: cmd_buf_end,
                shmem_size: cmd_buf_shmem_size,
            });
        }
        for b in bindings {
            let invalid_bits = (b.flags & !VALID_RESOURCE_FLAG_MASK) != 0;
            // `AGXAllocationList2::initWithSharedResourceList` rejects mixing bits [11:10]
            // (`0xc00`) with lower stage bits [9:0], and requires every write bit (`0x82a`)
            // to have its paired read bit (`0x415`) set.
            let mixed_high_low = (b.flags & 0x0c00) != 0 && (b.flags & !0x0c00) != 0;
            let write_bits = b.flags & 0x082a;
            let read_bits = b.flags & 0x0415;
            let unpaired_write = write_bits != 0 && ((read_bits << 1) & b.flags) != write_bits;
            if b.flags == 0 || invalid_bits || mixed_high_low || unpaired_write {
                return Err(SubmitVerifyError::InvalidResourceFlags {
                    res_id: b.res_id,
                    flags: b.flags,
                });
            }
        }

        let mut groups = Vec::new();
        for chunk in bindings.chunks(MAX_ENTRIES_PER_RESOURCE_GROUP) {
            let mut g = SegmentResourceDescGroup::default();
            for (i, b) in chunk.iter().enumerate() {
                g.resource_ids[i] = b.res_id;
                g.resource_flags[i] = b.flags;
            }
            g.entry_count = chunk.len() as u16;
            groups.push(g);
        }

        let used_bytes = 0x30 + groups.len() * 0x40;
        Ok(Self {
            list_header: SegmentListHeader {
                header_pad_or_id: 0,
                num_segments: 1,
                header_flags_or_pad: 0,
            },
            seg_header: SegmentResourceListHeader {
                segment_gid,
                cmd_buf_start_offset: cmd_buf_start,
                cmd_buf_end_offset: cmd_buf_end,
                aux_shmem_offset: 0,
                seg_hdr_pad: [0u8; 8],
                num_resource_groups: groups.len() as u32,
            },
            groups,
            used_bytes,
        })
    }

    /// Returns the set of all declared resource IDs across all groups.
    #[must_use]
    pub fn listed_resource_ids(&self) -> BTreeSet<u32> {
        let mut ids = BTreeSet::new();
        for g in &self.groups {
            let n = usize::from(g.entry_count).min(MAX_ENTRIES_PER_RESOURCE_GROUP);
            for &id in &g.resource_ids[..n] {
                ids.insert(id);
            }
        }
        ids
    }

    /// Serializes this single-segment resource list into `dst` (starting at `+0x00`), stamping
    /// `list_gid` at `+0x00` and `0x8000_0000 | used_bytes` at `+0x0c` (`IOGPUCommandQueue`
    /// final-list header format on `26B131`).
    ///
    /// # Errors
    /// Returns [`SubmitVerifyError::InvalidCmdBufRange`] if `dst.len() < self.used_bytes`.
    pub fn encode_into(&self, list_gid: u64, dst: &mut [u8]) -> Result<usize, SubmitVerifyError> {
        if dst.len() < self.used_bytes {
            return Err(SubmitVerifyError::InvalidCmdBufRange {
                start: 0,
                end: self.used_bytes as u32,
                shmem_size: dst.len() as u32,
            });
        }
        let mut hdr = self.list_header;
        hdr.header_pad_or_id = list_gid;
        hdr.header_flags_or_pad = 0x8000_0000 | (self.used_bytes as u32);
        dst[0x00..0x10].copy_from_slice(&hdr.to_bytes());
        dst[0x10..0x30].copy_from_slice(&self.seg_header.to_bytes());
        for (i, g) in self.groups.iter().enumerate() {
            let off = 0x30 + i * 0x40;
            dst[off..off + 0x40].copy_from_slice(&g.to_bytes());
        }
        Ok(self.used_bytes)
    }
}

fn check_compute_stage_flags(seg_list: &BuiltSegmentList) -> Result<(), SubmitVerifyError> {
    for g in &seg_list.groups {
        let n = usize::from(g.entry_count).min(MAX_ENTRIES_PER_RESOURCE_GROUP);
        for i in 0..n {
            let flags = g.resource_flags[i];
            if (flags & COMPUTE_MAP_FLAG_MASK) == 0 {
                return Err(SubmitVerifyError::InvalidResourceFlags {
                    res_id: g.resource_ids[i],
                    flags,
                });
            }
        }
    }
    Ok(())
}

fn find_owner(owned: &[MemoryRange], va: u64, len: u64) -> Option<MemoryRange> {
    owned.iter().copied().find(|r| r.contains_span(va, len))
}

pub(crate) fn check_owned_and_listed(
    label: &'static str,
    va: u64,
    len: u64,
    owned: &[MemoryRange],
    listed: &BTreeSet<u32>,
) -> Result<MemoryRange, SubmitVerifyError> {
    let owner =
        find_owner(owned, va, len).ok_or(SubmitVerifyError::UnownedAddress { label, va, len })?;
    if !listed.contains(&owner.res_id) {
        return Err(SubmitVerifyError::UnlistedResource {
            label,
            res_id: owner.res_id,
        });
    }
    Ok(owner)
}

fn check_compute_state(
    cmd: &ComputeHardwareKernelCommand,
    seg: &BuiltSegmentList,
    owned: &[MemoryRange],
    listed: &BTreeSet<u32>,
) -> Result<(), SubmitVerifyError> {
    let base = cmd.aux_buf_va;
    let owner = check_owned_and_listed("aux_buf", base, G13_STATE_BYTES, owned, listed)?;
    let tail = cmd.uniform_table_base_va;
    if base == 0
        || owner.is_code_heap
        || base != owner.gpu_va
        || ![G13StateLayout::M1Pro, G13StateLayout::M1Ultra]
            .iter()
            .any(|layout| base + layout.tail_offset() == tail)
        || cmd.state_tail_rest != [tail + 8, tail + 16, tail + 24]
    {
        return Err(SubmitVerifyError::InvalidComputeState);
    }
    for group in &seg.groups {
        for (&id, &flags) in group
            .resource_ids
            .iter()
            .zip(&group.resource_flags)
            .take(usize::from(group.entry_count))
        {
            if id == owner.res_id && flags & RESOURCE_FLAG_COMPUTE_RW != RESOURCE_FLAG_COMPUTE_RW {
                return Err(SubmitVerifyError::InvalidResourceFlags { res_id: id, flags });
            }
        }
    }
    Ok(())
}

/// Complete offline pre-submit verifier for a direct IOGPU compute submission.
///
/// Validates hardware header bounds, CDM/aux/uniform/trailing VAs against `owned` allocations and
/// `seg_list`, decodes and checks the 23-byte USC descriptor, confirms the shader PC lies inside
/// an owned Pool 1 code heap, and runs [`agx_codegen::verify_program`] on the decoded shader bytes.
///
/// # Errors
/// Returns [`SubmitVerifyError`] if any address, resource, descriptor, or shader check fails.
pub fn verify_compute_submission(
    hw_hdr: &HardwareKernelCommandHeader,
    compute_cmd: &ComputeHardwareKernelCommand,
    trailing: &[TrailingEntry24],
    seg_list: &BuiltSegmentList,
    owned: &[MemoryRange],
    shader: &AgxBinary,
    shader_limits: VerifyLimits,
) -> Result<(), SubmitVerifyError> {
    if hw_hdr.subtype != HW_CMD_SUBTYPE_COMPUTE {
        return Err(SubmitVerifyError::InvalidHwSubtype(hw_hdr.subtype));
    }
    for &slot_id in &hw_hdr.fence_or_slot_ids {
        if slot_id > MAX_FENCE_SLOT_ID {
            return Err(SubmitVerifyError::FenceSlotOutOfRange(slot_id));
        }
    }

    check_compute_stage_flags(seg_list)?;
    let listed = seg_list.listed_resource_ids();

    if compute_cmd.cdm_stream_start_va == 0
        || compute_cmd.cdm_stream_end_va <= compute_cmd.cdm_stream_start_va
    {
        return Err(SubmitVerifyError::InvalidCdmRange {
            start: compute_cmd.cdm_stream_start_va,
            end: compute_cmd.cdm_stream_end_va,
        });
    }
    let cdm_len = compute_cmd.cdm_stream_end_va - compute_cmd.cdm_stream_start_va;
    check_owned_and_listed(
        "cdm_stream",
        compute_cmd.cdm_stream_start_va,
        cdm_len,
        owned,
        &listed,
    )?;

    if compute_cmd.aux_buf_va != 0 {
        check_compute_state(compute_cmd, seg_list, owned, &listed)?;
    } else if compute_cmd.uniform_table_base_va != 0 {
        // Legacy Tier-1 fixtures have no hardware state allocation.
        check_owned_and_listed(
            "uniform_table",
            compute_cmd.uniform_table_base_va,
            4,
            owned,
            &listed,
        )?;
    }

    for entry in trailing {
        if entry.buffer_va != 0 {
            check_owned_and_listed("trailing_entry", entry.buffer_va, 4, owned, &listed)?;
        }
    }

    // Verify 23-byte USC descriptor + Pool 1 shader code bounds + uniform VA bounds.
    let usc = UscDescriptor::decode(&shader.usc_descriptor)
        .map_err(|e| SubmitVerifyError::InvalidUscDescriptor(e.to_string()))?;
    let uniform_bytes = u64::from(usc.uniform_half_regs) * 2;
    check_owned_and_listed(
        "usc_uniform",
        usc.uniform_gpu_va,
        uniform_bytes,
        owned,
        &listed,
    )?;

    let shader_va = POOL1_USC_EXEC_BASE + u64::from(usc.shader_pc_offset);
    let code_len = shader.code.len() as u64;
    let code_owner =
        check_owned_and_listed("usc_shader_code", shader_va, code_len, owned, &listed)?;
    if !code_owner.is_code_heap {
        return Err(SubmitVerifyError::ShaderCodeNotInCodeHeap {
            va: shader_va,
            len: code_len,
        });
    }

    // Re-decode and statically verify shader bytes from scratch (defense in depth).
    let insts = decode_program(&shader.code)
        .map_err(|e| SubmitVerifyError::ShaderVerifyFailed(e.to_string()))?;
    verify_program(&insts, shader_limits)
        .map_err(|e| SubmitVerifyError::ShaderVerifyFailed(e.to_string()))?;

    Ok(())
}

/// Complete offline pre-submit verifier for a direct IOGPU compute submission **and** its CDM stream.
///
/// Runs [`verify_compute_submission`], confirms `cdm_bytes.len()` matches
/// `compute_cmd.cdm_stream_end_va - compute_cmd.cdm_stream_start_va`, and runs
/// [`verify_cdm_stream`] against `pipeline_heap_va`, `owned`, and `seg_list`.
///
/// # Errors
/// Returns [`SubmitVerifyError`] if any submission, length, or CDM stream check fails.
#[allow(clippy::too_many_arguments)]
pub fn verify_compute_submission_with_cdm(
    hw_hdr: &HardwareKernelCommandHeader,
    compute_cmd: &ComputeHardwareKernelCommand,
    trailing: &[TrailingEntry24],
    seg_list: &BuiltSegmentList,
    owned: &[MemoryRange],
    shader: &AgxBinary,
    shader_limits: VerifyLimits,
    cdm_bytes: &[u8],
    pipeline_heap_va: u64,
) -> Result<CdmVerifyReport, SubmitVerifyError> {
    verify_compute_submission(
        hw_hdr,
        compute_cmd,
        trailing,
        seg_list,
        owned,
        shader,
        shader_limits,
    )?;

    let expected_len = compute_cmd.cdm_stream_end_va - compute_cmd.cdm_stream_start_va;
    if cdm_bytes.len() as u64 != expected_len {
        return Err(SubmitVerifyError::CdmLengthMismatch {
            expected: expected_len,
            actual: cdm_bytes.len(),
        });
    }

    let listed = seg_list.listed_resource_ids();
    verify_cdm_stream(cdm_bytes, pipeline_heap_va, owned, &listed)
        .map_err(SubmitVerifyError::CdmStreamInvalid)
}

#[allow(clippy::too_many_arguments)]
fn verify_silicon_raw_submission(
    hw_hdr: &HardwareKernelCommandHeader,
    compute_cmd: &ComputeHardwareKernelCommand,
    seg_list: &BuiltSegmentList,
    owned: &[MemoryRange],
    shader_code: &[u8],
    usc_descriptor: &[u8; USC_DESCRIPTOR_LEN],
    cdm_bytes: &[u8],
    pipeline_heap_base_va: u64,
    out_buf_va: u64,
) -> Result<(), SubmitVerifyError> {
    if hw_hdr.subtype != HW_CMD_SUBTYPE_COMPUTE {
        return Err(SubmitVerifyError::InvalidHwSubtype(hw_hdr.subtype));
    }
    for &slot_id in &hw_hdr.fence_or_slot_ids {
        if slot_id > MAX_FENCE_SLOT_ID {
            return Err(SubmitVerifyError::FenceSlotOutOfRange(slot_id));
        }
    }

    check_compute_stage_flags(seg_list)?;
    let listed = seg_list.listed_resource_ids();
    if compute_cmd.cdm_stream_start_va == 0
        || compute_cmd.cdm_stream_end_va <= compute_cmd.cdm_stream_start_va
    {
        return Err(SubmitVerifyError::InvalidCdmRange {
            start: compute_cmd.cdm_stream_start_va,
            end: compute_cmd.cdm_stream_end_va,
        });
    }
    let cdm_len = compute_cmd.cdm_stream_end_va - compute_cmd.cdm_stream_start_va;
    if cdm_len != SILICON_CDM_ACTIVE_BYTES as u64 || cdm_bytes.len() < SILICON_CDM_ACTIVE_BYTES {
        return Err(SubmitVerifyError::CdmLengthMismatch {
            expected: SILICON_CDM_ACTIVE_BYTES as u64,
            actual: cdm_bytes.len(),
        });
    }
    check_owned_and_listed(
        "cdm_stream",
        compute_cmd.cdm_stream_start_va,
        cdm_bytes.len() as u64,
        owned,
        &listed,
    )?;

    check_compute_state(compute_cmd, seg_list, owned, &listed)?;
    check_owned_and_listed("out_buf", out_buf_va, 16, owned, &listed)?;

    // Decode and verify 23-byte USC descriptor + Pool 1 shader code + Pool 5 uniform buffer.
    let usc = UscDescriptor::decode(usc_descriptor)
        .map_err(|e| SubmitVerifyError::InvalidUscDescriptor(e.to_string()))?;
    let uniform_bytes = u64::from(usc.uniform_half_regs) * 2;
    check_owned_and_listed(
        "usc_uniform",
        usc.uniform_gpu_va,
        uniform_bytes,
        owned,
        &listed,
    )?;

    let shader_va = POOL1_USC_EXEC_BASE + u64::from(usc.shader_pc_offset);
    let code_len = shader_code.len() as u64;
    let code_owner =
        check_owned_and_listed("usc_shader_code", shader_va, code_len, owned, &listed)?;
    if !code_owner.is_code_heap {
        return Err(SubmitVerifyError::ShaderCodeNotInCodeHeap {
            va: shader_va,
            len: code_len,
        });
    }
    // Silicon shader must be non-empty, 16-bit aligned, and terminate with either `wait 0/1; stop`
    // or `wait 0/1; pop_exec; stop` (for shaders with `if_icmp` predication).
    let n = shader_code.len();
    let ends_wait_stop = n >= 4
        && shader_code[n - 4] == 0x38
        && shader_code[n - 3] <= 1
        && shader_code[n - 2..] == [0x88, 0x00];
    let ends_wait_pop_stop = n >= 10
        && shader_code[n - 10] == 0x38
        && shader_code[n - 9] <= 1
        && shader_code[n - 8] == 0x52
        && shader_code[n - 2..] == [0x88, 0x00];
    if !n.is_multiple_of(2) || (!ends_wait_stop && !ends_wait_pop_stop) {
        return Err(SubmitVerifyError::ShaderVerifyFailed(
            "silicon G13 shader must end with wait 0/1; [pop_exec;] stop".to_owned(),
        ));
    }

    // Verify silicon 40-byte CDM stream header, Pool 1 pipeline pointer, barrier, and terminator.
    let word = |idx: usize| -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([
            cdm_bytes[off],
            cdm_bytes[off + 1],
            cdm_bytes[off + 2],
            cdm_bytes[off + 3],
        ])
    };
    if word(0) != SILICON_CDM_LAUNCH_WORD0 {
        return Err(SubmitVerifyError::CdmStreamInvalid(
            CdmError::NonZeroReservedBits {
                byte_offset: 0,
                word: word(0),
            },
        ));
    }
    let pipeline_off = word(1);
    if !pipeline_off.is_multiple_of(64) {
        return Err(SubmitVerifyError::CdmStreamInvalid(
            CdmError::MisalignedPipelinePtr(pipeline_off),
        ));
    }
    let pipeline_va = pipeline_heap_base_va + u64::from(pipeline_off);
    check_owned_and_listed(
        "usc_pipeline_descriptor",
        pipeline_va,
        usc_descriptor.len() as u64,
        owned,
        &listed,
    )?;
    if word(8) != SILICON_CDM_BARRIER_WORD {
        return Err(SubmitVerifyError::CdmStreamInvalid(
            CdmError::NonZeroReservedBits {
                byte_offset: 32,
                word: word(8),
            },
        ));
    }
    if word(9) != SILICON_CDM_TERMINATE_WORD {
        return Err(SubmitVerifyError::CdmStreamInvalid(
            CdmError::MissingTerminator,
        ));
    }
    Ok(())
}

/// Pre-submit verifier for a typed [`SiliconBinary`] compute submission (preserves distinct
/// silicon vs Tier-1 binary types all the way to IOGPU submission).
///
/// # Errors
/// Returns [`SubmitVerifyError`] if any address, resource binding, descriptor, shader, or CDM
/// check fails.
#[allow(clippy::too_many_arguments)]
pub fn verify_silicon_binary_submission(
    hw_hdr: &HardwareKernelCommandHeader,
    compute_cmd: &ComputeHardwareKernelCommand,
    seg_list: &BuiltSegmentList,
    owned: &[MemoryRange],
    shader: &SiliconBinary,
    cdm_bytes: &[u8],
    pipeline_heap_base_va: u64,
    out_buf_va: u64,
) -> Result<(), SubmitVerifyError> {
    verify_silicon_raw_submission(
        hw_hdr,
        compute_cmd,
        seg_list,
        owned,
        &shader.code,
        &shader.usc_descriptor,
        cdm_bytes,
        pipeline_heap_base_va,
        out_buf_va,
    )
}

/// Pre-submit verifier for a silicon-encoded Apple G13 `S3` single-dispatch compute submission.
///
/// # Errors
/// Returns [`SubmitVerifyError`] if any address, resource binding, descriptor, shader, or CDM
/// check fails.
#[allow(clippy::too_many_arguments)]
pub fn verify_silicon_compute_submission(
    hw_hdr: &HardwareKernelCommandHeader,
    compute_cmd: &ComputeHardwareKernelCommand,
    seg_list: &BuiltSegmentList,
    owned: &[MemoryRange],
    shader: &AgxBinary,
    cdm_bytes: &[u8],
    pipeline_heap_base_va: u64,
    out_buf_va: u64,
) -> Result<(), SubmitVerifyError> {
    verify_silicon_raw_submission(
        hw_hdr,
        compute_cmd,
        seg_list,
        owned,
        &shader.code,
        &shader.usc_descriptor,
        cdm_bytes,
        pipeline_heap_base_va,
        out_buf_va,
    )
}
