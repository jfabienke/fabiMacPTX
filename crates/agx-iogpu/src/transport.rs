// SPDX-License-Identifier: MIT OR Apache-2.0
//! Gated direct Apple Silicon IOKit (`IOGPUFamily` / `AGXG13X`) compute transport.
//!
//! Default builds (`Stage::S0`) compile **zero** IOKit FFI symbols. Enabling `live-iogpu`
//! (or `live-iogpu-s1..s3`) additionally enforces at runtime:
//! 1. `FABIMACPTX_LIVE_GO=1` environment variable is set.
//! 2. `FABIMACPTX_HOST_ALLOW` matches the host's exact `sysctl -n hw.model` (prevents accidental
//!    execution on a primary workstation).
//! 3. `sw_vers -buildVersion` and loaded `IOGPUFamily` / `AGXG13X` kext UUIDs match
//!    [`crate::gate::ALLOWLIST`].
//! 4. Compute submissions additionally require a qualified model on that profile.
//! 5. Pre- and post-run `ioreg` `recoveryCount` / `lastRecoveryTime` health gate.

use std::fmt;
use std::process::Command;

use crate::gate::{GateError, Stage, check_build_allowlist};

/// Environment variable required to arm live IOKit probes at runtime (`=1`).
pub const ENV_LIVE_GO: &str = "FABIMACPTX_LIVE_GO";
/// Environment variable required to explicitly confirm the target Mac's `hw.model`.
pub const ENV_HOST_ALLOW: &str = "FABIMACPTX_HOST_ALLOW";
/// `IOServiceOpen` user-client type for `AGXDeviceUserClient`.
pub const AGX_USER_CLIENT_TYPE: u32 = 0x10_0005;

/// Snapshot of host identity and GPU health read purely via `sysctl`/`sw_vers`/`kmutil`/`ioreg`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HostSnapshot {
    pub hw_model: String,
    pub macos_build: String,
    pub iogpu_uuid: String,
    pub agx_uuid: String,
    pub recovery_count: u64,
    pub last_recovery_time: u64,
}

/// Results from an `S1` read-only user-client probe (`sel 0`, `sel 1`, `sel 5`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct S1Report {
    pub hw_model: String,
    pub config_bytes: [u8; 64],
    pub device_name: String,
    pub device_info_bytes: [u8; 32],
    pub pre_recovery_count: u64,
    pub post_recovery_count: u64,
}

/// Results from an `S2` object-lifecycle probe (queue + notification ring + GID + shmem +
/// teardown).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct S2Report {
    pub s1: S1Report,
    pub gid_start: u64,
    pub gid_end: u64,
    pub queue_id: u32,
    pub queue_gid: u64,
    pub nq_id: u32,
    pub ring_cpu_va: u64,
    pub shmem_id: u32,
    pub shmem_length: u32,
    pub shmem_cpu_va: u64,
    pub post_recovery_count: u64,
}

/// Summary of a single `sel 9` (`s_new_resource`) allocation returned in [`S2bReport`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResourceAllocReport {
    pub label: &'static str,
    pub resource_id: u32,
    pub gpu_va: u64,
    pub cpu_va: u64,
    pub resident_size: u64,
    pub gpu_mapping_size: u64,
    pub resource_gid: u64,
}

/// Results from an `S2b` resource-lifecycle probe (`S2` objects + `sel 9`/`sel 10` for Pool 5
/// data, Pool 1 USC code heap, and Pool 1 pipeline heap; zero GPU work).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct S2bReport {
    pub s2: S2Report,
    pub data_buffer: ResourceAllocReport,
    pub usc_code_heap: ResourceAllocReport,
    pub pipeline_heap: ResourceAllocReport,
    pub post_recovery_count: u64,
}

/// Results from an `S3` live single-dispatch direct IOGPU compute run (`write_magic` via `trap 0`
/// + `IOSharedDataQueue` completion ring, zero Metal linked).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct S3Report {
    pub device_name: String,
    pub queue_id: u32,
    pub nq_id: u32,
    pub seg_shmem_id: u32,
    pub cmd_shmem_id: u32,
    pub out_gpu_va: u64,
    pub code_gpu_offset: u64,
    pub pipeline_gpu_offset: u64,
    pub trap_out_status: u32,
    pub scheduled_seen: bool,
    pub completed_status: u32,
    pub gpu_elapsed_ns: u64,
    pub out_before: u32,
    pub out_after: u32,
    pub guard_words: [u32; 3],
    pub pre_recovery_count: u64,
    pub post_recovery_count: u64,
}

/// Results from a `D1` live multi-thread compute + `invalidateICache` + soak run on Apple Silicon
/// G13, using clean-room G13 hardware shaders and zero Metal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct D1Report {
    pub device_name: String,
    pub element_count: usize,
    pub grid_size: [u32; 3],
    pub threadgroup_size: [u32; 3],
    pub vec_add_gpu_ns: u64,
    pub vec_mul_gpu_ns: u64,
    pub icache_invalidations: u32,
    pub soak_dispatches: u32,
    pub soak_min_gpu_ns: u64,
    pub soak_median_gpu_ns: u64,
    pub soak_max_gpu_ns: u64,
    pub guard_words: [u32; 4],
    pub pre_recovery_count: u64,
    pub post_recovery_count: u64,
}

/// Results from a `D2` live end-to-end `PTX -> KIR -> O2 -> Silicon G13` + threadgroup shared
/// memory + direct IOGPU latency/bandwidth benchmark, zero Metal linked.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct D2Report {
    pub device_name: String,
    pub ptx_compile_us: u64,
    pub saxpy_code_bytes: usize,
    pub saxpy_gprs: u8,
    pub saxpy_n_active: usize,
    pub saxpy_n_threads: usize,
    pub saxpy_gpu_ns: u64,
    pub shared_rev_bytes: u32,
    pub shared_rev_gpu_ns: u64,
    pub lat_iters: u32,
    pub lat_min_gpu_ns: u64,
    pub lat_median_gpu_ns: u64,
    pub lat_max_gpu_ns: u64,
    pub lat_median_wall_us: u64,
    pub bw_elems: usize,
    pub bw_iters: u32,
    pub bw_min_gpu_ns: u64,
    pub bw_median_gpu_ns: u64,
    pub guard_words: [u32; 4],
    pub pre_recovery_count: u64,
    pub post_recovery_count: u64,
}

/// Maximum distinct compiled silicon kernels evaluated in one live IOGPU session.
pub const MAX_LIVE_BATCH_KERNELS: usize = 16;
/// Pool 1 shader PCs are 32-bit byte offsets. Pack a batch on 256-byte
/// boundaries and allocate whole 16 KiB pages, including the final slot.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ShaderHeap {
    pub offsets: Vec<u32>,
    pub bytes: u32,
}
impl ShaderHeap {
    pub fn plan(lengths: impl IntoIterator<Item = usize>) -> Result<Self, TransportError> {
        let invalid = || {
            TransportError::PreSubmitRejected(
                "invalid shader count, alignment or heap extent".into(),
            )
        };
        let mut offsets = Vec::new();
        let mut end = 0u32;
        for len in lengths {
            if len == 0 || !len.is_multiple_of(2) || offsets.len() >= MAX_LIVE_BATCH_KERNELS {
                return Err(invalid());
            }
            let start = end.checked_next_multiple_of(256).ok_or_else(invalid)?;
            offsets.push(start);
            end = start
                .checked_add(u32::try_from(len).map_err(|_| invalid())?)
                .ok_or_else(invalid)?;
        }
        if offsets.is_empty() {
            return Err(invalid());
        }
        Ok(Self {
            offsets,
            bytes: end.checked_next_multiple_of(0x4000).ok_or_else(invalid)?,
        })
    }
    pub fn check_base(&self, base: u32) -> Result<(), TransportError> {
        if self.bytes == 0
            || !base.is_multiple_of(256)
            || base.checked_add(self.bytes - 1).is_none()
        {
            return Err(TransportError::PreSubmitRejected(
                "invalid Pool 1 code range".into(),
            ));
        }
        Ok(())
    }
}

/// Complete device image for module-backed kernels. Keep the lock and
/// constants outside the user-visible range, including on timed replays.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ModuleArena {
    image: Vec<u8>,
    dynamic: std::ops::Range<usize>,
    expected_globals: Vec<u8>,
    protected_end: usize,
    indirect_params: Option<std::ops::Range<usize>>,
    scratch: Option<([u32; 2], [u32; 3], [u32; 3])>,
    fault: usize,
    params: Vec<u8>,
    offsets: Vec<usize>,
}
impl ModuleArena {
    pub fn pack(
        mut globals: Vec<u8>,
        constants: &[u8],
        data: &[u8],
        mut params: Vec<u8>,
        indirect: bool,
    ) -> Self {
        let start = globals.len().next_multiple_of(256);
        globals.resize(start, 0);
        let expected_globals = globals.clone();
        let mut image = globals;
        image.extend_from_slice(data);
        let dynamic = start..image.len();
        // SC token, sticky fault word, then the wide-atomic lock.
        let constant = (image.len() + 12).next_multiple_of(256);
        image.resize(constant, 0);
        image.extend_from_slice(constants);
        image.resize(image.len().max(constant + 4).next_multiple_of(4), 0);
        let mut offsets = Vec::new();
        let mut indirect_params = None;
        if indirect {
            let at = image.len().next_multiple_of(256);
            image.resize(at, 0);
            image.extend_from_slice(&params);
            indirect_params = Some(at..image.len());
            image.resize(image.len().next_multiple_of(4), 0);
            params = (at as u64).to_le_bytes().to_vec();
            offsets.push(0);
        }
        let base = params.len().next_multiple_of(4);
        offsets.extend([base, base + 8]);
        params.resize(base + 8, 0);
        params.extend_from_slice(&(constant as u64).to_le_bytes());
        Self {
            protected_end: image.len(),
            indirect_params,
            image,
            dynamic,
            expected_globals,
            scratch: None,
            fault: constant - 8,
            params,
            offsets,
        }
    }
    /// Append private frames after protected module bytes. The allocation
    /// and the linear thread index must both fit in 32 bits.
    pub fn with_scratch(
        mut self,
        stride: u32,
        cta_stride: u32,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<Self, String> {
        if stride == 0 && cta_stride == 0 {
            return Ok(self);
        }
        let size = block
            .into_iter()
            .try_fold(stride, u32::checked_mul)
            .and_then(|n| n.checked_add(cta_stride))
            .and_then(|n| grid.into_iter().try_fold(n, u32::checked_mul))
            .ok_or("dispatch scratch overflow")?;
        if self.scratch.is_some()
            || self.offsets.len() != 3
            || stride == 0
            || grid.contains(&0)
            || block.contains(&0)
            || !stride.is_multiple_of(4)
            || !cta_stride.is_multiple_of(4)
            || size == 0
            || size > 256 * 1024 * 1024
        {
            return Err("invalid or excessive private frame allocation".into());
        }
        let at = self.image.len().next_multiple_of(256);
        self.image.resize(at + size as usize, 0);
        self.protected_end = at;
        self.offsets.push(self.params.len());
        self.params.extend_from_slice(&(at as u64).to_le_bytes());
        self.scratch = Some(([stride, cta_stride], grid, block));
        Ok(self)
    }
    /// Original packed argument bytes, excluding alignment and device scratch.
    pub fn indirect_params(&self) -> Option<&[u8]> {
        self.indirect_params.clone().map(|range| &self.image[range])
    }

    pub fn fields(&self) -> (&[u8], &[usize]) {
        (&self.params, &self.offsets)
    }
    pub fn image(&self) -> &[u8] {
        &self.image
    }
    pub fn record_simulation(&mut self, output: &[u8]) -> Result<(), String> {
        if output.get(self.fault..self.fault + 4) != Some(&[0; 4]) {
            return Err("isolated dispatch reported a device trap".into());
        }
        if output.len() != self.image.len()
            || output[self.dynamic.end..self.protected_end]
                != self.image[self.dynamic.end..self.protected_end]
        {
            return Err("module lock, constants or parameter storage changed".into());
        }
        self.expected_globals
            .copy_from_slice(&output[..self.dynamic.start]);
        Ok(())
    }
    pub fn output<'a>(&self, bytes: &'a [u8]) -> Result<&'a [u8], TransportError> {
        if bytes.len() != self.image.len()
            || bytes[..self.dynamic.start] != self.expected_globals
            || bytes[self.dynamic.end..self.protected_end]
                != self.image[self.dynamic.end..self.protected_end]
        {
            return Err(TransportError::VerificationFailed(
                "module globals or protected storage mismatch".into(),
            ));
        }
        Ok(&bytes[self.dynamic.clone()])
    }
}

/// One compiled silicon G13 binary plus launch geometry and uniform buffer template.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiveKernelInput {
    pub module_arena: Option<ModuleArena>,
    pub id: String,
    pub binary: agx_codegen::SiliconBinary,
    /// Workgroup counts (`[gx, gy, gz]`, CUDA-style).
    pub grid: [u32; 3],
    /// Threads per workgroup (`[bx, by, bz]`).
    pub block: [u32; 3],
    /// Packed uniform buffer (`uniform_regs * 4` bytes) where buffer pointer slots hold byte
    /// offsets relative to `global_init` and `[ntid.x, ntid.y, ntid.z]` sit at
    /// `ntid_uniform_base * 4`.
    pub uniform_template: Vec<u8>,
    /// Byte offsets inside `uniform_template` containing 64-bit buffer offsets to rebase by adding
    /// the live Pool 5 `res_global.gpu_va`.
    pub rebase_offsets: Vec<usize>,
}

/// Live Apple Silicon execution & timing telemetry for one kernel in a batch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiveKernelMetrics {
    pub id: String,
    /// GPU completion record for the initial checked dispatch, before timing replays.
    pub verification_interval_ns: (u64, u64),
    pub gpu_min_ns: u64,
    pub gpu_p50_ns: u64,
    pub gpu_p90_ns: u64,
    pub gpu_p99_ns: u64,
    pub wall_med_us: u64,
    pub output_global: Vec<u8>,
    pub guards_ok: bool,
    /// Zero if the caller rejected the initial result. Timing fields are then invalid.
    pub timed_samples: u32,
}

/// Results from a multi-kernel live Apple Silicon batch session (`run_live_kir_batch`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct LiveBatchReport {
    /// One past the last nonzero byte in the initially cleared preemption area.
    pub state_nonzero_end: usize,
    /// Whether the cache line starting at the historical fault offset changed.
    pub state_fault_line_changed: bool,
    pub device_name: String,
    pub timed_iters: u32,
    pub results: Vec<LiveKernelMetrics>,
    pub pre_recovery_count: u64,
    pub post_recovery_count: u64,
}

/// Re-encodes `binary`'s 23-byte USC descriptor for a live `(uniform_gpu_va, shader_pc_offset)`
/// slot and builds the matching 44-byte silicon CDM direct-dispatch stream (converting CUDA-style
/// workgroup `grid` * `block` into Apple G13 global thread counts).
///
/// # Errors
/// Returns [`TransportError::PreSubmitRejected`] if descriptor decode/encode, grid multiplication,
/// or CDM validation fails.
pub fn prepare_live_kernel_slot(
    binary: &agx_codegen::SiliconBinary,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
    pipeline_offset: u32,
    grid: [u32; 3],
    block: [u32; 3],
) -> Result<
    (
        agx_codegen::SiliconBinary,
        [u8; crate::cdm::SILICON_CDM_PADDED_BYTES],
    ),
    TransportError,
> {
    prepare_slot(
        binary,
        uniform_gpu_va,
        shader_pc_offset,
        pipeline_offset,
        grid,
        block,
        false,
    )
}

impl LiveKernelInput {
    pub fn prepare_slot(
        &self,
        uniform_gpu_va: u64,
        shader_pc_offset: u32,
        pipeline_offset: u32,
    ) -> Result<
        (
            agx_codegen::SiliconBinary,
            [u8; crate::cdm::SILICON_CDM_PADDED_BYTES],
        ),
        TransportError,
    > {
        if let Some(arena) = &self.module_arena {
            let descriptor = agx_codegen::UscDescriptor::decode(&self.binary.usc_descriptor)
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            let dimensions = self
                .block
                .into_iter()
                .chain(self.grid)
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>();
            let tail = self.uniform_template.strip_prefix(arena.params.as_slice());
            if !matches!(tail, Some(bytes) if matches!(bytes.len(),12|24) && dimensions.starts_with(bytes))
                || self.uniform_template.len() != usize::from(descriptor.uniform_half_regs) * 2
                || arena.scratch
                    != (self.binary.scratch_stride != 0).then_some((
                        [self.binary.scratch_stride, self.binary.cta_stride],
                        self.grid,
                        self.block,
                    ))
                || self.rebase_offsets != arena.offsets
            {
                return Err(TransportError::PreSubmitRejected(
                    "module ABI or relocation mismatch".into(),
                ));
            }
            validate_uniform_offsets(
                &self.uniform_template,
                &self.rebase_offsets,
                arena.image.len(),
            )?;
        }
        prepare_slot(
            &self.binary,
            uniform_gpu_va,
            shader_pc_offset,
            pipeline_offset,
            self.grid,
            self.block,
            self.module_arena.is_some(),
        )
    }
}
fn prepare_slot(
    binary: &agx_codegen::SiliconBinary,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
    pipeline_offset: u32,
    grid: [u32; 3],
    block: [u32; 3],
    bound: bool,
) -> Result<
    (
        agx_codegen::SiliconBinary,
        [u8; crate::cdm::SILICON_CDM_PADDED_BYTES],
    ),
    TransportError,
> {
    if binary.contains_trap {
        return Err(TransportError::PreSubmitRejected(
            "device traps are offline only".into(),
        ));
    }
    if binary.requires_module_arena != bound {
        return Err(TransportError::PreSubmitRejected(
            "missing or unexpected module arena".into(),
        ));
    }
    let mut usc = agx_codegen::UscDescriptor::decode(&binary.usc_descriptor)
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
    usc.uniform_gpu_va = uniform_gpu_va;
    usc.shader_pc_offset = shader_pc_offset;
    let encoded_usc = usc
        .encode()
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

    let mut total_threads = [0u32; 3];
    for axis in 0..3 {
        total_threads[axis] = grid[axis]
            .checked_mul(block[axis])
            .ok_or_else(|| TransportError::PreSubmitRejected("grid*block overflow".to_owned()))?;
    }
    let cdm = crate::cdm::encode_silicon_single_dispatch(pipeline_offset, total_threads, block)
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

    let mut patched = binary.clone();
    patched.usc_descriptor = encoded_usc;
    Ok((patched, cdm))
}

/// Validate G13 pointer fields against the unguarded logical arena, before
/// simulation or device allocation. This checks bases, not data-dependent indices.
///
/// # Errors
/// Returns [`TransportError::PreSubmitRejected`] for overlapping fields, invalid
/// uniform slots, or a base that cannot address a complete aligned 32-bit word.
pub fn validate_uniform_offsets(
    template: &[u8],
    offsets: &[usize],
    arena_len: usize,
) -> Result<(), TransportError> {
    for (i, &off) in offsets.iter().enumerate() {
        let rel = uniform_offset(template, off)?;
        if !off.is_multiple_of(4) || offsets[..i].iter().any(|&prev| off.abs_diff(prev) < 8) {
            return Err(TransportError::PreSubmitRejected(format!(
                "misaligned or overlapping uniform field at {off}"
            )));
        }
        if !rel.is_multiple_of(4) || rel.checked_add(4).is_none_or(|end| end > arena_len as u64) {
            return Err(TransportError::PreSubmitRejected(format!(
                "uniform field {off} points to {rel:#x} outside aligned arena words ({arena_len} bytes)"
            )));
        }
    }
    Ok(())
}

fn uniform_offset(template: &[u8], off: usize) -> Result<u64, TransportError> {
    let slot = template
        .get(off..)
        .and_then(|bytes| bytes.first_chunk::<8>())
        .ok_or_else(|| {
            TransportError::PreSubmitRejected(format!("rebase offset {off} out of uniform bounds"))
        })?;
    Ok(u64::from_le_bytes(*slot))
}

#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
fn check_resource_extent(
    label: &str,
    requested: u64,
    res: &crate::wire::NewResourceReturnData,
) -> Result<(), TransportError> {
    if res.cpu_va == 0
        || res.cpu_va.checked_add(requested).is_none()
        || res.gpu_va.checked_add(requested).is_none()
        || res.gpu_mapping_size < requested
        || res.resident_size < requested
    {
        return Err(TransportError::PreSubmitRejected(format!(
            "{label} invalid mapping id={} requested={requested:#x} resident={:#x} mapped={:#x}",
            res.resource_id, res.resident_size, res.gpu_mapping_size
        )));
    }
    Ok(())
}

/// Rebases 64-bit buffer-offset fields in `template` by adding `global_gpu_va`.
///
/// # Errors
/// Returns [`TransportError::PreSubmitRejected`] if any offset is out of bounds or overflows `u64`.
pub fn rebase_uniform_buffer(
    template: &[u8],
    rebase_offsets: &[usize],
    global_gpu_va: u64,
) -> Result<Vec<u8>, TransportError> {
    let mut out = template.to_vec();
    for &off in rebase_offsets {
        let rel = uniform_offset(template, off)?;
        let slot = &mut out[off..off + 8];
        let abs = global_gpu_va.checked_add(rel).ok_or_else(|| {
            TransportError::PreSubmitRejected("uniform pointer rebase overflow".to_owned())
        })?;
        slot.copy_from_slice(&abs.to_le_bytes());
    }
    Ok(out)
}

// A long prior wait on the same resident launch leaves room to yield
// the worker. Always keep a polling margin for timer coalescing and jitter.
#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
fn completion_pause(previous: std::time::Duration) -> std::time::Duration {
    use std::time::Duration;
    previous
        .saturating_sub(Duration::from_micros(80))
        .min(Duration::from_micros(140))
}

#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
mod native;

// The only split ABI has three guarded, independently based buffers.
// Retain a full red zone on both sides of Z and validate before opening IOKit.
#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
pub(crate) fn validate_partition(
    template: &[u8],
    offsets: &[usize],
    len: usize,
    prefix: usize,
) -> Result<[u64; 3], TransportError> {
    validate_uniform_offsets(template, offsets, len)?;
    let x = uniform_offset(template, 0)?;
    let y = uniform_offset(template, 8)?;
    let z = uniform_offset(template, 16)?;
    if offsets != [0, 8, 16]
        || x != 256
        || !y.is_multiple_of(256)
        || !z.is_multiple_of(256)
        || y.saturating_sub(x) < 516
        || (prefix as u64).saturating_sub(y) < 260
        || z.checked_sub(256) != Some(prefix as u64)
        || (len as u64).saturating_sub(z) < 260
    {
        return Err(TransportError::PreSubmitRejected(
            "expected guarded X/Y inputs and Z output".into(),
        ));
    }
    Ok([y - x - 512, z - y - 512, len as u64 - z - 256])
}

#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
fn rebase_partition(
    template: &[u8],
    prefix: usize,
    inputs: u64,
    output: u64,
) -> Result<Vec<u8>, TransportError> {
    let mut bytes = rebase_uniform_buffer(template, &[0, 8], inputs)?;
    let address = uniform_offset(template, 16)?
        .checked_sub(prefix as u64)
        .and_then(|off| output.checked_add(off))
        .ok_or_else(|| TransportError::PreSubmitRejected("invalid output relocation".into()))?;
    bytes[16..24].copy_from_slice(&address.to_le_bytes());
    Ok(bytes)
}

// Keep resets and comparisons outside both timing intervals. A bad first numerical
// result rejects only that candidate. Damaged guards or nondeterminism abort the batch.
#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
fn checked_replays(
    guarded_init: &[u8],
    verified: &[u8],
    readback: &mut [u8],
    iters: u32,
    verify: impl FnOnce(&[u8]) -> bool,
    mut replay: impl FnMut(&[u8], &mut [u8]) -> Result<(u64, u64), TransportError>,
) -> Result<Vec<(u64, u64)>, TransportError> {
    let (init, guards) = guarded_init
        .split_at_checked(verified.len())
        .ok_or_else(|| {
            TransportError::VerificationFailed("verification output exceeds arena".into())
        })?;
    if guards.len() != 16 || readback.get(init.len()..) != Some(guards) {
        return Err(TransportError::VerificationFailed(
            "guard changed before timing".into(),
        ));
    }
    if !verify(verified) {
        return Ok(Vec::new());
    }
    let mut samples = Vec::with_capacity(iters as usize);
    for iteration in 1..=iters {
        let (gpu, wall) = replay(init, readback)?;
        let (output, tail) = readback.split_at(init.len());
        if output != verified || tail != guards {
            return Err(TransportError::VerificationFailed(format!(
                "output or guard changed on timed replay {iteration}"
            )));
        }
        samples.push((gpu, wall));
    }
    Ok(samples)
}

/// Errors from host verification or live IOKit transport calls.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TransportError {
    MissingGoEnv,
    MissingHostAllow {
        got: String,
    },
    WrongHostModel {
        expected: String,
        got: String,
    },
    Gate(GateError),
    CommandFailed(&'static str),
    IoKitFailed {
        op: &'static str,
        kern_return: i32,
    },
    PreSubmitRejected(String),
    TrapStatusFailed(u32),
    VerificationFailed(String),
    CompletionUncertain(String),
    OutputMismatch {
        expected: u32,
        got: u32,
        guards: [u32; 3],
    },
    VectorMismatch {
        phase: &'static str,
        index: usize,
        expected_bits: u32,
        got_bits: u32,
    },
    RecoveryCountChanged {
        before: u64,
        after: u64,
    },
    DisarmedBuild,
}

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingGoEnv => {
                write!(f, "{ENV_LIVE_GO}=1 is required for live IOKit probes")
            }
            Self::MissingHostAllow { got } => write!(
                f,
                "{ENV_HOST_ALLOW}={got} is required to explicitly confirm this test Mac"
            ),
            Self::WrongHostModel { expected, got } => {
                write!(
                    f,
                    "refusing host `{got}` ({ENV_HOST_ALLOW} is set to `{expected}`)"
                )
            }
            Self::Gate(e) => write!(f, "gate rejected host: {e}"),
            Self::CommandFailed(cmd) => write!(f, "failed to query host via `{cmd}`"),
            Self::IoKitFailed { op, kern_return } => {
                write!(f, "IOKit `{op}` failed with kern_return {kern_return:#x}")
            }
            Self::PreSubmitRejected(msg) => write!(f, "pre-submit verifier rejected job: {msg}"),
            Self::VerificationFailed(msg) => write!(f, "live verification failed: {msg}"),
            Self::TrapStatusFailed(status) => {
                write!(f, "trap 0 returned non-zero out_status {status:#x}")
            }
            Self::CompletionUncertain(msg) => {
                write!(
                    f,
                    "completion uncertain ({msg}); skipped deletes/close for kernel clientDied"
                )
            }
            Self::OutputMismatch {
                expected,
                got,
                guards,
            } => write!(
                f,
                "GPU output mismatch: expected {expected:#010x}, got {got:#010x} (guards={guards:#010x?})"
            ),
            Self::VectorMismatch {
                phase,
                index,
                expected_bits,
                got_bits,
            } => write!(
                f,
                "GPU vector mismatch in {phase} at index {index}: expected {expected_bits:#010x} ({}), got {got_bits:#010x} ({})",
                f32::from_bits(*expected_bits),
                f32::from_bits(*got_bits)
            ),
            Self::RecoveryCountChanged { before, after } => {
                write!(
                    f,
                    "GPU recoveryCount changed ({before} -> {after}); aborting"
                )
            }
            Self::DisarmedBuild => write!(
                f,
                "binary built without live-iogpu feature (Stage::S0 offline only)"
            ),
        }
    }
}

impl std::error::Error for TransportError {}

fn run_stdout(program: &str, args: &[&str], label: &'static str) -> Result<String, TransportError> {
    let out = Command::new(program)
        .args(args)
        .output()
        .map_err(|_| TransportError::CommandFailed(label))?;
    if !out.status.success() {
        return Err(TransportError::CommandFailed(label));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

fn parse_ioreg_u64(text: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"=");
    let pos = text.find(&needle)?;
    let rest = &text[pos + needle.len()..];
    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
    digits.parse::<u64>().ok()
}

/// Reads current `recoveryCount` and `lastRecoveryTime` from `ioreg` (100% read-only).
///
/// # Errors
/// Returns [`TransportError::CommandFailed`] if `ioreg` fails or does not report AGX stats.
pub fn read_gpu_health() -> Result<(u64, u64), TransportError> {
    let out = run_stdout("ioreg", &["-r", "-c", "AGXAccelerator", "-d", "1"], "ioreg")?;
    let rc = parse_ioreg_u64(&out, "recoveryCount")
        .ok_or(TransportError::CommandFailed("ioreg recoveryCount"))?;
    let lrt = parse_ioreg_u64(&out, "lastRecoveryTime").unwrap_or(0);
    Ok((rc, lrt))
}

fn extract_kext_uuid(kmutil_out: &str, bundle_id: &str) -> Option<String> {
    for line in kmutil_out.lines() {
        if line.contains(bundle_id) {
            for token in line.split_whitespace() {
                if token.len() == 36 && token.chars().filter(|&c| c == '-').count() == 4 {
                    return Some(token.to_owned());
                }
            }
        }
    }
    None
}

/// Verifies that `FABIMACPTX_LIVE_GO=1`, `FABIMACPTX_HOST_ALLOW=<hw.model>`, and the host's
/// macOS build + `IOGPUFamily` / `AGXG13X` kext UUIDs match [`crate::gate::ALLOWLIST`].
///
/// # Errors
/// Returns [`TransportError`] if any opt-in env var, host confirmation, or kext UUID check fails.
pub fn verify_live_host() -> Result<HostSnapshot, TransportError> {
    verify_host(Stage::S1)
}

pub(crate) fn check_live_env(hw_model: &str) -> Result<(), TransportError> {
    if std::env::var_os(ENV_LIVE_GO).as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Err(TransportError::MissingGoEnv);
    }
    let allowed = std::env::var(ENV_HOST_ALLOW).map_err(|_| TransportError::MissingHostAllow {
        got: hw_model.to_owned(),
    })?;
    if allowed != hw_model {
        return Err(TransportError::WrongHostModel {
            expected: allowed,
            got: hw_model.to_owned(),
        });
    }
    Ok(())
}

fn verify_host(stage: Stage) -> Result<HostSnapshot, TransportError> {
    if std::env::var_os(ENV_LIVE_GO).as_deref() != Some(std::ffi::OsStr::new("1")) {
        return Err(TransportError::MissingGoEnv);
    }
    let hw_model = run_stdout("sysctl", &["-n", "hw.model"], "sysctl hw.model")?;
    check_live_env(&hw_model)?;
    let macos_build = run_stdout("sw_vers", &["-buildVersion"], "sw_vers")?;
    let km = run_stdout("kmutil", &["showloaded"], "kmutil showloaded")?;
    let iogpu_uuid = extract_kext_uuid(&km, "com.apple.iokit.IOGPUFamily")
        .ok_or(TransportError::CommandFailed("kmutil IOGPUFamily UUID"))?;
    let agx_uuid = extract_kext_uuid(&km, "com.apple.AGXG13X")
        .ok_or(TransportError::CommandFailed("kmutil AGXG13X UUID"))?;

    let profile = check_build_allowlist(&macos_build, &iogpu_uuid, &agx_uuid, "G13")
        .map_err(TransportError::Gate)?;
    if stage == Stage::S3 {
        profile
            .check_compute_model(&hw_model)
            .map_err(TransportError::Gate)?;
    }
    let (recovery_count, last_recovery_time) = read_gpu_health()?;

    Ok(HostSnapshot {
        hw_model,
        macos_build,
        iogpu_uuid,
        agx_uuid,
        recovery_count,
        last_recovery_time,
    })
}

#[cfg(all(
    target_os = "macos",
    any(feature = "live-iogpu-s1", feature = "live-iogpu-s2")
))]
mod iokit {
    use std::ffi::{CString, c_char, c_void};

    use super::{
        AGX_USER_CLIENT_TYPE, S1Report, Stage, TransportError, read_gpu_health, verify_host,
    };

    #[cfg(feature = "live-iogpu-s3")]
    use crate::wire::{G13_STATE_BYTES, G13StateLayout};

    type MachPort = u32;
    type IoObject = u32;
    type IoService = u32;
    type IoConnect = u32;
    type KernReturn = i32;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        static mach_task_self_: MachPort;
        fn IOServiceMatching(name: *const c_char) -> *mut c_void;
        fn IOServiceGetMatchingService(main_port: MachPort, matching: *mut c_void) -> IoService;
        fn IOServiceOpen(
            service: IoService,
            owning_task: MachPort,
            user_client_type: u32,
            connect: *mut IoConnect,
        ) -> KernReturn;
        fn IOServiceClose(connect: IoConnect) -> KernReturn;
        fn IOObjectRelease(object: IoObject) -> KernReturn;
        fn IOConnectCallMethod(
            connection: IoConnect,
            selector: u32,
            input: *const u64,
            input_cnt: u32,
            input_struct: *const c_void,
            input_struct_cnt: usize,
            output: *mut u64,
            output_cnt: *mut u32,
            output_struct: *mut c_void,
            output_struct_cnt: *mut usize,
        ) -> KernReturn;
        #[cfg(feature = "live-iogpu-s3")]
        fn IOConnectTrap4(
            connection: IoConnect,
            index: u32,
            p1: usize,
            p2: usize,
            p3: usize,
            p4: usize,
        ) -> KernReturn;
    }

    pub(super) struct UserClient {
        conn: IoConnect,
        #[cfg(feature = "session-registry")]
        service: IoService,
    }

    impl UserClient {
        fn match_agx() -> Result<IoService, TransportError> {
            let Ok(name) = CString::new("AGXAcceleratorG13X") else {
                return Err(TransportError::CommandFailed("CString"));
            };
            // SAFETY: `name` is a valid NUL-terminated C string; `IOServiceMatching` returns an
            // owned CFDictionary consumed by `IOServiceGetMatchingService`.
            let matching = unsafe { IOServiceMatching(name.as_ptr()) };
            if matching.is_null() {
                return Err(TransportError::IoKitFailed {
                    op: "IOServiceMatching",
                    kern_return: -1,
                });
            }
            // SAFETY: `matching` is non-null and transferred to `IOServiceGetMatchingService`.
            let service = unsafe { IOServiceGetMatchingService(0, matching) };
            if service == 0 {
                return Err(TransportError::IoKitFailed {
                    op: "IOServiceGetMatchingService",
                    kern_return: -1,
                });
            }
            Ok(service)
        }

        pub(super) fn open_agx() -> Result<Self, TransportError> {
            let service = Self::match_agx()?;
            let mut conn: IoConnect = 0;
            // SAFETY: Reading `mach_task_self_` returns the current process Mach task port.
            let task = unsafe { mach_task_self_ };
            // SAFETY: `service` is a valid Mach port and `&mut conn` is a writable output pointer.
            let kr = unsafe { IOServiceOpen(service, task, AGX_USER_CLIENT_TYPE, &mut conn) };
            if kr != 0 || !cfg!(feature = "session-registry") {
                // SAFETY: Release the matched service unless retained by the client below.
                let _ = unsafe { IOObjectRelease(service) };
            }
            if kr != 0 {
                return Err(TransportError::IoKitFailed {
                    op: "IOServiceOpen(0x100005)",
                    kern_return: kr,
                });
            }
            Ok(Self {
                conn,
                #[cfg(feature = "session-registry")]
                service,
            })
        }

        pub(super) fn call_method(
            &self,
            selector: u32,
            op: &'static str,
            scalar_in: &[u64],
            struct_in: &[u8],
            struct_out: &mut [u8],
        ) -> Result<usize, TransportError> {
            let mut out_len = struct_out.len();
            let in_ptr = if scalar_in.is_empty() {
                std::ptr::null()
            } else {
                scalar_in.as_ptr()
            };
            let st_in_ptr = if struct_in.is_empty() {
                std::ptr::null()
            } else {
                struct_in.as_ptr().cast::<c_void>()
            };
            let (st_out_ptr, st_out_len_ptr) = if struct_out.is_empty() {
                (std::ptr::null_mut(), std::ptr::null_mut())
            } else {
                (
                    struct_out.as_mut_ptr().cast::<c_void>(),
                    &mut out_len as *mut usize,
                )
            };
            // SAFETY: `self.conn` is an open `AGXDeviceUserClient` connection and every buffer
            // pointer matches its exact passed byte/element length.
            let kr = unsafe {
                IOConnectCallMethod(
                    self.conn,
                    selector,
                    in_ptr,
                    scalar_in.len() as u32,
                    st_in_ptr,
                    struct_in.len(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    st_out_ptr,
                    st_out_len_ptr,
                )
            };
            if kr != 0 {
                return Err(TransportError::IoKitFailed {
                    op,
                    kern_return: kr,
                });
            }
            Ok(out_len)
        }
    }

    impl Drop for UserClient {
        fn drop(&mut self) {
            if self.conn != 0 {
                // SAFETY: `self.conn` was opened by `IOServiceOpen` and is closed exactly once.
                let _ = unsafe { IOServiceClose(self.conn) };
                self.conn = 0;
            }
            #[cfg(feature = "session-registry")]
            // SAFETY: The client owns the matched service reference until close.
            unsafe {
                IOObjectRelease(self.service)
            };
        }
    }

    pub(super) fn run_s1_inner(stage: Stage) -> Result<S1Report, TransportError> {
        let pre = verify_host(stage)?;
        probe_client(pre.hw_model, pre.recovery_count, || {
            read_gpu_health().map(|h| h.0)
        })
    }

    #[cfg(feature = "session-registry")]
    fn session_probe(health: &crate::registry::Health) -> Result<S1Report, TransportError> {
        let model = crate::registry::checked_model()?;
        let service = UserClient::match_agx()?;
        let result = health
            .read(service)
            .and_then(|before| probe_client(model, before, || health.read(service)));
        // SAFETY: Release the matched port once, including failed probes.
        unsafe { IOObjectRelease(service) };
        result
    }

    fn probe_client(
        hw_model: String,
        before: u64,
        read_after: impl FnOnce() -> Result<u64, TransportError>,
    ) -> Result<S1Report, TransportError> {
        let (config_bytes, device_name, device_info_bytes) = {
            let client = UserClient::open_agx()?;
            let mut cfg = [0u8; 64];
            let _ = client.call_method(0, "sel 0 s_get_config", &[], &[], &mut cfg)?;
            let mut name_buf = [0u8; 64];
            let _ = client.call_method(1, "sel 1 s_get_name", &[], &[], &mut name_buf)?;
            let nul = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            let name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();
            let mut info = [0u8; 32];
            let _ = client.call_method(5, "sel 5 s_get_device_info", &[], &[], &mut info)?;
            (cfg, name, info)
        };
        let post_rc = read_after()?;
        if post_rc != before {
            return Err(TransportError::RecoveryCountChanged {
                before,
                after: post_rc,
            });
        }
        Ok(S1Report {
            hw_model,
            config_bytes,
            device_name,
            device_info_bytes,
            pre_recovery_count: before,
            post_recovery_count: post_rc,
        })
    }

    #[cfg(feature = "live-iogpu-s2")]
    pub(super) fn run_s2_inner() -> Result<super::S2Report, TransportError> {
        use crate::wire::{
            DeviceShmemData, GidGroupOut, NewCommandQueueArgs, NewCommandQueueOut,
            NotificationQueueData, SEL_CREATE_NOTIFICATION_QUEUE, SEL_CREATE_SHMEM,
            SEL_DELETE_COMMAND_QUEUE, SEL_DESTROY_NOTIFICATION_QUEUE, SEL_DESTROY_SHMEM,
            SEL_GET_NEXT_GID_GROUP, SEL_NEW_COMMAND_QUEUE, SEL_SET_NOTIFICATION_QUEUE,
        };

        let s1 = run_s1_inner(Stage::S2)?;
        let (
            gid_start,
            gid_end,
            queue_id,
            queue_gid,
            nq_id,
            ring_cpu_va,
            shmem_id,
            shmem_length,
            shmem_cpu_va,
        ) = {
            let client = UserClient::open_agx()?;

            // 1. sel 6: s_get_next_gid_group (16 B out)
            let mut gid_raw = [0u8; core::mem::size_of::<GidGroupOut>()];
            let _ = client.call_method(
                SEL_GET_NEXT_GID_GROUP,
                "sel 6 s_get_next_gid_group",
                &[],
                &[],
                &mut gid_raw,
            )?;
            let gid_start = u64::from_le_bytes([
                gid_raw[0], gid_raw[1], gid_raw[2], gid_raw[3], gid_raw[4], gid_raw[5], gid_raw[6],
                gid_raw[7],
            ]);
            let gid_end = u64::from_le_bytes([
                gid_raw[8],
                gid_raw[9],
                gid_raw[10],
                gid_raw[11],
                gid_raw[12],
                gid_raw[13],
                gid_raw[14],
                gid_raw[15],
            ]);

            // 2. sel 16: s_create_notificationqueue (num_entries=64, entry_size=0x28 -> 16 B)
            let mut nq_raw = [0u8; core::mem::size_of::<NotificationQueueData>()];
            let _ = client.call_method(
                SEL_CREATE_NOTIFICATION_QUEUE,
                "sel 16 s_create_notificationqueue",
                &[64, 0x28],
                &[],
                &mut nq_raw,
            )?;
            let ring_cpu_va = u64::from_le_bytes([
                nq_raw[0], nq_raw[1], nq_raw[2], nq_raw[3], nq_raw[4], nq_raw[5], nq_raw[6],
                nq_raw[7],
            ]);
            let nq_id = u32::from_le_bytes([nq_raw[8], nq_raw[9], nq_raw[10], nq_raw[11]]);

            // 3. sel 7: s_new_command_queue (1040 B in, 16 B out)
            let q_args = NewCommandQueueArgs::new("fabiMacPTX-s2-probe", 2);
            let mut q_in = [0u8; core::mem::size_of::<NewCommandQueueArgs>()];
            q_in[..1024].copy_from_slice(&q_args.name);
            q_in[0x400..0x404].copy_from_slice(&q_args.priority_or_qos.to_le_bytes());
            let mut q_out = [0u8; core::mem::size_of::<NewCommandQueueOut>()];
            let q_res = client.call_method(
                SEL_NEW_COMMAND_QUEUE,
                "sel 7 s_new_command_queue",
                &[],
                &q_in,
                &mut q_out,
            );
            if let Err(e) = q_res {
                let _ = client.call_method(
                    SEL_DESTROY_NOTIFICATION_QUEUE,
                    "sel 17 cleanup",
                    &[u64::from(nq_id)],
                    &[],
                    &mut [],
                );
                return Err(e);
            }
            let queue_id = u32::from_le_bytes([q_out[0], q_out[1], q_out[2], q_out[3]]);
            let queue_gid = u64::from_le_bytes([
                q_out[8], q_out[9], q_out[10], q_out[11], q_out[12], q_out[13], q_out[14],
                q_out[15],
            ]);

            // 4. sel 28: s_set_notification_queue (queue_id, nq_id)
            let set_res = client.call_method(
                SEL_SET_NOTIFICATION_QUEUE,
                "sel 28 s_set_notification_queue",
                &[u64::from(queue_id), u64::from(nq_id)],
                &[],
                &mut [],
            );

            // 5. sel 14: s_create_shmem (size=0x4000, type=0 -> 16 B DeviceShmemData)
            let mut shmem_out = [0u8; core::mem::size_of::<DeviceShmemData>()];
            let shmem_res = if set_res.is_ok() {
                client.call_method(
                    SEL_CREATE_SHMEM,
                    "sel 14 s_create_shmem",
                    &[0x4000, 0],
                    &[],
                    &mut shmem_out,
                )
            } else {
                Ok(0)
            };
            let shmem_cpu_va = u64::from_le_bytes([
                shmem_out[0],
                shmem_out[1],
                shmem_out[2],
                shmem_out[3],
                shmem_out[4],
                shmem_out[5],
                shmem_out[6],
                shmem_out[7],
            ]);
            let shmem_length =
                u32::from_le_bytes([shmem_out[8], shmem_out[9], shmem_out[10], shmem_out[11]]);
            let shmem_id =
                u32::from_le_bytes([shmem_out[12], shmem_out[13], shmem_out[14], shmem_out[15]]);

            // Always tear down in kernel close order: queue -> NQ -> shmem -> close.
            let del_queue_res = client.call_method(
                SEL_DELETE_COMMAND_QUEUE,
                "sel 8 s_delete_command_queue",
                &[u64::from(queue_id)],
                &[],
                &mut [],
            );
            let del_nq_res = client.call_method(
                SEL_DESTROY_NOTIFICATION_QUEUE,
                "sel 17 s_destroy_notificationqueue",
                &[u64::from(nq_id)],
                &[],
                &mut [],
            );
            let destroy_shmem_res = if shmem_res.is_ok() && shmem_id != 0 {
                client.call_method(
                    SEL_DESTROY_SHMEM,
                    "sel 15 s_destroy_shmem",
                    &[u64::from(shmem_id)],
                    &[],
                    &mut [],
                )
            } else {
                Ok(0)
            };

            set_res?;
            let _ = shmem_res?;
            let _ = del_queue_res?;
            let _ = del_nq_res?;
            let _ = destroy_shmem_res?;
            (
                gid_start,
                gid_end,
                queue_id,
                queue_gid,
                nq_id,
                ring_cpu_va,
                shmem_id,
                shmem_length,
                shmem_cpu_va,
            )
        };

        let (post_rc, _) = read_gpu_health()?;
        if post_rc != s1.pre_recovery_count {
            return Err(TransportError::RecoveryCountChanged {
                before: s1.pre_recovery_count,
                after: post_rc,
            });
        }
        Ok(super::S2Report {
            s1,
            gid_start,
            gid_end,
            queue_id,
            queue_gid,
            nq_id,
            ring_cpu_va,
            shmem_id,
            shmem_length,
            shmem_cpu_va,
            post_recovery_count: post_rc,
        })
    }

    #[cfg(feature = "live-iogpu-s2b")]
    pub(super) fn run_s2b_inner(
        hd_state_bytes: Option<u64>,
    ) -> Result<(super::S2bReport, Vec<super::ResourceAllocReport>), TransportError> {
        use crate::wire::{
            DeviceShmemData, GidGroupOut, NewCommandQueueArgs, NewCommandQueueOut, NewResourceArgs,
            NewResourceReturnData, NotificationQueueData, SEL_CREATE_NOTIFICATION_QUEUE,
            SEL_CREATE_SHMEM, SEL_DELETE_COMMAND_QUEUE, SEL_DELETE_RESOURCE,
            SEL_DESTROY_NOTIFICATION_QUEUE, SEL_DESTROY_SHMEM, SEL_GET_NEXT_GID_GROUP,
            SEL_NEW_COMMAND_QUEUE, SEL_NEW_RESOURCE, SEL_SET_NOTIFICATION_QUEUE,
        };

        const PROBE_RES_BYTES: u64 = 0x4000;
        let hd = hd_state_bytes.is_some();

        let s1 = run_s1_inner(Stage::S2)?;
        let mut controls = Vec::new();
        let (
            gid_start,
            gid_end,
            queue_id,
            queue_gid,
            nq_id,
            ring_cpu_va,
            shmem_id,
            shmem_length,
            shmem_cpu_va,
            data_buffer,
            usc_code_heap,
            pipeline_heap,
        ) = {
            let client = UserClient::open_agx()?;

            let mut gid_raw = [0u8; core::mem::size_of::<GidGroupOut>()];
            let _ = client.call_method(
                SEL_GET_NEXT_GID_GROUP,
                "sel 6 s_get_next_gid_group",
                &[],
                &[],
                &mut gid_raw,
            )?;
            let gid_start = u64::from_le_bytes([
                gid_raw[0], gid_raw[1], gid_raw[2], gid_raw[3], gid_raw[4], gid_raw[5], gid_raw[6],
                gid_raw[7],
            ]);
            let gid_end = u64::from_le_bytes([
                gid_raw[8],
                gid_raw[9],
                gid_raw[10],
                gid_raw[11],
                gid_raw[12],
                gid_raw[13],
                gid_raw[14],
                gid_raw[15],
            ]);

            let mut nq_raw = [0u8; core::mem::size_of::<NotificationQueueData>()];
            let _ = client.call_method(
                SEL_CREATE_NOTIFICATION_QUEUE,
                "sel 16 s_create_notificationqueue",
                &[64, 0x28],
                &[],
                &mut nq_raw,
            )?;
            let ring_cpu_va = u64::from_le_bytes([
                nq_raw[0], nq_raw[1], nq_raw[2], nq_raw[3], nq_raw[4], nq_raw[5], nq_raw[6],
                nq_raw[7],
            ]);
            let nq_id = u32::from_le_bytes([nq_raw[8], nq_raw[9], nq_raw[10], nq_raw[11]]);

            let q_args = NewCommandQueueArgs::new(
                if hd {
                    "fabiMacPTX-live-kir"
                } else {
                    "fabiMacPTX-s2b-probe"
                },
                2,
            );
            let mut q_in = [0u8; core::mem::size_of::<NewCommandQueueArgs>()];
            q_in[..1024].copy_from_slice(&q_args.name);
            q_in[0x400..0x404].copy_from_slice(&q_args.priority_or_qos.to_le_bytes());
            let mut q_out = [0u8; core::mem::size_of::<NewCommandQueueOut>()];
            let q_res = client.call_method(
                SEL_NEW_COMMAND_QUEUE,
                "sel 7 s_new_command_queue",
                &[],
                &q_in,
                &mut q_out,
            );
            if let Err(e) = q_res {
                let _ = client.call_method(
                    SEL_DESTROY_NOTIFICATION_QUEUE,
                    "sel 17 cleanup",
                    &[u64::from(nq_id)],
                    &[],
                    &mut [],
                );
                return Err(e);
            }
            let queue_id = u32::from_le_bytes([q_out[0], q_out[1], q_out[2], q_out[3]]);
            let queue_gid = u64::from_le_bytes([
                q_out[8], q_out[9], q_out[10], q_out[11], q_out[12], q_out[13], q_out[14],
                q_out[15],
            ]);

            let set_res = client.call_method(
                SEL_SET_NOTIFICATION_QUEUE,
                "sel 28 s_set_notification_queue",
                &[u64::from(queue_id), u64::from(nq_id)],
                &[],
                &mut [],
            );

            let mut shmem_out = [0u8; core::mem::size_of::<DeviceShmemData>()];
            let shmem_res = if set_res.is_ok() {
                client.call_method(
                    SEL_CREATE_SHMEM,
                    "sel 14 s_create_shmem",
                    &[0x4000, 0],
                    &[],
                    &mut shmem_out,
                )
            } else {
                Ok(0)
            };
            let shmem_cpu_va = u64::from_le_bytes([
                shmem_out[0],
                shmem_out[1],
                shmem_out[2],
                shmem_out[3],
                shmem_out[4],
                shmem_out[5],
                shmem_out[6],
                shmem_out[7],
            ]);
            let shmem_length =
                u32::from_le_bytes([shmem_out[8], shmem_out[9], shmem_out[10], shmem_out[11]]);
            let shmem_id =
                u32::from_le_bytes([shmem_out[12], shmem_out[13], shmem_out[14], shmem_out[15]]);

            let alloc_res = |label: &'static str,
                             op: &'static str,
                             args: NewResourceArgs|
             -> Result<super::ResourceAllocReport, TransportError> {
                let in_bytes = args.to_bytes();
                let mut out_bytes = [0u8; core::mem::size_of::<NewResourceReturnData>()];
                let _ = client.call_method(SEL_NEW_RESOURCE, op, &[], &in_bytes, &mut out_bytes)?;
                let ret = NewResourceReturnData::from_bytes(&out_bytes);
                Ok(super::ResourceAllocReport {
                    label,
                    resource_id: ret.resource_id,
                    gpu_va: ret.gpu_va,
                    cpu_va: ret.cpu_va,
                    resident_size: ret.resident_size,
                    gpu_mapping_size: ret.gpu_mapping_size,
                    resource_gid: ret.resource_gid,
                })
            };

            // Match the incident's four segment slots and command mapping without
            // ever encoding a command, touching the mappings or submitting work.
            let mut extra_shmem = Vec::new();
            let mut resources = Vec::new();
            let allocated = (|| -> Result<(), TransportError> {
                if set_res.is_err() || shmem_res.is_err() {
                    return Ok(());
                }
                if hd {
                    for ty in [0, 0, 0, 1] {
                        let mut raw = [0; core::mem::size_of::<DeviceShmemData>()];
                        client.call_method(
                            SEL_CREATE_SHMEM,
                            "sel 14 HD shmem",
                            &[PROBE_RES_BYTES, ty],
                            &[],
                            &mut raw,
                        )?;
                        extra_shmem.push(u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]));
                    }
                }
                let data_bytes = if hd {
                    // Four 1080p FP32 planes, followed by four guard words.
                    (1920_u64 * 1080 * 4 * 4 + 16).next_multiple_of(PROBE_RES_BYTES)
                } else {
                    PROBE_RES_BYTES
                };
                resources.push(alloc_res(
                    "data_buffer",
                    "sel 9 s_new_resource(data)",
                    NewResourceArgs::data_buffer(data_bytes),
                )?);
                if let Some(state_bytes) = hd_state_bytes {
                    for (label, bytes) in [
                        ("uniform", PROBE_RES_BYTES),
                        ("cdm", PROBE_RES_BYTES),
                        ("aux", state_bytes),
                    ] {
                        resources.push(alloc_res(
                            label,
                            "sel 9 HD control",
                            NewResourceArgs::data_buffer(bytes),
                        )?);
                    }
                }
                resources.push(alloc_res(
                    "usc_code_heap",
                    "sel 9 s_new_resource(usc_code)",
                    NewResourceArgs::usc_code_heap(PROBE_RES_BYTES),
                )?);
                resources.push(alloc_res(
                    "pipeline_heap",
                    "sel 9 s_new_resource(pipeline)",
                    NewResourceArgs::pipeline_heap(PROBE_RES_BYTES),
                )?);
                Ok(())
            })();

            // Strict kernel close order: queue -> NQ -> shmem -> resources (first-allocated last).
            let del_queue_res = client.call_method(
                SEL_DELETE_COMMAND_QUEUE,
                "sel 8 s_delete_command_queue",
                &[u64::from(queue_id)],
                &[],
                &mut [],
            );
            let del_nq_res = client.call_method(
                SEL_DESTROY_NOTIFICATION_QUEUE,
                "sel 17 s_destroy_notificationqueue",
                &[u64::from(nq_id)],
                &[],
                &mut [],
            );
            let mut del_res_err = None;
            let mut release = |selector, op, id| {
                if id != 0
                    && let Err(e) = client.call_method(selector, op, &[u64::from(id)], &[], &mut [])
                {
                    del_res_err.get_or_insert(e);
                }
            };
            for id in extra_shmem.into_iter().rev() {
                release(SEL_DESTROY_SHMEM, "sel 15 HD shmem", id);
            }
            if shmem_res.is_ok() {
                release(SEL_DESTROY_SHMEM, "sel 15 s_destroy_shmem", shmem_id);
            }
            for rep in resources.iter().rev() {
                release(
                    SEL_DELETE_RESOURCE,
                    "sel 10 s_delete_resource",
                    rep.resource_id,
                );
            }
            set_res?;
            shmem_res?;
            allocated?;
            let missing = || TransportError::CommandFailed("missing S2b resource");
            let pipeline_heap = resources.pop().ok_or_else(missing)?;
            let usc_code_heap = resources.pop().ok_or_else(missing)?;
            let mut remaining = resources.into_iter();
            let data_buffer = remaining.next().ok_or_else(missing)?;
            controls.extend(remaining);
            let _ = del_queue_res?;
            let _ = del_nq_res?;
            if let Some(e) = del_res_err {
                return Err(e);
            }

            (
                gid_start,
                gid_end,
                queue_id,
                queue_gid,
                nq_id,
                ring_cpu_va,
                shmem_id,
                shmem_length,
                shmem_cpu_va,
                data_buffer,
                usc_code_heap,
                pipeline_heap,
            )
        };

        let (post_rc, _) = read_gpu_health()?;
        if post_rc != s1.pre_recovery_count {
            return Err(TransportError::RecoveryCountChanged {
                before: s1.pre_recovery_count,
                after: post_rc,
            });
        }
        let s2 = super::S2Report {
            s1,
            gid_start,
            gid_end,
            queue_id,
            queue_gid,
            nq_id,
            ring_cpu_va,
            shmem_id,
            shmem_length,
            shmem_cpu_va,
            post_recovery_count: post_rc,
        };
        Ok((
            super::S2bReport {
                s2,
                data_buffer,
                usc_code_heap,
                pipeline_heap,
                post_recovery_count: post_rc,
            },
            controls,
        ))
    }

    #[cfg(feature = "live-iogpu-s3")]
    fn compute_command(
        host: &S1Report,
        cdm: u64,
        state: u64,
    ) -> Result<crate::wire::ComputeHardwareKernelCommand, TransportError> {
        let layout = G13StateLayout::for_model(&host.hw_model)
            .ok_or_else(|| TransportError::PreSubmitRejected("unknown G13 state layout".into()))?;
        crate::wire::ComputeHardwareKernelCommand {
            cdm_stream_start_va: cdm,
            cdm_stream_end_va: cdm
                .checked_add(crate::SILICON_CDM_ACTIVE_BYTES as u64)
                .ok_or_else(|| TransportError::PreSubmitRejected("CDM overflow".into()))?,
            ..Default::default()
        }
        .with_state(layout, state)
        .ok_or_else(|| TransportError::PreSubmitRejected("state overflow".into()))
    }

    #[cfg(feature = "live-iogpu-s3")]
    /// Copies `src` into the prefix of a pre-zeroed mapped buffer without re-zeroing the tail.
    ///
    /// # Safety
    /// `cpu_va` must be a valid writable kernel mapping of at least `capacity` bytes owned by the
    /// current live `UserClient`.
    unsafe fn write_mapped_prefix(
        cpu_va: u64,
        capacity: usize,
        src: &[u8],
    ) -> Result<(), TransportError> {
        if cpu_va == 0 || src.len() > capacity {
            return Err(TransportError::CommandFailed("mapped write bounds"));
        }
        if !src.is_empty() {
            let dst = std::ptr::with_exposed_provenance_mut::<u8>(cpu_va as usize);
            // SAFETY: `src.len() <= capacity`, `[dst, dst + capacity)` is writable and disjoint
            // from `src`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            }
        }
        Ok(())
    }

    #[cfg(feature = "live-iogpu-s3")]
    /// Copies `src` and zeroes only the remaining mapped bytes.
    ///
    /// # Safety
    /// `cpu_va` must be a valid writable kernel mapping of at least `capacity` bytes owned by the
    /// current live `UserClient`.
    unsafe fn zero_and_write_mapped(
        cpu_va: u64,
        capacity: usize,
        src: &[u8],
    ) -> Result<(), TransportError> {
        if cpu_va == 0 || src.len() > capacity {
            return Err(TransportError::CommandFailed("mapped write bounds"));
        }
        let dst = std::ptr::with_exposed_provenance_mut::<u8>(cpu_va as usize);
        // SAFETY: The suffix is inside the checked writable mapping. The
        // prefix is overwritten below before the GPU can observe either.
        unsafe { std::ptr::write_bytes(dst.wrapping_add(src.len()), 0, capacity - src.len()) };
        if !src.is_empty() {
            // SAFETY: `src.len() <= capacity`, `[dst, dst + capacity)` is writable and disjoint
            // from `src`.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            }
        }
        Ok(())
    }

    #[cfg(feature = "live-iogpu-s3")]
    /// Reads 4 little-endian `u32` words from kernel-mapped `cpu_va`.
    ///
    /// # Safety
    /// `cpu_va` must be a valid readable kernel mapping of at least 16 bytes.
    unsafe fn read_mapped_4u32(cpu_va: u64) -> Result<[u32; 4], TransportError> {
        if cpu_va == 0 {
            return Err(TransportError::CommandFailed("mapped read null"));
        }
        let mut raw = [0u8; 16];
        let src = std::ptr::with_exposed_provenance::<u8>(cpu_va as usize);
        // SAFETY: Caller guarantees `[src, src + 16)` is a valid readable mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(src, raw.as_mut_ptr(), 16);
        }
        Ok([
            u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        ])
    }

    #[cfg(feature = "live-iogpu-s3")]
    /// Polls a mapped `IODataQueueMemory` ring (`sel 16`, 64 entries of `0x28` B) until
    /// `completed_token` arrives or `timeout` expires.
    ///
    /// # Safety
    /// `ring_cpu_va` must be the live `IOSharedDataQueue` mapping returned by `sel 16`.
    unsafe fn poll_notification_ring(
        ring_cpu_va: u64,
        scheduled_token: u64,
        completed_token: u64,
        timeout: std::time::Duration,
        mut pause: std::time::Duration,
    ) -> Result<(bool, crate::wire::NotificationRingEntry), TransportError> {
        use std::sync::atomic::{AtomicU32, Ordering};
        use std::time::Instant;

        use crate::wire::NotificationRingEntry;

        const EXPECTED_ENTRY_BYTES: u32 = 0x28;
        const MIN_RING_BYTES: u32 = 0x2c;
        const MAX_RING_BYTES: u32 = 0x4000;

        if ring_cpu_va == 0 || !(ring_cpu_va as usize).is_multiple_of(4) {
            return Err(TransportError::CompletionUncertain(
                "invalid ring_cpu_va".to_owned(),
            ));
        }

        let base = std::ptr::with_exposed_provenance_mut::<u8>(ring_cpu_va as usize);
        let qsize_ptr = base.cast::<u32>();
        // SAFETY: `IODataQueueMemory::queueSize` sits at offset `+0x00` (4-byte aligned).
        let queue_size = unsafe { std::ptr::read_volatile(qsize_ptr) };
        if !(MIN_RING_BYTES..=MAX_RING_BYTES).contains(&queue_size) {
            return Err(TransportError::CompletionUncertain(format!(
                "unexpected IODataQueueMemory::queueSize {queue_size:#x}"
            )));
        }

        // SAFETY: `head` is at `+0x04` inside the mapped `IODataQueueMemory` header.
        let head_ptr = unsafe { base.add(4).cast::<AtomicU32>() };
        // SAFETY: `tail` is at `+0x08` inside the mapped `IODataQueueMemory` header.
        let tail_ptr = unsafe { base.add(8).cast::<AtomicU32>() };
        // SAFETY: `queue[]` starts at `+0x0c` and spans `queue_size` bytes.
        let data_base = unsafe { base.add(12) };

        let mut scheduled_seen = false;
        let start = Instant::now();
        let spin_until = start + std::time::Duration::from_micros(1_500);
        let deadline = start + timeout;
        let mut idle_iters: u32 = 0;

        loop {
            // SAFETY: `head_ptr` points to valid mapped `IODataQueueMemory::head`.
            let mut head = unsafe { (*head_ptr).load(Ordering::Acquire) };
            // SAFETY: `tail_ptr` points to valid mapped `IODataQueueMemory::tail`.
            let tail = unsafe { (*tail_ptr).load(Ordering::Acquire) };

            if head > queue_size || tail > queue_size {
                return Err(TransportError::CompletionUncertain(format!(
                    "ring index out of bounds (head={head:#x}, tail={tail:#x}, size={queue_size:#x})"
                )));
            }

            if head != tail {
                idle_iters = 0;
                if head + 4 > queue_size {
                    head = 0;
                    if head == tail {
                        continue;
                    }
                }
                // SAFETY: `head + 4 <= queue_size`, within mapped `queue[]`.
                let entry_size_ptr = unsafe { data_base.add(head as usize).cast::<u32>() };
                // SAFETY: `entry_size_ptr` is within mapped `queue[]`.
                let mut entry_size = unsafe { std::ptr::read_volatile(entry_size_ptr) };
                if head + 4 + entry_size > queue_size {
                    head = 0;
                    if head == tail {
                        continue;
                    }
                    // SAFETY: `0 + 4 <= queue_size`, within mapped `queue[]`.
                    let wrapped_ptr = data_base.cast::<u32>();
                    // SAFETY: `wrapped_ptr` is within mapped `queue[]`.
                    entry_size = unsafe { std::ptr::read_volatile(wrapped_ptr) };
                }

                if entry_size != EXPECTED_ENTRY_BYTES || head + 4 + entry_size > queue_size {
                    return Err(TransportError::CompletionUncertain(format!(
                        "unexpected ring entry size {entry_size:#x} at head={head:#x}"
                    )));
                }

                let mut raw = [0u8; 0x28];
                // SAFETY: `head + 4 + 0x28 <= queue_size`, within mapped `queue[]`.
                let payload_ptr = unsafe { data_base.add((head + 4) as usize) };
                // SAFETY: Copies 40-byte `NotificationRingEntry` out of mapped ring.
                unsafe {
                    std::ptr::copy_nonoverlapping(payload_ptr, raw.as_mut_ptr(), 0x28);
                }

                // Keep `next_head == queue_size` when consuming the final slot so `head == tail`
                // stays empty until the kernel wraps `tail` to `0x2c` (matching XNU
                // `IODataQueueDequeue`).
                let next_head = head + 4 + entry_size;
                // SAFETY: Advances consumer `head` pointer with Release ordering.
                unsafe {
                    (*head_ptr).store(next_head, Ordering::Release);
                }

                let entry = NotificationRingEntry::from_bytes(&raw);
                if entry.notify_token == scheduled_token {
                    scheduled_seen = true;
                } else if entry.notify_token == completed_token {
                    return Ok((scheduled_seen, entry));
                }
                continue;
            }

            if scheduled_seen && !pause.is_zero() {
                // At most once, after draining the ring. Never sleep on a
                // queued completion or infer completion from elapsed time.
                let budget = std::mem::take(&mut pause).min(timeout);
                if let Some(remaining) = budget.checked_sub(start.elapsed()) {
                    std::thread::sleep(remaining);
                    continue;
                }
            }
            idle_iters = idle_iters.wrapping_add(1);
            // Adaptive wait: pure user-space spin for the first 1.5 ms (checking wall clock every
            // 64 spins to avoid syscall overhead), then 50 us sleep fallback for long/preempted
            // jobs.
            if !idle_iters.is_multiple_of(64) {
                std::hint::spin_loop();
                continue;
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(TransportError::CompletionUncertain(format!(
                    "timeout waiting for completed_token {completed_token:#x} (scheduled_seen={scheduled_seen})"
                )));
            }
            if now < spin_until {
                std::hint::spin_loop();
            } else {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
        }
    }

    #[cfg(feature = "live-iogpu-s3")]
    pub(super) fn run_s3_inner(magic: u32) -> Result<super::S3Report, TransportError> {
        use std::sync::atomic::{Ordering, fence};
        use std::time::Duration;

        use agx_codegen::assemble_silicon_write_magic;

        use crate::builder::{
            BuiltSegmentList, MemoryRange, ResourceBinding, verify_silicon_compute_submission,
        };
        use crate::cdm::encode_silicon_single_dispatch;
        use crate::wire::{
            DeviceShmemData, GidGroupOut, HardwareKernelCommandHeader, KernelCommandHeader,
            NewCommandQueueArgs, NewCommandQueueOut, NewResourceArgs, NewResourceReturnData,
            NotificationQueueData, POOL1_USC_EXEC_BASE, SEG_CMD_TYPE_AGX_HW,
            SEL_CREATE_NOTIFICATION_QUEUE, SEL_CREATE_SHMEM, SEL_DELETE_COMMAND_QUEUE,
            SEL_DELETE_RESOURCE, SEL_DESTROY_NOTIFICATION_QUEUE, SEL_DESTROY_SHMEM,
            SEL_GET_NEXT_GID_GROUP, SEL_NEW_COMMAND_QUEUE, SEL_NEW_RESOURCE,
            SEL_SET_NOTIFICATION_QUEUE, SubmitCommandBufferArgs, TRAP_SUBMIT_COMMAND_BUFFER,
        };

        const BUF_BYTES: u64 = 0x4000;
        const BUF_LEN: usize = 0x4000;
        const CMD_TOTAL_BYTES: u32 = 0x08 + 0xc0 + 0x270; // 0x338
        const SENTINEL_BEFORE: u32 = 0x1122_3344;
        const GUARD_WORD: u32 = 0x5566_7788;
        const SCHEDULED_TOKEN: u64 = 0x0000_0000_1111_0001;
        const COMPLETED_TOKEN: u64 = 0x0000_0000_2222_0002;

        let s1 = run_s1_inner(Stage::S3)?;
        let client = UserClient::open_agx()?;

        // 1. GID group + notification ring + command queue + attach.
        let mut gid_raw = [0u8; core::mem::size_of::<GidGroupOut>()];
        let _ = client.call_method(
            SEL_GET_NEXT_GID_GROUP,
            "sel 6 s_get_next_gid_group",
            &[],
            &[],
            &mut gid_raw,
        )?;
        let gid_start = u64::from_le_bytes([
            gid_raw[0], gid_raw[1], gid_raw[2], gid_raw[3], gid_raw[4], gid_raw[5], gid_raw[6],
            gid_raw[7],
        ]);

        let mut nq_raw = [0u8; core::mem::size_of::<NotificationQueueData>()];
        let _ = client.call_method(
            SEL_CREATE_NOTIFICATION_QUEUE,
            "sel 16 s_create_notificationqueue",
            &[64, 0x28],
            &[],
            &mut nq_raw,
        )?;
        let ring_cpu_va = u64::from_le_bytes([
            nq_raw[0], nq_raw[1], nq_raw[2], nq_raw[3], nq_raw[4], nq_raw[5], nq_raw[6], nq_raw[7],
        ]);
        let nq_id = u32::from_le_bytes([nq_raw[8], nq_raw[9], nq_raw[10], nq_raw[11]]);

        let q_args = NewCommandQueueArgs::new("fabiMacPTX-s3-compute", 2);
        let mut q_in = [0u8; core::mem::size_of::<NewCommandQueueArgs>()];
        q_in[..1024].copy_from_slice(&q_args.name);
        q_in[0x400..0x404].copy_from_slice(&q_args.priority_or_qos.to_le_bytes());
        let mut q_out = [0u8; core::mem::size_of::<NewCommandQueueOut>()];
        let _ = client.call_method(
            SEL_NEW_COMMAND_QUEUE,
            "sel 7 s_new_command_queue",
            &[],
            &q_in,
            &mut q_out,
        )?;
        let queue_id = u32::from_le_bytes([q_out[0], q_out[1], q_out[2], q_out[3]]);

        let _ = client.call_method(
            SEL_SET_NOTIFICATION_QUEUE,
            "sel 28 s_set_notification_queue",
            &[u64::from(queue_id), u64::from(nq_id)],
            &[],
            &mut [],
        )?;

        // 2. Two shmems: type=0 (seg_list) and type=1 (cmd_buf).
        let create_shmem = |ty: u64, op: &'static str| -> Result<DeviceShmemData, TransportError> {
            let mut raw = [0u8; core::mem::size_of::<DeviceShmemData>()];
            let _ = client.call_method(SEL_CREATE_SHMEM, op, &[BUF_BYTES, ty], &[], &mut raw)?;
            Ok(DeviceShmemData {
                shmem_cpu_va: u64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]),
                shmem_length: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                shmem_id: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            })
        };
        let seg_shmem = create_shmem(0, "sel 14 seg_list shmem")?;
        let cmd_shmem = create_shmem(1, "sel 14 cmd_buf shmem")?;

        // 3. Six GPU resources: out, uniform, cdm, aux (Pool 5 RW) + code, pipeline (Pool
        //    1).
        let alloc = |op: &'static str,
                     args: NewResourceArgs|
         -> Result<NewResourceReturnData, TransportError> {
            let in_bytes = args.to_bytes();
            let mut out_bytes = [0u8; core::mem::size_of::<NewResourceReturnData>()];
            let _ = client.call_method(SEL_NEW_RESOURCE, op, &[], &in_bytes, &mut out_bytes)?;
            let res = NewResourceReturnData::from_bytes(&out_bytes);
            super::check_resource_extent(op, args.allocation_size, &res)?;
            Ok(res)
        };
        let res_out = alloc("sel 9 out_buf", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_uniform = alloc("sel 9 uniform", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_cdm = alloc("sel 9 cdm_stream", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_aux = alloc(
            "sel 9 aux_buf",
            NewResourceArgs::data_buffer(G13_STATE_BYTES),
        )?;
        let res_code = alloc("sel 9 usc_code", NewResourceArgs::usc_code_heap(BUF_BYTES))?;
        let res_pipeline = alloc("sel 9 pipeline", NewResourceArgs::pipeline_heap(BUF_BYTES))?;

        // 4. Assemble silicon write_magic shader, 23-byte USC descriptor, 44-byte CDM stream,
        //    segment resource list, and 0x338-byte compute command buffer.
        let shader_pc_offset = u32::try_from(res_code.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("code offset > u32".to_owned()))?;
        let pipeline_offset = u32::try_from(res_pipeline.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("pipeline offset > u32".to_owned()))?;

        let shader = assemble_silicon_write_magic(magic, res_uniform.gpu_va, shader_pc_offset)
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        let cdm_bytes = encode_silicon_single_dispatch(pipeline_offset, [1, 1, 1], [1, 1, 1])
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        let bindings = [
            ResourceBinding {
                res_id: res_out.resource_id,
                flags: crate::wire::RESOURCE_FLAG_COMPUTE_RW, // Compute RW (bits 0+1 -> +0x18)
            },
            ResourceBinding {
                res_id: res_uniform.resource_id,
                flags: crate::wire::RESOURCE_FLAG_COMPUTE_RO, // Compute RO (bit 0 -> +0x10)
            },
            ResourceBinding {
                res_id: res_cdm.resource_id,
                flags: crate::wire::RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_aux.resource_id,
                flags: crate::wire::RESOURCE_FLAG_COMPUTE_RW,
            },
            ResourceBinding {
                res_id: res_code.resource_id,
                flags: crate::wire::RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_pipeline.resource_id,
                flags: crate::wire::RESOURCE_FLAG_COMPUTE_RO,
            },
        ];
        let seg_list = BuiltSegmentList::build(
            gid_start.wrapping_add(2),
            0,
            CMD_TOTAL_BYTES,
            BUF_BYTES as u32,
            &bindings,
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        let hw_hdr = HardwareKernelCommandHeader::default();
        let compute_cmd = compute_command(&s1, res_cdm.gpu_va, res_aux.gpu_va)?;

        let owned = [
            MemoryRange {
                res_id: res_out.resource_id,
                gpu_va: res_out.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_uniform.resource_id,
                gpu_va: res_uniform.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_cdm.resource_id,
                gpu_va: res_cdm.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_aux.resource_id,
                gpu_va: res_aux.gpu_va,
                size: G13_STATE_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_code.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_code.gpu_va,
                size: BUF_BYTES,
                is_code_heap: true,
            },
            MemoryRange {
                res_id: res_pipeline.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_pipeline.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
        ];

        // 5. Mandatory offline pre-submit verification BEFORE touching mapped memory or trap 0!
        verify_silicon_compute_submission(
            &hw_hdr,
            &compute_cmd,
            &seg_list,
            &owned,
            &shader,
            &cdm_bytes,
            POOL1_USC_EXEC_BASE,
            res_out.gpu_va,
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        // 6. Populate mapped GPU resources and shmem buffers.
        let mut init_out = [0u8; 16];
        init_out[0..4].copy_from_slice(&SENTINEL_BEFORE.to_le_bytes());
        init_out[4..8].copy_from_slice(&GUARD_WORD.to_le_bytes());
        init_out[8..12].copy_from_slice(&GUARD_WORD.to_le_bytes());
        init_out[12..16].copy_from_slice(&GUARD_WORD.to_le_bytes());

        let mut seg_buf = [0u8; 0x100];
        let seg_len = seg_list
            .encode_into(gid_start.wrapping_add(1), &mut seg_buf)
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        let mut cmd_buf = [0u8; CMD_TOTAL_BYTES as usize];
        let k_hdr = KernelCommandHeader {
            cmd_type: SEG_CMD_TYPE_AGX_HW,
            cmd_size: CMD_TOTAL_BYTES,
        };
        cmd_buf[0x000..0x008].copy_from_slice(&k_hdr.to_bytes());
        cmd_buf[0x008..0x0c8].copy_from_slice(&hw_hdr.to_bytes());
        cmd_buf[0x0c8..0x338].copy_from_slice(&compute_cmd.to_bytes());

        let out_va_bytes = res_out.gpu_va.to_le_bytes();
        let writes: [(u64, &[u8]); 8] = [
            (res_out.cpu_va, &init_out),
            (res_uniform.cpu_va, &out_va_bytes),
            (res_cdm.cpu_va, &cdm_bytes),
            (res_aux.cpu_va, &[]),
            (res_code.cpu_va, &shader.code),
            (res_pipeline.cpu_va, &shader.usc_descriptor),
            (seg_shmem.shmem_cpu_va, &seg_buf[..seg_len]),
            (cmd_shmem.shmem_cpu_va, &cmd_buf),
        ];
        for (va, data) in writes {
            let cap = if va == res_aux.cpu_va {
                G13_STATE_BYTES as usize
            } else {
                BUF_LEN
            };
            // SAFETY: Each owned writable mapping covers its checked allocation.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }

        // SAFETY: `res_out.cpu_va` is a live 16 KiB mapping.
        let before_words = unsafe { read_mapped_4u32(res_out.cpu_va)? };
        let out_before = before_words[0];

        // Ensure all CPU writes to UMA buffers/shmems are globally visible before trap 0.
        fence(Ordering::Release);

        // 7. Submit via IOConnectTrap4(idx = 0) (`t_submit_command_buffer`).
        let submit_args = SubmitCommandBufferArgs {
            cmd_buf_shmem_id: cmd_shmem.shmem_id,
            seg_list_shmem_id: seg_shmem.shmem_id,
            aux_shmem_id: 0,
            scheduled_notify_token: SCHEDULED_TOKEN,
            completed_notify_token: COMPLETED_TOKEN,
            ..SubmitCommandBufferArgs::default()
        };
        let submit_raw = submit_args.to_bytes();
        let mut trap_out_status: u32 = 0xffff_ffff;
        let args_ptr = submit_raw.as_ptr() as usize;
        let status_ptr = (&mut trap_out_status as *mut u32) as usize;
        // SAFETY: `client.conn` is an open `AGXDeviceUserClient`; `submit_raw` is 64 bytes (`0x40`)
        // and `trap_out_status` is a writable 4-byte stack variable.
        let kr = unsafe {
            IOConnectTrap4(
                client.conn,
                TRAP_SUBMIT_COMMAND_BUFFER,
                queue_id as usize,
                submit_raw.len(),
                args_ptr,
                status_ptr,
            )
        };
        if kr != 0 {
            // Uncertain completion rule: skip deletes/close so kernel `clientDied` handles it.
            std::mem::forget(client);
            return Err(TransportError::IoKitFailed {
                op: "trap 0 t_submit_command_buffer",
                kern_return: kr,
            });
        }
        if trap_out_status != 0 {
            std::mem::forget(client);
            return Err(TransportError::TrapStatusFailed(trap_out_status));
        }

        // 8. Poll IOSharedDataQueue completion ring (strict 2 s timeout).
        // SAFETY: `ring_cpu_va` is the live `IOSharedDataQueue` mapping returned by `sel 16`.
        let poll_res = unsafe {
            poll_notification_ring(
                ring_cpu_va,
                SCHEDULED_TOKEN,
                COMPLETED_TOKEN,
                Duration::from_secs(2),
                Duration::ZERO,
            )
        };
        let (scheduled_seen, entry) = match poll_res {
            Ok(v) => v,
            Err(e) => {
                // Uncertain completion rule: skip deletes/close so kernel `clientDied` runs!
                std::mem::forget(client);
                return Err(e);
            }
        };
        if entry.status != 0 {
            std::mem::forget(client);
            return Err(TransportError::CompletionUncertain(format!(
                "completion record reported non-zero status {:#x}",
                entry.status
            )));
        }

        // 9. Acquire fence and read GPU output buffer!
        fence(Ordering::Acquire);
        // SAFETY: `res_out.cpu_va` is a live 16 KiB mapping and GPU signaled completion.
        let after_words = unsafe { read_mapped_4u32(res_out.cpu_va)? };
        let out_after = after_words[0];
        let guard_words = [after_words[1], after_words[2], after_words[3]];

        // 10. Clean kernel-order teardown: queue -> NQ -> shmems -> resources (reverse) -> close.
        let del_q = client.call_method(
            SEL_DELETE_COMMAND_QUEUE,
            "sel 8 s_delete_command_queue",
            &[u64::from(queue_id)],
            &[],
            &mut [],
        );
        let del_nq = client.call_method(
            SEL_DESTROY_NOTIFICATION_QUEUE,
            "sel 17 s_destroy_notificationqueue",
            &[u64::from(nq_id)],
            &[],
            &mut [],
        );
        let del_cmd = client.call_method(
            SEL_DESTROY_SHMEM,
            "sel 15 cmd_buf shmem",
            &[u64::from(cmd_shmem.shmem_id)],
            &[],
            &mut [],
        );
        let del_seg = client.call_method(
            SEL_DESTROY_SHMEM,
            "sel 15 seg_list shmem",
            &[u64::from(seg_shmem.shmem_id)],
            &[],
            &mut [],
        );
        let mut del_res_err: Option<TransportError> = None;
        for id in [
            res_pipeline.resource_id,
            res_code.resource_id,
            res_aux.resource_id,
            res_cdm.resource_id,
            res_uniform.resource_id,
            res_out.resource_id,
        ] {
            if let Err(e) = client.call_method(
                SEL_DELETE_RESOURCE,
                "sel 10 s_delete_resource",
                &[u64::from(id)],
                &[],
                &mut [],
            ) && del_res_err.is_none()
            {
                del_res_err = Some(e);
            }
        }
        drop(client);

        let _ = del_q?;
        let _ = del_nq?;
        let _ = del_cmd?;
        let _ = del_seg?;
        if let Some(e) = del_res_err {
            return Err(e);
        }

        let (post_rc, _) = read_gpu_health()?;
        if post_rc != s1.pre_recovery_count {
            return Err(TransportError::RecoveryCountChanged {
                before: s1.pre_recovery_count,
                after: post_rc,
            });
        }

        if out_after != magic || guard_words != [GUARD_WORD; 3] {
            return Err(TransportError::OutputMismatch {
                expected: magic,
                got: out_after,
                guards: guard_words,
            });
        }

        let gpu_elapsed_ns = entry.timestamp_1_ns.saturating_sub(entry.timestamp_0_ns);
        Ok(super::S3Report {
            device_name: s1.device_name,
            queue_id,
            nq_id,
            seg_shmem_id: seg_shmem.shmem_id,
            cmd_shmem_id: cmd_shmem.shmem_id,
            out_gpu_va: res_out.gpu_va,
            code_gpu_offset: res_code.gpu_va,
            pipeline_gpu_offset: res_pipeline.gpu_va,
            trap_out_status,
            scheduled_seen,
            completed_status: entry.status,
            gpu_elapsed_ns,
            out_before,
            out_after,
            guard_words,
            pre_recovery_count: s1.pre_recovery_count,
            post_recovery_count: post_rc,
        })
    }

    #[cfg(feature = "live-iogpu-s3")]
    /// Copies `dst.len()` bytes from kernel-mapped `cpu_va` into `dst`.
    ///
    /// # Safety
    /// `cpu_va` must be a valid readable kernel mapping of at least `dst.len()` bytes.
    unsafe fn read_mapped_bytes(cpu_va: u64, dst: &mut [u8]) -> Result<(), TransportError> {
        if cpu_va == 0 {
            return Err(TransportError::CommandFailed("mapped read null"));
        }
        let src = std::ptr::with_exposed_provenance::<u8>(cpu_va as usize);
        // SAFETY: Caller guarantees `[src, src + dst.len())` is a valid readable mapping.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
        Ok(())
    }

    #[cfg(feature = "live-iogpu-s3")]
    pub(super) fn run_d1_inner(soak_iters: u32) -> Result<super::D1Report, TransportError> {
        use std::sync::atomic::{Ordering, fence};
        use std::time::Duration;

        use agx_codegen::{assemble_silicon_vec_add, assemble_silicon_vec_mul};

        use crate::builder::{
            BuiltSegmentList, MemoryRange, ResourceBinding, verify_silicon_compute_submission,
        };
        use crate::cdm::encode_silicon_single_dispatch;
        use crate::wire::{
            DeviceShmemData, GidGroupOut, HardwareKernelCommandHeader, KernelCommandHeader,
            NewCommandQueueArgs, NewCommandQueueOut, NewResourceArgs, NewResourceReturnData,
            NotificationQueueData, POOL1_USC_EXEC_BASE, RESOURCE_FLAG_COMPUTE_RO,
            RESOURCE_FLAG_COMPUTE_RW, SEG_CMD_TYPE_AGX_HW, SEL_CREATE_NOTIFICATION_QUEUE,
            SEL_CREATE_SHMEM, SEL_DELETE_COMMAND_QUEUE, SEL_DELETE_RESOURCE,
            SEL_DESTROY_NOTIFICATION_QUEUE, SEL_DESTROY_SHMEM, SEL_GET_NEXT_GID_GROUP,
            SEL_INVALIDATE_ICACHE, SEL_NEW_COMMAND_QUEUE, SEL_NEW_RESOURCE,
            SEL_SET_NOTIFICATION_QUEUE, SubmitCommandBufferArgs, TRAP_SUBMIT_COMMAND_BUFFER,
        };

        const BUF_BYTES: u64 = 0x4000;
        const BUF_LEN: usize = 0x4000;
        const CMD_TOTAL_BYTES: u32 = 0x08 + 0xc0 + 0x270; // 0x338
        const ELEM_COUNT: usize = 1024;
        const ELEM_BYTES: usize = ELEM_COUNT * 4; // 4096 B
        const GUARD_WORD: u32 = 0x5566_7788;
        const GRID_SIZE: [u32; 3] = [ELEM_COUNT as u32, 1, 1];
        const THREADGROUP_SIZE: [u32; 3] = [64, 1, 1];

        let s1 = run_s1_inner(Stage::S3)?;
        let client = UserClient::open_agx()?;

        // 1. GID group allocator + notification ring + command queue + attach.
        let fetch_gid_group = || -> Result<(u64, u64), TransportError> {
            let mut gid_raw = [0u8; core::mem::size_of::<GidGroupOut>()];
            let _ = client.call_method(
                SEL_GET_NEXT_GID_GROUP,
                "sel 6 s_get_next_gid_group",
                &[],
                &[],
                &mut gid_raw,
            )?;
            let start = u64::from_le_bytes([
                gid_raw[0], gid_raw[1], gid_raw[2], gid_raw[3], gid_raw[4], gid_raw[5], gid_raw[6],
                gid_raw[7],
            ]);
            let end = u64::from_le_bytes([
                gid_raw[8],
                gid_raw[9],
                gid_raw[10],
                gid_raw[11],
                gid_raw[12],
                gid_raw[13],
                gid_raw[14],
                gid_raw[15],
            ]);
            Ok((start, end))
        };
        let (mut next_gid, mut gid_end) = fetch_gid_group()?;
        let initial_seg_gid = next_gid.wrapping_add(2);
        let mut alloc_two_gids = || -> Result<(u64, u64), TransportError> {
            if next_gid.saturating_add(2) > gid_end {
                let (s, e) = fetch_gid_group()?;
                next_gid = s;
                gid_end = e;
            }
            let g0 = next_gid.wrapping_add(1);
            let g1 = next_gid.wrapping_add(2);
            next_gid = next_gid.wrapping_add(2);
            Ok((g0, g1))
        };

        let mut nq_raw = [0u8; core::mem::size_of::<NotificationQueueData>()];
        let _ = client.call_method(
            SEL_CREATE_NOTIFICATION_QUEUE,
            "sel 16 s_create_notificationqueue",
            &[64, 0x28],
            &[],
            &mut nq_raw,
        )?;
        let ring_cpu_va = u64::from_le_bytes([
            nq_raw[0], nq_raw[1], nq_raw[2], nq_raw[3], nq_raw[4], nq_raw[5], nq_raw[6], nq_raw[7],
        ]);
        let nq_id = u32::from_le_bytes([nq_raw[8], nq_raw[9], nq_raw[10], nq_raw[11]]);

        let q_args = NewCommandQueueArgs::new("fabiMacPTX-d1-vecadd", 2);
        let mut q_in = [0u8; core::mem::size_of::<NewCommandQueueArgs>()];
        q_in[..1024].copy_from_slice(&q_args.name);
        q_in[0x400..0x404].copy_from_slice(&q_args.priority_or_qos.to_le_bytes());
        let mut q_out = [0u8; core::mem::size_of::<NewCommandQueueOut>()];
        let _ = client.call_method(
            SEL_NEW_COMMAND_QUEUE,
            "sel 7 s_new_command_queue",
            &[],
            &q_in,
            &mut q_out,
        )?;
        let queue_id = u32::from_le_bytes([q_out[0], q_out[1], q_out[2], q_out[3]]);

        let _ = client.call_method(
            SEL_SET_NOTIFICATION_QUEUE,
            "sel 28 s_set_notification_queue",
            &[u64::from(queue_id), u64::from(nq_id)],
            &[],
            &mut [],
        )?;

        // 2. Two shmems: type=0 (seg_list) and type=1 (cmd_buf).
        let create_shmem = |ty: u64, op: &'static str| -> Result<DeviceShmemData, TransportError> {
            let mut raw = [0u8; core::mem::size_of::<DeviceShmemData>()];
            let _ = client.call_method(SEL_CREATE_SHMEM, op, &[BUF_BYTES, ty], &[], &mut raw)?;
            Ok(DeviceShmemData {
                shmem_cpu_va: u64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]),
                shmem_length: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                shmem_id: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            })
        };
        let seg_shmem = create_shmem(0, "sel 14 seg_list shmem")?;
        let cmd_shmem = create_shmem(1, "sel 14 cmd_buf shmem")?;

        // 3. Eight GPU resources: A, B, C, uniform, cdm, aux (Pool 5) + code, pipeline (Pool
        //    1).
        let alloc = |op: &'static str,
                     args: NewResourceArgs|
         -> Result<NewResourceReturnData, TransportError> {
            let in_bytes = args.to_bytes();
            let mut out_bytes = [0u8; core::mem::size_of::<NewResourceReturnData>()];
            let _ = client.call_method(SEL_NEW_RESOURCE, op, &[], &in_bytes, &mut out_bytes)?;
            let res = NewResourceReturnData::from_bytes(&out_bytes);
            super::check_resource_extent(op, args.allocation_size, &res)?;
            Ok(res)
        };
        let res_a = alloc("sel 9 buf_a", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_b = alloc("sel 9 buf_b", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_c = alloc("sel 9 buf_c", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_uniform = alloc("sel 9 uniform", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_cdm = alloc("sel 9 cdm_stream", NewResourceArgs::data_buffer(BUF_BYTES))?;
        let res_aux = alloc(
            "sel 9 aux_buf",
            NewResourceArgs::data_buffer(G13_STATE_BYTES),
        )?;
        let res_code = alloc("sel 9 usc_code", NewResourceArgs::usc_code_heap(BUF_BYTES))?;
        let res_pipeline = alloc("sel 9 pipeline", NewResourceArgs::pipeline_heap(BUF_BYTES))?;

        // 4. Assemble both 40-byte silicon shaders (vec_add & vec_mul) sharing the same Pool 1
        //    code/pipeline slots, 44-byte CDM stream (1024 threads / 64 per threadgroup), and
        //    2-group (8-resource) segment list.
        let shader_pc_offset = u32::try_from(res_code.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("code offset > u32".to_owned()))?;
        let pipeline_offset = u32::try_from(res_pipeline.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("pipeline offset > u32".to_owned()))?;

        let shader_add = assemble_silicon_vec_add(res_uniform.gpu_va, shader_pc_offset)
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        let shader_mul = assemble_silicon_vec_mul(res_uniform.gpu_va, shader_pc_offset)
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        let cdm_bytes =
            encode_silicon_single_dispatch(pipeline_offset, GRID_SIZE, THREADGROUP_SIZE)
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        let bindings = [
            ResourceBinding {
                res_id: res_a.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_b.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_c.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RW,
            },
            ResourceBinding {
                res_id: res_uniform.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_cdm.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_aux.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RW,
            },
            ResourceBinding {
                res_id: res_code.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_pipeline.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
        ];

        let hw_hdr = HardwareKernelCommandHeader::default();
        let compute_cmd = compute_command(&s1, res_cdm.gpu_va, res_aux.gpu_va)?;

        let owned = [
            MemoryRange {
                res_id: res_a.resource_id,
                gpu_va: res_a.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_b.resource_id,
                gpu_va: res_b.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_c.resource_id,
                gpu_va: res_c.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_uniform.resource_id,
                gpu_va: res_uniform.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_cdm.resource_id,
                gpu_va: res_cdm.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_aux.resource_id,
                gpu_va: res_aux.gpu_va,
                size: G13_STATE_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_code.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_code.gpu_va,
                size: BUF_BYTES,
                is_code_heap: true,
            },
            MemoryRange {
                res_id: res_pipeline.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_pipeline.gpu_va,
                size: BUF_BYTES,
                is_code_heap: false,
            },
        ];

        // 5. Mandatory offline pre-submit verification of BOTH shaders before touching mapped GPU
        //    memory or trap 0.
        let verify_seg = BuiltSegmentList::build(
            initial_seg_gid,
            0,
            CMD_TOTAL_BYTES,
            BUF_BYTES as u32,
            &bindings,
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        for shader in [&shader_add, &shader_mul] {
            verify_silicon_compute_submission(
                &hw_hdr,
                &compute_cmd,
                &verify_seg,
                &owned,
                shader,
                &cdm_bytes,
                POOL1_USC_EXEC_BASE,
                res_c.gpu_va,
            )
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        }

        // 6. Initialize static buffers: A, B, C (sentinel + guards), uniform (A, B, C VAs), CDM,
        //    aux, pipeline, cmd_buf.
        let mut a_vals = [0.0f32; ELEM_COUNT];
        let mut b_base = [0.0f32; ELEM_COUNT];
        let mut a_bytes = vec![0u8; ELEM_BYTES];
        let mut b_bytes = vec![0u8; ELEM_BYTES];
        let mut c_init = vec![0u8; ELEM_BYTES + 16];
        for i in 0..ELEM_COUNT {
            // Exact dyadic f32 values >= 3.0 so (a + b) and (a * b) are both 0-ULP exact and
            // strictly distinct for every element.
            let a = (i as f32) + 3.0;
            let b = ((i % 17) as f32) * 0.5 + 3.0;
            a_vals[i] = a;
            b_base[i] = b;
            a_bytes[i * 4..i * 4 + 4].copy_from_slice(&a.to_le_bytes());
            b_bytes[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
            c_init[i * 4..i * 4 + 4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
        }
        for g in 0..4 {
            let off = ELEM_BYTES + g * 4;
            c_init[off..off + 4].copy_from_slice(&GUARD_WORD.to_le_bytes());
        }

        let mut uniform_bytes = [0u8; 24];
        uniform_bytes[0..8].copy_from_slice(&res_a.gpu_va.to_le_bytes());
        uniform_bytes[8..16].copy_from_slice(&res_b.gpu_va.to_le_bytes());
        uniform_bytes[16..24].copy_from_slice(&res_c.gpu_va.to_le_bytes());

        let mut cmd_buf = [0u8; CMD_TOTAL_BYTES as usize];
        let k_hdr = KernelCommandHeader {
            cmd_type: SEG_CMD_TYPE_AGX_HW,
            cmd_size: CMD_TOTAL_BYTES,
        };
        cmd_buf[0x000..0x008].copy_from_slice(&k_hdr.to_bytes());
        cmd_buf[0x008..0x0c8].copy_from_slice(&hw_hdr.to_bytes());
        cmd_buf[0x0c8..0x338].copy_from_slice(&compute_cmd.to_bytes());

        let init_writes: [(u64, &[u8]); 8] = [
            (res_a.cpu_va, &a_bytes),
            (res_b.cpu_va, &b_bytes),
            (res_c.cpu_va, &c_init),
            (res_uniform.cpu_va, &uniform_bytes),
            (res_cdm.cpu_va, &cdm_bytes),
            (res_aux.cpu_va, &[]),
            (res_code.cpu_va, &shader_add.code),
            (res_pipeline.cpu_va, &shader_add.usc_descriptor),
        ];
        for (va, data) in init_writes {
            let cap = if va == res_aux.cpu_va {
                G13_STATE_BYTES as usize
            } else {
                BUF_LEN
            };
            // SAFETY: Each owned writable mapping covers its checked allocation.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }
        // SAFETY: `cmd_shmem.shmem_cpu_va` is a live `BUF_LEN`-byte writable mapping.
        unsafe {
            zero_and_write_mapped(cmd_shmem.shmem_cpu_va, BUF_LEN, &cmd_buf)?;
        }

        // Helper: stamp fresh GIDs into `seg_shmem`, submit via trap 0, and wait for completion.
        let mut token_seq: u64 = 0x3333_0000;
        let mut submit_and_wait = || -> Result<u64, TransportError> {
            let (list_gid, seg_gid) = alloc_two_gids()?;
            let seg =
                BuiltSegmentList::build(seg_gid, 0, CMD_TOTAL_BYTES, BUF_BYTES as u32, &bindings)
                    .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            let mut seg_buf = [0u8; 0x100];
            let seg_len = seg
                .encode_into(list_gid, &mut seg_buf)
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            // SAFETY: `seg_shmem.shmem_cpu_va` is a live `BUF_LEN`-byte mapping and no GPU job is
            // currently in flight on this queue.
            unsafe {
                zero_and_write_mapped(seg_shmem.shmem_cpu_va, BUF_LEN, &seg_buf[..seg_len])?;
            }

            fence(Ordering::Release);

            token_seq += 2;
            let sched_tok = token_seq - 1;
            let comp_tok = token_seq;
            let submit_args = SubmitCommandBufferArgs {
                cmd_buf_shmem_id: cmd_shmem.shmem_id,
                seg_list_shmem_id: seg_shmem.shmem_id,
                aux_shmem_id: 0,
                scheduled_notify_token: sched_tok,
                completed_notify_token: comp_tok,
                ..SubmitCommandBufferArgs::default()
            };
            let submit_raw = submit_args.to_bytes();
            let mut trap_out_status: u32 = 0xffff_ffff;
            let args_ptr = submit_raw.as_ptr() as usize;
            let status_ptr = (&mut trap_out_status as *mut u32) as usize;
            // SAFETY: `client.conn` is open; `submit_raw` is 64 B and `trap_out_status` is 4 B.
            let kr = unsafe {
                IOConnectTrap4(
                    client.conn,
                    TRAP_SUBMIT_COMMAND_BUFFER,
                    queue_id as usize,
                    submit_raw.len(),
                    args_ptr,
                    status_ptr,
                )
            };
            if kr != 0 {
                return Err(TransportError::IoKitFailed {
                    op: "trap 0 t_submit_command_buffer",
                    kern_return: kr,
                });
            }
            if trap_out_status != 0 {
                return Err(TransportError::TrapStatusFailed(trap_out_status));
            }

            // SAFETY: `ring_cpu_va` is the live `IOSharedDataQueue` mapping returned by `sel 16`.
            let (_sched_seen, entry) = unsafe {
                poll_notification_ring(
                    ring_cpu_va,
                    sched_tok,
                    comp_tok,
                    Duration::from_secs(2),
                    Duration::ZERO,
                )
            }?;
            if entry.status != 0 {
                return Err(TransportError::CompletionUncertain(format!(
                    "completion record reported non-zero status {:#x}",
                    entry.status
                )));
            }
            fence(Ordering::Acquire);
            Ok(entry.timestamp_1_ns.saturating_sub(entry.timestamp_0_ns))
        };

        let verify_c_buffer = |phase: &'static str,
                               expected: &[f32; ELEM_COUNT]|
         -> Result<[u32; 4], TransportError> {
            let mut raw = vec![0u8; ELEM_BYTES + 16];
            // SAFETY: `res_c.cpu_va` is a live `BUF_LEN`-byte mapping and GPU signaled completion.
            unsafe {
                read_mapped_bytes(res_c.cpu_va, &mut raw)?;
            }
            for (i, &exp) in expected.iter().enumerate() {
                let got_bits = u32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
                let exp_bits = exp.to_bits();
                if got_bits != exp_bits {
                    return Err(TransportError::VectorMismatch {
                        phase,
                        index: i,
                        expected_bits: exp_bits,
                        got_bits,
                    });
                }
            }
            let mut guards = [0u32; 4];
            for (g, slot) in guards.iter_mut().enumerate() {
                let off = ELEM_BYTES + g * 4;
                *slot = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if *slot != GUARD_WORD {
                    return Err(TransportError::VectorMismatch {
                        phase,
                        index: ELEM_COUNT + g,
                        expected_bits: GUARD_WORD,
                        got_bits: *slot,
                    });
                }
            }
            Ok(guards)
        };

        let mut icache_invalidations = 0u32;
        let invalidate_icache = |count: &mut u32| -> Result<(), TransportError> {
            // `_AGXUSCICacheInvalidate`: 8-byte struct `{ u32 cache_type = 0, u32 pad = 0 }`.
            let inv_in = [0u8; 8];
            let _ = client.call_method(
                SEL_INVALIDATE_ICACHE,
                "sel 0x110 invalidateICache",
                &[],
                &inv_in,
                &mut [],
            )?;
            *count += 1;
            Ok(())
        };

        // Phase D1-A: Multi-thread `vec_add` (1024 threads, 16 threadgroups x 64).
        let vec_add_gpu_ns = match submit_and_wait() {
            Ok(ns) => ns,
            Err(e) => {
                std::mem::forget(client);
                return Err(e);
            }
        };
        let mut expected_add = [0.0f32; ELEM_COUNT];
        for i in 0..ELEM_COUNT {
            expected_add[i] = a_vals[i] + b_base[i];
        }
        let _ = verify_c_buffer("D1-A vec_add", &expected_add)?;

        // Phase D1-B: Overwrite exact same Pool 1 code slot (`code_off = 0x0`) in-place with
        // `vec_mul`, invoke `sel 0x110` (`invalidateICache`), and re-dispatch.
        // SAFETY: `res_code.cpu_va` is a live writable Pool 1 code heap and prior dispatch
        // finished.
        unsafe {
            zero_and_write_mapped(res_code.cpu_va, BUF_LEN, &shader_mul.code)?;
        }
        fence(Ordering::Release);
        invalidate_icache(&mut icache_invalidations)?;

        let vec_mul_gpu_ns = match submit_and_wait() {
            Ok(ns) => ns,
            Err(e) => {
                std::mem::forget(client);
                return Err(e);
            }
        };
        let mut expected_mul = [0.0f32; ELEM_COUNT];
        for i in 0..ELEM_COUNT {
            expected_mul[i] = a_vals[i] * b_base[i];
        }
        let mut last_guards =
            verify_c_buffer("D1-B vec_mul after invalidateICache", &expected_mul)?;

        // Phase D1-C: Restore `vec_add` into the same slot + `invalidateICache`, then run
        // `soak_iters` back-to-back submissions with fresh B inputs each iteration.
        // SAFETY: `res_code.cpu_va` is a live writable Pool 1 code heap and prior dispatch
        // finished.
        unsafe {
            zero_and_write_mapped(res_code.cpu_va, BUF_LEN, &shader_add.code)?;
        }
        fence(Ordering::Release);
        invalidate_icache(&mut icache_invalidations)?;

        let mut soak_times = Vec::with_capacity(soak_iters as usize);
        let mut expected_soak = [0.0f32; ELEM_COUNT];
        for iter in 0..soak_iters {
            let delta = (iter + 1) as f32;
            for i in 0..ELEM_COUNT {
                let b_val = b_base[i] + delta;
                b_bytes[i * 4..i * 4 + 4].copy_from_slice(&b_val.to_le_bytes());
                expected_soak[i] = a_vals[i] + b_val;
            }
            // SAFETY: `res_b.cpu_va` is a live writable Pool 5 buffer and prior dispatch finished.
            unsafe {
                zero_and_write_mapped(res_b.cpu_va, BUF_LEN, &b_bytes)?;
            }
            let ns = match submit_and_wait() {
                Ok(v) => v,
                Err(e) => {
                    std::mem::forget(client);
                    return Err(e);
                }
            };
            last_guards = verify_c_buffer("D1-C soak vec_add", &expected_soak)?;
            soak_times.push(ns);
        }

        // Clean kernel-order teardown: queue -> NQ -> shmems -> resources (reverse) -> close.
        let del_q = client.call_method(
            SEL_DELETE_COMMAND_QUEUE,
            "sel 8 s_delete_command_queue",
            &[u64::from(queue_id)],
            &[],
            &mut [],
        );
        let del_nq = client.call_method(
            SEL_DESTROY_NOTIFICATION_QUEUE,
            "sel 17 s_destroy_notificationqueue",
            &[u64::from(nq_id)],
            &[],
            &mut [],
        );
        let del_cmd = client.call_method(
            SEL_DESTROY_SHMEM,
            "sel 15 cmd_buf shmem",
            &[u64::from(cmd_shmem.shmem_id)],
            &[],
            &mut [],
        );
        let del_seg = client.call_method(
            SEL_DESTROY_SHMEM,
            "sel 15 seg_list shmem",
            &[u64::from(seg_shmem.shmem_id)],
            &[],
            &mut [],
        );
        let mut del_res_err: Option<TransportError> = None;
        for id in [
            res_pipeline.resource_id,
            res_code.resource_id,
            res_aux.resource_id,
            res_cdm.resource_id,
            res_uniform.resource_id,
            res_c.resource_id,
            res_b.resource_id,
            res_a.resource_id,
        ] {
            if let Err(e) = client.call_method(
                SEL_DELETE_RESOURCE,
                "sel 10 s_delete_resource",
                &[u64::from(id)],
                &[],
                &mut [],
            ) && del_res_err.is_none()
            {
                del_res_err = Some(e);
            }
        }
        drop(client);

        let _ = del_q?;
        let _ = del_nq?;
        let _ = del_cmd?;
        let _ = del_seg?;
        if let Some(e) = del_res_err {
            return Err(e);
        }

        let (post_rc, _) = read_gpu_health()?;
        if post_rc != s1.pre_recovery_count {
            return Err(TransportError::RecoveryCountChanged {
                before: s1.pre_recovery_count,
                after: post_rc,
            });
        }

        soak_times.sort_unstable();
        let soak_min_gpu_ns = soak_times.first().copied().unwrap_or(0);
        let soak_median_gpu_ns = soak_times.get(soak_times.len() / 2).copied().unwrap_or(0);
        let soak_max_gpu_ns = soak_times.last().copied().unwrap_or(0);

        Ok(super::D1Report {
            device_name: s1.device_name,
            element_count: ELEM_COUNT,
            grid_size: GRID_SIZE,
            threadgroup_size: THREADGROUP_SIZE,
            vec_add_gpu_ns,
            vec_mul_gpu_ns,
            icache_invalidations,
            soak_dispatches: soak_iters,
            soak_min_gpu_ns,
            soak_median_gpu_ns,
            soak_max_gpu_ns,
            guard_words: last_guards,
            pre_recovery_count: s1.pre_recovery_count,
            post_recovery_count: post_rc,
        })
    }

    #[cfg(feature = "live-iogpu-s3")]
    pub(super) fn run_d2_inner() -> Result<super::D2Report, TransportError> {
        use std::sync::atomic::{Ordering, fence};
        use std::time::{Duration, Instant};

        use agx_codegen::{LowerConfig, assemble_silicon_shared_reverse, compile_ptx_to_silicon};

        use crate::builder::{
            BuiltSegmentList, MemoryRange, ResourceBinding, verify_silicon_compute_submission,
        };
        use crate::cdm::encode_silicon_single_dispatch;
        use crate::wire::{
            DeviceShmemData, GidGroupOut, HardwareKernelCommandHeader, KernelCommandHeader,
            NewCommandQueueArgs, NewCommandQueueOut, NewResourceArgs, NewResourceReturnData,
            NotificationQueueData, POOL1_USC_EXEC_BASE, RESOURCE_FLAG_COMPUTE_RO,
            RESOURCE_FLAG_COMPUTE_RW, SEG_CMD_TYPE_AGX_HW, SEL_CREATE_NOTIFICATION_QUEUE,
            SEL_CREATE_SHMEM, SEL_DELETE_COMMAND_QUEUE, SEL_DELETE_RESOURCE,
            SEL_DESTROY_NOTIFICATION_QUEUE, SEL_DESTROY_SHMEM, SEL_GET_NEXT_GID_GROUP,
            SEL_NEW_COMMAND_QUEUE, SEL_NEW_RESOURCE, SEL_SET_NOTIFICATION_QUEUE,
            SubmitCommandBufferArgs, TRAP_SUBMIT_COMMAND_BUFFER,
        };

        const SAXPY_PTX: &str = r#"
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

        const CTRL_BYTES: u64 = 0x4000;
        const CTRL_LEN: usize = 0x4000;
        const DATA_BYTES: u64 = 0x4_4000; // 272 KiB: 65536 f32s (256 KiB) + guards
        const DATA_LEN: usize = 0x4_4000;
        const CMD_TOTAL_BYTES: u32 = 0x08 + 0xc0 + 0x270; // 0x338
        const SMALL_THREADS: usize = 1024;
        const SMALL_ACTIVE: usize = 1000; // 24 predicated-off tail threads in SIMD-group 31!
        const BW_ELEMS: usize = 65_536;
        const TG_X: u32 = 64;
        const GUARD_WORD: u32 = 0x5566_7788;
        const LAT_ITERS: u32 = 32;
        const BW_ITERS: u32 = 32;

        let s1 = run_s1_inner(Stage::S3)?;
        let client = UserClient::open_agx()?;

        // 1. GID allocator + NQ + queue + shmems.
        let fetch_gid_group = || -> Result<(u64, u64), TransportError> {
            let mut gid_raw = [0u8; core::mem::size_of::<GidGroupOut>()];
            let _ = client.call_method(
                SEL_GET_NEXT_GID_GROUP,
                "sel 6 s_get_next_gid_group",
                &[],
                &[],
                &mut gid_raw,
            )?;
            let start = u64::from_le_bytes([
                gid_raw[0], gid_raw[1], gid_raw[2], gid_raw[3], gid_raw[4], gid_raw[5], gid_raw[6],
                gid_raw[7],
            ]);
            let end = u64::from_le_bytes([
                gid_raw[8],
                gid_raw[9],
                gid_raw[10],
                gid_raw[11],
                gid_raw[12],
                gid_raw[13],
                gid_raw[14],
                gid_raw[15],
            ]);
            Ok((start, end))
        };
        let (mut next_gid, mut gid_end) = fetch_gid_group()?;
        let initial_seg_gid = next_gid.wrapping_add(2);
        let mut alloc_two_gids = || -> Result<(u64, u64), TransportError> {
            if next_gid.saturating_add(2) > gid_end {
                let (s, e) = fetch_gid_group()?;
                next_gid = s;
                gid_end = e;
            }
            let g0 = next_gid.wrapping_add(1);
            let g1 = next_gid.wrapping_add(2);
            next_gid = next_gid.wrapping_add(2);
            Ok((g0, g1))
        };

        let mut nq_raw = [0u8; core::mem::size_of::<NotificationQueueData>()];
        let _ = client.call_method(
            SEL_CREATE_NOTIFICATION_QUEUE,
            "sel 16 s_create_notificationqueue",
            &[64, 0x28],
            &[],
            &mut nq_raw,
        )?;
        let ring_cpu_va = u64::from_le_bytes([
            nq_raw[0], nq_raw[1], nq_raw[2], nq_raw[3], nq_raw[4], nq_raw[5], nq_raw[6], nq_raw[7],
        ]);
        let nq_id = u32::from_le_bytes([nq_raw[8], nq_raw[9], nq_raw[10], nq_raw[11]]);

        let q_args = NewCommandQueueArgs::new("fabiMacPTX-d2-ptx", 2);
        let mut q_in = [0u8; core::mem::size_of::<NewCommandQueueArgs>()];
        q_in[..1024].copy_from_slice(&q_args.name);
        q_in[0x400..0x404].copy_from_slice(&q_args.priority_or_qos.to_le_bytes());
        let mut q_out = [0u8; core::mem::size_of::<NewCommandQueueOut>()];
        let _ = client.call_method(
            SEL_NEW_COMMAND_QUEUE,
            "sel 7 s_new_command_queue",
            &[],
            &q_in,
            &mut q_out,
        )?;
        let queue_id = u32::from_le_bytes([q_out[0], q_out[1], q_out[2], q_out[3]]);
        let _ = client.call_method(
            SEL_SET_NOTIFICATION_QUEUE,
            "sel 28 s_set_notification_queue",
            &[u64::from(queue_id), u64::from(nq_id)],
            &[],
            &mut [],
        )?;

        let create_shmem = |ty: u64, op: &'static str| -> Result<DeviceShmemData, TransportError> {
            let mut raw = [0u8; core::mem::size_of::<DeviceShmemData>()];
            let _ = client.call_method(SEL_CREATE_SHMEM, op, &[CTRL_BYTES, ty], &[], &mut raw)?;
            Ok(DeviceShmemData {
                shmem_cpu_va: u64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]),
                shmem_length: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                shmem_id: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            })
        };
        let seg_shmems = [
            create_shmem(0, "sel 14 seg_list shmem 0")?,
            create_shmem(0, "sel 14 seg_list shmem 1")?,
            create_shmem(0, "sel 14 seg_list shmem 2")?,
            create_shmem(0, "sel 14 seg_list shmem 3")?,
        ];
        let cmd_shmem = create_shmem(1, "sel 14 cmd_buf shmem")?;

        // 2. Seven GPU resources: X, Y (272 KiB Pool 5), uniform, cdm, aux (Pool 5) + code,
        //    pipeline (16 KiB Pool 1).
        let alloc = |op: &'static str,
                     args: NewResourceArgs|
         -> Result<NewResourceReturnData, TransportError> {
            let in_bytes = args.to_bytes();
            let mut out_bytes = [0u8; core::mem::size_of::<NewResourceReturnData>()];
            let _ = client.call_method(SEL_NEW_RESOURCE, op, &[], &in_bytes, &mut out_bytes)?;
            let res = NewResourceReturnData::from_bytes(&out_bytes);
            super::check_resource_extent(op, args.allocation_size, &res)?;
            Ok(res)
        };
        let res_x = alloc("sel 9 buf_x", NewResourceArgs::data_buffer(DATA_BYTES))?;
        let res_y = alloc("sel 9 buf_y", NewResourceArgs::data_buffer(DATA_BYTES))?;
        let res_uniform = alloc("sel 9 uniform", NewResourceArgs::data_buffer(CTRL_BYTES))?;
        let res_cdm = alloc("sel 9 cdm_stream", NewResourceArgs::data_buffer(CTRL_BYTES))?;
        let res_aux = alloc(
            "sel 9 aux_buf",
            NewResourceArgs::data_buffer(G13_STATE_BYTES),
        )?;
        let res_code = alloc("sel 9 usc_code", NewResourceArgs::usc_code_heap(CTRL_BYTES))?;
        let res_pipeline = alloc("sel 9 pipeline", NewResourceArgs::pipeline_heap(CTRL_BYTES))?;

        let shader_pc_offset = u32::try_from(res_code.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("code offset > u32".to_owned()))?;
        let pipeline_offset = u32::try_from(res_pipeline.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("pipeline offset > u32".to_owned()))?;

        // 3. Compile real NVIDIA PTX `saxpy` end-to-end (`PTX -> KIR -> O2 -> Silicon G13`) and
        //    assemble the 256-byte shared-memory reverse kernel.
        let t_compile = Instant::now();
        let lowered_saxpy = compile_ptx_to_silicon(
            SAXPY_PTX,
            LowerConfig {
                uniform_gpu_va: res_uniform.gpu_va,
                shader_pc_offset,
                ..LowerConfig::default()
            },
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        let ptx_compile_us = t_compile.elapsed().as_micros() as u64;

        const SHARED_SLOT_OFF: u32 = 0x100;
        let shared_rev =
            assemble_silicon_shared_reverse(res_uniform.gpu_va, shader_pc_offset + SHARED_SLOT_OFF)
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        let cdm_small = encode_silicon_single_dispatch(
            pipeline_offset,
            [SMALL_THREADS as u32, 1, 1],
            [TG_X, 1, 1],
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        let cdm_shared = encode_silicon_single_dispatch(
            pipeline_offset + SHARED_SLOT_OFF,
            [SMALL_THREADS as u32, 1, 1],
            [TG_X, 1, 1],
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        let cdm_large =
            encode_silicon_single_dispatch(pipeline_offset, [BW_ELEMS as u32, 1, 1], [TG_X, 1, 1])
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        let bindings = [
            ResourceBinding {
                res_id: res_x.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_y.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RW,
            },
            ResourceBinding {
                res_id: res_uniform.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_cdm.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_aux.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RW,
            },
            ResourceBinding {
                res_id: res_code.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_pipeline.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
        ];

        let hw_hdr = HardwareKernelCommandHeader::default();
        let compute_cmd = compute_command(&s1, res_cdm.gpu_va, res_aux.gpu_va)?;

        let owned = [
            MemoryRange {
                res_id: res_x.resource_id,
                gpu_va: res_x.gpu_va,
                size: DATA_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_y.resource_id,
                gpu_va: res_y.gpu_va,
                size: DATA_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_uniform.resource_id,
                gpu_va: res_uniform.gpu_va,
                size: CTRL_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_cdm.resource_id,
                gpu_va: res_cdm.gpu_va,
                size: CTRL_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_aux.resource_id,
                gpu_va: res_aux.gpu_va,
                size: G13_STATE_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_code.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_code.gpu_va,
                size: CTRL_BYTES,
                is_code_heap: true,
            },
            MemoryRange {
                res_id: res_pipeline.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_pipeline.gpu_va,
                size: CTRL_BYTES,
                is_code_heap: false,
            },
        ];

        // 4. Mandatory offline pre-submit verification of BOTH kernels & CDM streams.
        let verify_seg = BuiltSegmentList::build(
            initial_seg_gid,
            0,
            CMD_TOTAL_BYTES,
            CTRL_BYTES as u32,
            &bindings,
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        for (shader, cdm) in [
            (&lowered_saxpy.binary, &cdm_small),
            (&lowered_saxpy.binary, &cdm_large),
            (&shared_rev, &cdm_shared),
        ] {
            verify_silicon_compute_submission(
                &hw_hdr,
                &compute_cmd,
                &verify_seg,
                &owned,
                shader,
                cdm,
                POOL1_USC_EXEC_BASE,
                res_y.gpu_va,
            )
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        }

        // Write static cmd_buf and zero aux.
        let mut cmd_buf = [0u8; CMD_TOTAL_BYTES as usize];
        let k_hdr = KernelCommandHeader {
            cmd_type: SEG_CMD_TYPE_AGX_HW,
            cmd_size: CMD_TOTAL_BYTES,
        };
        cmd_buf[0x000..0x008].copy_from_slice(&k_hdr.to_bytes());
        cmd_buf[0x008..0x0c8].copy_from_slice(&hw_hdr.to_bytes());
        cmd_buf[0x0c8..0x338].copy_from_slice(&compute_cmd.to_bytes());
        for (va, cap, data) in [
            (cmd_shmem.shmem_cpu_va, CTRL_LEN, cmd_buf.as_slice()),
            (seg_shmems[0].shmem_cpu_va, CTRL_LEN, &[][..]),
            (seg_shmems[1].shmem_cpu_va, CTRL_LEN, &[][..]),
            (seg_shmems[2].shmem_cpu_va, CTRL_LEN, &[][..]),
            (seg_shmems[3].shmem_cpu_va, CTRL_LEN, &[][..]),
            (res_aux.cpu_va, G13_STATE_BYTES as usize, &[][..]),
        ] {
            // SAFETY: Each `(va, cap)` is a live writable mapping owned by
            // `client`.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }

        let mut token_seq: u64 = 0x4444_0000;
        let mut seg_slot: usize = 0;
        let mut dispatch_idx: u32 = 0;
        let mut submit_and_wait = || -> Result<u64, TransportError> {
            dispatch_idx += 1;
            let cur_seg = seg_shmems[seg_slot];
            seg_slot = (seg_slot + 1) % seg_shmems.len();
            let (list_gid, seg_gid) = alloc_two_gids()?;
            let seg =
                BuiltSegmentList::build(seg_gid, 0, CMD_TOTAL_BYTES, CTRL_BYTES as u32, &bindings)
                    .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            let mut seg_buf = [0u8; 0x100];
            let seg_len = seg
                .encode_into(list_gid, &mut seg_buf)
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            // SAFETY: `cur_seg.shmem_cpu_va` is a pre-zeroed live mapping from our 4-slot ring and
            // no GPU job is in flight; writing only the `seg_len`-byte prefix avoids re-zeroing
            // 16 KiB per launch.
            unsafe {
                write_mapped_prefix(cur_seg.shmem_cpu_va, CTRL_LEN, &seg_buf[..seg_len])?;
            }
            fence(Ordering::Release);

            token_seq += 2;
            let sched_tok = token_seq - 1;
            let comp_tok = token_seq;
            let submit_args = SubmitCommandBufferArgs {
                cmd_buf_shmem_id: cmd_shmem.shmem_id,
                seg_list_shmem_id: cur_seg.shmem_id,
                aux_shmem_id: 0,
                scheduled_notify_token: sched_tok,
                completed_notify_token: comp_tok,
                ..SubmitCommandBufferArgs::default()
            };
            let submit_raw = submit_args.to_bytes();
            let mut trap_out_status: u32 = 0xffff_ffff;
            let args_ptr = submit_raw.as_ptr() as usize;
            let status_ptr = (&mut trap_out_status as *mut u32) as usize;
            // SAFETY: `client.conn` is open; `submit_raw` is 64 B and `trap_out_status` is 4 B.
            let kr = unsafe {
                IOConnectTrap4(
                    client.conn,
                    TRAP_SUBMIT_COMMAND_BUFFER,
                    queue_id as usize,
                    submit_raw.len(),
                    args_ptr,
                    status_ptr,
                )
            };
            if kr != 0 {
                return Err(TransportError::IoKitFailed {
                    op: "trap 0 t_submit_command_buffer",
                    kern_return: kr,
                });
            }
            if trap_out_status != 0 {
                return Err(TransportError::TrapStatusFailed(trap_out_status));
            }
            // SAFETY: `ring_cpu_va` is the live `IOSharedDataQueue` mapping.
            let (_sched, entry) = unsafe {
                poll_notification_ring(
                    ring_cpu_va,
                    sched_tok,
                    comp_tok,
                    Duration::from_secs(2),
                    Duration::ZERO,
                )
            }?;
            if entry.status != 0 {
                return Err(TransportError::CompletionUncertain(format!(
                    "dispatch #{dispatch_idx} non-zero status {:#x} (x={:#x} y={:#x} u={:#x} cdm={:#x} aux={:#x})",
                    entry.status,
                    res_x.gpu_va,
                    res_y.gpu_va,
                    res_uniform.gpu_va,
                    res_cdm.gpu_va,
                    res_aux.gpu_va,
                )));
            }
            fence(Ordering::Acquire);
            Ok(entry.timestamp_1_ns.saturating_sub(entry.timestamp_0_ns))
        };

        let build_saxpy_uniforms = |n_elem: u32, alpha: f32| -> Result<Vec<u8>, TransportError> {
            if lowered_saxpy.param_offsets.len() < 4 {
                return Err(TransportError::PreSubmitRejected(
                    "saxpy expected 4 params".to_owned(),
                ));
            }
            let total_bytes = usize::from(lowered_saxpy.uniform_regs) * 4;
            let mut buf = vec![0u8; total_bytes];
            let put_u32 = |b: &mut [u8], off: u64, v: u32| {
                let o = off as usize;
                b[o..o + 4].copy_from_slice(&v.to_le_bytes());
            };
            let put_u64 = |b: &mut [u8], off: u64, v: u64| {
                let o = off as usize;
                b[o..o + 8].copy_from_slice(&v.to_le_bytes());
            };
            put_u32(&mut buf, lowered_saxpy.param_offsets[0], n_elem);
            put_u32(&mut buf, lowered_saxpy.param_offsets[1], alpha.to_bits());
            put_u64(&mut buf, lowered_saxpy.param_offsets[2], res_x.gpu_va);
            put_u64(&mut buf, lowered_saxpy.param_offsets[3], res_y.gpu_va);
            let nb = u64::from(lowered_saxpy.ntid_uniform_base) * 4;
            put_u32(&mut buf, nb, TG_X);
            put_u32(&mut buf, nb + 4, 1);
            put_u32(&mut buf, nb + 8, 1);
            Ok(buf)
        };

        let verify_y = |phase: &'static str,
                        expected: &[f32]|
         -> Result<[u32; 4], TransportError> {
            let elem_bytes = expected.len() * 4;
            let mut raw = vec![0u8; elem_bytes + 16];
            // SAFETY: `res_y.cpu_va` is a live `DATA_LEN`-byte mapping and GPU finished.
            unsafe {
                read_mapped_bytes(res_y.cpu_va, &mut raw)?;
            }
            for (i, &exp) in expected.iter().enumerate() {
                let got_bits = u32::from_le_bytes([
                    raw[i * 4],
                    raw[i * 4 + 1],
                    raw[i * 4 + 2],
                    raw[i * 4 + 3],
                ]);
                let exp_bits = exp.to_bits();
                if got_bits != exp_bits {
                    return Err(TransportError::VectorMismatch {
                        phase,
                        index: i,
                        expected_bits: exp_bits,
                        got_bits,
                    });
                }
            }
            let mut guards = [0u32; 4];
            for (g, slot) in guards.iter_mut().enumerate() {
                let off = elem_bytes + g * 4;
                *slot = u32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
                if *slot != GUARD_WORD {
                    return Err(TransportError::VectorMismatch {
                        phase,
                        index: expected.len() + g,
                        expected_bits: GUARD_WORD,
                        got_bits: *slot,
                    });
                }
            }
            Ok(guards)
        };

        // =====================================================================
        // Phase D2-A: PTX -> KIR -> O2 -> Silicon G13 `saxpy` with SIMD tail
        // predication (`n = 1000` active threads out of `1024` launched).
        // =====================================================================
        let alpha = 2.5f32;
        let mut x_small = vec![0u8; SMALL_THREADS * 4];
        let mut y_small_init = vec![0u8; SMALL_THREADS * 4 + 16];
        let mut expected_saxpy = vec![0.0f32; SMALL_THREADS];
        for i in 0..SMALL_THREADS {
            let xv = (i as f32) * 0.5;
            let yv = 1.25f32;
            x_small[i * 4..i * 4 + 4].copy_from_slice(&xv.to_le_bytes());
            y_small_init[i * 4..i * 4 + 4].copy_from_slice(&yv.to_le_bytes());
            expected_saxpy[i] = if i < SMALL_ACTIVE {
                alpha.mul_add(xv, yv)
            } else {
                yv // Must stay untouched for predicated-off tail lanes 1000..1024!
            };
        }
        for g in 0..4 {
            let off = SMALL_THREADS * 4 + g * 4;
            y_small_init[off..off + 4].copy_from_slice(&GUARD_WORD.to_le_bytes());
        }
        let mut code_blob = vec![0u8; SHARED_SLOT_OFF as usize + shared_rev.code.len()];
        code_blob[..lowered_saxpy.binary.code.len()].copy_from_slice(&lowered_saxpy.binary.code);
        code_blob[SHARED_SLOT_OFF as usize..].copy_from_slice(&shared_rev.code);

        let mut pipe_blob = vec![0u8; SHARED_SLOT_OFF as usize + shared_rev.usc_descriptor.len()];
        pipe_blob[..lowered_saxpy.binary.usc_descriptor.len()]
            .copy_from_slice(&lowered_saxpy.binary.usc_descriptor);
        pipe_blob[SHARED_SLOT_OFF as usize..].copy_from_slice(&shared_rev.usc_descriptor);

        let saxpy_u_small = build_saxpy_uniforms(SMALL_ACTIVE as u32, alpha)?;
        for (va, cap, data) in [
            (res_x.cpu_va, DATA_LEN, x_small.as_slice()),
            (res_y.cpu_va, DATA_LEN, y_small_init.as_slice()),
            (res_uniform.cpu_va, CTRL_LEN, saxpy_u_small.as_slice()),
            (res_cdm.cpu_va, CTRL_LEN, cdm_small.as_slice()),
            (res_code.cpu_va, CTRL_LEN, code_blob.as_slice()),
            (res_pipeline.cpu_va, CTRL_LEN, pipe_blob.as_slice()),
        ] {
            // SAFETY: All mapped buffers are live writable allocations owned by `client`.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }

        let saxpy_gpu_ns = match submit_and_wait() {
            Ok(ns) => ns,
            Err(e) => {
                std::mem::forget(client);
                return Err(e);
            }
        };
        let _ = verify_y("D2-A PTX saxpy (n=1000/1024)", &expected_saxpy)?;

        // =====================================================================
        // Phase D2-B: Threadgroup shared memory (`256 B`) cross-SIMDgroup
        // reverse (`64` threads/TG = 2 SIMD-groups of 32 threads).
        // =====================================================================
        let mut sh_in = vec![0u8; SMALL_THREADS * 4];
        let mut sh_out_init = vec![0u8; SMALL_THREADS * 4 + 16];
        let mut expected_sh = vec![0.0f32; SMALL_THREADS];
        for tg in 0..(SMALL_THREADS / 64) {
            for t in 0..64 {
                let idx = tg * 64 + t;
                let val = (idx as f32) + 10.5;
                sh_in[idx * 4..idx * 4 + 4].copy_from_slice(&val.to_le_bytes());
                sh_out_init[idx * 4..idx * 4 + 4].copy_from_slice(&0x1122_3344u32.to_le_bytes());
                let rev_idx = tg * 64 + (63 - t);
                expected_sh[rev_idx] = val;
            }
        }
        for g in 0..4 {
            let off = SMALL_THREADS * 4 + g * 4;
            sh_out_init[off..off + 4].copy_from_slice(&GUARD_WORD.to_le_bytes());
        }
        let mut sh_uniform = [0u8; 16];
        sh_uniform[0..8].copy_from_slice(&res_x.gpu_va.to_le_bytes());
        sh_uniform[8..16].copy_from_slice(&res_y.gpu_va.to_le_bytes());
        for (va, cap, data) in [
            (res_x.cpu_va, DATA_LEN, sh_in.as_slice()),
            (res_y.cpu_va, DATA_LEN, sh_out_init.as_slice()),
            (res_uniform.cpu_va, CTRL_LEN, sh_uniform.as_slice()),
            (res_cdm.cpu_va, CTRL_LEN, cdm_shared.as_slice()),
        ] {
            // SAFETY: All mapped buffers are live writable allocations and prior job completed.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }

        let shared_rev_gpu_ns = match submit_and_wait() {
            Ok(ns) => ns,
            Err(e) => {
                std::mem::forget(client);
                return Err(e);
            }
        };
        let _ = verify_y("D2-B shared-memory reverse (256 B)", &expected_sh)?;

        // =====================================================================
        // Phase D2-C: Direct IOGPU latency (`N=1000`, 32 runs) & throughput
        // (`N=65536`, 32 runs) micro-benchmarks with PTX-compiled `saxpy`.
        // =====================================================================
        for (va, cap, data) in [
            (res_x.cpu_va, DATA_LEN, x_small.as_slice()),
            (res_y.cpu_va, DATA_LEN, y_small_init.as_slice()),
            (res_uniform.cpu_va, CTRL_LEN, saxpy_u_small.as_slice()),
            (res_cdm.cpu_va, CTRL_LEN, cdm_small.as_slice()),
        ] {
            // SAFETY: All mapped buffers are live writable allocations and prior job completed.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }

        let mut lat_gpu = Vec::with_capacity(LAT_ITERS as usize);
        let mut lat_wall = Vec::with_capacity(LAT_ITERS as usize);
        for _ in 0..LAT_ITERS {
            let t0 = Instant::now();
            let ns = match submit_and_wait() {
                Ok(v) => v,
                Err(e) => {
                    std::mem::forget(client);
                    return Err(e);
                }
            };
            lat_wall.push(t0.elapsed().as_micros() as u64);
            lat_gpu.push(ns);
        }

        // Large 65,536-element (256 KiB per buffer) saxpy throughput benchmark + exact check.
        let mut x_big = vec![0u8; BW_ELEMS * 4];
        let mut y_big_init = vec![0u8; BW_ELEMS * 4 + 16];
        let mut expected_big = vec![0.0f32; BW_ELEMS];
        let alpha_bw = 1.0f32; // y += 1.0 * x repeated BW_ITERS times => exact integer sums!
        for i in 0..BW_ELEMS {
            let xv = ((i % 256) as f32) * 0.25;
            let yv = 1.0f32;
            x_big[i * 4..i * 4 + 4].copy_from_slice(&xv.to_le_bytes());
            y_big_init[i * 4..i * 4 + 4].copy_from_slice(&yv.to_le_bytes());
            expected_big[i] = yv + (BW_ITERS as f32) * xv;
        }
        for g in 0..4 {
            let off = BW_ELEMS * 4 + g * 4;
            y_big_init[off..off + 4].copy_from_slice(&GUARD_WORD.to_le_bytes());
        }
        let saxpy_u_big = build_saxpy_uniforms(BW_ELEMS as u32, alpha_bw)?;
        for (va, cap, data) in [
            (res_x.cpu_va, DATA_LEN, x_big.as_slice()),
            (res_y.cpu_va, DATA_LEN, y_big_init.as_slice()),
            (res_uniform.cpu_va, CTRL_LEN, saxpy_u_big.as_slice()),
            (res_cdm.cpu_va, CTRL_LEN, cdm_large.as_slice()),
        ] {
            // SAFETY: All mapped buffers are live writable allocations and prior job completed.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }

        let mut bw_gpu = Vec::with_capacity(BW_ITERS as usize);
        for _ in 0..BW_ITERS {
            let ns = match submit_and_wait() {
                Ok(v) => v,
                Err(e) => {
                    std::mem::forget(client);
                    return Err(e);
                }
            };
            bw_gpu.push(ns);
        }
        let last_guards = verify_y("D2-C PTX saxpy 65536 x 32", &expected_big)?;

        // Clean kernel-order teardown.
        let del_q = client.call_method(
            SEL_DELETE_COMMAND_QUEUE,
            "sel 8 s_delete_command_queue",
            &[u64::from(queue_id)],
            &[],
            &mut [],
        );
        let del_nq = client.call_method(
            SEL_DESTROY_NOTIFICATION_QUEUE,
            "sel 17 s_destroy_notificationqueue",
            &[u64::from(nq_id)],
            &[],
            &mut [],
        );
        let del_cmd = client.call_method(
            SEL_DESTROY_SHMEM,
            "sel 15 cmd_buf shmem",
            &[u64::from(cmd_shmem.shmem_id)],
            &[],
            &mut [],
        );
        let mut del_seg: Result<usize, TransportError> = Ok(0);
        for sh in seg_shmems {
            if let Err(e) = client.call_method(
                SEL_DESTROY_SHMEM,
                "sel 15 seg_list shmem",
                &[u64::from(sh.shmem_id)],
                &[],
                &mut [],
            ) && del_seg.is_ok()
            {
                del_seg = Err(e);
            }
        }
        let mut del_res_err: Option<TransportError> = None;
        for id in [
            res_pipeline.resource_id,
            res_code.resource_id,
            res_aux.resource_id,
            res_cdm.resource_id,
            res_uniform.resource_id,
            res_y.resource_id,
            res_x.resource_id,
        ] {
            if let Err(e) = client.call_method(
                SEL_DELETE_RESOURCE,
                "sel 10 s_delete_resource",
                &[u64::from(id)],
                &[],
                &mut [],
            ) && del_res_err.is_none()
            {
                del_res_err = Some(e);
            }
        }
        drop(client);

        let _ = del_q?;
        let _ = del_nq?;
        let _ = del_cmd?;
        let _ = del_seg?;
        if let Some(e) = del_res_err {
            return Err(e);
        }

        let (post_rc, _) = read_gpu_health()?;
        if post_rc != s1.pre_recovery_count {
            return Err(TransportError::RecoveryCountChanged {
                before: s1.pre_recovery_count,
                after: post_rc,
            });
        }

        lat_gpu.sort_unstable();
        lat_wall.sort_unstable();
        bw_gpu.sort_unstable();

        Ok(super::D2Report {
            device_name: s1.device_name,
            ptx_compile_us,
            saxpy_code_bytes: lowered_saxpy.binary.code.len(),
            saxpy_gprs: lowered_saxpy.binary.report.gpr_count,
            saxpy_n_active: SMALL_ACTIVE,
            saxpy_n_threads: SMALL_THREADS,
            saxpy_gpu_ns,
            shared_rev_bytes: 256,
            shared_rev_gpu_ns,
            lat_iters: LAT_ITERS,
            lat_min_gpu_ns: lat_gpu.first().copied().unwrap_or(0),
            lat_median_gpu_ns: lat_gpu.get(lat_gpu.len() / 2).copied().unwrap_or(0),
            lat_max_gpu_ns: lat_gpu.last().copied().unwrap_or(0),
            lat_median_wall_us: lat_wall.get(lat_wall.len() / 2).copied().unwrap_or(0),
            bw_elems: BW_ELEMS,
            bw_iters: BW_ITERS,
            bw_min_gpu_ns: bw_gpu.first().copied().unwrap_or(0),
            bw_median_gpu_ns: bw_gpu.get(bw_gpu.len() / 2).copied().unwrap_or(0),
            guard_words: last_guards,
            pre_recovery_count: s1.pre_recovery_count,
            post_recovery_count: post_rc,
        })
    }

    #[cfg(feature = "live-iogpu-s3")]
    pub(super) fn run_live_kir_batch_inner(
        global_init: &[u8],
        kernels: &[super::LiveKernelInput],
        timed_iters: u32,
        session: Option<super::Session<'_>>,
        verify: &dyn Fn(usize, &[u8]) -> bool,
    ) -> Result<super::LiveBatchReport, TransportError> {
        use std::sync::atomic::{Ordering, fence};
        use std::time::{Duration, Instant};

        use crate::builder::{
            BuiltSegmentList, MemoryRange, ResourceBinding, verify_silicon_binary_submission,
        };
        use crate::wire::{
            DeviceShmemData, GidGroupOut, HardwareKernelCommandHeader, KernelCommandHeader,
            NewCommandQueueArgs, NewCommandQueueOut, NewResourceArgs, NewResourceReturnData,
            NotificationQueueData, POOL1_USC_EXEC_BASE, RESOURCE_FLAG_COMPUTE_RO,
            RESOURCE_FLAG_COMPUTE_RW, SEG_CMD_TYPE_AGX_HW, SEL_CREATE_NOTIFICATION_QUEUE,
            SEL_CREATE_SHMEM, SEL_DELETE_COMMAND_QUEUE, SEL_DELETE_RESOURCE,
            SEL_DESTROY_NOTIFICATION_QUEUE, SEL_DESTROY_SHMEM, SEL_GET_NEXT_GID_GROUP,
            SEL_NEW_COMMAND_QUEUE, SEL_NEW_RESOURCE, SEL_SET_NOTIFICATION_QUEUE,
            SubmitCommandBufferArgs, TRAP_SUBMIT_COMMAND_BUFFER,
        };

        const CTRL_BYTES: u64 = 0x4000;
        const CTRL_LEN: usize = 0x4000;
        let heap = super::ShaderHeap::plan(kernels.iter().map(|k| k.binary.code.len()))?;
        let code_bytes = u64::from(heap.bytes);
        const PIPE_STRIDE: u32 = 0x100;
        const CMD_TOTAL_BYTES: u32 = 0x08 + 0xc0 + 0x270; // 0x338
        const GUARD_WORD: u32 = 0x5566_7788;

        if kernels.is_empty() || kernels.len() > super::MAX_LIVE_BATCH_KERNELS {
            return Err(TransportError::PreSubmitRejected(format!(
                "live batch expects 1..={} kernels, got {}",
                super::MAX_LIVE_BATCH_KERNELS,
                kernels.len()
            )));
        }
        let iters = timed_iters.clamp(1, 128);
        for k in kernels {
            super::validate_uniform_offsets(
                &k.uniform_template,
                &k.rebase_offsets,
                global_init.len(),
            )?;
            if k.uniform_template.len() > CTRL_LEN {
                return Err(TransportError::PreSubmitRejected(format!(
                    "kernel `{}` uniform {} B exceeds {CTRL_LEN} B",
                    k.id,
                    k.uniform_template.len()
                )));
            }
        }

        let prefix = match session {
            #[cfg(feature = "session-registry")]
            Some(super::Session::Resident(_, bytes)) => bytes,
            _ => 0usize,
        };
        let (input_init, output_init) = global_init.split_at(prefix);
        let global_with_guards_len = output_init.len().checked_add(16).ok_or_else(|| {
            TransportError::PreSubmitRejected("global buffer overflow".to_owned())
        })?;
        let stride = global_with_guards_len
            .max(CTRL_LEN)
            .checked_next_multiple_of(0x4000)
            .ok_or_else(|| {
                TransportError::PreSubmitRejected("aligned arena size overflow".into())
            })?;
        let width = match session {
            #[cfg(feature = "session-registry")]
            Some(super::Session::Resident(resident, _)) => resident.width(),
            _ => 1,
        };
        let data_len = stride
            .checked_mul(width)
            .filter(|n| width == 1 || *n <= 256 << 20)
            .ok_or_else(|| {
                TransportError::PreSubmitRejected("native arena exceeds 256 MiB".into())
            })?;
        let data_bytes = data_len as u64;
        let input_len = prefix
            .checked_add(16)
            .and_then(|n| n.checked_next_multiple_of(CTRL_LEN))
            .ok_or_else(|| TransportError::PreSubmitRejected("input allocation overflow".into()))?;

        let stream = match session {
            Some(super::Session::Upload(stream)) => Some(stream),
            _ => None,
        };
        #[cfg(feature = "session-registry")]
        let registry = matches!(session, Some(super::Session::Resident(..)))
            || stream.is_some_and(|s| s.registry_health);
        #[cfg(feature = "session-registry")]
        let s1 = if registry {
            session_probe(&crate::registry::Health::new()?)?
        } else {
            run_s1_inner(Stage::S3)?
        };
        #[cfg(not(feature = "session-registry"))]
        let s1 = run_s1_inner(Stage::S3)?;
        if width > 1 && s1.hw_model != "Mac13,2" {
            return Err(TransportError::PreSubmitRejected(
                "native batches require the reviewed Mac13,2 profile".into(),
            ));
        }
        let client = UserClient::open_agx()?;

        // 1. GID pool, notification ring, command queue, 4-slot seg_shmem ring, and cmd_shmem.
        let fetch_gid_group = || -> Result<(u64, u64), TransportError> {
            let mut gid_raw = [0u8; core::mem::size_of::<GidGroupOut>()];
            let _ = client.call_method(
                SEL_GET_NEXT_GID_GROUP,
                "sel 6 s_get_next_gid_group",
                &[],
                &[],
                &mut gid_raw,
            )?;
            let start = u64::from_le_bytes([
                gid_raw[0], gid_raw[1], gid_raw[2], gid_raw[3], gid_raw[4], gid_raw[5], gid_raw[6],
                gid_raw[7],
            ]);
            let end = u64::from_le_bytes([
                gid_raw[8],
                gid_raw[9],
                gid_raw[10],
                gid_raw[11],
                gid_raw[12],
                gid_raw[13],
                gid_raw[14],
                gid_raw[15],
            ]);
            Ok((start, end))
        };
        let (mut next_gid, mut gid_end) = fetch_gid_group()?;
        let initial_seg_gid = next_gid.wrapping_add(2);
        let mut alloc_two_gids = || -> Result<(u64, u64), TransportError> {
            if next_gid.saturating_add(2) > gid_end {
                let (s, e) = fetch_gid_group()?;
                next_gid = s;
                gid_end = e;
            }
            let g0 = next_gid.wrapping_add(1);
            let g1 = next_gid.wrapping_add(2);
            next_gid = next_gid.wrapping_add(2);
            Ok((g0, g1))
        };

        let mut nq_raw = [0u8; core::mem::size_of::<NotificationQueueData>()];
        let _ = client.call_method(
            SEL_CREATE_NOTIFICATION_QUEUE,
            "sel 16 s_create_notificationqueue",
            &[64, 0x28],
            &[],
            &mut nq_raw,
        )?;
        let ring_cpu_va = u64::from_le_bytes([
            nq_raw[0], nq_raw[1], nq_raw[2], nq_raw[3], nq_raw[4], nq_raw[5], nq_raw[6], nq_raw[7],
        ]);
        let nq_id = u32::from_le_bytes([nq_raw[8], nq_raw[9], nq_raw[10], nq_raw[11]]);

        let q_args = NewCommandQueueArgs::new("fabiMacPTX-live-kir", 2);
        let mut q_in = [0u8; core::mem::size_of::<NewCommandQueueArgs>()];
        q_in[..1024].copy_from_slice(&q_args.name);
        q_in[0x400..0x404].copy_from_slice(&q_args.priority_or_qos.to_le_bytes());
        let mut q_out = [0u8; core::mem::size_of::<NewCommandQueueOut>()];
        let _ = client.call_method(
            SEL_NEW_COMMAND_QUEUE,
            "sel 7 s_new_command_queue",
            &[],
            &q_in,
            &mut q_out,
        )?;
        let queue_id = u32::from_le_bytes([q_out[0], q_out[1], q_out[2], q_out[3]]);
        let _ = client.call_method(
            SEL_SET_NOTIFICATION_QUEUE,
            "sel 28 s_set_notification_queue",
            &[u64::from(queue_id), u64::from(nq_id)],
            &[],
            &mut [],
        )?;

        let create_shmem = |ty: u64, op: &'static str| -> Result<DeviceShmemData, TransportError> {
            let mut raw = [0u8; core::mem::size_of::<DeviceShmemData>()];
            let _ = client.call_method(SEL_CREATE_SHMEM, op, &[CTRL_BYTES, ty], &[], &mut raw)?;
            Ok(DeviceShmemData {
                shmem_cpu_va: u64::from_le_bytes([
                    raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
                ]),
                shmem_length: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
                shmem_id: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            })
        };
        let seg_shmems = [
            create_shmem(0, "sel 14 seg_list shmem 0")?,
            create_shmem(0, "sel 14 seg_list shmem 1")?,
            create_shmem(0, "sel 14 seg_list shmem 2")?,
            create_shmem(0, "sel 14 seg_list shmem 3")?,
        ];
        let cmd_shmem = create_shmem(1, "sel 14 cmd_buf shmem")?;
        for sh in seg_shmems.iter().chain([&cmd_shmem]) {
            if sh.shmem_cpu_va == 0 || u64::from(sh.shmem_length) < CTRL_BYTES {
                return Err(TransportError::PreSubmitRejected(format!(
                    "invalid command mapping id={} size={}",
                    sh.shmem_id, sh.shmem_length
                )));
            }
        }

        // 2. Six GPU resources: unified Pool 5 `global`, `uniform`, `cdm`, `aux` + Pool 1 `code`,
        //    `pipeline`.
        let alloc = |op: &'static str,
                     args: NewResourceArgs|
         -> Result<NewResourceReturnData, TransportError> {
            let in_bytes = args.to_bytes();
            let mut out_bytes = [0u8; core::mem::size_of::<NewResourceReturnData>()];
            let _ = client.call_method(SEL_NEW_RESOURCE, op, &[], &in_bytes, &mut out_bytes)?;
            let res = NewResourceReturnData::from_bytes(&out_bytes);
            super::check_resource_extent(op, args.allocation_size, &res)?;
            Ok(res)
        };
        let res_global = alloc("sel 9 global", NewResourceArgs::data_buffer(data_bytes))?;
        let res_inputs = if input_init.is_empty() {
            None
        } else {
            let inputs = alloc(
                "sel 9 resident inputs",
                NewResourceArgs::data_buffer(input_len as u64),
            )?;
            // check_resource_extent validated both end addresses.
            let overlaps = |i: u64, o: u64| i < o + data_bytes && o < i + input_len as u64;
            if inputs.resource_id == res_global.resource_id
                || overlaps(inputs.cpu_va, res_global.cpu_va)
                || overlaps(inputs.gpu_va, res_global.gpu_va)
            {
                return Err(TransportError::PreSubmitRejected(
                    "overlapping input and output resources".into(),
                ));
            }
            Some(inputs)
        };
        let res_uniform = alloc("sel 9 uniform", NewResourceArgs::data_buffer(CTRL_BYTES))?;
        let res_cdm = alloc("sel 9 cdm_stream", NewResourceArgs::data_buffer(CTRL_BYTES))?;
        let res_aux = alloc(
            "sel 9 aux_buf",
            NewResourceArgs::data_buffer(G13_STATE_BYTES),
        )?;
        let res_code = alloc("sel 9 usc_code", NewResourceArgs::usc_code_heap(code_bytes))?;
        let res_pipeline = alloc("sel 9 pipeline", NewResourceArgs::pipeline_heap(CTRL_BYTES))?;

        let base_code_off = u32::try_from(res_code.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("code offset > u32".to_owned()))?;
        heap.check_base(base_code_off)?;
        let base_pipe_off = u32::try_from(res_pipeline.gpu_va)
            .map_err(|_| TransportError::PreSubmitRejected("pipeline offset > u32".to_owned()))?;

        let mut bindings = vec![
            ResourceBinding {
                res_id: res_global.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RW,
            },
            ResourceBinding {
                res_id: res_uniform.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_cdm.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_aux.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RW,
            },
            ResourceBinding {
                res_id: res_code.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
            ResourceBinding {
                res_id: res_pipeline.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            },
        ];
        let hw_hdr = HardwareKernelCommandHeader::default();
        let mut compute_cmd = compute_command(&s1, res_cdm.gpu_va, res_aux.gpu_va)?;
        let mut owned = vec![
            MemoryRange {
                res_id: res_global.resource_id,
                gpu_va: res_global.gpu_va,
                size: data_bytes,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_uniform.resource_id,
                gpu_va: res_uniform.gpu_va,
                size: CTRL_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_cdm.resource_id,
                gpu_va: res_cdm.gpu_va,
                size: CTRL_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_aux.resource_id,
                gpu_va: res_aux.gpu_va,
                size: G13_STATE_BYTES,
                is_code_heap: false,
            },
            MemoryRange {
                res_id: res_code.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_code.gpu_va,
                size: code_bytes,
                is_code_heap: true,
            },
            MemoryRange {
                res_id: res_pipeline.resource_id,
                gpu_va: POOL1_USC_EXEC_BASE + res_pipeline.gpu_va,
                size: CTRL_BYTES,
                is_code_heap: false,
            },
        ];

        if let Some(inputs) = res_inputs {
            // Access declaration only. The worker must still compare the
            // entire input and check both sets of guards after every command.
            bindings.push(ResourceBinding {
                res_id: inputs.resource_id,
                flags: RESOURCE_FLAG_COMPUTE_RO,
            });
            owned.push(MemoryRange {
                res_id: inputs.resource_id,
                gpu_va: inputs.gpu_va,
                size: input_len as u64,
                is_code_heap: false,
            });
        }
        // 3. Re-encode USC descriptors, rebase uniforms, and run mandatory pre-submit verification
        //    on EVERY kernel in the batch before touching GPU memory.
        let verify_seg = BuiltSegmentList::build(
            initial_seg_gid,
            0,
            CMD_TOTAL_BYTES,
            CTRL_BYTES as u32,
            &bindings,
        )
        .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;

        let mut code_blob = vec![0u8; heap.bytes as usize];
        let mut pipe_blob;
        let mut prepared = Vec::with_capacity(kernels.len());
        if width > 1 {
            let ([job], Some(inputs)) = (kernels, res_inputs) else {
                return Err(TransportError::PreSubmitRejected(
                    "expected one split native kernel".into(),
                ));
            };
            let layout = super::native::Layout {
                count: width,
                stride,
                prefix,
                len: global_init.len(),
                inputs: inputs.gpu_va,
                output: res_global.gpu_va,
                uniforms: res_uniform.gpu_va,
                pipeline: base_pipe_off,
                shader: base_code_off,
            };
            let controls = layout.encode(job, &mut compute_cmd)?;
            layout.verify(job, &controls, &compute_cmd, &hw_hdr, &verify_seg, &owned)?;
            code_blob[..job.binary.code.len()].copy_from_slice(&job.binary.code);
            pipe_blob = controls.pipeline;
            prepared.push((job.id.clone(), controls.uniforms, controls.cdm));
        } else {
            pipe_blob = vec![0u8; kernels.len() * (PIPE_STRIDE as usize)];
            for (slot, k) in kernels.iter().enumerate() {
                let code_slot_off = heap.offsets[slot];
                let pipe_slot_off = (slot as u32) * PIPE_STRIDE;
                let (patched_bin, cdm) = k.prepare_slot(
                    res_uniform.gpu_va,
                    base_code_off.checked_add(code_slot_off).ok_or_else(|| {
                        TransportError::PreSubmitRejected("code slot overflow".into())
                    })?,
                    base_pipe_off.checked_add(pipe_slot_off).ok_or_else(|| {
                        TransportError::PreSubmitRejected("pipeline slot overflow".into())
                    })?,
                )?;
                let rebased_u = if let Some(inputs) = res_inputs {
                    super::rebase_partition(
                        &k.uniform_template,
                        prefix,
                        inputs.gpu_va,
                        res_global.gpu_va,
                    )?
                } else {
                    super::rebase_uniform_buffer(
                        &k.uniform_template,
                        &k.rebase_offsets,
                        res_global.gpu_va,
                    )?
                };
                verify_silicon_binary_submission(
                    &hw_hdr,
                    &compute_cmd,
                    &verify_seg,
                    &owned,
                    &patched_bin,
                    &cdm,
                    POOL1_USC_EXEC_BASE,
                    res_global.gpu_va,
                )
                .map_err(|e| TransportError::PreSubmitRejected(format!("{}: {e}", k.id)))?;

                let c_off = code_slot_off as usize;
                code_blob[c_off..c_off + patched_bin.code.len()].copy_from_slice(&patched_bin.code);
                let p_off = pipe_slot_off as usize;
                pipe_blob[p_off..p_off + patched_bin.usc_descriptor.len()]
                    .copy_from_slice(&patched_bin.usc_descriptor);
                prepared.push((k.id.clone(), rebased_u, cdm.to_vec()));
            }
        }

        // 4. Write static cmd_buf, pre-zeroed 4-slot seg_shmems, aux, code_blob, and pipe_blob.
        let mut cmd_buf = [0u8; CMD_TOTAL_BYTES as usize];
        let k_hdr = KernelCommandHeader {
            cmd_type: SEG_CMD_TYPE_AGX_HW,
            cmd_size: CMD_TOTAL_BYTES,
        };
        cmd_buf[0x000..0x008].copy_from_slice(&k_hdr.to_bytes());
        cmd_buf[0x008..0x0c8].copy_from_slice(&hw_hdr.to_bytes());
        cmd_buf[0x0c8..0x338].copy_from_slice(&compute_cmd.to_bytes());
        for (va, cap, data) in [
            (cmd_shmem.shmem_cpu_va, CTRL_LEN, cmd_buf.as_slice()),
            (seg_shmems[0].shmem_cpu_va, CTRL_LEN, &[][..]),
            (seg_shmems[1].shmem_cpu_va, CTRL_LEN, &[][..]),
            (seg_shmems[2].shmem_cpu_va, CTRL_LEN, &[][..]),
            (seg_shmems[3].shmem_cpu_va, CTRL_LEN, &[][..]),
            (res_aux.cpu_va, G13_STATE_BYTES as usize, &[][..]),
            (res_code.cpu_va, heap.bytes as usize, code_blob.as_slice()),
            (res_pipeline.cpu_va, CTRL_LEN, pipe_blob.as_slice()),
        ] {
            // SAFETY: Each `(va, cap)` is a live writable mapping owned by `client`.
            unsafe {
                zero_and_write_mapped(va, cap, data)?;
            }
        }

        let mut token_seq: u64 = 0x7777_0000;
        let mut seg_slot: usize = 0;
        let mut dispatch_idx: u32 = 0;
        #[cfg(feature = "session-registry")]
        let adaptive = matches!(session, Some(super::Session::Resident(s, _)) if s.large_mapped(global_init.len()));
        #[cfg(not(feature = "session-registry"))]
        let adaptive = false;
        let mut pause = Duration::ZERO;
        let mut submit_and_wait = |slot: usize| -> Result<(u64, u64), TransportError> {
            dispatch_idx += 1;
            let cur_seg = seg_shmems[seg_slot];
            seg_slot = (seg_slot + 1) % seg_shmems.len();
            let (list_gid, seg_gid) = alloc_two_gids()?;
            let seg =
                BuiltSegmentList::build(seg_gid, 0, CMD_TOTAL_BYTES, CTRL_BYTES as u32, &bindings)
                    .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            let mut seg_buf = [0u8; 0x100];
            let seg_len = seg
                .encode_into(list_gid, &mut seg_buf)
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            // SAFETY: `cur_seg.shmem_cpu_va` is pre-zeroed from our 4-slot ring and no job is
            // in flight on this slot.
            unsafe {
                write_mapped_prefix(cur_seg.shmem_cpu_va, CTRL_LEN, &seg_buf[..seg_len])?;
            }
            fence(Ordering::Release);

            token_seq += 2;
            let sched_tok = token_seq - 1;
            let comp_tok = token_seq;
            let submit_args = SubmitCommandBufferArgs {
                cmd_buf_shmem_id: cmd_shmem.shmem_id,
                seg_list_shmem_id: cur_seg.shmem_id,
                aux_shmem_id: 0,
                scheduled_notify_token: sched_tok,
                completed_notify_token: comp_tok,
                ..SubmitCommandBufferArgs::default()
            };
            let submit_raw = submit_args.to_bytes();
            let mut trap_out_status: u32 = 0xffff_ffff;
            let args_ptr = submit_raw.as_ptr() as usize;
            let status_ptr = (&mut trap_out_status as *mut u32) as usize;
            // SAFETY: `client.conn` is open; `submit_raw` is 64 B and `trap_out_status` is 4 B.
            let kr = unsafe {
                IOConnectTrap4(
                    client.conn,
                    TRAP_SUBMIT_COMMAND_BUFFER,
                    queue_id as usize,
                    submit_raw.len(),
                    args_ptr,
                    status_ptr,
                )
            };
            if kr != 0 {
                return Err(TransportError::IoKitFailed {
                    op: "trap 0 t_submit_command_buffer",
                    kern_return: kr,
                });
            }
            if trap_out_status != 0 {
                return Err(TransportError::TrapStatusFailed(trap_out_status));
            }
            let poll_start = adaptive.then(Instant::now);
            // SAFETY: `ring_cpu_va` is the live `IOSharedDataQueue` mapping.
            let (_sched, entry) = unsafe {
                poll_notification_ring(
                    ring_cpu_va,
                    sched_tok,
                    comp_tok,
                    Duration::from_secs(2),
                    pause,
                )
            }?;
            if let Some(start) = poll_start {
                pause = super::completion_pause(start.elapsed());
            }
            if entry.status != 0 {
                let k = &kernels[slot];
                let offsets: Vec<_> = k
                    .rebase_offsets
                    .iter()
                    .map(|&off| (off, super::uniform_offset(&k.uniform_template, off).ok()))
                    .collect();
                let mappings = [
                    res_global,
                    res_uniform,
                    res_cdm,
                    res_aux,
                    res_code,
                    res_pipeline,
                ]
                .map(|r| (r.resource_id, r.gpu_va, r.resident_size, r.gpu_mapping_size));
                return Err(TransportError::CompletionUncertain(format!(
                    "live batch dispatch #{dispatch_idx} status {:#x} queue={queue_id} segment={} token={comp_tok:#x} slot={slot} kernel={:?} code={:016x} grid={:?} block={:?} arena={} requested={data_bytes:#x} controls={CTRL_BYTES:#x} relocations(field,relative)={offsets:?} mappings(global,uniform,cdm,aux,code,pipe; id,va,resident,size)={mappings:#x?} recovery_before={}",
                    entry.status,
                    cur_seg.shmem_id,
                    k.id,
                    agx_codegen::fnv1a64(&k.binary.code),
                    k.grid,
                    k.block,
                    global_init.len(),
                    s1.pre_recovery_count
                )));
            }
            fence(Ordering::Acquire);
            Ok((entry.timestamp_0_ns, entry.timestamp_1_ns))
        };

        let check_guards = |raw: &[u8]| -> bool {
            let Some(base) = raw.len().checked_sub(16) else {
                return false;
            };
            if base != output_init.len() && base != prefix {
                return false;
            }
            (0..4).all(|g| {
                let o = base + g * 4;
                u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) == GUARD_WORD
            })
        };

        // A retained connection binds a session to the accelerator and the
        // driver profile checked before opening. Re-read mutable state on
        // both sides of each request, including the first one.
        let check_session = |before: bool| -> Result<(), TransportError> {
            let read = || -> Result<u64, TransportError> {
                #[cfg(feature = "session-registry")]
                if registry {
                    super::check_live_env(&s1.hw_model)?;
                    return crate::registry::Health::new()?.read(client.service);
                }
                if before {
                    return Ok(verify_host(Stage::S3)?.recovery_count);
                }
                Ok(read_gpu_health()?.0)
            };
            let after = read()?;
            if after != s1.pre_recovery_count {
                return Err(TransportError::RecoveryCountChanged {
                    before: s1.pre_recovery_count,
                    after,
                });
            }
            Ok(())
        };

        // A resident session has exactly one fixed command. Uniforms, the CDM
        // stream and the complete guarded arena are initialized only once.
        let mut results = Vec::with_capacity(prepared.len());
        #[cfg(feature = "session-registry")]
        if let Some(super::Session::Resident(resident, _)) = session {
            let [(_, uniforms, cdm)] = prepared.as_slice() else {
                return Err(TransportError::PreSubmitRejected(
                    "expected one resident launch".into(),
                ));
            };
            for (va, cap, data) in [
                (res_uniform.cpu_va, CTRL_LEN, uniforms.as_slice()),
                (res_cdm.cpu_va, CTRL_LEN, cdm.as_slice()),
            ] {
                // SAFETY: Each mapping is owned by this worker and idle.
                unsafe { zero_and_write_mapped(va, cap, data)? };
            }
            let guarded = |va: u64, len: usize| {
                let base = std::ptr::with_exposed_provenance_mut::<u8>(va as usize);
                // SAFETY: Each idle, checked allocation includes the guard after its data.
                let tail = unsafe { std::slice::from_raw_parts_mut(base.wrapping_add(len), 16) };
                for word in tail.as_chunks_mut::<4>().0 {
                    word.copy_from_slice(&GUARD_WORD.to_le_bytes());
                }
                base
            };
            let inputs = if let Some(resource) = res_inputs {
                // SAFETY: This worker owns the distinct, checked input mapping.
                unsafe { zero_and_write_mapped(resource.cpu_va, input_len, input_init)? };
                Some((guarded(resource.cpu_va, prefix).cast_const(), prefix))
            } else {
                None
            };
            for lane in 0..width {
                let va = res_global.cpu_va + (lane * stride) as u64;
                // SAFETY: Each stride lies inside the checked, idle data allocation.
                unsafe { zero_and_write_mapped(va, stride, output_init)? };
                guarded(va, output_init.len());
            }
            let mappings = crate::resident::Mappings {
                inputs,
                stride,
                output: std::ptr::with_exposed_provenance_mut(res_global.cpu_va as usize),
            };
            let mut in_flight = false;
            let submit = || {
                in_flight = true;
                let interval = submit_and_wait(0)?;
                in_flight = false;
                Ok(interval)
            };
            // SAFETY: The guarded mapping is initialized above, owned by client
            // until teardown, and accessed only between completed commands.
            let served = unsafe {
                resident.serve(global_init, mappings, submit, check_session, check_guards)
            };
            if let Err(error) = served {
                if in_flight {
                    // Submission may still own the mappings.
                    std::mem::forget(client);
                }
                return Err(error);
            }
            prepared.clear();
        }

        // 5. Execute each kernel: 1 verify dispatch + readback + `iters` timed dispatches.
        let mut global_init_guarded = Vec::new();
        if !prepared.is_empty() {
            global_init_guarded.reserve_exact(global_with_guards_len);
            global_init_guarded.extend_from_slice(global_init);
            for _ in 0..4 {
                global_init_guarded.extend_from_slice(&GUARD_WORD.to_le_bytes());
            }
        }
        let mut read_buf = if stream.is_some() {
            std::mem::take(&mut global_init_guarded)
        } else {
            vec![0u8; global_init_guarded.len()]
        };

        for (slot, (id, rebased_u, cdm)) in prepared.into_iter().enumerate() {
            let mut dispatch_once = |read_buf: &mut [u8]| -> Result<_, TransportError> {
                // A session request owns its buffer. Once uploaded, the
                // same storage can receive the actual GPU readback.
                let guarded: &[u8] = if stream.is_some() {
                    read_buf
                } else {
                    &global_init_guarded
                };
                for (va, cap, data) in [
                    (res_global.cpu_va, data_len, guarded),
                    (res_uniform.cpu_va, CTRL_LEN, rebased_u.as_slice()),
                    (res_cdm.cpu_va, CTRL_LEN, cdm.as_slice()),
                ] {
                    // SAFETY: All mapped buffers are live writable allocations and prior job finished.
                    unsafe {
                        zero_and_write_mapped(va, cap, data)?;
                    }
                }

                let interval = submit_and_wait(slot)?;
                // SAFETY: `res_global.cpu_va` is a live `data_len`-byte mapping and GPU completed.
                unsafe {
                    read_mapped_bytes(res_global.cpu_va, read_buf)?;
                }
                Ok(interval)
            };
            // A native session keeps the verified descriptor, queue and mappings
            // alive. No timing replays: each request executes exactly once.
            #[cfg(feature = "session-registry")]
            if registry {
                check_session(true)?;
            }
            let (guards_after_verify, output_global, verification_interval_ns) = loop {
                let interval = match dispatch_once(&mut read_buf) {
                    Ok(result) => result,
                    Err(e) => {
                        std::mem::forget(client);
                        return Err(e);
                    }
                };
                let guards_ok = check_guards(&read_buf);
                let Some(session) = stream else {
                    break (guards_ok, read_buf[..global_init.len()].to_vec(), interval);
                };
                if !guards_ok {
                    return Err(TransportError::CompletionUncertain(
                        "live guard check failed".into(),
                    ));
                }
                check_session(false)?;
                read_buf.truncate(global_init.len());
                let completion = crate::session::Completion {
                    output: std::mem::take(&mut read_buf),
                    interval_ns: interval,
                };
                if session.respond.send(completion).is_err() {
                    break (true, Vec::new(), interval);
                }
                let Ok(next) = session.receive.recv() else {
                    break (true, Vec::new(), interval);
                };
                if next.len() != global_init.len() {
                    return Err(TransportError::PreSubmitRejected(
                        "live allocation size changed".into(),
                    ));
                }
                check_session(true)?;
                read_buf = next;
                for _ in 0..4 {
                    read_buf.extend_from_slice(&GUARD_WORD.to_le_bytes());
                }
            };
            if stream.is_some() {
                break;
            }

            let samples = super::checked_replays(
                &global_init_guarded,
                &output_global,
                &mut read_buf,
                iters,
                |output| verify(slot, output),
                |initial, readback| {
                    // SAFETY: Prior job has completed and the owned mapping includes
                    // the entire arena. Leave the trailing guard words untouched.
                    unsafe {
                        write_mapped_prefix(res_global.cpu_va, data_len, initial)?;
                    }
                    let t0 = Instant::now();
                    let (start, end) = submit_and_wait(slot)?;
                    let ns = end.saturating_sub(start);
                    let wall = t0.elapsed().as_micros() as u64;
                    // SAFETY: Completion has been observed and read_buf fits the mapping.
                    unsafe {
                        read_mapped_bytes(res_global.cpu_va, readback)?;
                    }
                    Ok((ns, wall))
                },
            );
            let samples = match samples {
                Ok(samples) => samples,
                Err(TransportError::VerificationFailed(msg)) => {
                    return Err(TransportError::VerificationFailed(format!("{id}: {msg}")));
                }
                Err(e) => {
                    std::mem::forget(client);
                    return Err(e);
                }
            };
            let timed_samples = samples.len() as u32;
            let (mut gpu_samples, mut wall_samples): (Vec<_>, Vec<_>) = samples.into_iter().unzip();
            gpu_samples.sort_unstable();
            wall_samples.sort_unstable();
            let p50_idx = gpu_samples.len() / 2;
            let p90_idx = ((gpu_samples.len() * 9) / 10).min(gpu_samples.len().saturating_sub(1));
            results.push(super::LiveKernelMetrics {
                id,
                verification_interval_ns,
                gpu_min_ns: gpu_samples.first().copied().unwrap_or(0),
                gpu_p50_ns: gpu_samples.get(p50_idx).copied().unwrap_or(0),
                gpu_p90_ns: gpu_samples.get(p90_idx).copied().unwrap_or(0),
                gpu_p99_ns: gpu_samples
                    .get(gpu_samples.len() * 99 / 100)
                    .copied()
                    .unwrap_or(0),
                wall_med_us: wall_samples
                    .get(wall_samples.len() / 2)
                    .copied()
                    .unwrap_or(0),
                output_global,
                guards_ok: guards_after_verify,
                timed_samples,
            });
        }

        // Read only after completion, outside timing. Never export state contents.
        let mut state = vec![0; G13_STATE_BYTES as usize];
        // SAFETY: The extent was checked on allocation, the queue is idle and the
        // client still owns the entire mapping.
        unsafe {
            read_mapped_bytes(res_aux.cpu_va, &mut state)?;
        }
        let prefix = (compute_cmd.uniform_table_base_va - res_aux.gpu_va) as usize;
        let state_nonzero_end = state[..prefix]
            .iter()
            .rposition(|&b| b != 0)
            .map_or(0, |i| i + 1);
        let state_fault_line_changed = state[0x7f80..0x8000].iter().any(|&b| b != 0);
        if state[prefix + 32..].iter().any(|&b| b != 0) {
            return Err(TransportError::VerificationFailed(
                "GPU wrote beyond compute state".into(),
            ));
        }

        // 6. Strict reverse-order teardown.
        let del_q = client.call_method(
            SEL_DELETE_COMMAND_QUEUE,
            "sel 8 s_delete_command_queue",
            &[u64::from(queue_id)],
            &[],
            &mut [],
        );
        let del_nq = client.call_method(
            SEL_DESTROY_NOTIFICATION_QUEUE,
            "sel 17 s_destroy_notificationqueue",
            &[u64::from(nq_id)],
            &[],
            &mut [],
        );
        let del_cmd = client.call_method(
            SEL_DESTROY_SHMEM,
            "sel 15 cmd_buf shmem",
            &[u64::from(cmd_shmem.shmem_id)],
            &[],
            &mut [],
        );
        let mut del_seg: Result<usize, TransportError> = Ok(0);
        for sh in seg_shmems {
            if let Err(e) = client.call_method(
                SEL_DESTROY_SHMEM,
                "sel 15 seg_list shmem",
                &[u64::from(sh.shmem_id)],
                &[],
                &mut [],
            ) && del_seg.is_ok()
            {
                del_seg = Err(e);
            }
        }
        let mut del_res_err: Option<TransportError> = None;
        for id in [
            res_pipeline.resource_id,
            res_code.resource_id,
            res_aux.resource_id,
            res_cdm.resource_id,
            res_uniform.resource_id,
            res_global.resource_id,
        ]
        .into_iter()
        .chain(res_inputs.map(|r| r.resource_id))
        {
            if let Err(e) = client.call_method(
                SEL_DELETE_RESOURCE,
                "sel 10 s_delete_resource",
                &[u64::from(id)],
                &[],
                &mut [],
            ) && del_res_err.is_none()
            {
                del_res_err = Some(e);
            }
        }
        drop(client);

        let _ = del_q?;
        let _ = del_nq?;
        let _ = del_cmd?;
        let _ = del_seg?;
        if let Some(e) = del_res_err {
            return Err(e);
        }

        let (post_rc, _) = read_gpu_health()?;
        if post_rc != s1.pre_recovery_count {
            return Err(TransportError::RecoveryCountChanged {
                before: s1.pre_recovery_count,
                after: post_rc,
            });
        }

        Ok(super::LiveBatchReport {
            state_nonzero_end,
            state_fault_line_changed,
            device_name: s1.device_name,
            timed_iters: iters,
            results,
            pre_recovery_count: s1.pre_recovery_count,
            post_recovery_count: post_rc,
        })
    }
}

/// Runs the `S1` read-only user-client probe on an allow-listed Apple Silicon host.
///
/// # Errors
/// Returns [`TransportError::DisarmedBuild`] unless compiled with `--features live-iogpu-s1`.
pub fn run_s1_readonly() -> Result<S1Report, TransportError> {
    #[cfg(all(
        target_os = "macos",
        any(feature = "live-iogpu-s1", feature = "live-iogpu-s2")
    ))]
    {
        iokit::run_s1_inner(Stage::S1)
    }
    #[cfg(not(all(
        target_os = "macos",
        any(feature = "live-iogpu-s1", feature = "live-iogpu-s2")
    )))]
    {
        Err(TransportError::DisarmedBuild)
    }
}

/// Runs the `S2` object-lifecycle probe (zero GPU work) on an allow-listed Apple Silicon host.
///
/// # Errors
/// Returns [`TransportError::DisarmedBuild`] unless compiled with `--features live-iogpu-s2`.
pub fn run_s2_objects_only() -> Result<S2Report, TransportError> {
    #[cfg(all(target_os = "macos", feature = "live-iogpu-s2"))]
    {
        iokit::run_s2_inner()
    }
    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s2")))]
    {
        Err(TransportError::DisarmedBuild)
    }
}

/// Runs the `S2b` GPU resource allocation/teardown probe (`sel 9`/`sel 10`, zero GPU work) on an
/// allow-listed Apple Silicon host.
///
/// # Errors
/// Returns [`TransportError::DisarmedBuild`] unless compiled with `--features live-iogpu-s2b`.
pub fn run_s2b_resources_only() -> Result<S2bReport, TransportError> {
    #[cfg(all(target_os = "macos", feature = "live-iogpu-s2b"))]
    {
        iokit::run_s2b_inner(None).map(|(report, _)| report)
    }
    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s2b")))]
    {
        Err(TransportError::DisarmedBuild)
    }
}

/// Reconstruct the HD allocation order at S2b only. `legacy` selects the
/// historical one-page allocation for comparison. No command is constructed.
/// The returned addresses belong to this probe, never to the historical dispatch.
/// All resources have been released before returning.
pub fn run_s2b_hd_layout(
    legacy: bool,
) -> Result<(S2bReport, Vec<ResourceAllocReport>), TransportError> {
    #[cfg(all(target_os = "macos", feature = "live-iogpu-s2b"))]
    {
        iokit::run_s2b_inner(Some(if legacy {
            0x4000
        } else {
            crate::wire::G13_STATE_BYTES
        }))
    }
    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s2b")))]
    {
        let _ = legacy;
        Err(TransportError::DisarmedBuild)
    }
}

/// Runs the `S3` live single-dispatch `write_magic` compute probe via `IOConnectTrap4(idx = 0)`
/// on an allow-listed Apple Silicon host, using a clean-room G13 hardware shader and zero Metal.
///
/// # Errors
/// Returns [`TransportError::DisarmedBuild`] unless compiled with `--features live-iogpu-s3`.
pub fn run_s3_write_magic(magic: u32) -> Result<S3Report, TransportError> {
    #[cfg(all(target_os = "macos", feature = "live-iogpu-s3"))]
    {
        iokit::run_s3_inner(magic)
    }
    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s3")))]
    {
        let _ = magic;
        Err(TransportError::DisarmedBuild)
    }
}

/// Runs the `D1` live multi-thread `vec_add` + `sel 0x110` (`invalidateICache`) shader-slot reuse
/// (`vec_mul`) + multi-dispatch soak probe on an allow-listed Apple Silicon host, using clean-room
/// G13 hardware shaders and zero Metal.
///
/// # Errors
/// Returns [`TransportError::DisarmedBuild`] unless compiled with `--features live-iogpu-s3`.
pub fn run_d1_vecadd_soak(soak_iters: u32) -> Result<D1Report, TransportError> {
    #[cfg(all(target_os = "macos", feature = "live-iogpu-s3"))]
    {
        iokit::run_d1_inner(soak_iters)
    }
    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s3")))]
    {
        let _ = soak_iters;
        Err(TransportError::DisarmedBuild)
    }
}

/// Runs the `D2` live end-to-end `PTX -> KIR -> O2 -> Silicon G13` `saxpy` + `256 B` threadgroup
/// shared-memory cross-SIMDgroup reverse + latency/bandwidth benchmark on an allow-listed Apple
/// Silicon host, with zero Metal linked.
///
/// # Errors
/// Returns [`TransportError::DisarmedBuild`] unless compiled with `--features live-iogpu-s3`.
pub fn run_d2_ptx_and_shared() -> Result<D2Report, TransportError> {
    #[cfg(all(target_os = "macos", feature = "live-iogpu-s3"))]
    {
        iokit::run_d2_inner()
    }
    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s3")))]
    {
        Err(TransportError::DisarmedBuild)
    }
}

/// Runs and benchmarks up to [`MAX_LIVE_BATCH_KERNELS`] arbitrary compiled silicon G13 KIR/PTX
/// kernels in a single gated IOGPU session against a unified Pool 5 `global` buffer, with
/// pre-submit checks, trailing guards and pre/post `recoveryCount` gating.
/// `verify(slot, output)` checks the first dispatch before timing. A rejected slot
/// has zero timed samples. Each replay restores the input and must reproduce the
/// entire verified arena exactly. Guard or replay failures abort the batch.
///
/// # Errors
/// Returns [`TransportError::DisarmedBuild`] unless compiled with `--features live-iogpu-s3`.
pub fn run_live_kir_batch(
    global_init: &[u8],
    kernels: &[LiveKernelInput],
    timed_iters: u32,
    verify: impl Fn(usize, &[u8]) -> bool,
) -> Result<LiveBatchReport, TransportError> {
    #[cfg(all(target_os = "macos", feature = "live-iogpu-s3"))]
    {
        let Some(arena) = kernels.iter().find_map(|k| k.module_arena.as_ref()) else {
            return iokit::run_live_kir_batch_inner(
                global_init,
                kernels,
                timed_iters,
                None,
                &verify,
            );
        };
        // One allocation is restored for every slot. Never reuse an image
        // across candidates with different module data or indirect arguments.
        if &arena.image[arena.dynamic.clone()] != global_init
            || kernels.iter().any(|k| {
                k.module_arena
                    .as_ref()
                    .is_none_or(|a| a.image != arena.image || a.dynamic != arena.dynamic)
            })
        {
            return Err(TransportError::PreSubmitRejected(
                "incompatible batch module images".into(),
            ));
        }
        let mut report = iokit::run_live_kir_batch_inner(
            &arena.image,
            kernels,
            timed_iters,
            None,
            &|i, out| {
                kernels[i]
                    .module_arena
                    .as_ref()
                    .is_some_and(|a| a.output(out).is_ok_and(|data| verify(i, data)))
            },
        )?;
        for (k, result) in kernels.iter().zip(&mut report.results) {
            if let Some(a) = &k.module_arena {
                result.guards_ok &= a.output(&result.output_global).is_ok();
                result.output_global = result
                    .output_global
                    .get(a.dynamic.clone())
                    .unwrap_or_default()
                    .to_vec();
            }
        }
        Ok(report)
    }
    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s3")))]
    {
        let _ = (global_init, kernels, timed_iters, verify);
        Err(TransportError::DisarmedBuild)
    }
}

#[cfg(all(target_os = "macos", feature = "live-iogpu-s3"))]
enum Session<'a> {
    Upload(&'a crate::session::Stream),
    #[cfg(feature = "session-registry")]
    Resident(&'a crate::resident::Stream, usize),
}

#[cfg(all(target_os = "macos", feature = "session-registry"))]
pub(crate) fn run_resident(
    data: &[u8],
    input: LiveKernelInput,
    stream: &crate::resident::Stream,
    prefix: usize,
) -> Result<(), TransportError> {
    if input.module_arena.is_some() {
        return Err(TransportError::PreSubmitRejected(
            "resident sessions require flat storage".into(),
        ));
    }
    iokit::run_live_kir_batch_inner(
        data,
        &[input],
        0,
        Some(Session::Resident(stream, prefix)),
        &|_, _| false,
    )
    .map(|_| ())
}

#[cfg(all(target_os = "macos", feature = "live-iogpu-s3"))]
pub(crate) fn run_session(
    data: &[u8],
    kernels: &[LiveKernelInput],
    stream: &crate::session::Stream,
) -> Result<(), TransportError> {
    if kernels.iter().any(|k| k.module_arena.is_some()) {
        return Err(TransportError::PreSubmitRejected(
            "persistent sessions require flat storage".into(),
        ));
    }
    iokit::run_live_kir_batch_inner(data, kernels, 0, Some(Session::Upload(stream)), &|_, _| {
        false
    })
    .map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::{
        TransportError, check_resource_extent, checked_replays, rebase_uniform_buffer,
        validate_uniform_offsets,
    };
    use crate::wire::NewResourceReturnData;

    #[test]
    fn completion_pause_tracks_previous_wait_and_leaves_spin_margin() {
        use std::time::Duration;
        for (wait, pause) in [(0, 0), (80, 0), (147, 67), (220, 140), (2000, 140)] {
            assert_eq!(
                super::completion_pause(Duration::from_micros(wait)),
                Duration::from_micros(pause)
            );
        }
    }

    #[test]
    fn partition_preserves_red_zones_and_rebases_each_pointer_once() {
        let template: Vec<u8> = [256u64, 1792, 3328, 41]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        let fields = [0, 8, 16];
        assert_eq!(
            super::validate_partition(&template, &fields, 3588, 3072).expect("guarded Z"),
            [1024, 1024, 4]
        );
        for (len, prefix) in [(3587, 3072), (3588, 3076), (3588, 0), (3588, usize::MAX)] {
            assert!(super::validate_partition(&template, &fields, len, prefix).is_err());
        }
        assert!(super::validate_partition(&template, &[0, 16, 8], 3588, 3072).is_err());
        let mut aliased = template.clone();
        aliased[8..16].copy_from_slice(&256u64.to_le_bytes());
        assert!(super::validate_partition(&aliased, &fields, 3588, 3072).is_err());
        let bytes = super::rebase_partition(&template, 3072, 0x4000, 0xc000).expect("split");
        let expected: Vec<u8> = [0x4100u64, 0x4700, 0xc100, 41]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        assert_eq!(bytes, expected);
        assert!(super::rebase_partition(&template, 3072, u64::MAX, 0).is_err());
        assert!(super::rebase_partition(&template, 3072, 0, u64::MAX).is_err());
    }

    #[test]
    fn failed_first_dispatch_never_replays() {
        let init = [0; 20];
        let mut readback = init;
        readback[0] = 1;
        let output = [1, 0, 0, 0];
        let samples = checked_replays(
            &init,
            &output,
            &mut readback,
            3,
            |actual| actual == [2, 0, 0, 0],
            |_, _| unreachable!(),
        )
        .expect("rejected candidate");
        assert!(samples.is_empty());
        readback[4] = 1;
        let result = checked_replays(
            &init,
            &output,
            &mut readback,
            3,
            |_| true,
            |_, _| unreachable!(),
        );
        assert!(matches!(result, Err(TransportError::VerificationFailed(_))));
    }

    #[test]
    fn in_place_replays_reset_inputs_and_check_each_result_and_guard() {
        for corrupt in [None, Some(0), Some(19)] {
            let init = [3; 20];
            let mut readback = init;
            readback[0] += 1;
            let mut count = 0;
            let result = checked_replays(
                &init,
                &[4, 3, 3, 3],
                &mut readback,
                4,
                |out| out[0] == 4,
                |initial, raw| {
                    count += 1;
                    raw[..4].copy_from_slice(initial);
                    raw[0] += 1;
                    if count == 2
                        && let Some(byte) = corrupt
                    {
                        raw[byte] ^= 1;
                    }
                    Ok((25, 10))
                },
            );
            if corrupt.is_some() {
                assert!(matches!(result, Err(TransportError::VerificationFailed(_))));
                assert_eq!(count, 2);
            } else {
                assert_eq!(result.expect("identical replays"), vec![(25, 10); 4]);
            }
        }
    }

    #[test]
    fn logical_arena_excludes_guard_words_and_allocation_padding() {
        let mut template = [0; 16];
        template[8..].copy_from_slice(&12_u64.to_le_bytes());
        assert!(validate_uniform_offsets(&template, &[0, 8], 16).is_ok());
        assert!(validate_uniform_offsets(&template, &[0, 8], 15).is_err());
        assert!(validate_uniform_offsets(&template, &[0, 4], 16).is_err());
        assert!(validate_uniform_offsets(&template, &[0, 0], 16).is_err());
        assert!(validate_uniform_offsets(&template, &[usize::MAX], 16).is_err());
        assert!(rebase_uniform_buffer(&template, &[usize::MAX], 0).is_err());
        for rel in [1_u64, 16, 20, u64::MAX - 3] {
            assert!(validate_uniform_offsets(&rel.to_le_bytes(), &[0], 16).is_err());
        }
    }

    #[test]
    fn hd_arena_requires_complete_mapping_and_residency() {
        let arena = 1920_u64 * 1080 * 4 * 4;
        let requested = (arena + 16).next_multiple_of(0x4000);
        let mapping = NewResourceReturnData {
            cpu_va: 0x4000,
            gpu_va: crate::POOL5_DATA_BASE,
            resident_size: requested,
            gpu_mapping_size: requested,
            ..Default::default()
        };
        assert!(check_resource_extent("global", requested, &mapping).is_ok());
        for bad in [
            NewResourceReturnData {
                gpu_mapping_size: arena,
                ..mapping
            },
            NewResourceReturnData {
                resident_size: arena,
                ..mapping
            },
            NewResourceReturnData {
                cpu_va: 0,
                ..mapping
            },
            NewResourceReturnData {
                gpu_va: u64::MAX - 4,
                ..mapping
            },
        ] {
            assert!(check_resource_extent("global", requested, &bad).is_err());
        }
    }
}

#[test]
fn bound_arena_protects_lock_constants_params_and_static_outputs() {
    let mut arena = ModuleArena::pack(vec![8; 5], &[7; 3], &[1; 16], vec![6; 180], true);
    let (params, offsets) = arena.fields();
    assert_eq!(offsets, [0, 8, 16]);
    assert_eq!(uniform_offset(params, 0).expect("params"), 768);
    assert_eq!(uniform_offset(params, 8).expect("globals"), 0);
    assert_eq!(uniform_offset(params, 16).expect("constants"), 512);
    let mut output = arena.image().to_vec();
    output[0] = 42;
    output[256] = 2;
    assert!(arena.output(&output).is_err());
    arena.record_simulation(&output).expect("valid output");
    assert_eq!(arena.output(&output).expect("user data")[0], 2);
    for off in [272, 508, 512, 768] {
        output[off] ^= 1;
        assert!(arena.record_simulation(&output).is_err());
        assert!(arena.output(&output).is_err());
        output[off] ^= 1;
    }
}

#[test]
fn frame_bounds_exclude_constants_and_reject_overflow() {
    let arena = || ModuleArena::pack(vec![], &[2; 16], &[7; 16], vec![8; 8], true);
    assert!(
        arena()
            .with_scratch(u32::MAX - 3, 0, [2, 1, 1], [32, 1, 1])
            .is_err()
    );
    assert!(arena().with_scratch(4, 4, [1; 3], [0, 1, 1]).is_err());
    let mut image = arena()
        .with_scratch(16, 128, [2, 1, 1], [32, 1, 1])
        .expect("frames");
    let start = image.protected_end;
    assert_eq!(image.image.len() - start, 2 * (128 + 32 * 16));
    let mut output = image.image().to_vec();
    output[start..].fill(42);
    image.record_simulation(&output).expect("scratch writes");
    assert_eq!(image.output(&output).expect("public data"), &[7; 16]);
    output[start - 1] = 1;
    assert!(image.record_simulation(&output).is_err());
    assert!(image.output(&output).is_err());
}
