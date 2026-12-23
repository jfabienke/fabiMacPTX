// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline decoded AMD instruction simulator with explicit per-lane state, asynchronous
//! completion hazards, read-only input checks, and 256-byte guarded device allocations.

use std::fmt;

use amd_isa::{AmdArch, AmdInst, AmdTarget, ScalarSrc, VecSrc, decode_program};

use crate::artifact::AmdArtifact;
use crate::hsaco::{KernelDescriptor, verify_hsaco_against_contract};

fn half(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let e = u32::from((h >> 10) & 31);
    let frac = u32::from(h & 1023);
    let bits = match e {
        0 => ((frac as f32) * 2f32.powi(-24)).to_bits(),
        31 => 0x7f800000 | (frac << 13),
        _ => ((e + 112) << 23) | (frac << 13),
    };
    f32::from_bits(sign | bits)
}

/// IEEE binary32 to binary16, round to nearest with ties to even.
fn to_half(x: f32) -> u32 {
    let sign = (x.to_bits() >> 16) & 0x8000;
    let bits = x.to_bits() & 0x7fff_ffff;
    let exponent = bits >> 23;
    let fraction = bits & 0x7f_ffff;
    if x.is_nan() {
        return 0x7e00;
    }
    if exponent > 142 {
        return sign | 0x7c00;
    }
    if exponent < 102 {
        return sign;
    }
    let (mantissa, shift) = if exponent < 113 {
        (fraction | (1 << 23), 126 - exponent)
    } else {
        (((exponent - 112) << 23) | fraction, 13)
    };
    let floor = mantissa >> shift;
    let bias = (1 << (shift - 1)) - 1 + (floor & 1);
    sign | ((mantissa + bias) >> shift)
}

/// 256-byte guard sentinel placed before and after every simulated device buffer.
pub const GUARD_BYTES: usize = 256;
const GUARD_PATTERN: u8 = 0xa5;

/// Errors detected during offline decoded machine-code execution.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SimError {
    InvalidLaunch(String),
    HsacoVerify(String),
    Decode(String),
    UnwaitedHazard {
        ip: usize,
        kind: &'static str,
        detail: String,
    },
    WaitStateHazard {
        ip: usize,
        detail: String,
    },
    UndefinedRegister {
        ip: usize,
        reg: String,
    },
    OutOfBounds {
        ip: usize,
        addr: u64,
        detail: String,
    },
    WriteToReadOnly {
        ip: usize,
        addr: u64,
    },
    MisalignedAccess {
        ip: usize,
        addr: u64,
    },
    InvalidLaneAddress {
        ip: usize,
        lane: usize,
        addr: u32,
    },
    GuardCorrupted {
        buffer: &'static str,
    },
    UnsupportedInstruction {
        ip: usize,
        inst: AmdInst,
    },
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLaunch(s) => write!(f, "invalid launch: {s}"),
            Self::HsacoVerify(s) => write!(f, "HSACO verification failed: {s}"),
            Self::Decode(s) => write!(f, "decode failed: {s}"),
            Self::UnwaitedHazard { ip, kind, detail } => {
                write!(f, "inst {ip}: unwaited {kind} hazard ({detail})")
            }
            Self::WaitStateHazard { ip, detail } => {
                write!(f, "inst {ip}: mandatory wait-state hazard ({detail})")
            }
            Self::UndefinedRegister { ip, reg } => {
                write!(f, "inst {ip}: read of undefined register/flag {reg}")
            }
            Self::OutOfBounds { ip, addr, detail } => {
                write!(
                    f,
                    "inst {ip}: out-of-bounds memory access at {addr:#x} ({detail})"
                )
            }
            Self::WriteToReadOnly { ip, addr } => {
                write!(f, "inst {ip}: write to read-only allocation at {addr:#x}")
            }
            Self::MisalignedAccess { ip, addr } => {
                write!(f, "inst {ip}: misaligned access at {addr:#x}")
            }
            Self::InvalidLaneAddress { ip, lane, addr } => {
                write!(
                    f,
                    "inst {ip}: lane {lane} invalid ds_bpermute byte addr {addr}"
                )
            }
            Self::GuardCorrupted { buffer } => {
                write!(f, "256-byte guard sentinel corrupted on buffer `{buffer}`")
            }
            Self::UnsupportedInstruction { ip, inst } => {
                write!(
                    f,
                    "inst {ip}: unsupported instruction {inst:?} in simulator"
                )
            }
        }
    }
}

impl std::error::Error for SimError {}

#[cfg(feature = "hardware-fixtures")]
pub mod fixture;

struct GuardedBuffer {
    name: &'static str,
    base_va: u64,
    writable: bool,
    /// `[256 B pre-guard | logical payload | 256 B post-guard]`
    storage: Vec<u8>,
}

impl GuardedBuffer {
    fn new(name: &'static str, base_va: u64, payload: &[u8], writable: bool) -> Self {
        let mut storage = vec![GUARD_PATTERN; GUARD_BYTES + payload.len() + GUARD_BYTES];
        storage[GUARD_BYTES..GUARD_BYTES + payload.len()].copy_from_slice(payload);
        Self {
            name,
            base_va,
            writable,
            storage,
        }
    }

    fn payload_len(&self) -> usize {
        self.storage.len() - 2 * GUARD_BYTES
    }

    fn payload(&self) -> &[u8] {
        &self.storage[GUARD_BYTES..GUARD_BYTES + self.payload_len()]
    }

    fn contains_range(&self, addr: u64, len: usize) -> bool {
        let Some(rel) = addr.checked_sub(self.base_va) else {
            return false;
        };
        let Ok(off) = usize::try_from(rel) else {
            return false;
        };
        off.checked_add(len)
            .is_some_and(|end| end <= self.payload_len())
    }

    fn read_bytes(&self, addr: u64, len: usize) -> Option<&[u8]> {
        if !self.contains_range(addr, len) {
            return None;
        }
        let off = (addr - self.base_va) as usize;
        Some(&self.storage[GUARD_BYTES + off..GUARD_BYTES + off + len])
    }

    fn check_guards(&self) -> Result<(), SimError> {
        let pre = &self.storage[..GUARD_BYTES];
        let post = &self.storage[self.storage.len() - GUARD_BYTES..];
        if pre.iter().any(|&b| b != GUARD_PATTERN) || post.iter().any(|&b| b != GUARD_PATTERN) {
            return Err(SimError::GuardCorrupted { buffer: self.name });
        }
        Ok(())
    }
}

#[derive(Default)]
struct ScatterAudit {
    idempotent: bool,
    stores: std::collections::HashMap<u64, (usize, u32)>,
}
impl ScatterAudit {
    fn record(&mut self, addr: u64, ip: usize, value: u32) -> bool {
        self.stores
            .insert(addr, (ip, value))
            .is_none_or(|(prev, word)| self.idempotent && prev < ip && word == value)
    }
}

use crate::general::SyncScope;

// Visibility in a single wave with partial warp barriers. A writer
// becomes visible to exactly the participants of each rendezvous.
#[derive(Clone, Copy, Default)]
struct SegmentByte {
    visible: u64,
    readers: u64,
}
impl SegmentByte {
    fn sync(&mut self, mask: u64) {
        if self.visible & mask != 0 {
            self.visible |= mask;
        }
        if self.readers & mask != 0 && self.readers & !mask == 0 {
            self.readers = 0;
            if self.visible == 0 {
                self.visible = mask;
            }
        }
    }
    fn check(&mut self, tid: usize, write: bool, exec: u64) -> Result<(), SimError> {
        let lane = 1u64
            .checked_shl(tid as u32)
            .ok_or_else(|| SimError::InvalidLaunch("invalid segment lane".into()))?;
        if self.visible != 0 && self.visible & lane == 0
            || write
                && self.readers & !lane != 0
                && (exec != self.visible || self.readers & !exec != 0)
        {
            return Err(SimError::InvalidLaunch(format!(
                "unordered segmented LDS access by thread {tid}"
            )));
        }
        if write {
            self.visible = lane;
            self.readers = 0;
        } else {
            self.readers |= lane;
        }
        Ok(())
    }
}

// A reusable KIR dispatch carries a linear arena. Check allocation gaps and
// ownership on the actual decoded accesses, before any host writeback.
struct ArenaAudit {
    base: u64,
    ranges: Vec<(usize, usize)>,
    group: u32,
    owners: std::collections::HashMap<u64, (u64, bool, bool)>,
}
impl ArenaAudit {
    fn check(
        &mut self,
        addr: u64,
        size: usize,
        tid: usize,
        write: bool,
        atomic: bool,
    ) -> Result<(), SimError> {
        let at = addr.wrapping_sub(self.base) as usize;
        if !self
            .ranges
            .iter()
            .any(|&(a, end)| a <= at && at.checked_add(size).is_some_and(|e| e <= end))
        {
            return Err(SimError::InvalidLaunch(
                "access outside KIR arena binding".into(),
            ));
        }
        let owner = u64::from(self.group) * 1024 + tid as u64;
        for off in addr..addr + size as u64 {
            let entry = self.owners.entry(off).or_insert((owner, write, atomic));
            if entry.2 && atomic {
                if entry.0 != owner {
                    entry.0 = u64::MAX;
                }
                continue;
            }
            entry.2 = false;
            if entry.0 != owner {
                if write || entry.1 {
                    return Err(SimError::InvalidLaunch(format!(
                        "conflicting KIR arena accesses at {at} owner {owner} prior {}",
                        entry.0
                    )));
                }
                entry.0 = u64::MAX;
            }
            entry.1 |= write;
        }
        Ok(())
    }
}

/// Bounded device memory containing distinct guarded buffers.
pub struct SimMemory {
    buffers: Vec<GuardedBuffer>,
    next_va: u64,
    separate_arrays: bool,
    arena: Option<ArenaAudit>,
    lds_owners: Option<Vec<u16>>,
    warp_owners: Option<Vec<u16>>,
    segments: Option<Vec<SegmentByte>>,
    scoped_sync: std::collections::HashMap<usize, SyncScope>,
    scatter_writes: std::collections::HashMap<u64, ScatterAudit>,
}

impl SimMemory {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffers: Vec::new(),
            next_va: 0x0001_0000_0000,
            separate_arrays: false,
            arena: None,
            lds_owners: None,
            warp_owners: None,
            segments: None,
            scoped_sync: Default::default(),
            scatter_writes: Default::default(),
        }
    }

    /// Rebind one completed dispatch's argument block. All memory writes
    /// are visible across this host-side dispatch boundary.
    pub(crate) fn next_dispatch(&mut self, ka: u64, bytes: &[u8]) -> Result<(), String> {
        let buf = self
            .buffers
            .iter_mut()
            .find(|b| b.base_va == ka && b.name == "kernarg" && b.payload_len() == bytes.len())
            .ok_or("invalid dispatch arguments")?;
        buf.storage[GUARD_BYTES..GUARD_BYTES + bytes.len()].copy_from_slice(bytes);
        if let Some(arena) = &mut self.arena {
            arena.owners.clear();
        }
        Ok(())
    }
    pub(crate) fn arena_ranges(
        len: usize,
        regions: &[(usize, usize)],
    ) -> Result<Vec<(usize, usize)>, String> {
        let mut ranges = Vec::new();
        for &(start, n) in regions {
            let end = start
                .checked_add(n)
                .filter(|&e| e <= len)
                .ok_or("invalid arena extent")?;
            if n > 0 {
                ranges.push((start, end));
            }
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err("overlapping arena allocations".into());
        }
        Ok(ranges)
    }
    pub(crate) fn audit_arena(
        &mut self,
        base: u64,
        len: usize,
        regions: &[(usize, usize)],
    ) -> Result<(), String> {
        let ranges = Self::arena_ranges(len, regions)?;
        self.arena = Some(ArenaAudit {
            base,
            ranges,
            group: 0,
            owners: Default::default(),
        });
        Ok(())
    }
    pub(crate) fn audit_scatter(&mut self, base: u64, idempotent: bool) {
        self.scatter_writes.entry(base).or_default().idempotent = idempotent;
    }

    pub(crate) fn audit_lds(
        &mut self,
        bytes: u32,
        scoped_sync: &std::collections::HashMap<usize, SyncScope>,
    ) {
        self.scoped_sync.clone_from(scoped_sync);
        if scoped_sync
            .values()
            .any(|s| matches!(s, SyncScope::Segment(_)))
        {
            self.segments = Some(vec![SegmentByte::default(); bytes as usize]);
            return;
        }
        if scoped_sync
            .values()
            .any(|s| matches!(s, SyncScope::Groups(_, true) | SyncScope::WarpMask(..)))
        {
            self.warp_owners = Some(vec![0; bytes as usize]);
        }
        self.lds_owners = Some(vec![0; bytes as usize]);
    }
    fn reset_owners(&mut self, barrier: Option<(usize, u32)>) {
        // Every physical group issues S_BARRIER, but only participating
        // logical groups may publish their outstanding LDS accesses.
        if let Some(owners) = &mut self.segments {
            let scope = barrier.and_then(|(ip, _)| self.scoped_sync.get(&ip));
            match scope {
                Some(SyncScope::Segment(mask)) => {
                    for b in owners {
                        b.sync(*mask);
                    }
                }
                Some(SyncScope::Groups(_, true)) => {
                    for b in owners {
                        b.sync(0xffff_ffff);
                        b.sync(0xffff_ffff_0000_0000);
                    }
                }
                _ => owners.fill(SegmentByte::default()),
            }
            return;
        }
        let mut warp_only = false;
        if let Some((ip, group)) = barrier
            && let Some(&SyncScope::Groups(mask, warp)) = self.scoped_sync.get(&ip)
        {
            if mask != u64::MAX && (group >= 64 || mask & (1u64 << group) == 0) {
                return;
            }
            warp_only = warp;
        }
        if let Some(owners) = &mut self.warp_owners
            && !warp_only
        {
            owners.fill(0);
        }
        if let Some(owners) = &mut self.lds_owners {
            owners.fill(0)
        }
    }

    // Zero = untouched, otherwise thread+1 with a high bit for writers.
    // Multiple readers can share a byte, but then no lane may write it.
    fn check_lds(
        &mut self,
        at: usize,
        size: usize,
        tid: usize,
        write: bool,
    ) -> Result<(), SimError> {
        // A warp rendezvous orders lanes in each logical warp. Keep
        // cross-warp ownership until an actual CTA synchronization.
        if let Some(owners) = &mut self.warp_owners {
            Self::record_lds(owners, at, size, tid / 32, write, false)?;
        }
        if let Some(owners) = &mut self.lds_owners {
            Self::record_lds(owners, at, size, tid, write, false)?;
        }
        Ok(())
    }
    fn record_lds(
        owners: &mut [u16],
        at: usize,
        size: usize,
        tid: usize,
        write: bool,
        atomic: bool,
    ) -> Result<(), SimError> {
        const WRITE: u16 = 0x8000;
        const ATOMIC: u16 = 0x4000;
        const SHARED: u16 = 0x3fff;
        let owner = tid as u16 + 1;
        for previous in owners
            .get_mut(at..at + size)
            .ok_or_else(|| SimError::InvalidLaunch("LDS audit bounds".into()))?
        {
            let prior = *previous & SHARED;
            if *previous == 0 {
                *previous = owner
                    | if atomic {
                        ATOMIC | WRITE
                    } else if write {
                        WRITE
                    } else {
                        0
                    };
            } else if atomic && *previous & ATOMIC != 0 {
                // Additive RMWs commute across live lanes. A multi-owner
                // bin remains inaccessible to ordinary loads/stores.
                if prior != owner {
                    *previous = ATOMIC | WRITE | SHARED;
                }
            } else if prior == owner {
                *previous = owner | (*previous & WRITE) | if write { WRITE } else { 0 };
            } else if write || *previous & WRITE != 0 {
                return Err(SimError::InvalidLaunch(format!(
                    "unordered LDS access at byte {at} by thread {tid}"
                )));
            } else {
                *previous = SHARED;
            }
        }
        Ok(())
    }

    // A graphics global offset is one u32. Separate independent array
    // arguments by more than its reach so an overrun cannot hit another array.
    pub(crate) fn separate_word_arrays(&mut self) {
        self.separate_arrays = true;
    }

    /// Allocates a new 4 KiB-separated guarded buffer and returns its logical base VA.
    pub fn alloc(&mut self, name: &'static str, initial: &[u8], writable: bool) -> u64 {
        let va = self.next_va;
        let span = (initial.len() + 2 * GUARD_BYTES).next_multiple_of(4096) as u64;
        self.next_va = self.next_va.saturating_add(
            span.max(4096)
                + if self.separate_arrays {
                    1u64 << 32
                } else {
                    4096
                },
        );
        self.buffers
            .push(GuardedBuffer::new(name, va, initial, writable));
        va
    }

    fn read_word(&self, ip: usize, addr: u64, n: usize) -> Result<u32, SimError> {
        if !addr.is_multiple_of(n as u64) {
            return Err(SimError::MisalignedAccess { ip, addr });
        }
        for b in &self.buffers {
            if let Some(slice) = b.read_bytes(addr, n) {
                let mut bytes = [0; 4];
                bytes[..n].copy_from_slice(slice);
                return Ok(u32::from_le_bytes(bytes));
            }
        }
        Err(SimError::OutOfBounds {
            ip,
            addr,
            detail: "read outside any allocated buffer".to_owned(),
        })
    }

    fn write_word(&mut self, ip: usize, addr: u64, val: u32, n: usize) -> Result<(), SimError> {
        if !addr.is_multiple_of(n as u64) {
            return Err(SimError::MisalignedAccess { ip, addr });
        }
        for b in &mut self.buffers {
            if b.contains_range(addr, n) {
                if !b.writable {
                    return Err(SimError::WriteToReadOnly { ip, addr });
                }
                let off = GUARD_BYTES + (addr - b.base_va) as usize;
                b.storage[off..off + n].copy_from_slice(&val.to_le_bytes()[..n]);
                return Ok(());
            }
        }
        Err(SimError::OutOfBounds {
            ip,
            addr,
            detail: "write outside any allocated buffer".to_owned(),
        })
    }

    /// Reads the full payload of the buffer at `va`.
    #[must_use]
    pub fn payload_at(&self, va: u64) -> Option<&[u8]> {
        self.buffers
            .iter()
            .find(|b| b.base_va == va)
            .map(GuardedBuffer::payload)
    }

    /// Checks that every buffer's 256-byte pre/post guards remain intact.
    ///
    /// # Errors
    /// Returns [`SimError::GuardCorrupted`] if any guard byte changed.
    pub fn verify_all_guards(&self) -> Result<(), SimError> {
        for b in &self.buffers {
            b.check_guards()?;
        }
        Ok(())
    }
}

impl Default for SimMemory {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics returned by a verified decoded offline simulation run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SimReport {
    pub workgroups: u32,
    pub waves_executed: u64,
    pub instructions_executed: u64,
}

/// Executes a decoded instruction stream directly under the target wave model with strict
/// asynchronous wait hazard enforcement, CDNA3/4 Table 11 wait-state separation rules, explicit
/// undefined register/flag (`SCC`/`VCC`/SGPR/VGPR) detection, and guarded memory bounds.
///
/// # Errors
/// Returns [`SimError`] on invalid target/launch, unwaited async counter, missing wait state,
/// undefined register/flag read, out-of-bounds/misaligned access, read-only write, or guard
/// corruption.
pub fn execute_decoded(
    target: AmdTarget,
    kd: &KernelDescriptor,
    insts: &[AmdInst],
    grid_x: u32,
    block_x: u32,
    kernarg_va: u64,
    mem: &mut SimMemory,
) -> Result<SimReport, SimError> {
    target
        .validate()
        .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
    let wave_sz = usize::from(target.wave_size());
    if grid_x == 0 || block_x == 0 || !block_x.is_multiple_of(u32::from(target.wave_size())) {
        return Err(SimError::InvalidLaunch(format!(
            "invalid grid_x={grid_x}, block_x={block_x} for wave_size={wave_sz}"
        )));
    }
    if block_x > 1024
        || (block_x != 256
            && insts
                .iter()
                .any(|i| matches!(i, AmdInst::GlobalLoadLdsX4 { .. })))
        || kd.group_segment_fixed_size > 65536
        || kd.group_segment_fixed_size != crate::hazards::lds_size(insts, block_x)
        || insts.last() != Some(&AmdInst::SEndpgm)
    {
        return Err(SimError::InvalidLaunch(
            "invalid block, LDS declaration or terminator".into(),
        ));
    }
    let handoff = crate::hazards::panel_handoff(insts);
    let loop_starts = crate::hazards::cooperative(target.arch(), insts)
        .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
    #[cfg(feature = "hardware-fixtures")]
    fixture::before(mem, kernarg_va, grid_x, block_x)?;
    let waves_per_wg = block_x / u32::from(target.wave_size());
    let enable_kernarg = kd.enable_kernarg_ptr();
    let enable_wg_x = kd.enable_workgroup_id_x();

    let mut waves_executed: u64 = 0;
    let mut instructions_executed: u64 = 0;

    for wg_x in 0..grid_x {
        if let Some(a) = &mut mem.arena {
            a.group = wg_x;
        }
        mem.reset_owners(None);
        // SCC control flow is restricted to uniform, fixed countdowns.
        // Advance all waves through each instruction before publishing LDS at a barrier.
        let mut waves = (0..waves_per_wg)
            .map(|w| {
                WaveState::new(
                    target,
                    wave_sz,
                    wg_x,
                    w,
                    kernarg_va,
                    enable_kernarg,
                    enable_wg_x,
                )
            })
            .collect::<Vec<_>>();
        let mut panel = vec![None; kd.group_segment_fixed_size as usize / 8];
        let mut shared = if insts.iter().any(|i| {
            matches!(
                i,
                AmdInst::DsSingle { .. }
                    | AmdInst::DsAdd { .. }
                    | AmdInst::DsAddReturn { .. }
                    | AmdInst::DsAtomic { .. }
            )
        }) {
            vec![None; kd.group_segment_fixed_size as usize]
        } else {
            Vec::new()
        };
        waves_executed += u64::from(waves_per_wg);
        let mut ip = 0;
        let mut backedges = 0;
        let mut reading = false;
        while let Some(&inst) = insts.get(ip) {
            instructions_executed += u64::from(waves_per_wg);
            if let AmdInst::SBranchScc1(_) = inst {
                let mut taken = None;
                for st in &mut waves {
                    if !st.pend_vmem.is_empty()
                        || !st.pend_smem.is_empty()
                        || !st.pend_ds.is_empty()
                        || !st.pend_stores.is_empty()
                    {
                        return Err(SimError::UnwaitedHazard {
                            ip,
                            kind: "control_flow",
                            detail: "loop requires drained memory".into(),
                        });
                    }
                    st.advance_wait_states(1);
                    let flag = st.read_scc(ip)?;
                    if taken.replace(flag).is_some_and(|x| x != flag) {
                        return Err(SimError::InvalidLaunch("nonuniform branch".into()));
                    }
                }
                if taken == Some(true) {
                    backedges += 1;
                    if backedges >= 4_000_000 {
                        return Err(SimError::InvalidLaunch("countdown limit".into()));
                    }
                    ip = loop_starts
                        .get(&ip)
                        .copied()
                        .ok_or_else(|| SimError::InvalidLaunch("missing loop".into()))?;
                    continue;
                }
            } else {
                for st in &mut waves {
                    if st.step(ip, inst, mem, &mut panel, &mut shared)? && ip + 1 != insts.len() {
                        return Err(SimError::InvalidLaunch("premature S_ENDPGM".into()));
                    }
                }
                // With a single physical wave and one group, vmcnt(0)
                // drains every prior global transfer before the next
                // instruction executes. Preserve same-instruction write
                // conflicts, and never extend that ordering to other waves.
                if waves_per_wg == 1
                    && grid_x == 1
                    && matches!(inst,AmdInst::SWaitCnt(w) if w.vmcnt==Some(0))
                    && let Some(arena) = &mut mem.arena
                {
                    arena.owners.clear();
                }
                if inst == AmdInst::SBarrier {
                    // Physical waves always arrive. A logical conditional
                    // barrier must be reached by every lane or by none.
                    let mut publish = true;
                    if let Some(&SyncScope::Uniform(reg, width)) = mem.scoped_sync.get(&ip) {
                        let mut common = None;
                        for st in &waves {
                            for lane in 0..wave_sz {
                                if st.first_lane + lane >= width as usize {
                                    break;
                                }
                                let active = st.read_v_lane(reg, lane, ip)? != 0;
                                if common.replace(active).is_some_and(|v| v != active) {
                                    return Err(SimError::InvalidLaunch(format!(
                                        "divergent CTA barrier at {ip} step {} lane {}",
                                        mem.scoped_sync
                                            .iter()
                                            .filter(|(ix, s)| **ix <= ip
                                                && matches!(s, SyncScope::Uniform(..)))
                                            .count(),
                                        st.first_lane + lane
                                    )));
                                }
                            }
                        }
                        publish = common == Some(true);
                    }
                    if let Some(&SyncScope::WarpMask(reg, width)) = mem.scoped_sync.get(&ip) {
                        if mem.segments.is_some() {
                            return Err(SimError::InvalidLaunch(
                                "mixed partial warp barriers".into(),
                            ));
                        }
                        let mut active = 0u32;
                        for st in &waves {
                            for lane in (0..wave_sz).step_by(32) {
                                let tid = st.first_lane + lane;
                                if tid < width as usize && st.read_v_lane(reg, lane, ip)? != 0 {
                                    active |= 1 << (tid / 32);
                                }
                            }
                        }
                        // Retain cross-warp history. A shared read owner
                        // can only be released by a complete warp or CTA.
                        if let (Some(owners), Some(warps)) = (&mut mem.lds_owners, &mem.warp_owners)
                        {
                            for (owner, &warp) in owners.iter_mut().zip(warps) {
                                let w = warp & 0x3fff;
                                if w > 0 && w <= 32 && active & (1 << (w - 1)) != 0 {
                                    *owner = 0;
                                }
                            }
                        }
                        publish = false;
                    }
                    if publish {
                        if grid_x == 1
                            && matches!(
                                mem.scoped_sync.get(&ip),
                                None | Some(SyncScope::Uniform(..))
                            )
                            && let Some(arena) = &mut mem.arena
                        {
                            arena.owners.clear();
                        }
                        mem.reset_owners(Some((ip, wg_x)));
                    }
                    if handoff == Some(ip) {
                        // Retire bank zero while retaining the newly published bank.
                        let half = panel.len() / 2;
                        panel[..half].fill(None);
                    } else {
                        if reading {
                            panel.fill(None);
                        }
                        reading = !reading;
                    }
                }
            }
            ip += 1;
        }
    }

    mem.verify_all_guards()?;
    #[cfg(feature = "hardware-fixtures")]
    fixture::after(mem);
    Ok(SimReport {
        workgroups: grid_x,
        waves_executed,
        instructions_executed,
    })
}

// Each 16-lane group supplies four rows of 16 halfwords. Lane c
// receives column c from all four rows, without numeric conversion.
fn transpose_b16(input: &[[u32; 2]; 64]) -> [Vec<u32>; 2] {
    let mut out = [vec![0; 64], vec![0; 64]];
    for (lane, [lo, hi]) in input.iter().copied().enumerate() {
        let row = (lane % 16) / 4;
        let col = (lane / 16) * 16 + (lane % 4) * 4;
        for (i, word) in [lo, hi].into_iter().enumerate() {
            let pair = &mut out[row / 2];
            pair[col + 2 * i] |= (word & 0xffff) << (16 * (row % 2));
            pair[col + 2 * i + 1] |= (word >> 16) << (16 * (row % 2));
        }
    }
    out
}

#[test]
fn transpose_b16_preserves_raw_halves_and_lane_groups() {
    // Every halfword has its own tag, including patterns in the NaN range.
    let tag = |i: usize| (0xff00 + i) as u32;
    let input = std::array::from_fn(|lane| {
        let i = 4 * lane;
        [tag(i) | tag(i + 1) << 16, tag(i + 2) | tag(i + 3) << 16]
    });
    let out = transpose_b16(&input);
    for group in 0..4 {
        for column in 0..16 {
            for row in 0..4 {
                let v = out[row / 2][group * 16 + column];
                assert_eq!(
                    (v >> (16 * (row % 2))) & 65535,
                    tag(group * 64 + row * 16 + column)
                );
            }
        }
    }
}

// Compare an exact unsigned significand product against the nearest
// rounded result. This also covers a residual below the subnormal range.
fn product_order(x: f64, y: f64, z: f64) -> std::cmp::Ordering {
    fn decompose(v: f64) -> (u128, i32) {
        let e = ((v.to_bits() >> 52) & 2047) as i32;
        let m = (v.to_bits() & ((1u64 << 52) - 1)) | (u64::from(e != 0) << 52);
        (u128::from(m), e.max(1) - 1075)
    }
    let (a, ae) = decompose(x);
    let (b, be) = decompose(y);
    let (c, ce) = decompose(z);
    let p = a * b;
    if p == 0 || c == 0 {
        return p.cmp(&c);
    }
    let norm = |n: u128, e: i32| {
        let s = n.leading_zeros();
        (e - s as i32, n << s)
    };
    let cmp = norm(p, ae + be).cmp(&norm(c, ce));
    if z.is_sign_negative() {
        cmp.reverse()
    } else {
        cmp
    }
}

fn directed_double(x: f64, y: f64, op: amd_isa::Fp64Op, mode: u8) -> f64 {
    let up = mode == 1;
    let add = op == amd_isa::Fp64Op::Add;
    let z = if add { x + y } else { x * y };
    if !x.is_finite() || !y.is_finite() {
        return z;
    }
    if z.is_infinite() {
        return if up == z.is_sign_positive() {
            z
        } else {
            f64::MAX.copysign(z)
        };
    }
    let cmp = if add {
        // Error-free TwoSum recovers the exact rounding residue.
        if z == 0.0 && x.is_sign_negative() != y.is_sign_negative() {
            return if up { 0.0 } else { -0.0 };
        }
        let b = z - x;
        let residual = (x - (z - b)) + (y - b);
        if residual > 0.0 {
            std::cmp::Ordering::Greater
        } else if residual < 0.0 {
            std::cmp::Ordering::Less
        } else {
            std::cmp::Ordering::Equal
        }
    } else {
        product_order(x, y, z)
    };
    if up && cmp.is_gt() {
        z.next_up()
    } else if !up && cmp.is_lt() {
        z.next_down()
    } else {
        z
    }
}
struct WaveState {
    round64: u8,
    first_lane: usize,
    arch: AmdArch,
    wave_sz: usize,
    sgpr: [u32; 106],
    def_s: [bool; 106],
    vgpr: Vec<[u32; 256]>,
    def_v: [bool; 256],
    vcc: Option<u64>,
    scc: Option<bool>,
    exec: u64,
    pend_smem: Vec<(u8, u32)>,
    m0: Option<u32>,
    pending_panel: Vec<(usize, [u32; 2])>,
    pend_vmem: Vec<(u8, Vec<u32>)>,
    pend_ds: Vec<(u8, Vec<u32>)>,
    pend_stores: Vec<Vec<(u64, u32, usize)>>,
    // CDNA3/4 Table 11 wait-state countdowns (distinct from async counters).
    valu_vgpr_to_readlane: [u8; 256],
    valu_sgpr_to_valu: [u8; 106],
    valu_sgpr_to_readlane: [u8; 106],
    valu_sgpr_to_mem: [u8; 106],
    valu_vcc_to_valu: u8,
    valu_vcc_to_readlane: u8,
}

impl WaveState {
    fn new(
        target: AmdTarget,
        wave_sz: usize,
        wg_x: u32,
        wave_idx: u32,
        kernarg_va: u64,
        enable_kernarg: bool,
        enable_wg_x: bool,
    ) -> Self {
        let mut sgpr = [0u32; 106];
        let mut def_s = [false; 106];
        let mut vgpr = vec![[0u32; 256]; wave_sz];
        let mut def_v = [false; 256];
        let exec: u64 = if wave_sz == 64 {
            u64::MAX
        } else {
            (1u64 << wave_sz) - 1
        };
        if enable_kernarg {
            sgpr[0] = kernarg_va as u32;
            sgpr[1] = (kernarg_va >> 32) as u32;
            def_s[0] = true;
            def_s[1] = true;
        }
        if enable_wg_x && target.arch().is_cdna() {
            let wg_reg = if enable_kernarg { 2 } else { 0 };
            sgpr[wg_reg] = wg_x;
            def_s[wg_reg] = true;
        }
        for (lane, lane_v) in vgpr.iter_mut().enumerate() {
            lane_v[0] = wave_idx * u32::from(target.wave_size()) + (lane as u32);
        }
        def_v[0] = true;
        Self {
            first_lane: wave_idx as usize * wave_sz,
            arch: target.arch(),
            wave_sz,
            sgpr,
            def_s,
            vgpr,
            def_v,
            round64: 0,
            vcc: None,
            scc: None,
            exec,
            pend_smem: Vec::new(),
            m0: None,
            pending_panel: Vec::new(),
            pend_vmem: Vec::new(),
            pend_ds: Vec::new(),
            pend_stores: Vec::new(),
            valu_vgpr_to_readlane: [0; 256],
            valu_sgpr_to_valu: [0; 106],
            valu_sgpr_to_readlane: [0; 106],
            valu_sgpr_to_mem: [0; 106],
            valu_vcc_to_valu: 0,
            valu_vcc_to_readlane: 0,
        }
    }

    fn advance_wait_states(&mut self, slots: u8) {
        for c in &mut self.valu_vgpr_to_readlane {
            *c = c.saturating_sub(slots);
        }
        for c in &mut self.valu_sgpr_to_valu {
            *c = c.saturating_sub(slots);
        }
        for c in &mut self.valu_sgpr_to_readlane {
            *c = c.saturating_sub(slots);
        }
        for c in &mut self.valu_sgpr_to_mem {
            *c = c.saturating_sub(slots);
        }
        self.valu_vcc_to_valu = self.valu_vcc_to_valu.saturating_sub(slots);
        self.valu_vcc_to_readlane = self.valu_vcc_to_readlane.saturating_sub(slots);
    }

    fn read_s(&self, r: u8, ip: usize) -> Result<u32, SimError> {
        let i = usize::from(r);
        if self.pend_smem.iter().any(|&(reg, _)| reg == r) {
            return Err(SimError::UnwaitedHazard {
                ip,
                kind: "SMEM",
                detail: format!("read s{r} before lgkmcnt/kmcnt wait"),
            });
        }
        if i >= self.def_s.len() || !self.def_s[i] {
            return Err(SimError::UndefinedRegister {
                ip,
                reg: format!("s{r}"),
            });
        }
        Ok(self.sgpr[i])
    }

    fn read_s_for_mem(&self, r: u8, ip: usize) -> Result<u32, SimError> {
        let val = self.read_s(r, ip)?;
        if self.arch.is_cdna() {
            let rem = self.valu_sgpr_to_mem[usize::from(r)];
            if rem > 0 {
                return Err(SimError::WaitStateHazard {
                    ip,
                    detail: format!(
                        "need {rem} wait state(s) after VALU write to s{r} before memory address read"
                    ),
                });
            }
        }
        Ok(val)
    }

    fn read_vcc(&self, ip: usize) -> Result<u64, SimError> {
        self.vcc.ok_or_else(|| SimError::UndefinedRegister {
            ip,
            reg: "vcc".to_owned(),
        })
    }

    fn read_scc(&self, ip: usize) -> Result<bool, SimError> {
        self.scc.ok_or_else(|| SimError::UndefinedRegister {
            ip,
            reg: "scc".to_owned(),
        })
    }

    fn read_ssrc(&self, src: ScalarSrc, ip: usize) -> Result<u32, SimError> {
        match src {
            ScalarSrc::Sgpr(r) => self.read_s(r.0, ip),
            ScalarSrc::VccLo => Ok(self.read_vcc(ip)? as u32),
            ScalarSrc::VccHi => Ok((self.read_vcc(ip)? >> 32) as u32),
            ScalarSrc::ExecLo => Ok(self.exec as u32),
            ScalarSrc::ExecHi => Ok((self.exec >> 32) as u32),
            ScalarSrc::InlineInt(v) => Ok(i32::from(v) as u32),
            ScalarSrc::Literal(v) => Ok(v),
        }
    }

    fn read_v_lane(&self, r: u8, lane: usize, ip: usize) -> Result<u32, SimError> {
        if self.pend_ds.iter().any(|(reg, _)| *reg == r) {
            return Err(SimError::UnwaitedHazard {
                ip,
                kind: "DS",
                detail: format!("read v{r} before lgkmcnt/dscnt wait"),
            });
        }
        if self.pend_vmem.iter().any(|(reg, _)| *reg == r) {
            return Err(SimError::UnwaitedHazard {
                ip,
                kind: "VMEM",
                detail: format!("read v{r} before vmcnt/loadcnt wait"),
            });
        }
        let i = usize::from(r);
        if !self.def_v[i] {
            return Err(SimError::UndefinedRegister {
                ip,
                reg: format!("v{r}"),
            });
        }
        Ok(self.vgpr[lane][i])
    }

    fn read_vsrc_lane(&self, src: VecSrc, lane: usize, ip: usize) -> Result<u32, SimError> {
        match src {
            VecSrc::Scalar(sc) => {
                if self.arch.is_cdna() {
                    match sc {
                        ScalarSrc::Sgpr(r) if self.valu_sgpr_to_valu[usize::from(r.0)] > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3/4 Table 11: need {} wait state(s) after VALU write to s{} before VALU scalar constant read",
                                    self.valu_sgpr_to_valu[usize::from(r.0)],
                                    r.0
                                ),
                            });
                        }
                        ScalarSrc::VccLo | ScalarSrc::VccHi if self.valu_vcc_to_valu > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3/4 Table 11: need {} wait state(s) after VALU write to VCC before VALU explicit VCC constant read",
                                    self.valu_vcc_to_valu
                                ),
                            });
                        }
                        _ => {}
                    }
                }
                self.read_ssrc(sc, ip)
            }
            VecSrc::Vgpr(v) => self.read_v_lane(v.0, lane, ip),
        }
    }

    fn write_salu_sgpr(&mut self, r: u8, val: u32) {
        let i = usize::from(r);
        self.sgpr[i] = val;
        self.def_s[i] = true;
        self.valu_sgpr_to_valu[i] = 0;
        self.valu_sgpr_to_readlane[i] = 0;
        self.valu_sgpr_to_mem[i] = 0;
    }

    fn write_valu_vgpr(&mut self, r: u8, vals: &[u32]) {
        let i = usize::from(r);
        for (lane, &v) in vals.iter().enumerate() {
            self.vgpr[lane][i] = v;
        }
        self.def_v[i] = true;
        if self.arch.is_cdna() {
            self.valu_vgpr_to_readlane[i] = 1;
        }
    }

    // CDNA3 ISA §7.1.3.4. FP64 spreads four consecutive rows across
    // 16-lane groups. The other shapes keep four adjacent rows per lane.
    // Arithmetic reference for exact fixtures, not a model of internal rounding.
    fn matrix(
        &mut self,
        ip: usize,
        kind: amd_isa::Mfma,
        acc: u8,
        a: u8,
        b: u8,
    ) -> Result<(), SimError> {
        use amd_isa::Mfma;
        let mut out = [[0u32; 64]; 8];
        let f64_at = |r: u8, lane| -> Result<f64, SimError> {
            Ok(f64::from_bits(
                u64::from(self.read_v_lane(r, lane, ip)?)
                    | (u64::from(self.read_v_lane(r + 1, lane, ip)?) << 32),
            ))
        };
        let single = |r: u8, lane, k: usize| -> Result<f32, SimError> {
            if kind.k() == 128 {
                let (bits, mant, bias) = match kind {
                    Mfma::F8K128 => (8, 3, 7),
                    Mfma::F6K128 => (6, 3, 1),
                    _ => (4, 1, 1),
                };
                let pos = k * bits;
                let reg = r + (pos / 32) as u8;
                let mut code = self.read_v_lane(reg, lane, ip)? >> (pos % 32);
                if pos % 32 + bits > 32 {
                    code |= self.read_v_lane(reg + 1, lane, ip)? << (32 - pos % 32);
                }
                let sign = 1 << (bits - 1);
                let magnitude = code & (sign - 1);
                if bits == 8 && magnitude == 127 {
                    return Ok(f32::NAN);
                }
                let exponent = (magnitude >> mant) as i32;
                let fraction = (magnitude & ((1 << mant) - 1)) as f32 / (1 << mant) as f32;
                let v = if exponent == 0 {
                    fraction
                } else {
                    1.0 + fraction
                } * 2f32.powi(exponent.max(1) - bias);
                return Ok(if code & sign == 0 { v } else { -v });
            }
            let v = self.read_v_lane(r + (k / 2) as u8, lane, ip)?;
            let h = (v >> (16 * (k % 2))) as u16;
            Ok(match kind {
                Mfma::F32 => f32::from_bits(v),
                Mfma::Bf16 | Mfma::Bf16K32 => f32::from_bits(u32::from(h) << 16),
                _ => half(h),
            })
        };
        for lane in 0..64 {
            let col = lane % 16;
            for j in 0..4 {
                if kind == Mfma::F64 {
                    let row = lane / 16 + j * 4;
                    let mut sum = f64_at(acc + 2 * j as u8, lane)?;
                    for k in 0..4 {
                        sum = f64_at(a, 16 * k + row)?.mul_add(f64_at(b, 16 * k + col)?, sum);
                    }
                    out[2 * j][lane] = sum.to_bits() as u32;
                    out[2 * j + 1][lane] = (sum.to_bits() >> 32) as u32;
                } else if kind == Mfma::I8K64 {
                    let row = lane / 16 * 4 + j;
                    let mut sum = self.read_v_lane(acc + j as u8, lane, ip)? as i32;
                    for g in 0..4 {
                        for i in 0..4 {
                            let x = self.read_v_lane(a + i, 16 * g + row, ip)?.to_le_bytes();
                            let y = self.read_v_lane(b + i, 16 * g + col, ip)?.to_le_bytes();
                            for (l, r) in x.into_iter().zip(y) {
                                sum = sum.wrapping_add(i32::from(l as i8) * i32::from(r as i8));
                            }
                        }
                    }
                    out[j][lane] = sum as u32;
                } else {
                    let row = lane / 16 * 4 + j;
                    let mut sum = f32::from_bits(self.read_v_lane(acc + j as u8, lane, ip)?);
                    for g in 0..4 {
                        for k in 0..kind.k() as usize / 4 {
                            sum = single(a, g * 16 + row, k)?
                                .mul_add(single(b, g * 16 + col, k)?, sum);
                        }
                    }
                    out[j][lane] = sum.to_bits();
                }
            }
        }
        self.advance_wait_states(1);
        for j in 0..kind.dst_words() {
            self.write_valu_vgpr(acc + j, &out[j as usize]);
        }
        Ok(())
    }

    fn step(
        &mut self,
        ip: usize,
        inst: AmdInst,
        mem: &mut SimMemory,
        panel: &mut [Option<[u32; 2]>],
        shared: &mut [Option<u8>],
    ) -> Result<bool, SimError> {
        match inst {
            AmdInst::SEndpgm => {
                if !self.pend_stores.is_empty() {
                    return Err(SimError::UnwaitedHazard {
                        ip,
                        kind: "STORE",
                        detail: format!("{} unwaited store(s) at S_ENDPGM", self.pend_stores.len()),
                    });
                }
                if !self.pend_smem.is_empty() {
                    return Err(SimError::UnwaitedHazard {
                        ip,
                        kind: "SMEM",
                        detail: "unwaited SMEM load at S_ENDPGM".to_owned(),
                    });
                }
                if !self.pend_vmem.is_empty() {
                    return Err(SimError::UnwaitedHazard {
                        ip,
                        kind: "VMEM",
                        detail: "unwaited VMEM load at S_ENDPGM".to_owned(),
                    });
                }
                if !self.pend_ds.is_empty() {
                    return Err(SimError::UnwaitedHazard {
                        ip,
                        kind: "DS",
                        detail: "unwaited DS op at S_ENDPGM".to_owned(),
                    });
                }
                return Ok(true);
            }
            AmdInst::SetRound64(mode) => {
                self.round64 = mode;
                self.advance_wait_states(1);
            }
            AmdInst::SNop { count } => {
                self.advance_wait_states(count.saturating_add(1));
            }
            AmdInst::SWaitAlu(_) => {
                self.advance_wait_states(1);
            }
            AmdInst::SWaitCnt(wc) => {
                if wc.lgkmcnt == Some(0) {
                    for (r, val) in self.pend_smem.drain(..) {
                        let i = usize::from(r);
                        self.sgpr[i] = val;
                        self.def_s[i] = true;
                        self.valu_sgpr_to_valu[i] = 0;
                        self.valu_sgpr_to_readlane[i] = 0;
                        self.valu_sgpr_to_mem[i] = 0;
                    }
                    for (r, vals) in self.pend_ds.drain(..) {
                        let i = usize::from(r);
                        for (lane, &v) in vals.iter().enumerate() {
                            self.vgpr[lane][i] = v;
                        }
                        self.def_v[i] = true;
                        self.valu_vgpr_to_readlane[i] = 0;
                    }
                }
                if wc.vmcnt == Some(0) {
                    for (idx, words) in self.pending_panel.drain(..) {
                        let slot = panel.get_mut(idx).ok_or_else(|| {
                            SimError::InvalidLaunch("direct load outside LDS".into())
                        })?;
                        if slot.replace(words).is_some() {
                            return Err(SimError::InvalidLaunch("concurrent LDS writers".into()));
                        }
                    }
                    for (r, vals) in self.pend_vmem.drain(..) {
                        let i = usize::from(r);
                        for (lane, &v) in vals.iter().enumerate() {
                            self.vgpr[lane][i] = v;
                        }
                        self.def_v[i] = true;
                        self.valu_vgpr_to_readlane[i] = 0;
                    }
                    for batch in self.pend_stores.drain(..) {
                        for (addr, val, n) in batch {
                            mem.write_word(ip, addr, val, n)?;
                        }
                    }
                }
                self.advance_wait_states(1);
            }
            AmdInst::SWaitKmCnt(0) => {
                for (r, val) in self.pend_smem.drain(..) {
                    let i = usize::from(r);
                    self.sgpr[i] = val;
                    self.def_s[i] = true;
                }
                self.advance_wait_states(1);
            }
            AmdInst::SWaitDsCnt(0) => {
                for (r, vals) in self.pend_ds.drain(..) {
                    let i = usize::from(r);
                    for (lane, &v) in vals.iter().enumerate() {
                        self.vgpr[lane][i] = v;
                    }
                    self.def_v[i] = true;
                }
                self.advance_wait_states(1);
            }
            AmdInst::SWaitLoadCnt(0) => {
                for (r, vals) in self.pend_vmem.drain(..) {
                    let i = usize::from(r);
                    for (lane, &v) in vals.iter().enumerate() {
                        self.vgpr[lane][i] = v;
                    }
                    self.def_v[i] = true;
                }
                self.advance_wait_states(1);
            }
            AmdInst::SWaitStoreCnt(0) => {
                for batch in self.pend_stores.drain(..) {
                    for (addr, val, n) in batch {
                        mem.write_word(ip, addr, val, n)?;
                    }
                }
                self.advance_wait_states(1);
            }
            AmdInst::SWaitKmCnt(_)
            | AmdInst::SWaitDsCnt(_)
            | AmdInst::SWaitLoadCnt(_)
            | AmdInst::SWaitStoreCnt(_) => {
                self.advance_wait_states(1);
            }
            AmdInst::SLoad64 { dst, base, offset } => {
                let lo = self.read_s_for_mem(base.0, ip)?;
                let hi = self.read_s_for_mem(base.0 + 1, ip)?;
                let base_va = u64::from(lo) | (u64::from(hi) << 32);
                let addr = base_va.wrapping_add_signed(i64::from(offset));
                let mut loaded = [0u32; 2];
                for (w, slot) in loaded.iter_mut().enumerate() {
                    *slot = mem.read_word(ip, addr + (w as u64) * 4, 4)?;
                }
                self.advance_wait_states(1);
                for (w, val) in loaded.into_iter().enumerate() {
                    self.pend_smem.push((dst.0 + (w as u8), val));
                }
            }
            AmdInst::SLoad128 { dst, base, offset } => {
                let lo = self.read_s_for_mem(base.0, ip)?;
                let hi = self.read_s_for_mem(base.0 + 1, ip)?;
                let base_va = u64::from(lo) | (u64::from(hi) << 32);
                let addr = base_va.wrapping_add_signed(i64::from(offset));
                let mut loaded = [0u32; 4];
                for (w, slot) in loaded.iter_mut().enumerate() {
                    *slot = mem.read_word(ip, addr + (w as u64) * 4, 4)?;
                }
                self.advance_wait_states(1);
                for (w, val) in loaded.into_iter().enumerate() {
                    self.pend_smem.push((dst.0 + (w as u8), val));
                }
            }
            AmdInst::ExecMove { pair, restore } => {
                if restore {
                    let lo = self.read_ssrc(ScalarSrc::Sgpr(amd_isa::Sgpr(pair.0)), ip)?;
                    let hi = self.read_ssrc(ScalarSrc::Sgpr(amd_isa::Sgpr(pair.0 + 1)), ip)?;
                    self.exec = u64::from(lo) | (u64::from(hi) << 32);
                } else {
                    self.write_salu_sgpr(pair.0, self.exec as u32);
                    self.write_salu_sgpr(pair.0 + 1, (self.exec >> 32) as u32);
                }
                self.advance_wait_states(1);
            }
            AmdInst::SMovB32 { dst, src } => {
                let v = self.read_ssrc(src, ip)?;
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, v);
            }
            AmdInst::SAddU32 { dst, lhs, rhs } => {
                let a = self.read_ssrc(lhs, ip)?;
                let b = self.read_ssrc(rhs, ip)?;
                let (sum, carry) = a.overflowing_add(b);
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, sum);
                self.scc = Some(carry);
            }
            AmdInst::SAddcU32 { dst, lhs, rhs } => {
                let carry_in = self.read_scc(ip)?;
                let a = self.read_ssrc(lhs, ip)?;
                let b = self.read_ssrc(rhs, ip)?;
                let (s1, c1) = a.overflowing_add(b);
                let (s2, c2) = s1.overflowing_add(u32::from(carry_in));
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, s2);
                self.scc = Some(c1 || c2);
            }
            AmdInst::SLshlB32 { dst, src, shift } => {
                let a = self.read_ssrc(src, ip)?;
                let s = self.read_ssrc(shift, ip)? & 31;
                let r = a.wrapping_shl(s);
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, r);
                self.scc = Some(r != 0);
            }
            AmdInst::SAndB32 { dst, lhs, rhs } => {
                let a = self.read_ssrc(lhs, ip)?;
                let b = self.read_ssrc(rhs, ip)?;
                let r = a & b;
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, r);
                self.scc = Some(r != 0);
            }
            AmdInst::SOrB32 { dst, lhs, rhs } => {
                let a = self.read_ssrc(lhs, ip)?;
                let b = self.read_ssrc(rhs, ip)?;
                let r = a | b;
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, r);
                self.scc = Some(r != 0);
            }
            AmdInst::SXorB32 { dst, lhs, rhs } => {
                let a = self.read_ssrc(lhs, ip)?;
                let b = self.read_ssrc(rhs, ip)?;
                let r = a ^ b;
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, r);
                self.scc = Some(r != 0);
            }
            AmdInst::SMulI32 { dst, lhs, rhs } => {
                let a = self.read_ssrc(lhs, ip)?;
                let b = self.read_ssrc(rhs, ip)?;
                self.advance_wait_states(1);
                self.write_salu_sgpr(dst.0, a.wrapping_mul(b));
            }
            AmdInst::VUnary { op, dst, src } => {
                use amd_isa::UnaryOp as U;
                op.check(self.arch, dst, src)
                    .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
                let mut lo = [0u32; 64];
                let mut hi = [0u32; 64];
                for lane in 0..self.wave_sz {
                    let a = self.read_v_lane(src.0, lane, ip)?;
                    let x = f32::from_bits(a);
                    let out = match op {
                        U::U32ToF32 => (a as f32).to_bits(),
                        U::I32ToF32 => (a as i32 as f32).to_bits(),
                        U::F32ToI32 => x as i32 as u32,
                        U::F32ToU32 => x as u32,
                        U::Round => x.round_ties_even().to_bits(),
                        U::Floor => x.floor().to_bits(),
                        U::Ceil => x.ceil().to_bits(),
                        U::Trunc => x.trunc().to_bits(),
                        U::Sqrt => x.sqrt().to_bits(),
                        // Reference approximations, pending hardware ULP qualification.
                        U::Rsqrt => ((f64::from(x).sqrt().recip()) as f32).to_bits(),
                        U::Exp2 => x.exp2().to_bits(),
                        U::Log2 => (f64::from(x).log2() as f32).to_bits(),
                        U::F16ToF32 => half(a as u16).to_bits(),
                        U::F32ToF16 => to_half(x),
                        U::Round64
                        | U::Trunc64
                        | U::Floor64
                        | U::RcpF64
                        | U::SqrtF64
                        | U::RsqrtF64
                        | U::F64ToI32
                        | U::F64ToU32 => {
                            let b = self.read_v_lane(src.0 + 1, lane, ip)?;
                            let value = f64::from_bits(u64::from(a) | (u64::from(b) << 32));
                            let result = match op {
                                U::F64ToI32 => u64::from(value as i32 as u32),
                                U::F64ToU32 => u64::from(value as u32),
                                U::Round64 => value.round_ties_even().to_bits(),
                                U::Trunc64 => value.trunc().to_bits(),
                                U::Floor64 => value.floor().to_bits(),
                                U::SqrtF64 => value.sqrt().to_bits(),
                                U::RsqrtF64 => value.sqrt().recip().to_bits(),
                                _ => value.recip().to_bits(),
                            };
                            hi[lane] = (result >> 32) as u32;
                            result as u32
                        }
                        U::F64ToF32 => {
                            let b = self.read_v_lane(src.0 + 1, lane, ip)?;
                            (f64::from_bits((u64::from(b) << 32) | u64::from(a)) as f32).to_bits()
                        }
                        U::I32ToF64 | U::U32ToF64 | U::F32ToF64 => {
                            let y = if op == U::I32ToF64 {
                                f64::from(a as i32)
                            } else if op == U::U32ToF64 {
                                f64::from(a)
                            } else {
                                f64::from(x)
                            };
                            hi[lane] = (y.to_bits() >> 32) as u32;
                            y.to_bits() as u32
                        }
                    };
                    lo[lane] = out;
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &lo[..self.wave_sz]);
                if op.wide_dst() {
                    self.write_valu_vgpr(dst.0 + 1, &hi[..self.wave_sz]);
                }
            }
            AmdInst::VMovB32 { dst, src } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    *slot = self.read_vsrc_lane(src, lane, ip)?;
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VDot4U8 { dst, a, b, c } => {
                let mut vals = vec![0; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let x = self.read_v_lane(a.0, lane, ip)?.to_le_bytes();
                    let y = self.read_v_lane(b.0, lane, ip)?.to_le_bytes();
                    *slot = x
                        .into_iter()
                        .zip(y)
                        .fold(self.read_v_lane(c.0, lane, ip)?, |acc, (a, b)| {
                            acc.wrapping_add(u32::from(a) * u32::from(b))
                        });
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::PermlaneSwap {
                dst,
                src,
                half_wave,
            } => {
                if self.exec != u64::MAX || self.wave_sz != 64 {
                    return Err(SimError::InvalidLaunch("swap requires a full wave".into()));
                }
                let (mut d, mut s) = ([0; 64], [0; 64]);
                for lane in 0..64 {
                    d[lane] = self.read_v_lane(dst.0, lane, ip)?;
                    s[lane] = self.read_v_lane(src.0, lane, ip)?;
                }
                let stride = if half_wave { 32 } else { 16 };
                for start in (0..64).step_by(stride * 2) {
                    d[start + stride..start + 2 * stride]
                        .swap_with_slice(&mut s[start..start + stride]);
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &d);
                self.write_valu_vgpr(src.0, &s);
            }
            AmdInst::DppAdd { reg, perm } => {
                if self.exec != u64::MAX || self.wave_sz != 64 {
                    return Err(SimError::InvalidLaunch("DPP requires a full wave".into()));
                }
                let mut out = [0; 64];
                for (lane, result) in out.iter_mut().enumerate() {
                    let a = self.read_v_lane(reg.0, lane, ip)?;
                    let b = self.read_v_lane(reg.0, lane ^ perm.lane_xor(), ip)?;
                    *result = a.wrapping_add(b);
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(reg.0, &out);
            }
            AmdInst::PackedF32 { op, dst, a, b } => {
                use amd_isa::PackedF32Op as Op;
                let mut values = [vec![0; self.wave_sz], vec![0; self.wave_sz]];
                for (j, word) in values.iter_mut().enumerate() {
                    for (lane, result) in word.iter_mut().enumerate() {
                        let read = |r: amd_isa::Vgpr| {
                            self.read_v_lane(r.0 + j as u8, lane, ip)
                                .map(f32::from_bits)
                        };
                        let (x, y) = (read(a)?, read(b)?);
                        *result = match op {
                            Op::Add => x + y,
                            Op::Mul => x * y,
                            Op::Fma(c) => x.mul_add(y, read(c)?),
                        }
                        .to_bits();
                    }
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &values[0]);
                self.write_valu_vgpr(dst.0 + 1, &values[1]);
            }
            AmdInst::VFmaF32 { dst, a, b, c } => {
                let mut vals = vec![0; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let read =
                        |v: amd_isa::Vgpr| self.read_v_lane(v.0, lane, ip).map(f32::from_bits);
                    *slot = read(a)?.mul_add(read(b)?, read(c)?).to_bits();
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VMulF32 { dst, lhs, rhs }
            | AmdInst::VSubU32 { dst, lhs, rhs }
            | AmdInst::VAddF32 { dst, lhs, rhs }
            | AmdInst::VAddU32 { dst, lhs, rhs } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    *slot = match inst {
                        AmdInst::VSubU32 { .. } => a.wrapping_sub(b),
                        AmdInst::VAddF32 { .. } => {
                            (f32::from_bits(a) + f32::from_bits(b)).to_bits()
                        }
                        AmdInst::VMulF32 { .. } => {
                            (f32::from_bits(a) * f32::from_bits(b)).to_bits()
                        }
                        _ => a.wrapping_add(b),
                    };
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VLshrrevB32 { dst, shift, src } | AmdInst::VLshlrevB32 { dst, shift, src } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let sh = self.read_vsrc_lane(shift, lane, ip)? & 31;
                    let a = self.read_v_lane(src.0, lane, ip)?;
                    *slot = if matches!(inst, AmdInst::VLshrrevB32 { .. }) {
                        a >> sh
                    } else {
                        a.wrapping_shl(sh)
                    };
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VAndB32 { dst, lhs, rhs } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    *slot = a & b;
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VOrB32 { dst, lhs, rhs } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    *slot = a | b;
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VXorB32 { dst, lhs, rhs } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    *slot = a ^ b;
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VCmpLt { lhs, rhs, .. } | AmdInst::VCmpEqU32 { lhs, rhs } => {
                let mut mask = 0u64;
                for lane in 0..self.wave_sz {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    if match inst {
                        AmdInst::VCmpLt { signed: true, .. } => (a as i32) < (b as i32),
                        AmdInst::VCmpLt { .. } => a < b,
                        _ => a == b,
                    } {
                        mask |= 1u64 << lane;
                    }
                }
                self.advance_wait_states(1);
                if matches!(inst, AmdInst::VCmpLt { mask: true, .. }) {
                    self.exec &= mask;
                }
                self.vcc = Some(mask & self.exec);
                if self.arch.is_cdna() {
                    self.valu_vcc_to_valu = 2;
                    self.valu_vcc_to_readlane = 4;
                }
            }
            AmdInst::VCmpNeU32 { lhs, rhs } => {
                let mut mask = 0u64;
                for lane in 0..self.wave_sz {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    if a != b {
                        mask |= 1u64 << lane;
                    }
                }
                self.advance_wait_states(1);
                self.vcc = Some(mask & self.exec);
                if self.arch.is_cdna() {
                    self.valu_vcc_to_valu = 2;
                    self.valu_vcc_to_readlane = 4;
                }
            }
            AmdInst::VCndMaskB32 {
                dst,
                false_src,
                true_src,
            } => {
                let vcc = self.read_vcc(ip)?;
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let f_val = self.read_vsrc_lane(false_src, lane, ip)?;
                    let t_val = self.read_v_lane(true_src.0, lane, ip)?;
                    *slot = if (vcc & (1u64 << lane)) != 0 {
                        t_val
                    } else {
                        f_val
                    };
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VF64 { op, dst, a, b } => {
                use amd_isa::Fp64Op;
                inst.check_fp64(self.arch)
                    .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
                let mut lo = [0u32; 64];
                let mut hi = [0u32; 64];
                for lane in 0..self.wave_sz {
                    let read = |r: amd_isa::Vgpr| -> Result<f64, SimError> {
                        Ok(f64::from_bits(
                            u64::from(self.read_v_lane(r.0, lane, ip)?)
                                | (u64::from(self.read_v_lane(r.0 + 1, lane, ip)?) << 32),
                        ))
                    };
                    let (x, y) = (read(a)?, read(b)?);
                    let result = if self.round64 != 0 {
                        directed_double(x, y, op, self.round64)
                    } else {
                        match op {
                            Fp64Op::Add => x + y,
                            Fp64Op::Mul => x * y,
                            Fp64Op::Fma(c) => x.mul_add(y, read(c)?),
                        }
                    }
                    .to_bits();
                    lo[lane] = result as u32;
                    hi[lane] = (result >> 32) as u32;
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &lo[..self.wave_sz]);
                self.write_valu_vgpr(dst.0 + 1, &hi[..self.wave_sz]);
            }
            AmdInst::VTernary { op, dst, src } => {
                use amd_isa::TernaryOp as T;
                let mut vals = vec![0; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let [a, b, c] = src.map(|x| self.read_vsrc_lane(x, lane, ip));
                    let (a, b, c) = (a?, b?, c?);
                    *slot = match op {
                        T::AndOr => (a & b) | c,
                        T::Or3 => a | b | c,
                        T::Add3 => a.wrapping_add(b).wrapping_add(c),
                        T::ShlAdd => a.wrapping_shl(b).wrapping_add(c),
                        T::AddShl => a.wrapping_add(b).wrapping_shl(c),
                        T::ShlOr => a.wrapping_shl(b) | c,
                    };
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VMulLoU32 { dst, lhs, rhs } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_vsrc_lane(rhs, lane, ip)?;
                    *slot = a.wrapping_mul(b);
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VReadlaneB32 { dst, src, lane } => {
                if self.arch.is_cdna() {
                    let v_rem = self.valu_vgpr_to_readlane[usize::from(src.0)];
                    if v_rem > 0 {
                        return Err(SimError::WaitStateHazard {
                            ip,
                            detail: format!(
                                "CDNA3/4 Table 11: need {v_rem} wait state(s) (`s_nop 0`) after VALU write to v{} before v_readlane_b32",
                                src.0
                            ),
                        });
                    }
                    match lane {
                        ScalarSrc::Sgpr(r) if self.valu_sgpr_to_readlane[usize::from(r.0)] > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3/4 Table 11: need {} wait state(s) after VALU write to s{} before v_readlane_b32 lane select",
                                    self.valu_sgpr_to_readlane[usize::from(r.0)],
                                    r.0
                                ),
                            });
                        }
                        ScalarSrc::VccLo | ScalarSrc::VccHi if self.valu_vcc_to_readlane > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3/4 Table 11: need {} wait state(s) after VALU write to VCC before v_readlane_b32 lane select",
                                    self.valu_vcc_to_readlane
                                ),
                            });
                        }
                        _ => {}
                    }
                }
                let lane_sel = (self.read_ssrc(lane, ip)? as usize) & (self.wave_sz - 1);
                let val = self.read_v_lane(src.0, lane_sel, ip)?;
                self.advance_wait_states(1);
                let i = usize::from(dst.0);
                self.sgpr[i] = val;
                self.def_s[i] = true;
                if self.arch.is_cdna() {
                    self.valu_sgpr_to_valu[i] = 2;
                    self.valu_sgpr_to_readlane[i] = 4;
                    self.valu_sgpr_to_mem[i] = 5;
                }
            }
            AmdInst::SetM0(reg) => {
                self.m0 = reg.map(|r| self.read_s(r.0, ip)).transpose()?;
                self.advance_wait_states(1);
            }
            AmdInst::GlobalLoadLdsX4 { vaddr, saddr } => {
                let base = self
                    .m0
                    .ok_or_else(|| SimError::InvalidLaunch("missing LDS base".into()))?
                    as usize;
                if !base.is_multiple_of(16) || base + 1024 > panel.len() * 8 {
                    return Err(SimError::InvalidLaunch("invalid direct LDS range".into()));
                }
                let ptr = u64::from(self.read_s_for_mem(saddr.0, ip)?)
                    | (u64::from(self.read_s_for_mem(saddr.0 + 1, ip)?) << 32);
                for lane in 0..self.wave_sz {
                    let va = ptr.wrapping_add(u64::from(self.read_v_lane(vaddr.0, lane, ip)?));
                    if !va.is_multiple_of(16) {
                        return Err(SimError::MisalignedAccess { ip, addr: va });
                    }
                    for h in 0..2 {
                        let addr = va + 8 * h as u64;
                        self.pending_panel.push((
                            base / 8 + 2 * lane + h,
                            [mem.read_word(ip, addr, 4)?, mem.read_word(ip, addr + 4, 4)?],
                        ));
                    }
                }
                self.advance_wait_states(1);
            }
            AmdInst::SBarrier => {
                if self.m0.is_some() || !self.pending_panel.is_empty() {
                    return Err(SimError::InvalidLaunch(
                        "unfinished direct LDS phase".into(),
                    ));
                }
                self.advance_wait_states(1);
            }
            AmdInst::DsAdd { addr, data }
            | AmdInst::DsAddReturn { addr, data, .. }
            | AmdInst::DsAtomic { addr, data, .. } => {
                let mut values = vec![0; self.wave_sz];
                let mut seen = std::collections::HashSet::new();
                for (lane, old) in values.iter_mut().enumerate() {
                    if self.exec & (1 << lane) == 0 {
                        continue;
                    }
                    let byte = self.read_v_lane(addr.0, lane, ip)? as usize;
                    if !byte.is_multiple_of(4) || byte + 4 > shared.len() {
                        return Err(SimError::InvalidLaunch("invalid LDS atomic address".into()));
                    }
                    // Only one elected lane may observe the old value
                    // for a given bin in this instruction.
                    if matches!(inst, AmdInst::DsAddReturn { .. }) && !seen.insert(byte) {
                        return Err(SimError::InvalidLaunch(
                            "ambiguous atomic return order".into(),
                        ));
                    }
                    let warp = (self.first_lane + lane) / 32;
                    if mem.segments.is_some() {
                        return Err(SimError::InvalidLaunch(
                            "unsupported atomic under partial barriers".into(),
                        ));
                    }
                    if let Some(owners) = &mut mem.warp_owners {
                        SimMemory::record_lds(owners, byte, 4, warp, true, true)?;
                    }
                    if let Some(owners) = &mut mem.lds_owners {
                        SimMemory::record_lds(owners, byte, 4, self.first_lane + lane, true, true)?;
                    }
                    let slots = &mut shared[byte..byte + 4];
                    let mut word = [0; 4];
                    for (dst, src) in word.iter_mut().zip(slots.iter()) {
                        *dst = src.ok_or_else(|| {
                            SimError::InvalidLaunch("uninitialized LDS atomic".into())
                        })?;
                    }
                    *old = u32::from_le_bytes(word);
                    let rhs = self.read_v_lane(data.0, lane, ip)?;
                    let n = match inst {
                        AmdInst::DsAtomic {
                            op: amd_isa::LdsAtomic::Exchange,
                            ..
                        } => rhs,
                        AmdInst::DsAtomic {
                            op: amd_isa::LdsAtomic::Or,
                            ..
                        } => *old | rhs,
                        AmdInst::DsAtomic {
                            op: amd_isa::LdsAtomic::Increment,
                            ..
                        } => {
                            if *old >= rhs {
                                0
                            } else {
                                *old + 1
                            }
                        }
                        _ => old.wrapping_add(rhs),
                    };
                    for (dst, src) in slots.iter_mut().zip(n.to_le_bytes()) {
                        *dst = Some(src)
                    }
                }
                if let AmdInst::DsAddReturn { dst, .. } | AmdInst::DsAtomic { dst, .. } = inst {
                    self.pend_ds.push((dst.0, values));
                }
                self.advance_wait_states(1);
            }
            AmdInst::DsSingle {
                bytes,
                write,
                addr,
                data,
                offset,
            } => {
                let mut values = vec![0; self.wave_sz];
                for (lane, val) in values.iter_mut().enumerate() {
                    if self.exec & (1 << lane) == 0 {
                        continue;
                    }
                    let byte = self.read_v_lane(addr.0, lane, ip)? as usize + usize::from(offset);
                    let size = usize::from(bytes);
                    if !byte.is_multiple_of(size) || byte + size > shared.len() {
                        return Err(SimError::InvalidLaunch(format!(
                            "invalid LDS address {byte}"
                        )));
                    }
                    if let Some(owners) = &mut mem.segments {
                        for b in owners
                            .get_mut(byte..byte + size)
                            .ok_or_else(|| SimError::InvalidLaunch("segment bounds".into()))?
                        {
                            b.check(self.first_lane + lane, write, self.exec)?;
                        }
                    }
                    mem.check_lds(byte, size, self.first_lane + lane, write)?;
                    let slots = &mut shared[byte..byte + size];
                    if write {
                        let word = self.read_v_lane(data.0, lane, ip)?.to_le_bytes();
                        for (slot, b) in slots.iter_mut().zip(word) {
                            *slot = Some(b);
                        }
                    } else {
                        let mut word = [0u8; 4];
                        for (b, slot) in word.iter_mut().zip(slots) {
                            *b = slot.ok_or_else(|| {
                                SimError::InvalidLaunch("uninitialized LDS byte".into())
                            })?;
                        }
                        *val = u32::from_le_bytes(word);
                    }
                }
                if !write {
                    self.pend_ds.push((data.0, values));
                }
                self.advance_wait_states(1);
            }
            AmdInst::DsReadTr16 { addr, dst, offset } => {
                if self.exec != u64::MAX || self.wave_sz != 64 {
                    return Err(SimError::InvalidLaunch(
                        "transpose requires a full wave".into(),
                    ));
                }
                let mut lanes = [[0u32; 2]; 64];
                for (lane, words) in lanes.iter_mut().enumerate() {
                    let byte = self.read_v_lane(addr.0, lane, ip)? as usize + usize::from(offset);
                    if !byte.is_multiple_of(8) {
                        return Err(SimError::InvalidLaunch("unaligned transpose read".into()));
                    }
                    *words = panel.get(byte / 8).copied().flatten().ok_or_else(|| {
                        SimError::InvalidLaunch("unpublished transpose data".into())
                    })?;
                }
                let [lo, hi] = transpose_b16(&lanes);
                self.pend_ds.push((dst.0, lo));
                self.pend_ds.push((dst.0 + 1, hi));
                self.advance_wait_states(1);
            }
            AmdInst::Ds64 {
                write,
                addr,
                data,
                offset,
            } => {
                let mut words = [Vec::new(), Vec::new()];
                for lane in 0..self.wave_sz {
                    let byte = self.read_v_lane(addr.0, lane, ip)? as usize + usize::from(offset);
                    if !byte.is_multiple_of(8) || byte / 8 >= panel.len() {
                        return Err(SimError::InvalidLaunch(format!(
                            "invalid LDS address {byte}"
                        )));
                    }
                    let slot = &mut panel[byte / 8];
                    if write {
                        if slot.is_some() {
                            return Err(SimError::InvalidLaunch("concurrent LDS writers".into()));
                        }
                        *slot = Some([
                            self.read_v_lane(data.0, lane, ip)?,
                            self.read_v_lane(data.0 + 1, lane, ip)?,
                        ]);
                    } else {
                        let [lo, hi] = slot
                            .ok_or_else(|| SimError::InvalidLaunch("uninitialized LDS".into()))?;
                        words[0].push(lo);
                        words[1].push(hi);
                    }
                }
                if !write {
                    let [lo, hi] = words;
                    self.pend_ds.push((data.0, lo));
                    self.pend_ds.push((data.0 + 1, hi));
                }
                self.advance_wait_states(1);
            }
            AmdInst::Matrix { kind, acc, a, b } => self.matrix(ip, kind, acc.0, a.0, b.0)?,
            AmdInst::DsBpermuteB32 {
                dst,
                addr,
                data,
                offset,
            } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    if self.exec & (1u64 << lane) == 0 {
                        continue;
                    }
                    let byte_addr = self
                        .read_v_lane(addr.0, lane, ip)?
                        .wrapping_add(u32::from(offset));
                    let src_lane = (byte_addr >> 2) as usize;
                    if !byte_addr.is_multiple_of(4)
                        || src_lane >= self.wave_sz
                        || self.exec & (1u64 << src_lane) == 0
                    {
                        return Err(SimError::InvalidLaneAddress {
                            ip,
                            lane,
                            addr: byte_addr,
                        });
                    }
                    *slot = self.read_v_lane(data.0, src_lane, ip)?;
                }
                self.advance_wait_states(1);
                self.pend_ds.push((dst.0, vals));
            }
            AmdInst::GlobalAtomic {
                op,
                dst,
                vaddr,
                data,
                saddr,
            } => {
                use amd_isa::GlobalAtomicOp as A;
                let base = u64::from(self.read_s_for_mem(saddr.0, ip)?)
                    | (u64::from(self.read_s_for_mem(saddr.0 + 1, ip)?) << 32);
                let mut values = vec![0; self.wave_sz];
                let mut upper = if op.wide() {
                    vec![0; self.wave_sz]
                } else {
                    Vec::new()
                };
                // Pick one legal serialization of active lanes. Publish the
                // RMW indivisibly, but keep the result pending until vmcnt(0).
                for (lane, result) in values.iter_mut().enumerate() {
                    if self.exec & (1u64 << lane) == 0 {
                        continue;
                    }
                    let addr = base.wrapping_add(u64::from(self.read_v_lane(vaddr.0, lane, ip)?));
                    if let Some(a) = &mut mem.arena
                        && a.base == base
                    {
                        a.check(
                            addr,
                            if op.wide() { 8 } else { 4 },
                            self.first_lane + lane,
                            true,
                            true,
                        )?;
                    }
                    let old = mem.read_word(ip, addr, 4)?;
                    let x = self.read_v_lane(data.0, lane, ip)?;
                    let new = match op {
                        A::AddX2 | A::AddF64 => {
                            if !addr.is_multiple_of(8) {
                                return Err(SimError::InvalidLaunch(
                                    "unaligned wide atomic".into(),
                                ));
                            }
                            let hi = mem.read_word(ip, addr + 4, 4)?;
                            upper[lane] = hi;
                            let lhs = u64::from(old) | (u64::from(hi) << 32);
                            let rhs = u64::from(x)
                                | (u64::from(self.read_v_lane(data.0 + 1, lane, ip)?) << 32);
                            let sum = if op == A::AddX2 {
                                lhs.wrapping_add(rhs)
                            } else {
                                (f64::from_bits(lhs) + f64::from_bits(rhs)).to_bits()
                            };
                            mem.write_word(ip, addr + 4, (sum >> 32) as u32, 4)?;
                            sum as u32
                        }
                        A::Add => old.wrapping_add(x),
                        A::And => old & x,
                        A::Or => old | x,
                        A::Xor => old ^ x,
                        A::Swap => x,
                        A::CmpSwap => {
                            if old == self.read_v_lane(data.0 + 1, lane, ip)? {
                                x
                            } else {
                                old
                            }
                        }
                        A::SMin => (old as i32).min(x as i32) as u32,
                        A::SMax => (old as i32).max(x as i32) as u32,
                        A::UMin => old.min(x),
                        A::UMax => old.max(x),
                        A::Inc => {
                            if old >= x {
                                0
                            } else {
                                old + 1
                            }
                        }
                        A::Dec => {
                            if old == 0 || old > x {
                                x
                            } else {
                                old - 1
                            }
                        }
                        A::AddF32 => {
                            let ftz = |v: f32| {
                                if v.is_subnormal() {
                                    0.0f32.copysign(v)
                                } else {
                                    v
                                }
                            };
                            ftz(ftz(f32::from_bits(old)) + ftz(f32::from_bits(x))).to_bits()
                        }
                    };
                    mem.write_word(ip, addr, new, 4)?;
                    *result = old;
                }
                if op.wide() {
                    self.pend_vmem.push((dst.0 + 1, upper));
                }
                self.pend_vmem.push((dst.0, values));
                self.pend_stores.push(Vec::new());
                self.advance_wait_states(1);
            }
            AmdInst::GlobalLoadU32x2 {
                dst,
                vaddr,
                saddr,
                offset,
            }
            | AmdInst::GlobalLoadU32x4 {
                dst,
                vaddr,
                saddr,
                offset,
            }
            | AmdInst::GlobalLoadU8 {
                dst,
                vaddr,
                saddr,
                offset,
            }
            | AmdInst::GlobalLoadU16 {
                dst,
                vaddr,
                saddr,
                offset,
            }
            | AmdInst::GlobalLoadU32 {
                dst,
                vaddr,
                saddr,
                offset,
            } => {
                inst.check_global_tuple(self.arch)
                    .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
                let lo = self.read_s_for_mem(saddr.0, ip)?;
                let hi = self.read_s_for_mem(saddr.0 + 1, ip)?;
                let base_va = u64::from(lo) | (u64::from(hi) << 32);
                // Snapshot lane addresses before marking any register pending.
                // A legal tuple can overlap its own address operand.
                let mut addresses = [0u64; 64];
                for (lane, addr) in addresses[..self.wave_sz].iter_mut().enumerate() {
                    let v_off = self.read_v_lane(vaddr.0, lane, ip)?;
                    *addr = base_va
                        .wrapping_add(u64::from(v_off))
                        .wrapping_add_signed(i64::from(offset));
                    if inst.global_dwords() == 4 && !addr.is_multiple_of(16) {
                        return Err(SimError::MisalignedAccess { ip, addr: *addr });
                    }
                }
                for word in 0..inst.global_dwords() {
                    let vals = addresses[..self.wave_sz]
                        .iter()
                        .enumerate()
                        .map(|(lane, addr)| {
                            if self.exec & (1u64 << lane) == 0 {
                                Ok(0)
                            } else {
                                if let Some(a) = &mut mem.arena
                                    && a.base == base_va
                                {
                                    a.check(
                                        addr.wrapping_add(4 * u64::from(word)),
                                        inst.global_element_bytes(),
                                        self.first_lane + lane,
                                        false,
                                        false,
                                    )?;
                                }
                                mem.read_word(
                                    ip,
                                    addr.wrapping_add(4 * u64::from(word)),
                                    inst.global_element_bytes(),
                                )
                            }
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    self.pend_vmem.push((dst.0 + word, vals));
                }
                self.advance_wait_states(1);
            }
            AmdInst::GlobalStoreU32x2 {
                data,
                vaddr,
                saddr,
                offset,
            }
            | AmdInst::GlobalStoreU32x4 {
                vaddr,
                data,
                saddr,
                offset,
            }
            | AmdInst::GlobalStoreU8 {
                vaddr,
                data,
                saddr,
                offset,
            }
            | AmdInst::GlobalStoreU16 {
                vaddr,
                data,
                saddr,
                offset,
            }
            | AmdInst::GlobalStoreU32 {
                vaddr,
                data,
                saddr,
                offset,
            } => {
                inst.check_global_tuple(self.arch)
                    .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
                let lo = self.read_s_for_mem(saddr.0, ip)?;
                let hi = self.read_s_for_mem(saddr.0 + 1, ip)?;
                let base_va = u64::from(lo) | (u64::from(hi) << 32);
                let mut batch =
                    Vec::with_capacity(self.wave_sz * usize::from(inst.global_dwords()));
                for lane in 0..self.wave_sz {
                    if self.exec & (1u64 << lane) == 0 {
                        continue;
                    }
                    let v_off = self.read_v_lane(vaddr.0, lane, ip)?;
                    let ea = base_va
                        .wrapping_add(u64::from(v_off))
                        .wrapping_add_signed(i64::from(offset));
                    if let Some(a) = &mut mem.arena
                        && a.base == base_va
                    {
                        a.check(
                            ea,
                            inst.global_element_bytes() * usize::from(inst.global_dwords()),
                            self.first_lane + lane,
                            true,
                            false,
                        )?;
                    }
                    if let Some(written) = mem.scatter_writes.get_mut(&base_va)
                        && (inst.global_dwords() != 1
                            || inst.global_element_bytes() != 4
                            || !written.record(ea, ip, self.read_v_lane(data.0, lane, ip)?))
                    {
                        return Err(SimError::InvalidLaunch(
                            "overlapping or invalid scatter destinations".into(),
                        ));
                    }
                    if inst.global_dwords() == 4 && !ea.is_multiple_of(16) {
                        return Err(SimError::MisalignedAccess { ip, addr: ea });
                    }
                    for word in 0..inst.global_dwords() {
                        let val = self.read_v_lane(data.0 + word, lane, ip)?;
                        batch.push((
                            ea.wrapping_add(4 * u64::from(word)),
                            val,
                            inst.global_element_bytes(),
                        ));
                    }
                }
                self.advance_wait_states(1);
                self.pend_stores.push(batch);
            }
            other => {
                return Err(SimError::UnsupportedInstruction { ip, inst: other });
            }
        }
        Ok(false)
    }
}

/// Independently verifies `artifact`'s HSACO ELF bytes against its launch contract, decodes the
/// executable segment via the ELF-verifier-resolved file offset, then simulates a two-buffer
/// `u32` launch (`x` read-only, `y` output, both 256-byte guarded), checking input preservation
/// and guard integrity.
///
/// # Errors
/// Returns [`SimError`] on any launch mismatch, HSACO failure, decode failure, hazard, or bounds error.
pub fn simulate_two_buffer_u32(
    artifact: &AmdArtifact,
    grid_x: u32,
    input_x: &[u32],
    output_len: usize,
) -> Result<(Vec<u32>, SimReport), SimError> {
    simulate_buffers(
        artifact,
        grid_x,
        input_x,
        OutputInit::Zeroed(output_len),
        crate::AbiLayout::two_u32_buffers(),
    )
}

enum OutputInit<'a> {
    Zeroed(usize),
    Provided(&'a [u32]),
}

/// Like [`simulate_two_buffer_u32`], preserving the initial contents of the in/out binding.
pub fn simulate_two_buffer_inout_u32(
    artifact: &AmdArtifact,
    grid_x: u32,
    input_x: &[u32],
    initial_y: &[u32],
) -> Result<(Vec<u32>, SimReport), SimError> {
    simulate_buffers(
        artifact,
        grid_x,
        input_x,
        OutputInit::Provided(initial_y),
        crate::AbiLayout::two_u32_buffers(),
    )
}

/// Simulate a complete two-buffer FP32 pointwise launch.
pub fn simulate_pointwise_f32(
    artifact: &AmdArtifact,
    input: &[f32],
    initial: &[f32],
) -> Result<(Vec<f32>, SimReport), SimError> {
    if input.len() != initial.len() {
        return Err(SimError::InvalidLaunch("FP32 length mismatch".into()));
    }
    let grid = artifact
        .contract()
        .grid_for_f32(input.len(), 16)
        .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
    let bits = |s: &[f32]| s.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let (out, report) = simulate_buffers(
        artifact,
        grid,
        &bits(input),
        OutputInit::Provided(&bits(initial)),
        crate::AbiLayout::two_f32_buffers(),
    )?;
    Ok((out.into_iter().map(f32::from_bits).collect(), report))
}

fn simulate_buffers(
    artifact: &AmdArtifact,
    grid_x: u32,
    input_x: &[u32],
    initial_y: OutputInit<'_>,
    abi: crate::AbiLayout,
) -> Result<(Vec<u32>, SimReport), SimError> {
    let contract = artifact.contract();
    if contract.abi != abi {
        return Err(SimError::InvalidLaunch("unexpected buffer ABI".into()));
    }
    if grid_x == 0 || grid_x > contract.max_grid_x {
        return Err(SimError::InvalidLaunch(format!(
            "grid_x {grid_x} outside contract range 1..={}",
            contract.max_grid_x
        )));
    }
    let info = verify_hsaco_against_contract(artifact.hsaco_bytes(), artifact.target(), contract)
        .map_err(|e| SimError::HsacoVerify(e.to_string()))?;
    let code = artifact
        .hsaco_bytes()
        .get(info.code_file_offset..info.code_file_offset + info.code_bytes)
        .ok_or_else(|| SimError::HsacoVerify("entry code slice out of bounds".to_owned()))?;
    let insts = decode_program(artifact.target().arch(), code)
        .map_err(|e| SimError::Decode(e.to_string()))?;

    let mut x_bytes = Vec::with_capacity(input_x.len() * 4);
    for &v in input_x {
        x_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let y_init = match initial_y {
        OutputInit::Zeroed(len) => {
            let size = len
                .checked_mul(4)
                .ok_or_else(|| SimError::InvalidLaunch("output size overflow".to_owned()))?;
            let mut bytes = Vec::new();
            bytes
                .try_reserve_exact(size)
                .map_err(|_| SimError::InvalidLaunch("output size exceeds capacity".to_owned()))?;
            bytes.resize(size, 0);
            bytes
        }
        OutputInit::Provided(words) => words.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };

    let mut mem = SimMemory::new();
    let x_va = mem.alloc("x", &x_bytes, false);
    let y_va = mem.alloc("y", &y_init, true);
    let mut kernarg = [0u8; 16];
    kernarg[0..8].copy_from_slice(&x_va.to_le_bytes());
    kernarg[8..16].copy_from_slice(&y_va.to_le_bytes());
    let kernarg_va = mem.alloc("kernarg", &kernarg, false);

    let report = execute_decoded(
        artifact.target(),
        &info.descriptor,
        &insts,
        grid_x,
        contract.block_x,
        kernarg_va,
        &mut mem,
    )?;

    // Confirm input buffer x is bit-for-bit untouched.
    if mem.payload_at(x_va) != Some(x_bytes.as_slice()) {
        return Err(SimError::GuardCorrupted { buffer: "x_input" });
    }
    let out_bytes = mem
        .payload_at(y_va)
        .ok_or_else(|| SimError::InvalidLaunch("missing output buffer".to_owned()))?;
    let (chunks, _) = out_bytes.as_chunks::<4>();
    let output_y: Vec<u32> = chunks.iter().map(|c| u32::from_le_bytes(*c)).collect();
    Ok((output_y, report))
}

/// Independently verifies, decodes (via ELF-verifier-resolved file offset), and simulates a
/// minimal exit (`s_endpgm`) artifact.
///
/// # Errors
/// Returns [`SimError`] on verification, decode, or simulation failure.
pub fn simulate_minimal_exit(artifact: &AmdArtifact, grid_x: u32) -> Result<SimReport, SimError> {
    let info = verify_hsaco_against_contract(
        artifact.hsaco_bytes(),
        artifact.target(),
        artifact.contract(),
    )
    .map_err(|e| SimError::HsacoVerify(e.to_string()))?;
    let code = artifact
        .hsaco_bytes()
        .get(info.code_file_offset..info.code_file_offset + info.code_bytes)
        .ok_or_else(|| SimError::HsacoVerify("entry code slice out of bounds".to_owned()))?;
    let insts = decode_program(artifact.target().arch(), code)
        .map_err(|e| SimError::Decode(e.to_string()))?;
    let mut mem = SimMemory::new();
    execute_decoded(
        artifact.target(),
        &info.descriptor,
        &insts,
        grid_x,
        artifact.contract().block_x,
        0,
        &mut mem,
    )
}

#[test]
fn inactive_workgroups_do_not_gain_lds_visibility() -> Result<(), SimError> {
    let mut mem = SimMemory::new();
    mem.audit_lds(
        16,
        &[
            (5, SyncScope::Groups(2, false)),
            (7, SyncScope::Groups(1, true)),
        ]
        .into(),
    );
    mem.check_lds(0, 4, 0, true)?;
    mem.reset_owners(Some((5, 0)));
    assert!(mem.check_lds(0, 4, 1, false).is_err());
    mem.reset_owners(Some((7, 0)));
    mem.check_lds(0, 4, 1, false)?;
    assert!(mem.check_lds(0, 4, 32, false).is_err());
    mem.reset_owners(Some((5, 1)));
    mem.check_lds(0, 4, 32, false)
}

#[test]
fn segment_publication_orders_only_participating_lanes() -> Result<(), SimError> {
    let mut b = SegmentByte::default();
    let half = 0xffff;
    b.check(0, true, half)?;
    assert!(b.check(1, false, half).is_err());
    b.sync(half);
    b.check(1, false, half)?;
    assert!(b.check(16, false, half << 16).is_err());
    assert!(b.check(0, true, 1).is_err());
    b.check(0, true, half)?;
    assert!(b.check(1, false, half).is_err());
    b.sync(half << 16);
    assert!(b.check(16, false, half << 16).is_err());
    Ok(())
}
