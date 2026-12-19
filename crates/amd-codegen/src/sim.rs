// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline decoded AMD instruction simulator with explicit per-lane state, asynchronous
//! completion hazards, read-only input checks, and 256-byte guarded device allocations.

use std::fmt;

use amd_isa::{AmdArch, AmdInst, AmdTarget, ScalarSrc, VecSrc, decode_program};

use crate::artifact::AmdArtifact;
use crate::hsaco::{KernelDescriptor, verify_hsaco_against_contract};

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

    fn write_u32(&mut self, addr: u64, val: u32) -> bool {
        if !self.writable || !self.contains_range(addr, 4) {
            return false;
        }
        let off = (addr - self.base_va) as usize;
        self.storage[GUARD_BYTES + off..GUARD_BYTES + off + 4].copy_from_slice(&val.to_le_bytes());
        true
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

/// Bounded device memory containing distinct guarded buffers.
pub struct SimMemory {
    buffers: Vec<GuardedBuffer>,
    next_va: u64,
}

impl SimMemory {
    #[must_use]
    pub fn new() -> Self {
        Self {
            buffers: Vec::new(),
            next_va: 0x0001_0000_0000,
        }
    }

    /// Allocates a new 4 KiB-separated guarded buffer and returns its logical base VA.
    pub fn alloc(&mut self, name: &'static str, initial: &[u8], writable: bool) -> u64 {
        let va = self.next_va;
        let span = (initial.len() + 2 * GUARD_BYTES).next_multiple_of(4096) as u64;
        self.next_va = self.next_va.saturating_add(span.max(4096) + 4096);
        self.buffers
            .push(GuardedBuffer::new(name, va, initial, writable));
        va
    }

    fn read_u32(&self, ip: usize, addr: u64) -> Result<u32, SimError> {
        if !addr.is_multiple_of(4) {
            return Err(SimError::MisalignedAccess { ip, addr });
        }
        for b in &self.buffers {
            if let Some(slice) = b.read_bytes(addr, 4) {
                return Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]));
            }
        }
        Err(SimError::OutOfBounds {
            ip,
            addr,
            detail: "read outside any allocated buffer".to_owned(),
        })
    }

    fn write_u32(&mut self, ip: usize, addr: u64, val: u32) -> Result<(), SimError> {
        if !addr.is_multiple_of(4) {
            return Err(SimError::MisalignedAccess { ip, addr });
        }
        for b in &mut self.buffers {
            if b.contains_range(addr, 4) {
                if !b.writable {
                    return Err(SimError::WriteToReadOnly { ip, addr });
                }
                let _ = b.write_u32(addr, val);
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
/// asynchronous wait hazard enforcement, CDNA3 Table 11 wait-state separation rules, explicit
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
    let waves_per_wg = block_x / u32::from(target.wave_size());
    let enable_kernarg = kd.enable_kernarg_ptr();
    let enable_wg_x = kd.enable_workgroup_id_x();

    let mut waves_executed: u64 = 0;
    let mut instructions_executed: u64 = 0;

    for wg_x in 0..grid_x {
        for wave_idx in 0..waves_per_wg {
            waves_executed += 1;
            let mut st = WaveState::new(
                target,
                wave_sz,
                wg_x,
                wave_idx,
                kernarg_va,
                enable_kernarg,
                enable_wg_x,
            );

            let mut ended = false;
            for (ip, &inst) in insts.iter().enumerate() {
                instructions_executed += 1;
                if st.step(ip, inst, mem)? {
                    if ip + 1 != insts.len() {
                        return Err(SimError::InvalidLaunch(format!(
                            "inst {ip}: premature S_ENDPGM before end of straight-line shader"
                        )));
                    }
                    ended = true;
                    break;
                }
            }
            if !ended {
                return Err(SimError::InvalidLaunch(
                    "decoded program reached end without S_ENDPGM".to_owned(),
                ));
            }
        }
    }

    mem.verify_all_guards()?;
    Ok(SimReport {
        workgroups: grid_x,
        waves_executed,
        instructions_executed,
    })
}

struct WaveState {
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
    pend_vmem: Vec<(u8, Vec<u32>)>,
    pend_ds: Vec<(u8, Vec<u32>)>,
    pend_stores: Vec<Vec<(u64, u32)>>,
    // CDNA3 Table 11 wait-state countdowns (distinct from async counters).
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
        if enable_wg_x && target.arch() == AmdArch::Cdna3 {
            let wg_reg = if enable_kernarg { 2 } else { 0 };
            sgpr[wg_reg] = wg_x;
            def_s[wg_reg] = true;
        }
        for (lane, lane_v) in vgpr.iter_mut().enumerate() {
            lane_v[0] = wave_idx * u32::from(target.wave_size()) + (lane as u32);
        }
        def_v[0] = true;
        Self {
            arch: target.arch(),
            wave_sz,
            sgpr,
            def_s,
            vgpr,
            def_v,
            vcc: None,
            scc: None,
            exec,
            pend_smem: Vec::new(),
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
        if self.arch == AmdArch::Cdna3 {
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
                if self.arch == AmdArch::Cdna3 {
                    match sc {
                        ScalarSrc::Sgpr(r) if self.valu_sgpr_to_valu[usize::from(r.0)] > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3 Table 11: need {} wait state(s) after VALU write to s{} before VALU scalar constant read",
                                    self.valu_sgpr_to_valu[usize::from(r.0)],
                                    r.0
                                ),
                            });
                        }
                        ScalarSrc::VccLo | ScalarSrc::VccHi if self.valu_vcc_to_valu > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3 Table 11: need {} wait state(s) after VALU write to VCC before VALU explicit VCC constant read",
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
        if self.arch == AmdArch::Cdna3 {
            self.valu_vgpr_to_readlane[i] = 1;
        }
    }

    fn step(&mut self, ip: usize, inst: AmdInst, mem: &mut SimMemory) -> Result<bool, SimError> {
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
                    for (r, vals) in self.pend_vmem.drain(..) {
                        let i = usize::from(r);
                        for (lane, &v) in vals.iter().enumerate() {
                            self.vgpr[lane][i] = v;
                        }
                        self.def_v[i] = true;
                        self.valu_vgpr_to_readlane[i] = 0;
                    }
                    for batch in self.pend_stores.drain(..) {
                        for (addr, val) in batch {
                            mem.write_u32(ip, addr, val)?;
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
                    for (addr, val) in batch {
                        mem.write_u32(ip, addr, val)?;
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
                    *slot = mem.read_u32(ip, addr + (w as u64) * 4)?;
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
                    *slot = mem.read_u32(ip, addr + (w as u64) * 4)?;
                }
                self.advance_wait_states(1);
                for (w, val) in loaded.into_iter().enumerate() {
                    self.pend_smem.push((dst.0 + (w as u8), val));
                }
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
            AmdInst::VMovB32 { dst, src } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    *slot = self.read_vsrc_lane(src, lane, ip)?;
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VAddU32 { dst, lhs, rhs } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    *slot = a.wrapping_add(b);
                }
                self.advance_wait_states(1);
                self.write_valu_vgpr(dst.0, &vals);
            }
            AmdInst::VLshlrevB32 { dst, shift, src } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let sh = self.read_vsrc_lane(shift, lane, ip)? & 31;
                    let a = self.read_v_lane(src.0, lane, ip)?;
                    *slot = a.wrapping_shl(sh);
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
            AmdInst::VCmpEqU32 { lhs, rhs } => {
                let mut mask = 0u64;
                for lane in 0..self.wave_sz {
                    let a = self.read_vsrc_lane(lhs, lane, ip)?;
                    let b = self.read_v_lane(rhs.0, lane, ip)?;
                    if a == b {
                        mask |= 1u64 << lane;
                    }
                }
                self.advance_wait_states(1);
                self.vcc = Some(mask);
                if self.arch == AmdArch::Cdna3 {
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
                self.vcc = Some(mask);
                if self.arch == AmdArch::Cdna3 {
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
                if self.arch == AmdArch::Cdna3 {
                    let v_rem = self.valu_vgpr_to_readlane[usize::from(src.0)];
                    if v_rem > 0 {
                        return Err(SimError::WaitStateHazard {
                            ip,
                            detail: format!(
                                "CDNA3 Table 11: need {v_rem} wait state(s) (`s_nop 0`) after VALU write to v{} before v_readlane_b32",
                                src.0
                            ),
                        });
                    }
                    match lane {
                        ScalarSrc::Sgpr(r) if self.valu_sgpr_to_readlane[usize::from(r.0)] > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3 Table 11: need {} wait state(s) after VALU write to s{} before v_readlane_b32 lane select",
                                    self.valu_sgpr_to_readlane[usize::from(r.0)],
                                    r.0
                                ),
                            });
                        }
                        ScalarSrc::VccLo | ScalarSrc::VccHi if self.valu_vcc_to_readlane > 0 => {
                            return Err(SimError::WaitStateHazard {
                                ip,
                                detail: format!(
                                    "CDNA3 Table 11: need {} wait state(s) after VALU write to VCC before v_readlane_b32 lane select",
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
                if self.arch == AmdArch::Cdna3 {
                    self.valu_sgpr_to_valu[i] = 2;
                    self.valu_sgpr_to_readlane[i] = 4;
                    self.valu_sgpr_to_mem[i] = 5;
                }
            }
            AmdInst::DsBpermuteB32 {
                dst,
                addr,
                data,
                offset,
            } => {
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let byte_addr = self
                        .read_v_lane(addr.0, lane, ip)?
                        .wrapping_add(u32::from(offset));
                    let src_lane = (byte_addr >> 2) as usize;
                    if !byte_addr.is_multiple_of(4) || src_lane >= self.wave_sz {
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
            AmdInst::GlobalLoadU32 {
                dst,
                vaddr,
                saddr,
                offset,
            } => {
                let lo = self.read_s_for_mem(saddr.0, ip)?;
                let hi = self.read_s_for_mem(saddr.0 + 1, ip)?;
                let base_va = u64::from(lo) | (u64::from(hi) << 32);
                let mut vals = vec![0u32; self.wave_sz];
                for (lane, slot) in vals.iter_mut().enumerate() {
                    let v_off = self.read_v_lane(vaddr.0, lane, ip)?;
                    let ea = base_va
                        .wrapping_add(u64::from(v_off))
                        .wrapping_add_signed(i64::from(offset));
                    *slot = mem.read_u32(ip, ea)?;
                }
                self.advance_wait_states(1);
                self.pend_vmem.push((dst.0, vals));
            }
            AmdInst::GlobalStoreU32 {
                vaddr,
                data,
                saddr,
                offset,
            } => {
                let lo = self.read_s_for_mem(saddr.0, ip)?;
                let hi = self.read_s_for_mem(saddr.0 + 1, ip)?;
                let base_va = u64::from(lo) | (u64::from(hi) << 32);
                let mut batch = Vec::with_capacity(self.wave_sz);
                for lane in 0..self.wave_sz {
                    let v_off = self.read_v_lane(vaddr.0, lane, ip)?;
                    let val = self.read_v_lane(data.0, lane, ip)?;
                    let ea = base_va
                        .wrapping_add(u64::from(v_off))
                        .wrapping_add_signed(i64::from(offset));
                    batch.push((ea, val));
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
    let contract = artifact.contract();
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
    let y_init = vec![0u8; output_len * 4];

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
