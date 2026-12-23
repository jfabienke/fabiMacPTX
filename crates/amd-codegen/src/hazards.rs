// SPDX-License-Identifier: MIT OR Apache-2.0
//! Physical register dependency, implicit special-register (`SCC`/`VCC`/`EXEC`/`M0`),
//! asynchronous completion counter (`SMEM`/`VMEM`/`DS`/`STORE`), and target-specific
//! instruction wait-state (CDNA3/4 ISA Table 11) hazard verifier.

use amd_isa::{AmdArch, AmdInst, AmdTarget, ScalarSrc, Sgpr, VecSrc, Vgpr};

/// Hardware ABI live-in flags derived either from a [`crate::hsaco::AbiLayout`] or directly
/// from a decoded [`crate::hsaco::KernelDescriptor`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AbiLiveIns {
    pub enable_kernarg_ptr: bool,
    pub enable_workgroup_id_x: bool,
    pub enable_workitem_id_x: bool,
}

/// Physical hazard verification error.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HazardError {
    pub ip: usize,
    pub kind: &'static str,
    pub message: String,
}

impl std::fmt::Display for HazardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "inst {}: [{}] {}", self.ip, self.kind, self.message)
    }
}

impl std::error::Error for HazardError {}

struct HazardState {
    arch: AmdArch,
    def_s: [bool; 106],
    def_v: [bool; 256],
    /// Implicit scalar condition code (carry/nonzero). Undefined at kernel entry.
    def_scc: bool,
    /// Implicit vector condition code. Undefined at kernel entry.
    def_vcc: bool,
    /// Active execution mask. Always initialized by hardware at wave entry.
    def_exec: bool,
    /// Memory descriptor register `m0`. Undefined at kernel entry.
    def_m0: bool,
    /// Pending asynchronous completion trackers (distinct from instruction wait states).
    pend_smem_s: [bool; 106],
    pend_vmem_v: [bool; 256],
    pend_ds_v: [bool; 256],
    pend_stores: usize,
    /// CDNA3/4 ISA Section 4.5 Table 11 wait-state countdowns (in wait-state slots remaining).
    /// - VALU writes VGPR -> `V_READLANE` reads VGPR: 1 wait state.
    valu_vgpr_to_readlane: [u8; 256],
    /// - VALU writes SGPR -> VALU reads SGPR as scalar constant source: 2 wait states.
    valu_sgpr_to_valu: [u8; 106],
    /// - VALU writes SGPR -> `V_READLANE` reads SGPR as lane selector: 4 wait states.
    valu_sgpr_to_readlane: [u8; 106],
    /// - VALU writes SGPR -> SMEM/VMEM reads SGPR as base/saddr: 5 wait states.
    valu_sgpr_to_mem: [u8; 106],
    /// - VALU writes VCC -> VALU reads explicit `VccLo`/`VccHi` as scalar constant: 2 wait states.
    valu_vcc_to_valu: u8,
    /// - VALU writes VCC -> `V_READLANE` reads VCC as lane selector: 4 wait states.
    valu_vcc_to_readlane: u8,
}

impl HazardState {
    fn new(target: AmdTarget, live_ins: AbiLiveIns) -> Self {
        let mut s = Self {
            arch: target.arch(),
            def_s: [false; 106],
            def_v: [false; 256],
            def_scc: false,
            def_vcc: false,
            def_exec: true,
            def_m0: false,
            pend_smem_s: [false; 106],
            pend_vmem_v: [false; 256],
            pend_ds_v: [false; 256],
            pend_stores: 0,
            valu_vgpr_to_readlane: [0; 256],
            valu_sgpr_to_valu: [0; 106],
            valu_sgpr_to_readlane: [0; 106],
            valu_sgpr_to_mem: [0; 106],
            valu_vcc_to_valu: 0,
            valu_vcc_to_readlane: 0,
        };
        if live_ins.enable_kernarg_ptr {
            s.def_s[0] = true;
            s.def_s[1] = true;
        }
        if live_ins.enable_workgroup_id_x && target.arch().is_cdna() {
            let wg_s = if live_ins.enable_kernarg_ptr { 2 } else { 0 };
            s.def_s[wg_s] = true;
        }
        if live_ins.enable_workitem_id_x {
            s.def_v[0] = true;
        }
        s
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

    fn clear_sgpr_valu_waits(&mut self, i: usize) {
        self.valu_sgpr_to_valu[i] = 0;
        self.valu_sgpr_to_readlane[i] = 0;
        self.valu_sgpr_to_mem[i] = 0;
    }

    fn check_read_s(&self, r: Sgpr, ip: usize) -> Result<(), HazardError> {
        let i = usize::from(r.0);
        if i >= self.def_s.len() || !self.def_s[i] {
            return Err(HazardError {
                ip,
                kind: "undef",
                message: format!("read of undefined SGPR s{}", r.0),
            });
        }
        if self.pend_smem_s[i] {
            return Err(HazardError {
                ip,
                kind: "SMEM",
                message: format!("unwaited SMEM read hazard on s{}", r.0),
            });
        }
        Ok(())
    }

    fn check_read_s_for_mem(&self, r: Sgpr, ip: usize) -> Result<(), HazardError> {
        self.check_read_s(r, ip)?;
        if self.arch.is_cdna() {
            let rem = self.valu_sgpr_to_mem[usize::from(r.0)];
            if rem > 0 {
                return Err(HazardError {
                    ip,
                    kind: "wait_state",
                    message: format!(
                        "CDNA3/4 Table 11 wait-state hazard: need {rem} more wait state(s) after VALU write to s{} before memory address read",
                        r.0
                    ),
                });
            }
        }
        Ok(())
    }

    fn check_read_v(&self, v: Vgpr, ip: usize) -> Result<(), HazardError> {
        let i = usize::from(v.0);
        if !self.def_v[i] {
            return Err(HazardError {
                ip,
                kind: "undef",
                message: format!("read of undefined VGPR v{}", v.0),
            });
        }
        if self.pend_vmem_v[i] {
            return Err(HazardError {
                ip,
                kind: "VMEM",
                message: format!("unwaited VMEM read hazard on v{}", v.0),
            });
        }
        if self.pend_ds_v[i] {
            return Err(HazardError {
                ip,
                kind: "DS",
                message: format!("unwaited DS read hazard on v{}", v.0),
            });
        }
        Ok(())
    }

    fn check_write_s(&self, r: Sgpr, ip: usize) -> Result<(), HazardError> {
        let i = usize::from(r.0);
        if i >= self.pend_smem_s.len() || self.pend_smem_s[i] {
            return Err(HazardError {
                ip,
                kind: "SMEM",
                message: format!("WAW hazard overwriting pending SMEM target s{}", r.0),
            });
        }
        Ok(())
    }

    fn check_write_v(&self, v: Vgpr, ip: usize) -> Result<(), HazardError> {
        let i = usize::from(v.0);
        if self.pend_vmem_v[i] || self.pend_ds_v[i] {
            return Err(HazardError {
                ip,
                kind: "WAW",
                message: format!("WAW hazard overwriting pending async target v{}", v.0),
            });
        }
        Ok(())
    }

    fn check_ssrc(&self, src: ScalarSrc, ip: usize) -> Result<(), HazardError> {
        match src {
            ScalarSrc::Sgpr(r) => self.check_read_s(r, ip),
            ScalarSrc::VccLo | ScalarSrc::VccHi if !self.def_vcc => Err(HazardError {
                ip,
                kind: "undef",
                message: "read of undefined VCC".to_owned(),
            }),
            ScalarSrc::ExecLo | ScalarSrc::ExecHi if !self.def_exec => Err(HazardError {
                ip,
                kind: "undef",
                message: "read of undefined EXEC".to_owned(),
            }),
            _ => Ok(()),
        }
    }

    fn check_vsrc(&self, src: VecSrc, ip: usize) -> Result<(), HazardError> {
        match src {
            VecSrc::Scalar(sc) => {
                self.check_ssrc(sc, ip)?;
                if self.arch.is_cdna() {
                    match sc {
                        ScalarSrc::Sgpr(r) => {
                            let rem = self.valu_sgpr_to_valu[usize::from(r.0)];
                            if rem > 0 {
                                return Err(HazardError {
                                    ip,
                                    kind: "wait_state",
                                    message: format!(
                                        "CDNA3/4 Table 11 wait-state hazard: need {rem} more wait state(s) after VALU write to s{} before VALU scalar constant read",
                                        r.0
                                    ),
                                });
                            }
                        }
                        ScalarSrc::VccLo | ScalarSrc::VccHi if self.valu_vcc_to_valu > 0 => {
                            return Err(HazardError {
                                ip,
                                kind: "wait_state",
                                message: format!(
                                    "CDNA3/4 Table 11 wait-state hazard: need {} more wait state(s) after VALU write to VCC before VALU explicit VCC constant read",
                                    self.valu_vcc_to_valu
                                ),
                            });
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            VecSrc::Vgpr(v) => self.check_read_v(v, ip),
        }
    }

    fn check_exec_defined(&self, ip: usize) -> Result<(), HazardError> {
        if !self.def_exec {
            return Err(HazardError {
                ip,
                kind: "undef",
                message: "VALU/memory operation with undefined EXEC mask".to_owned(),
            });
        }
        Ok(())
    }

    fn check_m0_defined(&self, ip: usize) -> Result<(), HazardError> {
        if !self.def_m0 {
            return Err(HazardError {
                ip,
                kind: "undef",
                message: "read of undefined M0".to_owned(),
            });
        }
        Ok(())
    }

    fn record_valu_vgpr_write(&mut self, dst: Vgpr) {
        self.def_v[usize::from(dst.0)] = true;
        if self.arch.is_cdna() {
            // CDNA3/4 ISA Section 4.5 Table 11:
            // VALU writes VGPR -> V_READLANE / V_READFIRSTLANE / V_WRITELANE reads VGPR = 1 wait state.
            self.valu_vgpr_to_readlane[usize::from(dst.0)] = 1;
        }
    }

    fn record_valu_sgpr_write(&mut self, dst: Sgpr) {
        let i = usize::from(dst.0);
        self.def_s[i] = true;
        if self.arch.is_cdna() {
            // CDNA3/4 ISA Section 4.5 Table 11:
            // - VALU writes SGPR -> VALU reads SGPR as constant: 2 wait states.
            // - VALU writes SGPR -> V_READLANE reads SGPR lane select: 4 wait states.
            // - VALU writes SGPR -> SMEM/VMEM reads SGPR address: 5 wait states.
            self.valu_sgpr_to_valu[i] = 2;
            self.valu_sgpr_to_readlane[i] = 4;
            self.valu_sgpr_to_mem[i] = 5;
        }
    }

    fn record_valu_vcc_write(&mut self) {
        self.def_vcc = true;
        if self.arch.is_cdna() {
            self.valu_vcc_to_valu = 2;
            self.valu_vcc_to_readlane = 4;
        }
    }
}

/// Direct LDS uses 8 KiB pages. The explicit clearing stores in the
/// prologue cover any allocation beyond the first page. Count the last
/// work item as well as the instruction's immediate offset.
// One direct transfer writes a 1024-byte stripe per wave. Only four-wave
// workgroups are admitted for these K32 panels.
fn direct_planes(code: &[AmdInst]) -> usize {
    code.iter()
        .filter(|i| matches!(i, AmdInst::GlobalLoadLdsX4 { .. }))
        .count()
}

pub(crate) fn lds_size(code: &[AmdInst], block_x: u32) -> u32 {
    if code.iter().any(|i| {
        matches!(
            i,
            AmdInst::DsSingle { .. }
                | AmdInst::DsAdd { .. }
                | AmdInst::DsAddReturn { .. }
                | AmdInst::DsAtomic { .. }
        )
    }) {
        code.iter()
            .filter_map(|inst| match inst {
                AmdInst::DsSingle { offset, .. } => Some(u32::from(*offset) + block_x * 4),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            .max(8192)
            .next_multiple_of(8192)
    } else if code
        .iter()
        .any(|i| matches!(i, AmdInst::Ds64 { .. } | AmdInst::DsReadTr16 { .. }))
    {
        if code
            .iter()
            .any(|i| matches!(i,AmdInst::Matrix{kind,..} if kind.k()==32))
        {
            match direct_planes(code) {
                2 => 8192,
                8 => 32768,
                _ => 16384,
            }
        } else {
            4096.max(block_x * 8)
        }
    } else {
        0
    }
}

// Only the uniform LDS-clear prologue may batch word writes. v1 is
// the four-byte lane offset, v2 is zero, and no intervening instruction
// may consume the data or change EXEC. Require a drain at least every
// eight stores and a final drain before the workgroup barrier.
fn clear_end(code: &[AmdInst]) -> Option<usize> {
    use AmdInst as I;
    let mut ip = code
        .iter()
        .take_while(|i| matches!(i, I::SLoad64 { .. } | I::SLoad128 { .. }))
        .count();
    if !matches!(code.get(ip), Some(I::SWaitCnt(w)) if w.lgkmcnt==Some(0))
        || code.get(ip + 1) != Some(&crate::fp64::shift(1, 0, 2))
        || code.get(ip + 2) != Some(&crate::fp64::mov(2, 0))
    {
        return None;
    }
    ip += 3;
    let mut stride = 0;
    let mut count = 0;
    let mut pending = 0;
    loop {
        match code.get(ip)? {
            I::DsSingle {
                addr: Vgpr(1),
                data: Vgpr(2),
                bytes: 4,
                write: true,
                offset,
            } if pending < 8 => {
                if count == 1 {
                    stride = usize::from(*offset);
                    if !(256..=4096).contains(&stride) || !stride.is_multiple_of(256) {
                        return None;
                    }
                }
                if usize::from(*offset) != stride * count {
                    return None;
                }
                count += 1;
                pending += 1;
            }
            I::SWaitCnt(w) if pending > 0 && w.lgkmcnt == Some(0) => pending = 0,
            I::SBarrier if pending == 0 => return Some(ip),
            _ => return None,
        }
        ip += 1;
    }
}

// Only the checked two-bank loop can have a second M0 restore.
// Its following two address increments precede the combined barrier.
pub(crate) fn panel_handoff(code: &[AmdInst]) -> Option<usize> {
    code.iter()
        .enumerate()
        .filter(|(_, i)| matches!(i, AmdInst::SetM0(None)))
        .nth(1)
        .map(|(i, _)| i + 3)
}

// Prove distinct destinations from the lane-zero work-item ID and the
// unmodified SGPR plane bases. The loop has one VMEM publication phase.
fn verify_panel_bases(code: &[AmdInst], head: Option<usize>) -> Result<(), HazardError> {
    use AmdInst as I;
    let planes = direct_planes(code);
    let moves = code.iter().filter(|i| matches!(i, I::SetM0(_))).count();
    let transpose = code.iter().any(|op| matches!(op, I::DsReadTr16 { .. }));
    if planes == 0 && moves == 0 && !transpose {
        return Ok(());
    }
    let bad = || HazardError {
        ip: head.unwrap_or(0),
        kind: "LDS",
        message: "invalid M0 base, plane or publication sequence".into(),
    };
    let head = head.ok_or_else(bad)?;
    let banks = if panel_handoff(code).is_some() { 2 } else { 1 };
    if !matches!((planes, banks), (2 | 4, 1) | (4 | 8, 2))
        || moves != planes + banks
        || head < planes + 4
    {
        return Err(bad());
    }
    let setup = head - planes - 4;
    // Only the paired A write/read permutation is supported in the prologue.
    let mut xors = code[..setup]
        .iter()
        .filter(|op| matches!(op, I::VXorB32 { .. }));
    if let Some(first) = xors.next() {
        let xor = |dst, src| I::VXorB32 {
            dst: Vgpr(dst),
            lhs: VecSrc::Vgpr(Vgpr(src)),
            rhs: Vgpr(8),
        };
        if !transpose
            || banks != 2
            || *first != xor(14, 14)
            || xors.next() != Some(&xor(15, 11))
            || xors.next().is_some()
        {
            return Err(bad());
        }
    }
    // v0 must still hold the hardware work-item ID at the base calculation.
    if code[..setup].iter().any(|op| match op {
        I::SLoad128 { .. } | I::SLshlB32 { .. } | I::SWaitCnt(_) => false,
        I::VAddU32 { dst, .. }
        | I::VLshlrevB32 { dst, .. }
        | I::VLshrrevB32 { dst, .. }
        | I::VXorB32 { dst, .. }
        | I::VAndB32 { dst, .. }
        | I::VMovB32 { dst, .. } => dst.0 == 0,
        _ => true,
    }) {
        return Err(bad());
    }
    if !matches!(
        code[setup..setup + 4],
        [
            I::VLshlrevB32 {
                dst: Vgpr(12),
                src: Vgpr(0),
                shift: VecSrc::Scalar(ScalarSrc::InlineInt(4))
            },
            I::SNop { count: 0 },
            I::VReadlaneB32 {
                dst: Sgpr(10),
                src: Vgpr(12),
                lane: ScalarSrc::InlineInt(0)
            },
            I::SNop { count: 4 }
        ]
    ) {
        return Err(bad());
    }
    for j in 0..planes {
        let reg = Sgpr(10 + j as u8);
        if j > 0
            && code[setup + 3 + j]
                != (I::SAddU32 {
                    dst: reg,
                    lhs: ScalarSrc::Sgpr(Sgpr(10)),
                    rhs: ScalarSrc::Literal(j as u32 * 4096),
                })
        {
            return Err(bad());
        }
    }
    let width = planes / banks;
    let advance = |r| I::VAddU32 {
        dst: Vgpr(r),
        lhs: VecSrc::Vgpr(Vgpr(if transpose && matches!(r, 2 | 14) {
            7
        } else {
            5
        })),
        rhs: Vgpr(r),
    };
    let publish = [
        I::SWaitCnt(amd_isa::Cdna3WaitCnt::vmcnt(0)),
        I::SetM0(None),
        advance(2),
        advance(3),
        I::SBarrier,
    ];
    let mut ip = head;
    for bank in 0..banks {
        let start = bank * width;
        for (j, &addr) in [2, 3, 14, 15].iter().take(width).enumerate() {
            let triple = [
                I::SetM0(Some(Sgpr(10 + (start + j) as u8))),
                I::SNop { count: 0 },
                I::GlobalLoadLdsX4 {
                    vaddr: Vgpr(addr),
                    saddr: amd_isa::SgprPair(4),
                },
            ];
            if code.get(ip..ip + 3) != Some(&triple[..]) {
                return Err(bad());
            }
            ip += 3;
        }
        if width == 4 {
            if code.get(ip..ip + 2) != Some(&[advance(14), advance(15)][..]) {
                return Err(bad());
            }
            ip += 2;
        }
        if bank == 1 {
            // Only independent matrix operations can run with M0 still set.
            for _ in 0..width * width {
                if !matches!(code.get(ip), Some(I::Matrix { .. })) {
                    return Err(bad());
                }
                ip += 1;
            }
        }
        if code.get(ip..ip + publish.len()) != Some(&publish[..]) {
            return Err(bad());
        }
        ip += publish.len();
        if transpose || banks == 2 {
            for j in 0..width {
                for operand in 0..2 {
                    let plane = start + 2 * (j / 2) + operand;
                    let stripe = (1024 << operand) * (j % 2);
                    for half in 0..2 {
                        let base = plane * 4096 + stripe;
                        let dst = Vgpr((16 + 4 * (operand * width + j) + 2 * half) as u8);
                        let read = if transpose && operand == 1 {
                            I::DsReadTr16 {
                                addr: Vgpr(11),
                                dst,
                                offset: (base + 128 * half) as u16,
                            }
                        } else {
                            I::Ds64 {
                                write: false,
                                addr: Vgpr(10 + operand as u8),
                                data: dst,
                                offset: (base + 8 * half) as u16,
                            }
                        };
                        if code.get(ip) != Some(&read) {
                            return Err(bad());
                        }
                        ip += 1;
                    }
                }
            }
            if code.get(ip) != Some(&I::SWaitCnt(amd_isa::Cdna3WaitCnt::lgkmcnt(0))) {
                return Err(bad());
            }
            ip += 1;
        }
    }
    if banks == 2
        && (code.get(ip) != Some(&I::SBarrier)
            || code.iter().filter(|i| matches!(i, I::SBarrier)).count() != 3)
    {
        return Err(bad());
    }
    if code.iter().any(|i|matches!(i,I::Ds64{write:true,..}) || matches!(i,I::Ds64{offset,..}|I::DsReadTr16{offset,..} if usize::from(*offset)>=4096*planes))
        || (banks==2 && code.iter().filter(|i|matches!(i,I::Ds64{..}|I::DsReadTr16{..})).count()!=4*planes)
        || (transpose && code.iter().filter(|i|matches!(i,I::DsReadTr16{..})).count()!=2*planes)
    {return Err(bad());}
    Ok(())
}

// Publish an entire panel and synchronize readers before recycling it.
// MFMA accumulators occupy a dedicated suffix of the VGPR file.
pub(crate) fn cooperative(
    arch: AmdArch,
    code: &[AmdInst],
) -> Result<std::collections::BTreeMap<usize, usize>, HazardError> {
    use AmdInst as I;
    let direct = code.iter().any(|i| {
        matches!(
            i,
            I::DsSingle { .. } | I::DsAdd { .. } | I::DsAddReturn { .. } | I::DsAtomic { .. }
        )
    });
    let panel_bytes = if code
        .iter()
        .any(|i| matches!(i,I::Matrix{kind,..} if kind.k()==32))
    {
        if direct_planes(code) == 8 {
            32768
        } else {
            16384
        }
    } else {
        4096
    };
    let clear_end = clear_end(code).unwrap_or_default();
    let mut restricted = false;
    let mut saved = None;
    let mut reading = false;
    let mut touched = false;
    let mut pending = false;
    let mut pending_lds_load = false;
    let mut drain = 0u8;
    let mut shape = None;
    let first = code
        .iter()
        .filter_map(|i| {
            if let I::Matrix { acc, .. } = i {
                Some(acc.0)
            } else {
                None
            }
        })
        .min()
        .unwrap_or(255);
    let ordinary = code.iter().any(|i| {
        matches!(
            i,
            I::SMovB32 {
                dst: Sgpr(24..=31),
                ..
            }
        )
    }) && code.iter().any(|i| matches!(i, I::SBranchScc1(_)));
    let mut branches = std::collections::BTreeMap::new();
    let loop_ip = if ordinary {
        branches = verify_register_loops(arch, code)?;
        None
    } else {
        let start = counted_loop(arch, code)?;
        if let Some(head) = start
            && let Some(ip) = code.iter().position(|i| matches!(i, I::SBranchScc1(_)))
        {
            branches.insert(ip, head);
        }
        start
    };
    let exchange = code
        .iter()
        .any(|op| matches!(op, I::DppAdd { .. } | I::PermlaneSwap { .. }));
    if exchange
        && code.iter().any(|op| {
            matches!(
                op,
                I::ExecMove { .. } | I::VCmpLt { mask: true, .. } | I::SBranchScc1(_)
            )
        })
    {
        return Err(HazardError {
            ip: 0,
            kind: "exchange",
            message: "register exchange requires straight-line full EXEC".into(),
        });
    }
    let handoff = panel_handoff(code);
    if panel_bytes > 4096 {
        verify_panel_bases(code, loop_ip)?;
    }
    for (ip, &i) in code.iter().enumerate() {
        let bad = |s: &str| HazardError {
            ip,
            kind: "cooperative",
            message: s.into(),
        };
        // Restore after one access or two same-kind dwords, each drained.
        // No intervening SGPR write, branch, or unfinished transfer is legal.
        if let I::ExecMove { pair, restore } = i {
            if !arch.is_cdna() || pair.0 % 2 != 0 || pair.0 >= arch.max_sgpr() {
                return Err(bad("invalid EXEC pair"));
            }
            if restore {
                let Some((expected, outer)) = saved.take() else {
                    return Err(bad("unpaired EXEC restore"));
                };
                if expected != pair {
                    return Err(bad("mismatched EXEC restore"));
                }
                restricted = outer;
            } else {
                let paired = matches!(code.get(ip+1..ip+8),
                    Some([I::VCmpLt{mask:true,..},I::SNop{count:4},a,I::SWaitCnt(w),b,I::SWaitCnt(v),I::ExecMove{restore:true,..}])
                    if w.vmcnt==Some(0) && v.vmcnt==Some(0) && matches!((a,b),
                    (I::GlobalLoadU32{saddr:x,..},I::GlobalLoadU32{saddr:y,..}) |
                    (I::GlobalStoreU32{saddr:x,..},I::GlobalStoreU32{saddr:y,..}) if x==y && x.0!=pair.0));
                let grouped_reads = arch == AmdArch::Cdna4
                    && matches!(code.get(ip+1..ip+7),
                    Some([I::VCmpLt{mask:true,..},I::SNop{count:4},I::GlobalLoadU32{dst:lo,saddr:x,..},I::GlobalLoadU32{dst:hi,saddr:y,vaddr,..},I::SWaitCnt(w),I::ExecMove{restore:true,..}])
                    if w.vmcnt==Some(0) && x==y && x.0!=pair.0 && lo!=hi && lo!=vaddr);
                let split_store = arch == AmdArch::Cdna4
                    && matches!(code.get(ip+1..ip+7),
                    Some([I::VCmpLt{mask:true,..},I::SNop{count:4},I::GlobalStoreU32{vaddr:a,saddr:amd_isa::SgprPair(4),offset:0,..},I::GlobalStoreU32{vaddr:b,saddr:amd_isa::SgprPair(4),offset:4,..},I::SWaitCnt(w),I::ExecMove{restore:true,..}])
                    if w.vmcnt==Some(0) && pair.0!=4 && a==b);
                if saved.is_some()
                    || !split_store
                        && !grouped_reads
                        && !paired
                        && !matches!(code.get(ip+1..ip+6),Some([I::VCmpLt{mask:true,..},I::SNop{count:4},access,I::SWaitCnt(w),I::ExecMove{restore:true,..}]) if match access{
                            I::DsSingle{..}|I::DsAdd{..}|I::DsAddReturn{..} | I::DsAtomic{..}=>w.lgkmcnt==Some(0),
                            transfer if transfer.global_dwords()==1=>w.vmcnt==Some(0),
                            _=>false,
                        })
                {
                    return Err(bad("expected drained guarded transfers and EXEC restore"));
                }
                saved = Some((pair, restricted));
            }
        }
        if matches!(i, I::VCmpLt { mask: true, .. }) {
            restricted = true;
        }
        if restricted
            && !(ordinary
                && matches!(
                    i,
                    I::SBranchScc1(_)
                        | I::VReadlaneB32 {
                            dst: Sgpr(23),
                            lane: ScalarSrc::InlineInt(0),
                            ..
                        }
                ))
            && matches!(
                i,
                I::Ds64 { .. }
                    | I::DsReadTr16 { .. }
                    | I::GlobalLoadLdsX4 { .. }
                    | I::SetM0(_)
                    | I::SBarrier
                    | I::Matrix { .. }
                    | I::VReadlaneB32 { .. }
                    | I::SBranchScc1(_)
            )
        {
            return Err(bad("collective or backedge after EXEC narrowing"));
        }
        // CDNA4 Table 11. Require two explicit wait states at every exchange.
        if matches!(i, I::DppAdd { .. } | I::PermlaneSwap { .. })
            && (ip == 0 || !matches!(code[ip - 1], I::SNop { count: 1.. }))
        {
            return Err(bad("register exchange requires two wait states"));
        }
        i.check_cooperative(arch).map_err(|e| bad(&e.to_string()))?;
        if loop_ip == Some(ip) && (touched || reading || drain != 0) {
            return Err(bad("loop must start with clean panels and accumulators"));
        }
        match i {
            I::DsSingle { .. } if ip < clear_end => {}
            I::DsSingle { bytes, offset, .. } => {
                if offset % u16::from(bytes) != 0
                    || !matches!(code.get(ip+1),Some(I::SWaitCnt(w)) if w.lgkmcnt==Some(0))
                {
                    return Err(bad(
                        "expected aligned LDS word transfer followed by lgkmcnt(0)",
                    ));
                }
            }
            I::DsAdd { .. } | I::DsAddReturn { .. } | I::DsAtomic { .. } if !matches!(code.get(ip+1),Some(I::SWaitCnt(w)) if w.lgkmcnt==Some(0)) =>
            {
                return Err(bad("expected lgkmcnt(0) after shared atomic"));
            }
            I::SetM0(_) | I::GlobalLoadLdsX4 { .. }
                if direct
                    || ordinary
                    || panel_bytes == 4096
                    || (reading && handoff.is_none_or(|mid| ip >= mid)) =>
            {
                return Err(bad("direct load outside K32 write phase"));
            }
            I::GlobalLoadLdsX4 { .. } => {
                if !matches!(
                    code.get(ip.saturating_sub(2)..ip),
                    Some([I::SetM0(Some(_)), I::SNop { count: 0 }])
                ) {
                    return Err(bad("missing direct LDS base or wait state"));
                }
                touched = true;
                pending_lds_load = true;
            }
            I::SWaitCnt(w) if w.vmcnt == Some(0) && pending_lds_load => pending_lds_load = false,
            I::SBarrier if direct || ordinary => {}
            I::Ds64 { .. } | I::Matrix { .. } if direct => {
                return Err(bad("cannot mix direct LDS and cooperative panels"));
            }
            I::DsReadTr16 { .. } => {
                if direct || ordinary || panel_bytes == 4096 || !reading {
                    return Err(bad("transpose requires a published K32 panel"));
                }
                touched = true;
                pending = true;
            }
            I::Ds64 { write, offset, .. } => {
                if write == reading || offset % 8 != 0 || offset >= panel_bytes {
                    return Err(bad("invalid LDS transfer phase or offset"));
                }
                touched = true;
                pending = true;
            }
            I::SWaitCnt(w) if w.lgkmcnt == Some(0) => pending = false,
            I::SBarrier => {
                if !touched || pending || pending_lds_load {
                    return Err(bad("panel barrier requires completed transfers"));
                }
                touched = false;
                reading = handoff == Some(ip) || !reading;
            }
            I::SBranchScc1(_) | I::SEndpgm if reading || touched => {
                return Err(bad("incomplete LDS panel"));
            }
            _ => {}
        }
        match i {
            I::Matrix { kind, a, b, .. } => {
                if shape.replace(kind).is_some_and(|k| k != kind) || a.0 >= first || b.0 >= first {
                    return Err(bad("invalid MFMA forwarding"));
                }
                // CDNA3 ISA §7.5: 18 slots for FP64 to memory. Use 20 for all shapes.
                drain = 20;
            }
            I::SNop { count } => drain = drain.saturating_sub(count.saturating_add(1)),
            I::SWaitCnt(_) | I::SAddU32 { .. } | I::SBranchScc1(_) => {}
            _ if drain != 0 && crate::hsaco::register_high_water(&[i]).1 > u16::from(first) => {
                return Err(bad("MFMA accumulator not drained"));
            }
            _ => {}
        }
    }
    if drain != 0 {
        return Err(HazardError {
            ip: code.len(),
            kind: "cooperative",
            message: "missing MFMA drain".into(),
        });
    }
    Ok(branches)
}

/// General loops use reserved SGPRs as a strict stack of bounded counters.
/// Prove the exact instruction boundary, counter ownership and total cost
/// from the decoded bytes. The separate MFMA loop validator stays narrower.
fn verify_register_loops(
    arch: AmdArch,
    code: &[AmdInst],
) -> Result<std::collections::BTreeMap<usize, usize>, HazardError> {
    use AmdInst as I;
    let mut edges = std::collections::BTreeMap::new();
    let mut stack = Vec::new();
    // A scalar block may skip forward over one self-contained body.
    // Backward relays are an exact chain to the innermost countdown
    // header. Each relay clears SCC on fallthrough and consumes it on
    // a taken edge. No unrelated branch targets are admitted.
    let mut skip = None;
    let scalar = code.iter().any(|i| matches!(i,I::SBranchScc1(d) if *d>0));
    let mut words = 0i64;
    let mut work = 0u64;
    let mut weight = 1u64;
    let mut encoded = Vec::new();
    for (ip, &inst) in code.iter().enumerate() {
        let invalid = || HazardError {
            ip,
            kind: "control_flow",
            message: "invalid register countdown loop".into(),
        };
        if !arch.is_cdna() {
            return Err(invalid());
        }
        encoded.clear();
        amd_isa::encode_inst(arch, inst, &mut encoded).map_err(|_| invalid())?;
        words += (encoded.len() / 4) as i64;
        work = work.saturating_add(weight);
        if work > if scalar { 64_000_000 } else { 16_000_000 } {
            return Err(invalid());
        }
        if let Some((branch, end)) = skip {
            if words > end
                || matches!(
                    inst,
                    I::SBranchScc1(_)
                        | I::SMovB32 { .. }
                        | I::SAddU32 { .. }
                        | I::VReadlaneB32 { .. }
                        | I::SBarrier
                )
            {
                return Err(invalid());
            }
            if words == end {
                if !matches!(inst, I::SNop { count: 4 })
                    || ip < branch + 2
                    || ip + 1 >= code.len()
                    || matches!(
                        code[ip - 1],
                        I::VCmpLt { mask: true, .. } | I::SetRound64(1 | 2)
                    )
                {
                    return Err(invalid());
                }
                edges.insert(branch, ip + 1);
                skip = None;
            }
        }
        match inst {
            I::VReadlaneB32 {
                dst: Sgpr(23),
                lane: ScalarSrc::InlineInt(0),
                ..
            } if stack.len() == 1
                && matches!(code.get(ip+1..ip+4),Some([I::SNop{count:4},I::SAddU32{dst:Sgpr(23),lhs:ScalarSrc::Sgpr(Sgpr(23)),rhs:ScalarSrc::InlineInt(-1)},I::SBranchScc1(n)]) if *n>0) =>
                {}
            I::SAddU32 {
                dst: Sgpr(23),
                lhs: ScalarSrc::Sgpr(Sgpr(23)),
                rhs: ScalarSrc::InlineInt(-1),
            } if ip >= 2 && matches!(code[ip - 2], I::VReadlaneB32 { dst: Sgpr(23), .. }) => {}
            I::SAddU32 {
                dst: Sgpr(23),
                lhs: ScalarSrc::InlineInt(0),
                rhs: ScalarSrc::InlineInt(0),
            } if scalar
                && stack.len() == 1
                && matches!(code.get(ip+1),Some(I::SBranchScc1(d)) if *d<0) => {}
            I::SBranchScc1(d)
                if d > 0
                    && ip >= 3
                    && matches!(code[ip - 3], I::VReadlaneB32 { dst: Sgpr(23), .. }) =>
            {
                skip = Some((ip, words + i64::from(d)));
            }
            I::SBranchScc1(d)
                if d < 0
                    && ip > 0
                    && matches!(
                        code[ip - 1],
                        I::SAddU32 {
                            dst: Sgpr(23),
                            lhs: ScalarSrc::InlineInt(0),
                            rhs: ScalarSrc::InlineInt(0)
                        }
                    ) =>
            {
                let (_, head, start, _) = stack.last_mut().ok_or_else(invalid)?;
                if words + i64::from(d) != *start {
                    return Err(invalid());
                }
                edges.insert(ip, *head);
                *head = ip;
                *start = words - 1;
            }
            I::SMovB32 {
                dst: Sgpr(n),
                src: ScalarSrc::InlineInt(c),
            } if n == 24 + stack.len() as u8 && n <= 31 && (1..=63).contains(&c) => {
                stack.push((n, ip + 1, words, weight));
                weight = weight.saturating_mul(1 + c as u64);
            }
            I::SMovB32 {
                dst: Sgpr(n),
                src: ScalarSrc::Literal(c),
            } if n == 24 + stack.len() as u8 && n <= 31 && (65..=511).contains(&c) => {
                stack.push((n, ip + 1, words, weight));
                weight = weight.saturating_mul(1 + u64::from(c));
            }
            I::SAddU32 {
                dst,
                lhs: ScalarSrc::Sgpr(reg),
                rhs: ScalarSrc::InlineInt(-1),
            } if dst == reg
                && stack.last().is_some_and(|x| x.0 == dst.0)
                && matches!(code.get(ip + 1), Some(I::SBranchScc1(_))) => {}
            I::SBranchScc1(delta) => {
                let (n, head, start, parent) = stack.pop().ok_or_else(invalid)?;
                if ip < head + 3
                    || words + i64::from(delta) != start
                    || !matches!(code[ip-1],I::SAddU32{dst:Sgpr(d),..} if d==n)
                    || !matches!(code[ip - 2], I::SNop { count: 4 })
                {
                    return Err(invalid());
                }
                edges.insert(ip, head);
                weight = parent;
            }
            I::SLoad64 { dst, .. } if stack.is_empty() && dst.0 <= 20 => {}
            I::SLoad128 { dst, base, offset }
                if stack.is_empty()
                    && base.0 == 0
                    && matches!(dst.0, 4 | 8 | 12 | 16)
                    && offset == i32::from(dst.0 - 4) * 4 => {}
            I::ExecMove { pair, .. } if matches!(pair.0, 20 | 22) => {}
            I::VCmpLt { mask: true, .. }
                if !stack.is_empty()
                    && !matches!(
                        code.get(ip.wrapping_sub(1)),
                        Some(I::ExecMove { restore: false, .. })
                    ) =>
            {
                return Err(invalid());
            }
            I::SMovB32 { .. }
            | I::SAddU32 { .. }
            | I::SAddcU32 { .. }
            | I::SLshlB32 { .. }
            | I::SAndB32 { .. }
            | I::SOrB32 { .. }
            | I::SXorB32 { .. }
            | I::SMulI32 { .. }
            | I::SLoad64 { .. }
            | I::SLoad128 { .. }
            | I::VReadlaneB32 { .. }
            | I::ExecMove { .. }
            | I::Matrix { .. }
            | I::Ds64 { .. }
            | I::DsReadTr16 { .. } => return Err(invalid()),
            _ => {}
        }
    }
    if !stack.is_empty() || skip.is_some() {
        return Err(HazardError {
            ip: code.len(),
            kind: "control_flow",
            message: "unterminated register loop".into(),
        });
    }
    Ok(edges)
}

/// One finite backward edge. The loop ends in s_add_u32 counter,counter,-1,
/// which sets carry exactly when the pre-decrement value was nonzero.
fn counted_loop(arch: AmdArch, insts: &[AmdInst]) -> Result<Option<usize>, HazardError> {
    let mut start = None;
    for (ip, inst) in insts.iter().enumerate() {
        let AmdInst::SBranchScc1(delta) = *inst else {
            continue;
        };
        let invalid = || HazardError {
            ip,
            kind: "control_flow",
            message: "expected one bounded CDNA countdown loop".into(),
        };
        if !arch.is_cdna() || start.is_some() || delta >= -2 || ip < 3 {
            return Err(invalid());
        }
        let AmdInst::SAddU32 {
            dst,
            lhs: ScalarSrc::Sgpr(src),
            rhs: ScalarSrc::InlineInt(-1),
        } = insts[ip - 1]
        else {
            return Err(invalid());
        };
        if dst != src || dst != Sgpr(9) {
            return Err(invalid());
        }
        let mut words = 2i32;
        let mut j = ip - 1;
        while words < -i32::from(delta) {
            j = j.checked_sub(1).ok_or_else(invalid)?;
            words += match insts[j] {
                AmdInst::VF64 { .. }
                | AmdInst::Matrix { .. }
                | AmdInst::Ds64 { .. }
                | AmdInst::DsReadTr16 { .. }
                | AmdInst::GlobalLoadU32 { .. }
                | AmdInst::GlobalLoadU32x2 { .. }
                | AmdInst::GlobalLoadU32x4 { .. }
                | AmdInst::GlobalLoadLdsX4 { .. } => 2,
                AmdInst::SetM0(_) | AmdInst::SNop { count: 0 } => 1,
                AmdInst::VAddU32 {
                    lhs: VecSrc::Vgpr(_),
                    ..
                } => 1,
                AmdInst::SBarrier => 1,
                AmdInst::SWaitCnt(w)
                    if w == amd_isa::Cdna3WaitCnt::vmcnt(0)
                        || w == amd_isa::Cdna3WaitCnt::lgkmcnt(0) =>
                {
                    1
                }
                _ => return Err(invalid()),
            };
        }
        if words != -i32::from(delta) || j == 0 {
            return Err(invalid());
        }
        let AmdInst::SMovB32 { dst: Sgpr(9), src } = insts[j - 1] else {
            return Err(invalid());
        };
        let count = match src {
            ScalarSrc::InlineInt(n) if n >= 0 => n as u32,
            ScalarSrc::Literal(n) => n,
            _ => return Err(invalid()),
        };
        if count >= 4096 || (ip - j) * (count as usize + 1) > 1_000_000 {
            return Err(invalid());
        }
        start = Some(j);
    }
    Ok(start)
}

/// Independently verifies physical register def-before-use, implicit special registers
/// (`SCC`, `VCC`, `EXEC`, `M0`), asynchronous memory/DS counters, CDNA3/4 Table 11 wait-state
/// separation rules, a bounded countdown loop, and single-exit `S_ENDPGM` termination.
///
/// Returns the number of explicit wait instructions verified.
///
/// # Errors
/// Returns [`HazardError`] on any target invalidity, undefined register/flag read, unwaited
/// async counter, missing mandatory wait state, or premature/missing `S_ENDPGM`.
pub fn verify_hazards_with_live_ins(
    target: AmdTarget,
    live_ins: AbiLiveIns,
    insts: &[AmdInst],
) -> Result<usize, HazardError> {
    if let Err(e) = target.validate() {
        return Err(HazardError {
            ip: 0,
            kind: "target",
            message: e.to_string(),
        });
    }
    if insts.is_empty() {
        return Err(HazardError {
            ip: 0,
            kind: "control_flow",
            message: "empty instruction stream".to_owned(),
        });
    }

    let branches = cooperative(target.arch(), insts)?;
    let mut join = None;
    let mut st = HazardState::new(target, live_ins);
    let mut wait_count: usize = 0;

    for (ip, &inst) in insts.iter().enumerate() {
        let is_last = ip + 1 == insts.len();
        if join == Some(ip) {
            if st.pend_vmem_v.iter().any(|&v| v)
                || st.pend_ds_v.iter().any(|&v| v)
                || st.pend_stores != 0
            {
                return Err(HazardError {
                    ip,
                    kind: "control_flow",
                    message: "undrained scalar block".into(),
                });
            }
            // Only the work-item ID and read-only ABI definitions
            // may be used on both successors of a skipped block.
            st.def_v[1..].fill(false);
            st.def_vcc = false;
            st.def_scc = false;
            st.def_s[22..24].fill(false);
            join = None;
        }
        if matches!(inst,AmdInst::SBranchScc1(d) if d>0) {
            join = branches.get(&ip).copied();
        }
        inst.check_global_tuple(target.arch())
            .map_err(|e| HazardError {
                ip,
                kind: "global_tuple",
                message: e.to_string(),
            })?;
        match inst {
            AmdInst::SEndpgm => {
                if !is_last {
                    return Err(HazardError {
                        ip,
                        kind: "control_flow",
                        message: "premature S_ENDPGM before end of kernel".to_owned(),
                    });
                }
                if st.pend_stores > 0 {
                    return Err(HazardError {
                        ip,
                        kind: "STORE",
                        message: format!("{} unwaited global store(s) at S_ENDPGM", st.pend_stores),
                    });
                }
                if st.pend_smem_s.iter().any(|&p| p) {
                    return Err(HazardError {
                        ip,
                        kind: "SMEM",
                        message: "unwaited SMEM load at S_ENDPGM".to_owned(),
                    });
                }
                if st.pend_vmem_v.iter().any(|&p| p) {
                    return Err(HazardError {
                        ip,
                        kind: "VMEM",
                        message: "unwaited VMEM load at S_ENDPGM".to_owned(),
                    });
                }
                if st.pend_ds_v.iter().any(|&p| p) {
                    return Err(HazardError {
                        ip,
                        kind: "DS",
                        message: "unwaited DS operation at S_ENDPGM".to_owned(),
                    });
                }
            }
            AmdInst::SBranchScc1(_) => {
                if !st.def_scc
                    || st.pend_vmem_v.iter().any(|&v| v)
                    || st.pend_smem_s.iter().any(|&v| v)
                    || st.pend_ds_v.iter().any(|&v| v)
                    || st.pend_stores != 0
                {
                    return Err(HazardError {
                        ip,
                        kind: "control_flow",
                        message: "loop requires SCC and drained memory".into(),
                    });
                }
                st.advance_wait_states(1);
            }
            AmdInst::SetM0(reg) => {
                if let Some(r) = reg {
                    st.check_read_s(r, ip)?;
                }
                st.def_m0 = reg.is_some();
                st.advance_wait_states(1);
            }
            AmdInst::GlobalLoadLdsX4 { vaddr, saddr } => {
                st.check_m0_defined(ip)?;
                st.check_exec_defined(ip)?;
                st.check_read_v(vaddr, ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0), ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0 + 1), ip)?;
                st.advance_wait_states(1);
            }
            AmdInst::SBarrier => st.advance_wait_states(1),
            AmdInst::DsAdd { addr, data }
            | AmdInst::DsAddReturn { addr, data, .. }
            | AmdInst::DsAtomic { addr, data, .. } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(addr, ip)?;
                st.check_read_v(data, ip)?;
                if let AmdInst::DsAddReturn { dst, .. } | AmdInst::DsAtomic { dst, .. } = inst {
                    st.check_write_v(dst, ip)?;
                    st.pend_ds_v[dst.0 as usize] = true;
                    st.def_v[dst.0 as usize] = true;
                }
                st.advance_wait_states(1);
            }
            AmdInst::DsSingle { addr, data, .. }
            | AmdInst::Ds64 { addr, data, .. }
            | AmdInst::DsReadTr16 {
                addr, dst: data, ..
            } => {
                let write = matches!(
                    inst,
                    AmdInst::DsSingle { write: true, .. } | AmdInst::Ds64 { write: true, .. }
                );
                st.check_exec_defined(ip)?;
                st.check_read_v(addr, ip)?;
                for off in 0..if matches!(inst, AmdInst::DsSingle { .. }) {
                    1
                } else {
                    2
                } {
                    let r = Vgpr(data.0 + off);
                    if write {
                        st.check_read_v(r, ip)?;
                    } else {
                        st.check_write_v(r, ip)?;
                        st.pend_ds_v[r.0 as usize] = true;
                        st.def_v[r.0 as usize] = true;
                    }
                }
                st.advance_wait_states(1);
            }
            AmdInst::PermlaneSwap { dst, src, .. } => {
                st.check_exec_defined(ip)?;
                for reg in [dst, src] {
                    st.check_read_v(reg, ip)?;
                    st.check_write_v(reg, ip)?;
                }
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
                st.record_valu_vgpr_write(src);
            }
            AmdInst::DppAdd { reg, .. } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(reg, ip)?;
                st.check_write_v(reg, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(reg);
            }
            AmdInst::PackedF32 { op, dst, a, b } => {
                st.check_exec_defined(ip)?;
                for r in [a, b].into_iter().chain(op.addend()) {
                    st.check_read_v(r, ip)?;
                    st.check_read_v(Vgpr(r.0 + 1), ip)?;
                }
                let hi = Vgpr(dst.0 + 1);
                st.check_write_v(dst, ip)?;
                st.check_write_v(hi, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
                st.record_valu_vgpr_write(hi);
            }
            AmdInst::VDot4U8 { dst, a, b, c } | AmdInst::VFmaF32 { dst, a, b, c } => {
                st.check_exec_defined(ip)?;
                for v in [a, b, c] {
                    st.check_read_v(v, ip)?;
                }
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::Matrix { kind, acc, a, b } => {
                st.check_exec_defined(ip)?;
                for r in [a, b] {
                    for j in 0..kind.src_words() {
                        st.check_read_v(Vgpr(r.0 + j), ip)?;
                    }
                }
                for j in 0..kind.dst_words() {
                    let r = Vgpr(acc.0 + j);
                    st.check_read_v(r, ip)?;
                    st.check_write_v(r, ip)?;
                }
                st.advance_wait_states(1);
            }
            AmdInst::VF64 { op, dst, a, b } => {
                inst.check_fp64(target.arch()).map_err(|e| HazardError {
                    ip,
                    kind: "fp64_pair",
                    message: e.to_string(),
                })?;
                st.check_exec_defined(ip)?;
                for r in [a, b].into_iter().chain(op.addend()) {
                    st.check_read_v(r, ip)?;
                    st.check_read_v(Vgpr(r.0 + 1), ip)?;
                }
                st.advance_wait_states(1);
                for r in [dst, Vgpr(dst.0 + 1)] {
                    st.check_write_v(r, ip)?;
                    st.record_valu_vgpr_write(r);
                }
            }
            AmdInst::SetRound64(mode) => {
                // Keep MODE changes local to one operation. Two idle
                // states separate writes and all subsequent users.
                let begin = if mode == 0 { ip.saturating_sub(4) } else { ip };
                use AmdInst::{SNop, SetRound64, VF64};
                if !matches!(
                    insts.get(begin..begin + 6),
                    Some([
                        SetRound64(1 | 2),
                        SNop { count: 1 },
                        VF64 {
                            op: amd_isa::Fp64Op::Add | amd_isa::Fp64Op::Mul,
                            ..
                        },
                        SNop { count: 1 },
                        SetRound64(0),
                        SNop { count: 1 }
                    ])
                ) {
                    return Err(HazardError {
                        ip,
                        kind: "rounding",
                        message: "unbalanced FP64 rounding scope".into(),
                    });
                }
                st.advance_wait_states(1);
            }
            AmdInst::SNop { count } => {
                // `s_nop N` inserts N + 1 wait states.
                st.advance_wait_states(count.saturating_add(1));
            }
            AmdInst::SWaitCnt(wc) => {
                wait_count += 1;
                if wc.lgkmcnt == Some(0) {
                    st.pend_smem_s.fill(false);
                    st.pend_ds_v.fill(false);
                }
                if wc.vmcnt == Some(0) {
                    st.pend_vmem_v.fill(false);
                    st.pend_stores = 0;
                }
                st.advance_wait_states(1);
            }
            AmdInst::SWaitKmCnt(0) => {
                wait_count += 1;
                st.pend_smem_s.fill(false);
                st.advance_wait_states(1);
            }
            AmdInst::SWaitLoadCnt(0) => {
                wait_count += 1;
                st.pend_vmem_v.fill(false);
                st.advance_wait_states(1);
            }
            AmdInst::SWaitStoreCnt(0) => {
                wait_count += 1;
                st.pend_stores = 0;
                st.advance_wait_states(1);
            }
            AmdInst::SWaitDsCnt(0) => {
                wait_count += 1;
                st.pend_ds_v.fill(false);
                st.advance_wait_states(1);
            }
            AmdInst::SWaitKmCnt(_)
            | AmdInst::SWaitLoadCnt(_)
            | AmdInst::SWaitStoreCnt(_)
            | AmdInst::SWaitDsCnt(_)
            | AmdInst::SWaitAlu(_) => {
                wait_count += 1;
                st.advance_wait_states(1);
            }
            AmdInst::SLoad64 { dst, base, .. } => {
                st.check_read_s_for_mem(Sgpr(base.0), ip)?;
                st.check_read_s_for_mem(Sgpr(base.0 + 1), ip)?;
                for off in 0..2u8 {
                    st.check_write_s(Sgpr(dst.0 + off), ip)?;
                }
                st.advance_wait_states(1);
                for off in 0..2u8 {
                    let i = usize::from(dst.0 + off);
                    st.def_s[i] = true;
                    st.pend_smem_s[i] = true;
                    st.clear_sgpr_valu_waits(i);
                }
            }
            AmdInst::SLoad128 { dst, base, .. } => {
                st.check_read_s_for_mem(Sgpr(base.0), ip)?;
                st.check_read_s_for_mem(Sgpr(base.0 + 1), ip)?;
                for off in 0..4u8 {
                    st.check_write_s(Sgpr(dst.0 + off), ip)?;
                }
                st.advance_wait_states(1);
                for off in 0..4u8 {
                    let i = usize::from(dst.0 + off);
                    st.def_s[i] = true;
                    st.pend_smem_s[i] = true;
                    st.clear_sgpr_valu_waits(i);
                }
            }
            AmdInst::ExecMove { pair, restore } => {
                st.check_exec_defined(ip)?;
                for r in [pair.0, pair.0 + 1] {
                    if restore {
                        st.check_read_s(Sgpr(r), ip)?;
                    } else {
                        st.check_write_s(Sgpr(r), ip)?;
                        st.def_s[r as usize] = true;
                        st.clear_sgpr_valu_waits(r as usize);
                    }
                }
                st.advance_wait_states(1);
            }
            AmdInst::SMovB32 { dst, src } => {
                st.check_ssrc(src, ip)?;
                st.check_write_s(dst, ip)?;
                st.advance_wait_states(1);
                let i = usize::from(dst.0);
                st.def_s[i] = true;
                st.clear_sgpr_valu_waits(i);
            }
            AmdInst::SAddcU32 { dst, lhs, rhs } => {
                // Implicit carry input: SCC MUST have been produced by a prior SALU flag writer.
                if !st.def_scc {
                    return Err(HazardError {
                        ip,
                        kind: "undef",
                        message: "S_ADDC_U32 reads undefined implicit carry flag SCC".to_owned(),
                    });
                }
                st.check_ssrc(lhs, ip)?;
                st.check_ssrc(rhs, ip)?;
                st.check_write_s(dst, ip)?;
                st.advance_wait_states(1);
                let i = usize::from(dst.0);
                st.def_s[i] = true;
                st.def_scc = true;
                st.clear_sgpr_valu_waits(i);
            }
            AmdInst::SAddU32 { dst, lhs, rhs }
            | AmdInst::SAndB32 { dst, lhs, rhs }
            | AmdInst::SOrB32 { dst, lhs, rhs }
            | AmdInst::SXorB32 { dst, lhs, rhs } => {
                st.check_ssrc(lhs, ip)?;
                st.check_ssrc(rhs, ip)?;
                st.check_write_s(dst, ip)?;
                st.advance_wait_states(1);
                let i = usize::from(dst.0);
                st.def_s[i] = true;
                st.def_scc = true;
                st.clear_sgpr_valu_waits(i);
            }
            AmdInst::SLshlB32 { dst, src, shift } => {
                st.check_ssrc(src, ip)?;
                st.check_ssrc(shift, ip)?;
                st.check_write_s(dst, ip)?;
                st.advance_wait_states(1);
                let i = usize::from(dst.0);
                st.def_s[i] = true;
                st.def_scc = true;
                st.clear_sgpr_valu_waits(i);
            }
            AmdInst::SMulI32 { dst, lhs, rhs } => {
                // Note: S_MUL_I32 does NOT define SCC on CDNA3/RDNA4.
                st.check_ssrc(lhs, ip)?;
                st.check_ssrc(rhs, ip)?;
                st.check_write_s(dst, ip)?;
                st.advance_wait_states(1);
                let i = usize::from(dst.0);
                st.def_s[i] = true;
                st.clear_sgpr_valu_waits(i);
            }
            AmdInst::VUnary { op, dst, src } => {
                op.check(target.arch(), dst, src).map_err(|e| HazardError {
                    ip,
                    kind: "vop1",
                    message: e.to_string(),
                })?;
                st.check_exec_defined(ip)?;
                st.check_read_v(src, ip)?;
                if op.wide_src() {
                    st.check_read_v(Vgpr(src.0 + 1), ip)?;
                }
                st.advance_wait_states(1);
                for r in dst.0..=dst.0 + u8::from(op.wide_dst()) {
                    st.check_write_v(Vgpr(r), ip)?;
                    st.record_valu_vgpr_write(Vgpr(r));
                }
            }
            AmdInst::VMovB32 { dst, src } => {
                st.check_exec_defined(ip)?;
                st.check_vsrc(src, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VAddU32 { dst, lhs, rhs }
            | AmdInst::VMulF32 { dst, lhs, rhs }
            | AmdInst::VSubU32 { dst, lhs, rhs }
            | AmdInst::VAddF32 { dst, lhs, rhs }
            | AmdInst::VAndB32 { dst, lhs, rhs }
            | AmdInst::VOrB32 { dst, lhs, rhs }
            | AmdInst::VXorB32 { dst, lhs, rhs } => {
                st.check_exec_defined(ip)?;
                st.check_vsrc(lhs, ip)?;
                st.check_read_v(rhs, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VLshrrevB32 { dst, shift, src } | AmdInst::VLshlrevB32 { dst, shift, src } => {
                st.check_exec_defined(ip)?;
                st.check_vsrc(shift, ip)?;
                st.check_read_v(src, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VCmpLt { lhs, rhs, .. }
            | AmdInst::VCmpEqU32 { lhs, rhs }
            | AmdInst::VCmpNeU32 { lhs, rhs } => {
                st.check_exec_defined(ip)?;
                st.check_vsrc(lhs, ip)?;
                st.check_read_v(rhs, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vcc_write();
            }
            AmdInst::VCndMaskB32 {
                dst,
                false_src,
                true_src,
            } => {
                st.check_exec_defined(ip)?;
                if !st.def_vcc {
                    return Err(HazardError {
                        ip,
                        kind: "undef",
                        message: "V_CNDMASK_B32 reads undefined implicit VCC".to_owned(),
                    });
                }
                st.check_vsrc(false_src, ip)?;
                st.check_read_v(true_src, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VTernary { dst, src, .. } => {
                st.check_exec_defined(ip)?;
                for operand in src {
                    st.check_vsrc(operand, ip)?;
                }
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VMulLoU32 { dst, lhs, rhs } => {
                st.check_exec_defined(ip)?;
                st.check_vsrc(lhs, ip)?;
                st.check_vsrc(rhs, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VReadlaneB32 { dst, src, lane } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(src, ip)?;
                st.check_ssrc(lane, ip)?;
                if st.arch.is_cdna() {
                    let v_rem = st.valu_vgpr_to_readlane[usize::from(src.0)];
                    if v_rem > 0 {
                        return Err(HazardError {
                            ip,
                            kind: "wait_state",
                            message: format!(
                                "CDNA3/4 Table 11 wait-state hazard: need {v_rem} more wait state(s) (`s_nop 0`) after VALU write to v{} before v_readlane_b32",
                                src.0
                            ),
                        });
                    }
                    match lane {
                        ScalarSrc::Sgpr(r) => {
                            let s_rem = st.valu_sgpr_to_readlane[usize::from(r.0)];
                            if s_rem > 0 {
                                return Err(HazardError {
                                    ip,
                                    kind: "wait_state",
                                    message: format!(
                                        "CDNA3/4 Table 11 wait-state hazard: need {s_rem} more wait state(s) after VALU write to s{} before v_readlane_b32 lane select",
                                        r.0
                                    ),
                                });
                            }
                        }
                        ScalarSrc::VccLo | ScalarSrc::VccHi if st.valu_vcc_to_readlane > 0 => {
                            return Err(HazardError {
                                ip,
                                kind: "wait_state",
                                message: format!(
                                    "CDNA3/4 Table 11 wait-state hazard: need {} more wait state(s) after VALU write to VCC before v_readlane_b32 lane select",
                                    st.valu_vcc_to_readlane
                                ),
                            });
                        }
                        _ => {}
                    }
                }
                st.check_write_s(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_sgpr_write(dst);
            }
            AmdInst::DsBpermuteB32 {
                dst, addr, data, ..
            } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(addr, ip)?;
                st.check_read_v(data, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                let i = usize::from(dst.0);
                st.def_v[i] = true;
                st.pend_ds_v[i] = true;
                st.valu_vgpr_to_readlane[i] = 0;
            }
            AmdInst::GlobalAtomic {
                op,
                dst,
                vaddr,
                data,
                saddr,
            } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(vaddr, ip)?;
                st.check_read_v(data, ip)?;
                if op.wide() || op == amd_isa::GlobalAtomicOp::CmpSwap {
                    st.check_read_v(Vgpr(data.0 + 1), ip)?;
                }
                if op.wide() {
                    let high = Vgpr(dst.0 + 1);
                    st.check_write_v(high, ip)?;
                    let j = usize::from(high.0);
                    st.def_v[j] = true;
                    st.pend_vmem_v[j] = true;
                    st.valu_vgpr_to_readlane[j] = 0;
                }
                st.check_read_s_for_mem(Sgpr(saddr.0), ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0 + 1), ip)?;
                st.check_write_v(dst, ip)?;
                let i = usize::from(dst.0);
                st.def_v[i] = true;
                st.pend_vmem_v[i] = true;
                st.valu_vgpr_to_readlane[i] = 0;
                st.pend_stores += 1;
                st.advance_wait_states(1);
            }
            AmdInst::GlobalLoadU32x2 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU32x4 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU8 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU16 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU32 {
                dst, vaddr, saddr, ..
            } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(vaddr, ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0), ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0 + 1), ip)?;
                for word in 0..inst.global_dwords() {
                    let r = Vgpr(dst.0 + word);
                    st.check_write_v(r, ip)?;
                    let i = usize::from(r.0);
                    st.def_v[i] = true;
                    st.pend_vmem_v[i] = true;
                    st.valu_vgpr_to_readlane[i] = 0;
                }
                st.advance_wait_states(1);
            }
            AmdInst::GlobalStoreU32x2 {
                data, vaddr, saddr, ..
            }
            | AmdInst::GlobalStoreU32x4 {
                data, vaddr, saddr, ..
            }
            | AmdInst::GlobalStoreU8 {
                vaddr, data, saddr, ..
            }
            | AmdInst::GlobalStoreU16 {
                vaddr, data, saddr, ..
            }
            | AmdInst::GlobalStoreU32 {
                vaddr, data, saddr, ..
            } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(vaddr, ip)?;
                for word in 0..inst.global_dwords() {
                    st.check_read_v(Vgpr(data.0 + word), ip)?;
                }
                st.check_read_s_for_mem(Sgpr(saddr.0), ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0 + 1), ip)?;
                st.advance_wait_states(1);
                st.pend_stores += 1;
            }
        }
    }

    if !matches!(insts.last(), Some(AmdInst::SEndpgm)) {
        return Err(HazardError {
            ip: insts.len().saturating_sub(1),
            kind: "control_flow",
            message: "instruction stream does not end with S_ENDPGM".to_owned(),
        });
    }

    Ok(wait_count)
}

#[cfg(test)]
mod clear_tests {
    use super::{AmdArch, AmdInst as I, Vgpr, cooperative};
    use crate::fp64::{mov, shift};
    use amd_isa::Cdna3WaitCnt;

    #[test]
    fn only_bounded_drained_zero_fills_can_batch_lds_writes() {
        let drain = I::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0));
        let store = |offset| I::DsSingle {
            addr: Vgpr(1),
            data: Vgpr(2),
            bytes: 4,
            write: true,
            offset,
        };
        let mut code = vec![drain, shift(1, 0, 2), mov(2, 0)];
        code.extend((0..8).map(|i| store(i * 256)));
        code.extend([drain, I::SBarrier, I::SEndpgm]);
        assert!(cooperative(AmdArch::Cdna4, &code).is_ok());
        let mut ninth = code.clone();
        ninth.insert(11, store(2048));
        assert!(cooperative(AmdArch::Cdna4, &ninth).is_err());
        for (i, bad) in [(2, mov(2, 1)), (5, store(256)), (11, I::SNop { count: 0 })] {
            let mut altered = code.clone();
            altered[i] = bad;
            assert!(cooperative(AmdArch::Cdna4, &altered).is_err());
        }
    }
}
