// SPDX-License-Identifier: MIT OR Apache-2.0
//! Physical register dependency, implicit special-register (`SCC`/`VCC`/`EXEC`/`M0`),
//! asynchronous completion counter (`SMEM`/`VMEM`/`DS`/`STORE`), and target-specific
//! instruction wait-state (CDNA3 MI300 ISA Table 11) hazard verifier.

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
    /// CDNA3 ISA Section 4.5 Table 11 wait-state countdowns (in wait-state slots remaining).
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
        if live_ins.enable_workgroup_id_x && target.arch() == AmdArch::Cdna3 {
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
        if self.arch == AmdArch::Cdna3 {
            let rem = self.valu_sgpr_to_mem[usize::from(r.0)];
            if rem > 0 {
                return Err(HazardError {
                    ip,
                    kind: "wait_state",
                    message: format!(
                        "CDNA3 Table 11 wait-state hazard: need {rem} more wait state(s) after VALU write to s{} before memory address read",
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
                if self.arch == AmdArch::Cdna3 {
                    match sc {
                        ScalarSrc::Sgpr(r) => {
                            let rem = self.valu_sgpr_to_valu[usize::from(r.0)];
                            if rem > 0 {
                                return Err(HazardError {
                                    ip,
                                    kind: "wait_state",
                                    message: format!(
                                        "CDNA3 Table 11 wait-state hazard: need {rem} more wait state(s) after VALU write to s{} before VALU scalar constant read",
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
                                    "CDNA3 Table 11 wait-state hazard: need {} more wait state(s) after VALU write to VCC before VALU explicit VCC constant read",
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

    /// Reserved hook for future LDS/GDS/indirect ops that consume `m0`.
    #[allow(dead_code)]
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
        if self.arch == AmdArch::Cdna3 {
            // CDNA3 MI300 ISA Section 4.5 Table 11:
            // VALU writes VGPR -> V_READLANE / V_READFIRSTLANE / V_WRITELANE reads VGPR = 1 wait state.
            self.valu_vgpr_to_readlane[usize::from(dst.0)] = 1;
        }
    }

    fn record_valu_sgpr_write(&mut self, dst: Sgpr) {
        let i = usize::from(dst.0);
        self.def_s[i] = true;
        if self.arch == AmdArch::Cdna3 {
            // CDNA3 MI300 ISA Section 4.5 Table 11:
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
        if self.arch == AmdArch::Cdna3 {
            self.valu_vcc_to_valu = 2;
            self.valu_vcc_to_readlane = 4;
        }
    }
}

/// Independently verifies physical register def-before-use, implicit special registers
/// (`SCC`, `VCC`, `EXEC`, `M0`), asynchronous memory/DS counters, CDNA3 Table 11 wait-state
/// separation rules, and straight-line single-exit `S_ENDPGM` termination.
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

    let mut st = HazardState::new(target, live_ins);
    let mut wait_count: usize = 0;

    for (ip, &inst) in insts.iter().enumerate() {
        let is_last = ip + 1 == insts.len();
        match inst {
            AmdInst::SEndpgm => {
                if !is_last {
                    return Err(HazardError {
                        ip,
                        kind: "control_flow",
                        message: "premature S_ENDPGM before end of straight-line kernel".to_owned(),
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
            AmdInst::VMovB32 { dst, src } => {
                st.check_exec_defined(ip)?;
                st.check_vsrc(src, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VAddU32 { dst, lhs, rhs }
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
            AmdInst::VLshlrevB32 { dst, shift, src } => {
                st.check_exec_defined(ip)?;
                st.check_vsrc(shift, ip)?;
                st.check_read_v(src, ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                st.record_valu_vgpr_write(dst);
            }
            AmdInst::VCmpEqU32 { lhs, rhs } | AmdInst::VCmpNeU32 { lhs, rhs } => {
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
                if st.arch == AmdArch::Cdna3 {
                    let v_rem = st.valu_vgpr_to_readlane[usize::from(src.0)];
                    if v_rem > 0 {
                        return Err(HazardError {
                            ip,
                            kind: "wait_state",
                            message: format!(
                                "CDNA3 Table 11 wait-state hazard: need {v_rem} more wait state(s) (`s_nop 0`) after VALU write to v{} before v_readlane_b32",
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
                                        "CDNA3 Table 11 wait-state hazard: need {s_rem} more wait state(s) after VALU write to s{} before v_readlane_b32 lane select",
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
                                    "CDNA3 Table 11 wait-state hazard: need {} more wait state(s) after VALU write to VCC before v_readlane_b32 lane select",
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
            AmdInst::GlobalLoadU32 {
                dst, vaddr, saddr, ..
            } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(vaddr, ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0), ip)?;
                st.check_read_s_for_mem(Sgpr(saddr.0 + 1), ip)?;
                st.check_write_v(dst, ip)?;
                st.advance_wait_states(1);
                let i = usize::from(dst.0);
                st.def_v[i] = true;
                st.pend_vmem_v[i] = true;
                st.valu_vgpr_to_readlane[i] = 0;
            }
            AmdInst::GlobalStoreU32 {
                vaddr, data, saddr, ..
            } => {
                st.check_exec_defined(ip)?;
                st.check_read_v(vaddr, ip)?;
                st.check_read_v(data, ip)?;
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
