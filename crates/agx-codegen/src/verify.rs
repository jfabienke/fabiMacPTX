// SPDX-License-Identifier: MIT OR Apache-2.0
//! Static pre-submit hazard, scoreboard, register-bounds, and control-flow verifier.
//!
//! Enforces the safety invariants required before any shader binary may be handed to a direct
//! AGX compute seam (direct IOKit IOGPU or Asahi DRM):
//! - Non-empty program terminating with `stop`.
//! - Every async `device_load` destination register must be waited (`wait slot`) before any
//!   subsequent read or write to that register (RAW/WAW hazard check).
//! - No pending async `device_load` or `device_store` may remain unwaited at `stop`.
//! - All register indices, 64-bit pairs, uniform slots, and branch targets must be in bounds.

use std::collections::BTreeSet;
use std::fmt;

use crate::isa::{AgxInst, BaseAddr, MAX_GPR, MAX_SCOREBOARD, Reg, Src, UniformReg};

/// Configuration limits for static verification of a single compute kernel.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifyLimits {
    /// Maximum 32-bit uniform register count bound by the USC descriptor (`0..=256`).
    pub uniform_regs: u16,
    /// Whether threadgroup (`local_load`/`local_store`) instructions are permitted.
    pub shared_memory_bytes: u32,
}

impl Default for VerifyLimits {
    fn default() -> Self {
        Self {
            uniform_regs: 16,
            shared_memory_bytes: 0,
        }
    }
}

/// Summary returned when static verification succeeds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VerifyReport {
    /// Total encoded byte length.
    pub code_bytes: usize,
    /// Number of instructions verified.
    pub instruction_count: usize,
    /// Number of 32-bit GPRs needed (`max_reg + 1`, rounded up to an even count, minimum 2).
    pub gpr_count: u8,
    /// Highest uniform register index referenced (`None` if no uniforms referenced).
    pub max_uniform_used: Option<u8>,
    /// Whether any `local_load` or `local_store` instruction was used.
    pub uses_shared_memory: bool,
}

/// Static pre-submit verification failure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum VerifyError {
    EmptyProgram,
    MissingStopTerminator,
    RegisterOutOfRange {
        pc: usize,
        reg: u8,
    },
    UniformOutOfRange {
        pc: usize,
        uniform: u8,
        limit: u16,
    },
    SharedMemoryNotDeclared {
        pc: usize,
    },
    InvalidScoreboard {
        pc: usize,
        slot: u8,
    },
    /// Instruction reads or overwrites a register with an in-flight async `device_load`.
    UnwaitedLoadHazard {
        pc: usize,
        reg: u8,
        pending_slot: u8,
    },
    /// `stop` reached while one or more async scoreboard slots are still in flight.
    PendingMemoryAtStop {
        pc: usize,
        pending_mask: u8,
    },
    InvalidRegion,
    /// Branch target is out of bounds or does not land on an instruction boundary.
    InvalidBranchTarget {
        pc: usize,
        target: i64,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyProgram => write!(f, "program is empty"),
            Self::MissingStopTerminator => write!(f, "program does not terminate with `stop`"),
            Self::RegisterOutOfRange { pc, reg } => {
                write!(f, "at +{pc:#x}: register r{reg} out of range")
            }
            Self::UniformOutOfRange { pc, uniform, limit } => {
                write!(
                    f,
                    "at +{pc:#x}: uniform u{uniform} exceeds declared count {limit}"
                )
            }
            Self::SharedMemoryNotDeclared { pc } => {
                write!(
                    f,
                    "at +{pc:#x}: local memory access without declared shared memory"
                )
            }
            Self::InvalidScoreboard { pc, slot } => {
                write!(f, "at +{pc:#x}: scoreboard slot {slot} > {MAX_SCOREBOARD}")
            }
            Self::UnwaitedLoadHazard {
                pc,
                reg,
                pending_slot,
            } => write!(
                f,
                "at +{pc:#x}: unwaited async load hazard on r{reg} (pending slot {pending_slot})"
            ),
            Self::PendingMemoryAtStop { pc, pending_mask } => write!(
                f,
                "at +{pc:#x}: `stop` reached with pending scoreboard mask {pending_mask:#04x}"
            ),
            Self::InvalidRegion => write!(
                f,
                "unbalanced execution mask, invalid loop, or outstanding memory at region boundary"
            ),
            Self::InvalidBranchTarget { pc, target } => {
                write!(f, "at +{pc:#x}: invalid branch target {target:#x}")
            }
        }
    }
}

impl std::error::Error for VerifyError {}

fn check_reg_use(
    pc: usize,
    reg: Reg,
    pending_reg_slot: &[Option<u8>; 128],
    max_gpr: &mut Option<u8>,
) -> Result<(), VerifyError> {
    let slots = reg.size.reg_slots();
    for delta in 0..slots {
        let Some(r) = reg.index.checked_add(delta) else {
            return Err(VerifyError::RegisterOutOfRange { pc, reg: reg.index });
        };
        if r > MAX_GPR {
            return Err(VerifyError::RegisterOutOfRange { pc, reg: r });
        }
        if let Some(slot) = pending_reg_slot[usize::from(r)] {
            return Err(VerifyError::UnwaitedLoadHazard {
                pc,
                reg: r,
                pending_slot: slot,
            });
        }
        *max_gpr = Some(max_gpr.map_or(r, |cur| cur.max(r)));
    }
    Ok(())
}

fn check_uniform(
    pc: usize,
    u: UniformReg,
    slots: u8,
    limit: u16,
    max_uniform: &mut Option<u8>,
) -> Result<(), VerifyError> {
    let end = u16::from(u.0) + u16::from(slots);
    if end > limit {
        return Err(VerifyError::UniformOutOfRange {
            pc,
            uniform: u.0,
            limit,
        });
    }
    let hi = u.0.saturating_add(slots.saturating_sub(1));
    *max_uniform = Some(max_uniform.map_or(hi, |cur| cur.max(hi)));
    Ok(())
}

fn check_src(
    pc: usize,
    src: Src,
    pending_reg_slot: &[Option<u8>; 128],
    limits: VerifyLimits,
    max_gpr: &mut Option<u8>,
    max_uniform: &mut Option<u8>,
) -> Result<(), VerifyError> {
    match src {
        Src::Reg(r) => check_reg_use(pc, r, pending_reg_slot, max_gpr),
        Src::Uniform(u) => check_uniform(pc, u, 1, limits.uniform_regs, max_uniform),
        Src::Imm16(_) => Ok(()),
    }
}

fn check_base(
    pc: usize,
    base: BaseAddr,
    pending_reg_slot: &[Option<u8>; 128],
    limits: VerifyLimits,
    max_gpr: &mut Option<u8>,
    max_uniform: &mut Option<u8>,
) -> Result<(), VerifyError> {
    match base {
        BaseAddr::UniformPair(u) => check_uniform(pc, u, 2, limits.uniform_regs, max_uniform),
        BaseAddr::RegPair(r) => check_reg_use(pc, Reg::r64(r), pending_reg_slot, max_gpr),
    }
}

/// Statically verifies a decoded G13 instruction stream before submission.
///
/// # Errors
/// Returns [`VerifyError`] if any hazard, bounds, scoreboard, or control-flow check fails.
pub fn verify_program(
    insts: &[AgxInst],
    limits: VerifyLimits,
) -> Result<VerifyReport, VerifyError> {
    if insts.is_empty() {
        return Err(VerifyError::EmptyProgram);
    }

    // Pass 1: collect valid instruction byte offsets.
    let mut offsets = BTreeSet::new();
    let mut pc = 0usize;
    for &inst in insts {
        offsets.insert(pc);
        pc += inst.byte_len();
    }
    let code_bytes = pc;

    if !matches!(insts.last(), Some(AgxInst::Stop)) {
        return Err(VerifyError::MissingStopTerminator);
    }

    crate::flow::links(insts).map_err(|_| VerifyError::InvalidRegion)?;
    // Pass 2: scoreboard hazard tracking, bounds checking, and branch target validation.
    let mut pending_reg_slot: [Option<u8>; 128] = [None; 128];
    let mut pending_slot_mask: u8 = 0;
    let mut max_gpr: Option<u8> = None;
    let mut max_uniform: Option<u8> = None;
    let mut uses_shared = false;

    pc = 0;
    for &inst in insts {
        let len = inst.byte_len();
        if inst.is_region() && pending_slot_mask != 0 {
            return Err(VerifyError::InvalidRegion);
        }
        match inst {
            AgxInst::LoopHead | AgxInst::EndMask => {}
            AgxInst::Mask { test, .. } | AgxInst::Repeat { test } => {
                check_reg_use(pc, test, &pending_reg_slot, &mut max_gpr)?
            }
            AgxInst::WarpSync { mask } => check_reg_use(pc, mask, &pending_reg_slot, &mut max_gpr)?,
            AgxInst::Trap
            | AgxInst::Nop
            | AgxInst::ThreadgroupBarrier
            | AgxInst::MemoryBarrier { .. } => {}
            AgxInst::Stop => {
                if pending_slot_mask != 0 {
                    return Err(VerifyError::PendingMemoryAtStop {
                        pc,
                        pending_mask: pending_slot_mask,
                    });
                }
            }
            AgxInst::Wait { slot } => {
                if slot > MAX_SCOREBOARD {
                    return Err(VerifyError::InvalidScoreboard { pc, slot });
                }
                pending_slot_mask &= !(1u8 << slot);
                for entry in &mut pending_reg_slot {
                    if *entry == Some(slot) {
                        *entry = None;
                    }
                }
            }
            AgxInst::MovImm32 { dst, .. } | AgxInst::GetSr { dst, .. } => {
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::Mov { dst, src } => {
                check_src(
                    pc,
                    src,
                    &pending_reg_slot,
                    limits,
                    &mut max_gpr,
                    &mut max_uniform,
                )?;
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::FUnary { dst, src: a, .. }
            | AgxInst::Warp { dst, src: a, .. }
            | AgxInst::IShl { dst, a, .. } => {
                check_reg_use(pc, a, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::IAdd { dst, a, b } => {
                check_src(
                    pc,
                    a,
                    &pending_reg_slot,
                    limits,
                    &mut max_gpr,
                    &mut max_uniform,
                )?;
                check_src(
                    pc,
                    b,
                    &pending_reg_slot,
                    limits,
                    &mut max_gpr,
                    &mut max_uniform,
                )?;
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::FAdd { dst, a, b } | AgxInst::FMul { dst, a, b } => {
                check_reg_use(pc, a, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, b, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::Word { dst, a, b, c, .. }
            | AgxInst::IMad { dst, a, b, c }
            | AgxInst::FFma { dst, a, b, c } => {
                check_reg_use(pc, a, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, b, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, c, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::DeviceLoad {
                dst,
                base,
                index,
                format,
                scoreboard,
                ..
            } => {
                if scoreboard > MAX_SCOREBOARD {
                    return Err(VerifyError::InvalidScoreboard {
                        pc,
                        slot: scoreboard,
                    });
                }
                check_base(
                    pc,
                    base,
                    &pending_reg_slot,
                    limits,
                    &mut max_gpr,
                    &mut max_uniform,
                )?;
                check_reg_use(pc, index, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
                let slots = dst.size.reg_slots().max(format.reg_slots());
                for delta in 0..slots {
                    let Some(r) = dst.index.checked_add(delta) else {
                        return Err(VerifyError::RegisterOutOfRange { pc, reg: dst.index });
                    };
                    if r > MAX_GPR {
                        return Err(VerifyError::RegisterOutOfRange { pc, reg: r });
                    }
                    pending_reg_slot[usize::from(r)] = Some(scoreboard);
                    max_gpr = Some(max_gpr.map_or(r, |cur| cur.max(r)));
                }
                pending_slot_mask |= 1u8 << scoreboard;
            }
            AgxInst::DeviceStore {
                src,
                base,
                index,
                scoreboard,
                ..
            } => {
                if scoreboard > MAX_SCOREBOARD {
                    return Err(VerifyError::InvalidScoreboard {
                        pc,
                        slot: scoreboard,
                    });
                }
                check_reg_use(pc, src, &pending_reg_slot, &mut max_gpr)?;
                check_base(
                    pc,
                    base,
                    &pending_reg_slot,
                    limits,
                    &mut max_gpr,
                    &mut max_uniform,
                )?;
                check_reg_use(pc, index, &pending_reg_slot, &mut max_gpr)?;
                pending_slot_mask |= 1u8 << scoreboard;
            }
            AgxInst::Atomic {
                dst, address, src, ..
            } => {
                if address.size == crate::RegSize::Bits32 {
                    if limits.shared_memory_bytes == 0 {
                        return Err(VerifyError::SharedMemoryNotDeclared { pc });
                    }
                    uses_shared = true;
                }
                for reg in [address, src, dst] {
                    check_reg_use(pc, reg, &pending_reg_slot, &mut max_gpr)?;
                }
                pending_reg_slot[usize::from(dst.index)] = Some(0);
                pending_slot_mask |= 1;
            }
            AgxInst::LocalLoad { dst, offset, .. } => {
                if limits.shared_memory_bytes == 0 {
                    return Err(VerifyError::SharedMemoryNotDeclared { pc });
                }
                uses_shared = true;
                check_reg_use(pc, offset, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, dst, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::LocalStore { src, offset, .. } => {
                if limits.shared_memory_bytes == 0 {
                    return Err(VerifyError::SharedMemoryNotDeclared { pc });
                }
                uses_shared = true;
                check_reg_use(pc, src, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, offset, &pending_reg_slot, &mut max_gpr)?;
            }
            AgxInst::JmpExecAny { rel_bytes } | AgxInst::JmpExecNone { rel_bytes } => {
                let target = (pc as i64) + i64::from(rel_bytes);
                if target < 0
                    || usize::try_from(target)
                        .ok()
                        .is_none_or(|t| !offsets.contains(&t))
                {
                    return Err(VerifyError::InvalidBranchTarget { pc, target });
                }
            }
            AgxInst::ICmpGeBranch { a, b, rel_bytes } => {
                check_reg_use(pc, a, &pending_reg_slot, &mut max_gpr)?;
                check_reg_use(pc, b, &pending_reg_slot, &mut max_gpr)?;
                let target = (pc as i64) + i64::from(rel_bytes);
                if target < 0
                    || usize::try_from(target)
                        .ok()
                        .is_none_or(|t| !offsets.contains(&t))
                {
                    return Err(VerifyError::InvalidBranchTarget { pc, target });
                }
            }
        }
        pc += len;
    }

    let raw_gprs = max_gpr.map_or(2, |m| m.saturating_add(1));
    let gpr_count = raw_gprs.max(2).next_multiple_of(2);

    Ok(VerifyReport {
        code_bytes,
        instruction_count: insts.len(),
        gpr_count,
        max_uniform_used: max_uniform,
        uses_shared_memory: uses_shared,
    })
}
