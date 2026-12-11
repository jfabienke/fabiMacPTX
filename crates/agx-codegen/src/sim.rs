// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic offline Apple G13 AGX functional simulator.
//!
//! Executes encoded [`crate::AgxBinary`] bytes directly (decoding each instruction from the wire
//! format) with an explicit async scoreboard model (`Wait` commits pending `DeviceLoad` writes)
//! and bounded instruction budgets so encoded binaries can be verified bit-for-bit against CPU
//! references before any live Apple Silicon hardware submission.

use std::collections::BTreeMap;
use std::fmt;

use crate::AgxBinary;
use crate::decode::decode_program;
use crate::isa::{AgxInst, BaseAddr, CodecError, MemFormat, Reg, RegSize, Src, SysReg};

/// Simulated GPU device memory + uniform register file.
#[derive(Clone, Debug)]
pub struct SimMemory {
    /// Base GPU virtual address of the simulated device arena.
    pub base_va: u64,
    /// Contiguous device memory bytes starting at `base_va`.
    pub device: Vec<u8>,
    /// Preloaded 32-bit uniform registers (`u0..`).
    pub uniforms: Vec<u32>,
    /// Threadgroup shared memory size in bytes.
    pub shared_bytes: usize,
}

impl SimMemory {
    /// Creates a zeroed device memory arena of `device_bytes` starting at `base_va`.
    #[must_use]
    pub fn new(base_va: u64, device_bytes: usize, uniforms: Vec<u32>, shared_bytes: usize) -> Self {
        Self {
            base_va,
            device: vec![0u8; device_bytes],
            uniforms,
            shared_bytes,
        }
    }

    /// Reads a little-endian `u32` at `offset` bytes into `device`.
    #[must_use]
    pub fn read_u32(&self, offset: usize) -> Option<u32> {
        let b = self.device.get(offset..offset + 4)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Reads a little-endian `f32` at `offset` bytes into `device`.
    #[must_use]
    pub fn read_f32(&self, offset: usize) -> Option<f32> {
        self.read_u32(offset).map(f32::from_bits)
    }

    /// Writes a little-endian `u32` at `offset` bytes into `device`.
    pub fn write_u32(&mut self, offset: usize, val: u32) -> Result<(), SimError> {
        let b = self
            .device
            .get_mut(offset..offset + 4)
            .ok_or(SimError::OutOfBoundsAddress(self.base_va + offset as u64))?;
        b.copy_from_slice(&val.to_le_bytes());
        Ok(())
    }

    /// Writes a little-endian `f32` at `offset` bytes into `device`.
    pub fn write_f32(&mut self, offset: usize, val: f32) -> Result<(), SimError> {
        self.write_u32(offset, val.to_bits())
    }
}

/// Runtime errors from the offline G13 simulator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SimError {
    Codec(CodecError),
    OutOfBoundsAddress(u64),
    OutOfBoundsShared(usize),
    OutOfBoundsUniform(u8),
    UnwaitedHazard {
        reg: u8,
        slot: u8,
    },
    InvalidJumpTarget(i64),
    StepLimitExceeded {
        thread_id: [u32; 3],
        max_steps: usize,
    },
}

impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Codec(e) => write!(f, "decode error: {e}"),
            Self::OutOfBoundsAddress(va) => write!(f, "device address {va:#x} out of bounds"),
            Self::OutOfBoundsShared(off) => {
                write!(f, "shared memory offset {off:#x} out of bounds")
            }
            Self::OutOfBoundsUniform(u) => write!(f, "uniform u{u} out of bounds"),
            Self::UnwaitedHazard { reg, slot } => {
                write!(f, "dynamic hazard: read r{reg} before wait({slot})")
            }
            Self::InvalidJumpTarget(t) => write!(f, "invalid jump target {t:#x}"),
            Self::StepLimitExceeded {
                thread_id,
                max_steps,
            } => write!(f, "thread {thread_id:?} exceeded step budget {max_steps}"),
        }
    }
}

impl std::error::Error for SimError {}

impl From<CodecError> for SimError {
    fn from(e: CodecError) -> Self {
        Self::Codec(e)
    }
}

struct PendingLoad {
    dst: Reg,
    value: u64,
    slot: u8,
}

fn read_reg(regs: &[u32; 128], pending: &[PendingLoad], r: Reg) -> Result<u64, SimError> {
    for delta in 0..r.size.reg_slots() {
        let idx = r.index + delta;
        if let Some(p) = pending
            .iter()
            .find(|p| idx >= p.dst.index && idx < p.dst.index + p.dst.size.reg_slots())
        {
            return Err(SimError::UnwaitedHazard {
                reg: idx,
                slot: p.slot,
            });
        }
    }
    let lo = regs[usize::from(r.index)];
    match r.size {
        RegSize::Bits16 => Ok(u64::from(lo & 0xffff)),
        RegSize::Bits32 => Ok(u64::from(lo)),
        RegSize::Bits64 => {
            let hi = regs[usize::from(r.index + 1)];
            Ok(u64::from(lo) | (u64::from(hi) << 32))
        }
    }
}

fn write_reg(regs: &mut [u32; 128], r: Reg, val: u64) {
    match r.size {
        RegSize::Bits16 => regs[usize::from(r.index)] = (val as u32) & 0xffff,
        RegSize::Bits32 => regs[usize::from(r.index)] = val as u32,
        RegSize::Bits64 => {
            regs[usize::from(r.index)] = val as u32;
            regs[usize::from(r.index + 1)] = (val >> 32) as u32;
        }
    }
}

fn read_src(
    regs: &[u32; 128],
    pending: &[PendingLoad],
    uniforms: &[u32],
    src: Src,
) -> Result<u64, SimError> {
    match src {
        Src::Reg(r) => read_reg(regs, pending, r),
        Src::Uniform(u) => uniforms
            .get(usize::from(u.0))
            .copied()
            .map(u64::from)
            .ok_or(SimError::OutOfBoundsUniform(u.0)),
        Src::Imm16(v) => Ok(u64::from(v)),
    }
}

fn resolve_base(
    regs: &[u32; 128],
    pending: &[PendingLoad],
    uniforms: &[u32],
    base: BaseAddr,
) -> Result<u64, SimError> {
    match base {
        BaseAddr::UniformPair(u) => {
            let lo = uniforms
                .get(usize::from(u.0))
                .copied()
                .ok_or(SimError::OutOfBoundsUniform(u.0))?;
            let hi = uniforms
                .get(usize::from(u.0 + 1))
                .copied()
                .ok_or(SimError::OutOfBoundsUniform(u.0 + 1))?;
            Ok(u64::from(lo) | (u64::from(hi) << 32))
        }
        BaseAddr::RegPair(r) => read_reg(regs, pending, Reg::r64(r)),
    }
}

fn load_mem(buf: &[u8], off: usize, fmt: MemFormat, va_for_err: u64) -> Result<u64, SimError> {
    match fmt {
        MemFormat::U8 => buf
            .get(off)
            .copied()
            .map(u64::from)
            .ok_or(SimError::OutOfBoundsAddress(va_for_err)),
        MemFormat::U16 => {
            let b = buf
                .get(off..off + 2)
                .ok_or(SimError::OutOfBoundsAddress(va_for_err))?;
            Ok(u64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        MemFormat::U32 => {
            let b = buf
                .get(off..off + 4)
                .ok_or(SimError::OutOfBoundsAddress(va_for_err))?;
            Ok(u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        }
        MemFormat::U64 => {
            let b = buf
                .get(off..off + 8)
                .ok_or(SimError::OutOfBoundsAddress(va_for_err))?;
            Ok(u64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
    }
}

fn store_mem(
    buf: &mut [u8],
    off: usize,
    fmt: MemFormat,
    val: u64,
    va_for_err: u64,
) -> Result<(), SimError> {
    match fmt {
        MemFormat::U8 => {
            let slot = buf
                .get_mut(off)
                .ok_or(SimError::OutOfBoundsAddress(va_for_err))?;
            *slot = val as u8;
        }
        MemFormat::U16 => {
            let slot = buf
                .get_mut(off..off + 2)
                .ok_or(SimError::OutOfBoundsAddress(va_for_err))?;
            slot.copy_from_slice(&(val as u16).to_le_bytes());
        }
        MemFormat::U32 => {
            let slot = buf
                .get_mut(off..off + 4)
                .ok_or(SimError::OutOfBoundsAddress(va_for_err))?;
            slot.copy_from_slice(&(val as u32).to_le_bytes());
        }
        MemFormat::U64 => {
            let slot = buf
                .get_mut(off..off + 8)
                .ok_or(SimError::OutOfBoundsAddress(va_for_err))?;
            slot.copy_from_slice(&val.to_le_bytes());
        }
    }
    Ok(())
}

/// Executes an encoded [`AgxBinary`] across `grid` threadgroups of `block` threads each.
///
/// # Errors
/// Returns [`SimError`] on decode failure, out-of-bounds memory access, dynamic scoreboard
/// hazard, invalid jump target, or step budget exhaustion.
pub fn simulate_binary(
    binary: &AgxBinary,
    grid: [u32; 3],
    block: [u32; 3],
    mem: &mut SimMemory,
    max_steps_per_thread: usize,
) -> Result<usize, SimError> {
    let insts = decode_program(&binary.code)?;
    let mut pc_to_idx = BTreeMap::new();
    let mut idx_to_pc = Vec::with_capacity(insts.len());
    let mut pc = 0usize;
    for (idx, &inst) in insts.iter().enumerate() {
        pc_to_idx.insert(pc, idx);
        idx_to_pc.push(pc);
        pc += inst.byte_len();
    }

    let mut total_insts_executed = 0usize;
    for bz in 0..grid[2] {
        for by in 0..grid[1] {
            for bx in 0..grid[0] {
                let mut shared = vec![0u8; mem.shared_bytes];
                for tz in 0..block[2] {
                    for ty in 0..block[1] {
                        for tx in 0..block[0] {
                            let gx = bx * block[0] + tx;
                            let gy = by * block[1] + ty;
                            let gz = bz * block[2] + tz;
                            let linear_tid = (tz * block[1] + ty) * block[0] + tx;
                            let lane = linear_tid & 31;

                            let mut regs = [0u32; 128];
                            let mut pending: Vec<PendingLoad> = Vec::new();
                            let mut ip = 0usize;
                            let mut steps = 0usize;

                            while ip < insts.len() {
                                if steps >= max_steps_per_thread {
                                    return Err(SimError::StepLimitExceeded {
                                        thread_id: [gx, gy, gz],
                                        max_steps: max_steps_per_thread,
                                    });
                                }
                                steps += 1;
                                total_insts_executed += 1;
                                let cur_pc = idx_to_pc[ip];

                                match insts[ip] {
                                    AgxInst::Nop
                                    | AgxInst::ThreadgroupBarrier
                                    | AgxInst::MemoryBarrier { .. } => {
                                        ip += 1;
                                    }
                                    AgxInst::Stop => break,
                                    AgxInst::Wait { slot } => {
                                        let mut remaining = Vec::new();
                                        for p in pending.drain(..) {
                                            if p.slot == slot {
                                                write_reg(&mut regs, p.dst, p.value);
                                            } else {
                                                remaining.push(p);
                                            }
                                        }
                                        pending = remaining;
                                        ip += 1;
                                    }
                                    AgxInst::MovImm32 { dst, imm } => {
                                        write_reg(&mut regs, dst, u64::from(imm));
                                        ip += 1;
                                    }
                                    AgxInst::Mov { dst, src } => {
                                        let v = read_src(&regs, &pending, &mem.uniforms, src)?;
                                        write_reg(&mut regs, dst, v);
                                        ip += 1;
                                    }
                                    AgxInst::GetSr { dst, sr } => {
                                        let v = match sr {
                                            SysReg::ThreadgroupPosX => bx,
                                            SysReg::ThreadgroupPosY => by,
                                            SysReg::ThreadgroupPosZ => bz,
                                            SysReg::ThreadPosInThreadgroupX => tx,
                                            SysReg::ThreadPosInThreadgroupY => ty,
                                            SysReg::ThreadPosInThreadgroupZ => tz,
                                            SysReg::ThreadPosInGridX => gx,
                                            SysReg::ThreadPosInGridY => gy,
                                            SysReg::ThreadPosInGridZ => gz,
                                            SysReg::ThreadIndexInSimdgroup => lane,
                                        };
                                        write_reg(&mut regs, dst, u64::from(v));
                                        ip += 1;
                                    }
                                    AgxInst::IAdd { dst, a, b } => {
                                        let va = read_src(&regs, &pending, &mem.uniforms, a)?;
                                        let vb = read_src(&regs, &pending, &mem.uniforms, b)?;
                                        write_reg(&mut regs, dst, va.wrapping_add(vb));
                                        ip += 1;
                                    }
                                    AgxInst::IShl { dst, a, shift } => {
                                        let va = read_reg(&regs, &pending, a)?;
                                        write_reg(
                                            &mut regs,
                                            dst,
                                            va.wrapping_shl(u32::from(shift)),
                                        );
                                        ip += 1;
                                    }
                                    AgxInst::IMad { dst, a, b, c } => {
                                        let va = read_reg(&regs, &pending, a)?;
                                        let vb = read_reg(&regs, &pending, b)?;
                                        let vc = read_reg(&regs, &pending, c)?;
                                        write_reg(
                                            &mut regs,
                                            dst,
                                            va.wrapping_mul(vb).wrapping_add(vc),
                                        );
                                        ip += 1;
                                    }
                                    AgxInst::FAdd { dst, a, b } => {
                                        let fa =
                                            f32::from_bits(read_reg(&regs, &pending, a)? as u32);
                                        let fb =
                                            f32::from_bits(read_reg(&regs, &pending, b)? as u32);
                                        write_reg(&mut regs, dst, u64::from((fa + fb).to_bits()));
                                        ip += 1;
                                    }
                                    AgxInst::FMul { dst, a, b } => {
                                        let fa =
                                            f32::from_bits(read_reg(&regs, &pending, a)? as u32);
                                        let fb =
                                            f32::from_bits(read_reg(&regs, &pending, b)? as u32);
                                        write_reg(&mut regs, dst, u64::from((fa * fb).to_bits()));
                                        ip += 1;
                                    }
                                    AgxInst::FFma { dst, a, b, c } => {
                                        let fa =
                                            f32::from_bits(read_reg(&regs, &pending, a)? as u32);
                                        let fb =
                                            f32::from_bits(read_reg(&regs, &pending, b)? as u32);
                                        let fc =
                                            f32::from_bits(read_reg(&regs, &pending, c)? as u32);
                                        write_reg(
                                            &mut regs,
                                            dst,
                                            u64::from(fa.mul_add(fb, fc).to_bits()),
                                        );
                                        ip += 1;
                                    }
                                    AgxInst::DeviceLoad {
                                        dst,
                                        base,
                                        index,
                                        shift,
                                        format,
                                        scoreboard,
                                    } => {
                                        let bva =
                                            resolve_base(&regs, &pending, &mem.uniforms, base)?;
                                        let idx = read_reg(&regs, &pending, index)?;
                                        let va =
                                            bva.wrapping_add(idx.wrapping_shl(u32::from(shift)));
                                        let off = va
                                            .checked_sub(mem.base_va)
                                            .and_then(|d| usize::try_from(d).ok())
                                            .ok_or(SimError::OutOfBoundsAddress(va))?;
                                        let val = load_mem(&mem.device, off, format, va)?;
                                        pending.push(PendingLoad {
                                            dst,
                                            value: val,
                                            slot: scoreboard,
                                        });
                                        ip += 1;
                                    }
                                    AgxInst::DeviceStore {
                                        src,
                                        base,
                                        index,
                                        shift,
                                        format,
                                        ..
                                    } => {
                                        let val = read_reg(&regs, &pending, src)?;
                                        let bva =
                                            resolve_base(&regs, &pending, &mem.uniforms, base)?;
                                        let idx = read_reg(&regs, &pending, index)?;
                                        let va =
                                            bva.wrapping_add(idx.wrapping_shl(u32::from(shift)));
                                        let off = va
                                            .checked_sub(mem.base_va)
                                            .and_then(|d| usize::try_from(d).ok())
                                            .ok_or(SimError::OutOfBoundsAddress(va))?;
                                        store_mem(&mut mem.device, off, format, val, va)?;
                                        ip += 1;
                                    }
                                    AgxInst::LocalLoad {
                                        dst,
                                        offset,
                                        format,
                                    } => {
                                        let off =
                                            usize::try_from(read_reg(&regs, &pending, offset)?)
                                                .map_err(|_| {
                                                    SimError::OutOfBoundsShared(usize::MAX)
                                                })?;
                                        let val = load_mem(&shared, off, format, off as u64)
                                            .map_err(|_| SimError::OutOfBoundsShared(off))?;
                                        write_reg(&mut regs, dst, val);
                                        ip += 1;
                                    }
                                    AgxInst::LocalStore {
                                        src,
                                        offset,
                                        format,
                                    } => {
                                        let val = read_reg(&regs, &pending, src)?;
                                        let off =
                                            usize::try_from(read_reg(&regs, &pending, offset)?)
                                                .map_err(|_| {
                                                    SimError::OutOfBoundsShared(usize::MAX)
                                                })?;
                                        store_mem(&mut shared, off, format, val, off as u64)
                                            .map_err(|_| SimError::OutOfBoundsShared(off))?;
                                        ip += 1;
                                    }
                                    AgxInst::JmpExecAny { rel_bytes } => {
                                        let target = (cur_pc as i64) + i64::from(rel_bytes);
                                        let next = usize::try_from(target)
                                            .ok()
                                            .and_then(|t| pc_to_idx.get(&t).copied())
                                            .ok_or(SimError::InvalidJumpTarget(target))?;
                                        ip = next;
                                    }
                                    AgxInst::JmpExecNone { .. } => {
                                        ip += 1;
                                    }
                                    AgxInst::ICmpGeBranch { a, b, rel_bytes } => {
                                        let va = read_reg(&regs, &pending, a)? as i32;
                                        let vb = read_reg(&regs, &pending, b)? as i32;
                                        if va >= vb {
                                            let target = (cur_pc as i64) + i64::from(rel_bytes);
                                            let next = usize::try_from(target)
                                                .ok()
                                                .and_then(|t| pc_to_idx.get(&t).copied())
                                                .ok_or(SimError::InvalidJumpTarget(target))?;
                                            ip = next;
                                        } else {
                                            ip += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(total_insts_executed)
}

/// Estimated per-thread execution cycles from [`estimate_binary_cycles`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CycleEstimate {
    pub instructions: usize,
    pub total_cycles: u64,
    pub stall_cycles: u64,
}

/// Estimates single-thread G13 execution cycles for a decoded [`AgxBinary`] using a simple
/// in-order scoreboard + ALU pipeline latency model (`DeviceLoad` = 40c async, `LocalLoad` = 10c,
/// FP32 ALU = 4c, int ALU = 2c).
///
/// # Errors
/// Returns [`SimError`] if decoding fails.
pub fn estimate_binary_cycles(binary: &AgxBinary) -> Result<CycleEstimate, SimError> {
    let insts = decode_program(&binary.code)?;
    let mut reg_ready = [0u64; 128];
    let mut slot_ready = [0u64; 8];
    let mut cycle = 0u64;
    let mut stalls = 0u64;

    let wait_reg = |r: Reg, cycle: &mut u64, stalls: &mut u64, reg_ready: &[u64; 128]| {
        let ready = reg_ready[usize::from(r.index)];
        if ready > *cycle {
            *stalls += ready - *cycle;
            *cycle = ready;
        }
    };

    for &inst in &insts {
        match inst {
            AgxInst::Nop
            | AgxInst::Stop
            | AgxInst::ThreadgroupBarrier
            | AgxInst::MemoryBarrier { .. } => {
                cycle += 1;
            }
            AgxInst::Wait { slot } => {
                let ready = slot_ready[usize::from(slot & 7)];
                if ready > cycle {
                    stalls += ready - cycle;
                    cycle = ready;
                }
                cycle += 1;
            }
            AgxInst::MovImm32 { dst, .. } | AgxInst::GetSr { dst, .. } => {
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 1;
            }
            AgxInst::Mov { dst, src } => {
                if let Src::Reg(r) = src {
                    wait_reg(r, &mut cycle, &mut stalls, &reg_ready);
                }
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 1;
            }
            AgxInst::IAdd { dst, a, b } => {
                if let Src::Reg(r) = a {
                    wait_reg(r, &mut cycle, &mut stalls, &reg_ready);
                }
                if let Src::Reg(r) = b {
                    wait_reg(r, &mut cycle, &mut stalls, &reg_ready);
                }
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 1;
            }
            AgxInst::IShl { dst, a, .. } => {
                wait_reg(a, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 1;
            }
            AgxInst::IMad { dst, a, b, c } | AgxInst::FFma { dst, a, b, c } => {
                wait_reg(a, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(b, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(c, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 3;
            }
            AgxInst::FAdd { dst, a, b } | AgxInst::FMul { dst, a, b } => {
                wait_reg(a, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(b, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 3;
            }
            AgxInst::DeviceLoad {
                dst,
                index,
                scoreboard,
                ..
            } => {
                wait_reg(index, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                let done = cycle + 40;
                slot_ready[usize::from(scoreboard & 7)] = done;
                reg_ready[usize::from(dst.index)] = done;
            }
            AgxInst::DeviceStore {
                src,
                index,
                scoreboard,
                ..
            } => {
                wait_reg(src, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(index, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                slot_ready[usize::from(scoreboard & 7)] = cycle + 16;
            }
            AgxInst::LocalLoad { dst, offset, .. } => {
                wait_reg(offset, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 9;
            }
            AgxInst::LocalStore { src, offset, .. } => {
                wait_reg(src, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(offset, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
            }
            AgxInst::JmpExecAny { .. } | AgxInst::JmpExecNone { .. } => {
                cycle += 2;
            }
            AgxInst::ICmpGeBranch { a, b, .. } => {
                wait_reg(a, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(b, &mut cycle, &mut stalls, &reg_ready);
                cycle += 2;
            }
        }
    }

    Ok(CycleEstimate {
        instructions: insts.len(),
        total_cycles: cycle,
        stall_cycles: stalls,
    })
}
