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
    Trap,
    UnsupportedSynchronization,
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
            Self::Trap => write!(f, "device trap"),
            Self::UnsupportedSynchronization => {
                write!(f, "mismatched warp or threadgroup rendezvous")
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
/// hazard, unsupported synchronization, invalid jump target, or step budget exhaustion.
pub fn simulate_binary(
    binary: &AgxBinary,
    grid: [u32; 3],
    block: [u32; 3],
    mem: &mut SimMemory,
    max_steps_per_thread: usize,
) -> Result<usize, SimError> {
    let insts = decode_program(&binary.code)?;
    let links = crate::flow::links(&insts)?;
    let cooperative = insts.iter().any(|i| {
        matches!(
            i,
            AgxInst::Atomic { .. }
                | AgxInst::WarpSync { .. }
                | AgxInst::Warp { .. }
                | AgxInst::LocalLoad { .. }
                | AgxInst::LocalStore { .. }
                | AgxInst::ThreadgroupBarrier
        )
    });
    let mut pc_to_idx = BTreeMap::new();
    let mut idx_to_pc = Vec::with_capacity(insts.len());
    let mut pc = 0usize;
    for (idx, &inst) in insts.iter().enumerate() {
        // CTA execution is serial across groups. Stores and RMWs update
        // the shared device image immediately, so a device fence needs no
        // additional action after the explicit scoreboard waits.
        pc_to_idx.insert(pc, idx);
        idx_to_pc.push(pc);
        pc += inst.byte_len();
    }

    let mut total_insts_executed = 0usize;
    for bz in 0..grid[2] {
        for by in 0..grid[1] {
            for bx in 0..grid[0] {
                let mut shared = vec![0u8; mem.shared_bytes];
                // Keep one lane of storage for serial kernels. For cooperative
                // kernels execute the lowest ready PC first, allowing divergent
                // paths and loop iterations to reconverge at shared operations.
                let threads = block
                    .into_iter()
                    .try_fold(1u32, u32::checked_mul)
                    .ok_or(SimError::UnsupportedSynchronization)?;
                if cooperative && threads > 1024 {
                    return Err(SimError::UnsupportedSynchronization);
                }
                let chunk = if cooperative { threads.max(1) } else { 1 };
                let mut states: Vec<_> = (0..chunk)
                    .map(|_| ([0u32; 128], Vec::<PendingLoad>::new(), 0usize, 0usize))
                    .collect();
                for first in (0..threads).step_by(chunk as usize) {
                    if first != 0 {
                        states[0].0.fill(0);
                        states[0].1.clear();
                        states[0].2 = 0;
                        states[0].3 = 0;
                    }
                    loop {
                        let current = states.iter().map(|s| s.2).min().unwrap_or(insts.len());
                        if current >= insts.len() {
                            break;
                        }
                        if matches!(insts[current], AgxInst::ThreadgroupBarrier)
                            && states.iter().any(|s| s.2 != current && s.2 < insts.len())
                        {
                            return Err(SimError::UnsupportedSynchronization);
                        }
                        if let AgxInst::WarpSync { mask } = insts[current] {
                            for lanes in states.chunks(32) {
                                for (i, (regs, pending, ip, _)) in lanes.iter().enumerate() {
                                    if *ip != current {
                                        continue;
                                    }
                                    let set = read_reg(regs, pending, mask)? as u32;
                                    if set & (1 << i) == 0 {
                                        return Err(SimError::UnsupportedSynchronization);
                                    }
                                    for (j, (other, loads, pc, _)) in lanes.iter().enumerate() {
                                        if set & (1 << j) != 0
                                            && *pc < insts.len()
                                            && (*pc != current
                                                || read_reg(other, loads, mask)? as u32 != set)
                                        {
                                            return Err(SimError::UnsupportedSynchronization);
                                        }
                                    }
                                }
                            }
                        }
                        if let AgxInst::Warp { op, dst, src } = insts[current] {
                            use crate::isa::WarpOp;
                            for (warp, lanes) in states.chunks_mut(32).enumerate() {
                                // Snapshot every input before writing any destination.
                                let mut inputs = [None; 32];
                                let mut ballot = 0u32;
                                for (i, (regs, pending, ip, _)) in lanes.iter().enumerate() {
                                    if *ip == current {
                                        let v = read_reg(regs, pending, src)?;
                                        inputs[i] = Some(v);
                                        ballot |= u32::from(v != 0) << i;
                                    }
                                }
                                for (i, (regs, _, ip, steps)) in lanes.iter_mut().enumerate() {
                                    if *ip != current {
                                        continue;
                                    }
                                    if *steps >= max_steps_per_thread {
                                        let t = (warp * 32 + i) as u32;
                                        return Err(SimError::StepLimitExceeded {
                                            thread_id: [
                                                bx * block[0] + t % block[0],
                                                by * block[1] + (t / block[0]) % block[1],
                                                bz * block[2] + t / block[0] / block[1],
                                            ],
                                            max_steps: max_steps_per_thread,
                                        });
                                    }
                                    let get = |idx: usize| {
                                        inputs
                                            .get(idx)
                                            .copied()
                                            .flatten()
                                            .or(inputs[i])
                                            .unwrap_or(0)
                                    };
                                    let value = match op {
                                        WarpOp::Broadcast(n) => get(n as usize),
                                        WarpOp::Xor(n) => get(i ^ n as usize),
                                        WarpOp::Up(n) => get(i.wrapping_sub(n as usize)),
                                        WarpOp::Down(n) => get(i + n as usize),
                                        WarpOp::Ballot => u64::from(ballot),
                                    };
                                    write_reg(regs, dst, value);
                                    *ip += 1;
                                    *steps += 1;
                                    total_insts_executed += 1;
                                }
                            }
                            continue;
                        }
                        for (id, (regs, pending, saved_ip, saved_steps)) in
                            states.iter_mut().enumerate()
                        {
                            if *saved_ip != current {
                                continue;
                            }
                            let linear_tid = first + id as u32;
                            let tx = linear_tid % block[0];
                            let ty = (linear_tid / block[0]) % block[1];
                            let tz = linear_tid / block[0] / block[1];
                            let (gx, gy, gz) =
                                (bx * block[0] + tx, by * block[1] + ty, bz * block[2] + tz);
                            let lane = linear_tid & 31;
                            let mut ip = *saved_ip;
                            let mut steps = *saved_steps;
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
                                    AgxInst::Trap => return Err(SimError::Trap),
                                    AgxInst::WarpSync { .. }
                                    | AgxInst::Nop
                                    | AgxInst::LoopHead
                                    | AgxInst::EndMask => ip += 1,
                                    AgxInst::Mask { test, zero } => {
                                        let take = (read_reg(regs, pending, test)? == 0) == zero;
                                        ip = if take { ip + 1 } else { links[ip] + 1 };
                                    }
                                    AgxInst::Repeat { test } => {
                                        ip = if read_reg(regs, pending, test)? != 0 {
                                            links[ip]
                                        } else {
                                            ip + 1
                                        };
                                    }
                                    AgxInst::ThreadgroupBarrier | AgxInst::MemoryBarrier { .. } => {
                                        ip += 1
                                    }
                                    AgxInst::Stop => ip = insts.len(),
                                    AgxInst::Wait { slot } => {
                                        let mut remaining = Vec::new();
                                        for p in pending.drain(..) {
                                            if p.slot == slot {
                                                write_reg(regs, p.dst, p.value);
                                            } else {
                                                remaining.push(p);
                                            }
                                        }
                                        *pending = remaining;
                                        ip += 1;
                                    }
                                    AgxInst::MovImm32 { dst, imm } => {
                                        write_reg(regs, dst, u64::from(imm));
                                        ip += 1;
                                    }
                                    AgxInst::Mov { dst, src } => {
                                        let v = read_src(regs, pending, &mem.uniforms, src)?;
                                        write_reg(regs, dst, v);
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
                                        write_reg(regs, dst, u64::from(v));
                                        ip += 1;
                                    }
                                    AgxInst::IAdd { dst, a, b } => {
                                        let va = read_src(regs, pending, &mem.uniforms, a)?;
                                        let vb = read_src(regs, pending, &mem.uniforms, b)?;
                                        write_reg(regs, dst, va.wrapping_add(vb));
                                        ip += 1;
                                    }
                                    AgxInst::IShl { dst, a, shift } => {
                                        let va = read_reg(regs, pending, a)?;
                                        write_reg(regs, dst, va.wrapping_shl(u32::from(shift)));
                                        ip += 1;
                                    }
                                    AgxInst::FUnary { op, dst, src } => {
                                        // Reference the numerical operation. The silicon
                                        // approximation's ULP error needs separate measurement.
                                        let x = f64::from(f32::from_bits(read_reg(
                                            regs, pending, src,
                                        )?
                                            as u32));
                                        let value = match op {
                                            crate::FloatUnary::Exp2 => x.exp2(),
                                            crate::FloatUnary::Log2 => x.log2(),
                                            crate::FloatUnary::Rsqrt => x.sqrt().recip(),
                                        }
                                            as f32;
                                        let bits = if value.is_nan() {
                                            0x7fc0_0000
                                        } else {
                                            value.to_bits()
                                        };
                                        write_reg(regs, dst, u64::from(bits));
                                        ip += 1;
                                    }
                                    AgxInst::Warp { .. } => unreachable!("warp dispatch above"),
                                    AgxInst::Word { op, dst, a, b, c } => {
                                        let src = |r| read_reg(regs, pending, r).map(|v| v as u32);
                                        let value = word_result(op, src(a)?, src(b)?, src(c)?);
                                        write_reg(regs, dst, u64::from(value));
                                        ip += 1;
                                    }
                                    AgxInst::IMad { dst, a, b, c } => {
                                        let va = read_reg(regs, pending, a)?;
                                        let vb = read_reg(regs, pending, b)?;
                                        let vc = read_reg(regs, pending, c)?;
                                        write_reg(regs, dst, va.wrapping_mul(vb).wrapping_add(vc));
                                        ip += 1;
                                    }
                                    AgxInst::FAdd { dst, a, b } => {
                                        let ab = read_reg(regs, pending, a)? as u32;
                                        let bb = read_reg(regs, pending, b)? as u32;
                                        write_reg(regs, dst, u64::from(g13_f32_add(ab, bb)));
                                        ip += 1;
                                    }
                                    AgxInst::FMul { dst, a, b } => {
                                        let ab = read_reg(regs, pending, a)? as u32;
                                        let bb = read_reg(regs, pending, b)? as u32;
                                        write_reg(regs, dst, u64::from(g13_f32_mul(ab, bb)));
                                        ip += 1;
                                    }
                                    AgxInst::FFma { dst, a, b, c } => {
                                        let ab = read_reg(regs, pending, a)? as u32;
                                        let bb = read_reg(regs, pending, b)? as u32;
                                        let cb = read_reg(regs, pending, c)? as u32;
                                        write_reg(regs, dst, u64::from(g13_f32_fma(ab, bb, cb)));
                                        ip += 1;
                                    }
                                    AgxInst::Atomic {
                                        op,
                                        dst,
                                        address,
                                        src,
                                    } => {
                                        use crate::AtomicOp as A;
                                        let addr = read_reg(regs, pending, address)?;
                                        let pair = read_reg(regs, pending, src)?;
                                        let operand = pair as u32;
                                        let local = address.size == RegSize::Bits32;
                                        let (memory, off) = if local {
                                            (&mut shared, addr as usize)
                                        } else {
                                            let off = addr
                                                .checked_sub(mem.base_va)
                                                .and_then(|d| usize::try_from(d).ok())
                                                .ok_or(SimError::OutOfBoundsAddress(addr))?;
                                            (&mut mem.device, off)
                                        };
                                        let old = load_mem(memory, off, MemFormat::U32, addr)
                                            .map_err(|e| {
                                                if local {
                                                    SimError::OutOfBoundsShared(off)
                                                } else {
                                                    e
                                                }
                                            })?
                                            as u32;
                                        let new = match op {
                                            A::Add => old.wrapping_add(operand),
                                            A::Exchange => operand,
                                            A::CompareExchange if old == (pair >> 32) as u32 => {
                                                operand
                                            }
                                            A::CompareExchange => old,
                                            A::And => old & operand,
                                            A::Or => old | operand,
                                            A::Xor => old ^ operand,
                                            A::MinU => old.min(operand),
                                            A::MaxU => old.max(operand),
                                            A::MinS => (old as i32).min(operand as i32) as u32,
                                            A::MaxS => (old as i32).max(operand as i32) as u32,
                                        };
                                        store_mem(
                                            memory,
                                            off,
                                            MemFormat::U32,
                                            u64::from(new),
                                            addr,
                                        )?;
                                        pending.push(PendingLoad {
                                            dst,
                                            value: u64::from(old),
                                            slot: 0,
                                        });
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
                                        let bva = resolve_base(regs, pending, &mem.uniforms, base)?;
                                        let idx = read_reg(regs, pending, index)?;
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
                                        let val = read_reg(regs, pending, src)?;
                                        let bva = resolve_base(regs, pending, &mem.uniforms, base)?;
                                        let idx = read_reg(regs, pending, index)?;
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
                                        let off = usize::try_from(read_reg(regs, pending, offset)?)
                                            .map_err(|_| SimError::OutOfBoundsShared(usize::MAX))?;
                                        let val = load_mem(&shared, off, format, off as u64)
                                            .map_err(|_| SimError::OutOfBoundsShared(off))?;
                                        write_reg(regs, dst, val);
                                        ip += 1;
                                    }
                                    AgxInst::LocalStore {
                                        src,
                                        offset,
                                        format,
                                    } => {
                                        let val = read_reg(regs, pending, src)?;
                                        let off = usize::try_from(read_reg(regs, pending, offset)?)
                                            .map_err(|_| SimError::OutOfBoundsShared(usize::MAX))?;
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
                                        let va = read_reg(regs, pending, a)? as i32;
                                        let vb = read_reg(regs, pending, b)? as i32;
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
                                if cooperative {
                                    break;
                                }
                            }
                            *saved_ip = ip;
                            *saved_steps = steps;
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
    Ok(estimate_g13_cycles(&decode_program(&binary.code)?))
}

// Silicon stores one bit of the logical slot. A wait retires every outstanding
// operation in that group, including messages issued through another alias.
pub(crate) fn estimate_g13_cycles(insts: &[AgxInst]) -> CycleEstimate {
    let mut reg_ready = [0u64; 128];
    let mut slot_ready = [0u64; 2];
    let mut cycle = 0u64;
    let mut stalls = 0u64;

    let wait_reg = |r: Reg, cycle: &mut u64, stalls: &mut u64, reg_ready: &[u64; 128]| {
        let ready = reg_ready[usize::from(r.index)];
        if ready > *cycle {
            *stalls += ready - *cycle;
            *cycle = ready;
        }
    };

    for &inst in insts {
        match inst {
            AgxInst::Trap
            | AgxInst::WarpSync { .. }
            | AgxInst::Nop
            | AgxInst::Stop
            | AgxInst::ThreadgroupBarrier
            | AgxInst::MemoryBarrier { .. } => {
                cycle += 1;
            }
            AgxInst::Wait { slot } => {
                let ready = std::mem::take(&mut slot_ready[usize::from(slot & 1)]);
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
            AgxInst::FUnary { dst, src: a, .. }
            | AgxInst::Warp { dst, src: a, .. }
            | AgxInst::IShl { dst, a, .. } => {
                wait_reg(a, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                reg_ready[usize::from(dst.index)] = cycle + 1;
            }
            AgxInst::Word { dst, a, b, c, .. }
            | AgxInst::IMad { dst, a, b, c }
            | AgxInst::FFma { dst, a, b, c } => {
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
                let group = &mut slot_ready[usize::from(scoreboard & 1)];
                *group = (*group).max(done);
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
                let group = &mut slot_ready[usize::from(scoreboard & 1)];
                *group = (*group).max(cycle + 16);
            }
            AgxInst::Atomic {
                dst, address, src, ..
            } => {
                wait_reg(src, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(address, &mut cycle, &mut stalls, &reg_ready);
                cycle += 1;
                let ready = cycle
                    + if address.size == RegSize::Bits32 {
                        9
                    } else {
                        16
                    };
                reg_ready[usize::from(dst.index)] = ready;
                slot_ready[0] = slot_ready[0].max(ready);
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
            AgxInst::LoopHead | AgxInst::EndMask => cycle += 1,
            AgxInst::Mask { test, .. } | AgxInst::Repeat { test } => {
                wait_reg(test, &mut cycle, &mut stalls, &reg_ready);
                cycle += 2;
            }
            AgxInst::ICmpGeBranch { a, b, .. } => {
                wait_reg(a, &mut cycle, &mut stalls, &reg_ready);
                wait_reg(b, &mut cycle, &mut stalls, &reg_ready);
                cycle += 2;
            }
        }
    }

    CycleEstimate {
        instructions: insts.len(),
        total_cycles: cycle,
        stall_cycles: stalls,
    }
}

/// Static instruction-mix breakdown for a compiled Tier-1 G13 binary.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct InstMix {
    /// 32-bit floating-point ALU instructions (`fadd`, `fmul`, `ffma`).
    pub f32_ops: usize,
    /// Integer / address / move / sysreg instructions (`iadd`, `ishl`, `imad`, `mov`, `get_sr`).
    pub i32_ops: usize,
    /// Device global memory loads (`device_load`).
    pub dev_ld: usize,
    /// Device global memory stores (`device_store`).
    pub dev_st: usize,
    /// Threadgroup shared memory loads and stores (`local_load`, `local_store`).
    pub tg_mem: usize,
    /// Async scoreboard waits (`wait`).
    pub wait: usize,
    /// Threadgroup and memory barriers.
    pub barrier: usize,
    /// Control-flow and termination instructions (`jmp_*`, `icmp_ge_branch`, `stop`).
    pub cf: usize,
}

/// Classifies the decoded instructions of a Tier-1 [`AgxBinary`] by functional unit.
///
/// # Errors
/// Returns [`SimError`] if decoding `binary.code` fails.
pub fn classify_inst_mix(binary: &AgxBinary) -> Result<InstMix, SimError> {
    let insts = decode_program(&binary.code)?;
    let mut mix = InstMix::default();
    for inst in insts {
        match inst {
            AgxInst::FUnary { .. }
            | AgxInst::FAdd { .. }
            | AgxInst::FMul { .. }
            | AgxInst::FFma { .. } => {
                mix.f32_ops += 1;
            }
            AgxInst::MovImm32 { .. }
            | AgxInst::Mov { .. }
            | AgxInst::GetSr { .. }
            | AgxInst::IAdd { .. }
            | AgxInst::IShl { .. }
            | AgxInst::Warp { .. }
            | AgxInst::Word { .. }
            | AgxInst::IMad { .. } => {
                mix.i32_ops += 1;
            }
            AgxInst::Atomic { address, .. } if address.size == RegSize::Bits32 => mix.tg_mem += 1,
            AgxInst::Atomic { .. } => {
                mix.dev_ld += 1;
                mix.dev_st += 1;
            }
            AgxInst::DeviceLoad { .. } => mix.dev_ld += 1,
            AgxInst::DeviceStore { .. } => mix.dev_st += 1,
            AgxInst::LocalLoad { .. } | AgxInst::LocalStore { .. } => mix.tg_mem += 1,
            AgxInst::Wait { .. } => mix.wait += 1,
            AgxInst::WarpSync { .. }
            | AgxInst::ThreadgroupBarrier
            | AgxInst::MemoryBarrier { .. } => mix.barrier += 1,
            AgxInst::JmpExecAny { .. }
            | AgxInst::JmpExecNone { .. }
            | AgxInst::ICmpGeBranch { .. }
            | AgxInst::Mask { .. }
            | AgxInst::EndMask
            | AgxInst::LoopHead
            | AgxInst::Repeat { .. }
            | AgxInst::Trap
            | AgxInst::Stop => mix.cf += 1,
            AgxInst::Nop => {}
        }
    }
    Ok(mix)
}

/// Theoretical Apple G13 occupancy summary grounded in the G13 half-register file curve
/// (`Mesa Asahi src/asahi/compiler/agx_performance.c`, MIT) and 32 KiB per-core threadgroup SRAM.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct G13Occupancy {
    /// Hardware USC register allocation groups (8 half-registers = 4 x 32-bit GPRs per group).
    pub reg_groups: u8,
    /// Allocated 16-bit half-registers (`reg_groups * 8`).
    pub half_regs: u16,
    /// Maximum resident SIMD lane slots per GPU core, including inactive lanes (`0..=1024`).
    pub max_threads: u32,
    /// Maximum resident 32-thread SIMD-groups per GPU core (`0..=32`).
    pub max_simds: u32,
    /// Theoretical occupancy percentage (`0..=100`).
    pub occ_pct: u8,
    /// Primary occupancy limiter (`"none"`, `"reg"`, or `"sh"`).
    pub limiter: &'static str,
}

/// Apple G13 half-register occupancy curve `(max_halfregs, max_threads_per_core)`.
const G13_OCCUPANCY_TABLE: [(u16, u32); 10] = [
    (104, 1024),
    (112, 896),
    (128, 832),
    (136, 768),
    (144, 704),
    (160, 640),
    (184, 576),
    (208, 512),
    (232, 448),
    (256, 384),
];

/// Computes Apple G13 theoretical occupancy from USC `reg_groups`, threadgroup shared memory bytes,
/// and threadgroup thread count (`tg_threads`, defaulting to `64` if `0`).
#[must_use]
pub fn g13_occupancy(reg_groups: u8, shared_bytes: u32, tg_threads: u32) -> G13Occupancy {
    const MAX_CORE_THREADS: u32 = 1024;
    const CORE_SHARED_SRAM_BYTES: u32 = 32_768;

    let half_regs = u16::from(reg_groups).saturating_mul(8);
    let reg_threads = G13_OCCUPANCY_TABLE
        .iter()
        .find(|&&(max_hr, _)| half_regs <= max_hr)
        .map_or(384, |&(_, threads)| threads);

    let eff_tg = if tg_threads == 0 { 64 } else { tg_threads };
    let sh_threads = if shared_bytes == 0 {
        MAX_CORE_THREADS
    } else {
        // Each group consumes whole SIMD groups. Inactive tail lanes cannot
        // host threads from a different group, even when both fit in SRAM.
        let max_tgs = (CORE_SHARED_SRAM_BYTES / 256) / shared_bytes.div_ceil(256);
        let simds_per_tg = eff_tg.div_ceil(32);
        max_tgs
            .saturating_mul(simds_per_tg)
            .min(MAX_CORE_THREADS / 32)
            * 32
    };

    let max_threads = reg_threads.min(sh_threads);
    let limiter = if sh_threads < reg_threads {
        "sh"
    } else if reg_threads < MAX_CORE_THREADS {
        "reg"
    } else {
        "none"
    };

    G13Occupancy {
        reg_groups,
        half_regs,
        max_threads,
        max_simds: max_threads / 32,
        occ_pct: ((max_threads * 100) / MAX_CORE_THREADS) as u8,
        limiter,
    }
}

/// Deterministic 64-bit FNV-1a hash used to deduplicate compiled G13 shader binaries.
#[must_use]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = OFFSET_BASIS;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

const G13_CANONICAL_NAN_F32: u32 = 0x7fc0_0000;

/// Flushes IEEE-754 F32 subnormals to signed zero (Apple G13 F32 input FTZ semantics).
#[inline]
const fn g13_f32_flush_bits(bits: u32) -> u32 {
    if (bits & 0x7f80_0000) == 0 {
        bits & 0x8000_0000
    } else {
        bits
    }
}

/// Rounds an exact `f64` result to Apple G13 F32 semantics:
/// canonical QNaN (`0x7fc0_0000`), flush-before-rounding underflow to signed zero, RNE.
#[inline]
fn g13_f32_from_exact_f64(val: f64) -> u32 {
    if val.is_nan() {
        return G13_CANONICAL_NAN_F32;
    }
    if val.abs() < f64::from(f32::MIN_POSITIVE) {
        return if val.is_sign_negative() {
            0x8000_0000
        } else {
            0x0000_0000
        };
    }
    (val as f32).to_bits()
}

/// Apple G13 F32 addition: FTZ inputs, RNE, flush-before-rounding underflow, canonical QNaN.
#[inline]
fn g13_f32_add(a_bits: u32, b_bits: u32) -> u32 {
    let fa = f32::from_bits(g13_f32_flush_bits(a_bits));
    let fb = f32::from_bits(g13_f32_flush_bits(b_bits));
    g13_f32_from_exact_f64(f64::from(fa) + f64::from(fb))
}

/// Native FMul preserves the sign of zero, including after input FTZ.
#[inline]
fn g13_f32_mul(a_bits: u32, b_bits: u32) -> u32 {
    let fa = f32::from_bits(g13_f32_flush_bits(a_bits));
    let fb = f32::from_bits(g13_f32_flush_bits(b_bits));
    g13_f32_from_exact_f64(f64::from(fa) * f64::from(fb))
}

/// Classifies exact pre-rounding underflow (`|a * b + c| < 2^-126`) for three finite,
/// FTZ-flushed F32 inputs using exact `u128` significands. Returns `Some(signed_zero_bits)` if
/// the exact mathematical sum is zero or strictly below `f32::MIN_POSITIVE`, or `None` if the
/// result magnitude is `>= 2^-126`.
#[inline]
fn g13_f32_fma_exact_underflow(a_bits: u32, b_bits: u32, c_bits: u32) -> Option<u32> {
    let a_sign = (a_bits >> 31) != 0;
    let b_sign = (b_bits >> 31) != 0;
    let c_sign = (c_bits >> 31) != 0;
    let a_exp_raw = ((a_bits >> 23) & 0xff) as i32;
    let b_exp_raw = ((b_bits >> 23) & 0xff) as i32;
    let c_exp_raw = ((c_bits >> 23) & 0xff) as i32;
    let p_sign = a_sign ^ b_sign;

    let zero_bits = |neg: bool| -> u32 { if neg { 0x8000_0000 } else { 0x0000_0000 } };

    // Because inputs are already FTZ-flushed, raw exponent 0 means exact ±0.0.
    let p_is_zero = a_exp_raw == 0 || b_exp_raw == 0;
    let c_is_zero = c_exp_raw == 0;
    if p_is_zero && c_is_zero {
        return Some(zero_bits(p_sign && c_sign));
    }
    if p_is_zero {
        // Result is exact `c`, which is normalized (`|c| >= 2^-126`).
        return None;
    }

    let a_sig = u128::from((a_bits & 0x007f_ffff) | 0x0080_0000);
    let b_sig = u128::from((b_bits & 0x007f_ffff) | 0x0080_0000);
    let p_sig = a_sig * b_sig; // 47 or 48 bits, exact
    let p_exp = (a_exp_raw - 127) + (b_exp_raw - 127) - 46;
    let p_msb = p_exp + (127 - p_sig.leading_zeros() as i32);

    if c_is_zero {
        return if p_msb < -126 {
            Some(zero_bits(p_sign))
        } else {
            None
        };
    }

    // Both `p` and `c` are non-zero finite values; `|c| >= 2^-126`.
    if p_sign == c_sign {
        return None;
    }

    let c_sig = u128::from((c_bits & 0x007f_ffff) | 0x0080_0000); // 24 bits
    let c_exp = (c_exp_raw - 127) - 23;
    let c_msb = c_exp_raw - 127;

    if p_msb < c_msb - 50 {
        // `|p| < 2^(c_msb - 49)`, so `|c| - |p| < 2^-126` iff `|c| == 2^-126` exactly.
        if c_msb == -126 && c_sig == (1u128 << 23) {
            return Some(zero_bits(c_sign));
        }
        return None;
    }
    if p_msb > c_msb + 50 {
        // `|p| >= 2^(c_msb + 50) >= 2^-76`, so `|p| - |c| >> 2^-126`.
        return None;
    }

    // `|p_msb - c_msb| <= 50` => both significands align losslessly inside `u128`.
    let (p_aligned, c_aligned, min_exp) = if p_exp >= c_exp {
        (p_sig << (p_exp - c_exp) as u32, c_sig, c_exp)
    } else {
        (p_sig, c_sig << (c_exp - p_exp) as u32, p_exp)
    };
    let diff = p_aligned.abs_diff(c_aligned);
    if diff == 0 {
        // Exact cancellation of opposite signs yields +0.0 under RNE.
        return Some(0x0000_0000);
    }
    let diff_msb = min_exp + (127 - diff.leading_zeros() as i32);
    if diff_msb < -126 {
        let diff_sign = if p_aligned > c_aligned {
            p_sign
        } else {
            c_sign
        };
        Some(zero_bits(diff_sign))
    } else {
        None
    }
}

/// Apple G13 F32 fused multiply-add: FTZ inputs, exact product + addend, RNE,
/// flush-before-rounding underflow, canonical QNaN.
#[inline]
fn g13_f32_fma(a_bits: u32, b_bits: u32, c_bits: u32) -> u32 {
    let ab = g13_f32_flush_bits(a_bits);
    let bb = g13_f32_flush_bits(b_bits);
    let cb = g13_f32_flush_bits(c_bits);
    let fa = f32::from_bits(ab);
    let fb = f32::from_bits(bb);
    let fc = f32::from_bits(cb);
    if fa.is_finite()
        && fb.is_finite()
        && fc.is_finite()
        && let Some(flushed) = g13_f32_fma_exact_underflow(ab, bb, cb)
    {
        return flushed;
    }
    let r = fa.mul_add(fb, fc);
    if r.is_nan() {
        G13_CANONICAL_NAN_F32
    } else {
        r.to_bits()
    }
}

pub(crate) fn word_result(op: crate::WordOp, a: u32, b: u32, c: u32) -> u32 {
    use crate::WordOp as W;
    let (x, y) = (a as i32, b as i32);
    match op {
        W::And => a & b,
        W::Or => a | b,
        W::Xor => a ^ b,
        W::Not => !a,
        W::Shl => a.checked_shl(b & 127).unwrap_or(0),
        W::Shr => a.checked_shr(b & 127).unwrap_or(0),
        W::Asr => (x >> (b & 127).min(31)) as u32,
        W::Eq => u32::from(a == b),
        W::Ne => u32::from(a != b),
        W::Ult => u32::from(a < b),
        W::Slt => u32::from(x < y),
        W::Uge => u32::from(a >= b),
        W::Sge => u32::from(x >= y),
        W::Select => {
            if a != 0 {
                b
            } else {
                c
            }
        }
        W::MinU => a.min(b),
        W::MaxU => a.max(b),
        W::MinS => x.min(y) as u32,
        W::MaxS => x.max(y) as u32,
        W::Reverse => a.reverse_bits(),
        W::Popcount => a.count_ones(),
    }
}

#[cfg(test)]
mod telemetry_tests {
    #[test]
    fn g13_waits_retire_the_slowest_message_in_the_encoded_group() {
        use crate::{AgxInst, BaseAddr, MemFormat, Reg, UniformReg};
        let load = |scoreboard| AgxInst::DeviceLoad {
            dst: Reg::r32(2),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard,
        };
        let store = AgxInst::DeviceStore {
            src: Reg::r32(1),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 2,
        };
        let wait = AgxInst::Wait { slot: 0 };
        assert_eq!(
            super::estimate_g13_cycles(&[load(2), wait]).stall_cycles,
            40
        );
        assert_eq!(super::estimate_g13_cycles(&[load(1), wait]).stall_cycles, 0);
        assert_eq!(
            super::estimate_g13_cycles(&[load(0), store, wait]).stall_cycles,
            39
        );
    }

    use super::{fnv1a64, g13_f32_add, g13_f32_fma, g13_f32_mul, g13_occupancy};

    #[test]
    fn g13_sim_f32_arithmetic_matches_apple_g13_ftz_and_fma_semantics() {
        // Subnormal input flushed to signed zero before addition (CR-02 vector).
        assert_eq!(g13_f32_add(0x0080_0000, 0x807f_ffff), 0x0080_0000);
        // Underflow flush-before-rounding to signed zero.
        assert_eq!(g13_f32_add(0x0080_0001, 0x8080_0000), 0x0000_0000);
        assert_eq!(
            g13_f32_mul(f32::MIN_POSITIVE.to_bits(), 0.5f32.to_bits()),
            0x0000_0000
        );
        assert_eq!(
            g13_f32_mul((-f32::MIN_POSITIVE).to_bits(), 0.5f32.to_bits()),
            0x8000_0000
        );
        // A separate multiply differs from FMA with a positive zero addend.
        for zero in [0, 0x8000_0000, 1, 0x8000_0001] {
            for factor in [0x3f80_0000, 0xbf80_0000] {
                let sign = (zero ^ factor) & 0x8000_0000;
                assert_eq!(g13_f32_mul(zero, factor), sign);
                assert_eq!(g13_f32_mul(factor, zero), sign);
                assert_eq!(g13_f32_fma(zero, factor, 0), 0);
            }
        }
        // Signed zero addition.
        assert_eq!(g13_f32_add(0x8000_0000, 0x8000_0000), 0x8000_0000);
        assert_eq!(g13_f32_add(0x8000_0000, 0x0000_0000), 0x0000_0000);
        // Canonical NaN.
        assert_eq!(g13_f32_add(0x7f80_0000, 0xff80_0000), 0x7fc0_0000);
        assert_eq!(g13_f32_add(0x7fc1_2345, 0x3f80_0000), 0x7fc0_0000);
        // Fused multiply-add preserves exact product before subtracting 1.0.
        let one_plus = f32::from_bits(0x3f80_0001);
        let one_minus = f32::from_bits(0x3f7f_ffff);
        assert_eq!(
            g13_f32_fma(one_plus.to_bits(), one_minus.to_bits(), (-1.0f32).to_bits()),
            one_plus.mul_add(one_minus, -1.0f32).to_bits()
        );
        // Exact pre-rounding underflow across wide exponent separation (`2^-126 - 2^-252` and
        // negative counterpart) where an `f64` intermediate loses the subtraction.
        assert_eq!(
            g13_f32_fma(0x8080_0000, 0x0080_0000, 0x0080_0000),
            0x0000_0000
        );
        assert_eq!(
            g13_f32_fma(0x0080_0000, 0x0080_0000, 0x8080_0000),
            0x8000_0000
        );
        // Same-sign or > MIN_POSITIVE must NOT flush to zero.
        assert_eq!(
            g13_f32_fma(0x0080_0000, 0x0080_0000, 0x0080_0000),
            0x0080_0000
        );
        assert_eq!(
            g13_f32_fma(0x8080_0000, 0x0080_0000, 0x0080_0001),
            0x0080_0001
        );
    }

    #[test]
    fn g13_occupancy_matches_mesa_curve_and_shared_sram() {
        let low = g13_occupancy(4, 0, 64);
        assert_eq!(low.half_regs, 32);
        assert_eq!(low.max_threads, 1024);
        assert_eq!(low.max_simds, 32);
        assert_eq!(low.occ_pct, 100);
        assert_eq!(low.limiter, "none");

        let reg_lim = g13_occupancy(20, 0, 64);
        assert_eq!(reg_lim.half_regs, 160);
        assert_eq!(reg_lim.max_threads, 640);
        assert_eq!(reg_lim.occ_pct, 62);
        assert_eq!(reg_lim.limiter, "reg");

        let sh_lim = g13_occupancy(4, 16_384, 64);
        assert_eq!(sh_lim.max_threads, 128);
        assert_eq!(sh_lim.occ_pct, 12);
        assert_eq!(sh_lim.limiter, "sh");
    }

    #[test]
    fn g13_shared_residency_rounds_each_threadgroup_to_whole_simds() {
        for threads in [1, 2, 4, 8, 16, 31, 32] {
            let occ = g13_occupancy(8, 32_768, threads);
            assert_eq!((occ.max_threads, occ.max_simds, occ.occ_pct), (32, 1, 3));
        }
        assert_eq!(g13_occupancy(8, 16_384, 33).max_simds, 4);
        assert_eq!(g13_occupancy(8, 32_769, 1).max_simds, 0);
        assert_eq!(g13_occupancy(8, u32::MAX, 1).max_simds, 0);
        assert_eq!(g13_occupancy(14, 32_768, 1024).max_simds, 28);
    }

    #[test]
    fn fnv1a64_is_deterministic_and_sensitive() {
        assert_eq!(fnv1a64(b"hello"), 0xa430_d846_80aa_bd0b);
        assert_ne!(fnv1a64(b"hello"), fnv1a64(b"hellp"));
    }
}
