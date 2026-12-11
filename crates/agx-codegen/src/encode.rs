// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Apple G13 AGX instruction encoder.

use crate::isa::{AgxInst, BaseAddr, CodecError, MAX_GPR, MAX_SCOREBOARD, Reg, RegSize, Src};

pub(crate) const OP_NOP: u8 = 0x00;
pub(crate) const OP_JMP_EXEC_NONE: u8 = 0x02;
pub(crate) const OP_DEVICE_LOAD: u8 = 0x05;
pub(crate) const OP_IADD: u8 = 0x0e;
pub(crate) const OP_FMUL: u8 = 0x1a;
pub(crate) const OP_IMAD: u8 = 0x1e;
pub(crate) const OP_JMP_EXEC_ANY: u8 = 0x20;
pub(crate) const OP_ICMP_GE_BR: u8 = 0x22;
pub(crate) const OP_LOCAL_STORE: u8 = 0x29;
pub(crate) const OP_FADD: u8 = 0x2a;
pub(crate) const OP_ISHL: u8 = 0x2e;
pub(crate) const OP_WAIT: u8 = 0x38;
pub(crate) const OP_FFMA: u8 = 0x3a;
pub(crate) const OP_DEVICE_STORE: u8 = 0x45;
pub(crate) const OP_MOV_IMM32: u8 = 0x62;
pub(crate) const OP_MOV: u8 = 0x63;
pub(crate) const OP_THREADGROUP_BARRIER: u8 = 0x68;
pub(crate) const OP_LOCAL_LOAD: u8 = 0x69;
pub(crate) const OP_GET_SR: u8 = 0x72;
pub(crate) const OP_STOP: u8 = 0x88;
pub(crate) const OP_MEMORY_BARRIER: u8 = 0xf5;

fn validate_reg(reg: Reg) -> Result<(), CodecError> {
    if reg.index > MAX_GPR {
        return Err(CodecError::RegisterOutOfRange(reg.index));
    }
    if reg.size == RegSize::Bits64 {
        if !reg.index.is_multiple_of(2) {
            return Err(CodecError::MisalignedRegisterPair(reg.index));
        }
        if reg.index + 1 > MAX_GPR {
            return Err(CodecError::RegisterOutOfRange(reg.index + 1));
        }
    }
    Ok(())
}

fn validate_base(base: BaseAddr) -> Result<(u8, u8), CodecError> {
    match base {
        BaseAddr::UniformPair(u) => {
            if !u.0.is_multiple_of(2) {
                return Err(CodecError::MisalignedRegisterPair(u.0));
            }
            Ok((0, u.0))
        }
        BaseAddr::RegPair(r) => {
            if !r.is_multiple_of(2) {
                return Err(CodecError::MisalignedRegisterPair(r));
            }
            if r + 1 > MAX_GPR {
                return Err(CodecError::RegisterOutOfRange(r + 1));
            }
            Ok((1, r))
        }
    }
}

fn encode_src_tag(src: Src) -> Result<(u8, u16), CodecError> {
    match src {
        Src::Reg(r) => {
            validate_reg(r)?;
            Ok((0, u16::from(r.index) | (u16::from(r.size.code()) << 8)))
        }
        Src::Uniform(u) => Ok((1, u16::from(u.0))),
        Src::Imm16(v) => Ok((2, v)),
    }
}

/// Encodes a single G13 instruction into `out`.
///
/// # Errors
/// Returns [`CodecError`] if any register, scoreboard slot, shift, or branch offset is invalid.
pub fn encode_inst(inst: AgxInst, out: &mut Vec<u8>) -> Result<(), CodecError> {
    match inst {
        AgxInst::Nop => out.extend_from_slice(&[OP_NOP, 0x00]),
        AgxInst::Stop => out.extend_from_slice(&[OP_STOP, 0x00]),
        AgxInst::Wait { slot } => {
            if slot > MAX_SCOREBOARD {
                return Err(CodecError::InvalidScoreboard(slot));
            }
            out.extend_from_slice(&[OP_WAIT, slot]);
        }
        AgxInst::ThreadgroupBarrier => {
            out.extend_from_slice(&[OP_THREADGROUP_BARRIER, 0x00]);
        }
        AgxInst::MemoryBarrier { scope } => {
            out.extend_from_slice(&[OP_MEMORY_BARRIER, scope as u8, 0x00, 0x00]);
        }
        AgxInst::MovImm32 { dst, imm } => {
            validate_reg(dst)?;
            let imm_b = imm.to_le_bytes();
            out.extend_from_slice(&[
                OP_MOV_IMM32,
                dst.index,
                dst.size.code(),
                0x00,
                imm_b[0],
                imm_b[1],
                imm_b[2],
                imm_b[3],
            ]);
        }
        AgxInst::Mov { dst, src } => {
            validate_reg(dst)?;
            let (tag, val) = encode_src_tag(src)?;
            let meta = dst.size.code() | (tag << 2);
            let v_b = val.to_le_bytes();
            out.extend_from_slice(&[OP_MOV, dst.index, meta, 0x00, v_b[0], v_b[1]]);
        }
        AgxInst::GetSr { dst, sr } => {
            validate_reg(dst)?;
            out.extend_from_slice(&[OP_GET_SR, dst.index, dst.size.code(), sr as u8]);
        }
        AgxInst::IAdd { dst, a, b } => {
            validate_reg(dst)?;
            let (tag_a, val_a) = encode_src_tag(a)?;
            let (tag_b, val_b) = encode_src_tag(b)?;
            let meta = dst.size.code() | (tag_a << 2) | (tag_b << 4);
            let a_b = val_a.to_le_bytes();
            let b_b = val_b.to_le_bytes();
            out.extend_from_slice(&[
                OP_IADD, dst.index, meta, 0x00, a_b[0], a_b[1], b_b[0], b_b[1],
            ]);
        }
        AgxInst::IShl { dst, a, shift } => {
            validate_reg(dst)?;
            validate_reg(a)?;
            if shift > 63 {
                return Err(CodecError::InvalidShift(shift));
            }
            let sizes = dst.size.code() | (a.size.code() << 2);
            out.extend_from_slice(&[OP_ISHL, dst.index, a.index, shift, sizes, 0x00]);
        }
        AgxInst::IMad { dst, a, b, c } => {
            validate_reg(dst)?;
            validate_reg(a)?;
            validate_reg(b)?;
            validate_reg(c)?;
            let sizes = dst.size.code()
                | (a.size.code() << 2)
                | (b.size.code() << 4)
                | (c.size.code() << 6);
            out.extend_from_slice(&[OP_IMAD, dst.index, a.index, b.index, c.index, sizes, 0, 0]);
        }
        AgxInst::FAdd { dst, a, b } => {
            validate_reg(dst)?;
            validate_reg(a)?;
            validate_reg(b)?;
            let sizes = dst.size.code() | (a.size.code() << 2) | (b.size.code() << 4);
            out.extend_from_slice(&[OP_FADD, dst.index, a.index, b.index, sizes, 0x00]);
        }
        AgxInst::FMul { dst, a, b } => {
            validate_reg(dst)?;
            validate_reg(a)?;
            validate_reg(b)?;
            let sizes = dst.size.code() | (a.size.code() << 2) | (b.size.code() << 4);
            out.extend_from_slice(&[OP_FMUL, dst.index, a.index, b.index, sizes, 0x00]);
        }
        AgxInst::FFma { dst, a, b, c } => {
            validate_reg(dst)?;
            validate_reg(a)?;
            validate_reg(b)?;
            validate_reg(c)?;
            let sizes = dst.size.code()
                | (a.size.code() << 2)
                | (b.size.code() << 4)
                | (c.size.code() << 6);
            out.extend_from_slice(&[OP_FFMA, dst.index, a.index, b.index, c.index, sizes, 0, 0]);
        }
        AgxInst::DeviceLoad {
            dst,
            base,
            index,
            shift,
            format,
            scoreboard,
        } => {
            validate_reg(dst)?;
            validate_reg(index)?;
            let (base_kind, base_idx) = validate_base(base)?;
            if shift > 3 {
                return Err(CodecError::InvalidShift(shift));
            }
            if scoreboard > MAX_SCOREBOARD {
                return Err(CodecError::InvalidScoreboard(scoreboard));
            }
            let flags = (format as u8) | (shift << 2) | (scoreboard << 4) | (base_kind << 7);
            let sizes = dst.size.code() | (index.size.code() << 2);
            out.extend_from_slice(&[
                OP_DEVICE_LOAD,
                dst.index,
                base_idx,
                index.index,
                flags,
                sizes,
                0x00,
                0x00,
            ]);
        }
        AgxInst::DeviceStore {
            src,
            base,
            index,
            shift,
            format,
            scoreboard,
        } => {
            validate_reg(src)?;
            validate_reg(index)?;
            let (base_kind, base_idx) = validate_base(base)?;
            if shift > 3 {
                return Err(CodecError::InvalidShift(shift));
            }
            if scoreboard > MAX_SCOREBOARD {
                return Err(CodecError::InvalidScoreboard(scoreboard));
            }
            let flags = (format as u8) | (shift << 2) | (scoreboard << 4) | (base_kind << 7);
            let sizes = src.size.code() | (index.size.code() << 2);
            out.extend_from_slice(&[
                OP_DEVICE_STORE,
                src.index,
                base_idx,
                index.index,
                flags,
                sizes,
                0x00,
                0x00,
            ]);
        }
        AgxInst::LocalLoad {
            dst,
            offset,
            format,
        } => {
            validate_reg(dst)?;
            validate_reg(offset)?;
            let meta = (format as u8) | (dst.size.code() << 2) | (offset.size.code() << 4);
            out.extend_from_slice(&[OP_LOCAL_LOAD, dst.index, offset.index, meta, 0x00, 0x00]);
        }
        AgxInst::LocalStore {
            src,
            offset,
            format,
        } => {
            validate_reg(src)?;
            validate_reg(offset)?;
            let meta = (format as u8) | (src.size.code() << 2) | (offset.size.code() << 4);
            out.extend_from_slice(&[OP_LOCAL_STORE, src.index, offset.index, meta, 0x00, 0x00]);
        }
        AgxInst::JmpExecAny { rel_bytes } => {
            if (rel_bytes & 1) != 0 {
                return Err(CodecError::InvalidBranchOffset(rel_bytes));
            }
            let b = rel_bytes.to_le_bytes();
            out.extend_from_slice(&[OP_JMP_EXEC_ANY, 0x00, b[0], b[1], b[2], b[3]]);
        }
        AgxInst::JmpExecNone { rel_bytes } => {
            if (rel_bytes & 1) != 0 {
                return Err(CodecError::InvalidBranchOffset(rel_bytes));
            }
            let b = rel_bytes.to_le_bytes();
            out.extend_from_slice(&[OP_JMP_EXEC_NONE, 0x00, b[0], b[1], b[2], b[3]]);
        }
        AgxInst::ICmpGeBranch { a, b, rel_bytes } => {
            validate_reg(a)?;
            validate_reg(b)?;
            if (rel_bytes & 1) != 0 {
                return Err(CodecError::InvalidBranchOffset(rel_bytes));
            }
            let sizes = a.size.code() | (b.size.code() << 2);
            let rb = rel_bytes.to_le_bytes();
            out.extend_from_slice(&[
                OP_ICMP_GE_BR,
                a.index,
                b.index,
                sizes,
                rb[0],
                rb[1],
                rb[2],
                rb[3],
            ]);
        }
    }
    Ok(())
}

/// Encodes a full instruction slice into a contiguous G13 byte stream.
///
/// # Errors
/// Returns [`CodecError`] on the first invalid instruction.
pub fn encode_program(insts: &[AgxInst]) -> Result<Vec<u8>, CodecError> {
    let total: usize = insts.iter().map(|i| i.byte_len()).sum();
    let mut out = Vec::with_capacity(total);
    for &inst in insts {
        encode_inst(inst, &mut out)?;
    }
    Ok(out)
}
