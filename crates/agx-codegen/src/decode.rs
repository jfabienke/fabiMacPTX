// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Apple G13 AGX instruction decoder (100% bijective inverse of [`crate::encode`]).

use crate::encode::{
    OP_DEVICE_LOAD, OP_DEVICE_STORE, OP_FADD, OP_FFMA, OP_FMUL, OP_GET_SR, OP_IADD, OP_ICMP_GE_BR,
    OP_IMAD, OP_ISHL, OP_JMP_EXEC_ANY, OP_JMP_EXEC_NONE, OP_LOCAL_LOAD, OP_LOCAL_STORE,
    OP_MEMORY_BARRIER, OP_MOV, OP_MOV_IMM32, OP_NOP, OP_STOP, OP_THREADGROUP_BARRIER, OP_WAIT,
};
use crate::isa::{
    AgxInst, BarrierScope, BaseAddr, CodecError, MAX_GPR, MAX_SCOREBOARD, MemFormat, Reg, RegSize,
    Src, SysReg, UniformReg,
};

fn decode_reg(offset: usize, index: u8, size_code: u8) -> Result<Reg, CodecError> {
    let size = RegSize::from_code(size_code).ok_or(CodecError::InvalidField {
        offset,
        detail: "invalid register size code",
    })?;
    if index > MAX_GPR {
        return Err(CodecError::RegisterOutOfRange(index));
    }
    if size == RegSize::Bits64 {
        if !index.is_multiple_of(2) {
            return Err(CodecError::MisalignedRegisterPair(index));
        }
        if index + 1 > MAX_GPR {
            return Err(CodecError::RegisterOutOfRange(index + 1));
        }
    }
    Ok(Reg { index, size })
}

fn decode_src(offset: usize, tag: u8, val: u16) -> Result<Src, CodecError> {
    match tag {
        0 => {
            let index = (val & 0xff) as u8;
            let size_code = ((val >> 8) & 0x3) as u8;
            Ok(Src::Reg(decode_reg(offset, index, size_code)?))
        }
        1 => {
            if val > 0xff {
                return Err(CodecError::InvalidField {
                    offset,
                    detail: "uniform register index > 255",
                });
            }
            Ok(Src::Uniform(UniformReg(val as u8)))
        }
        2 => Ok(Src::Imm16(val)),
        _ => Err(CodecError::InvalidField {
            offset,
            detail: "invalid source tag",
        }),
    }
}

fn decode_base(offset: usize, kind: u8, idx: u8) -> Result<BaseAddr, CodecError> {
    if !idx.is_multiple_of(2) {
        return Err(CodecError::MisalignedRegisterPair(idx));
    }
    match kind {
        0 => Ok(BaseAddr::UniformPair(UniformReg(idx))),
        1 => {
            if idx + 1 > MAX_GPR {
                return Err(CodecError::RegisterOutOfRange(idx + 1));
            }
            Ok(BaseAddr::RegPair(idx))
        }
        _ => Err(CodecError::InvalidField {
            offset,
            detail: "invalid base address kind",
        }),
    }
}

fn require(bytes: &[u8], offset: usize, needed: usize) -> Result<&[u8], CodecError> {
    bytes
        .get(offset..offset + needed)
        .ok_or(CodecError::TruncatedInstruction { offset, needed })
}

/// Decodes a single instruction at `offset`, returning `(instruction, byte_len)`.
///
/// # Errors
/// Returns [`CodecError`] on unknown opcodes, truncated bytes, or invalid operand fields.
pub fn decode_inst(bytes: &[u8], offset: usize) -> Result<(AgxInst, usize), CodecError> {
    let head = require(bytes, offset, 2)?;
    let op = head[0];
    match op {
        OP_NOP => Ok((AgxInst::Nop, 2)),
        OP_STOP => Ok((AgxInst::Stop, 2)),
        OP_WAIT => {
            let slot = head[1];
            if slot > MAX_SCOREBOARD {
                return Err(CodecError::InvalidScoreboard(slot));
            }
            Ok((AgxInst::Wait { slot }, 2))
        }
        OP_THREADGROUP_BARRIER => Ok((AgxInst::ThreadgroupBarrier, 2)),
        OP_MEMORY_BARRIER => {
            let w = require(bytes, offset, 4)?;
            let scope = BarrierScope::from_u8(w[1]).ok_or(CodecError::InvalidField {
                offset,
                detail: "invalid barrier scope",
            })?;
            Ok((AgxInst::MemoryBarrier { scope }, 4))
        }
        OP_MOV_IMM32 => {
            let w = require(bytes, offset, 8)?;
            let dst = decode_reg(offset, w[1], w[2] & 0x3)?;
            let imm = u32::from_le_bytes([w[4], w[5], w[6], w[7]]);
            Ok((AgxInst::MovImm32 { dst, imm }, 8))
        }
        OP_MOV => {
            let w = require(bytes, offset, 6)?;
            let meta = w[2];
            let dst = decode_reg(offset, w[1], meta & 0x3)?;
            let tag = (meta >> 2) & 0x3;
            let val = u16::from_le_bytes([w[4], w[5]]);
            let src = decode_src(offset, tag, val)?;
            Ok((AgxInst::Mov { dst, src }, 6))
        }
        OP_ISHL => {
            let w = require(bytes, offset, 6)?;
            let shift = w[3];
            if shift > 63 {
                return Err(CodecError::InvalidShift(shift));
            }
            let s = w[4];
            let dst = decode_reg(offset, w[1], s & 0x3)?;
            let a = decode_reg(offset, w[2], (s >> 2) & 0x3)?;
            Ok((AgxInst::IShl { dst, a, shift }, 6))
        }
        OP_GET_SR => {
            let w = require(bytes, offset, 4)?;
            let dst = decode_reg(offset, w[1], w[2] & 0x3)?;
            let sr = SysReg::from_u8(w[3]).ok_or(CodecError::InvalidField {
                offset,
                detail: "unknown system register",
            })?;
            Ok((AgxInst::GetSr { dst, sr }, 4))
        }
        OP_IADD => {
            let w = require(bytes, offset, 8)?;
            let meta = w[2];
            let dst = decode_reg(offset, w[1], meta & 0x3)?;
            let tag_a = (meta >> 2) & 0x3;
            let tag_b = (meta >> 4) & 0x3;
            let val_a = u16::from_le_bytes([w[4], w[5]]);
            let val_b = u16::from_le_bytes([w[6], w[7]]);
            let a = decode_src(offset, tag_a, val_a)?;
            let b = decode_src(offset, tag_b, val_b)?;
            Ok((AgxInst::IAdd { dst, a, b }, 8))
        }
        OP_IMAD => {
            let w = require(bytes, offset, 8)?;
            let s = w[5];
            let dst = decode_reg(offset, w[1], s & 0x3)?;
            let a = decode_reg(offset, w[2], (s >> 2) & 0x3)?;
            let b = decode_reg(offset, w[3], (s >> 4) & 0x3)?;
            let c = decode_reg(offset, w[4], (s >> 6) & 0x3)?;
            Ok((AgxInst::IMad { dst, a, b, c }, 8))
        }
        OP_FADD => {
            let w = require(bytes, offset, 6)?;
            let s = w[4];
            let dst = decode_reg(offset, w[1], s & 0x3)?;
            let a = decode_reg(offset, w[2], (s >> 2) & 0x3)?;
            let b = decode_reg(offset, w[3], (s >> 4) & 0x3)?;
            Ok((AgxInst::FAdd { dst, a, b }, 6))
        }
        OP_FMUL => {
            let w = require(bytes, offset, 6)?;
            let s = w[4];
            let dst = decode_reg(offset, w[1], s & 0x3)?;
            let a = decode_reg(offset, w[2], (s >> 2) & 0x3)?;
            let b = decode_reg(offset, w[3], (s >> 4) & 0x3)?;
            Ok((AgxInst::FMul { dst, a, b }, 6))
        }
        OP_FFMA => {
            let w = require(bytes, offset, 8)?;
            let s = w[5];
            let dst = decode_reg(offset, w[1], s & 0x3)?;
            let a = decode_reg(offset, w[2], (s >> 2) & 0x3)?;
            let b = decode_reg(offset, w[3], (s >> 4) & 0x3)?;
            let c = decode_reg(offset, w[4], (s >> 6) & 0x3)?;
            Ok((AgxInst::FFma { dst, a, b, c }, 8))
        }
        OP_DEVICE_LOAD | OP_DEVICE_STORE => {
            let w = require(bytes, offset, 8)?;
            let flags = w[4];
            let sizes = w[5];
            let format = MemFormat::from_u8(flags & 0x3).ok_or(CodecError::InvalidField {
                offset,
                detail: "invalid memory format",
            })?;
            let shift = (flags >> 2) & 0x3;
            let scoreboard = (flags >> 4) & 0x7;
            let base_kind = (flags >> 7) & 0x1;
            let reg = decode_reg(offset, w[1], sizes & 0x3)?;
            let base = decode_base(offset, base_kind, w[2])?;
            let index = decode_reg(offset, w[3], (sizes >> 2) & 0x3)?;
            if op == OP_DEVICE_LOAD {
                Ok((
                    AgxInst::DeviceLoad {
                        dst: reg,
                        base,
                        index,
                        shift,
                        format,
                        scoreboard,
                    },
                    8,
                ))
            } else {
                Ok((
                    AgxInst::DeviceStore {
                        src: reg,
                        base,
                        index,
                        shift,
                        format,
                        scoreboard,
                    },
                    8,
                ))
            }
        }
        OP_LOCAL_LOAD | OP_LOCAL_STORE => {
            let w = require(bytes, offset, 6)?;
            let meta = w[3];
            let format = MemFormat::from_u8(meta & 0x3).ok_or(CodecError::InvalidField {
                offset,
                detail: "invalid local memory format",
            })?;
            let reg = decode_reg(offset, w[1], (meta >> 2) & 0x3)?;
            let off_reg = decode_reg(offset, w[2], (meta >> 4) & 0x3)?;
            if op == OP_LOCAL_LOAD {
                Ok((
                    AgxInst::LocalLoad {
                        dst: reg,
                        offset: off_reg,
                        format,
                    },
                    6,
                ))
            } else {
                Ok((
                    AgxInst::LocalStore {
                        src: reg,
                        offset: off_reg,
                        format,
                    },
                    6,
                ))
            }
        }
        OP_JMP_EXEC_ANY | OP_JMP_EXEC_NONE => {
            let w = require(bytes, offset, 6)?;
            let rel_bytes = i32::from_le_bytes([w[2], w[3], w[4], w[5]]);
            if (rel_bytes & 1) != 0 {
                return Err(CodecError::InvalidBranchOffset(rel_bytes));
            }
            if op == OP_JMP_EXEC_ANY {
                Ok((AgxInst::JmpExecAny { rel_bytes }, 6))
            } else {
                Ok((AgxInst::JmpExecNone { rel_bytes }, 6))
            }
        }
        OP_ICMP_GE_BR => {
            let w = require(bytes, offset, 8)?;
            let s = w[3];
            let a = decode_reg(offset, w[1], s & 0x3)?;
            let b = decode_reg(offset, w[2], (s >> 2) & 0x3)?;
            let rel_bytes = i32::from_le_bytes([w[4], w[5], w[6], w[7]]);
            if (rel_bytes & 1) != 0 {
                return Err(CodecError::InvalidBranchOffset(rel_bytes));
            }
            Ok((AgxInst::ICmpGeBranch { a, b, rel_bytes }, 8))
        }
        _ => Err(CodecError::UnknownOpcode { offset, opcode: op }),
    }
}

/// Decodes a complete G13 byte stream into instructions.
///
/// # Errors
/// Returns [`CodecError`] on any invalid or truncated instruction.
pub fn decode_program(bytes: &[u8]) -> Result<Vec<AgxInst>, CodecError> {
    let mut insts = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let (inst, len) = decode_inst(bytes, offset)?;
        insts.push(inst);
        offset += len;
    }
    Ok(insts)
}
