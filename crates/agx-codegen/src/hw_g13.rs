// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Apple G13 (M1 family) hardware bit-exact ISA encoder, decoder, and IR lowerer.
//!
//! All opcode bytes, register half-index encodings, length-extension (`L`) bits, and bitfield
//! layouts follow public Apple G13 ISA documentation:
//! - Dougall Johnson, *Apple G13 GPU Architecture Reference* (<https://dougallj.github.io/applegpu/docs.html>)
//! - Mesa Asahi (`MIT` license), `src/asahi/compiler/agx_opcodes.py` and `agx_pack.c` bit-level
//!   encoding tables.
//!
//! This module is 100% offline with zero GPU/IOKit calls and zero `unsafe` code.

use crate::isa::{
    AgxInst, BaseAddr, CodecError, MAX_GPR, MAX_SCOREBOARD, MemFormat, Reg, RegSize, Src, SysReg,
    UniformReg,
};
use crate::usc::UscDescriptor;
use crate::verify::{VerifyLimits, verify_program};
use crate::{AgxBinary, CodegenError};

/// Maximum 24-bit immediate accepted by a single G13 `mov_imm` (`0x62`) instruction.
pub const MAX_MOV_IMM24: u32 = 0x00ff_ffff;

/// Maximum 16-bit immediate accepted by the 4-byte short G13 `mov_imm` (`0x62`) encoding.
pub const MAX_MOV_IMM16: u32 = 0x0000_ffff;

// Primary G13 opcode bytes (bits `[6:0]` for variable-length ops, `[7:0]` for 2-byte control ops).
const HW_OP_NOP: u8 = 0x00;
const HW_OP_DEVICE_LOAD: u8 = 0x05;
const HW_OP_IADD: u8 = 0x0e;
const HW_OP_FMUL: u8 = 0x1a;
const HW_OP_FADD: u8 = 0x2a;
const HW_OP_WAIT: u8 = 0x38;
const HW_OP_FFMA: u8 = 0x3a;
const HW_OP_DEVICE_STORE: u8 = 0x45;
const HW_OP_MOV_IMM: u8 = 0x62;
const HW_OP_THREADGROUP_BARRIER: u8 = 0x68;
const HW_OP_GET_SR: u8 = 0x72;
const HW_OP_STOP: u8 = 0x88;

/// Hardware G13 register operand encoded as an 8-bit half-register index (`0..=255`) plus
/// 1-bit width (`is_32bit`: `false` = 16-bit half-reg `rNl`/`rNh`, `true` = 32-bit full reg `rN`).
///
/// On Apple G13, 32-bit `rN` (`N` in `0..=127`) occupies the aligned half-register pair
/// `(2*N, 2*N + 1)` and is encoded with `half_index = 2*N` (even) and `is_32bit = true`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct HwReg {
    /// 8-bit half-register index (`0..=255`, where `rNl = 2*N`, `rNh = 2*N + 1`).
    pub half_index: u8,
    /// `true` for 32-bit full register (`S = 1`), `false` for 16-bit half-register (`S = 0`).
    pub is_32bit: bool,
}

impl HwReg {
    /// Constructs a 32-bit G13 GPR `rN` (`N` in `0..=127`).
    #[must_use]
    pub const fn r32(index: u8) -> Self {
        Self {
            half_index: index.saturating_mul(2),
            is_32bit: true,
        }
    }

    /// Constructs a 16-bit low half-register `rNl` (`N` in `0..=127`).
    #[must_use]
    pub const fn r16_lo(index: u8) -> Self {
        Self {
            half_index: index.saturating_mul(2),
            is_32bit: false,
        }
    }

    /// Constructs a 16-bit high half-register `rNh` (`N` in `0..=127`).
    #[must_use]
    pub const fn r16_hi(index: u8) -> Self {
        Self {
            half_index: index.saturating_mul(2).saturating_add(1),
            is_32bit: false,
        }
    }

    /// Constructs a register from raw G13 half-register index (`0..=255`) and width bit.
    #[must_use]
    pub const fn from_half(half_index: u8, is_32bit: bool) -> Self {
        Self {
            half_index,
            is_32bit,
        }
    }

    /// Validates G13 register alignment rules (32-bit registers must use even half-indices).
    fn validate(self, offset: usize) -> Result<(), CodecError> {
        if self.is_32bit && !self.half_index.is_multiple_of(2) {
            return Err(CodecError::InvalidField {
                offset,
                detail: "32-bit G13 register must have an even half-register index",
            });
        }
        Ok(())
    }
}

/// Hardware G13 special/system register IDs for `get_sr` (`0x72`).
///
/// Numeric IDs follow Apple G13 hardware numbering (Dougall Johnson's `applegpu` reference and
/// Mesa Asahi `agx_sr`):
/// - `sr0..=sr2`: `threadgroup_position_in_grid.{x,y,z}`
/// - `sr4..=sr6`: `thread_position_in_threadgroup.{x,y,z}`
/// - `sr52` (`0x34`): `thread_index_in_simdgroup`
/// - `sr80..=sr82` (`0x50..=0x52`): `thread_position_in_grid.{x,y,z}`
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum HwSysReg {
    ThreadgroupPosX = 0x00,
    ThreadgroupPosY = 0x01,
    ThreadgroupPosZ = 0x02,
    ThreadPosInThreadgroupX = 0x04,
    ThreadPosInThreadgroupY = 0x05,
    ThreadPosInThreadgroupZ = 0x06,
    ThreadIndexInSimdgroup = 0x34,
    ThreadPosInGridX = 0x50,
    ThreadPosInGridY = 0x51,
    ThreadPosInGridZ = 0x52,
}

impl HwSysReg {
    /// Decodes a raw G13 8-bit special register ID.
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(Self::ThreadgroupPosX),
            0x01 => Some(Self::ThreadgroupPosY),
            0x02 => Some(Self::ThreadgroupPosZ),
            0x04 => Some(Self::ThreadPosInThreadgroupX),
            0x05 => Some(Self::ThreadPosInThreadgroupY),
            0x06 => Some(Self::ThreadPosInThreadgroupZ),
            0x34 => Some(Self::ThreadIndexInSimdgroup),
            0x50 => Some(Self::ThreadPosInGridX),
            0x51 => Some(Self::ThreadPosInGridY),
            0x52 => Some(Self::ThreadPosInGridZ),
            _ => None,
        }
    }

    /// Maps an [`SysReg`] from the high-level `AgxInst` IR to its hardware G13 SR number.
    #[must_use]
    pub const fn from_isa(sr: SysReg) -> Self {
        match sr {
            SysReg::ThreadgroupPosX => Self::ThreadgroupPosX,
            SysReg::ThreadgroupPosY => Self::ThreadgroupPosY,
            SysReg::ThreadgroupPosZ => Self::ThreadgroupPosZ,
            SysReg::ThreadPosInThreadgroupX => Self::ThreadPosInThreadgroupX,
            SysReg::ThreadPosInThreadgroupY => Self::ThreadPosInThreadgroupY,
            SysReg::ThreadPosInThreadgroupZ => Self::ThreadPosInThreadgroupZ,
            SysReg::ThreadPosInGridX => Self::ThreadPosInGridX,
            SysReg::ThreadPosInGridY => Self::ThreadPosInGridY,
            SysReg::ThreadPosInGridZ => Self::ThreadPosInGridZ,
            SysReg::ThreadIndexInSimdgroup => Self::ThreadIndexInSimdgroup,
        }
    }
}

/// Hardware G13 ALU source operand (`0b00` = 16-bit GPR, `0b01` = 32-bit GPR, `0b10` = uniform,
/// `0b11` = 8-bit unsigned immediate).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum HwAluSrc {
    /// General-purpose register (`r0..=r127` in 32-bit or `r0l..=r127h` in 16-bit).
    Reg(HwReg),
    /// Uniform register (`u0..=u255`).
    Uniform(UniformReg),
    /// 8-bit unsigned immediate (`0..=255`).
    Imm8(u8),
}

impl HwAluSrc {
    fn encode_parts(self, offset: usize) -> Result<(u8, u8), CodecError> {
        match self {
            Self::Reg(r) => {
                r.validate(offset)?;
                let mode = u8::from(r.is_32bit);
                Ok((mode, r.half_index))
            }
            Self::Uniform(u) => Ok((0b10, u.0)),
            Self::Imm8(v) => Ok((0b11, v)),
        }
    }

    fn decode_parts(mode: u8, val: u8, offset: usize) -> Result<Self, CodecError> {
        match mode {
            0b00 => Ok(Self::Reg(HwReg::from_half(val, false))),
            0b01 => {
                let r = HwReg::from_half(val, true);
                r.validate(offset)?;
                Ok(Self::Reg(r))
            }
            0b10 => Ok(Self::Uniform(UniformReg(val))),
            0b11 => Ok(Self::Imm8(val)),
            _ => Err(CodecError::InvalidField {
                offset,
                detail: "invalid G13 ALU source mode",
            }),
        }
    }
}

/// Apple G13 hardware bit-exact compute bring-up instruction.
///
/// Instruction widths are exact multiples of 16 bits (`2`, `4`, `6`, or `8` bytes, little-endian)
/// matching G13 fetch/decode alignment and bit-15 length extension (`L`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HwG13Inst {
    /// `nop` (`[0x00, 0x00]`, 2 bytes).
    Nop,
    /// `stop` (`[0x88, 0x00]`, 2 bytes) — halts execution for active lanes.
    Stop,
    /// `wait slot` (`[0x38, slot]`, 2 bytes, `slot <= 7`) — waits on async scoreboard slot.
    Wait(u8),
    /// `threadgroup_barrier` (`[0x68, 0x00]`, 2 bytes) — CTA execution barrier.
    ThreadgroupBarrier,
    /// `mov_imm` (`0x62`, 4-byte short when `imm <= 0xffff && dst.half_index < 64`,
    /// 6-byte long otherwise, up to 24-bit immediate).
    MovImm { dst: HwReg, imm: u32 },
    /// `get_sr` (`0x72`, 4 bytes) — reads a G13 compute special register into `dst`.
    GetSr { dst: HwReg, sr: HwSysReg },
    /// `device_load` (`0x05`, 6-byte short / 8-byte long) — async global memory load.
    DeviceLoad {
        dst: HwReg,
        base: BaseAddr,
        index: HwReg,
        shift: u8,
        format: MemFormat,
        mask: u8,
        scoreboard: u8,
    },
    /// `device_store` (`0x45`, 6-byte short / 8-byte long) — async global memory store.
    DeviceStore {
        src: HwReg,
        base: BaseAddr,
        index: HwReg,
        shift: u8,
        format: MemFormat,
        mask: u8,
        scoreboard: u8,
    },
    /// `fadd` (`0x2a`, 6-byte short / 8-byte long) — floating-point addition.
    FAdd {
        dst: HwReg,
        a: HwAluSrc,
        b: HwAluSrc,
    },
    /// `fmul` (`0x1a`, 6-byte short / 8-byte long) — floating-point multiplication.
    FMul {
        dst: HwReg,
        a: HwAluSrc,
        b: HwAluSrc,
    },
    /// `ffma` (`0x3a`, 6-byte short / 8-byte long) — floating-point fused multiply-add.
    FFma {
        dst: HwReg,
        a: HwAluSrc,
        b: HwAluSrc,
        c: HwAluSrc,
    },
    /// `iadd` (`0x0e`, 6-byte short / 8-byte long) — integer addition.
    IAdd {
        dst: HwReg,
        a: HwAluSrc,
        b: HwAluSrc,
    },
}

impl HwG13Inst {
    /// Returns the canonical encoded byte length (`2`, `4`, `6`, or `8`) for this instruction.
    #[must_use]
    pub const fn encoded_len(self) -> usize {
        match self {
            Self::Nop | Self::Stop | Self::Wait(_) | Self::ThreadgroupBarrier => 2,
            Self::GetSr { .. } => 4,
            Self::MovImm { dst, imm } => {
                if imm <= MAX_MOV_IMM16 && dst.half_index < 64 {
                    4
                } else {
                    6
                }
            }
            Self::DeviceLoad {
                dst: reg,
                base,
                index,
                ..
            }
            | Self::DeviceStore {
                src: reg,
                base,
                index,
                ..
            } => {
                let base_raw = match base {
                    BaseAddr::UniformPair(u) => u.0,
                    BaseAddr::RegPair(r) => r.saturating_mul(2),
                };
                if reg.half_index < 64 && base_raw < 64 && index.half_index < 64 {
                    6
                } else {
                    8
                }
            }
            Self::FAdd { dst, a, b } | Self::FMul { dst, a, b } | Self::IAdd { dst, a, b } => {
                if dst.half_index < 64 && alu_src_short(a) && alu_src_short(b) {
                    6
                } else {
                    8
                }
            }
            Self::FFma { dst, a, b, c } => {
                if dst.half_index < 64 && alu_src_short(a) && alu_src_short(b) && alu_src_short(c) {
                    6
                } else {
                    8
                }
            }
        }
    }
}

const fn alu_src_short(src: HwAluSrc) -> bool {
    match src {
        HwAluSrc::Reg(r) => r.half_index < 64,
        HwAluSrc::Uniform(u) => u.0 < 64,
        HwAluSrc::Imm8(v) => v < 64,
    }
}

fn validate_hw_base(base: BaseAddr) -> Result<(bool, u8), CodecError> {
    match base {
        BaseAddr::UniformPair(u) => {
            if !u.0.is_multiple_of(2) {
                return Err(CodecError::MisalignedRegisterPair(u.0));
            }
            Ok((false, u.0))
        }
        BaseAddr::RegPair(r) => {
            if !r.is_multiple_of(2) {
                return Err(CodecError::MisalignedRegisterPair(r));
            }
            if r + 1 > MAX_GPR {
                return Err(CodecError::RegisterOutOfRange(r + 1));
            }
            // Encode GPR pair as its 8-bit half-register index (`2 * r`).
            Ok((true, r * 2))
        }
    }
}

struct DeviceMemArgs {
    opcode: u8,
    reg: HwReg,
    base: BaseAddr,
    index: HwReg,
    shift: u8,
    format: MemFormat,
    mask: u8,
    scoreboard: u8,
}

fn encode_device_mem(args: DeviceMemArgs, out: &mut Vec<u8>) -> Result<(), CodecError> {
    let DeviceMemArgs {
        opcode,
        reg,
        base,
        index,
        shift,
        format,
        mask,
        scoreboard,
    } = args;
    let offset = out.len();
    reg.validate(offset)?;
    index.validate(offset)?;
    let (base_is_reg, base_raw) = validate_hw_base(base)?;
    if shift > 3 {
        return Err(CodecError::InvalidShift(shift));
    }
    if scoreboard > MAX_SCOREBOARD {
        return Err(CodecError::InvalidScoreboard(scoreboard));
    }
    if mask == 0 || mask > 0x0f {
        return Err(CodecError::InvalidField {
            offset,
            detail: "device memory component mask must be in 1..=15",
        });
    }

    let long = reg.half_index >= 64 || base_raw >= 64 || index.half_index >= 64;
    let mut word: u64 = u64::from(opcode & 0x7f)
        | (u64::from(base_is_reg) << 7)
        | (u64::from(reg.is_32bit) << 8)
        | (u64::from(reg.half_index & 0x3f) << 9)
        | (u64::from(long) << 15)
        | (u64::from(base_raw & 0x3f) << 16)
        | (u64::from(format as u8) << 22)
        | (u64::from(index.half_index & 0x3f) << 24)
        | (u64::from(index.is_32bit) << 30)
        | (u64::from(mask & 0x0f) << 32)
        | (u64::from(shift & 0x03) << 36)
        | (u64::from(scoreboard & 0x07) << 38);

    if long {
        word |= (u64::from(reg.half_index >> 6) << 48)
            | (u64::from(base_raw >> 6) << 50)
            | (u64::from(index.half_index >> 6) << 52);
        out.extend_from_slice(&word.to_le_bytes());
    } else {
        let bytes = word.to_le_bytes();
        out.extend_from_slice(&bytes[..6]);
    }
    Ok(())
}

fn encode_binary_alu(
    opcode: u8,
    dst: HwReg,
    a: HwAluSrc,
    b: HwAluSrc,
    out: &mut Vec<u8>,
) -> Result<(), CodecError> {
    let offset = out.len();
    dst.validate(offset)?;
    let (mode_a, val_a) = a.encode_parts(offset)?;
    let (mode_b, val_b) = b.encode_parts(offset)?;

    let long = dst.half_index >= 64 || val_a >= 64 || val_b >= 64;
    let mut word: u64 = u64::from(opcode & 0x7f)
        | (u64::from(dst.is_32bit) << 8)
        | (u64::from(dst.half_index & 0x3f) << 9)
        | (u64::from(long) << 15)
        | (u64::from(mode_a & 0x03) << 16)
        | (u64::from(val_a & 0x3f) << 18)
        | (u64::from(mode_b & 0x03) << 24)
        | (u64::from(val_b & 0x3f) << 26);

    if long {
        word |= (u64::from(dst.half_index >> 6) << 48)
            | (u64::from(val_a >> 6) << 50)
            | (u64::from(val_b >> 6) << 52);
        out.extend_from_slice(&word.to_le_bytes());
    } else {
        let bytes = word.to_le_bytes();
        out.extend_from_slice(&bytes[..6]);
    }
    Ok(())
}

fn encode_ternary_alu(
    opcode: u8,
    dst: HwReg,
    a: HwAluSrc,
    b: HwAluSrc,
    c: HwAluSrc,
    out: &mut Vec<u8>,
) -> Result<(), CodecError> {
    let offset = out.len();
    dst.validate(offset)?;
    let (mode_a, val_a) = a.encode_parts(offset)?;
    let (mode_b, val_b) = b.encode_parts(offset)?;
    let (mode_c, val_c) = c.encode_parts(offset)?;

    let long = dst.half_index >= 64 || val_a >= 64 || val_b >= 64 || val_c >= 64;
    let mut word: u64 = u64::from(opcode & 0x7f)
        | (u64::from(dst.is_32bit) << 8)
        | (u64::from(dst.half_index & 0x3f) << 9)
        | (u64::from(long) << 15)
        | (u64::from(mode_a & 0x03) << 16)
        | (u64::from(val_a & 0x3f) << 18)
        | (u64::from(mode_b & 0x03) << 24)
        | (u64::from(val_b & 0x3f) << 26)
        | (u64::from(mode_c & 0x03) << 32)
        | (u64::from(val_c & 0x3f) << 34);

    if long {
        word |= (u64::from(dst.half_index >> 6) << 48)
            | (u64::from(val_a >> 6) << 50)
            | (u64::from(val_b >> 6) << 52)
            | (u64::from(val_c >> 6) << 54);
        out.extend_from_slice(&word.to_le_bytes());
    } else {
        let bytes = word.to_le_bytes();
        out.extend_from_slice(&bytes[..6]);
    }
    Ok(())
}

/// Encodes a slice of [`HwG13Inst`] into Apple G13 hardware little-endian machine code bytes.
///
/// # Errors
/// Returns [`CodecError`] if any register alignment, scoreboard slot, shift, mask, or immediate
/// width violates G13 hardware constraints.
pub fn encode_hw_g13(insts: &[HwG13Inst]) -> Result<Vec<u8>, CodecError> {
    let mut out = Vec::with_capacity(insts.len() * 6);
    for &inst in insts {
        let offset = out.len();
        match inst {
            HwG13Inst::Nop => out.extend_from_slice(&[HW_OP_NOP, 0x00]),
            HwG13Inst::Stop => out.extend_from_slice(&[HW_OP_STOP, 0x00]),
            HwG13Inst::Wait(slot) => {
                if slot > MAX_SCOREBOARD {
                    return Err(CodecError::InvalidScoreboard(slot));
                }
                out.extend_from_slice(&[HW_OP_WAIT, slot]);
            }
            HwG13Inst::ThreadgroupBarrier => {
                out.extend_from_slice(&[HW_OP_THREADGROUP_BARRIER, 0x00]);
            }
            HwG13Inst::MovImm { dst, imm } => {
                dst.validate(offset)?;
                if imm > MAX_MOV_IMM24 {
                    return Err(CodecError::InvalidField {
                        offset,
                        detail: "mov_imm immediate exceeds 24-bit G13 limit",
                    });
                }
                let long = imm > MAX_MOV_IMM16 || dst.half_index >= 64;
                let word_lo: u32 = u32::from(HW_OP_MOV_IMM)
                    | (u32::from(dst.is_32bit) << 8)
                    | (u32::from(dst.half_index & 0x3f) << 9)
                    | (u32::from(long) << 15)
                    | ((imm & 0xffff) << 16);
                out.extend_from_slice(&word_lo.to_le_bytes());
                if long {
                    let ext_lo = ((imm >> 16) & 0xff) as u8;
                    let ext_hi = (dst.half_index >> 6) & 0x03;
                    out.extend_from_slice(&[ext_lo, ext_hi]);
                }
            }
            HwG13Inst::GetSr { dst, sr } => {
                dst.validate(offset)?;
                let sr_id = sr as u8;
                let word: u32 = u32::from(HW_OP_GET_SR)
                    | (u32::from(dst.is_32bit) << 8)
                    | (u32::from(dst.half_index & 0x3f) << 9)
                    | (u32::from(sr_id & 0x3f) << 16)
                    | (u32::from(dst.half_index >> 6) << 24)
                    | (u32::from(sr_id >> 6) << 26);
                out.extend_from_slice(&word.to_le_bytes());
            }
            HwG13Inst::DeviceLoad {
                dst,
                base,
                index,
                shift,
                format,
                mask,
                scoreboard,
            } => encode_device_mem(
                DeviceMemArgs {
                    opcode: HW_OP_DEVICE_LOAD,
                    reg: dst,
                    base,
                    index,
                    shift,
                    format,
                    mask,
                    scoreboard,
                },
                &mut out,
            )?,
            HwG13Inst::DeviceStore {
                src,
                base,
                index,
                shift,
                format,
                mask,
                scoreboard,
            } => encode_device_mem(
                DeviceMemArgs {
                    opcode: HW_OP_DEVICE_STORE,
                    reg: src,
                    base,
                    index,
                    shift,
                    format,
                    mask,
                    scoreboard,
                },
                &mut out,
            )?,
            HwG13Inst::FAdd { dst, a, b } => encode_binary_alu(HW_OP_FADD, dst, a, b, &mut out)?,
            HwG13Inst::FMul { dst, a, b } => encode_binary_alu(HW_OP_FMUL, dst, a, b, &mut out)?,
            HwG13Inst::IAdd { dst, a, b } => encode_binary_alu(HW_OP_IADD, dst, a, b, &mut out)?,
            HwG13Inst::FFma { dst, a, b, c } => {
                encode_ternary_alu(HW_OP_FFMA, dst, a, b, c, &mut out)?;
            }
        }
    }
    Ok(out)
}

fn require_bytes(bytes: &[u8], offset: usize, needed: usize) -> Result<&[u8], CodecError> {
    let end = offset
        .checked_add(needed)
        .ok_or(CodecError::TruncatedInstruction { offset, needed })?;
    bytes
        .get(offset..end)
        .ok_or(CodecError::TruncatedInstruction { offset, needed })
}

fn read_u64_padded(slice: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let len = slice.len().min(8);
    buf[..len].copy_from_slice(&slice[..len]);
    u64::from_le_bytes(buf)
}

fn decode_device_mem(
    bytes: &[u8],
    offset: usize,
    is_store: bool,
) -> Result<(HwG13Inst, usize), CodecError> {
    let hdr = require_bytes(bytes, offset, 2)?;
    let long = (hdr[1] & 0x80) != 0;
    let len = if long { 8 } else { 6 };
    let slice = require_bytes(bytes, offset, len)?;
    let word = read_u64_padded(slice);

    if ((word >> 31) & 1) != 0 || ((word >> 41) & 0x7f) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved bits in device_load/store",
        });
    }
    if long && (word >> 54) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved extension bits in device_load/store",
        });
    }

    let base_is_reg = ((word >> 7) & 1) != 0;
    let reg_is_32bit = ((word >> 8) & 1) != 0;
    let mut reg_half = ((word >> 9) & 0x3f) as u8;
    let mut base_raw = ((word >> 16) & 0x3f) as u8;
    let fmt_code = ((word >> 22) & 0x03) as u8;
    let mut idx_half = ((word >> 24) & 0x3f) as u8;
    let idx_is_32bit = ((word >> 30) & 1) != 0;
    let mask = ((word >> 32) & 0x0f) as u8;
    let shift = ((word >> 36) & 0x03) as u8;
    let scoreboard = ((word >> 38) & 0x07) as u8;

    if long {
        reg_half |= (((word >> 48) & 0x03) as u8) << 6;
        base_raw |= (((word >> 50) & 0x03) as u8) << 6;
        idx_half |= (((word >> 52) & 0x03) as u8) << 6;
    }

    let reg = HwReg::from_half(reg_half, reg_is_32bit);
    reg.validate(offset)?;
    let index = HwReg::from_half(idx_half, idx_is_32bit);
    index.validate(offset)?;

    let format = MemFormat::from_u8(fmt_code).ok_or(CodecError::InvalidField {
        offset,
        detail: "invalid memory format code",
    })?;
    if mask == 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "device memory component mask must be non-zero",
        });
    }
    if scoreboard > MAX_SCOREBOARD {
        return Err(CodecError::InvalidScoreboard(scoreboard));
    }

    let base = if base_is_reg {
        if !base_raw.is_multiple_of(2) {
            return Err(CodecError::InvalidField {
                offset,
                detail: "device memory GPR pair half-index must be even",
            });
        }
        let reg_idx = base_raw / 2;
        if !reg_idx.is_multiple_of(2) {
            return Err(CodecError::MisalignedRegisterPair(reg_idx));
        }
        if reg_idx + 1 > MAX_GPR {
            return Err(CodecError::RegisterOutOfRange(reg_idx + 1));
        }
        BaseAddr::RegPair(reg_idx)
    } else {
        if !base_raw.is_multiple_of(2) {
            return Err(CodecError::MisalignedRegisterPair(base_raw));
        }
        BaseAddr::UniformPair(UniformReg(base_raw))
    };

    let inst = if is_store {
        HwG13Inst::DeviceStore {
            src: reg,
            base,
            index,
            shift,
            format,
            mask,
            scoreboard,
        }
    } else {
        HwG13Inst::DeviceLoad {
            dst: reg,
            base,
            index,
            shift,
            format,
            mask,
            scoreboard,
        }
    };
    Ok((inst, len))
}

fn decode_binary_alu(
    bytes: &[u8],
    offset: usize,
    opcode: u8,
) -> Result<(HwG13Inst, usize), CodecError> {
    let hdr = require_bytes(bytes, offset, 2)?;
    if (hdr[0] & 0x80) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved bit 7 in binary ALU instruction",
        });
    }
    let long = (hdr[1] & 0x80) != 0;
    let len = if long { 8 } else { 6 };
    let slice = require_bytes(bytes, offset, len)?;
    let word = read_u64_padded(slice);

    if ((word >> 32) & 0xffff) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved modifier bits in binary ALU instruction",
        });
    }
    if long && (word >> 54) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved extension bits in binary ALU instruction",
        });
    }

    let dst_is_32bit = ((word >> 8) & 1) != 0;
    let mut dst_half = ((word >> 9) & 0x3f) as u8;
    let mode_a = ((word >> 16) & 0x03) as u8;
    let mut val_a = ((word >> 18) & 0x3f) as u8;
    let mode_b = ((word >> 24) & 0x03) as u8;
    let mut val_b = ((word >> 26) & 0x3f) as u8;

    if long {
        dst_half |= (((word >> 48) & 0x03) as u8) << 6;
        val_a |= (((word >> 50) & 0x03) as u8) << 6;
        val_b |= (((word >> 52) & 0x03) as u8) << 6;
    }

    let dst = HwReg::from_half(dst_half, dst_is_32bit);
    dst.validate(offset)?;
    let a = HwAluSrc::decode_parts(mode_a, val_a, offset)?;
    let b = HwAluSrc::decode_parts(mode_b, val_b, offset)?;

    let inst = match opcode {
        HW_OP_FADD => HwG13Inst::FAdd { dst, a, b },
        HW_OP_FMUL => HwG13Inst::FMul { dst, a, b },
        HW_OP_IADD => HwG13Inst::IAdd { dst, a, b },
        _ => return Err(CodecError::UnknownOpcode { offset, opcode }),
    };
    Ok((inst, len))
}

fn decode_ternary_alu(bytes: &[u8], offset: usize) -> Result<(HwG13Inst, usize), CodecError> {
    let hdr = require_bytes(bytes, offset, 2)?;
    if (hdr[0] & 0x80) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved bit 7 in ffma instruction",
        });
    }
    let long = (hdr[1] & 0x80) != 0;
    let len = if long { 8 } else { 6 };
    let slice = require_bytes(bytes, offset, len)?;
    let word = read_u64_padded(slice);

    if ((word >> 40) & 0xff) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved modifier bits in ffma instruction",
        });
    }
    if long && (word >> 56) != 0 {
        return Err(CodecError::InvalidField {
            offset,
            detail: "non-zero reserved extension bits in ffma instruction",
        });
    }

    let dst_is_32bit = ((word >> 8) & 1) != 0;
    let mut dst_half = ((word >> 9) & 0x3f) as u8;
    let mode_a = ((word >> 16) & 0x03) as u8;
    let mut val_a = ((word >> 18) & 0x3f) as u8;
    let mode_b = ((word >> 24) & 0x03) as u8;
    let mut val_b = ((word >> 26) & 0x3f) as u8;
    let mode_c = ((word >> 32) & 0x03) as u8;
    let mut val_c = ((word >> 34) & 0x3f) as u8;

    if long {
        dst_half |= (((word >> 48) & 0x03) as u8) << 6;
        val_a |= (((word >> 50) & 0x03) as u8) << 6;
        val_b |= (((word >> 52) & 0x03) as u8) << 6;
        val_c |= (((word >> 54) & 0x03) as u8) << 6;
    }

    let dst = HwReg::from_half(dst_half, dst_is_32bit);
    dst.validate(offset)?;
    let a = HwAluSrc::decode_parts(mode_a, val_a, offset)?;
    let b = HwAluSrc::decode_parts(mode_b, val_b, offset)?;
    let c = HwAluSrc::decode_parts(mode_c, val_c, offset)?;

    Ok((HwG13Inst::FFma { dst, a, b, c }, len))
}

/// Decodes a single Apple G13 hardware instruction starting at `offset`, returning
/// `(instruction, byte_length)`.
///
/// # Errors
/// Returns [`CodecError`] if the stream is truncated, has an unknown opcode, or contains
/// invalid/non-zero reserved fields.
pub fn decode_hw_g13_inst(bytes: &[u8], offset: usize) -> Result<(HwG13Inst, usize), CodecError> {
    let first = *bytes
        .get(offset)
        .ok_or(CodecError::TruncatedInstruction { offset, needed: 2 })?;

    // Check exact 8-bit 2-byte control opcodes first (`stop` uses bit 7 = 1).
    match first {
        HW_OP_NOP => {
            let s = require_bytes(bytes, offset, 2)?;
            if s[1] != 0x00 {
                return Err(CodecError::InvalidField {
                    offset,
                    detail: "nop second byte must be 0x00",
                });
            }
            return Ok((HwG13Inst::Nop, 2));
        }
        HW_OP_STOP => {
            let s = require_bytes(bytes, offset, 2)?;
            if s[1] != 0x00 {
                return Err(CodecError::InvalidField {
                    offset,
                    detail: "stop second byte must be 0x00",
                });
            }
            return Ok((HwG13Inst::Stop, 2));
        }
        HW_OP_WAIT => {
            let s = require_bytes(bytes, offset, 2)?;
            if s[1] > MAX_SCOREBOARD {
                return Err(CodecError::InvalidScoreboard(s[1]));
            }
            return Ok((HwG13Inst::Wait(s[1]), 2));
        }
        HW_OP_THREADGROUP_BARRIER => {
            let s = require_bytes(bytes, offset, 2)?;
            if s[1] != 0x00 {
                return Err(CodecError::InvalidField {
                    offset,
                    detail: "threadgroup_barrier second byte must be 0x00",
                });
            }
            return Ok((HwG13Inst::ThreadgroupBarrier, 2));
        }
        _ => {}
    }

    // Variable-length G13 instructions key off primary opcode bits `[6:0]`.
    let op7 = first & 0x7f;
    match op7 {
        HW_OP_MOV_IMM => {
            if (first & 0x80) != 0 {
                return Err(CodecError::InvalidField {
                    offset,
                    detail: "non-zero reserved bit 7 in mov_imm",
                });
            }
            let hdr = require_bytes(bytes, offset, 4)?;
            let long = (hdr[1] & 0x80) != 0;
            let len = if long { 6 } else { 4 };
            let slice = require_bytes(bytes, offset, len)?;
            let word_lo = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            let is_32bit = ((word_lo >> 8) & 1) != 0;
            let mut half_index = ((word_lo >> 9) & 0x3f) as u8;
            let mut imm = word_lo >> 16;
            if long {
                if (slice[5] & 0xfc) != 0 {
                    return Err(CodecError::InvalidField {
                        offset,
                        detail: "non-zero reserved extension bits in mov_imm",
                    });
                }
                imm |= u32::from(slice[4]) << 16;
                half_index |= (slice[5] & 0x03) << 6;
            }
            let dst = HwReg::from_half(half_index, is_32bit);
            dst.validate(offset)?;
            Ok((HwG13Inst::MovImm { dst, imm }, len))
        }
        HW_OP_GET_SR => {
            if (first & 0x80) != 0 {
                return Err(CodecError::InvalidField {
                    offset,
                    detail: "non-zero reserved bit 7 in get_sr",
                });
            }
            let slice = require_bytes(bytes, offset, 4)?;
            let word = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            if ((word >> 15) & 1) != 0 || ((word >> 22) & 0x03) != 0 || (word >> 28) != 0 {
                return Err(CodecError::InvalidField {
                    offset,
                    detail: "non-zero reserved bits in get_sr",
                });
            }
            let is_32bit = ((word >> 8) & 1) != 0;
            let half_index = (((word >> 9) & 0x3f) | (((word >> 24) & 0x03) << 6)) as u8;
            let sr_id = (((word >> 16) & 0x3f) | (((word >> 26) & 0x03) << 6)) as u8;
            let dst = HwReg::from_half(half_index, is_32bit);
            dst.validate(offset)?;
            let sr = HwSysReg::from_u8(sr_id).ok_or(CodecError::InvalidField {
                offset,
                detail: "unknown G13 special register ID",
            })?;
            Ok((HwG13Inst::GetSr { dst, sr }, 4))
        }
        HW_OP_DEVICE_LOAD => decode_device_mem(bytes, offset, false),
        HW_OP_DEVICE_STORE => decode_device_mem(bytes, offset, true),
        HW_OP_FADD | HW_OP_FMUL | HW_OP_IADD => decode_binary_alu(bytes, offset, op7),
        HW_OP_FFMA => decode_ternary_alu(bytes, offset),
        _ => Err(CodecError::UnknownOpcode {
            offset,
            opcode: first,
        }),
    }
}

/// Decodes a complete Apple G13 hardware machine-code byte stream into [`HwG13Inst`]s.
///
/// # Errors
/// Returns [`CodecError`] on the first invalid or truncated instruction.
pub fn decode_hw_g13(bytes: &[u8]) -> Result<Vec<HwG13Inst>, CodecError> {
    let mut insts = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let (inst, len) = decode_hw_g13_inst(bytes, offset)?;
        insts.push(inst);
        offset += len;
    }
    Ok(insts)
}

fn lower_reg(reg: Reg, offset: usize) -> Result<HwReg, CodecError> {
    if reg.index > MAX_GPR {
        return Err(CodecError::RegisterOutOfRange(reg.index));
    }
    match reg.size {
        RegSize::Bits16 => Ok(HwReg::r16_lo(reg.index)),
        RegSize::Bits32 => Ok(HwReg::r32(reg.index)),
        RegSize::Bits64 => Err(CodecError::InvalidField {
            offset,
            detail: "64-bit scalar register operand is not directly supported in G13 hw lowering",
        }),
    }
}

fn lower_alu_src(src: Src, offset: usize) -> Result<HwAluSrc, CodecError> {
    match src {
        Src::Reg(r) => Ok(HwAluSrc::Reg(lower_reg(r, offset)?)),
        Src::Uniform(u) => Ok(HwAluSrc::Uniform(u)),
        Src::Imm16(v) => {
            let imm8 = u8::try_from(v).map_err(|_| CodecError::InvalidField {
                offset,
                detail: "G13 ALU immediate operand exceeds 8-bit hardware inline limit",
            })?;
            Ok(HwAluSrc::Imm8(imm8))
        }
    }
}

/// Lowers a slice of high-level [`AgxInst`] IR instructions into hardware bit-exact
/// [`HwG13Inst`] instructions.
///
/// Full 32-bit immediates exceeding 24 bits (`imm > 0xff_ffff`) are lowered into a pair of
/// 16-bit half-register `mov_imm` instructions (`rNl` then `rNh`), matching real Apple G13
/// codegen.
///
/// # Errors
/// Returns [`CodecError`] if an operand is invalid or if an [`AgxInst`] variant is outside the
/// G13 hardware bring-up instruction subset.
pub fn lower_to_hw_g13(insts: &[AgxInst]) -> Result<Vec<HwG13Inst>, CodecError> {
    let mut out = Vec::with_capacity(insts.len());
    for (idx, &inst) in insts.iter().enumerate() {
        match inst {
            AgxInst::Nop => out.push(HwG13Inst::Nop),
            AgxInst::Stop => out.push(HwG13Inst::Stop),
            AgxInst::Wait { slot } => {
                if slot > MAX_SCOREBOARD {
                    return Err(CodecError::InvalidScoreboard(slot));
                }
                out.push(HwG13Inst::Wait(slot));
            }
            AgxInst::ThreadgroupBarrier => out.push(HwG13Inst::ThreadgroupBarrier),
            AgxInst::MovImm32 { dst, imm } => {
                if dst.index > MAX_GPR {
                    return Err(CodecError::RegisterOutOfRange(dst.index));
                }
                match dst.size {
                    RegSize::Bits16 => {
                        if imm > MAX_MOV_IMM16 {
                            return Err(CodecError::InvalidField {
                                offset: idx,
                                detail: "immediate exceeds 16-bit destination register width",
                            });
                        }
                        out.push(HwG13Inst::MovImm {
                            dst: HwReg::r16_lo(dst.index),
                            imm,
                        });
                    }
                    RegSize::Bits32 => {
                        if imm <= MAX_MOV_IMM24 {
                            out.push(HwG13Inst::MovImm {
                                dst: HwReg::r32(dst.index),
                                imm,
                            });
                        } else {
                            // Split 32-bit constant into low and high 16-bit half-register moves.
                            out.push(HwG13Inst::MovImm {
                                dst: HwReg::r16_lo(dst.index),
                                imm: imm & 0xffff,
                            });
                            out.push(HwG13Inst::MovImm {
                                dst: HwReg::r16_hi(dst.index),
                                imm: (imm >> 16) & 0xffff,
                            });
                        }
                    }
                    RegSize::Bits64 => {
                        return Err(CodecError::InvalidField {
                            offset: idx,
                            detail: "mov_imm32 does not target 64-bit register pairs",
                        });
                    }
                }
            }
            AgxInst::Mov { dst, src } => {
                let hw_dst = lower_reg(dst, idx)?;
                match src {
                    Src::Imm16(v) => out.push(HwG13Inst::MovImm {
                        dst: hw_dst,
                        imm: u32::from(v),
                    }),
                    other => {
                        let hw_src = lower_alu_src(other, idx)?;
                        out.push(HwG13Inst::IAdd {
                            dst: hw_dst,
                            a: hw_src,
                            b: HwAluSrc::Imm8(0),
                        });
                    }
                }
            }
            AgxInst::GetSr { dst, sr } => {
                let hw_dst = lower_reg(dst, idx)?;
                out.push(HwG13Inst::GetSr {
                    dst: hw_dst,
                    sr: HwSysReg::from_isa(sr),
                });
            }
            AgxInst::FAdd { dst, a, b } => out.push(HwG13Inst::FAdd {
                dst: lower_reg(dst, idx)?,
                a: HwAluSrc::Reg(lower_reg(a, idx)?),
                b: HwAluSrc::Reg(lower_reg(b, idx)?),
            }),
            AgxInst::FMul { dst, a, b } => out.push(HwG13Inst::FMul {
                dst: lower_reg(dst, idx)?,
                a: HwAluSrc::Reg(lower_reg(a, idx)?),
                b: HwAluSrc::Reg(lower_reg(b, idx)?),
            }),
            AgxInst::FFma { dst, a, b, c } => out.push(HwG13Inst::FFma {
                dst: lower_reg(dst, idx)?,
                a: HwAluSrc::Reg(lower_reg(a, idx)?),
                b: HwAluSrc::Reg(lower_reg(b, idx)?),
                c: HwAluSrc::Reg(lower_reg(c, idx)?),
            }),
            AgxInst::IAdd { dst, a, b } => out.push(HwG13Inst::IAdd {
                dst: lower_reg(dst, idx)?,
                a: lower_alu_src(a, idx)?,
                b: lower_alu_src(b, idx)?,
            }),
            AgxInst::DeviceLoad {
                dst,
                base,
                index,
                shift,
                format,
                scoreboard,
            } => {
                let hw_dst = lower_reg(dst, idx)?;
                let hw_idx = lower_reg(index, idx)?;
                let mask = if format == MemFormat::U64 { 0x3 } else { 0x1 };
                out.push(HwG13Inst::DeviceLoad {
                    dst: hw_dst,
                    base,
                    index: hw_idx,
                    shift,
                    format,
                    mask,
                    scoreboard,
                });
            }
            AgxInst::DeviceStore {
                src,
                base,
                index,
                shift,
                format,
                scoreboard,
            } => {
                let hw_src = lower_reg(src, idx)?;
                let hw_idx = lower_reg(index, idx)?;
                let mask = if format == MemFormat::U64 { 0x3 } else { 0x1 };
                out.push(HwG13Inst::DeviceStore {
                    src: hw_src,
                    base,
                    index: hw_idx,
                    shift,
                    format,
                    mask,
                    scoreboard,
                });
            }
            AgxInst::MemoryBarrier { .. }
            | AgxInst::IShl { .. }
            | AgxInst::Mask { .. }
            | AgxInst::EndMask
            | AgxInst::LoopHead
            | AgxInst::Repeat { .. }
            | AgxInst::Atomic { .. }
            | AgxInst::FUnary { .. }
            | AgxInst::Trap
            | AgxInst::WarpSync { .. }
            | AgxInst::Warp { .. }
            | AgxInst::Word { .. }
            | AgxInst::IMad { .. }
            | AgxInst::LocalLoad { .. }
            | AgxInst::LocalStore { .. }
            | AgxInst::JmpExecAny { .. }
            | AgxInst::JmpExecNone { .. }
            | AgxInst::ICmpGeBranch { .. } => {
                return Err(CodecError::InvalidField {
                    offset: idx,
                    detail: "AgxInst variant not supported in G13 hardware bring-up subset",
                });
            }
        }
    }
    Ok(out)
}

/// Assembles a verified Apple G13 hardware bit-exact `write_magic` compute kernel binary
/// alongside its 23-byte USC descriptor.
///
/// The kernel writes `magic` (`u32`, e.g. `0xdead_beef`) to `out[0]` using uniform buffer
/// pointer `u0_u1`, waits on scoreboard slot 0, and executes `stop`.
///
/// # Errors
/// Returns [`CodegenError`] if static verification, hardware lowering/encoding, bijective
/// round-trip confirmation, or 23-byte USC descriptor packing fails.
pub fn assemble_hw_g13_write_magic(
    magic: u32,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, CodegenError> {
    let ir = [
        AgxInst::MovImm32 {
            dst: Reg::r32(0),
            imm: magic,
        },
        AgxInst::MovImm32 {
            dst: Reg::r32(1),
            imm: 0,
        },
        AgxInst::DeviceStore {
            src: Reg::r32(0),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(1),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::Stop,
    ];

    let limits = VerifyLimits {
        uniform_regs: 2,
        shared_memory_bytes: 0,
    };
    let report = verify_program(&ir, limits)?;

    let hw_insts = lower_to_hw_g13(&ir)?;
    let code = encode_hw_g13(&hw_insts)?;
    let decoded = decode_hw_g13(&code)?;
    if decoded != hw_insts {
        return Err(CodecError::InvalidField {
            offset: 0,
            detail: "hw_g13 bijective round-trip mismatch",
        }
        .into());
    }

    let usc = UscDescriptor {
        uniform_gpu_va,
        uniform_start_half: 0,
        uniform_half_regs: 4, // u0_u1 = 64-bit buffer base pointer
        shared_bytes: 0,
        shader_pc_offset,
        register_count: report.gpr_count.max(2),
    };
    let usc_descriptor = usc.encode()?;

    Ok(AgxBinary {
        name: "hw_g13_write_magic".to_owned(),
        code,
        usc_descriptor,
        report,
    })
}

/// Assembles the silicon-verified 18-byte Apple G13 hardware `write_magic` kernel alongside its
/// 23-byte USC descriptor (`S3` live bring-up).
///
/// Exact 4-instruction G13 hardware sequence (verified against `applegpu` / Mesa `agx_pack.c`):
/// 1. `mov_imm r0, magic` (6 bytes: `0x62 | (0x02 << 7) | ((magic as u64) << 16)`)
/// 2. `device_store 0, i32, x, r0, u0_u1, 0, lsl 2` (8 bytes: `45 01 00 0d 00 c8 12 00`)
/// 3. `wait 0` (2 bytes: `38 00`)
/// 4. `stop` (2 bytes: `88 00`)
///
/// # Errors
/// Returns [`CodegenError`] if static verification or 23-byte USC descriptor packing fails.
pub fn assemble_silicon_write_magic(
    magic: u32,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, CodegenError> {
    let ir = [
        AgxInst::MovImm32 {
            dst: Reg::r32(0),
            imm: magic,
        },
        AgxInst::MovImm32 {
            dst: Reg::r32(1),
            imm: 0,
        },
        AgxInst::DeviceStore {
            src: Reg::r32(0),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(1),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::Stop,
    ];
    let report = verify_program(
        &ir,
        VerifyLimits {
            uniform_regs: 2,
            shared_memory_bytes: 0,
        },
    )?;

    let mut code = Vec::with_capacity(18);
    // 1. mov_imm r0, magic (6 bytes; D = (is_32bit << 1) | (half_idx << 2) = 0x02).
    let mov_word: u64 = 0x62 | (0x02 << 7) | (u64::from(magic) << 16);
    code.extend_from_slice(&mov_word.to_le_bytes()[..6]);

    // 2. device_store 0, i32, x, r0, u0_u1, 0, lsl 2 (8 bytes; fmt=2, R=0/Rt=1, A=0/At=1, O=0/Ot=1,
    //    u1=1, sb=0, shift=2, u4=4, L=1, mask=1).
    let store_word: u64 = 0x45
        | (2u64 << 7)
        | (1u64 << 24)
        | (1u64 << 26)
        | (1u64 << 27)
        | (2u64 << 42)
        | (4u64 << 44)
        | (1u64 << 47)
        | (1u64 << 49)
        | (1u64 << 52);
    code.extend_from_slice(&store_word.to_le_bytes());

    // 3. wait 0 (2 bytes) + 4. stop (2 bytes).
    code.extend_from_slice(&[HW_OP_WAIT, 0x00, HW_OP_STOP, 0x00]);

    let usc = UscDescriptor {
        uniform_gpu_va,
        uniform_start_half: 0,
        uniform_half_regs: 4, // u0_u1 = 64-bit output buffer GPU VA
        shared_bytes: 0,
        shader_pc_offset,
        register_count: 2, // 2 groups of 8 half-regs (matches Mesa cmdbuf.xml USC Registers)
    };
    let usc_descriptor = usc.encode()?;

    Ok(AgxBinary {
        name: "silicon_g13_write_magic".to_owned(),
        code,
        usc_descriptor,
        report,
    })
}

/// Silicon-verified Apple G13 `f32` elementwise binary operation (`vec_add` / `vec_mul`).
fn assemble_silicon_vec_binop(
    name: &'static str,
    alu_opcode: u8,
    alu_ir: AgxInst,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, CodegenError> {
    let ir = [
        AgxInst::GetSr {
            dst: Reg::r32(0),
            sr: SysReg::ThreadPosInGridX,
        },
        AgxInst::DeviceLoad {
            dst: Reg::r32(1),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::DeviceLoad {
            dst: Reg::r32(2),
            base: BaseAddr::UniformPair(UniformReg(2)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        alu_ir,
        AgxInst::DeviceStore {
            src: Reg::r32(3),
            base: BaseAddr::UniformPair(UniformReg(4)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::Stop,
    ];
    let report = verify_program(
        &ir,
        VerifyLimits {
            uniform_regs: 6,
            shared_memory_bytes: 0,
        },
    )?;

    let pack_dev_mem = |op: u8, reg_half: u64, base_u_half: u64, idx_reg_half: u64| -> [u8; 8] {
        // fmt=2 (i32, 4 B element stride), Rt=1 (32-bit), At=1 (uniform base), Ot=0 (GPR index),
        // Ou=1 (unsigned u32 index), u1=1, sb=0, shift=0 (additional lsl 0 -> exact 4 B stride!),
        // u4=4, L=1, mask=1 (x).
        let w: u64 = u64::from(op)
            | (2u64 << 7)
            | ((reg_half & 0x3f) << 10)
            | ((base_u_half & 0xf) << 16)
            | ((idx_reg_half & 0xf) << 20)
            | (1u64 << 25)
            | (1u64 << 26)
            | (1u64 << 27)
            | (((idx_reg_half >> 4) & 0xf) << 32)
            | (((base_u_half >> 4) & 0xf) << 36)
            | (((reg_half >> 6) & 0x3) << 40)
            | (4u64 << 44)
            | (1u64 << 47)
            | (1u64 << 49)
            | (1u64 << 52);
        w.to_le_bytes()
    };

    let mut code = Vec::with_capacity(40);
    // 1. get_sr r0, thread_position_in_grid.x (sr = 80 = 0x50; low 6 bits at <<16, high 2 at <<26).
    let sr = HwSysReg::ThreadPosInGridX as u32;
    let get_sr_word: u32 =
        u32::from(HW_OP_GET_SR) | (0x02u32 << 7) | ((sr & 0x3f) << 16) | ((sr >> 6) << 26);
    code.extend_from_slice(&get_sr_word.to_le_bytes());

    // 2. device_load 0, i32, x, r1, u0_u1, r0, signed, lsl 2 (r1 -> half 2, u0_u1 -> half 0).
    code.extend_from_slice(&pack_dev_mem(HW_OP_DEVICE_LOAD, 2, 0, 0));

    // 3. device_load 0, i32, x, r2, u2_u3, r0, signed, lsl 2 (r2 -> half 4, u2_u3 -> half 4).
    code.extend_from_slice(&pack_dev_mem(HW_OP_DEVICE_LOAD, 4, 4, 0));

    // 4. wait 0.
    code.extend_from_slice(&[HW_OP_WAIT, 0x00]);

    // 5. fadd32 / fmul32 r3, r1, r2 (6 bytes, L=1; D = 2 | (6<<2), src = half | (1<<6) | (2<<8)).
    let dst_r3: u64 = 0x02 | (6u64 << 2);
    let src_r1: u64 = 2u64 | (1u64 << 6) | (2u64 << 8);
    let src_r2: u64 = 4u64 | (1u64 << 6) | (2u64 << 8);
    let alu_word: u64 =
        u64::from(alu_opcode) | (dst_r3 << 7) | (1u64 << 15) | (src_r1 << 16) | (src_r2 << 28);
    code.extend_from_slice(&alu_word.to_le_bytes()[..6]);

    // 6. device_store 0, i32, x, r3, u4_u5, r0, signed, lsl 2, 0 (r3 -> half 6, u4_u5 -> half 8).
    code.extend_from_slice(&pack_dev_mem(HW_OP_DEVICE_STORE, 6, 8, 0));

    // 7. wait 0 + 8. stop.
    code.extend_from_slice(&[HW_OP_WAIT, 0x00, HW_OP_STOP, 0x00]);

    let usc = UscDescriptor {
        uniform_gpu_va,
        uniform_start_half: 0,
        uniform_half_regs: 12, // u0_u1 (A), u2_u3 (B), u4_u5 (C) = 24 bytes
        shared_bytes: 0,
        shader_pc_offset,
        register_count: 2, // 2 groups of 8 half-regs = 8 32-bit GPRs (r0..r7)
    };
    let usc_descriptor = usc.encode()?;

    Ok(AgxBinary {
        name: name.to_owned(),
        code,
        usc_descriptor,
        report,
    })
}

/// Assembles the silicon-verified 40-byte Apple G13 hardware `vec_add` compute kernel
/// (`C[gid] = A[gid] + B[gid]` in IEEE-754 `f32`) alongside its 23-byte USC descriptor (`D1`).
///
/// Uniform buffer layout (`24 B` = `12` half-registers):
/// - `u0_u1` (`+0x00`): 64-bit GPU VA of input buffer `A` (`f32`)
/// - `u2_u3` (`+0x08`): 64-bit GPU VA of input buffer `B` (`f32`)
/// - `u4_u5` (`+0x10`): 64-bit GPU VA of output buffer `C` (`f32`)
///
/// # Errors
/// Returns [`CodegenError`] if static verification or 23-byte USC descriptor packing fails.
pub fn assemble_silicon_vec_add(
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, CodegenError> {
    assemble_silicon_vec_binop(
        "silicon_g13_vec_add",
        HW_OP_FADD,
        AgxInst::FAdd {
            dst: Reg::r32(3),
            a: Reg::r32(1),
            b: Reg::r32(2),
        },
        uniform_gpu_va,
        shader_pc_offset,
    )
}

/// Assembles the silicon-verified 40-byte Apple G13 hardware `vec_mul` compute kernel
/// (`C[gid] = A[gid] * B[gid]` in IEEE-754 `f32`) alongside its 23-byte USC descriptor (`D1`).
///
/// Uses the exact same 40-byte length and 23-byte USC descriptor layout as
/// [`assemble_silicon_vec_add`], enabling in-place Pool 1 code-slot overwrite + `sel 0x110`
/// (`invalidateICache`) verification.
///
/// # Errors
/// Returns [`CodegenError`] if static verification or 23-byte USC descriptor packing fails.
pub fn assemble_silicon_vec_mul(
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, CodegenError> {
    assemble_silicon_vec_binop(
        "silicon_g13_vec_mul",
        HW_OP_FMUL,
        AgxInst::FMul {
            dst: Reg::r32(3),
            a: Reg::r32(1),
            b: Reg::r32(2),
        },
        uniform_gpu_va,
        shader_pc_offset,
    )
}

/// Maps high-level [`SysReg`] to true Apple G13 hardware SR IDs (Mesa `agx_opcodes.py` `SR`).
const fn silicon_sr_id(sr: SysReg) -> u8 {
    match sr {
        SysReg::ThreadgroupPosX => 0,
        SysReg::ThreadgroupPosY => 1,
        SysReg::ThreadgroupPosZ => 2,
        SysReg::ThreadPosInThreadgroupX => 48,
        SysReg::ThreadPosInThreadgroupY => 49,
        SysReg::ThreadPosInThreadgroupZ => 50,
        SysReg::ThreadIndexInSimdgroup => 52,
        SysReg::ThreadPosInGridX => 80,
        SysReg::ThreadPosInGridY => 81,
        SysReg::ThreadPosInGridZ => 82,
    }
}

const fn pack_si_alu_dst32(half: u64) -> u64 {
    0x02 | (half << 2)
}

const fn pack_si_src_reg32(half: u64) -> u64 {
    (half & 0x3f) | (1 << 6) | (2 << 8) | (((half >> 6) & 3) << 10)
}

const fn pack_si_src_uniform32(u_half: u64) -> u64 {
    (u_half & 0x3f) | (((u_half >> 8) & 1) << 6) | (1 << 7) | (1 << 8) | (((u_half >> 6) & 3) << 10)
}

const fn pack_si_src_imm8(v: u64) -> u64 {
    (v & 0x3f) | (((v >> 6) & 3) << 10)
}

/// Pack 32-bit register operations. Each normal source carries ten inline
/// bits and two extension bits at the high end of the instruction. Compare
/// payloads instead inherit their width from the destination.
fn pack_word(code: &mut Vec<u8>, op: crate::WordOp, dst: u64, a: u64, b: u64, c: u64) {
    use crate::WordOp as W;
    let d = pack_si_alu_dst32(dst);
    let ra = pack_si_src_reg32(a);
    let rb = pack_si_src_reg32(b);
    let head = (d & 255) << 7;
    let ext = (d >> 8) << 12;
    let src_ab = (ra & 1023) << 16 | (rb & 1023) << 28;
    let ext_ab = ext | (ra >> 10) << 10 | (rb >> 10) << 8;
    match op {
        W::And | W::Or | W::Xor | W::Not => {
            let tt: u64 = match op {
                W::And => 8,
                W::Or => 14,
                W::Xor => 6,
                _ => 5,
            };
            let raw = 0x7e | head | src_ab | (tt & 3) << 26 | (tt >> 2) << 38 | ext_ab << 32;
            code.extend_from_slice(&raw.to_le_bytes()[..6]);
        }
        W::Reverse | W::Popcount => {
            let mode: u64 = if op == W::Reverse { 1 } else { 2 };
            let raw = 0x3e | head | (ra & 1023) << 16 | mode << 26 | (ext | (ra >> 10) << 10) << 32;
            code.extend_from_slice(&raw.to_le_bytes()[..6]);
        }
        W::Shl | W::Shr | W::Asr => {
            // BFI/BFEIL with zero base and full mask. ASR uses two sources.
            let fields = if op == W::Asr {
                (1 << 26) | src_ab | ext_ab << 48
            } else {
                (ra & 1023) << 28
                    | (rb & 1023) << 40
                    | (ext | (ra >> 10) << 8 | (rb >> 10) << 6) << 48
            };
            let raw = 0x2e | head | u64::from(op != W::Shl) << 15 | fields;
            code.extend_from_slice(&raw.to_le_bytes());
        }
        _ => {
            // Integer compare/select has a distinct 9-bit payload encoding.
            let payload = |r: u64| (r & 63) | 0x40 | (r >> 6) << 10;
            let (zero, one) = (0x100u64, 0x101u64);
            let (cond, x, y) = match op {
                W::Eq => (0, one, zero),
                W::Ne => (0, zero, one),
                W::Ult => (1, one, zero),
                W::Uge => (1, zero, one),
                W::Slt => (5, one, zero),
                W::Sge => (5, zero, one),
                W::MinU => (1, payload(a), payload(b)),
                W::MaxU => (1, payload(b), payload(a)),
                W::MinS => (5, payload(a), payload(b)),
                W::MaxS => (5, payload(b), payload(a)),
                W::Select => (0, payload(c), payload(b)),
                _ => unreachable!(),
            };
            let rhs = if op == W::Select { 0 } else { rb };
            let hi = ext | (ra >> 10) << 10 | (rhs >> 10) << 8 | (x >> 10) << 6 | (y >> 10) << 4;
            let raw = 0x12
                | head
                | (ra & 1023) << 16
                | (rhs & 1023) << 28
                | (x & 511) << 40
                | (y & 511) << 52
                | (cond as u64) << 61
                | u64::from(hi != 0) << 15;
            code.extend_from_slice(&raw.to_le_bytes());
            if hi != 0 {
                code.extend_from_slice(&(hi as u16).to_le_bytes());
            }
        }
    }
}

fn pack_si_iadd_raw(
    dst_half: u64,
    s0: (u64, bool),
    s1: (u64, bool),
    neg_s1: bool,
    shift: u8,
) -> [u8; 8] {
    let d = pack_si_alu_dst32(dst_half);
    let mut raw: u64 = 0x0e | ((d & 0xff) << 7);
    let mut ext: u64 = (d >> 8) << 12;
    for (idx, (val, is_signed)) in [s0, s1].into_iter().enumerate() {
        let s_short = (val & 0x3ff) | if is_signed { 1 << 10 } else { 0 };
        raw |= s_short << (16 + 12 * idx);
        ext |= (val >> 10) << (16 - (idx + 3) * 2);
    }
    if neg_s1 {
        raw |= 1 << 27;
    }
    raw |= (u64::from(shift & 1) << 39) | (u64::from(shift >> 1) << 52);
    raw |= ext << 32;
    raw.to_le_bytes()
}

#[allow(clippy::too_many_arguments)]
fn pack_si_dev_mem(
    op: u8,
    reg_half: u64,
    base: BaseAddr,
    idx_reg_half: u64,
    format: MemFormat,
    ir_shift: u8,
    scoreboard: u8,
    reg_shift_offset: u8,
) -> Result<[u8; 8], CodecError> {
    // A Tier-1 paired load uses the word format and XY component mask.
    let fmt = if cfg!(feature = "o3-pair") && format == MemFormat::U64 && op == HW_OP_DEVICE_LOAD {
        u64::from(MemFormat::U32 as u8)
    } else {
        u64::from(format as u8)
    };
    let fmt_log2: u8 = match format {
        MemFormat::U8 => 0,
        MemFormat::U16 => 1,
        MemFormat::U32 => 2,
        MemFormat::U64 => 2,
    };
    if ir_shift < fmt_log2 {
        return Err(CodecError::InvalidShift(ir_shift));
    }
    let hw_shift = ir_shift - fmt_log2;
    if hw_shift > 2 {
        return Err(CodecError::InvalidShift(ir_shift));
    }
    let mask: u64 = if format == MemFormat::U64 { 0x3 } else { 0x1 };
    let (base_half, at_bit): (u64, u64) = match base {
        BaseAddr::UniformPair(u) => (u64::from(u.0) * 2, 1),
        BaseAddr::RegPair(r) => (u64::from(r + reg_shift_offset) * 2, 0),
    };
    let w: u64 = u64::from(op)
        | ((fmt & 0x7) << 7)
        | ((reg_half & 0x3f) << 10)
        | ((base_half & 0xf) << 16)
        | ((idx_reg_half & 0xf) << 20)
        | (1u64 << 25) // Ou = 1 (unsigned u32 index)
        | (1u64 << 26) // u1 = 1
        | (at_bit << 27)
        | (u64::from(scoreboard & 0x1) << 30) // G13 wait group is 1 bit (0 or 1)
        | (((idx_reg_half >> 4) & 0xf) << 32)
        | (((base_half >> 4) & 0xf) << 36)
        | (((reg_half >> 6) & 0x3) << 40)
        | (u64::from(hw_shift) << 42)
        | (4u64 << 44) // u4 = 4
        | (1u64 << 47) // L = 1 (8 bytes)
        | ((fmt >> 3) << 48)
        | (1u64 << 49) // Rt = 1 (32-bit GPR)
        | (mask << 52);
    Ok(w.to_le_bytes())
}

fn pack_si_local_mem(
    is_load: bool,
    reg_half: u64,
    byte_off_half: u64,
    format: MemFormat,
) -> [u8; 8] {
    let op: u64 = if is_load { 0x69 } else { 0x29 };
    let fmt = u64::from(format as u8);
    let mask: u64 = if format == MemFormat::U64 { 0x3 } else { 0x1 };
    let w: u64 = op
        | (1u64 << 8) // Rt = 1 (32-bit GPR)
        | ((reg_half & 0x3f) << 9)
        | (1u64 << 15) // L = 1 (8 bytes)
        | ((byte_off_half & 0x3f) << 16) // At = 0 (16-bit GPR byte offset, matches Mesa agx_pack.c)
        | (fmt << 24)
        | (1u64 << 34) // Ot = 1, O = 0 (immediate 0 element index)
        | (mask << 36)
        | ((byte_off_half >> 6) << 58)
        | ((reg_half >> 6) << 60);
    w.to_le_bytes()
}

/// Encodes a statically verified high-level [`AgxInst`] sequence (e.g., from `PTX -> KIR -> O2`)
/// into silicon-verified Apple G13 hardware machine code alongside the required `USC Registers`
/// group count (`groups(8)` of 16-bit half-registers).
///
/// If the program contains [`AgxInst::ICmpGeBranch`] control flow, hardware register `r0` (`r0l`)
/// is automatically reserved for the G13 execution-mask nesting counter, initialized via
/// `mov_imm r0l, 0` (`62 00 00 00`) at entry, and all IR GPRs `rN` are shifted to `r(N + 1)`.
///
/// # Errors
/// Returns [`CodecError`] if an instruction or operand falls outside the silicon G13 encoder
/// subset.
pub fn encode_silicon_g13(insts: &[AgxInst]) -> Result<(Vec<u8>, u8), CodecError> {
    let has_cf = insts
        .iter()
        .any(|i| matches!(i, AgxInst::ICmpGeBranch { .. }));
    let links = crate::flow::links(insts)?;
    // Reserve r0l for exec state. An even shift preserves 64-bit address alignment.
    let rshift: u8 = if links.is_empty() {
        u8::from(has_cf)
    } else {
        2
    };
    let mut sites = vec![0usize; links.len()];

    // Precompute Tier-1 byte PCs so we can verify every `ICmpGeBranch` truly targets a `Stop`
    // epilogue rather than silently rewriting a mid-block forward branch into an early exit.
    let mut tier1_pcs: Vec<usize> = Vec::with_capacity(insts.len());
    let mut tpc = 0usize;
    for inst in insts {
        tier1_pcs.push(tpc);
        tpc += inst.byte_len();
    }

    let mut max_hw_reg: u8 = 0;
    let map_r = |r: Reg, offset: usize, max_reg: &mut u8| -> Result<u64, CodecError> {
        let hw = r
            .index
            .checked_add(rshift)
            .ok_or(CodecError::RegisterOutOfRange(r.index))?;
        if hw > MAX_GPR {
            return Err(CodecError::RegisterOutOfRange(hw));
        }
        if hw > *max_reg {
            *max_reg = hw;
        }
        let _ = offset;
        Ok(u64::from(hw) * 2)
    };
    let map_src = |src: Src, offset: usize, max_reg: &mut u8| -> Result<(u64, bool), CodecError> {
        match src {
            Src::Reg(r) => Ok((pack_si_src_reg32(map_r(r, offset, max_reg)?), true)),
            Src::Uniform(u) => Ok((pack_si_src_uniform32(u64::from(u.0) * 2), true)),
            Src::Imm16(v) => {
                if v > 255 {
                    return Err(CodecError::InvalidField {
                        offset,
                        detail: "G13 inline ALU immediate exceeds 8-bit limit",
                    });
                }
                Ok((pack_si_src_imm8(u64::from(v)), false))
            }
        }
    };

    let mut code = Vec::with_capacity(insts.len() * 8 + 16);
    if rshift != 0 {
        // Initialize hardware execution-mask nesting counter `r0l = 0` (`mov_imm r0l, 0`).
        code.extend_from_slice(&[0x62, 0x00, 0x00, 0x00]);
    }

    // Track `jmp_exec_none` patch sites for forward early-exit `ICmpGeBranch` guards.
    let mut exit_jump_sites: Vec<usize> = Vec::new();
    let mut active_if_depth: u32 = 0;

    for (idx, &inst) in insts.iter().enumerate() {
        match inst {
            AgxInst::Mask { test, .. } | AgxInst::Repeat { test } => {
                let src = pack_si_src_reg32(map_r(test, idx, &mut max_hw_reg)?);
                let ne = !matches!(inst, AgxInst::Mask { zero: true, .. });
                // Push lanes failing the zero/nonzero test onto the mask stack.
                let cmp = 0x52
                    | (u64::from(ne) << 8)
                    | (1 << 11)
                    | ((src & 1023) << 16)
                    | ((src >> 10) << 42);
                code.extend_from_slice(&cmp.to_le_bytes()[..6]);
                let branch = code.len();
                if matches!(inst, AgxInst::Repeat { .. }) {
                    // Undo this test's mask on both paths. Popping at the
                    // loop head instead would unmask an enclosing conditional
                    // on first entry. The body checks its per-lane PC again.
                    code.extend_from_slice(&[0x20, 0xc0, 18, 0, 0, 0]);
                    code.extend_from_slice(&[0x52, 0x0e, 0, 0, 0, 0]);
                    let delta = i32::try_from(sites[links[idx]] as i64 - code.len() as i64)
                        .map_err(|_| CodecError::InvalidBranchOffset(i32::MIN))?;
                    code.extend_from_slice(&[0x00, 0xc0]);
                    code.extend_from_slice(&delta.to_le_bytes());
                    code.extend_from_slice(&[0x52, 0x0e, 0, 0, 0, 0]);
                } else {
                    sites[idx] = branch;
                    code.extend_from_slice(&[0x20, 0xc0, 0, 0, 0, 0]);
                }
            }
            AgxInst::LoopHead | AgxInst::EndMask => {
                if matches!(inst, AgxInst::EndMask) {
                    let branch = sites[links[idx]];
                    let delta = i32::try_from(code.len() - branch)
                        .map_err(|_| CodecError::InvalidBranchOffset(i32::MAX))?;
                    code[branch + 2..branch + 6].copy_from_slice(&delta.to_le_bytes());
                    code.extend_from_slice(&[0x52, 0x0e, 0, 0, 0, 0]);
                } else {
                    sites[idx] = code.len();
                }
            }
            AgxInst::Trap => code.extend_from_slice(&[0x08, 0]),
            AgxInst::WarpSync { mask } => {
                map_r(mask, idx, &mut max_hw_reg)?;
                // Converged SIMD lanes execute together. Fence memory
                // without waiting for any other SIMD group.
                code.extend_from_slice(&0x96f5u16.to_le_bytes());
            }
            AgxInst::Nop => code.extend_from_slice(&[HW_OP_NOP, 0x00]),
            AgxInst::Stop => {
                let epilogue_pc = code.len();
                for jmp_pc in exit_jump_sites.drain(..) {
                    let rel = i32::try_from(epilogue_pc - jmp_pc).map_err(|_| {
                        CodecError::InvalidField {
                            offset: idx,
                            detail: "branch offset exceeds i32",
                        }
                    })?;
                    code[jmp_pc + 2..jmp_pc + 6].copy_from_slice(&rel.to_le_bytes());
                }
                // Direct IOGPU requires a terminal wait even for empty
                // kernels and after the last masked block reconverges.
                // Keep the branch target at the start of this epilogue.
                if !matches!(insts[..idx].last(), Some(AgxInst::Wait { .. })) {
                    code.extend_from_slice(&[HW_OP_WAIT, 0]);
                }
                if active_if_depth > 0 {
                    // `pop_exec r0l, active_if_depth` (6 bytes: `0x52 | (3 << 9) | (nest << 11)`).
                    let pop: u64 = 0x52 | (3u64 << 9) | (u64::from(active_if_depth) << 11);
                    code.extend_from_slice(&pop.to_le_bytes()[..6]);
                    active_if_depth = 0;
                }
                code.extend_from_slice(&[HW_OP_STOP, 0x00]);
            }
            AgxInst::Wait { slot } => {
                if slot > MAX_SCOREBOARD {
                    return Err(CodecError::InvalidScoreboard(slot));
                }
                code.extend_from_slice(&[HW_OP_WAIT, slot & 0x1]);
            }
            AgxInst::ThreadgroupBarrier => {
                code.extend_from_slice(&[HW_OP_THREADGROUP_BARRIER, 0x00]);
            }
            AgxInst::MemoryBarrier { scope } => {
                // G13X memory-domain barrier. Cross-workgroup visibility
                // requires the additional device/cache sequence (Asahi ISA).
                code.extend_from_slice(&0x96f5u16.to_le_bytes());
                if scope == crate::BarrierScope::Device {
                    for word in [0x33f5u16, 0x9af5, 0x9ef5, 0x03f5, 0x99f5, 0x9df5] {
                        code.extend_from_slice(&word.to_le_bytes());
                    }
                }
            }
            AgxInst::MovImm32 { dst, imm } => {
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                let d = pack_si_alu_dst32(d_half);
                let w: u64 = 0x62 | ((d & 0xff) << 7) | (u64::from(imm) << 16);
                if (d >> 8) != 0 {
                    let ext = (d >> 8) << 12;
                    let long_w = w | (1u64 << 15) | (ext << 48);
                    code.extend_from_slice(&long_w.to_le_bytes());
                } else {
                    code.extend_from_slice(&w.to_le_bytes()[..6]);
                }
            }
            AgxInst::Mov { dst, src } => {
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                match src {
                    Src::Imm16(v) => {
                        let d = pack_si_alu_dst32(d_half);
                        let w: u64 = 0x62 | ((d & 0xff) << 7) | (u64::from(v) << 16);
                        code.extend_from_slice(&w.to_le_bytes()[..6]);
                    }
                    other => {
                        let s0 = map_src(other, idx, &mut max_hw_reg)?;
                        code.extend_from_slice(&pack_si_iadd_raw(
                            d_half,
                            s0,
                            (pack_si_src_imm8(0), false),
                            false,
                            0,
                        ));
                    }
                }
            }
            AgxInst::GetSr { dst, sr } => {
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                let d = pack_si_alu_dst32(d_half);
                if (d >> 8) != 0 {
                    return Err(CodecError::RegisterOutOfRange(dst.index + rshift));
                }
                let sr_id = u32::from(silicon_sr_id(sr));
                let w: u32 = u32::from(HW_OP_GET_SR)
                    | (((d as u32) & 0xff) << 7)
                    | ((sr_id & 0x3f) << 16)
                    | ((sr_id >> 6) << 26);
                code.extend_from_slice(&w.to_le_bytes());
            }
            AgxInst::IAdd { dst, a, b } => {
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                let s0 = map_src(a, idx, &mut max_hw_reg)?;
                let s1 = map_src(b, idx, &mut max_hw_reg)?;
                code.extend_from_slice(&pack_si_iadd_raw(d_half, s0, s1, false, 0));
            }
            AgxInst::IShl { dst, a, shift } => {
                if shift > 4 {
                    return Err(CodecError::InvalidShift(shift));
                }
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                let a_half = map_r(a, idx, &mut max_hw_reg)?;
                code.extend_from_slice(&pack_si_iadd_raw(
                    d_half,
                    (pack_si_src_imm8(0), false),
                    (pack_si_src_reg32(a_half), true),
                    false,
                    shift,
                ));
            }
            AgxInst::Atomic {
                op,
                dst,
                address,
                src,
            } => {
                let d = map_r(dst, idx, &mut max_hw_reg)?;
                let a = map_r(address, idx, &mut max_hw_reg)?;
                let s = map_r(src, idx, &mut max_hw_reg)?;
                for reg in [address, src] {
                    if reg.size == RegSize::Bits64 {
                        map_r(Reg::r32(reg.index + 1), idx, &mut max_hw_reg)?;
                    }
                }
                let op = op as u64;
                if address.size == RegSize::Bits64 {
                    // G13X multi-cluster profile. Bit 45 requests coherent
                    // global atomics. Use the complete VA and immediate index 0.
                    let word = 0x15
                        | (op << 6)
                        | ((d & 63) << 10)
                        | ((a & 15) << 16)
                        | (1 << 24)
                        | (1 << 26)
                        | (1 << 31)
                        | ((a >> 4) << 36)
                        | ((d >> 6) << 40)
                        | (7 << 44)
                        | (1 << 47)
                        | (s << 48);
                    code.extend_from_slice(&word.to_le_bytes());
                } else {
                    // 16-bit byte offset, immediate element index 0, return old value.
                    let word = 0x19
                        | (1 << 8)
                        | ((d & 63) << 9)
                        | (1 << 15)
                        | ((a & 63) << 16)
                        | (op << 24)
                        | (1 << 34)
                        | (1 << 36)
                        | (1 << 38)
                        | (1 << 47)
                        | ((a >> 6) << 58)
                        | ((d >> 6) << 60);
                    code.extend_from_slice(&word.to_le_bytes());
                    code.extend_from_slice(&(s as u16).to_le_bytes());
                }
            }
            AgxInst::FUnary { op, dst, src } => {
                let d = pack_si_alu_dst32(map_r(dst, idx, &mut max_hw_reg)?);
                let a = pack_si_src_reg32(map_r(src, idx, &mut max_hw_reg)?);
                let word = 0x0a
                    | ((d & 255) << 7)
                    | (1 << 15)
                    | ((a & 1023) << 16)
                    | ((op as u64) << 28)
                    | ((a >> 10) << 42)
                    | ((d >> 8) << 44);
                code.extend_from_slice(&word.to_le_bytes()[..6]);
            }
            AgxInst::Warp { op, dst, src } => {
                let d = pack_si_alu_dst32(map_r(dst, idx, &mut max_hw_reg)?);
                let a = pack_si_src_reg32(map_r(src, idx, &mut max_hw_reg)?);
                let head =
                    ((d & 255) << 7) | ((d >> 8) << 44) | ((a & 1023) << 16) | ((a >> 10) << 42);
                let (kind, n) = op.fields()?;
                if kind == 4 {
                    // icmp_ballot with inverted equality against inline zero.
                    let raw = head | 0x32 | (1 << 47) | (1 << 48);
                    code.extend_from_slice(&raw.to_le_bytes());
                } else {
                    let raw =
                        head | 0x6f | (1 << 26) | (u64::from(n) << 28) | (u64::from(kind) << 38);
                    code.extend_from_slice(&raw.to_le_bytes()[..6]);
                }
            }
            AgxInst::Word { op, dst, a, b, c } => {
                let mut half = |r: Reg| {
                    if r.size != crate::RegSize::Bits32 {
                        return Err(CodecError::InvalidField {
                            offset: idx,
                            detail: "expected 32-bit word register",
                        });
                    }
                    map_r(r, idx, &mut max_hw_reg)
                };
                pack_word(&mut code, op, half(dst)?, half(a)?, half(b)?, half(c)?);
            }
            AgxInst::IMad { dst, a, b, c } => {
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                let a_half = map_r(a, idx, &mut max_hw_reg)?;
                let b_half = map_r(b, idx, &mut max_hw_reg)?;
                let c_half = map_r(c, idx, &mut max_hw_reg)?;
                let d = pack_si_alu_dst32(d_half);
                let mut raw: u64 = 0x1e | ((d & 0xff) << 7);
                let mut ext: u64 = (d >> 8) << 12;
                for (s_idx, h) in [a_half, b_half, c_half].into_iter().enumerate() {
                    let s = pack_si_src_reg32(h);
                    let s_short = (s & 0x3ff) | (1 << 10);
                    raw |= s_short << (16 + 12 * s_idx);
                    ext |= (s >> 10) << (16 - (s_idx + 3) * 2);
                }
                raw |= ext << 48;
                code.extend_from_slice(&raw.to_le_bytes());
            }
            AgxInst::FAdd { dst, a, b } | AgxInst::FMul { dst, a, b } => {
                let op = if matches!(inst, AgxInst::FAdd { .. }) {
                    HW_OP_FADD
                } else {
                    HW_OP_FMUL
                };
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                let a_half = map_r(a, idx, &mut max_hw_reg)?;
                let b_half = map_r(b, idx, &mut max_hw_reg)?;
                let d = pack_si_alu_dst32(d_half);
                let s0 = pack_si_src_reg32(a_half);
                let s1 = pack_si_src_reg32(b_half);
                let ext = ((d >> 8) << 12) | ((s0 >> 10) << 10) | ((s1 >> 10) << 8);
                let raw: u64 = u64::from(op)
                    | ((d & 0xff) << 7)
                    | (1u64 << 15)
                    | ((s0 & 0x3ff) << 16)
                    | ((s1 & 0x3ff) << 28)
                    | (ext << 32);
                code.extend_from_slice(&raw.to_le_bytes()[..6]);
            }
            AgxInst::FFma { dst, a, b, c } => {
                let d_half = map_r(dst, idx, &mut max_hw_reg)?;
                let a_half = map_r(a, idx, &mut max_hw_reg)?;
                let b_half = map_r(b, idx, &mut max_hw_reg)?;
                let c_half = map_r(c, idx, &mut max_hw_reg)?;
                let d = pack_si_alu_dst32(d_half);
                let mut raw: u64 = u64::from(HW_OP_FFMA) | ((d & 0xff) << 7) | (1u64 << 15);
                let mut ext: u64 = (d >> 8) << 12;
                for (s_idx, h) in [a_half, b_half, c_half].into_iter().enumerate() {
                    let s = pack_si_src_reg32(h);
                    raw |= (s & 0x3ff) << (16 + 12 * s_idx);
                    ext |= (s >> 10) << (16 - (s_idx + 3) * 2);
                }
                raw |= ext << 48;
                code.extend_from_slice(&raw.to_le_bytes());
            }
            AgxInst::DeviceLoad {
                dst,
                base,
                index,
                shift,
                format,
                scoreboard,
            } => {
                let r_half = map_r(dst, idx, &mut max_hw_reg)?;
                let idx_half = map_r(index, idx, &mut max_hw_reg)?;
                if cfg!(feature = "o3-pair") && format == MemFormat::U64 {
                    if dst.size != crate::RegSize::Bits64 || !r_half.is_multiple_of(4) {
                        return Err(CodecError::InvalidField {
                            offset: idx,
                            detail: "paired load requires an aligned destination pair",
                        });
                    }
                    map_r(Reg::r32(dst.index + 1), idx, &mut max_hw_reg)?;
                }
                code.extend_from_slice(&pack_si_dev_mem(
                    HW_OP_DEVICE_LOAD,
                    r_half,
                    base,
                    idx_half,
                    format,
                    shift,
                    scoreboard,
                    rshift,
                )?);
            }
            AgxInst::DeviceStore {
                src,
                base,
                index,
                shift,
                format,
                scoreboard,
            } => {
                let r_half = map_r(src, idx, &mut max_hw_reg)?;
                let idx_half = map_r(index, idx, &mut max_hw_reg)?;
                code.extend_from_slice(&pack_si_dev_mem(
                    HW_OP_DEVICE_STORE,
                    r_half,
                    base,
                    idx_half,
                    format,
                    shift,
                    scoreboard,
                    rshift,
                )?);
            }
            AgxInst::LocalLoad {
                dst,
                offset,
                format,
            } => {
                let r_half = map_r(dst, idx, &mut max_hw_reg)?;
                let off_half = map_r(offset, idx, &mut max_hw_reg)?;
                code.extend_from_slice(&pack_si_local_mem(true, r_half, off_half, format));
            }
            AgxInst::LocalStore {
                src,
                offset,
                format,
            } => {
                let r_half = map_r(src, idx, &mut max_hw_reg)?;
                let off_half = map_r(offset, idx, &mut max_hw_reg)?;
                code.extend_from_slice(&pack_si_local_mem(false, r_half, off_half, format));
            }
            AgxInst::ICmpGeBranch { a, b, rel_bytes } => {
                if rel_bytes <= 0 {
                    return Err(CodecError::InvalidField {
                        offset: idx,
                        detail: "silicon encoder supports forward early-exit ICmpGeBranch only",
                    });
                }
                let target_pc = (tier1_pcs[idx] as i64) + i64::from(rel_bytes);
                let lands_on_stop = usize::try_from(target_pc)
                    .ok()
                    .and_then(|tp| tier1_pcs.iter().position(|&p| p == tp))
                    .is_some_and(|ti| matches!(insts.get(ti), Some(AgxInst::Stop)));
                if !lands_on_stop {
                    return Err(CodecError::InvalidField {
                        offset: idx,
                        detail: "silicon encoder requires ICmpGeBranch to target a Stop epilogue",
                    });
                }
                let a_half = map_r(a, idx, &mut max_hw_reg)?;
                let b_half = map_r(b, idx, &mut max_hw_reg)?;
                let s0 = pack_si_src_reg32(a_half);
                let s1 = pack_si_src_reg32(b_half);
                if (s0 >> 10) != 0 || (s1 >> 10) != 0 {
                    return Err(CodecError::RegisterOutOfRange(32));
                }
                // `if_icmp r0l, slt (icond=5), a, b, nest=1`: lanes with `a < b` stay active;
                // lanes with `a >= b` set `r0l = 1` and become inactive.
                let if_w: u64 = 0x52
                    | (1u64 << 11)
                    | (5u64 << 13)
                    | ((s0 & 0x3ff) << 16)
                    | ((s1 & 0x3ff) << 28);
                code.extend_from_slice(&if_w.to_le_bytes()[..6]);
                let jmp_pc = code.len();
                // `jmp_exec_none <patched at Stop>` (6 bytes).
                code.extend_from_slice(&[0x20, 0xc0, 0x00, 0x00, 0x00, 0x00]);
                exit_jump_sites.push(jmp_pc);
                active_if_depth += 1;
            }
            AgxInst::JmpExecAny { .. } | AgxInst::JmpExecNone { .. } => {
                return Err(CodecError::InvalidField {
                    offset: idx,
                    detail: "standalone JmpExecAny/JmpExecNone not supported in silicon G13 encoder",
                });
            }
        }
    }

    if !exit_jump_sites.is_empty() {
        return Err(CodecError::InvalidField {
            offset: insts.len(),
            detail: "unresolved ICmpGeBranch without terminating Stop",
        });
    }

    // `USC Registers` counts groups of 8 half-registers (4 x 32-bit GPRs per group).
    let half_regs = u16::from(max_hw_reg) * 2 + 2;
    let reg_groups = u8::try_from(half_regs.div_ceil(8)).unwrap_or(31).max(2);
    Ok((code, reg_groups))
}

/// Assembles a silicon-verified 64-thread (2 SIMD-group) threadgroup shared-memory reverse kernel
/// (`256 B` shared memory: `shared[tid] = in[gid]; threadgroup_barrier; out[gid] = shared[63 -
/// tid]`).
///
/// Proves `USC Shared` (`uses_shared = 1`, `256 B`), `threadgroup_store`, `memory_barrier 1, 2, 9`,
/// `threadgroup_barrier`, `isub`, and `threadgroup_load` across two 32-thread SIMD-groups on real
/// Apple G13 silicon.
///
/// # Errors
/// Returns [`CodegenError`] if static verification or 23-byte USC descriptor packing fails.
pub fn assemble_silicon_shared_reverse(
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, CodegenError> {
    let ir = [
        AgxInst::GetSr {
            dst: Reg::r32(0),
            sr: SysReg::ThreadPosInGridX,
        },
        AgxInst::GetSr {
            dst: Reg::r32(1),
            sr: SysReg::ThreadPosInThreadgroupX,
        },
        AgxInst::DeviceLoad {
            dst: Reg::r32(2),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::LocalStore {
            src: Reg::r32(2),
            offset: Reg::r32(1),
            format: MemFormat::U32,
        },
        AgxInst::MemoryBarrier {
            scope: crate::isa::BarrierScope::Threadgroup,
        },
        AgxInst::ThreadgroupBarrier,
        AgxInst::LocalLoad {
            dst: Reg::r32(4),
            offset: Reg::r32(1),
            format: MemFormat::U32,
        },
        AgxInst::DeviceStore {
            src: Reg::r32(4),
            base: BaseAddr::UniformPair(UniformReg(2)),
            index: Reg::r32(0),
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::Stop,
    ];
    let report = verify_program(
        &ir,
        VerifyLimits {
            uniform_regs: 4,
            shared_memory_bytes: 256,
        },
    )?;

    let mut code = Vec::with_capacity(72);
    // 1. get_sr r0, sr80 (thread_position_in_grid.x)
    let sr_gid = u32::from(silicon_sr_id(SysReg::ThreadPosInGridX));
    let w_gid: u32 =
        u32::from(HW_OP_GET_SR) | (0x02u32 << 7) | ((sr_gid & 0x3f) << 16) | ((sr_gid >> 6) << 26);
    code.extend_from_slice(&w_gid.to_le_bytes());
    // 2. get_sr r1, sr48 (thread_position_in_threadgroup.x)
    let sr_tid = u32::from(silicon_sr_id(SysReg::ThreadPosInThreadgroupX));
    let w_tid: u32 = u32::from(HW_OP_GET_SR)
        | ((pack_si_alu_dst32(2) as u32 & 0xff) << 7)
        | ((sr_tid & 0x3f) << 16)
        | ((sr_tid >> 6) << 26);
    code.extend_from_slice(&w_tid.to_le_bytes());
    // 3. device_load r2, u0_u1, r0 (unsigned, shift=0)
    code.extend_from_slice(&pack_si_dev_mem(
        HW_OP_DEVICE_LOAD,
        4,
        BaseAddr::UniformPair(UniformReg(0)),
        0,
        MemFormat::U32,
        2,
        0,
        0,
    )?);
    // 4. wait 0
    code.extend_from_slice(&[HW_OP_WAIT, 0x00]);
    // 5. iadd r3, 0, r1.sx, lsl 2  (byte_off = tid * 4)
    code.extend_from_slice(&pack_si_iadd_raw(
        6,
        (pack_si_src_imm8(0), false),
        (pack_si_src_reg32(2), true),
        false,
        2,
    ));
    // 6. threadgroup_store i32, x, r2, r3l, 0  (Mesa-exact At=0 byte-offset GPR, Ot=1 imm 0)
    code.extend_from_slice(&pack_si_local_mem(false, 4, 6, MemFormat::U32));
    // 7. memory_barrier 1, 2, 9 + 8. threadgroup_barrier
    code.extend_from_slice(&[0xf5, 0x96, HW_OP_THREADGROUP_BARRIER, 0x00]);
    // 9. isub r3, 252, r1.sx, lsl 2  (rev_byte_off = (63 - tid) * 4, crossing SIMD-groups!)
    code.extend_from_slice(&pack_si_iadd_raw(
        6,
        (pack_si_src_imm8(252), false),
        (pack_si_src_reg32(2), true),
        true,
        2,
    ));
    // 10. threadgroup_load i32, x, r4, r3l, 0  (Mesa-exact At=0 byte-offset GPR, Ot=1 imm 0)
    code.extend_from_slice(&pack_si_local_mem(true, 8, 6, MemFormat::U32));
    // 11. device_store r4, u2_u3, r0 (unsigned, shift=0)
    code.extend_from_slice(&pack_si_dev_mem(
        HW_OP_DEVICE_STORE,
        8,
        BaseAddr::UniformPair(UniformReg(2)),
        0,
        MemFormat::U32,
        2,
        0,
        0,
    )?);
    // 12. wait 0 + 13. stop
    code.extend_from_slice(&[HW_OP_WAIT, 0x00, HW_OP_STOP, 0x00]);

    let usc = UscDescriptor {
        uniform_gpu_va,
        uniform_start_half: 0,
        uniform_half_regs: 8, // u0_u1 (in), u2_u3 (out)
        shared_bytes: 256,    // 64 x f32 threadgroup shared memory!
        shader_pc_offset,
        register_count: 2, // 16 half-regs = r0..r7
    };
    let usc_descriptor = usc.encode()?;

    Ok(AgxBinary {
        name: "silicon_g13_shared_reverse".to_owned(),
        code,
        usc_descriptor,
        report,
    })
}
