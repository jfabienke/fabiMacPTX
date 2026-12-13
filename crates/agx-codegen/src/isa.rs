// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room Apple G13 (M1 family) AGX compute ISA model.
//!
//! Opcode tags and field layouts follow public G13 ISA documentation (Dougall Johnson's
//! Apple GPU ISA reference and MIT-licensed Mesa Asahi `agx_opcodes.py` tables) and are
//! verified offline via 100% bijective encode/decode round-trips.

use std::fmt;

/// Maximum general-purpose 32-bit register index (`r0..=r127`, encoded as 8-bit half-reg index).
pub const MAX_GPR: u8 = 127;
/// Maximum uniform 32-bit register index (`u0..=u255`).
pub const MAX_UNIFORM: u8 = 255;
/// Maximum async memory scoreboard slot (`0..=7`).
pub const MAX_SCOREBOARD: u8 = 7;

/// Register operand width.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum RegSize {
    /// 16-bit half-register (`rNl` / `rNh`).
    Bits16,
    /// 32-bit full register (`rN`).
    Bits32,
    /// 64-bit aligned register pair (`rN_rN+1`, `N` even).
    Bits64,
}

impl RegSize {
    /// Returns the number of consecutive 32-bit registers occupied by this operand.
    #[must_use]
    pub const fn reg_slots(self) -> u8 {
        match self {
            Self::Bits16 | Self::Bits32 => 1,
            Self::Bits64 => 2,
        }
    }

    /// Encodes the 2-bit size code.
    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::Bits16 => 0,
            Self::Bits32 => 1,
            Self::Bits64 => 2,
        }
    }

    /// Decodes a 2-bit size code.
    #[must_use]
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Bits16),
            1 => Some(Self::Bits32),
            2 => Some(Self::Bits64),
            _ => None,
        }
    }
}

/// General-purpose register (`r0..=r127`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Reg {
    pub index: u8,
    pub size: RegSize,
}

impl Reg {
    #[must_use]
    pub const fn r16(index: u8) -> Self {
        Self {
            index,
            size: RegSize::Bits16,
        }
    }

    #[must_use]
    pub const fn r32(index: u8) -> Self {
        Self {
            index,
            size: RegSize::Bits32,
        }
    }

    #[must_use]
    pub const fn r64(index: u8) -> Self {
        Self {
            index,
            size: RegSize::Bits64,
        }
    }
}

/// Uniform register (`u0..=u255`), populated by the USC uniform loader before kernel entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct UniformReg(pub u8);

/// Source operand for ALU instructions.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum Src {
    Reg(Reg),
    Uniform(UniformReg),
    Imm16(u16),
}

/// Base address operand for device memory loads and stores (64-bit aligned pair).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum BaseAddr {
    UniformPair(UniformReg),
    RegPair(u8),
}

/// Compute system register IDs (`get_sr` opcode `0x72`).
///
/// IDs follow the G13 compute special-register table (`thread_position_in_grid`,
/// `thread_position_in_threadgroup`, `threadgroup_position_in_grid`, `thread_index_in_simdgroup`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum SysReg {
    ThreadgroupPosX = 0x00,
    ThreadgroupPosY = 0x01,
    ThreadgroupPosZ = 0x02,
    ThreadPosInThreadgroupX = 0x04,
    ThreadPosInThreadgroupY = 0x05,
    ThreadPosInThreadgroupZ = 0x06,
    ThreadPosInGridX = 0x30,
    ThreadPosInGridY = 0x31,
    ThreadPosInGridZ = 0x32,
    ThreadIndexInSimdgroup = 0x38,
}

impl SysReg {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(Self::ThreadgroupPosX),
            0x01 => Some(Self::ThreadgroupPosY),
            0x02 => Some(Self::ThreadgroupPosZ),
            0x04 => Some(Self::ThreadPosInThreadgroupX),
            0x05 => Some(Self::ThreadPosInThreadgroupY),
            0x06 => Some(Self::ThreadPosInThreadgroupZ),
            0x30 => Some(Self::ThreadPosInGridX),
            0x31 => Some(Self::ThreadPosInGridY),
            0x32 => Some(Self::ThreadPosInGridZ),
            0x38 => Some(Self::ThreadIndexInSimdgroup),
            _ => None,
        }
    }
}

/// Element format for device and threadgroup memory accesses.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum MemFormat {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    U64 = 3,
}

impl MemFormat {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::U8),
            1 => Some(Self::U16),
            2 => Some(Self::U32),
            3 => Some(Self::U64),
            _ => None,
        }
    }

    /// Number of 32-bit registers touched by a single-component access of this format.
    #[must_use]
    pub const fn reg_slots(self) -> u8 {
        match self {
            Self::U8 | Self::U16 | Self::U32 => 1,
            Self::U64 => 2,
        }
    }
}

/// Memory barrier scope (`0xf5` family).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum BarrierScope {
    Threadgroup = 1,
    Device = 2,
}

impl BarrierScope {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Threadgroup),
            2 => Some(Self::Device),
            _ => None,
        }
    }
}

/// Approximate single-precision hardware operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum FloatUnary {
    Rsqrt = 9,
    Log2 = 12,
    Exp2 = 13,
}

/// G13 relaxed integer atomic operation codes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum AtomicOp {
    Add = 0,
    Exchange = 2,
    CompareExchange = 3,
    MinU = 4,
    MinS = 5,
    MaxU = 6,
    MaxS = 7,
    And = 8,
    Or = 9,
    Xor = 10,
}

impl AtomicOp {
    pub(crate) fn decode(code: u8) -> Option<Self> {
        [
            Self::Add,
            Self::Exchange,
            Self::CompareExchange,
            Self::MinU,
            Self::MinS,
            Self::MaxU,
            Self::MaxS,
            Self::And,
            Self::Or,
            Self::Xor,
        ]
        .into_iter()
        .find(|&op| op as u8 == code)
    }
}

/// 32-bit data operations. Comparisons produce canonical zero or one.
/// Shift counts here follow the hardware (low seven bits). KIR clamps them first.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum WordOp {
    And,
    Or,
    Xor,
    Not,
    Shl,
    Shr,
    Asr,
    Eq,
    Ne,
    Ult,
    Slt,
    Uge,
    Sge,
    Select,
    MinU,
    MaxU,
    MinS,
    MaxS,
    Reverse,
    Popcount,
}

impl WordOp {
    pub(crate) fn decode(value: u8) -> Option<Self> {
        use WordOp as W;
        const OPS: &[WordOp] = &[
            W::And,
            W::Or,
            W::Xor,
            W::Not,
            W::Shl,
            W::Shr,
            W::Asr,
            W::Eq,
            W::Ne,
            W::Ult,
            W::Slt,
            W::Uge,
            W::Sge,
            W::Select,
            W::MinU,
            W::MaxU,
            W::MinS,
            W::MaxS,
            W::Reverse,
            W::Popcount,
        ];
        OPS.get(usize::from(value)).copied()
    }
}

/// Native SIMD-group exchanges. Immediate lane controls keep the
/// quad broadcast selection uniform even with inactive source lanes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarpOp {
    Broadcast(u8),
    Xor(u8),
    Up(u8),
    Down(u8),
    Ballot,
}

impl WarpOp {
    pub(crate) fn fields(self) -> Result<(u8, u8), CodecError> {
        let fields = match self {
            Self::Broadcast(n) => (0, n),
            Self::Xor(n) => (1, n),
            Self::Up(n) => (2, n),
            Self::Down(n) => (3, n),
            Self::Ballot => (4, 0),
        };
        if fields.1 >= 32 {
            return Err(CodecError::InvalidShift(fields.1));
        }
        Ok(fields)
    }
}

/// Tier-1 Apple G13 AGX compute instruction.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AgxInst {
    /// `nop` (`0x00, 0x00`, 2 bytes).
    Nop,
    /// Explicit device trap, never submitted by the live runtime.
    Trap,
    /// Lockstep SIMD-group barrier with per-lane participation mask.
    WarpSync {
        mask: Reg,
    },
    /// `stop` (`0x88, 0x00`, 2 bytes) — terminates execution for the active thread.
    Stop,
    /// `wait slot` (`0x38, slot`, 2 bytes) — waits for async memory operations on `slot` (`0..=7`).
    Wait {
        slot: u8,
    },
    /// `threadgroup_barrier` (`0x68, 0x00`, 2 bytes) — CTA execution barrier.
    ThreadgroupBarrier,
    /// `memory_barrier` (`0xf5`, 4 bytes) — threadgroup or device memory fence.
    MemoryBarrier {
        scope: BarrierScope,
    },
    /// `mov_imm dst, imm32` (`0x62`, 8 bytes) — loads a 32-bit immediate into `dst`.
    MovImm32 {
        dst: Reg,
        imm: u32,
    },
    /// `mov dst, src` (`0x63`, 6 bytes) — copies a register, uniform, or 16-bit immediate.
    Mov {
        dst: Reg,
        src: Src,
    },
    /// `get_sr dst, sr` (`0x72`, 4 bytes) — reads a compute system register into 32-bit `dst`.
    GetSr {
        dst: Reg,
        sr: SysReg,
    },
    /// `iadd dst, a, b` (`0x0e`, 8 bytes) — integer addition.
    IAdd {
        dst: Reg,
        a: Src,
        b: Src,
    },
    /// `ishl dst, a, shift` (`0x2e`, 6 bytes) — logical left shift by `0..=63`.
    IShl {
        dst: Reg,
        a: Reg,
        shift: u8,
    },
    /// Relaxed 32-bit read-modify-write on scoreboard 0. A 64-bit address
    /// selects global memory, a 32-bit offset selects threadgroup storage.
    /// Compare-exchange takes a pair containing replacement then expected.
    Atomic {
        op: AtomicOp,
        dst: Reg,
        address: Reg,
        src: Reg,
    },
    FUnary {
        op: FloatUnary,
        dst: Reg,
        src: Reg,
    },
    /// Exchange 32-bit values between active lanes.
    Warp {
        op: WarpOp,
        dst: Reg,
        src: Reg,
    },
    /// Word ALU. Select chooses b or c according to a. Unused sources repeat a.
    Word {
        op: WordOp,
        dst: Reg,
        a: Reg,
        b: Reg,
        c: Reg,
    },
    /// `imad dst, a, b, c` (`0x1e`, 8 bytes) — integer multiply-add (`a * b + c`).
    IMad {
        dst: Reg,
        a: Reg,
        b: Reg,
        c: Reg,
    },
    /// `fadd dst, a, b` (`0x2a`, 6 bytes) — FP32 addition.
    FAdd {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    /// `fmul dst, a, b` (`0x1a`, 6 bytes) — FP32 multiplication.
    FMul {
        dst: Reg,
        a: Reg,
        b: Reg,
    },
    /// `ffma dst, a, b, c` (`0x3a`, 8 bytes) — FP32 fused multiply-add (`a * b + c`).
    FFma {
        dst: Reg,
        a: Reg,
        b: Reg,
        c: Reg,
    },
    /// `device_load dst, [base + index << shift]` (`0x05`, 8 bytes, async on `scoreboard`).
    DeviceLoad {
        dst: Reg,
        base: BaseAddr,
        index: Reg,
        shift: u8,
        format: MemFormat,
        scoreboard: u8,
    },
    /// `device_store src, [base + index << shift]` (`0x45`, 8 bytes, async on `scoreboard`).
    DeviceStore {
        src: Reg,
        base: BaseAddr,
        index: Reg,
        shift: u8,
        format: MemFormat,
        scoreboard: u8,
    },
    /// `local_load dst, [offset_reg]` (`0x69`, 6 bytes) — threadgroup memory load.
    LocalLoad {
        dst: Reg,
        offset: Reg,
        format: MemFormat,
    },
    /// `local_store src, [offset_reg]` (`0x29`, 6 bytes) — threadgroup memory store.
    LocalStore {
        src: Reg,
        offset: Reg,
        format: MemFormat,
    },
    /// Execute the region up to EndMask when (test == 0) == zero.
    Mask {
        test: Reg,
        zero: bool,
    },
    EndMask,
    /// All lanes rejoin on both paths of a loop test. Per-lane state
    /// selects which blocks run during the next pass.
    LoopHead,
    Repeat {
        test: Reg,
    },
    /// `jmp_exec_any rel_bytes` (`0x20`, 6 bytes) — signed PC-relative branch (even byte offset).
    JmpExecAny {
        rel_bytes: i32,
    },
    /// `jmp_exec_none rel_bytes` (`0x02`, 6 bytes) — signed PC-relative branch if exec=0.
    JmpExecNone {
        rel_bytes: i32,
    },
    /// `icmp_ge_br a, b, rel_bytes` (`0x22`, 8 bytes) — signed `if a >= b` branch by `rel_bytes`.
    ICmpGeBranch {
        a: Reg,
        b: Reg,
        rel_bytes: i32,
    },
}

impl AgxInst {
    pub(crate) const fn is_region(&self) -> bool {
        matches!(
            self,
            Self::Mask { .. } | Self::EndMask | Self::LoopHead | Self::Repeat { .. }
        )
    }

    /// Returns the encoded length in bytes (always an even multiple of 2 on AGX).
    #[must_use]
    pub const fn byte_len(self) -> usize {
        match self {
            Self::Trap | Self::Nop | Self::Stop | Self::Wait { .. } | Self::ThreadgroupBarrier => 2,
            Self::MemoryBarrier { .. }
            | Self::WarpSync { .. }
            | Self::FUnary { .. }
            | Self::GetSr { .. }
            | Self::Mask { .. }
            | Self::EndMask
            | Self::LoopHead
            | Self::Repeat { .. } => 4,
            Self::Mov { .. }
            | Self::IShl { .. }
            | Self::FAdd { .. }
            | Self::FMul { .. }
            | Self::Atomic { .. }
            | Self::Warp { .. }
            | Self::LocalLoad { .. }
            | Self::LocalStore { .. }
            | Self::JmpExecAny { .. }
            | Self::JmpExecNone { .. } => 6,
            Self::MovImm32 { .. }
            | Self::IAdd { .. }
            | Self::Word { .. }
            | Self::IMad { .. }
            | Self::FFma { .. }
            | Self::DeviceLoad { .. }
            | Self::DeviceStore { .. }
            | Self::ICmpGeBranch { .. } => 8,
        }
    }
}

/// Errors produced during encoding or decoding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CodecError {
    RegisterOutOfRange(u8),
    MisalignedRegisterPair(u8),
    InvalidScoreboard(u8),
    InvalidShift(u8),
    InvalidBranchOffset(i32),
    TruncatedInstruction { offset: usize, needed: usize },
    UnknownOpcode { offset: usize, opcode: u8 },
    InvalidField { offset: usize, detail: &'static str },
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RegisterOutOfRange(r) => write!(f, "register r{r} exceeds G13 limit r{MAX_GPR}"),
            Self::MisalignedRegisterPair(r) => {
                write!(f, "64-bit register pair r{r} must be even-aligned")
            }
            Self::InvalidScoreboard(s) => {
                write!(f, "scoreboard slot {s} exceeds limit {MAX_SCOREBOARD}")
            }
            Self::InvalidShift(sh) => write!(f, "memory index shift {sh} exceeds max 3"),
            Self::InvalidBranchOffset(off) => {
                write!(f, "branch offset {off} must be even and fit in i32")
            }
            Self::TruncatedInstruction { offset, needed } => {
                write!(f, "truncated instruction at +{offset:#x} (need {needed} B)")
            }
            Self::UnknownOpcode { offset, opcode } => {
                write!(f, "unknown G13 opcode {opcode:#04x} at +{offset:#x}")
            }
            Self::InvalidField { offset, detail } => {
                write!(f, "invalid instruction field at +{offset:#x}: {detail}")
            }
        }
    }
}

impl std::error::Error for CodecError {}
