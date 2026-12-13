// SPDX-License-Identifier: MIT OR Apache-2.0
//! Virtual-register MIR (`VProgram`, `VBlock`, `VInst`, `VReg`) for `agx-codegen` optimization
//! passes (loop unrolling, peepholes/FMA-fusion/DCE, latency-aware scheduling, and
//! Chaitin-Briggs graph-coloring register allocation).

use crate::isa::{BarrierScope, MemFormat, RegSize, SysReg, UniformReg};

/// Virtual register identifier (unbounded before register allocation).
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct VReg(pub u32);

/// Virtual source operand.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VSrc {
    Reg(VReg),
    Uniform(UniformReg),
    Imm16(u16),
}

/// Virtual 64-bit base address.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VBase {
    UniformPair(UniformReg),
}

/// Virtual-register instruction before physical register allocation and scoreboard assignment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VInst {
    Nop,
    ThreadgroupBarrier,
    MemoryBarrier {
        scope: BarrierScope,
    },
    MovImm32 {
        dst: VReg,
        imm: u32,
    },
    Mov {
        dst: VReg,
        src: VSrc,
    },
    GetSr {
        dst: VReg,
        sr: SysReg,
    },
    IAdd {
        dst: VReg,
        a: VSrc,
        b: VSrc,
    },
    IShl {
        dst: VReg,
        a: VReg,
        shift: u8,
    },
    Word {
        op: crate::WordOp,
        dst: VReg,
        a: VReg,
        b: VReg,
        c: VReg,
    },
    IMad {
        dst: VReg,
        a: VReg,
        b: VReg,
        c: VReg,
    },
    FAdd {
        dst: VReg,
        a: VReg,
        b: VReg,
    },
    FMul {
        dst: VReg,
        a: VReg,
        b: VReg,
    },
    FFma {
        dst: VReg,
        a: VReg,
        b: VReg,
        c: VReg,
    },
    DeviceLoad {
        dst: VReg,
        base: VBase,
        index: VReg,
        shift: u8,
        format: MemFormat,
    },
    DeviceStore {
        src: VReg,
        base: VBase,
        index: VReg,
        shift: u8,
        format: MemFormat,
    },
    LocalLoad {
        dst: VReg,
        offset: VReg,
        format: MemFormat,
    },
    LocalStore {
        src: VReg,
        offset: VReg,
        format: MemFormat,
    },
}

impl VInst {
    /// Returns the destination virtual register written by this instruction, if any.
    #[must_use]
    pub const fn def(self) -> Option<VReg> {
        match self {
            Self::MovImm32 { dst, .. }
            | Self::Mov { dst, .. }
            | Self::GetSr { dst, .. }
            | Self::IAdd { dst, .. }
            | Self::IShl { dst, .. }
            | Self::Word { dst, .. }
            | Self::IMad { dst, .. }
            | Self::FAdd { dst, .. }
            | Self::FMul { dst, .. }
            | Self::FFma { dst, .. }
            | Self::DeviceLoad { dst, .. }
            | Self::LocalLoad { dst, .. } => Some(dst),
            Self::Nop
            | Self::ThreadgroupBarrier
            | Self::MemoryBarrier { .. }
            | Self::DeviceStore { .. }
            | Self::LocalStore { .. } => None,
        }
    }

    /// Appends all virtual registers read by this instruction into `out`.
    pub fn uses(self, out: &mut Vec<VReg>) {
        let mut push_src = |s: VSrc| {
            if let VSrc::Reg(r) = s {
                out.push(r);
            }
        };
        match self {
            Self::Nop
            | Self::ThreadgroupBarrier
            | Self::MemoryBarrier { .. }
            | Self::MovImm32 { .. }
            | Self::GetSr { .. } => {}
            Self::Mov { src, .. } => push_src(src),
            Self::IAdd { a, b, .. } => {
                push_src(a);
                push_src(b);
            }
            Self::IShl { a, .. } => out.push(a),
            Self::Word { a, b, c, .. }
            | Self::IMad { a, b, c, .. }
            | Self::FFma { a, b, c, .. } => {
                out.push(a);
                out.push(b);
                out.push(c);
            }
            Self::FAdd { a, b, .. } | Self::FMul { a, b, .. } => {
                out.push(a);
                out.push(b);
            }
            Self::DeviceLoad { index, .. } => out.push(index),
            Self::DeviceStore { src, index, .. } => {
                out.push(src);
                out.push(index);
            }
            Self::LocalLoad { offset, .. } => out.push(offset),
            Self::LocalStore { src, offset, .. } => {
                out.push(src);
                out.push(offset);
            }
        }
    }

    /// Returns `true` if this instruction has observable side effects (stores, barriers).
    #[must_use]
    pub const fn has_side_effect(self) -> bool {
        matches!(
            self,
            Self::ThreadgroupBarrier
                | Self::MemoryBarrier { .. }
                | Self::DeviceStore { .. }
                | Self::LocalStore { .. }
        )
    }

    /// Returns `true` if this instruction accesses memory or is a barrier.
    #[must_use]
    pub const fn is_memory_or_barrier(self) -> bool {
        matches!(
            self,
            Self::ThreadgroupBarrier
                | Self::MemoryBarrier { .. }
                | Self::DeviceLoad { .. }
                | Self::DeviceStore { .. }
                | Self::LocalLoad { .. }
                | Self::LocalStore { .. }
        )
    }

    /// Estimated Apple G13 execution latency in cycles (used by the list scheduler).
    #[must_use]
    pub const fn latency(self) -> u32 {
        match self {
            Self::DeviceLoad { .. } => 40,
            Self::LocalLoad { .. } => 10,
            Self::FFma { .. }
            | Self::FAdd { .. }
            | Self::FMul { .. }
            | Self::Word { .. }
            | Self::IMad { .. } => 4,
            Self::IAdd { .. } | Self::IShl { .. } | Self::Mov { .. } | Self::MovImm32 { .. } => 2,
            _ => 1,
        }
    }

    /// Rewrites every read occurrence of `from` to `to`.
    pub fn rewrite_use(&mut self, from: VReg, to: VReg) {
        let rw_src = |s: &mut VSrc| {
            if *s == VSrc::Reg(from) {
                *s = VSrc::Reg(to);
            }
        };
        let rw_reg = |r: &mut VReg| {
            if *r == from {
                *r = to;
            }
        };
        match self {
            Self::Nop
            | Self::ThreadgroupBarrier
            | Self::MemoryBarrier { .. }
            | Self::MovImm32 { .. }
            | Self::GetSr { .. } => {}
            Self::Mov { src, .. } => rw_src(src),
            Self::IAdd { a, b, .. } => {
                rw_src(a);
                rw_src(b);
            }
            Self::IShl { a, .. } => rw_reg(a),
            Self::Word { a, b, c, .. }
            | Self::IMad { a, b, c, .. }
            | Self::FFma { a, b, c, .. } => {
                rw_reg(a);
                rw_reg(b);
                rw_reg(c);
            }
            Self::FAdd { a, b, .. } | Self::FMul { a, b, .. } => {
                rw_reg(a);
                rw_reg(b);
            }
            Self::DeviceLoad { index, .. } => rw_reg(index),
            Self::DeviceStore { src, index, .. } => {
                rw_reg(src);
                rw_reg(index);
            }
            Self::LocalLoad { offset, .. } => rw_reg(offset),
            Self::LocalStore { src, offset, .. } => {
                rw_reg(src);
                rw_reg(offset);
            }
        }
    }
}

/// Virtual basic-block terminator.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VTerm {
    Stop,
    Jump(usize),
    /// Signed `if a >= b goto yes else goto no`.
    BranchGe {
        a: VReg,
        b: VReg,
        yes: usize,
        no: usize,
    },
}

impl VTerm {
    /// Appends all virtual registers read by this terminator.
    pub fn uses(self, out: &mut Vec<VReg>) {
        if let Self::BranchGe { a, b, .. } = self {
            out.push(a);
            out.push(b);
        }
    }

    /// Returns successor block indices.
    pub fn successors(self, out: &mut Vec<usize>) {
        match self {
            Self::Stop => {}
            Self::Jump(t) => out.push(t),
            Self::BranchGe { yes, no, .. } => {
                out.push(yes);
                if no != yes {
                    out.push(no);
                }
            }
        }
    }

    pub fn rewrite_use(&mut self, from: VReg, to: VReg) {
        if let Self::BranchGe { a, b, .. } = self {
            if *a == from {
                *a = to;
            }
            if *b == from {
                *b = to;
            }
        }
    }
}

/// Basic block in virtual-register MIR.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VBlock {
    pub insts: Vec<VInst>,
    pub term: VTerm,
}

/// Virtual-register compute kernel program ready for optimization and register allocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VProgram {
    pub name: String,
    pub blocks: Vec<VBlock>,
    pub next_vreg: u32,
    pub uniform_regs: u16,
    pub shared_bytes: u32,
}

impl VProgram {
    /// Creates a new empty virtual program.
    #[must_use]
    pub fn new(name: impl Into<String>, uniform_regs: u16, shared_bytes: u32) -> Self {
        Self {
            name: name.into(),
            blocks: Vec::new(),
            next_vreg: 0,
            uniform_regs,
            shared_bytes,
        }
    }

    /// Allocates a fresh virtual register.
    pub fn fresh_vreg(&mut self) -> VReg {
        let r = VReg(self.next_vreg);
        self.next_vreg = self.next_vreg.saturating_add(1);
        r
    }

    /// Helper: returns default register size (`Bits32` for all Tier-1 scalar vregs).
    #[must_use]
    pub const fn vreg_size(_v: VReg) -> RegSize {
        RegSize::Bits32
    }
}
