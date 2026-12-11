// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reference clean-room G13 compute kernels (`write_magic`, `fill_u32`, `vector_add_f32`) for
//! offline encoder/decoder round-trip and static pre-submit verifier proof.

use crate::AgxBinary;
use crate::isa::{AgxInst, BaseAddr, MemFormat, Reg, SysReg, UniformReg};
use crate::usc::UscDescriptor;
use crate::verify::VerifyLimits;

/// Builds the canonical `write_magic` bring-up kernel:
/// writes `magic` (`u32`, e.g., `0xdead_beef`) to `out[0]` (`u0_u1` buffer base), waits on
/// scoreboard slot 0, and executes `stop`.
///
/// # Errors
/// Returns an error if encoding, verification, or USC descriptor construction fails.
pub fn build_write_magic(
    magic: u32,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, crate::CodegenError> {
    let insts = [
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
    AgxBinary::assemble(
        "write_magic",
        &insts,
        limits,
        UscDescriptor {
            uniform_gpu_va,
            uniform_start_half: 0,
            uniform_half_regs: 4, // u0_u1 = 64-bit buffer pointer
            shared_bytes: 0,
            shader_pc_offset,
            register_count: 2,
        },
    )
}

/// Builds a `fill_u32` kernel: writes `value` to `out[tid.x]` (`u0_u1` base).
///
/// # Errors
/// Returns an error if encoding, verification, or USC descriptor construction fails.
pub fn build_fill_u32(
    value: u32,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, crate::CodegenError> {
    let insts = [
        AgxInst::GetSr {
            dst: Reg::r32(0),
            sr: SysReg::ThreadPosInGridX,
        },
        AgxInst::MovImm32 {
            dst: Reg::r32(1),
            imm: value,
        },
        AgxInst::DeviceStore {
            src: Reg::r32(1),
            base: BaseAddr::UniformPair(UniformReg(0)),
            index: Reg::r32(0),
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
    AgxBinary::assemble(
        "fill_u32",
        &insts,
        limits,
        UscDescriptor {
            uniform_gpu_va,
            uniform_start_half: 0,
            uniform_half_regs: 4,
            shared_bytes: 0,
            shader_pc_offset,
            register_count: 2,
        },
    )
}

/// Builds a `vector_add_f32` kernel: `C[i] = A[i] + B[i]` where `u0_u1 = A`, `u2_u3 = B`,
/// `u4_u5 = C`.
///
/// Uses two async scoreboard slots (`0` for `A`, `1` for `B`), waits on both before `fadd`,
/// then stores to `C` and waits before `stop`.
///
/// # Errors
/// Returns an error if encoding, verification, or USC descriptor construction fails.
pub fn build_vector_add_f32(
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, crate::CodegenError> {
    let insts = [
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
            scoreboard: 1,
        },
        AgxInst::Wait { slot: 0 },
        AgxInst::Wait { slot: 1 },
        AgxInst::FAdd {
            dst: Reg::r32(3),
            a: Reg::r32(1),
            b: Reg::r32(2),
        },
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
    let limits = VerifyLimits {
        uniform_regs: 6,
        shared_memory_bytes: 0,
    };
    AgxBinary::assemble(
        "vector_add_f32",
        &insts,
        limits,
        UscDescriptor {
            uniform_gpu_va,
            uniform_start_half: 0,
            uniform_half_regs: 12, // u0..u5 = three 64-bit buffer pointers
            shared_bytes: 0,
            shader_pc_offset,
            register_count: 4,
        },
    )
}
