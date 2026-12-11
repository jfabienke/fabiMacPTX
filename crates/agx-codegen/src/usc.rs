// SPDX-License-Identifier: MIT OR Apache-2.0
//! 23-byte Apple G13 Compute USC Descriptor builder and decoder.
//!
//! Layout corroborated against Mesa Asahi `src/asahi/genxml/cmdbuf.xml` and `agx_linker.c`:
//! - `0x00..0x08`: USC Uniform (`0x1d`, start half-reg, size half-regs, `gpu_va >> 2` in `[63:26]`)
//! - `0x08..0x0c`: USC Shared (`0x4d`, layout `0x24` compute, shared bytes)
//! - `0x0c..0x12`: USC Shader (`0x0d`, 32-bit code PC offset in `[47:16]`)
//! - `0x12..0x16`: USC Registers (`0x8d`, 32-bit GPR count)
//! - `0x16`: USC terminator (`0x88` = `AGX_USC_CONTROL_NO_PRESHADER`)

use std::fmt;

/// Exact byte length of a standard G13 single-uniform compute USC descriptor.
pub const USC_DESCRIPTOR_LEN: usize = 23;

const TAG_USC_UNIFORM: u8 = 0x1d;
const TAG_USC_SHARED: u8 = 0x4d;
const TAG_USC_SHADER: u8 = 0x0d;
const TAG_USC_REGISTERS: u8 = 0x8d;
const TAG_USC_NO_PRESHADER: u8 = 0x88;
const SHARED_LAYOUT_COMPUTE: u32 = 0x24;

/// Parameters for a 23-byte G13 compute USC descriptor.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UscDescriptor {
    /// 4-byte-aligned GPU VA of the uniform buffer (`u0..`).
    pub uniform_gpu_va: u64,
    /// Starting 16-bit half-register index (typically `0` for `u0`).
    pub uniform_start_half: u8,
    /// Number of 16-bit half-registers to preload (`1..=63`, e.g., `4` for `u0_u1`).
    pub uniform_half_regs: u8,
    /// Threadgroup shared memory bytes (`0` if unused, max `32768`).
    pub shared_bytes: u32,
    /// Byte offset of the shader entry point within the USC code heap (`0x11_0000_0000` base).
    pub shader_pc_offset: u32,
    /// Number of 32-bit general-purpose registers (`2..=128`).
    pub register_count: u8,
}

/// Errors building or decoding a G13 USC descriptor.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum UscError {
    MisalignedUniformVa(u64),
    UniformVaOutOfRange(u64),
    InvalidUniformSize(u8),
    SharedBytesOutOfRange(u32),
    InvalidRegisterCount(u8),
    InvalidTag {
        offset: usize,
        expected: u8,
        got: u8,
    },
}

impl fmt::Display for UscError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MisalignedUniformVa(va) => {
                write!(f, "uniform GPU VA {va:#x} must be 4-byte aligned")
            }
            Self::UniformVaOutOfRange(va) => {
                write!(f, "uniform GPU VA {va:#x} exceeds 40-bit G13 VA range")
            }
            Self::InvalidUniformSize(n) => {
                write!(f, "uniform half-register count {n} must be in 1..=63")
            }
            Self::SharedBytesOutOfRange(b) => {
                write!(f, "shared memory {b} B exceeds 32768 B")
            }
            Self::InvalidRegisterCount(n) => {
                write!(f, "register count {n} must be in 2..=128")
            }
            Self::InvalidTag {
                offset,
                expected,
                got,
            } => write!(
                f,
                "invalid USC tag at +{offset:#x}: expected {expected:#04x}, got {got:#04x}"
            ),
        }
    }
}

impl std::error::Error for UscError {}

impl UscDescriptor {
    /// Encodes this descriptor into the exact 23-byte G13 USC wire format.
    ///
    /// # Errors
    /// Returns [`UscError`] if alignment, VA width, uniform size, shared size, or GPR count is
    /// out of range.
    pub fn encode(self) -> Result<[u8; USC_DESCRIPTOR_LEN], UscError> {
        if !self.uniform_gpu_va.is_multiple_of(4) {
            return Err(UscError::MisalignedUniformVa(self.uniform_gpu_va));
        }
        let shifted_va = self.uniform_gpu_va >> 2;
        if shifted_va >= (1u64 << 38) {
            return Err(UscError::UniformVaOutOfRange(self.uniform_gpu_va));
        }
        if self.uniform_half_regs == 0 || self.uniform_half_regs > 63 {
            return Err(UscError::InvalidUniformSize(self.uniform_half_regs));
        }
        if self.shared_bytes > 32_768 {
            return Err(UscError::SharedBytesOutOfRange(self.shared_bytes));
        }
        if self.register_count < 2 || self.register_count > 128 {
            return Err(UscError::InvalidRegisterCount(self.register_count));
        }

        let mut out = [0u8; USC_DESCRIPTOR_LEN];

        // 0x00..0x08: USC Uniform (tag 0x1d, start in [15:8], size in [25:20], va>>2 in [63:26]).
        let uniform_word: u64 = u64::from(TAG_USC_UNIFORM)
            | (u64::from(self.uniform_start_half) << 8)
            | (u64::from(self.uniform_half_regs) << 20)
            | (shifted_va << 26);
        out[0..8].copy_from_slice(&uniform_word.to_le_bytes());

        // 0x08..0x0c: USC Shared (tag 0x4d, uses_shared bit 8, layout 0x24 in [15:10],
        // 256-byte units in [31:24] per Mesa cmdbuf.xml `USC Shared`).
        let uses_shared: u32 = u32::from(self.shared_bytes > 0);
        let shared_units = self.shared_bytes.div_ceil(256);
        let shared_word: u32 = u32::from(TAG_USC_SHARED)
            | (uses_shared << 8)
            | (SHARED_LAYOUT_COMPUTE << 10)
            | (shared_units << 24);
        out[8..12].copy_from_slice(&shared_word.to_le_bytes());

        // 0x0c..0x12: USC Shader (tag 0x0d, compute `unk_2 = 3` at bits [15:10] => byte[13] = 0x0c,
        // 32-bit PC offset in bytes [14..18]; matches Mesa `agx_linker.c` & `cmdbuf.xml`).
        out[12] = TAG_USC_SHADER;
        out[13] = 0x0c;
        out[14..18].copy_from_slice(&self.shader_pc_offset.to_le_bytes());

        // 0x12..0x16: USC Registers (tag 0x8d, register count in groups of 8 at byte [19],
        // `unk_4 = 1` at bits [31:24] => byte[21] = 0x01; matches Mesa `agx_linker.c`).
        out[18] = TAG_USC_REGISTERS;
        out[19] = self.register_count;
        out[20] = 0x00;
        out[21] = 0x01;

        // 0x16: USC stream terminator (no preshader).
        out[22] = TAG_USC_NO_PRESHADER;
        Ok(out)
    }

    /// Decodes a 23-byte G13 USC descriptor.
    ///
    /// # Errors
    /// Returns [`UscError`] if any tag byte or field is invalid.
    pub fn decode(bytes: &[u8; USC_DESCRIPTOR_LEN]) -> Result<Self, UscError> {
        if bytes[0] != TAG_USC_UNIFORM {
            return Err(UscError::InvalidTag {
                offset: 0,
                expected: TAG_USC_UNIFORM,
                got: bytes[0],
            });
        }
        if bytes[8] != TAG_USC_SHARED {
            return Err(UscError::InvalidTag {
                offset: 8,
                expected: TAG_USC_SHARED,
                got: bytes[8],
            });
        }
        if bytes[12] != TAG_USC_SHADER {
            return Err(UscError::InvalidTag {
                offset: 12,
                expected: TAG_USC_SHADER,
                got: bytes[12],
            });
        }
        if bytes[18] != TAG_USC_REGISTERS {
            return Err(UscError::InvalidTag {
                offset: 18,
                expected: TAG_USC_REGISTERS,
                got: bytes[18],
            });
        }
        if bytes[22] != TAG_USC_NO_PRESHADER {
            return Err(UscError::InvalidTag {
                offset: 22,
                expected: TAG_USC_NO_PRESHADER,
                got: bytes[22],
            });
        }

        let uniform_word = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let uniform_start_half = ((uniform_word >> 8) & 0xff) as u8;
        let uniform_half_regs = ((uniform_word >> 20) & 0x3f) as u8;
        let uniform_gpu_va = (uniform_word >> 26) << 2;

        let shared_word = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let uses_shared = ((shared_word >> 8) & 1) != 0;
        let shared_units = (shared_word >> 24) & 0xff;
        let shared_bytes = if uses_shared { shared_units * 256 } else { 0 };

        let shader_pc_offset = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
        let register_count = bytes[19];

        Ok(Self {
            uniform_gpu_va,
            uniform_start_half,
            uniform_half_regs,
            shared_bytes,
            shader_pc_offset,
            register_count,
        })
    }
}
