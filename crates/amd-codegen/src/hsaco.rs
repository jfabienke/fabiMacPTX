// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone ELF64 AMDHSA Code Object V5 + MessagePack 1.2 writer and independent verifier.
//!
//! Produces self-contained `ET_DYN` HSACO binaries with zero external calls, zero relocations,
//! and zero LLVM/LLD dependencies. Every emitted binary is verified independently by parsing
//! ELF headers, program/section tables, dynamic symbols, SysV hash table, 64-byte `.kd` kernel
//! descriptor, MessagePack 1.2 metadata note, and decoded machine instructions.

use std::fmt;

use amd_isa::{AmdArch, AmdInst, AmdTarget, ScalarSrc, VecSrc, decode_program};

use crate::artifact::LaunchContract;
use crate::hazards::{AbiLiveIns, verify_hazards_with_live_ins};
use crate::msgpack::{MpValue, decode_exact, encode as mp_encode};

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;
const ELFOSABI_AMDGPU_HSA: u8 = 64;
const ELFABIVERSION_AMDGPU_HSA_V5: u8 = 3;
const ET_DYN: u16 = 3;
const EM_AMDGPU: u16 = 224;

const EF_AMDGPU_MACH_MASK: u32 = 0x00ff;

const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_NOTE: u32 = 4;
const PT_PHDR: u32 = 6;

const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

const SHT_NULL: u32 = 0;
const SHT_PROGBITS: u32 = 1;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_HASH: u32 = 5;
const SHT_DYNAMIC: u32 = 6;
const SHT_NOTE: u32 = 7;
const SHT_DYNSYM: u32 = 11;

const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_EXECINSTR: u64 = 0x4;

const STB_GLOBAL: u8 = 1;
const STT_OBJECT: u8 = 1;
const STT_FUNC: u8 = 2;
const STV_PROTECTED: u8 = 3;

const DT_NULL: u64 = 0;
const DT_HASH: u64 = 4;
const DT_STRTAB: u64 = 5;
const DT_SYMTAB: u64 = 6;
const DT_STRSZ: u64 = 10;
const DT_SYMENT: u64 = 11;

const NT_AMDGPU_METADATA: u32 = 32;
const KD_SIZE: usize = 64;
const KD_ALIGN: usize = 64;
const TEXT_ALIGN: usize = 256;
const PAGE_ALIGN: usize = 4096;

/// Single kernel argument record shared across lowering, descriptor, metadata, and verifier.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbiArg {
    pub name: String,
    pub offset: u32,
    pub size: u32,
    pub is_global_buffer: bool,
    pub is_const: bool,
    pub type_name: String,
}

/// Complete kernel argument ABI layout derived once per kernel.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AbiLayout {
    pub args: Vec<AbiArg>,
    pub kernarg_size: u32,
    pub kernarg_align: u32,
    pub enable_kernarg_ptr: bool,
    pub enable_workgroup_id_x: bool,
    pub enable_workitem_id_x: bool,
}

impl AbiLayout {
    /// Empty argument layout for a minimal exit kernel (`s_endpgm`).
    #[must_use]
    pub fn empty() -> Self {
        Self {
            args: Vec::new(),
            kernarg_size: 0,
            kernarg_align: 4,
            enable_kernarg_ptr: false,
            enable_workgroup_id_x: false,
            enable_workitem_id_x: false,
        }
    }

    pub fn two_f32_buffers() -> Self {
        let mut abi = Self::two_u32_buffers();
        // Distinguish pointwise launches from the equal-width GEMM ABI.
        for (arg, name) in abi.args.iter_mut().zip(["input", "inout"]) {
            arg.type_name = "float*".to_owned();
            arg.name = name.to_owned();
        }
        abi
    }

    pub fn two_f64_buffers() -> Self {
        let mut abi = Self::two_u32_buffers();
        for arg in &mut abi.args {
            arg.type_name = "double*".into();
        }
        abi
    }

    /// Standard two-buffer ABI (`x: const uint*` at 0, `y: uint*` at 8, total 16 B align 8).
    #[must_use]
    pub fn two_u32_buffers() -> Self {
        Self {
            args: vec![
                AbiArg {
                    name: "x".to_owned(),
                    offset: 0,
                    size: 8,
                    is_global_buffer: true,
                    is_const: true,
                    type_name: "uint*".to_owned(),
                },
                AbiArg {
                    name: "y".to_owned(),
                    offset: 8,
                    size: 8,
                    is_global_buffer: true,
                    is_const: false,
                    type_name: "uint*".to_owned(),
                },
            ],
            kernarg_size: 16,
            kernarg_align: 8,
            enable_kernarg_ptr: true,
            enable_workgroup_id_x: true,
            enable_workitem_id_x: true,
        }
    }
}

/// Input specification for standalone HSACO V5 emission.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HsacoSpec {
    pub target: AmdTarget,
    pub entry_name: String,
    pub block_x: u32,
    pub abi: AbiLayout,
    pub sgpr_count: u16,
    pub vgpr_count: u16,
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub code: Vec<u8>,
}

/// Target-specific physical register allocation model matching `AMDGPUUsage.html` and LLVM 23.1.5.
///
/// Accounts explicitly for architectural VGPRs, accumulator VGPRs (`agpr_count` and
/// `ACCUM_OFFSET`), architectural SGPRs, CDNA3 reserved special SGPRs (architected flat-scratch /
/// XNACK / VCC top block = 6 SGPRs on `gfx942`), physical allocation granularity (8 VGPRs on
/// `gfx942` and `gfx1201` wave32; 4 VGPRs on `gfx1201` wave64; 8 SGPRs on `gfx942`; fixed pool
/// `gran=0` on `gfx1201`), and metadata `.sgpr_count` / `.vgpr_count`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetResources {
    pub arch_vgprs: u16,
    pub agpr_count: u16,
    pub arch_sgprs: u16,
    pub reserve_vcc: bool,
    pub reserve_xnack: bool,
    pub extra_sgprs: u16,
    pub metadata_sgpr_count: u16,
    pub metadata_vgpr_count: u16,
    pub vgpr_granularity: u16,
    pub sgpr_granularity: u16,
    pub granulated_vgpr_count: u32,
    pub granulated_sgpr_count: u32,
    /// CDNA3 `COMPUTE_PGM_RSRC3.ACCUM_OFFSET` field value (`(accum_offset_regs / 4) - 1`).
    pub accum_offset_field: u32,
    pub allocated_vgprs: u16,
    pub allocated_sgprs: u16,
}

impl TargetResources {
    /// Computes physical allocation fields and metadata register counts for `(target, arch_sgprs,
    /// arch_vgprs, agpr_count)`.
    ///
    /// # Errors
    /// Returns [`HsacoError::InvalidSpec`] if target invariants or hardware register limits are
    /// violated.
    pub fn for_target(
        target: AmdTarget,
        arch_sgprs: u16,
        arch_vgprs: u16,
        agpr_count: u16,
    ) -> Result<Self, HsacoError> {
        target
            .validate()
            .map_err(|e| HsacoError::InvalidSpec(e.to_string()))?;
        let max_arch_sgprs = u16::from(target.arch().max_sgpr()) + 1;
        if arch_sgprs > max_arch_sgprs {
            return Err(HsacoError::InvalidSpec(format!(
                "architectural SGPR count {arch_sgprs} exceeds {} limit {max_arch_sgprs}",
                target.arch().processor()
            )));
        }
        if arch_vgprs > 256 {
            return Err(HsacoError::InvalidSpec(format!(
                "architectural VGPR count {arch_vgprs} exceeds limit 256"
            )));
        }
        match target.arch() {
            AmdArch::Cdna3 | AmdArch::Cdna4 => {
                if agpr_count > 256 {
                    return Err(HsacoError::InvalidSpec(format!(
                        "AGPR count {agpr_count} exceeds CDNA limit 256"
                    )));
                }
                let accum_offset_regs = arch_vgprs.max(1).next_multiple_of(4);
                let total_vgprs = if agpr_count > 0 {
                    accum_offset_regs.saturating_add(agpr_count)
                } else {
                    arch_vgprs
                };
                if total_vgprs > 512 {
                    return Err(HsacoError::InvalidSpec(format!(
                        "total unified VGPRs {total_vgprs} exceeds CDNA limit 512"
                    )));
                }
                let accum_offset_field = u32::from(accum_offset_regs / 4 - 1) & 0x3f;
                let vgpr_granularity = 8u16;
                let granulated_vgpr_count = u32::from(total_vgprs.max(1).div_ceil(8) - 1) & 0x3f;
                let allocated_vgprs = ((granulated_vgpr_count as u16) + 1) * vgpr_granularity;

                // CDNA3/4 (gfx942 and gfx950, architected flat scratch) reserves 6 extra SGPRs in the hardware
                // SGPR block (VCC + XNACK + architected flat-scratch reservation), verified against
                // LLVM 23.1.5 across all reserve_vcc/xnack combinations.
                let extra_sgprs = 6u16;
                let metadata_sgpr_count = arch_sgprs + extra_sgprs;
                let sgpr_granularity = 8u16;
                let granulated_sgpr_count =
                    u32::from(metadata_sgpr_count.max(1).div_ceil(8) - 1) & 0x0f;
                let allocated_sgprs = ((granulated_sgpr_count as u16) + 1) * sgpr_granularity;

                Ok(Self {
                    arch_vgprs,
                    agpr_count,
                    arch_sgprs,
                    reserve_vcc: true,
                    reserve_xnack: target.xnack() != Some(false),
                    extra_sgprs,
                    metadata_sgpr_count,
                    metadata_vgpr_count: arch_vgprs,
                    vgpr_granularity,
                    sgpr_granularity,
                    granulated_vgpr_count,
                    granulated_sgpr_count,
                    accum_offset_field,
                    allocated_vgprs,
                    allocated_sgprs,
                })
            }
            AmdArch::Rdna4 => {
                if agpr_count != 0 {
                    return Err(HsacoError::InvalidSpec(
                        "RDNA4 does not have accumulator VGPRs (agpr_count must be 0)".to_owned(),
                    ));
                }
                let vgpr_granularity = if target.wave_size() == 32 { 8 } else { 4 };
                let granulated_vgpr_count =
                    u32::from(arch_vgprs.max(1).div_ceil(vgpr_granularity) - 1) & 0x3f;
                let allocated_vgprs = ((granulated_vgpr_count as u16) + 1) * vgpr_granularity;
                Ok(Self {
                    arch_vgprs,
                    agpr_count: 0,
                    arch_sgprs,
                    reserve_vcc: false,
                    reserve_xnack: false,
                    extra_sgprs: 0,
                    metadata_sgpr_count: arch_sgprs,
                    metadata_vgpr_count: arch_vgprs,
                    vgpr_granularity,
                    sgpr_granularity: 0,
                    granulated_vgpr_count,
                    granulated_sgpr_count: 0,
                    accum_offset_field: 0,
                    allocated_vgprs,
                    allocated_sgprs: 106,
                })
            }
        }
    }

    /// Physical VGPR allocation step in registers for `target`.
    #[must_use]
    pub const fn vgpr_step(target: AmdTarget) -> u16 {
        match target.arch() {
            AmdArch::Cdna3 | AmdArch::Cdna4 => 8,
            AmdArch::Rdna4 => {
                if target.wave_size() == 32 {
                    8
                } else {
                    4
                }
            }
        }
    }

    /// Extra reserved SGPRs added to architectural SGPR count on `target`.
    #[must_use]
    pub const fn extra_sgprs_for(target: AmdTarget) -> u16 {
        match target.arch() {
            AmdArch::Cdna3 | AmdArch::Cdna4 => 6,
            AmdArch::Rdna4 => 0,
        }
    }
}

/// Decoded 64-byte AMDHSA COv5 kernel descriptor (`<entry>.kd`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KernelDescriptor {
    pub group_segment_fixed_size: u32,
    pub private_segment_fixed_size: u32,
    pub kernarg_size: u32,
    pub kernel_code_entry_byte_offset: i64,
    pub compute_pgm_rsrc3: u32,
    pub compute_pgm_rsrc1: u32,
    pub compute_pgm_rsrc2: u32,
    pub kernel_code_properties: u16,
}

impl KernelDescriptor {
    /// Builds a COv5 64-byte kernel descriptor matching `AMDGPUUsage.html` and LLVM 23.1.5.
    ///
    /// # Errors
    /// Returns [`HsacoError::InvalidSpec`] if target or register counts exceed hardware limits.
    pub fn from_spec(spec: &HsacoSpec, entry_byte_offset: i64) -> Result<Self, HsacoError> {
        let res = TargetResources::for_target(spec.target, spec.sgpr_count, spec.vgpr_count, 0)?;

        let (rsrc1, rsrc3) = match spec.target.arch() {
            AmdArch::Cdna3 | AmdArch::Cdna4 => {
                // CDNA3: VGPR gran = 8 (unified arch+accum), SGPR gran = 8 (including +6 extra
                // reserved SGPRs), FLOAT_MODE = 0xf0 (RNE, denorms preserved), DX10_CLAMP = 1
                // (bit 21), IEEE_MODE = 1 (bit 23).
                let r1 = res.granulated_vgpr_count
                    | (res.granulated_sgpr_count << 6)
                    | (0xf0u32 << 12)
                    | (1 << 21)
                    | (1 << 23);
                (r1, res.accum_offset_field)
            }
            AmdArch::Rdna4 => {
                // RDNA4: VGPR gran = 8 (wave32) or 4 (wave64), SGPR gran = 0, FLOAT_MODE = 0xf0,
                // WGP_MODE = 1 (bit 29), MEM_ORDERED = 1 (bit 30), FWD_PROGRESS = 1 (bit 31).
                let r1 =
                    res.granulated_vgpr_count | (0xf0u32 << 12) | (1 << 29) | (1 << 30) | (1 << 31);
                (r1, 0)
            }
        };

        let user_sgprs: u32 = if spec.abi.enable_kernarg_ptr { 2 } else { 0 };
        let wg_id_x: u32 = if spec.abi.enable_workgroup_id_x {
            1 << 7
        } else {
            0
        };
        let rsrc2 = (user_sgprs << 1) | wg_id_x;

        let mut props: u16 = 0;
        if spec.abi.enable_kernarg_ptr {
            props |= 1 << 3; // ENABLE_SGPR_KERNARG_SEGMENT_PTR
        }
        if spec.target.arch() == AmdArch::Rdna4 && spec.target.wave_size() == 32 {
            props |= 1 << 10; // ENABLE_WAVEFRONT_SIZE32
        }

        Ok(Self {
            group_segment_fixed_size: spec.group_segment_fixed_size,
            private_segment_fixed_size: spec.private_segment_fixed_size,
            kernarg_size: spec.abi.kernarg_size,
            kernel_code_entry_byte_offset: entry_byte_offset,
            compute_pgm_rsrc3: rsrc3,
            compute_pgm_rsrc1: rsrc1,
            compute_pgm_rsrc2: rsrc2,
            kernel_code_properties: props,
        })
    }

    #[must_use]
    pub const fn enable_kernarg_ptr(&self) -> bool {
        (self.kernel_code_properties & (1 << 3)) != 0
    }

    #[must_use]
    pub const fn enable_wavefront_size32(&self) -> bool {
        (self.kernel_code_properties & (1 << 10)) != 0
    }

    #[must_use]
    pub const fn user_sgpr_count(&self) -> u8 {
        ((self.compute_pgm_rsrc2 >> 1) & 0x1f) as u8
    }

    #[must_use]
    pub const fn enable_workgroup_id_x(&self) -> bool {
        (self.compute_pgm_rsrc2 & (1 << 7)) != 0
    }

    /// CDNA3 `ACCUM_OFFSET` in registers (`((rsrc3 & 0x3f) + 1) * 4`).
    #[must_use]
    pub const fn accum_offset_regs(&self) -> u16 {
        (((self.compute_pgm_rsrc3 & 0x3f) as u16) + 1) * 4
    }

    #[must_use]
    pub fn encode(&self) -> [u8; KD_SIZE] {
        let mut out = [0u8; KD_SIZE];
        out[0..4].copy_from_slice(&self.group_segment_fixed_size.to_le_bytes());
        out[4..8].copy_from_slice(&self.private_segment_fixed_size.to_le_bytes());
        out[8..12].copy_from_slice(&self.kernarg_size.to_le_bytes());
        // [12..16] reserved0 = 0
        out[16..24].copy_from_slice(&self.kernel_code_entry_byte_offset.to_le_bytes());
        // [24..44] reserved1 = 0
        out[44..48].copy_from_slice(&self.compute_pgm_rsrc3.to_le_bytes());
        out[48..52].copy_from_slice(&self.compute_pgm_rsrc1.to_le_bytes());
        out[52..56].copy_from_slice(&self.compute_pgm_rsrc2.to_le_bytes());
        out[56..58].copy_from_slice(&self.kernel_code_properties.to_le_bytes());
        // [58..64] kernarg_preload + reserved2 = 0
        out
    }

    /// Independently decodes a 64-byte kernel descriptor, rejecting nonzero reserved bytes.
    ///
    /// # Errors
    /// Returns [`HsacoError::InvalidKernelDescriptor`] if length != 64 or reserved bytes are nonzero.
    pub fn decode(bytes: &[u8]) -> Result<Self, HsacoError> {
        if bytes.len() != KD_SIZE {
            return Err(HsacoError::InvalidKernelDescriptor(format!(
                "expected {KD_SIZE} bytes, got {}",
                bytes.len()
            )));
        }
        if bytes[12..16].iter().any(|&b| b != 0)
            || bytes[24..44].iter().any(|&b| b != 0)
            || bytes[58..64].iter().any(|&b| b != 0)
        {
            return Err(HsacoError::InvalidKernelDescriptor(
                "nonzero reserved bytes in kernel descriptor".to_owned(),
            ));
        }
        Ok(Self {
            group_segment_fixed_size: rd_u32(bytes, 0),
            private_segment_fixed_size: rd_u32(bytes, 4),
            kernarg_size: rd_u32(bytes, 8),
            kernel_code_entry_byte_offset: rd_i64(bytes, 16),
            compute_pgm_rsrc3: rd_u32(bytes, 44),
            compute_pgm_rsrc1: rd_u32(bytes, 48),
            compute_pgm_rsrc2: rd_u32(bytes, 52),
            kernel_code_properties: rd_u16(bytes, 56),
        })
    }

    /// Allocated VGPR count implied by `compute_pgm_rsrc1` using true target granularity.
    #[must_use]
    pub const fn allocated_vgprs(&self, target: AmdTarget) -> u16 {
        let gran = (self.compute_pgm_rsrc1 & 0x3f) as u16;
        (gran + 1) * TargetResources::vgpr_step(target)
    }

    /// Allocated SGPR count implied by `compute_pgm_rsrc1` (CDNA3) or fixed hardware pool (RDNA4).
    #[must_use]
    pub const fn allocated_sgprs(&self, target: AmdTarget) -> u16 {
        match target.arch() {
            AmdArch::Cdna3 | AmdArch::Cdna4 => {
                let gran = ((self.compute_pgm_rsrc1 >> 6) & 0x0f) as u16;
                (gran + 1) * 8
            }
            AmdArch::Rdna4 => 106,
        }
    }
}

/// Errors produced by HSACO emission or independent verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HsacoError {
    InvalidSpec(String),
    InvalidElfHeader(String),
    InvalidProgramHeaders(String),
    InvalidSectionHeaders(String),
    InvalidDynamicTable(String),
    InvalidSymbolTable(String),
    InvalidKernelDescriptor(String),
    InvalidMetadataNote(String),
    InvalidCode(String),
}

impl fmt::Display for HsacoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpec(s) => write!(f, "invalid HSACO spec: {s}"),
            Self::InvalidElfHeader(s) => write!(f, "invalid ELF header: {s}"),
            Self::InvalidProgramHeaders(s) => write!(f, "invalid program headers: {s}"),
            Self::InvalidSectionHeaders(s) => write!(f, "invalid section headers: {s}"),
            Self::InvalidDynamicTable(s) => write!(f, "invalid dynamic table: {s}"),
            Self::InvalidSymbolTable(s) => write!(f, "invalid symbol table: {s}"),
            Self::InvalidKernelDescriptor(s) => write!(f, "invalid kernel descriptor: {s}"),
            Self::InvalidMetadataNote(s) => write!(f, "invalid AMDGPU metadata note: {s}"),
            Self::InvalidCode(s) => write!(f, "invalid machine code: {s}"),
        }
    }
}

impl std::error::Error for HsacoError {}

/// Parsed kernel argument record extracted from `NT_AMDGPU_METADATA`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedMetadataArg {
    pub offset: u32,
    pub size: u32,
    pub value_kind: String,
    pub address_space: Option<String>,
    pub is_const: bool,
    pub type_name: String,
}

impl VerifiedMetadataArg {
    fn agrees(&self, exp: &AbiArg) -> bool {
        self.offset == exp.offset
            && self.size == exp.size
            && self.value_kind
                == if exp.is_global_buffer {
                    "global_buffer"
                } else {
                    "by_value"
                }
            && self.address_space.as_deref() == exp.is_global_buffer.then_some("global")
            && self.is_const == (exp.is_global_buffer && exp.is_const)
            && self.type_name == exp.type_name
    }
}

// The reusable ABI gives each work item one logical invocation. A pair
// in the parameter image or private spill frame does not widen the grid.
pub(crate) fn pointwise_width(i: &AmdInst, reusable: bool) -> u8 {
    use amd_isa::{SgprPair, Vgpr};
    match *i {
        AmdInst::GlobalLoadU32x2 {
            saddr: SgprPair(6),
            offset: 0,
            ..
        } if reusable => 1,
        AmdInst::GlobalStoreU32x2 {
            saddr: SgprPair(20),
            vaddr: Vgpr(8),
            offset,
            ..
        } if reusable && (0..=4088).contains(&offset) && offset % 8 == 0 => 1,
        _ => i.global_dwords(),
    }
}

/// Summary produced by independent HSACO verification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedHsacoInfo {
    pub target: AmdTarget,
    pub entry_name: String,
    pub descriptor_symbol: String,
    pub entry_vaddr: u64,
    pub descriptor_vaddr: u64,
    /// Executable `.text` file offset resolved through ELF `PT_LOAD` program headers.
    pub code_file_offset: usize,
    /// Read-only `.rodata` descriptor file offset resolved through ELF `PT_LOAD` program headers.
    pub descriptor_file_offset: usize,
    pub code_bytes: usize,
    pub decoded_insts: usize,
    pub descriptor: KernelDescriptor,
    pub metadata_sgpr_count: u16,
    pub metadata_vgpr_count: u16,
    pub metadata_agpr_count: u16,
    pub metadata_wave_size: u8,
    pub metadata_kernarg_size: u32,
    pub metadata_kernarg_align: u32,
    pub reqd_workgroup_size: [u32; 3],
    pub max_flat_workgroup_size: u32,
    pub metadata_arg_count: usize,
    pub metadata_args: Vec<VerifiedMetadataArg>,
    pub verified_wait_count: usize,
    /// Common global transfer width in the decoded instruction stream, zero if absent.
    pub global_dwords: u8,
}

fn align_up(v: usize, align: usize) -> usize {
    v.next_multiple_of(align)
}

fn elf_hash(name: &[u8]) -> u32 {
    let mut h: u32 = 0;
    for &b in name {
        h = (h << 4).wrapping_add(u32::from(b));
        let g = h & 0xf000_0000;
        if g != 0 {
            h ^= g >> 24;
        }
        h &= !g;
    }
    h
}

fn build_sysv_hash(names: &[&[u8]]) -> Vec<u8> {
    let nchain = names.len();
    let nbucket = nchain.max(1);
    let mut buckets = vec![0u32; nbucket];
    let mut chains = vec![0u32; nchain];
    // Skip index 0 (STN_UNDEF).
    for (idx, name) in names.iter().enumerate().skip(1) {
        let b = (elf_hash(name) as usize) % nbucket;
        chains[idx] = buckets[b];
        buckets[b] = idx as u32;
    }
    let mut out = Vec::with_capacity((2 + nbucket + nchain) * 4);
    out.extend_from_slice(&(nbucket as u32).to_le_bytes());
    out.extend_from_slice(&(nchain as u32).to_le_bytes());
    for b in buckets {
        out.extend_from_slice(&b.to_le_bytes());
    }
    for c in chains {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out
}

fn build_metadata_note(spec: &HsacoSpec, res: TargetResources) -> Vec<u8> {
    let kd_sym = format!("{}.kd", spec.entry_name);
    let mut args_arr = Vec::with_capacity(spec.abi.args.len());
    for a in &spec.abi.args {
        let mut entries = Vec::new();
        if a.is_global_buffer {
            entries.push((
                MpValue::Str(".address_space".to_owned()),
                MpValue::Str("global".to_owned()),
            ));
            if a.is_const {
                entries.push((MpValue::Str(".is_const".to_owned()), MpValue::Bool(true)));
            }
        }
        entries.push((
            MpValue::Str(".offset".to_owned()),
            MpValue::UInt(u64::from(a.offset)),
        ));
        entries.push((
            MpValue::Str(".size".to_owned()),
            MpValue::UInt(u64::from(a.size)),
        ));
        entries.push((
            MpValue::Str(".type_name".to_owned()),
            MpValue::Str(a.type_name.clone()),
        ));
        entries.push((
            MpValue::Str(".value_kind".to_owned()),
            MpValue::Str(if a.is_global_buffer {
                "global_buffer".to_owned()
            } else {
                "by_value".to_owned()
            }),
        ));
        args_arr.push(MpValue::Map(entries));
    }

    let mut kmap = Vec::new();
    if spec.target.arch().is_cdna() {
        kmap.push((
            MpValue::Str(".agpr_count".to_owned()),
            MpValue::UInt(u64::from(res.agpr_count)),
        ));
    }
    kmap.push((MpValue::Str(".args".to_owned()), MpValue::Array(args_arr)));
    kmap.push((
        MpValue::Str(".group_segment_fixed_size".to_owned()),
        MpValue::UInt(u64::from(spec.group_segment_fixed_size)),
    ));
    kmap.push((
        MpValue::Str(".kernarg_segment_align".to_owned()),
        MpValue::UInt(u64::from(spec.abi.kernarg_align)),
    ));
    kmap.push((
        MpValue::Str(".kernarg_segment_size".to_owned()),
        MpValue::UInt(u64::from(spec.abi.kernarg_size)),
    ));
    kmap.push((
        MpValue::Str(".max_flat_workgroup_size".to_owned()),
        MpValue::UInt(u64::from(spec.block_x)),
    ));
    kmap.push((
        MpValue::Str(".name".to_owned()),
        MpValue::Str(spec.entry_name.clone()),
    ));
    kmap.push((
        MpValue::Str(".private_segment_fixed_size".to_owned()),
        MpValue::UInt(u64::from(spec.private_segment_fixed_size)),
    ));
    kmap.push((
        MpValue::Str(".reqd_workgroup_size".to_owned()),
        MpValue::Array(vec![
            MpValue::UInt(u64::from(spec.block_x)),
            MpValue::UInt(1),
            MpValue::UInt(1),
        ]),
    ));
    kmap.push((
        MpValue::Str(".sgpr_count".to_owned()),
        MpValue::UInt(u64::from(res.metadata_sgpr_count)),
    ));
    kmap.push((
        MpValue::Str(".sgpr_spill_count".to_owned()),
        MpValue::UInt(0),
    ));
    kmap.push((MpValue::Str(".symbol".to_owned()), MpValue::Str(kd_sym)));
    kmap.push((
        MpValue::Str(".uses_dynamic_stack".to_owned()),
        MpValue::Bool(false),
    ));
    kmap.push((
        MpValue::Str(".vgpr_count".to_owned()),
        MpValue::UInt(u64::from(res.metadata_vgpr_count)),
    ));
    kmap.push((
        MpValue::Str(".vgpr_spill_count".to_owned()),
        MpValue::UInt(0),
    ));
    kmap.push((
        MpValue::Str(".wavefront_size".to_owned()),
        MpValue::UInt(u64::from(spec.target.wave_size())),
    ));
    if spec.target.arch() == AmdArch::Rdna4 {
        kmap.push((
            MpValue::Str(".workgroup_processor_mode".to_owned()),
            MpValue::UInt(1),
        ));
    }

    let root = MpValue::Map(vec![
        (
            MpValue::Str("amdhsa.kernels".to_owned()),
            MpValue::Array(vec![MpValue::Map(kmap)]),
        ),
        (
            MpValue::Str("amdhsa.target".to_owned()),
            MpValue::Str(spec.target.target_id()),
        ),
        (
            MpValue::Str("amdhsa.version".to_owned()),
            MpValue::Array(vec![MpValue::UInt(1), MpValue::UInt(2)]),
        ),
    ]);

    let mut payload = Vec::new();
    mp_encode(&root, &mut payload);

    // ELF note: n_namesz(4) + n_descsz(4) + n_type(4) + "AMDGPU\0"(7) + pad(1) + payload + pad4
    let name = b"AMDGPU\0";
    let mut note = Vec::with_capacity(12 + 8 + align_up(payload.len(), 4));
    note.extend_from_slice(&(name.len() as u32).to_le_bytes());
    note.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    note.extend_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
    note.extend_from_slice(name);
    while !note.len().is_multiple_of(4) {
        note.push(0);
    }
    note.extend_from_slice(&payload);
    while !note.len().is_multiple_of(4) {
        note.push(0);
    }
    note
}

/// Emits a self-contained ELF64 AMDHSA Code Object V5 binary and verifies it independently.
///
/// # Errors
/// Returns [`HsacoError`] if the spec is invalid or the generated ELF fails verification.
pub fn emit_hsaco(spec: &HsacoSpec) -> Result<Vec<u8>, HsacoError> {
    spec.target
        .validate()
        .map_err(|e| HsacoError::InvalidSpec(e.to_string()))?;
    if spec.entry_name.is_empty() || spec.entry_name.contains('\0') {
        return Err(HsacoError::InvalidSpec("invalid entry name".to_owned()));
    }
    if spec.code.is_empty() || !spec.code.len().is_multiple_of(4) {
        return Err(HsacoError::InvalidSpec(
            "code must be non-empty and 4-byte aligned".to_owned(),
        ));
    }
    if spec.block_x == 0
        || spec.block_x > 1024
        || !spec
            .block_x
            .is_multiple_of(u32::from(spec.target.wave_size()))
    {
        return Err(HsacoError::InvalidSpec(format!(
            "invalid block_x {} for wave_size {}",
            spec.block_x,
            spec.target.wave_size()
        )));
    }
    let res = TargetResources::for_target(spec.target, spec.sgpr_count, spec.vgpr_count, 0)?;

    let kd_name = format!("{}.kd", spec.entry_name);
    let note_bytes = build_metadata_note(spec, res);

    // Build .dynstr: \0 <entry_name> \0 <entry_name>.kd \0
    let mut dynstr = Vec::new();
    dynstr.push(0);
    let entry_name_off = dynstr.len() as u32;
    dynstr.extend_from_slice(spec.entry_name.as_bytes());
    dynstr.push(0);
    let kd_name_off = dynstr.len() as u32;
    dynstr.extend_from_slice(kd_name.as_bytes());
    dynstr.push(0);

    let hash_bytes = build_sysv_hash(&[b"", spec.entry_name.as_bytes(), kd_name.as_bytes()]);

    // Build .shstrtab
    let sec_names = [
        "",
        ".note",
        ".dynsym",
        ".hash",
        ".dynstr",
        ".rodata",
        ".text",
        ".dynamic",
        ".shstrtab",
        ".symtab",
        ".strtab",
    ];
    let mut shstrtab = Vec::new();
    let mut sh_name_offs = [0u32; 11];
    for (idx, name) in sec_names.iter().enumerate() {
        sh_name_offs[idx] = shstrtab.len() as u32;
        shstrtab.extend_from_slice(name.as_bytes());
        shstrtab.push(0);
    }

    // Layout:
    // Segment 0 (PT_LOAD R, vaddr=0, file_off=0):
    //   EHDR [0..64), PHDRs [64..64+6*56=400), .note, .dynsym, .hash, .dynstr, .rodata
    let ehdr_size = 64usize;
    let phdr_count = 6usize;
    let phdr_off = ehdr_size;
    let phdr_size = phdr_count * 56;

    let note_off = align_up(phdr_off + phdr_size, 4);
    let dynsym_off = align_up(note_off + note_bytes.len(), 8);
    let dynsym_size = 3 * 24;
    let hash_off = align_up(dynsym_off + dynsym_size, 4);
    let dynstr_off = hash_off + hash_bytes.len();
    let rodata_off = align_up(dynstr_off + dynstr.len(), KD_ALIGN);
    let rodata_vaddr = rodata_off as u64;
    let seg0_end = rodata_off + KD_SIZE;

    // Segment 1 (PT_LOAD RX, page-aligned vaddr congruence):
    let text_off = align_up(seg0_end, TEXT_ALIGN);
    let text_vaddr = (PAGE_ALIGN + text_off) as u64;
    let text_size = spec.code.len();
    let seg1_end = text_off + text_size;

    // Segment 2 (PT_LOAD RW, page-aligned vaddr congruence):
    let dynamic_off = align_up(seg1_end, 16);
    let dynamic_vaddr = (2 * PAGE_ALIGN + dynamic_off) as u64;
    let dynamic_entries: [(u64, u64); 6] = [
        (DT_SYMTAB, dynsym_off as u64),
        (DT_SYMENT, 24),
        (DT_STRTAB, dynstr_off as u64),
        (DT_STRSZ, dynstr.len() as u64),
        (DT_HASH, hash_off as u64),
        (DT_NULL, 0),
    ];
    let dynamic_size = dynamic_entries.len() * 16;

    let shstrtab_off = dynamic_off + dynamic_size;
    // ROCm 7.1 InitElf requires .strtab even with a complete dynamic symbol table.
    // Keep both non-allocated sections outside PT_LOAD so the device layout is unchanged.
    let symtab_off = align_up(shstrtab_off + shstrtab.len(), 8);
    let strtab_off = symtab_off + dynsym_size;
    let shoff = align_up(strtab_off + dynstr.len(), 8);
    let sh_count = sec_names.len();
    let total_size = shoff + sh_count * 64;

    let entry_disp = (text_vaddr as i64) - (rodata_vaddr as i64);
    let kd = KernelDescriptor::from_spec(spec, entry_disp)?;
    let kd_bytes = kd.encode();

    let mut elf = vec![0u8; total_size];

    // --- ELF64 Header ---
    elf[0..4].copy_from_slice(&ELF_MAGIC);
    elf[4] = ELFCLASS64;
    elf[5] = ELFDATA2LSB;
    elf[6] = EV_CURRENT;
    elf[7] = ELFOSABI_AMDGPU_HSA;
    elf[8] = ELFABIVERSION_AMDGPU_HSA_V5;
    wr_u16(&mut elf, 16, ET_DYN);
    wr_u16(&mut elf, 18, EM_AMDGPU);
    wr_u32(&mut elf, 20, 1); // e_version
    wr_u64(&mut elf, 24, 0); // e_entry
    wr_u64(&mut elf, 32, phdr_off as u64);
    wr_u64(&mut elf, 40, shoff as u64);
    wr_u32(&mut elf, 48, spec.target.elf_flags());
    wr_u16(&mut elf, 52, 64); // e_ehsize
    wr_u16(&mut elf, 54, 56); // e_phentsize
    wr_u16(&mut elf, 56, phdr_count as u16);
    wr_u16(&mut elf, 58, 64); // e_shentsize
    wr_u16(&mut elf, 60, sh_count as u16);
    wr_u16(&mut elf, 62, 8); // e_shstrndx = .shstrtab

    // --- Program Headers ---
    let phdrs = [
        (
            PT_PHDR,
            PF_R,
            phdr_off as u64,
            phdr_off as u64,
            phdr_size as u64,
            phdr_size as u64,
            8u64,
        ),
        (
            PT_LOAD,
            PF_R,
            0u64,
            0u64,
            seg0_end as u64,
            seg0_end as u64,
            PAGE_ALIGN as u64,
        ),
        (
            PT_LOAD,
            PF_R | PF_X,
            text_off as u64,
            text_vaddr,
            text_size as u64,
            text_size as u64,
            PAGE_ALIGN as u64,
        ),
        (
            PT_LOAD,
            PF_R | PF_W,
            dynamic_off as u64,
            dynamic_vaddr,
            dynamic_size as u64,
            dynamic_size as u64,
            PAGE_ALIGN as u64,
        ),
        (
            PT_DYNAMIC,
            PF_R | PF_W,
            dynamic_off as u64,
            dynamic_vaddr,
            dynamic_size as u64,
            dynamic_size as u64,
            8u64,
        ),
        (
            PT_NOTE,
            PF_R,
            note_off as u64,
            note_off as u64,
            note_bytes.len() as u64,
            note_bytes.len() as u64,
            4u64,
        ),
    ];
    for (i, &(p_type, p_flags, p_off, p_va, p_filesz, p_memsz, p_align)) in phdrs.iter().enumerate()
    {
        let o = phdr_off + i * 56;
        wr_u32(&mut elf, o, p_type);
        wr_u32(&mut elf, o + 4, p_flags);
        wr_u64(&mut elf, o + 8, p_off);
        wr_u64(&mut elf, o + 16, p_va);
        wr_u64(&mut elf, o + 24, p_va);
        wr_u64(&mut elf, o + 32, p_filesz);
        wr_u64(&mut elf, o + 40, p_memsz);
        wr_u64(&mut elf, o + 48, p_align);
    }

    // --- Section Payloads ---
    elf[note_off..note_off + note_bytes.len()].copy_from_slice(&note_bytes);
    // .dynsym: [0]=null, [1]=kir_main (sec 6 .text), [2]=kir_main.kd (sec 5 .rodata)
    write_sym(
        &mut elf,
        dynsym_off + 24,
        entry_name_off,
        (STB_GLOBAL << 4) | STT_FUNC,
        STV_PROTECTED,
        6,
        text_vaddr,
        text_size as u64,
    );
    write_sym(
        &mut elf,
        dynsym_off + 48,
        kd_name_off,
        (STB_GLOBAL << 4) | STT_OBJECT,
        STV_PROTECTED,
        5,
        rodata_vaddr,
        KD_SIZE as u64,
    );
    elf[hash_off..hash_off + hash_bytes.len()].copy_from_slice(&hash_bytes);
    elf[dynstr_off..dynstr_off + dynstr.len()].copy_from_slice(&dynstr);
    elf[rodata_off..rodata_off + KD_SIZE].copy_from_slice(&kd_bytes);
    elf[text_off..text_off + text_size].copy_from_slice(&spec.code);
    for (i, &(tag, val)) in dynamic_entries.iter().enumerate() {
        let o = dynamic_off + i * 16;
        wr_u64(&mut elf, o, tag);
        wr_u64(&mut elf, o + 8, val);
    }
    elf[shstrtab_off..shstrtab_off + shstrtab.len()].copy_from_slice(&shstrtab);

    elf.copy_within(dynsym_off..dynsym_off + dynsym_size, symtab_off);
    elf[strtab_off..strtab_off + dynstr.len()].copy_from_slice(&dynstr);

    // --- Section Headers ---
    struct ShdrRow {
        name: u32,
        ty: u32,
        flags: u64,
        addr: u64,
        off: u64,
        size: u64,
        link: u32,
        info: u32,
        align: u64,
        entsize: u64,
    }
    let shdrs = [
        ShdrRow {
            name: sh_name_offs[0],
            ty: SHT_NULL,
            flags: 0,
            addr: 0,
            off: 0,
            size: 0,
            link: 0,
            info: 0,
            align: 0,
            entsize: 0,
        },
        ShdrRow {
            name: sh_name_offs[1],
            ty: SHT_NOTE,
            flags: SHF_ALLOC,
            addr: note_off as u64,
            off: note_off as u64,
            size: note_bytes.len() as u64,
            link: 0,
            info: 0,
            align: 4,
            entsize: 0,
        },
        ShdrRow {
            name: sh_name_offs[2],
            ty: SHT_DYNSYM,
            flags: SHF_ALLOC,
            addr: dynsym_off as u64,
            off: dynsym_off as u64,
            size: dynsym_size as u64,
            link: 4, // .dynstr
            info: 1, // first non-local symbol
            align: 8,
            entsize: 24,
        },
        ShdrRow {
            name: sh_name_offs[3],
            ty: SHT_HASH,
            flags: SHF_ALLOC,
            addr: hash_off as u64,
            off: hash_off as u64,
            size: hash_bytes.len() as u64,
            link: 2, // .dynsym
            info: 0,
            align: 4,
            entsize: 4,
        },
        ShdrRow {
            name: sh_name_offs[4],
            ty: SHT_STRTAB,
            flags: SHF_ALLOC,
            addr: dynstr_off as u64,
            off: dynstr_off as u64,
            size: dynstr.len() as u64,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
        },
        ShdrRow {
            name: sh_name_offs[5],
            ty: SHT_PROGBITS,
            flags: SHF_ALLOC,
            addr: rodata_vaddr,
            off: rodata_off as u64,
            size: KD_SIZE as u64,
            link: 0,
            info: 0,
            align: KD_ALIGN as u64,
            entsize: 0,
        },
        ShdrRow {
            name: sh_name_offs[6],
            ty: SHT_PROGBITS,
            flags: SHF_ALLOC | SHF_EXECINSTR,
            addr: text_vaddr,
            off: text_off as u64,
            size: text_size as u64,
            link: 0,
            info: 0,
            align: TEXT_ALIGN as u64,
            entsize: 0,
        },
        ShdrRow {
            name: sh_name_offs[7],
            ty: SHT_DYNAMIC,
            flags: SHF_ALLOC | SHF_WRITE,
            addr: dynamic_vaddr,
            off: dynamic_off as u64,
            size: dynamic_size as u64,
            link: 4, // .dynstr
            info: 0,
            align: 8,
            entsize: 16,
        },
        ShdrRow {
            name: sh_name_offs[8],
            ty: SHT_STRTAB,
            flags: 0,
            addr: 0,
            off: shstrtab_off as u64,
            size: shstrtab.len() as u64,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
        },
        ShdrRow {
            name: sh_name_offs[9],
            ty: SHT_SYMTAB,
            flags: 0,
            addr: 0,
            off: symtab_off as u64,
            size: dynsym_size as u64,
            link: 10, // .strtab
            info: 1,
            align: 8,
            entsize: 24,
        },
        ShdrRow {
            name: sh_name_offs[10],
            ty: SHT_STRTAB,
            flags: 0,
            addr: 0,
            off: strtab_off as u64,
            size: dynstr.len() as u64,
            link: 0,
            info: 0,
            align: 1,
            entsize: 0,
        },
    ];
    for (i, s) in shdrs.iter().enumerate() {
        let o = shoff + i * 64;
        wr_u32(&mut elf, o, s.name);
        wr_u32(&mut elf, o + 4, s.ty);
        wr_u64(&mut elf, o + 8, s.flags);
        wr_u64(&mut elf, o + 16, s.addr);
        wr_u64(&mut elf, o + 24, s.off);
        wr_u64(&mut elf, o + 32, s.size);
        wr_u32(&mut elf, o + 40, s.link);
        wr_u32(&mut elf, o + 44, s.info);
        wr_u64(&mut elf, o + 48, s.align);
        wr_u64(&mut elf, o + 56, s.entsize);
    }

    // Independently verify every byte we just emitted before returning.
    verify_hsaco(&elf, spec.target)?;
    Ok(elf)
}

#[allow(clippy::too_many_arguments)]
fn write_sym(
    buf: &mut [u8],
    off: usize,
    st_name: u32,
    st_info: u8,
    st_other: u8,
    st_shndx: u16,
    st_value: u64,
    st_size: u64,
) {
    wr_u32(buf, off, st_name);
    buf[off + 4] = st_info;
    buf[off + 5] = st_other;
    wr_u16(buf, off + 6, st_shndx);
    wr_u64(buf, off + 8, st_value);
    wr_u64(buf, off + 16, st_size);
}

#[derive(Clone, Copy)]
struct SecHdr {
    name_off: u32,
    sh_type: u32,
    flags: u64,
    addr: u64,
    offset: u64,
    size: u64,
    link: u32,
    entsize: u64,
}

#[derive(Clone, Copy)]
struct LoadSeg {
    flags: u32,
    offset: usize,
    vaddr: u64,
    filesz: usize,
    memsz: usize,
}

fn resolve_vaddr_in_load_segs(
    segs: &[LoadSeg],
    vaddr: u64,
    len: usize,
    req_flags: u32,
    forbid_flags: u32,
    label: &str,
) -> Result<usize, HsacoError> {
    let end_va = vaddr.checked_add(len as u64).ok_or_else(|| {
        HsacoError::InvalidProgramHeaders(format!("{label}: virtual address range overflow"))
    })?;
    for seg in segs {
        let Some(seg_file_end) = seg.vaddr.checked_add(seg.filesz as u64) else {
            continue;
        };
        if vaddr >= seg.vaddr && end_va <= seg_file_end {
            if (seg.flags & req_flags) != req_flags {
                return Err(HsacoError::InvalidProgramHeaders(format!(
                    "{label}: mapped PT_LOAD flags {:#x} lack required {req_flags:#x}",
                    seg.flags
                )));
            }
            if (seg.flags & forbid_flags) != 0 {
                return Err(HsacoError::InvalidProgramHeaders(format!(
                    "{label}: mapped PT_LOAD flags {:#x} include forbidden {forbid_flags:#x}",
                    seg.flags
                )));
            }
            let rel = (vaddr - seg.vaddr) as usize;
            return seg.offset.checked_add(rel).ok_or_else(|| {
                HsacoError::InvalidProgramHeaders(format!("{label}: file offset overflow"))
            });
        }
    }
    Err(HsacoError::InvalidProgramHeaders(format!(
        "{label}: virtual range [{vaddr:#x}..{end_va:#x}) is not mapped by any PT_LOAD segment"
    )))
}

fn parse_metadata_args(
    raw_args: &[MpValue],
    kernarg_size: u32,
    kernarg_align: u32,
) -> Result<Vec<VerifiedMetadataArg>, HsacoError> {
    let mut parsed = Vec::with_capacity(raw_args.len());
    let mut intervals: Vec<(u32, u32)> = Vec::with_capacity(raw_args.len());
    let mut max_req_align: u32 = 4;

    for (idx, item) in raw_args.iter().enumerate() {
        let offset_u64 = item
            .map_get(".offset")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote(format!(".args[{idx}] missing .offset"))
            })?;
        let size_u64 = item
            .map_get(".size")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote(format!(".args[{idx}] missing .size"))
            })?;
        let offset = u32::try_from(offset_u64).map_err(|_| {
            HsacoError::InvalidMetadataNote(format!(".args[{idx}] .offset overflow"))
        })?;
        let size = u32::try_from(size_u64)
            .map_err(|_| HsacoError::InvalidMetadataNote(format!(".args[{idx}] .size overflow")))?;
        if size == 0 {
            return Err(HsacoError::InvalidMetadataNote(format!(
                ".args[{idx}] must have nonzero .size"
            )));
        }
        let end = offset.checked_add(size).ok_or_else(|| {
            HsacoError::InvalidMetadataNote(format!(".args[{idx}] offset+size overflow"))
        })?;
        if end > kernarg_size {
            return Err(HsacoError::InvalidMetadataNote(format!(
                ".args[{idx}] [{offset}..{end}) exceeds .kernarg_segment_size {kernarg_size}"
            )));
        }
        let value_kind = item
            .map_get(".value_kind")
            .and_then(MpValue::as_str)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote(format!(".args[{idx}] missing .value_kind"))
            })?
            .to_owned();
        let address_space = item
            .map_get(".address_space")
            .and_then(MpValue::as_str)
            .map(ToOwned::to_owned);
        let is_const = item
            .map_get(".is_const")
            .and_then(|v| match v {
                MpValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or(false);
        let type_name = item
            .map_get(".type_name")
            .and_then(MpValue::as_str)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote(format!(".args[{idx}] missing .type_name"))
            })?
            .to_owned();
        if type_name.is_empty() {
            return Err(HsacoError::InvalidMetadataNote(format!(
                ".args[{idx}] has empty .type_name"
            )));
        }
        let req_align = match value_kind.as_str() {
            "global_buffer" => {
                if size != 8 {
                    return Err(HsacoError::InvalidMetadataNote(format!(
                        ".args[{idx}] global_buffer must have size 8, got {size}"
                    )));
                }
                if address_space.as_deref() != Some("global") {
                    return Err(HsacoError::InvalidMetadataNote(format!(
                        ".args[{idx}] global_buffer must declare .address_space == \"global\""
                    )));
                }
                8u32
            }
            "by_value" => {
                if address_space.is_some() {
                    return Err(HsacoError::InvalidMetadataNote(format!(
                        ".args[{idx}] by_value argument must not declare .address_space"
                    )));
                }
                size.min(8).next_power_of_two()
            }
            other => {
                return Err(HsacoError::InvalidMetadataNote(format!(
                    ".args[{idx}] unsupported .value_kind `{other}`"
                )));
            }
        };
        if !offset.is_multiple_of(req_align) {
            return Err(HsacoError::InvalidMetadataNote(format!(
                ".args[{idx}] offset {offset} is not aligned to {req_align}"
            )));
        }
        max_req_align = max_req_align.max(req_align);

        // Reject overlapping argument byte ranges.
        for &(prev_start, prev_end) in &intervals {
            if offset < prev_end && prev_start < end {
                return Err(HsacoError::InvalidMetadataNote(format!(
                    ".args[{idx}] [{offset}..{end}) overlaps another argument [{prev_start}..{prev_end})"
                )));
            }
        }
        intervals.push((offset, end));
        parsed.push(VerifiedMetadataArg {
            offset,
            size,
            value_kind,
            address_space,
            is_const,
            type_name,
        });
    }

    if kernarg_align < max_req_align {
        return Err(HsacoError::InvalidMetadataNote(format!(
            ".kernarg_segment_align {kernarg_align} smaller than required argument alignment {max_req_align}"
        )));
    }
    if kernarg_size > 0 && !kernarg_size.is_multiple_of(kernarg_align) {
        return Err(HsacoError::InvalidMetadataNote(format!(
            ".kernarg_segment_size {kernarg_size} is not a multiple of .kernarg_segment_align {kernarg_align}"
        )));
    }
    Ok(parsed)
}

fn has_tile_split(insts: &[AmdInst], scaled_tile: bool, expected_target: AmdTarget) -> bool {
    use amd_isa::AmdInst as I;
    // The tiled variant splits workgroup_id_x into 8 columns and
    // 8 rows. Only its scalar-word transfer ABI consumes this SGPR.
    let split = |row: u8, col: u8| {
        insts.windows(3).any(|w| {
            w == [
                I::VMovB32 {
                    dst: amd_isa::Vgpr(row),
                    src: amd_isa::VecSrc::Scalar(amd_isa::ScalarSrc::Sgpr(amd_isa::Sgpr(2))),
                },
                crate::matrix::mask(col, row, 7),
                crate::matrix::shr(row, row, 3),
            ]
        })
    };
    // Only the gfx950 runtime-scaled ABI may place the split in
    // v6:v7. Both layouts retain the scalar transfer checks below.
    split(26, 27) || (scaled_tile && expected_target == AmdTarget::mi350x() && split(6, 7))
}

#[test]
fn compact_tile_split_requires_runtime_scales_and_mi350x() {
    use amd_isa::{ScalarSrc, Sgpr, VecSrc, Vgpr};
    let split = |row, col| {
        [
            AmdInst::VMovB32 {
                dst: Vgpr(row),
                src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(2))),
            },
            crate::matrix::mask(col, row, 7),
            crate::matrix::shr(row, row, 3),
        ]
    };
    let mut compact = split(6, 7);
    let target = AmdTarget::mi350x();
    assert!(has_tile_split(&compact, true, target));
    assert!(!has_tile_split(&compact, false, target));
    assert!(!has_tile_split(&compact, true, AmdTarget::mi300x()));
    assert!(!has_tile_split(&split(6, 27), true, target));
    compact[1] = crate::matrix::mask(7, 6, 3);
    assert!(!has_tile_split(&compact, true, target));
    assert!(has_tile_split(&split(26, 27), false, AmdTarget::mi300x()));
}

/// Independently parses and verifies an ELF64 AMDHSA COv5 HSACO binary against `expected_target`.
///
/// Checks target legality, ELF header & canonical target `e_flags`, `PT_LOAD` segment bounds,
/// page congruence, non-overlapping VA ranges, PHDR-to-file resolution for `.text`, `.rodata`,
/// `.note`, and dynamic tables, `.hash` symbol discovery, 64-byte `.kd` kernel descriptor,
/// MessagePack 1.2 `NT_AMDGPU_METADATA` (including target-ID features, argument layout, workgroup
/// shape, and target resource granularities), straight-line single-exit `.text` instruction
/// decoding, register high-water marks, and full physical hazard/wait-state verification.
///
/// # Errors
/// Returns a specific [`HsacoError`] on the first invariant violation.
pub fn verify_hsaco(
    bytes: &[u8],
    expected_target: AmdTarget,
) -> Result<VerifiedHsacoInfo, HsacoError> {
    expected_target
        .validate()
        .map_err(|e| HsacoError::InvalidSpec(e.to_string()))?;
    if bytes.len() < 64 {
        return Err(HsacoError::InvalidElfHeader(
            "file shorter than 64 bytes".to_owned(),
        ));
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(HsacoError::InvalidElfHeader("bad ELF magic".to_owned()));
    }
    if bytes[4] != ELFCLASS64 || bytes[5] != ELFDATA2LSB || bytes[6] != EV_CURRENT {
        return Err(HsacoError::InvalidElfHeader(
            "expected ELF64 little-endian version 1".to_owned(),
        ));
    }
    if bytes[7] != ELFOSABI_AMDGPU_HSA {
        return Err(HsacoError::InvalidElfHeader(format!(
            "expected EI_OSABI=64 (AMDGPU HSA), got {}",
            bytes[7]
        )));
    }
    if bytes[8] != ELFABIVERSION_AMDGPU_HSA_V5 {
        return Err(HsacoError::InvalidElfHeader(format!(
            "expected EI_ABIVERSION=3 (COv5), got {}",
            bytes[8]
        )));
    }
    let e_type = rd_u16(bytes, 16);
    if e_type != ET_DYN {
        return Err(HsacoError::InvalidElfHeader(format!(
            "expected ET_DYN (3), got {e_type}"
        )));
    }
    let e_machine = rd_u16(bytes, 18);
    if e_machine != EM_AMDGPU {
        return Err(HsacoError::InvalidElfHeader(format!(
            "expected EM_AMDGPU (224), got {e_machine}"
        )));
    }
    let e_flags = rd_u32(bytes, 48);
    if (e_flags & EF_AMDGPU_MACH_MASK) != expected_target.arch().elf_mach() {
        return Err(HsacoError::InvalidElfHeader(format!(
            "e_flags processor {:#x} does not match expected {:#x}",
            e_flags & EF_AMDGPU_MACH_MASK,
            expected_target.arch().elf_mach()
        )));
    }
    if e_flags != expected_target.elf_flags() {
        return Err(HsacoError::InvalidElfHeader(format!(
            "e_flags {e_flags:#x} does not match target features {:#x}",
            expected_target.elf_flags()
        )));
    }

    let phoff = rd_u64(bytes, 32) as usize;
    let shoff = rd_u64(bytes, 40) as usize;
    let phentsize = usize::from(rd_u16(bytes, 54));
    let phnum = usize::from(rd_u16(bytes, 56));
    let shentsize = usize::from(rd_u16(bytes, 58));
    let shnum = usize::from(rd_u16(bytes, 60));
    let shstrndx = usize::from(rd_u16(bytes, 62));

    if phentsize != 56 || phnum == 0 {
        return Err(HsacoError::InvalidProgramHeaders(
            "invalid program header entry size or count".to_owned(),
        ));
    }
    let ph_end = phoff
        .checked_add(phnum * 56)
        .ok_or_else(|| HsacoError::InvalidProgramHeaders("phdr overflow".to_owned()))?;
    if ph_end > bytes.len() {
        return Err(HsacoError::InvalidProgramHeaders(
            "program headers extend past EOF".to_owned(),
        ));
    }

    // Verify program headers: collect all PT_LOAD segments, check bounds, congruence, non-overlap.
    let mut load_segs: Vec<LoadSeg> = Vec::new();
    let mut dynamic_seg: Option<(usize, u64, usize)> = None;
    let mut note_seg: Option<(usize, u64, usize)> = None;
    for i in 0..phnum {
        let o = phoff + i * 56;
        let p_type = rd_u32(bytes, o);
        let p_flags = rd_u32(bytes, o + 4);
        let p_off = rd_u64(bytes, o + 8) as usize;
        let p_va = rd_u64(bytes, o + 16);
        let p_filesz = rd_u64(bytes, o + 32) as usize;
        let p_memsz = rd_u64(bytes, o + 40) as usize;
        let p_align = rd_u64(bytes, o + 48);
        if p_filesz > p_memsz {
            return Err(HsacoError::InvalidProgramHeaders(format!(
                "phdr {i}: filesz > memsz"
            )));
        }
        let seg_end = p_off
            .checked_add(p_filesz)
            .ok_or_else(|| HsacoError::InvalidProgramHeaders("segment overflow".to_owned()))?;
        if seg_end > bytes.len() {
            return Err(HsacoError::InvalidProgramHeaders(format!(
                "phdr {i} extends past EOF"
            )));
        }
        if p_type == PT_LOAD {
            if p_align == 0 || !p_align.is_power_of_two() {
                return Err(HsacoError::InvalidProgramHeaders(
                    "PT_LOAD alignment must be power of two".to_owned(),
                ));
            }
            if (p_off as u64) % p_align != p_va % p_align {
                return Err(HsacoError::InvalidProgramHeaders(format!(
                    "phdr {i}: p_offset and p_vaddr not congruent mod p_align"
                )));
            }
            let va_end = p_va.checked_add(p_memsz as u64).ok_or_else(|| {
                HsacoError::InvalidProgramHeaders(format!("phdr {i}: vaddr+memsz overflow"))
            })?;
            for prev in &load_segs {
                let prev_end = prev.vaddr.saturating_add(prev.memsz as u64);
                if p_va < prev_end && prev.vaddr < va_end {
                    return Err(HsacoError::InvalidProgramHeaders(format!(
                        "phdr {i}: overlapping PT_LOAD virtual address ranges"
                    )));
                }
            }
            load_segs.push(LoadSeg {
                flags: p_flags,
                offset: p_off,
                vaddr: p_va,
                filesz: p_filesz,
                memsz: p_memsz,
            });
        } else if p_type == PT_DYNAMIC {
            dynamic_seg = Some((p_off, p_va, p_filesz));
        } else if p_type == PT_NOTE {
            note_seg = Some((p_off, p_va, p_filesz));
        }
    }
    if !load_segs
        .iter()
        .any(|s| (s.flags & (PF_R | PF_X)) == (PF_R | PF_X))
        || dynamic_seg.is_none()
        || note_seg.is_none()
    {
        return Err(HsacoError::InvalidProgramHeaders(
            "missing required PT_LOAD(RX), PT_DYNAMIC, or PT_NOTE".to_owned(),
        ));
    }

    // Parse and bounds-check section headers.
    if shentsize != 64 || shnum < 2 || shstrndx >= shnum {
        return Err(HsacoError::InvalidSectionHeaders(
            "invalid section header table geometry".to_owned(),
        ));
    }
    let sh_end = shoff
        .checked_add(shnum * 64)
        .ok_or_else(|| HsacoError::InvalidSectionHeaders("shdr overflow".to_owned()))?;
    if sh_end > bytes.len() {
        return Err(HsacoError::InvalidSectionHeaders(
            "section headers extend past EOF".to_owned(),
        ));
    }
    let mut secs = Vec::with_capacity(shnum);
    for i in 0..shnum {
        let o = shoff + i * 64;
        let s = SecHdr {
            name_off: rd_u32(bytes, o),
            sh_type: rd_u32(bytes, o + 4),
            flags: rd_u64(bytes, o + 8),
            addr: rd_u64(bytes, o + 16),
            offset: rd_u64(bytes, o + 24),
            size: rd_u64(bytes, o + 32),
            link: rd_u32(bytes, o + 40),
            entsize: rd_u64(bytes, o + 56),
        };
        if s.sh_type != SHT_NULL {
            let end = (s.offset as usize)
                .checked_add(s.size as usize)
                .ok_or_else(|| HsacoError::InvalidSectionHeaders("section overflow".to_owned()))?;
            if end > bytes.len() {
                return Err(HsacoError::InvalidSectionHeaders(format!(
                    "section {i} extends past EOF"
                )));
            }
            // Reject relocations (SHT_REL=9, SHT_RELA=4) to enforce zero unresolved relocations.
            if s.sh_type == 4 || s.sh_type == 9 {
                return Err(HsacoError::InvalidSectionHeaders(
                    "unresolved relocation section forbidden in standalone HSACO".to_owned(),
                ));
            }
        }
        secs.push(s);
    }

    let shstr_sec = secs[shstrndx];
    let shstr = &bytes[shstr_sec.offset as usize..(shstr_sec.offset + shstr_sec.size) as usize];
    let find_sec = |target_name: &str| -> Result<(usize, SecHdr), HsacoError> {
        for (idx, s) in secs.iter().enumerate() {
            if read_cstr(shstr, s.name_off as usize) == Some(target_name) {
                return Ok((idx, *s));
            }
        }
        Err(HsacoError::InvalidSectionHeaders(format!(
            "missing required section `{target_name}`"
        )))
    };

    let (_, note_sec) = find_sec(".note")?;
    let (_, dynsym_sec) = find_sec(".dynsym")?;
    let (_, hash_sec) = find_sec(".hash")?;
    let (_, dynstr_sec) = find_sec(".dynstr")?;
    let (rodata_idx, rodata_sec) = find_sec(".rodata")?;
    let (text_idx, text_sec) = find_sec(".text")?;
    let (_, dynamic_sec) = find_sec(".dynamic")?;

    // Verify dynamic tables map through PT_LOAD and agree with PT_DYNAMIC & section headers.
    let (dyn_seg_off, dyn_seg_va, dyn_seg_sz) = dynamic_seg
        .ok_or_else(|| HsacoError::InvalidDynamicTable("missing PT_DYNAMIC".to_owned()))?;
    if dyn_seg_off != dynamic_sec.offset as usize
        || dyn_seg_va != dynamic_sec.addr
        || dyn_seg_sz != dynamic_sec.size as usize
    {
        return Err(HsacoError::InvalidDynamicTable(
            "PT_DYNAMIC disagrees with .dynamic section".to_owned(),
        ));
    }
    let dyn_mapped_off = resolve_vaddr_in_load_segs(
        &load_segs,
        dynamic_sec.addr,
        dynamic_sec.size as usize,
        PF_R,
        PF_X,
        ".dynamic",
    )?;
    if dyn_mapped_off != dynamic_sec.offset as usize {
        return Err(HsacoError::InvalidDynamicTable(
            ".dynamic PT_LOAD mapping disagrees with section offset".to_owned(),
        ));
    }

    // Check .dynamic points to .dynsym, .dynstr, .hash and each is mapped by PT_LOAD.
    if dynamic_sec.sh_type != SHT_DYNAMIC || !dynamic_sec.size.is_multiple_of(16) {
        return Err(HsacoError::InvalidDynamicTable(
            "malformed .dynamic section".to_owned(),
        ));
    }
    let dyn_bytes =
        &bytes[dynamic_sec.offset as usize..(dynamic_sec.offset + dynamic_sec.size) as usize];
    let mut dt_symtab = None;
    let mut dt_strtab = None;
    let mut dt_hash = None;
    let mut dt_null = false;
    let (dyn_chunks, _) = dyn_bytes.as_chunks::<16>();
    for chunk in dyn_chunks {
        let tag = rd_u64(chunk, 0);
        let val = rd_u64(chunk, 8);
        match tag {
            DT_SYMTAB => dt_symtab = Some(val),
            DT_STRTAB => dt_strtab = Some(val),
            DT_HASH => dt_hash = Some(val),
            DT_NULL => {
                dt_null = true;
                break;
            }
            _ => {}
        }
    }
    if !dt_null
        || dt_symtab != Some(dynsym_sec.addr)
        || dt_strtab != Some(dynstr_sec.addr)
        || dt_hash != Some(hash_sec.addr)
    {
        return Err(HsacoError::InvalidDynamicTable(
            ".dynamic entries do not match .dynsym/.dynstr/.hash or lack DT_NULL".to_owned(),
        ));
    }
    for (label, sec) in [
        (".dynsym", dynsym_sec),
        (".dynstr", dynstr_sec),
        (".hash", hash_sec),
    ] {
        let mapped = resolve_vaddr_in_load_segs(
            &load_segs,
            sec.addr,
            sec.size as usize,
            PF_R,
            PF_W | PF_X,
            label,
        )?;
        if mapped != sec.offset as usize {
            return Err(HsacoError::InvalidProgramHeaders(format!(
                "{label}: PT_LOAD file offset {mapped:#x} != section offset {:#x}",
                sec.offset
            )));
        }
    }

    // Parse .note via PT_LOAD + PT_NOTE and verify AMDGPU MessagePack 1.2 metadata.
    let (note_seg_off, note_seg_va, note_seg_sz) =
        note_seg.ok_or_else(|| HsacoError::InvalidMetadataNote("missing PT_NOTE".to_owned()))?;
    if note_seg_off != note_sec.offset as usize
        || note_seg_va != note_sec.addr
        || note_seg_sz != note_sec.size as usize
    {
        return Err(HsacoError::InvalidMetadataNote(
            "PT_NOTE does not match .note section".to_owned(),
        ));
    }
    let note_mapped = resolve_vaddr_in_load_segs(
        &load_segs,
        note_sec.addr,
        note_sec.size as usize,
        PF_R,
        PF_W | PF_X,
        ".note",
    )?;
    if note_mapped != note_seg_off {
        return Err(HsacoError::InvalidMetadataNote(
            ".note PT_LOAD mapping disagrees with PT_NOTE offset".to_owned(),
        ));
    }
    let note_slice = &bytes[note_seg_off..note_seg_off + note_seg_sz];
    if note_slice.len() < 12 {
        return Err(HsacoError::InvalidMetadataNote(
            "truncated note header".to_owned(),
        ));
    }
    let n_namesz = rd_u32(note_slice, 0) as usize;
    let n_descsz = rd_u32(note_slice, 4) as usize;
    let n_type = rd_u32(note_slice, 8);
    if n_type != NT_AMDGPU_METADATA {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "expected NT_AMDGPU_METADATA (32), got {n_type}"
        )));
    }
    let name_end = align_up(12 + n_namesz, 4);
    let desc_end = name_end + n_descsz;
    if desc_end > note_slice.len() || &note_slice[12..12 + n_namesz] != b"AMDGPU\0" {
        return Err(HsacoError::InvalidMetadataNote(
            "invalid note owner or descriptor bounds".to_owned(),
        ));
    }
    let mp = decode_exact(&note_slice[name_end..desc_end])
        .map_err(|e| HsacoError::InvalidMetadataNote(e.to_string()))?;

    let ver = mp
        .map_get("amdhsa.version")
        .and_then(MpValue::as_array)
        .ok_or_else(|| HsacoError::InvalidMetadataNote("missing amdhsa.version".to_owned()))?;
    if ver.len() != 2 || ver[0].as_u64() != Some(1) || ver[1].as_u64() != Some(2) {
        return Err(HsacoError::InvalidMetadataNote(
            "expected amdhsa.version == [1, 2]".to_owned(),
        ));
    }
    let meta_target = mp
        .map_get("amdhsa.target")
        .and_then(MpValue::as_str)
        .ok_or_else(|| HsacoError::InvalidMetadataNote("missing amdhsa.target".to_owned()))?;
    let expected_target_id = expected_target.target_id();
    if meta_target != expected_target_id {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "amdhsa.target `{meta_target}` does not match canonical target ID `{expected_target_id}`"
        )));
    }
    let kernels = mp
        .map_get("amdhsa.kernels")
        .and_then(MpValue::as_array)
        .ok_or_else(|| HsacoError::InvalidMetadataNote("missing amdhsa.kernels".to_owned()))?;
    if kernels.len() != 1 {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "expected 1 kernel in metadata, got {}",
            kernels.len()
        )));
    }
    let kmeta = &kernels[0];
    let entry_name = kmeta
        .map_get(".name")
        .and_then(MpValue::as_str)
        .ok_or_else(|| HsacoError::InvalidMetadataNote("missing .name".to_owned()))?
        .to_owned();
    let kd_sym_name = kmeta
        .map_get(".symbol")
        .and_then(MpValue::as_str)
        .ok_or_else(|| HsacoError::InvalidMetadataNote("missing .symbol".to_owned()))?
        .to_owned();
    if kd_sym_name != format!("{entry_name}.kd") {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "metadata .symbol `{kd_sym_name}` must equal `{entry_name}.kd`"
        )));
    }
    let meta_wave = kmeta
        .map_get(".wavefront_size")
        .and_then(MpValue::as_u64)
        .ok_or_else(|| HsacoError::InvalidMetadataNote("missing .wavefront_size".to_owned()))?;
    if meta_wave != u64::from(expected_target.wave_size()) {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "metadata .wavefront_size {meta_wave} != target wave_size {}",
            expected_target.wave_size()
        )));
    }
    let meta_kernarg = u32::try_from(
        kmeta
            .map_get(".kernarg_segment_size")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote("missing .kernarg_segment_size".to_owned())
            })?,
    )
    .map_err(|_| HsacoError::InvalidMetadataNote(".kernarg_segment_size overflow".to_owned()))?;
    let meta_kernarg_align = u32::try_from(
        kmeta
            .map_get(".kernarg_segment_align")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote("missing .kernarg_segment_align".to_owned())
            })?,
    )
    .map_err(|_| HsacoError::InvalidMetadataNote(".kernarg_segment_align overflow".to_owned()))?;
    if meta_kernarg_align < 4 || !meta_kernarg_align.is_power_of_two() {
        return Err(HsacoError::InvalidMetadataNote(format!(
            ".kernarg_segment_align {meta_kernarg_align} must be a power of two >= 4"
        )));
    }

    let meta_reqd_arr = kmeta
        .map_get(".reqd_workgroup_size")
        .and_then(MpValue::as_array)
        .ok_or_else(|| {
            HsacoError::InvalidMetadataNote("missing .reqd_workgroup_size".to_owned())
        })?;
    if meta_reqd_arr.len() != 3 {
        return Err(HsacoError::InvalidMetadataNote(
            ".reqd_workgroup_size must have 3 elements".to_owned(),
        ));
    }
    let reqd_x = u32::try_from(meta_reqd_arr[0].as_u64().ok_or_else(|| {
        HsacoError::InvalidMetadataNote("invalid .reqd_workgroup_size[0]".to_owned())
    })?)
    .map_err(|_| HsacoError::InvalidMetadataNote(".reqd_workgroup_size[0] overflow".to_owned()))?;
    let reqd_y = u32::try_from(meta_reqd_arr[1].as_u64().ok_or_else(|| {
        HsacoError::InvalidMetadataNote("invalid .reqd_workgroup_size[1]".to_owned())
    })?)
    .map_err(|_| HsacoError::InvalidMetadataNote(".reqd_workgroup_size[1] overflow".to_owned()))?;
    let reqd_z = u32::try_from(meta_reqd_arr[2].as_u64().ok_or_else(|| {
        HsacoError::InvalidMetadataNote("invalid .reqd_workgroup_size[2]".to_owned())
    })?)
    .map_err(|_| HsacoError::InvalidMetadataNote(".reqd_workgroup_size[2] overflow".to_owned()))?;
    if reqd_x == 0
        || reqd_x > 1024
        || reqd_y != 1
        || reqd_z != 1
        || !reqd_x.is_multiple_of(u32::from(expected_target.wave_size()))
    {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "invalid .reqd_workgroup_size [{reqd_x}, {reqd_y}, {reqd_z}] for wave_size {}",
            expected_target.wave_size()
        )));
    }
    let max_flat_wg = u32::try_from(
        kmeta
            .map_get(".max_flat_workgroup_size")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote("missing .max_flat_workgroup_size".to_owned())
            })?,
    )
    .map_err(|_| HsacoError::InvalidMetadataNote(".max_flat_workgroup_size overflow".to_owned()))?;
    if max_flat_wg != reqd_x {
        return Err(HsacoError::InvalidMetadataNote(format!(
            ".max_flat_workgroup_size {max_flat_wg} disagrees with .reqd_workgroup_size[0] {reqd_x}"
        )));
    }

    let meta_lds = u32::try_from(
        kmeta
            .map_get(".group_segment_fixed_size")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote("missing .group_segment_fixed_size".to_owned())
            })?,
    )
    .map_err(|_| {
        HsacoError::InvalidMetadataNote(".group_segment_fixed_size overflow".to_owned())
    })?;
    let meta_priv = u32::try_from(
        kmeta
            .map_get(".private_segment_fixed_size")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| {
                HsacoError::InvalidMetadataNote("missing .private_segment_fixed_size".to_owned())
            })?,
    )
    .map_err(|_| {
        HsacoError::InvalidMetadataNote(".private_segment_fixed_size overflow".to_owned())
    })?;
    let meta_sgprs = u16::try_from(
        kmeta
            .map_get(".sgpr_count")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| HsacoError::InvalidMetadataNote("missing .sgpr_count".to_owned()))?,
    )
    .map_err(|_| HsacoError::InvalidMetadataNote(".sgpr_count overflow".to_owned()))?;
    let meta_vgprs = u16::try_from(
        kmeta
            .map_get(".vgpr_count")
            .and_then(MpValue::as_u64)
            .ok_or_else(|| HsacoError::InvalidMetadataNote("missing .vgpr_count".to_owned()))?,
    )
    .map_err(|_| HsacoError::InvalidMetadataNote(".vgpr_count overflow".to_owned()))?;
    let meta_agprs = if expected_target.arch().is_cdna() {
        u16::try_from(
            kmeta
                .map_get(".agpr_count")
                .and_then(MpValue::as_u64)
                .ok_or_else(|| {
                    HsacoError::InvalidMetadataNote("missing .agpr_count on CDNA3".to_owned())
                })?,
        )
        .map_err(|_| HsacoError::InvalidMetadataNote(".agpr_count overflow".to_owned()))?
    } else {
        0
    };
    let meta_args_raw = kmeta
        .map_get(".args")
        .and_then(MpValue::as_array)
        .ok_or_else(|| HsacoError::InvalidMetadataNote("missing .args".to_owned()))?;
    let meta_args = parse_metadata_args(meta_args_raw, meta_kernarg, meta_kernarg_align)?;

    // Verify .dynsym + .hash symbol discovery and absence of undefined externals.
    if dynsym_sec.entsize != 24 || !dynsym_sec.size.is_multiple_of(24) || dynsym_sec.link != 4 {
        return Err(HsacoError::InvalidSymbolTable(
            "malformed .dynsym section".to_owned(),
        ));
    }
    let dynstr = &bytes[dynstr_sec.offset as usize..(dynstr_sec.offset + dynstr_sec.size) as usize];
    let dynsym = &bytes[dynsym_sec.offset as usize..(dynsym_sec.offset + dynsym_sec.size) as usize];
    let (str_idx, strings) = find_sec(".strtab")?;
    let (_, symbols) = find_sec(".symtab")?;
    if strings.sh_type != SHT_STRTAB
        || symbols.sh_type != SHT_SYMTAB
        || symbols.link as usize != str_idx
        || symbols.entsize != 24
        || bytes[strings.offset as usize..(strings.offset + strings.size) as usize] != *dynstr
        || bytes[symbols.offset as usize..(symbols.offset + symbols.size) as usize] != *dynsym
    {
        return Err(HsacoError::InvalidSymbolTable(
            "static symbol or string table disagrees with dynamic symbols".to_owned(),
        ));
    }
    let hash_slice = &bytes[hash_sec.offset as usize..(hash_sec.offset + hash_sec.size) as usize];
    let sym_count = dynsym.len() / 24;
    for i in 1..sym_count {
        let shndx = rd_u16(dynsym, i * 24 + 6);
        if shndx == 0 {
            return Err(HsacoError::InvalidSymbolTable(format!(
                "undefined external symbol at .dynsym[{i}]"
            )));
        }
    }

    let lookup_sym = |wanted: &str| -> Result<(u64, u64, u8, u16), HsacoError> {
        if hash_slice.len() < 8 {
            return Err(HsacoError::InvalidSymbolTable("truncated .hash".to_owned()));
        }
        let nbucket = rd_u32(hash_slice, 0) as usize;
        let nchain = rd_u32(hash_slice, 4) as usize;
        if nbucket == 0 || nchain != sym_count || hash_slice.len() < (2 + nbucket + nchain) * 4 {
            return Err(HsacoError::InvalidSymbolTable(
                "invalid .hash geometry".to_owned(),
            ));
        }
        let b = (elf_hash(wanted.as_bytes()) as usize) % nbucket;
        let mut idx = rd_u32(hash_slice, 8 + b * 4) as usize;
        let mut hops = 0usize;
        while idx != 0 {
            if idx >= sym_count || hops > sym_count {
                return Err(HsacoError::InvalidSymbolTable(
                    "corrupt .hash chain".to_owned(),
                ));
            }
            let name_off = rd_u32(dynsym, idx * 24) as usize;
            if read_cstr(dynstr, name_off) == Some(wanted) {
                let info = dynsym[idx * 24 + 4];
                let shndx = rd_u16(dynsym, idx * 24 + 6);
                let val = rd_u64(dynsym, idx * 24 + 8);
                let sz = rd_u64(dynsym, idx * 24 + 16);
                return Ok((val, sz, info, shndx));
            }
            idx = rd_u32(hash_slice, 8 + (nbucket + idx) * 4) as usize;
            hops += 1;
        }
        Err(HsacoError::InvalidSymbolTable(format!(
            "symbol `{wanted}` not discoverable via .hash"
        )))
    };

    let (entry_va, entry_sz, entry_info, entry_shndx) = lookup_sym(&entry_name)?;
    let (kd_va, kd_sz, kd_info, kd_shndx) = lookup_sym(&kd_sym_name)?;
    if (entry_info & 0x0f) != STT_FUNC || usize::from(entry_shndx) != text_idx {
        return Err(HsacoError::InvalidSymbolTable(
            "entry symbol must be STT_FUNC in .text".to_owned(),
        ));
    }
    if (kd_info & 0x0f) != STT_OBJECT
        || usize::from(kd_shndx) != rodata_idx
        || kd_sz != KD_SIZE as u64
    {
        return Err(HsacoError::InvalidSymbolTable(
            "descriptor symbol must be 64-byte STT_OBJECT in .rodata".to_owned(),
        ));
    }
    if !entry_va.is_multiple_of(TEXT_ALIGN as u64) || !kd_va.is_multiple_of(KD_ALIGN as u64) {
        return Err(HsacoError::InvalidSymbolTable(
            "entry must be 256-byte aligned and descriptor 64-byte aligned".to_owned(),
        ));
    }
    if entry_sz == 0 {
        return Err(HsacoError::InvalidCode(
            "entry symbol has zero size".to_owned(),
        ));
    }

    // Resolve descriptor [kd_va..kd_va+64) through actual read-only PT_LOAD AND verify .rodata.
    if (rodata_sec.flags & SHF_WRITE) != 0
        || kd_va < rodata_sec.addr
        || kd_va
            .checked_add(KD_SIZE as u64)
            .is_none_or(|end| end > rodata_sec.addr + rodata_sec.size)
    {
        return Err(HsacoError::InvalidKernelDescriptor(
            ".rodata must be read-only and contain the 64-byte descriptor".to_owned(),
        ));
    }
    let kd_off = resolve_vaddr_in_load_segs(
        &load_segs,
        kd_va,
        KD_SIZE,
        PF_R,
        PF_W | PF_X,
        "kernel descriptor",
    )?;
    let kd_sec_off = rodata_sec.offset as usize + (kd_va - rodata_sec.addr) as usize;
    if kd_off != kd_sec_off {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "descriptor PT_LOAD file offset {kd_off:#x} disagrees with .rodata offset {kd_sec_off:#x}"
        )));
    }
    let kd_slice = bytes.get(kd_off..kd_off + KD_SIZE).ok_or_else(|| {
        HsacoError::InvalidKernelDescriptor("descriptor out of bounds".to_owned())
    })?;
    let kd = KernelDescriptor::decode(kd_slice)?;

    let computed_entry = (kd_va as i64)
        .checked_add(kd.kernel_code_entry_byte_offset)
        .ok_or_else(|| {
            HsacoError::InvalidKernelDescriptor("entry displacement overflow".to_owned())
        })?;
    if computed_entry != entry_va as i64 {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "kd_va + entry_offset ({computed_entry:#x}) != entry_va ({entry_va:#x})"
        )));
    }
    if kd.kernarg_size != meta_kernarg
        || kd.group_segment_fixed_size != meta_lds
        || kd.private_segment_fixed_size != meta_priv
    {
        return Err(HsacoError::InvalidKernelDescriptor(
            "kernel descriptor sizes disagree with AMDGPU metadata".to_owned(),
        ));
    }
    // AMD-R12: Explicit allowlist of modeled descriptor properties, resource modes, and
    // execution dimensions. Reject any unmodeled input pointer, private segment enablement,
    // extra workgroup/workitem dimension, LDS granule, trap/exception, or resource flag.
    const ALLOWED_PROPS_MASK: u16 = (1 << 3) | (1 << 10);
    if (kd.kernel_code_properties & !ALLOWED_PROPS_MASK) != 0 {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "unmodeled kernel_code_properties bit(s) set: {:#06x} (allowed mask {ALLOWED_PROPS_MASK:#06x})",
            kd.kernel_code_properties & !ALLOWED_PROPS_MASK
        )));
    }
    const ALLOWED_RSRC2_MASK: u32 = (0x1f << 1) | (1 << 7);
    if (kd.compute_pgm_rsrc2 & !ALLOWED_RSRC2_MASK) != 0 {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "unmodeled compute_pgm_rsrc2 bit(s) set: {:#010x} (allowed mask {ALLOWED_RSRC2_MASK:#010x})",
            kd.compute_pgm_rsrc2 & !ALLOWED_RSRC2_MASK
        )));
    }
    if kd.private_segment_fixed_size != 0 {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "unsupported private memory (group {} bytes, private {} bytes)",
            kd.group_segment_fixed_size, kd.private_segment_fixed_size
        )));
    }

    let expect_wave32 =
        expected_target.arch() == AmdArch::Rdna4 && expected_target.wave_size() == 32;
    if kd.enable_wavefront_size32() != expect_wave32 {
        return Err(HsacoError::InvalidKernelDescriptor(
            "ENABLE_WAVEFRONT_SIZE32 disagrees with target wave_size".to_owned(),
        ));
    }

    // Verify descriptor user-SGPR & kernarg enablement consistency with metadata args.
    let expected_user_sgprs: u8 = if kd.enable_kernarg_ptr() { 2 } else { 0 };
    if kd.user_sgpr_count() != expected_user_sgprs {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "USER_SGPR_COUNT {} disagrees with ENABLE_SGPR_KERNARG_SEGMENT_PTR (expected {expected_user_sgprs})",
            kd.user_sgpr_count()
        )));
    }
    let has_args = !meta_args.is_empty() || meta_kernarg > 0;
    if kd.enable_kernarg_ptr() != has_args {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "ENABLE_SGPR_KERNARG_SEGMENT_PTR ({}) disagrees with metadata arguments (has_args={has_args})",
            kd.enable_kernarg_ptr()
        )));
    }

    // Verify target-specific resource allocation fields AND non-granule mode bits.
    let extra_sgprs = TargetResources::extra_sgprs_for(expected_target);
    let alloc_v = kd.allocated_vgprs(expected_target);
    let alloc_s = kd.allocated_sgprs(expected_target);
    match expected_target.arch() {
        AmdArch::Cdna3 | AmdArch::Cdna4 => {
            const CDNA3_MODE_BITS: u32 = (0xf0u32 << 12) | (1 << 21) | (1 << 23);
            if (kd.compute_pgm_rsrc1 & !0x3ff) != CDNA3_MODE_BITS {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "CDNA3 RSRC1 mode bits {:#010x} disagree with expected {CDNA3_MODE_BITS:#010x}",
                    kd.compute_pgm_rsrc1 & !0x3ff
                )));
            }
            if (kd.compute_pgm_rsrc3 & !0x3f) != 0 {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "unmodeled CDNA3 RSRC3 bits set outside ACCUM_OFFSET[5:0]: {:#010x}",
                    kd.compute_pgm_rsrc3 & !0x3f
                )));
            }
            if meta_sgprs < extra_sgprs {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "CDNA3 metadata .sgpr_count {meta_sgprs} must include at least {extra_sgprs} reserved SGPRs"
                )));
            }
            let accum_off_regs = kd.accum_offset_regs();
            if accum_off_regs < meta_vgprs.max(4) {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "CDNA3 RSRC3.ACCUM_OFFSET ({accum_off_regs} regs) smaller than .vgpr_count ({meta_vgprs})"
                )));
            }
            let unified_v = if meta_agprs > 0 {
                accum_off_regs.saturating_add(meta_agprs)
            } else {
                meta_vgprs
            };
            if alloc_v < unified_v {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "CDNA3 allocated VGPRs ({alloc_v}) smaller than unified demand ({unified_v})"
                )));
            }
            if alloc_s < meta_sgprs {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "CDNA3 allocated SGPRs ({alloc_s}) smaller than metadata .sgpr_count ({meta_sgprs})"
                )));
            }
        }
        AmdArch::Rdna4 => {
            const RDNA4_MODE_BITS: u32 = (0xf0u32 << 12) | (1 << 29) | (1 << 30) | (1 << 31);
            if ((kd.compute_pgm_rsrc1 >> 6) & 0x0f) != 0 {
                return Err(HsacoError::InvalidKernelDescriptor(
                    "RDNA4 RSRC1 granulated SGPR count bits [9:6] must be 0".to_owned(),
                ));
            }
            if (kd.compute_pgm_rsrc1 & !0x3ff) != RDNA4_MODE_BITS {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "RDNA4 RSRC1 mode bits {:#010x} disagree with expected {RDNA4_MODE_BITS:#010x}",
                    kd.compute_pgm_rsrc1 & !0x3ff
                )));
            }
            if kd.compute_pgm_rsrc3 != 0 {
                return Err(HsacoError::InvalidKernelDescriptor(format!(
                    "unmodeled nonzero RDNA4 RSRC3: {:#010x}",
                    kd.compute_pgm_rsrc3
                )));
            }
            if alloc_v < meta_vgprs || alloc_s < meta_sgprs {
                return Err(HsacoError::InvalidKernelDescriptor(
                    "RDNA4 descriptor register allocation smaller than metadata counts".to_owned(),
                ));
            }
        }
    }

    // Resolve entry code [entry_va..entry_va+entry_sz) through actual executable PT_LOAD AND .text!
    if (text_sec.flags & SHF_EXECINSTR) == 0
        || (text_sec.flags & SHF_WRITE) != 0
        || entry_va < text_sec.addr
        || entry_va
            .checked_add(entry_sz)
            .is_none_or(|end| end > text_sec.addr + text_sec.size)
    {
        return Err(HsacoError::InvalidCode(
            ".text must be executable, non-writable, and contain full entry symbol range"
                .to_owned(),
        ));
    }
    let code_off = resolve_vaddr_in_load_segs(
        &load_segs,
        entry_va,
        entry_sz as usize,
        PF_R | PF_X,
        PF_W,
        "entry .text",
    )?;
    let text_sec_off = text_sec.offset as usize + (entry_va - text_sec.addr) as usize;
    if code_off != text_sec_off {
        return Err(HsacoError::InvalidCode(format!(
            "entry PT_LOAD file offset {code_off:#x} disagrees with .text offset {text_sec_off:#x}"
        )));
    }
    let code_slice = bytes
        .get(code_off..code_off + entry_sz as usize)
        .ok_or_else(|| HsacoError::InvalidCode("entry code out of bounds".to_owned()))?;
    let insts = decode_program(expected_target.arch(), code_slice)
        .map_err(|e| HsacoError::InvalidCode(e.to_string()))?;
    if !matches!(insts.last(), Some(AmdInst::SEndpgm)) {
        return Err(HsacoError::InvalidCode(
            "shader does not terminate with S_ENDPGM".to_owned(),
        ));
    }
    if insts[..insts.len() - 1]
        .iter()
        .any(|i| matches!(i, AmdInst::SEndpgm))
    {
        return Err(HsacoError::InvalidCode(
            "premature S_ENDPGM before end of shader".to_owned(),
        ));
    }

    if kd.group_segment_fixed_size > 65536
        || kd.group_segment_fixed_size != crate::hazards::lds_size(&insts, reqd_x)
    {
        return Err(HsacoError::InvalidKernelDescriptor(
            "incorrect LDS allocation".into(),
        ));
    }
    // Independently verify physical dependencies, wait states, implicit flags, and async counters
    // directly from the decoded bytes using ABI live-ins declared in the kernel descriptor.
    let live_ins = AbiLiveIns {
        enable_kernarg_ptr: kd.enable_kernarg_ptr(),
        enable_workgroup_id_x: kd.enable_workgroup_id_x(),
        enable_workitem_id_x: true,
    };
    let verified_wait_count = verify_hazards_with_live_ins(expected_target, live_ins, &insts)
        .map_err(|e| HsacoError::InvalidCode(format!("hazard violation: {e}")))?;

    // Current pointwise launch contracts describe one fixed packing for both buffers.
    let reusable = meta_kernarg == 72 && kd.enable_workgroup_id_x() && {
        let layout = crate::general::reusable_abi();
        meta_kernarg_align == layout.kernarg_align
            && meta_args.len() == layout.args.len()
            && meta_args
                .iter()
                .zip(&layout.args)
                .all(|(got, exp)| got.agrees(exp))
    };
    let mut widths = insts
        .iter()
        .map(|i| pointwise_width(i, reusable))
        .filter(|&w| w != 0);
    // Only the complete guarded-map ABI and exact verified instruction
    // templates admit mixed scalar tails and 128-bit vector transfers.
    let guarded_map = meta_kernarg == 40 && {
        let layout = crate::compose::map::layout();
        meta_kernarg_align == layout.kernarg_align
            && meta_args.len() == layout.args.len()
            && meta_args.iter().zip(&layout.args).all(|(m, a)| m.agrees(a))
    };
    let global_dwords = if guarded_map {
        if expected_target != AmdTarget::mi350x()
            || !kd.enable_workgroup_id_x()
            || !matches!(reqd_x, 64 | 128 | 192 | 256)
            || kd.group_segment_fixed_size != 0
            || ![false, true].into_iter().any(|f| {
                [false, true]
                    .into_iter()
                    .any(|p| insts == crate::compose::map::instructions(reqd_x, f, p))
            })
        {
            return Err(HsacoError::InvalidCode("guarded map layout".into()));
        }
        4
    } else {
        widths.next().unwrap_or(0)
    };
    let low = insts.iter().find_map(|op| match op {
        AmdInst::Matrix { kind, .. } if kind.k() >= 64 => Some(*kind),
        _ => None,
    });
    if let Some(kind) = low {
        use amd_isa::{Mfma, SgprPair as S};
        let narrow = kind == Mfma::F6K128;
        let mut layout = AbiLayout::two_f32_buffers();
        layout.args[0].type_name = "uchar*".into();
        if kind == Mfma::I8K64 {
            layout.args[1].type_name = "int*".into();
        }
        let mut loads = 0;
        let mut stores = 0;
        for i in &insts {
            match i {
                AmdInst::GlobalLoadU32x2 { saddr: S(4), .. } if narrow => loads += 2,
                AmdInst::GlobalLoadU32x4 { saddr: S(4), .. } if !narrow => loads += 4,
                AmdInst::GlobalStoreU32 { saddr: S(6), .. } => stores += 1,
                _ if i.global_dwords() != 0 => {
                    return Err(HsacoError::InvalidCode("low precision transfer".into()));
                }
                _ => {}
            }
        }
        if reqd_x != 64
            || kd.group_segment_fixed_size != 0
            || !kd.enable_workgroup_id_x()
            || meta_args.len() != 2
            || !meta_args.iter().zip(&layout.args).all(|(m, a)| m.agrees(a))
            || loads != 2 * kind.src_words()
            || stores != 4
        {
            return Err(HsacoError::InvalidCode("low precision ABI".into()));
        }
    }
    // K32 belongs exclusively to the two-buffer matrix ABI. Each input
    // tuple holds eight 16-bit values. Outputs are single FP32 words.
    let k32_type = insts.iter().find_map(|i| match i {
        AmdInst::Matrix {
            kind: amd_isa::Mfma::F16K32,
            ..
        } => Some("half*"),
        AmdInst::Matrix {
            kind: amd_isa::Mfma::Bf16K32,
            ..
        } => Some("bfloat16*"),
        _ => None,
    });
    if let Some(input) = k32_type
        && (meta_args.len() != 2
            || meta_args[0].type_name != input
            || meta_args[1].type_name != "float*"
            || !meta_args[0].is_const
            || meta_args[1].is_const
            || !insts
                .iter()
                .any(|i| matches!(i, AmdInst::GlobalStoreU32 { .. }))
            || global_dwords != 4
            || (kd.group_segment_fixed_size != 0 && reqd_x != 256)
            || insts.iter().any(|i| match i {
                AmdInst::GlobalLoadLdsX4 {
                    saddr: amd_isa::SgprPair(4),
                    ..
                }
                | AmdInst::GlobalLoadU32x4 {
                    saddr: amd_isa::SgprPair(4),
                    ..
                }
                | AmdInst::GlobalStoreU32 {
                    saddr: amd_isa::SgprPair(6),
                    ..
                } => false,
                _ => i.global_dwords() != 0,
            }))
    {
        return Err(HsacoError::InvalidCode(
            "incorrect K32 matrix transfer".into(),
        ));
    }
    // K16 fragments use two input words and one output word.
    let packed = insts.iter().any(|i| {
        matches!(
            i,
            AmdInst::Matrix {
                kind: amd_isa::Mfma::F16 | amd_isa::Mfma::Bf16,
                ..
            }
        )
    });
    // The reusable tiled ABI appends two runtime scale factors to
    // the four matrix pointers. Apply the same strict tile checks.
    let scaled_tile = meta_args.len() == 6
        && meta_args.iter().enumerate().all(|(i, a)| {
            if i < 4 {
                a.offset == 8 * i as u32
                    && a.size == 8
                    && a.value_kind == "global_buffer"
                    && a.is_const == (i < 3)
            } else {
                a.offset == 32 + 4 * (i as u32 - 4)
                    && a.size == 4
                    && a.value_kind == "by_value"
                    && a.type_name == "uint"
            }
        });
    if packed && (meta_args.len() == 4 || scaled_tile) {
        // Dense tiles fetch two words per A/B operand. PTX fragments gather two
        // separate words. Both paths use scalar FP32 accumulators and stores.
        use amd_isa::{AmdInst as I, SgprPair as S};
        let tiled = has_tile_split(&insts, scaled_tile, expected_target);
        if reqd_x != 64
            || (scaled_tile && !tiled)
            || kd.enable_workgroup_id_x() != tiled
            || (tiled && global_dwords != 1)
            || insts.iter().any(|i| match i {
                I::GlobalLoadU32x2 {
                    saddr: S(4 | 6), ..
                } => global_dwords != 2,
                I::GlobalLoadU32 {
                    saddr: S(4 | 6), ..
                } => global_dwords != 1,
                I::GlobalLoadU32 { saddr: S(8), .. } | I::GlobalStoreU32 { saddr: S(10), .. } => {
                    false
                }
                _ => i.global_dwords() != 0,
            })
        {
            return Err(HsacoError::InvalidCode(
                "incorrect tensor tile transfer".into(),
            ));
        }
    } else if packed
        && (global_dwords != 2
            || insts.iter().any(|i| {
                i.global_dwords() != 0
                    && !matches!(
                        i,
                        AmdInst::GlobalLoadU32x2 { .. } | AmdInst::GlobalStoreU32 { .. }
                    )
            }))
    {
        return Err(HsacoError::InvalidCode(
            "incorrect packed matrix width".into(),
        ));
    }
    if !guarded_map
        && low.is_none()
        && !packed
        && k32_type.is_none()
        && widths.any(|w| w != global_dwords)
    {
        return Err(HsacoError::InvalidCode(
            "mixed global transfer widths".into(),
        ));
    }
    let (max_s, max_v) = register_high_water(&insts);
    let needed_sgprs = max_s.saturating_add(extra_sgprs);
    if needed_sgprs > meta_sgprs || needed_sgprs > alloc_s {
        return Err(HsacoError::InvalidCode(format!(
            "decoded shader needs {needed_sgprs} SGPRs ({max_s} arch + {extra_sgprs} reserved) > declared {meta_sgprs} / allocated {alloc_s}"
        )));
    }
    if max_v > meta_vgprs || max_v > alloc_v {
        return Err(HsacoError::InvalidCode(format!(
            "decoded shader uses {max_v} VGPRs > declared {meta_vgprs} / allocated {alloc_v}"
        )));
    }
    if expected_target.arch().is_cdna() && max_v > kd.accum_offset_regs() {
        return Err(HsacoError::InvalidCode(format!(
            "decoded shader uses {max_v} VGPRs > RSRC3.ACCUM_OFFSET ({})",
            kd.accum_offset_regs()
        )));
    }

    Ok(VerifiedHsacoInfo {
        target: expected_target,
        entry_name,
        descriptor_symbol: kd_sym_name,
        entry_vaddr: entry_va,
        descriptor_vaddr: kd_va,
        code_file_offset: code_off,
        descriptor_file_offset: kd_off,
        code_bytes: code_slice.len(),
        decoded_insts: insts.len(),
        descriptor: kd,
        metadata_sgpr_count: meta_sgprs,
        metadata_vgpr_count: meta_vgprs,
        metadata_agpr_count: meta_agprs,
        metadata_wave_size: meta_wave as u8,
        metadata_kernarg_size: meta_kernarg,
        metadata_kernarg_align: meta_kernarg_align,
        reqd_workgroup_size: [reqd_x, reqd_y, reqd_z],
        max_flat_workgroup_size: max_flat_wg,
        metadata_arg_count: meta_args.len(),
        metadata_args: meta_args,
        verified_wait_count,
        global_dwords,
    })
}

/// Independently verifies an HSACO binary structurally AND strictly against `contract`.
///
/// Cross-checks entry name, workgroup geometry, descriptor ABI flags, kernarg size/alignment,
/// and every individual argument record (offset, size, kind, address space, constness, type).
///
/// # Errors
/// Returns [`HsacoError`] if structural verification or any launch-contract field disagrees.
pub fn verify_hsaco_against_contract(
    bytes: &[u8],
    expected_target: AmdTarget,
    contract: &LaunchContract,
) -> Result<VerifiedHsacoInfo, HsacoError> {
    let info = verify_hsaco(bytes, expected_target)?;
    let words = u32::from(info.global_dwords.max(1));
    if (info.metadata_arg_count == 4
        && !info.descriptor.enable_workgroup_id_x()
        && (contract.max_grid_x != 1
            || contract.logical_width != 32
            || !contract.requires_disjoint_buffers))
        || contract.elements_per_work_item != words
        || u64::from(contract.max_grid_x) * u64::from(contract.block_x)
            > i32::MAX as u64 / (4 * u64::from(words))
    {
        return Err(HsacoError::InvalidSpec(
            "global transfer width or grid bound disagrees with contract".into(),
        ));
    }
    if info.entry_name != contract.entry_name {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "entry `{}` disagrees with contract `{}`",
            info.entry_name, contract.entry_name
        )));
    }
    if contract.physical_width != u32::from(expected_target.wave_size()) {
        return Err(HsacoError::InvalidSpec(format!(
            "contract physical_width {} disagrees with target wave_size {}",
            contract.physical_width,
            expected_target.wave_size()
        )));
    }
    if info.reqd_workgroup_size != [contract.block_x, 1, 1]
        || info.max_flat_workgroup_size != contract.block_x
    {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "workgroup size {:?} / max {} disagrees with contract block_x {}",
            info.reqd_workgroup_size, info.max_flat_workgroup_size, contract.block_x
        )));
    }
    if info.metadata_kernarg_size != contract.abi.kernarg_size
        || info.metadata_kernarg_align != contract.abi.kernarg_align
    {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "kernarg layout (size={}, align={}) disagrees with contract (size={}, align={})",
            info.metadata_kernarg_size,
            info.metadata_kernarg_align,
            contract.abi.kernarg_size,
            contract.abi.kernarg_align
        )));
    }
    if info.descriptor.enable_kernarg_ptr() != contract.abi.enable_kernarg_ptr {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "descriptor ENABLE_SGPR_KERNARG_SEGMENT_PTR ({}) disagrees with contract ({})",
            info.descriptor.enable_kernarg_ptr(),
            contract.abi.enable_kernarg_ptr
        )));
    }
    if info.descriptor.enable_workgroup_id_x() != contract.abi.enable_workgroup_id_x {
        return Err(HsacoError::InvalidKernelDescriptor(format!(
            "descriptor ENABLE_SGPR_WORKGROUP_ID_X ({}) disagrees with contract ({})",
            info.descriptor.enable_workgroup_id_x(),
            contract.abi.enable_workgroup_id_x
        )));
    }
    if info.metadata_args.len() != contract.abi.args.len() {
        return Err(HsacoError::InvalidMetadataNote(format!(
            "metadata has {} args, contract expects {}",
            info.metadata_args.len(),
            contract.abi.args.len()
        )));
    }
    for (idx, (got, exp)) in info
        .metadata_args
        .iter()
        .zip(contract.abi.args.iter())
        .enumerate()
    {
        if !got.agrees(exp) {
            return Err(HsacoError::InvalidMetadataNote(format!(
                "metadata .args[{idx}] ({got:?}) disagrees with contract ({exp:?})"
            )));
        }
    }
    Ok(info)
}

/// Computes `(sgpr_count_needed, vgpr_count_needed)` directly from decoded instructions.
#[must_use]
pub fn register_high_water(insts: &[AmdInst]) -> (u16, u16) {
    let mut max_s: u16 = 0;
    let mut max_v: u16 = 0;
    let bump_s = |m: &mut u16, count_end: u8| {
        *m = (*m).max(u16::from(count_end));
    };
    let bump_v = |m: &mut u16, r: u8| {
        *m = (*m).max(u16::from(r) + 1);
    };
    let bump_ssrc = |m: &mut u16, s: ScalarSrc| {
        if let ScalarSrc::Sgpr(r) = s {
            bump_s(m, r.0 + 1);
        }
    };
    let bump_vsrc = |ms: &mut u16, mv: &mut u16, s: VecSrc| match s {
        VecSrc::Scalar(sc) => bump_ssrc(ms, sc),
        VecSrc::Vgpr(v) => bump_v(mv, v.0),
    };

    for &inst in insts {
        match inst {
            AmdInst::DsAddReturn { dst, addr, data }
            | AmdInst::DsAtomic {
                dst, addr, data, ..
            } => {
                for v in [dst, addr, data] {
                    bump_v(&mut max_v, v.0);
                }
            }
            AmdInst::DsSingle { addr, data, .. } | AmdInst::DsAdd { addr, data } => {
                bump_v(&mut max_v, addr.0);
                bump_v(&mut max_v, data.0);
            }
            AmdInst::Ds64 { addr, data, .. }
            | AmdInst::DsReadTr16 {
                addr, dst: data, ..
            } => {
                bump_v(&mut max_v, addr.0);
                max_v = max_v.max(u16::from(data.0) + 2);
            }
            AmdInst::PermlaneSwap { dst, src, .. } => bump_v(&mut max_v, dst.0.max(src.0)),
            AmdInst::DppAdd { reg, .. } => bump_v(&mut max_v, reg.0),
            AmdInst::PackedF32 { op, dst, a, b } => {
                for r in [dst, a, b].into_iter().chain(op.addend()) {
                    max_v = max_v.max(u16::from(r.0) + 2);
                }
            }
            AmdInst::VDot4U8 { dst, a, b, c } | AmdInst::VFmaF32 { dst, a, b, c } => {
                for v in [dst, a, b, c] {
                    bump_v(&mut max_v, v.0);
                }
            }
            AmdInst::Matrix { kind, acc, a, b } => {
                max_v = max_v
                    .max(u16::from(acc.0) + u16::from(kind.dst_words()))
                    .max(u16::from(a.0.max(b.0)) + u16::from(kind.src_words()));
            }
            AmdInst::SBarrier
            | AmdInst::SEndpgm
            | AmdInst::SBranchScc1(_)
            | AmdInst::SetRound64(_)
            | AmdInst::SNop { .. }
            | AmdInst::SWaitCnt(_)
            | AmdInst::SWaitLoadCnt(_)
            | AmdInst::SWaitStoreCnt(_)
            | AmdInst::SWaitKmCnt(_)
            | AmdInst::SWaitDsCnt(_)
            | AmdInst::SWaitAlu(_) => {}
            AmdInst::SLoad64 { dst, base, .. } => {
                bump_s(&mut max_s, dst.0 + 2);
                bump_s(&mut max_s, base.0 + 2);
            }
            AmdInst::SLoad128 { dst, base, .. } => {
                bump_s(&mut max_s, dst.0 + 4);
                bump_s(&mut max_s, base.0 + 2);
            }
            AmdInst::ExecMove { pair, .. } => bump_s(&mut max_s, pair.0 + 2),
            AmdInst::SetM0(Some(src)) => bump_s(&mut max_s, src.0 + 1),
            AmdInst::SetM0(None) => {}
            AmdInst::GlobalLoadLdsX4 { vaddr, saddr } => {
                bump_v(&mut max_v, vaddr.0);
                bump_s(&mut max_s, saddr.0 + 2);
            }
            AmdInst::SMovB32 { dst, src } => {
                bump_s(&mut max_s, dst.0 + 1);
                bump_ssrc(&mut max_s, src);
            }
            AmdInst::SAddU32 { dst, lhs, rhs }
            | AmdInst::SAddcU32 { dst, lhs, rhs }
            | AmdInst::SAndB32 { dst, lhs, rhs }
            | AmdInst::SOrB32 { dst, lhs, rhs }
            | AmdInst::SXorB32 { dst, lhs, rhs }
            | AmdInst::SMulI32 { dst, lhs, rhs } => {
                bump_s(&mut max_s, dst.0 + 1);
                bump_ssrc(&mut max_s, lhs);
                bump_ssrc(&mut max_s, rhs);
            }
            AmdInst::SLshlB32 { dst, src, shift } => {
                bump_s(&mut max_s, dst.0 + 1);
                bump_ssrc(&mut max_s, src);
                bump_ssrc(&mut max_s, shift);
            }
            AmdInst::VUnary { op, dst, src } => {
                bump_v(&mut max_v, dst.0 + u8::from(op.wide_dst()));
                bump_v(&mut max_v, src.0 + u8::from(op.wide_src()));
            }
            AmdInst::VMovB32 { dst, src } => {
                bump_v(&mut max_v, dst.0);
                bump_vsrc(&mut max_s, &mut max_v, src);
            }
            AmdInst::VAddU32 { dst, lhs, rhs }
            | AmdInst::VMulF32 { dst, lhs, rhs }
            | AmdInst::VSubU32 { dst, lhs, rhs }
            | AmdInst::VAddF32 { dst, lhs, rhs }
            | AmdInst::VAndB32 { dst, lhs, rhs }
            | AmdInst::VOrB32 { dst, lhs, rhs }
            | AmdInst::VXorB32 { dst, lhs, rhs } => {
                bump_v(&mut max_v, dst.0);
                bump_vsrc(&mut max_s, &mut max_v, lhs);
                bump_v(&mut max_v, rhs.0);
            }
            AmdInst::VLshrrevB32 { dst, shift, src } | AmdInst::VLshlrevB32 { dst, shift, src } => {
                bump_v(&mut max_v, dst.0);
                bump_vsrc(&mut max_s, &mut max_v, shift);
                bump_v(&mut max_v, src.0);
            }
            AmdInst::VCmpLt { lhs, rhs, .. }
            | AmdInst::VCmpEqU32 { lhs, rhs }
            | AmdInst::VCmpNeU32 { lhs, rhs } => {
                bump_vsrc(&mut max_s, &mut max_v, lhs);
                bump_v(&mut max_v, rhs.0);
            }
            AmdInst::VCndMaskB32 {
                dst,
                false_src,
                true_src,
            } => {
                bump_v(&mut max_v, dst.0);
                bump_vsrc(&mut max_s, &mut max_v, false_src);
                bump_v(&mut max_v, true_src.0);
            }
            AmdInst::VF64 { op, dst, a, b } => {
                for r in [dst, a, b].into_iter().chain(op.addend()) {
                    max_v = max_v.max(u16::from(r.0) + 2);
                }
            }
            AmdInst::VTernary { dst, src, .. } => {
                bump_v(&mut max_v, dst.0);
                for operand in src {
                    bump_vsrc(&mut max_s, &mut max_v, operand);
                }
            }
            AmdInst::VMulLoU32 { dst, lhs, rhs } => {
                bump_v(&mut max_v, dst.0);
                bump_vsrc(&mut max_s, &mut max_v, lhs);
                bump_vsrc(&mut max_s, &mut max_v, rhs);
            }
            AmdInst::VReadlaneB32 { dst, src, lane } => {
                bump_s(&mut max_s, dst.0 + 1);
                bump_v(&mut max_v, src.0);
                bump_ssrc(&mut max_s, lane);
            }
            AmdInst::DsBpermuteB32 {
                dst, addr, data, ..
            } => {
                bump_v(&mut max_v, dst.0);
                bump_v(&mut max_v, addr.0);
                bump_v(&mut max_v, data.0);
            }
            AmdInst::GlobalAtomic {
                op,
                dst,
                vaddr,
                data,
                saddr,
            } => {
                bump_v(&mut max_v, dst.0);
                bump_v(&mut max_v, vaddr.0);
                bump_v(
                    &mut max_v,
                    data.0 + u8::from(op.wide() || op == amd_isa::GlobalAtomicOp::CmpSwap),
                );
                bump_v(&mut max_v, dst.0 + u8::from(op.wide()));
                bump_s(&mut max_s, saddr.0 + 2);
            }
            AmdInst::GlobalLoadU32x2 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU32x4 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU8 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU16 {
                dst, vaddr, saddr, ..
            }
            | AmdInst::GlobalLoadU32 {
                dst, vaddr, saddr, ..
            } => {
                max_v = max_v.max(u16::from(dst.0) + u16::from(inst.global_dwords()));
                bump_v(&mut max_v, vaddr.0);
                bump_s(&mut max_s, saddr.0 + 2);
            }
            AmdInst::GlobalStoreU32x2 {
                data, vaddr, saddr, ..
            }
            | AmdInst::GlobalStoreU32x4 {
                data, vaddr, saddr, ..
            }
            | AmdInst::GlobalStoreU8 {
                vaddr, data, saddr, ..
            }
            | AmdInst::GlobalStoreU16 {
                vaddr, data, saddr, ..
            }
            | AmdInst::GlobalStoreU32 {
                vaddr, data, saddr, ..
            } => {
                bump_v(&mut max_v, vaddr.0);
                max_v = max_v.max(u16::from(data.0) + u16::from(inst.global_dwords()));
                bump_s(&mut max_s, saddr.0 + 2);
            }
        }
    }
    (max_s, max_v)
}

fn read_cstr(table: &[u8], off: usize) -> Option<&str> {
    let slice = table.get(off..)?;
    let nul = slice.iter().position(|&b| b == 0)?;
    std::str::from_utf8(&slice[..nul]).ok()
}

fn wr_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}
fn wr_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}
fn wr_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn rd_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}
fn rd_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}
fn rd_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
fn rd_i64(buf: &[u8], off: usize) -> i64 {
    i64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}
