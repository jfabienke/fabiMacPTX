// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe, zero-dependency AMD CDNA3 (`gfx942`) and RDNA4 (`gfx1201`) instruction database,
//! typed operand legality checks, encoder, bounded decoder, and disassembler.
//!
//! Instruction bit layouts and opcodes are generated offline from AMD's MIT-licensed
//! machine-readable ISA XML (release `2026-02-20`, schema `1.1.1`) via `tools/amd-isa-gen/`.

#![forbid(unsafe_code)]

pub mod codec;
pub mod disasm;
pub mod generated;

use std::fmt;

pub use codec::{decode_inst, decode_program, encode_inst, encode_program};
pub use disasm::{disassemble_inst, disassemble_program};
pub use generated::{
    BitSlice, CDNA3_XML_SHA256, CoverageSummary, EncodingSpec, FieldSpec, FormSpec,
    GENERATOR_VERSION, RDNA4_XML_SHA256, SOURCE_RELEASE_DATE, SOURCE_SCHEMA_VERSION,
};

/// Supported AMD GPU ISA families.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AmdArch {
    /// Instinct MI300X (`gfx942`, CDNA 3, physical wave64).
    Cdna3,
    /// Radeon RX 9070 XT (`gfx1201`, RDNA 4, physical wave32 or wave64).
    Rdna4,
}

impl AmdArch {
    /// AMDGPU LLVM/HSA processor string.
    #[must_use]
    pub const fn processor(self) -> &'static str {
        match self {
            Self::Cdna3 => "gfx942",
            Self::Rdna4 => "gfx1201",
        }
    }

    /// ELF `e_flags` `EF_AMDGPU_MACH` processor identifier (per `AMDGPUUsage.html`).
    #[must_use]
    pub const fn elf_mach(self) -> u32 {
        match self {
            Self::Cdna3 => 0x04c, // EF_AMDGPU_MACH_AMDGCN_GFX942
            Self::Rdna4 => 0x04e, // EF_AMDGPU_MACH_AMDGCN_GFX1201
        }
    }

    /// Maximum legal general-purpose SGPR index (inclusive) for this architecture.
    #[must_use]
    pub const fn max_sgpr(self) -> u8 {
        match self {
            Self::Cdna3 => 101,
            Self::Rdna4 => 105,
        }
    }

    /// Maximum legal VGPR index (inclusive).
    #[must_use]
    pub const fn max_vgpr(self) -> u8 {
        255
    }

    /// Generated ISA coverage summary derived from the pinned XML.
    #[must_use]
    pub const fn coverage(self) -> &'static CoverageSummary {
        match self {
            Self::Cdna3 => &generated::cdna3::COVERAGE,
            Self::Rdna4 => &generated::rdna4::COVERAGE,
        }
    }

    /// Admitted instruction encoding forms for this architecture.
    #[must_use]
    pub const fn admitted_forms(self) -> &'static [FormSpec] {
        match self {
            Self::Cdna3 => generated::cdna3::ADMITTED_FORMS,
            Self::Rdna4 => generated::rdna4::ADMITTED_FORMS,
        }
    }

    /// Admitted encoding specifications for this architecture.
    #[must_use]
    pub const fn admitted_encodings(self) -> &'static [EncodingSpec] {
        match self {
            Self::Cdna3 => generated::cdna3::ENCODINGS,
            Self::Rdna4 => generated::rdna4::ENCODINGS,
        }
    }
}

/// Complete, validated target descriptor for code generation and HSACO emission.
///
/// Fields are private so callers cannot construct invalid `(arch, wave_size, feature)` triples
/// (e.g., Wave32 on CDNA3 MI300X). Both ELF `e_flags` and `amdhsa.target` metadata strings are
/// generated from this single canonical representation.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AmdTarget {
    arch: AmdArch,
    wave_size: u8,
    code_object_version: u8,
    xnack: Option<bool>,
    sramecc: Option<bool>,
}

impl AmdTarget {
    /// Constructs a validated target descriptor.
    ///
    /// # Errors
    /// Returns [`IsaError::InvalidTargetWaveSize`] if `wave_size` is unsupported by `arch`.
    pub const fn new(arch: AmdArch, wave_size: u8) -> Result<Self, IsaError> {
        let valid = match arch {
            AmdArch::Cdna3 => wave_size == 64,
            AmdArch::Rdna4 => wave_size == 32 || wave_size == 64,
        };
        if !valid {
            return Err(IsaError::InvalidTargetWaveSize { arch, wave_size });
        }
        Ok(Self {
            arch,
            wave_size,
            code_object_version: 5,
            xnack: None,
            sramecc: None,
        })
    }

    /// Default MI300X (`gfx942:sramecc+`, CDNA3, wave64, COv5) target.
    #[must_use]
    pub const fn mi300x() -> Self {
        Self {
            arch: AmdArch::Cdna3,
            wave_size: 64,
            code_object_version: 5,
            xnack: None,
            sramecc: Some(true),
        }
    }

    /// Default RX 9070 XT (`gfx1201`, RDNA4, wave32, COv5) target.
    #[must_use]
    pub const fn rx9070xt_wave32() -> Self {
        Self {
            arch: AmdArch::Rdna4,
            wave_size: 32,
            code_object_version: 5,
            xnack: None,
            sramecc: None,
        }
    }

    /// Explicit wave64 RX 9070 XT (`gfx1201`, RDNA4, wave64, COv5) target.
    #[must_use]
    pub const fn rx9070xt_wave64() -> Self {
        Self {
            arch: AmdArch::Rdna4,
            wave_size: 64,
            code_object_version: 5,
            xnack: None,
            sramecc: None,
        }
    }

    /// Target ISA family.
    #[must_use]
    pub const fn arch(self) -> AmdArch {
        self.arch
    }

    /// Physical wavefront width (`64` for CDNA3; `32` or `64` for RDNA4).
    #[must_use]
    pub const fn wave_size(self) -> u8 {
        self.wave_size
    }

    /// AMDHSA code object ABI version (`5` for COv5).
    #[must_use]
    pub const fn code_object_version(self) -> u8 {
        self.code_object_version
    }

    /// Optional XNACK target feature (`Some(true)` = `xnack+`, `Some(false)` = `xnack-`, `None` = any).
    #[must_use]
    pub const fn xnack(self) -> Option<bool> {
        self.xnack
    }

    /// Optional SRAM ECC target feature (`Some(true)` = `sramecc+`, `Some(false)` = `sramecc-`, `None` = any).
    #[must_use]
    pub const fn sramecc(self) -> Option<bool> {
        self.sramecc
    }

    /// Returns whether this architecture exposes the XNACK target feature.
    #[must_use]
    pub const fn supports_xnack(self) -> bool {
        matches!(self.arch, AmdArch::Cdna3)
    }

    /// Returns whether this architecture exposes the SRAM ECC target feature.
    #[must_use]
    pub const fn supports_sramecc(self) -> bool {
        matches!(self.arch, AmdArch::Cdna3)
    }

    /// Sets the XNACK feature on architectures that support it.
    ///
    /// # Errors
    /// Returns [`IsaError::UnsupportedTargetFeature`] on architectures without XNACK (e.g. RDNA4).
    pub const fn with_xnack(mut self, xnack: Option<bool>) -> Result<Self, IsaError> {
        if xnack.is_some() && !self.supports_xnack() {
            return Err(IsaError::UnsupportedTargetFeature {
                arch: self.arch,
                feature: "xnack",
            });
        }
        self.xnack = xnack;
        Ok(self)
    }

    /// Sets the SRAM ECC feature on architectures that support it.
    ///
    /// # Errors
    /// Returns [`IsaError::UnsupportedTargetFeature`] on architectures without SRAM ECC (e.g. RDNA4).
    pub const fn with_sramecc(mut self, sramecc: Option<bool>) -> Result<Self, IsaError> {
        if sramecc.is_some() && !self.supports_sramecc() {
            return Err(IsaError::UnsupportedTargetFeature {
                arch: self.arch,
                feature: "sramecc",
            });
        }
        self.sramecc = sramecc;
        Ok(self)
    }

    /// Re-validates all target invariants at public compilation, verification, and simulation
    /// boundaries.
    ///
    /// # Errors
    /// Returns [`IsaError`] if wave size, code object version, or target features are illegal.
    pub const fn validate(self) -> Result<(), IsaError> {
        let wave_ok = match self.arch {
            AmdArch::Cdna3 => self.wave_size == 64,
            AmdArch::Rdna4 => self.wave_size == 32 || self.wave_size == 64,
        };
        if !wave_ok {
            return Err(IsaError::InvalidTargetWaveSize {
                arch: self.arch,
                wave_size: self.wave_size,
            });
        }
        if self.code_object_version != 5 {
            return Err(IsaError::InvalidCodeObjectVersion(self.code_object_version));
        }
        if self.xnack.is_some() && !self.supports_xnack() {
            return Err(IsaError::UnsupportedTargetFeature {
                arch: self.arch,
                feature: "xnack",
            });
        }
        if self.sramecc.is_some() && !self.supports_sramecc() {
            return Err(IsaError::UnsupportedTargetFeature {
                arch: self.arch,
                feature: "sramecc",
            });
        }
        Ok(())
    }

    /// Canonical ELF `e_flags` value (`EF_AMDGPU_MACH | EF_AMDGPU_FEATURE_*_V4`) per
    /// `AMDGPUUsage.html`. Derived from the same feature set as [`Self::target_id`].
    #[must_use]
    pub const fn elf_flags(self) -> u32 {
        let mut flags = self.arch.elf_mach();
        if self.supports_xnack() {
            let xnack_bits: u32 = match self.xnack {
                None => 1,        // ANY
                Some(false) => 2, // OFF
                Some(true) => 3,  // ON
            };
            flags |= xnack_bits << 8;
        }
        if self.supports_sramecc() {
            let ecc_bits: u32 = match self.sramecc {
                None => 1,        // ANY
                Some(false) => 2, // OFF
                Some(true) => 3,  // ON
            };
            flags |= ecc_bits << 10;
        }
        flags
    }

    /// Canonical AMDHSA `amdhsa.target` target-ID string matching Clang/LLD COv5 metadata
    /// (features ordered canonically as `:sramecc{+|-}` then `:xnack{+|-}`).
    #[must_use]
    pub fn target_id(self) -> String {
        let mut s = format!("amdgcn-amd-amdhsa-unknown-{}", self.arch.processor());
        if self.supports_sramecc() {
            match self.sramecc {
                Some(true) => s.push_str(":sramecc+"),
                Some(false) => s.push_str(":sramecc-"),
                None => {}
            }
        }
        if self.supports_xnack() {
            match self.xnack {
                Some(true) => s.push_str(":xnack+"),
                Some(false) => s.push_str(":xnack-"),
                None => {}
            }
        }
        s
    }
}

/// Scalar GPR (`s0..=s101` on CDNA3, `s0..=s105` on RDNA4).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Sgpr(pub u8);

/// Even-aligned 64-bit SGPR pair `s[base : base+1]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SgprPair(pub u8);

/// Quad-aligned 128-bit SGPR tuple `s[base : base+3]`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct SgprQuad(pub u8);

/// Vector GPR (`v0..=v255`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Vgpr(pub u8);

/// Scalar source operand (8-bit encoding space `0..=255`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ScalarSrc {
    Sgpr(Sgpr),
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    /// Inline integer constant in `-16..=64` (zero extra words).
    InlineInt(i8),
    /// 32-bit literal constant (`0xff` + extra 32-bit word).
    Literal(u32),
}

impl ScalarSrc {
    /// Chooses `InlineInt` when `val` fits in `-16..=64`, otherwise `Literal`.
    #[must_use]
    pub const fn from_u32(val: u32) -> Self {
        if val <= 64 {
            Self::InlineInt(val as i8)
        } else if val >= 0xffff_fff0 {
            Self::InlineInt((val as i32) as i8)
        } else {
            Self::Literal(val)
        }
    }

    /// Returns the literal payload if this operand is `ScalarSrc::Literal`.
    #[must_use]
    pub const fn literal_value(self) -> Option<u32> {
        match self {
            Self::Literal(v) => Some(v),
            _ => None,
        }
    }
}

/// Vector source operand (9-bit encoding space `0..=511`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum VecSrc {
    Scalar(ScalarSrc),
    Vgpr(Vgpr),
}

impl VecSrc {
    #[must_use]
    pub const fn from_u32(val: u32) -> Self {
        Self::Scalar(ScalarSrc::from_u32(val))
    }

    #[must_use]
    pub const fn literal_value(self) -> Option<u32> {
        match self {
            Self::Scalar(s) => s.literal_value(),
            Self::Vgpr(_) => None,
        }
    }
}

/// Decoded CDNA3 `s_waitcnt` immediate (`None` = do not wait on that counter).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Cdna3WaitCnt {
    /// Vector memory counter (`0..=63`, split across `simm16[3:0]` and `simm16[15:14]`).
    pub vmcnt: Option<u8>,
    /// Export counter (`0..=7`, `simm16[6:4]`).
    pub expcnt: Option<u8>,
    /// Scalar/LDS/GDS/message counter (`0..=15`, `simm16[11:8]`).
    pub lgkmcnt: Option<u8>,
}

impl Cdna3WaitCnt {
    #[must_use]
    pub const fn lgkmcnt(n: u8) -> Self {
        Self {
            vmcnt: None,
            expcnt: None,
            lgkmcnt: Some(n),
        }
    }

    #[must_use]
    pub const fn vmcnt(n: u8) -> Self {
        Self {
            vmcnt: Some(n),
            expcnt: None,
            lgkmcnt: None,
        }
    }

    #[must_use]
    pub const fn all_zero() -> Self {
        Self {
            vmcnt: Some(0),
            expcnt: Some(0),
            lgkmcnt: Some(0),
        }
    }

    /// Encodes into the CDNA3 `s_waitcnt` 16-bit immediate.
    ///
    /// # Errors
    /// Returns [`IsaError::OperandOutOfRange`] if any counter exceeds its hardware bit width.
    pub const fn encode_simm16(self) -> Result<u16, IsaError> {
        let vm = match self.vmcnt {
            Some(v) if v <= 63 => v,
            Some(v) => {
                return Err(IsaError::OperandOutOfRange {
                    field: "vmcnt",
                    value: v as i64,
                    min: 0,
                    max: 63,
                });
            }
            None => 0x3f,
        };
        let exp = match self.expcnt {
            Some(e) if e <= 7 => e,
            Some(e) => {
                return Err(IsaError::OperandOutOfRange {
                    field: "expcnt",
                    value: e as i64,
                    min: 0,
                    max: 7,
                });
            }
            None => 0x7,
        };
        let lgkm = match self.lgkmcnt {
            Some(l) if l <= 15 => l,
            Some(l) => {
                return Err(IsaError::OperandOutOfRange {
                    field: "lgkmcnt",
                    value: l as i64,
                    min: 0,
                    max: 15,
                });
            }
            None => 0xf,
        };
        let vm_lo = (vm & 0x0f) as u16;
        let vm_hi = ((vm >> 4) & 0x03) as u16;
        // Unused bits [13:12] and [7] are set to 0 per LLVM MC / CDNA3 ISA manual.
        Ok(vm_lo | ((exp as u16) << 4) | ((lgkm as u16) << 8) | (vm_hi << 14))
    }

    /// Decodes a CDNA3 `s_waitcnt` 16-bit immediate, rejecting reserved bits `[7]` and `[13:12]`.
    ///
    /// # Errors
    /// Returns [`IsaError::ReservedBitsSet`] if reserved bits are nonzero.
    pub const fn decode_simm16(simm16: u16, offset: usize) -> Result<Self, IsaError> {
        if (simm16 & 0x3080) != 0 {
            return Err(IsaError::ReservedBitsSet {
                arch: AmdArch::Cdna3,
                offset,
                encoding: "ENC_SOPP(S_WAITCNT)",
            });
        }
        let vm = ((simm16 & 0x0f) | (((simm16 >> 14) & 0x03) << 4)) as u8;
        let exp = ((simm16 >> 4) & 0x07) as u8;
        let lgkm = ((simm16 >> 8) & 0x0f) as u8;
        Ok(Self {
            vmcnt: if vm == 0x3f { None } else { Some(vm) },
            expcnt: if exp == 0x7 { None } else { Some(exp) },
            lgkmcnt: if lgkm == 0xf { None } else { Some(lgkm) },
        })
    }
}

/// Admitted AMD GPU instruction set spanning CDNA3 (`gfx942`) and RDNA4 (`gfx1201`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AmdInst {
    // --- Control & Waits ---
    SEndpgm,
    SNop {
        count: u8,
    },
    /// CDNA3 combined counter wait (`s_waitcnt`).
    SWaitCnt(Cdna3WaitCnt),
    /// RDNA4 load counter wait (`s_wait_loadcnt`).
    SWaitLoadCnt(u8),
    /// RDNA4 store counter wait (`s_wait_storecnt`).
    SWaitStoreCnt(u8),
    /// RDNA4 scalar/constant memory counter wait (`s_wait_kmcnt`).
    SWaitKmCnt(u8),
    /// RDNA4 LDS/DS counter wait (`s_wait_dscnt`).
    SWaitDsCnt(u8),
    /// RDNA4 ALU hazard wait (`s_wait_alu`).
    SWaitAlu(u16),

    // --- Scalar Memory (Kernarg / Read-only Loads) ---
    /// 64-bit scalar load (`s_load_dwordx2` on CDNA3, `s_load_b64` on RDNA4).
    SLoad64 {
        dst: SgprPair,
        base: SgprPair,
        offset: i32,
    },
    /// 128-bit scalar load (`s_load_dwordx4` on CDNA3, `s_load_b128` on RDNA4).
    SLoad128 {
        dst: SgprQuad,
        base: SgprPair,
        offset: i32,
    },

    // --- Scalar ALU ---
    SMovB32 {
        dst: Sgpr,
        src: ScalarSrc,
    },
    /// Wrapping/carry-out unsigned 32-bit scalar add (`s_add_u32` on CDNA3, `s_add_co_u32` on RDNA4).
    SAddU32 {
        dst: Sgpr,
        lhs: ScalarSrc,
        rhs: ScalarSrc,
    },
    /// Carry-in unsigned 32-bit scalar add (`s_addc_u32` on CDNA3, `s_add_co_ci_u32` on RDNA4).
    SAddcU32 {
        dst: Sgpr,
        lhs: ScalarSrc,
        rhs: ScalarSrc,
    },
    SLshlB32 {
        dst: Sgpr,
        src: ScalarSrc,
        shift: ScalarSrc,
    },
    SAndB32 {
        dst: Sgpr,
        lhs: ScalarSrc,
        rhs: ScalarSrc,
    },
    SOrB32 {
        dst: Sgpr,
        lhs: ScalarSrc,
        rhs: ScalarSrc,
    },
    SXorB32 {
        dst: Sgpr,
        lhs: ScalarSrc,
        rhs: ScalarSrc,
    },
    SMulI32 {
        dst: Sgpr,
        lhs: ScalarSrc,
        rhs: ScalarSrc,
    },

    // --- Vector ALU, Compare & Select ---
    VMovB32 {
        dst: Vgpr,
        src: VecSrc,
    },
    /// Wrapping 32-bit vector add (`v_add_u32` on CDNA3, `v_add_nc_u32` on RDNA4).
    VAddU32 {
        dst: Vgpr,
        lhs: VecSrc,
        rhs: Vgpr,
    },
    /// IEEE-754 single-precision vector add (`v_add_f32_e32`).
    VAddF32 {
        dst: Vgpr,
        lhs: VecSrc,
        rhs: Vgpr,
    },
    VLshlrevB32 {
        dst: Vgpr,
        shift: VecSrc,
        src: Vgpr,
    },
    VAndB32 {
        dst: Vgpr,
        lhs: VecSrc,
        rhs: Vgpr,
    },
    VOrB32 {
        dst: Vgpr,
        lhs: VecSrc,
        rhs: Vgpr,
    },
    VXorB32 {
        dst: Vgpr,
        lhs: VecSrc,
        rhs: Vgpr,
    },
    /// Vector compare equal writing `vcc` (`vcc_lo` on RDNA4 wave32).
    VCmpEqU32 {
        lhs: VecSrc,
        rhs: Vgpr,
    },
    /// Vector compare not-equal writing `vcc` (`vcc_lo` on RDNA4 wave32).
    VCmpNeU32 {
        lhs: VecSrc,
        rhs: Vgpr,
    },
    /// Conditional select using `vcc`: `dst = vcc[lane] ? true_src : false_src`.
    VCndMaskB32 {
        dst: Vgpr,
        false_src: VecSrc,
        true_src: Vgpr,
    },
    /// 32-bit vector multiply low (`v_mul_lo_u32`, VOP3, no literals).
    VMulLoU32 {
        dst: Vgpr,
        lhs: VecSrc,
        rhs: VecSrc,
    },

    // --- Lane Exchange / Subgroup ---
    /// Read VGPR from a wave-uniform lane index into an SGPR (`v_readlane_b32`, VOP3).
    VReadlaneB32 {
        dst: Sgpr,
        src: Vgpr,
        lane: ScalarSrc,
    },
    /// Backward cross-lane permute (`ds_bpermute_b32`, addresses bytes = `lane * 4`).
    DsBpermuteB32 {
        dst: Vgpr,
        addr: Vgpr,
        data: Vgpr,
        offset: u16,
    },

    // --- Global Memory (32-bit aligned, SGPR 64-bit base + VGPR 32-bit byte offset) ---
    /// 32-bit global load (`global_load_dword` on CDNA3, `global_load_b32` on RDNA4).
    GlobalLoadU32 {
        dst: Vgpr,
        vaddr: Vgpr,
        saddr: SgprPair,
        offset: i32,
    },
    /// 32-bit global store (`global_store_dword` on CDNA3, `global_store_b32` on RDNA4).
    GlobalStoreU32 {
        vaddr: Vgpr,
        data: Vgpr,
        saddr: SgprPair,
        offset: i32,
    },
}

/// Errors returned by target construction, encoding, or decoding.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IsaError {
    InvalidTargetWaveSize {
        arch: AmdArch,
        wave_size: u8,
    },
    UnsupportedTargetFeature {
        arch: AmdArch,
        feature: &'static str,
    },
    InvalidCodeObjectVersion(u8),
    UnsupportedForTarget {
        arch: AmdArch,
        instruction: &'static str,
    },
    InvalidRegister {
        arch: AmdArch,
        kind: &'static str,
        reg: u8,
        max: u8,
    },
    UnalignedRegisterTuple {
        kind: &'static str,
        base: u8,
        align: u8,
    },
    OperandOutOfRange {
        field: &'static str,
        value: i64,
        min: i64,
        max: i64,
    },
    LiteralNotAllowed {
        instruction: &'static str,
        operand: &'static str,
    },
    ConflictingLiterals {
        instruction: &'static str,
        first: u32,
        second: u32,
    },
    ConstantBusViolation {
        arch: AmdArch,
        instruction: &'static str,
    },
    TruncatedInstruction {
        arch: AmdArch,
        offset: usize,
        need_bytes: usize,
        avail_bytes: usize,
    },
    UnknownOpcode {
        arch: AmdArch,
        offset: usize,
        word0: u32,
    },
    InvalidOperandEncoding {
        arch: AmdArch,
        offset: usize,
        field: &'static str,
        raw: u16,
    },
    ReservedBitsSet {
        arch: AmdArch,
        offset: usize,
        encoding: &'static str,
    },
}

impl fmt::Display for IsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTargetWaveSize { arch, wave_size } => {
                write!(
                    f,
                    "wave_size {wave_size} is unsupported on {}",
                    arch.processor()
                )
            }
            Self::UnsupportedTargetFeature { arch, feature } => {
                write!(
                    f,
                    "target feature `{feature}` is unsupported on {}",
                    arch.processor()
                )
            }
            Self::InvalidCodeObjectVersion(v) => {
                write!(f, "unsupported AMDHSA code object version {v} (expected 5)")
            }
            Self::UnsupportedForTarget { arch, instruction } => {
                write!(
                    f,
                    "instruction `{instruction}` is unsupported on {}",
                    arch.processor()
                )
            }
            Self::InvalidRegister {
                arch,
                kind,
                reg,
                max,
            } => {
                write!(
                    f,
                    "{kind} index {reg} exceeds maximum {max} on {}",
                    arch.processor()
                )
            }
            Self::UnalignedRegisterTuple { kind, base, align } => {
                write!(
                    f,
                    "{kind} base s{base} must be aligned to a multiple of {align}"
                )
            }
            Self::OperandOutOfRange {
                field,
                value,
                min,
                max,
            } => {
                write!(f, "operand `{field}` value {value} outside {min}..={max}")
            }
            Self::LiteralNotAllowed {
                instruction,
                operand,
            } => {
                write!(
                    f,
                    "32-bit literal not allowed in `{operand}` of `{instruction}`"
                )
            }
            Self::ConflictingLiterals {
                instruction,
                first,
                second,
            } => {
                write!(
                    f,
                    "`{instruction}` cannot encode two distinct literals ({first:#x} vs {second:#x})"
                )
            }
            Self::ConstantBusViolation { arch, instruction } => {
                write!(
                    f,
                    "`{instruction}` violates scalar constant-bus limit on {}",
                    arch.processor()
                )
            }
            Self::TruncatedInstruction {
                arch,
                offset,
                need_bytes,
                avail_bytes,
            } => {
                write!(
                    f,
                    "{} decode at byte {offset:#x}: truncated instruction (need {need_bytes} B, have {avail_bytes} B)",
                    arch.processor()
                )
            }
            Self::UnknownOpcode {
                arch,
                offset,
                word0,
            } => {
                write!(
                    f,
                    "{} decode at byte {offset:#x}: unrecognized or unsupported word0 {word0:#010x}",
                    arch.processor()
                )
            }
            Self::InvalidOperandEncoding {
                arch,
                offset,
                field,
                raw,
            } => {
                write!(
                    f,
                    "{} decode at byte {offset:#x}: illegal {field} encoding {raw:#x}",
                    arch.processor()
                )
            }
            Self::ReservedBitsSet {
                arch,
                offset,
                encoding,
            } => {
                write!(
                    f,
                    "{} decode at byte {offset:#x}: non-zero reserved/unsupported modifier bits in {encoding}",
                    arch.processor()
                )
            }
        }
    }
}

impl std::error::Error for IsaError {}
