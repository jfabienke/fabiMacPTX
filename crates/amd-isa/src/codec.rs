// SPDX-License-Identifier: MIT OR Apache-2.0
//! Table-driven encoder and strict bounded little-endian decoder for AMD CDNA3/4 and RDNA4.

use crate::generated::FormSpec;
use crate::{
    AmdArch, AmdInst, Cdna3WaitCnt, Fp64Op, IsaError, ScalarSrc, Sgpr, SgprPair, SgprQuad, VecSrc,
    Vgpr,
};

const SRC_VCC_LO: u8 = 106;
const SRC_VCC_HI: u8 = 107;
const SRC_NULL_RDNA4: u8 = 124;
const SRC_EXEC_LO: u8 = 126;
const SRC_EXEC_HI: u8 = 127;
const SRC_INLINE_ZERO: u16 = 128;
const SRC_LITERAL: u8 = 255;

fn find_form(
    arch: AmdArch,
    mnemonic: &'static str,
    encoding: &'static str,
) -> Result<&'static FormSpec, IsaError> {
    arch.admitted_forms()
        .iter()
        .find(|f| f.mnemonic == mnemonic && f.encoding == encoding)
        .ok_or(IsaError::UnsupportedForTarget {
            arch,
            instruction: mnemonic,
        })
}

fn has_literal_form(arch: AmdArch, mnemonic: &str, literal_encoding: &str) -> bool {
    arch.admitted_forms()
        .iter()
        .any(|f| f.mnemonic == mnemonic && f.encoding == literal_encoding && f.has_literal)
}

fn check_sgpr(arch: AmdArch, reg: Sgpr) -> Result<u8, IsaError> {
    let max = arch.max_sgpr();
    if reg.0 > max {
        return Err(IsaError::InvalidRegister {
            arch,
            kind: "SGPR",
            reg: reg.0,
            max,
        });
    }
    Ok(reg.0)
}

fn check_sgpr_pair(arch: AmdArch, pair: SgprPair) -> Result<u8, IsaError> {
    if !pair.0.is_multiple_of(2) {
        return Err(IsaError::UnalignedRegisterTuple {
            kind: "SGPR pair",
            base: pair.0,
            align: 2,
        });
    }
    let max = arch.max_sgpr();
    if pair.0.saturating_add(1) > max {
        return Err(IsaError::InvalidRegister {
            arch,
            kind: "SGPR pair",
            reg: pair.0.saturating_add(1),
            max,
        });
    }
    Ok(pair.0)
}

fn check_sgpr_quad(arch: AmdArch, quad: SgprQuad) -> Result<u8, IsaError> {
    if !quad.0.is_multiple_of(4) {
        return Err(IsaError::UnalignedRegisterTuple {
            kind: "SGPR quad",
            base: quad.0,
            align: 4,
        });
    }
    let max = arch.max_sgpr();
    if quad.0.saturating_add(3) > max {
        return Err(IsaError::InvalidRegister {
            arch,
            kind: "SGPR quad",
            reg: quad.0.saturating_add(3),
            max,
        });
    }
    Ok(quad.0)
}

fn encode_scalar_src(arch: AmdArch, src: ScalarSrc) -> Result<(u8, Option<u32>), IsaError> {
    match src {
        ScalarSrc::Sgpr(r) => Ok((check_sgpr(arch, r)?, None)),
        ScalarSrc::VccLo => Ok((SRC_VCC_LO, None)),
        ScalarSrc::VccHi => Ok((SRC_VCC_HI, None)),
        ScalarSrc::ExecLo => Ok((SRC_EXEC_LO, None)),
        ScalarSrc::ExecHi => Ok((SRC_EXEC_HI, None)),
        ScalarSrc::InlineInt(v) => {
            if (0..=64).contains(&v) {
                Ok((128 + v as u8, None))
            } else if (-16..=-1).contains(&v) {
                Ok((192 + (-v) as u8, None))
            } else {
                Err(IsaError::OperandOutOfRange {
                    field: "inline_int",
                    value: i64::from(v),
                    min: -16,
                    max: 64,
                })
            }
        }
        ScalarSrc::Literal(v) => Ok((SRC_LITERAL, Some(v))),
    }
}

fn decode_scalar_src(
    arch: AmdArch,
    offset: usize,
    field: &'static str,
    raw: u8,
    literal: Option<u32>,
) -> Result<ScalarSrc, IsaError> {
    if raw <= arch.max_sgpr() {
        return Ok(ScalarSrc::Sgpr(Sgpr(raw)));
    }
    match raw {
        SRC_VCC_LO => Ok(ScalarSrc::VccLo),
        SRC_VCC_HI => Ok(ScalarSrc::VccHi),
        SRC_EXEC_LO => Ok(ScalarSrc::ExecLo),
        SRC_EXEC_HI => Ok(ScalarSrc::ExecHi),
        128..=192 => Ok(ScalarSrc::InlineInt((raw - 128) as i8)),
        193..=208 => Ok(ScalarSrc::InlineInt(-((raw - 192) as i8))),
        SRC_LITERAL => match literal {
            Some(v) => Ok(ScalarSrc::Literal(v)),
            None => Err(IsaError::InvalidOperandEncoding {
                arch,
                offset,
                field,
                raw: u16::from(raw),
            }),
        },
        _ => Err(IsaError::InvalidOperandEncoding {
            arch,
            offset,
            field,
            raw: u16::from(raw),
        }),
    }
}

fn encode_vec_src(arch: AmdArch, src: VecSrc) -> Result<(u16, Option<u32>), IsaError> {
    match src {
        VecSrc::Scalar(s) => {
            let (code, lit) = encode_scalar_src(arch, s)?;
            Ok((u16::from(code), lit))
        }
        VecSrc::Vgpr(v) => Ok((256 + u16::from(v.0), None)),
    }
}

fn decode_vec_src(
    arch: AmdArch,
    offset: usize,
    field: &'static str,
    raw: u16,
    literal: Option<u32>,
) -> Result<VecSrc, IsaError> {
    if (256..=511).contains(&raw) {
        return Ok(VecSrc::Vgpr(Vgpr((raw - 256) as u8)));
    }
    if raw <= 255 {
        return Ok(VecSrc::Scalar(decode_scalar_src(
            arch, offset, field, raw as u8, literal,
        )?));
    }
    Err(IsaError::InvalidOperandEncoding {
        arch,
        offset,
        field,
        raw,
    })
}

fn push_u32(out: &mut Vec<u8>, word: u32) {
    out.extend_from_slice(&word.to_le_bytes());
}

fn read_u32(
    arch: AmdArch,
    bytes: &[u8],
    base_offset: usize,
    word_idx: usize,
) -> Result<u32, IsaError> {
    let start = word_idx * 4;
    let end = start + 4;
    if bytes.len() < end {
        return Err(IsaError::TruncatedInstruction {
            arch,
            offset: base_offset,
            need_bytes: end,
            avail_bytes: bytes.len(),
        });
    }
    Ok(u32::from_le_bytes([
        bytes[start],
        bytes[start + 1],
        bytes[start + 2],
        bytes[start + 3],
    ]))
}

fn encode_sop2(
    arch: AmdArch,
    mnemonic: &'static str,
    dst: Sgpr,
    lhs: ScalarSrc,
    rhs: ScalarSrc,
    out: &mut Vec<u8>,
) -> Result<(), IsaError> {
    let d = check_sgpr(arch, dst)?;
    let (s0, lit0) = encode_scalar_src(arch, lhs)?;
    let (s1, lit1) = encode_scalar_src(arch, rhs)?;
    let literal = match (lit0, lit1) {
        (None, None) => None,
        (Some(v), None) => {
            if !has_literal_form(arch, mnemonic, "SOP2_INST_LITERAL") {
                return Err(IsaError::LiteralNotAllowed {
                    instruction: mnemonic,
                    operand: "lhs",
                });
            }
            Some(v)
        }
        (None, Some(v)) => {
            if !has_literal_form(arch, mnemonic, "SOP2_INST_LITERAL") {
                return Err(IsaError::LiteralNotAllowed {
                    instruction: mnemonic,
                    operand: "rhs",
                });
            }
            Some(v)
        }
        (Some(a), Some(b)) if a == b => {
            if !has_literal_form(arch, mnemonic, "SOP2_INST_LITERAL") {
                return Err(IsaError::LiteralNotAllowed {
                    instruction: mnemonic,
                    operand: "lhs/rhs",
                });
            }
            Some(a)
        }
        (Some(first), Some(second)) => {
            return Err(IsaError::ConflictingLiterals {
                instruction: mnemonic,
                first,
                second,
            });
        }
    };
    let form = find_form(arch, mnemonic, "ENC_SOP2")?;
    let w0 = form.match_bits_w0 | u32::from(s0) | (u32::from(s1) << 8) | (u32::from(d) << 16);
    push_u32(out, w0);
    if let Some(lit) = literal {
        push_u32(out, lit);
    }
    Ok(())
}

/// Distinct scalar constant-bus operand identities for VALU legality checking.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ConstBusSource {
    Sgpr(u8),
    VccLo,
    VccHi,
    ExecLo,
    ExecHi,
    ImplicitVcc,
    Literal(u32),
}

/// Centralized VALU scalar constant-bus legality check shared by encoder and decoder.
///
/// - CDNA3/4 (`gfx942` and `gfx950`) allows at most **1** distinct constant-bus source across all explicit
///   sources and implicit scalar reads (`VCC` on `V_CNDMASK_B32`). Two occurrences of the exact
///   same SGPR (e.g. `v_mul_lo_u32 v0, s0, s0`) share 1 constant-bus read; inline integer
///   constants and VGPRs consume 0 constant-bus reads; 32-bit literals and implicit `VCC` each
///   consume a distinct constant-bus slot (verified against LLVM MC 23.1.5).
/// - RDNA4 (`gfx1201`) allows at most **2** distinct constant-bus sources (and at most 1 distinct
///   32-bit literal).
fn check_valu_constant_bus(
    arch: AmdArch,
    instruction: &'static str,
    sources: &[VecSrc],
    implicit_vcc: bool,
) -> Result<(), IsaError> {
    let mut seen: [Option<ConstBusSource>; 4] = [None; 4];
    let mut distinct = 0usize;
    let mut literal: Option<u32> = None;

    let mut record = |src: ConstBusSource| -> Result<(), IsaError> {
        if let ConstBusSource::Literal(v) = src {
            if let Some(prev) = literal
                && prev != v
            {
                return Err(IsaError::ConflictingLiterals {
                    instruction,
                    first: prev,
                    second: v,
                });
            }
            literal = Some(v);
        }
        if !seen[..distinct].contains(&Some(src)) {
            if distinct < seen.len() {
                seen[distinct] = Some(src);
            }
            distinct += 1;
        }
        Ok(())
    };

    if implicit_vcc {
        record(ConstBusSource::ImplicitVcc)?;
    }
    for &src in sources {
        match src {
            VecSrc::Vgpr(_) | VecSrc::Scalar(ScalarSrc::InlineInt(_)) => {}
            VecSrc::Scalar(ScalarSrc::Sgpr(r)) => record(ConstBusSource::Sgpr(r.0))?,
            VecSrc::Scalar(ScalarSrc::VccLo) => record(ConstBusSource::VccLo)?,
            VecSrc::Scalar(ScalarSrc::VccHi) => record(ConstBusSource::VccHi)?,
            VecSrc::Scalar(ScalarSrc::ExecLo) => record(ConstBusSource::ExecLo)?,
            VecSrc::Scalar(ScalarSrc::ExecHi) => record(ConstBusSource::ExecHi)?,
            VecSrc::Scalar(ScalarSrc::Literal(v)) => record(ConstBusSource::Literal(v))?,
        }
    }

    let limit = match arch {
        AmdArch::Cdna3 | AmdArch::Cdna4 => 1,
        AmdArch::Rdna4 => 2,
    };
    if distinct > limit {
        return Err(IsaError::ConstantBusViolation { arch, instruction });
    }
    Ok(())
}

fn encode_vop2(
    arch: AmdArch,
    mnemonic: &'static str,
    dst: Vgpr,
    lhs: VecSrc,
    rhs: Vgpr,
    out: &mut Vec<u8>,
) -> Result<(), IsaError> {
    let (s0, lit) = encode_vec_src(arch, lhs)?;
    if lit.is_some() && !has_literal_form(arch, mnemonic, "VOP2_INST_LITERAL") {
        return Err(IsaError::LiteralNotAllowed {
            instruction: mnemonic,
            operand: "lhs",
        });
    }
    let form = find_form(arch, mnemonic, "ENC_VOP2")?;
    let w0 =
        form.match_bits_w0 | u32::from(s0) | (u32::from(rhs.0) << 9) | (u32::from(dst.0) << 17);
    push_u32(out, w0);
    if let Some(v) = lit {
        push_u32(out, v);
    }
    Ok(())
}

fn encode_vopc(
    arch: AmdArch,
    mnemonic: &'static str,
    lhs: VecSrc,
    rhs: Vgpr,
    out: &mut Vec<u8>,
) -> Result<(), IsaError> {
    let (s0, lit) = encode_vec_src(arch, lhs)?;
    if lit.is_some() && !has_literal_form(arch, mnemonic, "VOPC_INST_LITERAL") {
        return Err(IsaError::LiteralNotAllowed {
            instruction: mnemonic,
            operand: "lhs",
        });
    }
    let form = find_form(arch, mnemonic, "ENC_VOPC")?;
    let w0 = form.match_bits_w0 | u32::from(s0) | (u32::from(rhs.0) << 9);
    push_u32(out, w0);
    if let Some(v) = lit {
        push_u32(out, v);
    }
    Ok(())
}

fn encode_smem(
    arch: AmdArch,
    mnemonic: &'static str,
    sdata: u8,
    base: SgprPair,
    offset: i32,
    out: &mut Vec<u8>,
) -> Result<(), IsaError> {
    let sbase = check_sgpr_pair(arch, base)? >> 1;
    let form = find_form(arch, mnemonic, "ENC_SMEM")?;
    match arch {
        AmdArch::Cdna3 | AmdArch::Cdna4 => {
            if !(0..=0x000f_ffff).contains(&offset) {
                return Err(IsaError::OperandOutOfRange {
                    field: "smem_offset",
                    value: i64::from(offset),
                    min: 0,
                    max: 0x000f_ffff,
                });
            }
            // IMM = 1 (bit 17), SOFFSET_EN = 0, SOFFSET = 0
            let w0 = form.match_bits_w0 | (1 << 17) | u32::from(sbase) | (u32::from(sdata) << 6);
            let w1 = offset as u32;
            push_u32(out, w0);
            push_u32(out, w1);
        }
        AmdArch::Rdna4 => {
            if !(-8_388_608..=8_388_607).contains(&offset) {
                return Err(IsaError::OperandOutOfRange {
                    field: "smem_ioffset",
                    value: i64::from(offset),
                    min: -8_388_608,
                    max: 8_388_607,
                });
            }
            // IOFFSET[23:0] in w1[23:0], SOFFSET = NULL (0x7c) in w1[31:25]
            let w0 = form.match_bits_w0 | u32::from(sbase) | (u32::from(sdata) << 6);
            let w1 = ((offset as u32) & 0x00ff_ffff) | (u32::from(SRC_NULL_RDNA4) << 25);
            push_u32(out, w0);
            push_u32(out, w1);
        }
    }
    Ok(())
}

/// Encodes a single admitted instruction for `arch` into little-endian bytes.
///
/// # Errors
/// Returns [`IsaError`] if the instruction is unsupported on `arch` or any operand violates
/// architectural legality/range/alignment rules.
pub fn encode_inst(arch: AmdArch, inst: AmdInst, out: &mut Vec<u8>) -> Result<(), IsaError> {
    match inst {
        AmdInst::SEndpgm => {
            let form = find_form(arch, "S_ENDPGM", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0);
        }
        AmdInst::SNop { count } => {
            if count > 15 {
                return Err(IsaError::OperandOutOfRange {
                    field: "nop_count",
                    value: i64::from(count),
                    min: 0,
                    max: 15,
                });
            }
            let form = find_form(arch, "S_NOP", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0 | u32::from(count));
        }
        AmdInst::SetRound64(mode) => {
            let f = find_form(arch, "S_SETREG_IMM32_B32", "SOPK_INST_LITERAL")?;
            if mode > 2 {
                return Err(IsaError::OperandOutOfRange {
                    field: "round64",
                    value: i64::from(mode),
                    min: 0,
                    max: 2,
                });
            }
            push_u32(out, f.match_bits_w0 | 0x881);
            push_u32(out, u32::from(mode));
        }
        AmdInst::SBarrier => push_u32(out, find_form(arch, "S_BARRIER", "ENC_SOPP")?.match_bits_w0),
        AmdInst::DsAtomic {
            dst, addr, data, ..
        }
        | AmdInst::DsAddReturn { dst, addr, data } => {
            inst.check_cooperative(arch)?;
            let f = find_form(
                arch,
                if let AmdInst::DsAtomic { op, .. } = inst {
                    op.mnemonic()
                } else {
                    "DS_ADD_RTN_U32"
                },
                "ENC_DS",
            )?;
            push_u32(out, f.match_bits_w0);
            push_u32(
                out,
                u32::from(addr.0) | (u32::from(data.0) << 8) | (u32::from(dst.0) << 24),
            );
        }
        AmdInst::DsAdd { addr, data } => {
            inst.check_cooperative(arch)?;
            let f = find_form(arch, "DS_ADD_U32", "ENC_DS")?;
            push_u32(out, f.match_bits_w0);
            push_u32(out, u32::from(addr.0) | (u32::from(data.0) << 8));
        }
        AmdInst::DsReadTr16 { addr, dst, offset } => {
            inst.check_cooperative(arch)?;
            let form = find_form(arch, "DS_READ_B64_TR_B16", "ENC_DS")?;
            push_u32(out, form.match_bits_w0 | u32::from(offset));
            push_u32(out, u32::from(addr.0) | (u32::from(dst.0) << 24));
        }
        AmdInst::DsSingle {
            write,
            addr,
            data,
            offset,
            ..
        }
        | AmdInst::Ds64 {
            write,
            addr,
            data,
            offset,
        } => {
            inst.check_cooperative(arch)?;
            let f = find_form(
                arch,
                match (inst, write) {
                    (AmdInst::DsSingle { bytes: 1, .. }, true) => "DS_WRITE_B8",
                    (AmdInst::DsSingle { bytes: 1, .. }, false) => "DS_READ_U8",
                    (AmdInst::DsSingle { bytes: 2, .. }, true) => "DS_WRITE_B16",
                    (AmdInst::DsSingle { bytes: 2, .. }, false) => "DS_READ_U16",
                    (AmdInst::DsSingle { .. }, true) => "DS_WRITE_B32",
                    (AmdInst::DsSingle { .. }, false) => "DS_READ_B32",
                    (_, true) => "DS_WRITE_B64",
                    (_, false) => "DS_READ_B64",
                },
                "ENC_DS",
            )?;
            push_u32(out, f.match_bits_w0 | u32::from(offset));
            push_u32(
                out,
                u32::from(addr.0) | (u32::from(data.0) << if write { 8 } else { 24 }),
            );
        }
        AmdInst::Matrix { kind, acc, a, b } => {
            inst.check_cooperative(arch)?;
            let f = find_form(arch, kind.mnemonic(), "VOP3P_MFMA")?;
            let src = |v: Vgpr| 256 + u32::from(v.0);
            let fmt = kind.format_selector();
            push_u32(out, f.match_bits_w0 | u32::from(acc.0) | fmt << 8);
            push_u32(out, src(a) | (src(b) << 9) | (src(acc) << 18) | fmt << 29);
        }
        AmdInst::SBranchScc1(delta) => {
            let form = find_form(arch, "S_CBRANCH_SCC1", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0 | u32::from(delta as u16));
        }
        AmdInst::VF64 { op, dst, a, b } => {
            inst.check_fp64(arch)?;
            let form = find_form(arch, op.mnemonic(), "ENC_VOP3")?;
            let src = |r: Vgpr| 256u32 + u32::from(r.0);
            push_u32(out, form.match_bits_w0 | u32::from(dst.0));
            push_u32(
                out,
                src(a) | (src(b) << 9) | (op.addend().map_or(0, src) << 18),
            );
        }
        AmdInst::VLshrrevB32 { dst, shift, src } => {
            encode_vop2(arch, "V_LSHRREV_B32", dst, shift, src, out)?
        }
        AmdInst::SWaitCnt(wc) => {
            if !arch.is_cdna() {
                return Err(IsaError::UnsupportedForTarget {
                    arch,
                    instruction: "S_WAITCNT",
                });
            }
            let form = find_form(arch, "S_WAITCNT", "ENC_SOPP")?;
            let simm16 = wc.encode_simm16()?;
            push_u32(out, form.match_bits_w0 | u32::from(simm16));
        }
        AmdInst::SWaitLoadCnt(n) => {
            if arch != AmdArch::Rdna4 {
                return Err(IsaError::UnsupportedForTarget {
                    arch,
                    instruction: "S_WAIT_LOADCNT",
                });
            }
            if n > 63 {
                return Err(IsaError::OperandOutOfRange {
                    field: "loadcnt",
                    value: i64::from(n),
                    min: 0,
                    max: 63,
                });
            }
            let form = find_form(arch, "S_WAIT_LOADCNT", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0 | u32::from(n));
        }
        AmdInst::SWaitStoreCnt(n) => {
            if arch != AmdArch::Rdna4 {
                return Err(IsaError::UnsupportedForTarget {
                    arch,
                    instruction: "S_WAIT_STORECNT",
                });
            }
            if n > 63 {
                return Err(IsaError::OperandOutOfRange {
                    field: "storecnt",
                    value: i64::from(n),
                    min: 0,
                    max: 63,
                });
            }
            let form = find_form(arch, "S_WAIT_STORECNT", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0 | u32::from(n));
        }
        AmdInst::SWaitKmCnt(n) => {
            if arch != AmdArch::Rdna4 {
                return Err(IsaError::UnsupportedForTarget {
                    arch,
                    instruction: "S_WAIT_KMCNT",
                });
            }
            if n > 31 {
                return Err(IsaError::OperandOutOfRange {
                    field: "kmcnt",
                    value: i64::from(n),
                    min: 0,
                    max: 31,
                });
            }
            let form = find_form(arch, "S_WAIT_KMCNT", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0 | u32::from(n));
        }
        AmdInst::SWaitDsCnt(n) => {
            if arch != AmdArch::Rdna4 {
                return Err(IsaError::UnsupportedForTarget {
                    arch,
                    instruction: "S_WAIT_DSCNT",
                });
            }
            if n > 63 {
                return Err(IsaError::OperandOutOfRange {
                    field: "dscnt",
                    value: i64::from(n),
                    min: 0,
                    max: 63,
                });
            }
            let form = find_form(arch, "S_WAIT_DSCNT", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0 | u32::from(n));
        }
        AmdInst::SWaitAlu(imm) => {
            if arch != AmdArch::Rdna4 {
                return Err(IsaError::UnsupportedForTarget {
                    arch,
                    instruction: "S_WAIT_ALU",
                });
            }
            let form = find_form(arch, "S_WAIT_ALU", "ENC_SOPP")?;
            push_u32(out, form.match_bits_w0 | u32::from(imm));
        }
        AmdInst::SLoad64 { dst, base, offset } => {
            let sdata = check_sgpr_pair(arch, dst)?;
            let mnem = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "S_LOAD_DWORDX2",
                AmdArch::Rdna4 => "S_LOAD_B64",
            };
            encode_smem(arch, mnem, sdata, base, offset, out)?;
        }
        AmdInst::SLoad128 { dst, base, offset } => {
            let sdata = check_sgpr_quad(arch, dst)?;
            let mnem = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "S_LOAD_DWORDX4",
                AmdArch::Rdna4 => "S_LOAD_B128",
            };
            encode_smem(arch, mnem, sdata, base, offset, out)?;
        }
        AmdInst::ExecMove { pair, restore } => {
            let p = check_sgpr_pair(arch, pair)?;
            let (dst, src) = if restore { (126, p) } else { (p, 126) };
            let form = find_form(arch, "S_MOV_B64", "ENC_SOP1")?;
            push_u32(
                out,
                form.match_bits_w0 | u32::from(src) | (u32::from(dst) << 16),
            );
        }
        AmdInst::SetM0(reg) => {
            inst.check_cooperative(arch)?;
            let src = reg.map(ScalarSrc::Sgpr).unwrap_or(ScalarSrc::InlineInt(-1));
            let (s0, _) = encode_scalar_src(arch, src)?;
            let form = find_form(arch, "S_MOV_B32", "ENC_SOP1")?;
            push_u32(out, form.match_bits_w0 | (124 << 16) | u32::from(s0));
        }
        AmdInst::GlobalLoadLdsX4 { vaddr, saddr } => {
            inst.check_cooperative(arch)?;
            let sa = check_sgpr_pair(arch, saddr)?;
            let form = find_form(arch, "GLOBAL_LOAD_LDS_DWORDX4", "ENC_FLAT_GLBL")?;
            push_u32(out, form.match_bits_w0);
            push_u32(out, u32::from(vaddr.0) | (u32::from(sa) << 16));
        }
        AmdInst::SMovB32 { dst, src } => {
            let d = check_sgpr(arch, dst)?;
            let (s0, lit) = encode_scalar_src(arch, src)?;
            let form = find_form(arch, "S_MOV_B32", "ENC_SOP1")?;
            let w0 = form.match_bits_w0 | u32::from(s0) | (u32::from(d) << 16);
            push_u32(out, w0);
            if let Some(v) = lit {
                push_u32(out, v);
            }
        }
        AmdInst::SAddU32 { dst, lhs, rhs } => {
            let mnem = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "S_ADD_U32",
                AmdArch::Rdna4 => "S_ADD_CO_U32",
            };
            encode_sop2(arch, mnem, dst, lhs, rhs, out)?;
        }
        AmdInst::SAddcU32 { dst, lhs, rhs } => {
            let mnem = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "S_ADDC_U32",
                AmdArch::Rdna4 => "S_ADD_CO_CI_U32",
            };
            encode_sop2(arch, mnem, dst, lhs, rhs, out)?;
        }
        AmdInst::SLshlB32 { dst, src, shift } => {
            encode_sop2(arch, "S_LSHL_B32", dst, src, shift, out)?;
        }
        AmdInst::SAndB32 { dst, lhs, rhs } => {
            encode_sop2(arch, "S_AND_B32", dst, lhs, rhs, out)?;
        }
        AmdInst::SOrB32 { dst, lhs, rhs } => {
            encode_sop2(arch, "S_OR_B32", dst, lhs, rhs, out)?;
        }
        AmdInst::SXorB32 { dst, lhs, rhs } => {
            encode_sop2(arch, "S_XOR_B32", dst, lhs, rhs, out)?;
        }
        AmdInst::SMulI32 { dst, lhs, rhs } => {
            encode_sop2(arch, "S_MUL_I32", dst, lhs, rhs, out)?;
        }
        AmdInst::VUnary { op, dst, src } => {
            op.check(arch, dst, src)?;
            let form = find_form(arch, op.mnemonic(), "ENC_VOP1")?;
            push_u32(
                out,
                form.match_bits_w0 | 256 | u32::from(src.0) | (u32::from(dst.0) << 17),
            );
        }
        AmdInst::VMovB32 { dst, src } => {
            let (s0, lit) = encode_vec_src(arch, src)?;
            let form = find_form(arch, "V_MOV_B32", "ENC_VOP1")?;
            let w0 = form.match_bits_w0 | u32::from(s0) | (u32::from(dst.0) << 17);
            push_u32(out, w0);
            if let Some(v) = lit {
                push_u32(out, v);
            }
        }
        AmdInst::VAddU32 { dst, lhs, rhs } => {
            let mnem = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "V_ADD_U32",
                AmdArch::Rdna4 => "V_ADD_NC_U32",
            };
            encode_vop2(arch, mnem, dst, lhs, rhs, out)?;
        }
        AmdInst::VSubU32 { dst, lhs, rhs } => encode_vop2(arch, "V_SUB_U32", dst, lhs, rhs, out)?,
        AmdInst::VMulF32 { dst, lhs, rhs } => encode_vop2(arch, "V_MUL_F32", dst, lhs, rhs, out)?,
        AmdInst::PermlaneSwap {
            dst,
            src,
            half_wave,
        } => {
            inst.check_cooperative(arch)?;
            let name = if half_wave {
                "V_PERMLANE32_SWAP_B32"
            } else {
                "V_PERMLANE16_SWAP_B32"
            };
            let f = find_form(arch, name, "ENC_VOP1")?;
            push_u32(
                out,
                f.match_bits_w0 | (u32::from(dst.0) << 17) | 256 | u32::from(src.0),
            );
        }
        AmdInst::DppAdd { reg, perm } => {
            inst.check_cooperative(arch)?;
            let f = find_form(arch, "V_ADD_U32", "VOP2_VOP_DPP")?;
            let r = u32::from(reg.0);
            push_u32(out, f.match_bits_w0 | (r << 17) | (r << 9));
            push_u32(out, 0xff00_0000 | (perm.control() << 8) | r);
        }
        AmdInst::PackedF32 { op, dst, a, b } => {
            inst.check_cooperative(arch)?;
            let f = find_form(arch, op.mnemonic(), "ENC_VOP3P")?;
            let src = |r: Vgpr| 256u32 + u32::from(r.0);
            push_u32(out, f.match_bits_w0 | 0x4000 | u32::from(dst.0));
            push_u32(
                out,
                0x1800_0000 | src(a) | (src(b) << 9) | (op.addend().map_or(0, src) << 18),
            );
        }
        AmdInst::VDot4U8 { dst, a, b, c } => {
            let f = find_form(arch, "V_DOT4_U32_U8", "ENC_VOP3P")?;
            let src = |r: Vgpr| 256u32 + u32::from(r.0);
            // OP_SEL_HI defaults to 111 on packed instructions.
            push_u32(out, f.match_bits_w0 | 0x4000 | u32::from(dst.0));
            push_u32(out, 0x1800_0000 | src(a) | (src(b) << 9) | (src(c) << 18));
        }
        AmdInst::VFmaF32 { dst, a, b, c } => {
            let f = find_form(arch, "V_FMA_F32", "ENC_VOP3")?;
            let src = |r: Vgpr| 256u32 + u32::from(r.0);
            push_u32(out, f.match_bits_w0 | u32::from(dst.0));
            push_u32(out, src(a) | (src(b) << 9) | (src(c) << 18));
        }
        AmdInst::VAddF32 { dst, lhs, rhs } => {
            encode_vop2(arch, "V_ADD_F32", dst, lhs, rhs, out)?;
        }
        AmdInst::VLshlrevB32 { dst, shift, src } => {
            encode_vop2(arch, "V_LSHLREV_B32", dst, shift, src, out)?;
        }
        AmdInst::VAndB32 { dst, lhs, rhs } => {
            encode_vop2(arch, "V_AND_B32", dst, lhs, rhs, out)?;
        }
        AmdInst::VOrB32 { dst, lhs, rhs } => {
            encode_vop2(arch, "V_OR_B32", dst, lhs, rhs, out)?;
        }
        AmdInst::VXorB32 { dst, lhs, rhs } => {
            encode_vop2(arch, "V_XOR_B32", dst, lhs, rhs, out)?;
        }
        AmdInst::VCmpLt {
            lhs,
            rhs,
            signed,
            mask,
        } => {
            let m = match (signed, mask) {
                (true, true) => "V_CMPX_LT_I32",
                (false, true) => "V_CMPX_LT_U32",
                (true, false) => "V_CMP_LT_I32",
                (false, false) => "V_CMP_LT_U32",
            };
            encode_vopc(arch, m, lhs, rhs, out)?;
        }
        AmdInst::VCmpEqU32 { lhs, rhs } => {
            encode_vopc(arch, "V_CMP_EQ_U32", lhs, rhs, out)?;
        }
        AmdInst::VCmpNeU32 { lhs, rhs } => {
            encode_vopc(arch, "V_CMP_NE_U32", lhs, rhs, out)?;
        }
        AmdInst::VCndMaskB32 {
            dst,
            false_src,
            true_src,
        } => {
            check_valu_constant_bus(
                arch,
                "V_CNDMASK_B32",
                &[false_src, VecSrc::Vgpr(true_src)],
                true,
            )?;
            encode_vop2(arch, "V_CNDMASK_B32", dst, false_src, true_src, out)?;
        }
        AmdInst::VTernary { op, dst, src } => {
            let name = op.mnemonic();
            let form = find_form(arch, name, "ENC_VOP3")?;
            check_valu_constant_bus(arch, name, &src, false)?;
            let mut word = 0;
            for (i, operand) in src.into_iter().enumerate() {
                let (bits, literal) = encode_vec_src(arch, operand)?;
                if literal.is_some() {
                    return Err(IsaError::LiteralNotAllowed {
                        instruction: name,
                        operand: ["src0", "src1", "src2"][i],
                    });
                }
                word |= u32::from(bits) << (9 * i);
            }
            push_u32(out, form.match_bits_w0 | u32::from(dst.0));
            push_u32(out, word);
        }
        AmdInst::VMulLoU32 { dst, lhs, rhs } => {
            if lhs.literal_value().is_some() {
                return Err(IsaError::LiteralNotAllowed {
                    instruction: "V_MUL_LO_U32",
                    operand: "lhs",
                });
            }
            if rhs.literal_value().is_some() {
                return Err(IsaError::LiteralNotAllowed {
                    instruction: "V_MUL_LO_U32",
                    operand: "rhs",
                });
            }
            check_valu_constant_bus(arch, "V_MUL_LO_U32", &[lhs, rhs], false)?;
            let (s0, _) = encode_vec_src(arch, lhs)?;
            let (s1, _) = encode_vec_src(arch, rhs)?;
            let src2 = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => 0u32,
                AmdArch::Rdna4 => u32::from(SRC_INLINE_ZERO),
            };
            let form = find_form(arch, "V_MUL_LO_U32", "ENC_VOP3")?;
            let w0 = form.match_bits_w0 | u32::from(dst.0);
            let w1 = u32::from(s0) | (u32::from(s1) << 9) | (src2 << 18);
            push_u32(out, w0);
            push_u32(out, w1);
        }
        AmdInst::VReadlaneB32 { dst, src, lane } => {
            let d = check_sgpr(arch, dst)?;
            if lane.literal_value().is_some() {
                return Err(IsaError::LiteralNotAllowed {
                    instruction: "V_READLANE_B32",
                    operand: "lane",
                });
            }
            let (s1, _) = encode_scalar_src(arch, lane)?;
            let s0 = 256u32 + u32::from(src.0);
            let src2 = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => 0u32,
                AmdArch::Rdna4 => u32::from(SRC_INLINE_ZERO),
            };
            let form = find_form(arch, "V_READLANE_B32", "ENC_VOP3")?;
            let w0 = form.match_bits_w0 | u32::from(d);
            let w1 = s0 | (u32::from(s1) << 9) | (src2 << 18);
            push_u32(out, w0);
            push_u32(out, w1);
        }
        AmdInst::DsBpermuteB32 {
            dst,
            addr,
            data,
            offset,
        } => {
            let enc = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "ENC_DS",
                AmdArch::Rdna4 => "ENC_VDS",
            };
            let form = find_form(arch, "DS_BPERMUTE_B32", enc)?;
            let w0 = form.match_bits_w0 | u32::from(offset);
            let w1 = u32::from(addr.0) | (u32::from(data.0) << 8) | (u32::from(dst.0) << 24);
            push_u32(out, w0);
            push_u32(out, w1);
        }
        AmdInst::GlobalAtomic {
            op,
            dst,
            vaddr,
            data,
            saddr,
        } => {
            let form = find_form(arch, op.mnemonic(), "ENC_FLAT_GLBL")?;
            let sa = check_sgpr_pair(arch, saddr)?;
            op.check_data(data)?;
            if op.wide() {
                op.check_data(dst)?;
            }
            push_u32(out, form.match_bits_w0 | (1 << 16));
            push_u32(out, u32::from_le_bytes([vaddr.0, data.0, sa, dst.0]));
        }
        AmdInst::GlobalLoadU32x2 {
            dst,
            vaddr,
            saddr,
            offset,
        }
        | AmdInst::GlobalLoadU32x4 {
            dst,
            vaddr,
            saddr,
            offset,
        }
        | AmdInst::GlobalLoadU8 {
            dst,
            vaddr,
            saddr,
            offset,
        }
        | AmdInst::GlobalLoadU16 {
            dst,
            vaddr,
            saddr,
            offset,
        }
        | AmdInst::GlobalLoadU32 {
            dst,
            vaddr,
            saddr,
            offset,
        } => {
            inst.check_global_tuple(arch)?;
            let sa = check_sgpr_pair(arch, saddr)?;
            let width = inst.global_dwords();
            match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => {
                    if !(-4096..=4095).contains(&offset) {
                        return Err(IsaError::OperandOutOfRange {
                            field: "global_offset",
                            value: i64::from(offset),
                            min: -4096,
                            max: 4095,
                        });
                    }
                    let form = find_form(
                        arch,
                        if matches!(inst, AmdInst::GlobalLoadU8 { .. }) {
                            "GLOBAL_LOAD_UBYTE"
                        } else if matches!(inst, AmdInst::GlobalLoadU16 { .. }) {
                            "GLOBAL_LOAD_USHORT"
                        } else if width == 2 {
                            "GLOBAL_LOAD_DWORDX2"
                        } else if width == 4 {
                            "GLOBAL_LOAD_DWORDX4"
                        } else {
                            "GLOBAL_LOAD_DWORD"
                        },
                        "ENC_FLAT_GLBL",
                    )?;
                    let w0 = form.match_bits_w0 | ((offset as u32) & 0x1fff);
                    let w1 = u32::from(vaddr.0) | (u32::from(sa) << 16) | (u32::from(dst.0) << 24);
                    push_u32(out, w0);
                    push_u32(out, w1);
                }
                AmdArch::Rdna4 => {
                    if !(-8_388_608..=8_388_607).contains(&offset) {
                        return Err(IsaError::OperandOutOfRange {
                            field: "global_ioffset",
                            value: i64::from(offset),
                            min: -8_388_608,
                            max: 8_388_607,
                        });
                    }
                    let form = find_form(arch, "GLOBAL_LOAD_B32", "ENC_VGLOBAL")?;
                    let w0 = form.match_bits_w0 | u32::from(sa);
                    let w1 = u32::from(dst.0);
                    let w2 = u32::from(vaddr.0) | (((offset as u32) & 0x00ff_ffff) << 8);
                    push_u32(out, w0);
                    push_u32(out, w1);
                    push_u32(out, w2);
                }
            }
        }
        AmdInst::GlobalStoreU32x2 {
            data,
            vaddr,
            saddr,
            offset,
        }
        | AmdInst::GlobalStoreU32x4 {
            data,
            vaddr,
            saddr,
            offset,
        }
        | AmdInst::GlobalStoreU8 {
            vaddr,
            data,
            saddr,
            offset,
        }
        | AmdInst::GlobalStoreU16 {
            vaddr,
            data,
            saddr,
            offset,
        }
        | AmdInst::GlobalStoreU32 {
            vaddr,
            data,
            saddr,
            offset,
        } => {
            inst.check_global_tuple(arch)?;
            let width = inst.global_dwords();
            let sa = check_sgpr_pair(arch, saddr)?;
            match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => {
                    if !(-4096..=4095).contains(&offset) {
                        return Err(IsaError::OperandOutOfRange {
                            field: "global_offset",
                            value: i64::from(offset),
                            min: -4096,
                            max: 4095,
                        });
                    }
                    let form = find_form(
                        arch,
                        if matches!(inst, AmdInst::GlobalStoreU8 { .. }) {
                            "GLOBAL_STORE_BYTE"
                        } else if matches!(inst, AmdInst::GlobalStoreU16 { .. }) {
                            "GLOBAL_STORE_SHORT"
                        } else if width == 2 {
                            "GLOBAL_STORE_DWORDX2"
                        } else if width == 4 {
                            "GLOBAL_STORE_DWORDX4"
                        } else {
                            "GLOBAL_STORE_DWORD"
                        },
                        "ENC_FLAT_GLBL",
                    )?;
                    let w0 = form.match_bits_w0 | ((offset as u32) & 0x1fff);
                    let w1 = u32::from(vaddr.0) | (u32::from(data.0) << 8) | (u32::from(sa) << 16);
                    push_u32(out, w0);
                    push_u32(out, w1);
                }
                AmdArch::Rdna4 => {
                    if !(-8_388_608..=8_388_607).contains(&offset) {
                        return Err(IsaError::OperandOutOfRange {
                            field: "global_ioffset",
                            value: i64::from(offset),
                            min: -8_388_608,
                            max: 8_388_607,
                        });
                    }
                    let form = find_form(arch, "GLOBAL_STORE_B32", "ENC_VGLOBAL")?;
                    let w0 = form.match_bits_w0 | u32::from(sa);
                    // VSRC sits at bits [62:55] => bits [30:23] of word 1.
                    let w1 = u32::from(data.0) << 23;
                    let w2 = u32::from(vaddr.0) | (((offset as u32) & 0x00ff_ffff) << 8);
                    push_u32(out, w0);
                    push_u32(out, w1);
                    push_u32(out, w2);
                }
            }
        }
    }
    Ok(())
}

/// Encodes a sequence of admitted instructions into little-endian bytes.
///
/// # Errors
/// Returns the first [`IsaError`] encountered.
pub fn encode_program(arch: AmdArch, insts: &[AmdInst]) -> Result<Vec<u8>, IsaError> {
    let mut out = Vec::with_capacity(insts.len() * 8);
    for &inst in insts {
        encode_inst(arch, inst, &mut out)?;
    }
    Ok(out)
}

fn sign_extend(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

/// Decodes one instruction from `bytes` (at logical program offset `offset`) for `arch`.
/// Returns `(instruction, consumed_bytes)` and never skips unrecognized words or reserved bits.
///
/// # Errors
/// Returns [`IsaError`] on truncation, unrecognized opcodes, illegal operands, or reserved bits.
pub fn decode_inst(
    arch: AmdArch,
    bytes: &[u8],
    offset: usize,
) -> Result<(AmdInst, usize), IsaError> {
    let w0 = read_u32(arch, bytes, offset, 0)?;

    // Match against all non-literal admitted FormSpecs (most-specific mask first for determinism).
    let mut matched: Option<&'static FormSpec> = None;
    for form in arch.admitted_forms() {
        if form.has_literal && form.encoding != "SOPK_INST_LITERAL" {
            continue;
        }
        if (w0 & form.match_mask_w0) == form.match_bits_w0 {
            let replace = match matched {
                None => true,
                Some(prev) => form.match_mask_w0.count_ones() > prev.match_mask_w0.count_ones(),
            };
            if replace {
                matched = Some(form);
            }
        }
    }

    let Some(form) = matched else {
        return Err(IsaError::UnknownOpcode {
            arch,
            offset,
            word0: w0,
        });
    };

    match form.encoding {
        "SOPK_INST_LITERAL" => {
            let mode = read_u32(arch, bytes, offset, 1)?;
            if w0 != (form.match_bits_w0 | 0x881) || mode > 2 {
                return Err(IsaError::ReservedBitsSet {
                    arch,
                    offset,
                    encoding: "S_SETREG_IMM32_B32",
                });
            }
            Ok((AmdInst::SetRound64(mode as u8), 8))
        }
        "ENC_VOP3P" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            if (w0 & 0xff00) != 0x4000 || w1 & 0xf800_0000 != 0x1800_0000 {
                return Err(IsaError::ReservedBitsSet {
                    arch,
                    offset,
                    encoding: "ENC_VOP3P",
                });
            }
            let reg = |shift: u32| {
                let raw = ((w1 >> shift) & 0x1ff) as u16;
                if raw < 256 {
                    return Err(IsaError::InvalidOperandEncoding {
                        arch,
                        offset,
                        field: "VOP3P VGPR",
                        raw,
                    });
                }
                Ok(Vgpr(raw as u8))
            };
            let (dst, a, b) = (Vgpr(w0 as u8), reg(0)?, reg(9)?);
            if form.mnemonic == "V_DOT4_U32_U8" {
                return Ok((
                    AmdInst::VDot4U8 {
                        dst,
                        a,
                        b,
                        c: reg(18)?,
                    },
                    8,
                ));
            }
            let op = match form.mnemonic {
                "V_PK_FMA_F32" => crate::PackedF32Op::Fma(reg(18)?),
                "V_PK_ADD_F32" if (w1 >> 18) & 511 == 0 => crate::PackedF32Op::Add,
                "V_PK_MUL_F32" if (w1 >> 18) & 511 == 0 => crate::PackedF32Op::Mul,
                _ => {
                    return Err(IsaError::ReservedBitsSet {
                        arch,
                        offset,
                        encoding: "ENC_VOP3P",
                    });
                }
            };
            let inst = AmdInst::PackedF32 { op, dst, a, b };
            inst.check_cooperative(arch)?;
            Ok((inst, 8))
        }
        "VOP3P_MFMA" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            let bad = || IsaError::ReservedBitsSet {
                arch,
                offset,
                encoding: form.encoding,
            };
            let kind = crate::Mfma::ALL
                .into_iter()
                .find(|k| k.mnemonic() == form.mnemonic && k.format_selector() == (w0 >> 8) & 7)
                .ok_or_else(bad)?;
            let inst = AmdInst::Matrix {
                kind,
                acc: Vgpr(w0 as u8),
                a: Vgpr(w1 as u8),
                b: Vgpr((w1 >> 9) as u8),
            };
            // Reject AGPRs, alternate C, broadcast and lane-group modifiers.
            if encode_program(arch, &[inst])? != bytes[..8] {
                return Err(bad());
            }
            Ok((inst, 8))
        }
        "ENC_SOPP" => {
            let simm16 = (w0 & 0xffff) as u16;
            let inst = match form.mnemonic {
                "S_ENDPGM" => {
                    if simm16 != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SOPP(S_ENDPGM)",
                        });
                    }
                    AmdInst::SEndpgm
                }
                "S_BARRIER" if simm16 == 0 => AmdInst::SBarrier,
                "S_CBRANCH_SCC1" => AmdInst::SBranchScc1(simm16 as i16),
                "S_NOP" => {
                    if simm16 > 15 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SOPP(S_NOP)",
                        });
                    }
                    AmdInst::SNop {
                        count: simm16 as u8,
                    }
                }
                "S_WAITCNT" => {
                    AmdInst::SWaitCnt(Cdna3WaitCnt::decode_for_arch(arch, simm16, offset)?)
                }
                "S_WAIT_LOADCNT" => {
                    if simm16 > 63 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SOPP(S_WAIT_LOADCNT)",
                        });
                    }
                    AmdInst::SWaitLoadCnt(simm16 as u8)
                }
                "S_WAIT_STORECNT" => {
                    if simm16 > 63 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SOPP(S_WAIT_STORECNT)",
                        });
                    }
                    AmdInst::SWaitStoreCnt(simm16 as u8)
                }
                "S_WAIT_KMCNT" => {
                    if simm16 > 31 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SOPP(S_WAIT_KMCNT)",
                        });
                    }
                    AmdInst::SWaitKmCnt(simm16 as u8)
                }
                "S_WAIT_DSCNT" => {
                    if simm16 > 63 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SOPP(S_WAIT_DSCNT)",
                        });
                    }
                    AmdInst::SWaitDsCnt(simm16 as u8)
                }
                "S_WAIT_ALU" => AmdInst::SWaitAlu(simm16),
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            Ok((inst, 4))
        }
        "ENC_SOP1" => {
            let s0_raw = (w0 & 0xff) as u8;
            let dst_raw = ((w0 >> 16) & 0x7f) as u8;
            if form.mnemonic == "S_MOV_B64" {
                let (reg, restore) = match (dst_raw, s0_raw) {
                    (126, r) => (r, true),
                    (r, 126) => (r, false),
                    _ => {
                        return Err(IsaError::InvalidOperandEncoding {
                            arch,
                            offset,
                            field: "EXEC pair",
                            raw: u16::from(dst_raw),
                        });
                    }
                };
                let pair = SgprPair(check_sgpr_pair(arch, SgprPair(reg))?);
                return Ok((AmdInst::ExecMove { pair, restore }, 4));
            }
            if arch == AmdArch::Cdna4 && dst_raw == 124 && form.mnemonic == "S_MOV_B32" {
                let reg = if s0_raw == 193 {
                    None
                } else {
                    Some(Sgpr(check_sgpr(arch, Sgpr(s0_raw))?))
                };
                return Ok((AmdInst::SetM0(reg), 4));
            }
            let dst = Sgpr(check_sgpr(arch, Sgpr(dst_raw))?);
            let (lit, len) = if s0_raw == SRC_LITERAL {
                if !has_literal_form(arch, form.mnemonic, "SOP1_INST_LITERAL") {
                    return Err(IsaError::InvalidOperandEncoding {
                        arch,
                        offset,
                        field: "SSRC0",
                        raw: u16::from(s0_raw),
                    });
                }
                (Some(read_u32(arch, bytes, offset, 1)?), 8)
            } else {
                (None, 4)
            };
            let src = decode_scalar_src(arch, offset, "SSRC0", s0_raw, lit)?;
            match form.mnemonic {
                "S_MOV_B32" => Ok((AmdInst::SMovB32 { dst, src }, len)),
                _ => Err(IsaError::UnknownOpcode {
                    arch,
                    offset,
                    word0: w0,
                }),
            }
        }
        "ENC_SOP2" => {
            let s0_raw = (w0 & 0xff) as u8;
            let s1_raw = ((w0 >> 8) & 0xff) as u8;
            let dst_raw = ((w0 >> 16) & 0x7f) as u8;
            let dst = Sgpr(check_sgpr(arch, Sgpr(dst_raw))?);
            let (lit, len) = if s0_raw == SRC_LITERAL || s1_raw == SRC_LITERAL {
                if !has_literal_form(arch, form.mnemonic, "SOP2_INST_LITERAL") {
                    return Err(IsaError::InvalidOperandEncoding {
                        arch,
                        offset,
                        field: "SSRC",
                        raw: u16::from(SRC_LITERAL),
                    });
                }
                (Some(read_u32(arch, bytes, offset, 1)?), 8)
            } else {
                (None, 4)
            };
            let lhs = decode_scalar_src(arch, offset, "SSRC0", s0_raw, lit)?;
            let rhs = decode_scalar_src(arch, offset, "SSRC1", s1_raw, lit)?;
            let inst = match form.mnemonic {
                "S_ADD_U32" | "S_ADD_CO_U32" => AmdInst::SAddU32 { dst, lhs, rhs },
                "S_ADDC_U32" | "S_ADD_CO_CI_U32" => AmdInst::SAddcU32 { dst, lhs, rhs },
                "S_LSHL_B32" => AmdInst::SLshlB32 {
                    dst,
                    src: lhs,
                    shift: rhs,
                },
                "S_AND_B32" => AmdInst::SAndB32 { dst, lhs, rhs },
                "S_OR_B32" => AmdInst::SOrB32 { dst, lhs, rhs },
                "S_XOR_B32" => AmdInst::SXorB32 { dst, lhs, rhs },
                "S_MUL_I32" => AmdInst::SMulI32 { dst, lhs, rhs },
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            Ok((inst, len))
        }
        "ENC_SMEM" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            let sbase_raw = ((w0 & 0x3f) as u8) << 1;
            let sdata_raw = ((w0 >> 6) & 0x7f) as u8;
            let base = SgprPair(check_sgpr_pair(arch, SgprPair(sbase_raw))?);
            let off_val = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => {
                    // Require IMM=1 (bit 17), SOFFSET_EN=0 (bit 14), NV=0 (bit 15), GLC=0 (bit 16), bit 13=0
                    let ctrl = (w0 >> 13) & 0x1f;
                    if ctrl != 0x10 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SMEM(CDNA)",
                        });
                    }
                    // High bits [31:20] of w1 (including SOFFSET) must be 0 in immediate mode.
                    if (w1 & 0xfff0_0000) != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SMEM(CDNA/w1)",
                        });
                    }
                    (w1 & 0x000f_ffff) as i32
                }
                AmdArch::Rdna4 => {
                    // Check NV=0, SCOPE=0, TH=0, bit 19=0, bit 25=0
                    if (w0 & 0x03f8_0000) != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SMEM(RDNA4)",
                        });
                    }
                    // bit 24 of w1 is reserved (0), SOFFSET[31:25] must be NULL (0x7c)
                    let soff = ((w1 >> 25) & 0x7f) as u8;
                    if (w1 & 0x0100_0000) != 0 || soff != SRC_NULL_RDNA4 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_SMEM(RDNA4/w1)",
                        });
                    }
                    sign_extend(w1 & 0x00ff_ffff, 24)
                }
            };
            let inst = match form.mnemonic {
                "S_LOAD_DWORDX2" | "S_LOAD_B64" => {
                    let dst = SgprPair(check_sgpr_pair(arch, SgprPair(sdata_raw))?);
                    AmdInst::SLoad64 {
                        dst,
                        base,
                        offset: off_val,
                    }
                }
                "S_LOAD_DWORDX4" | "S_LOAD_B128" => {
                    let dst = SgprQuad(check_sgpr_quad(arch, SgprQuad(sdata_raw))?);
                    AmdInst::SLoad128 {
                        dst,
                        base,
                        offset: off_val,
                    }
                }
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            Ok((inst, 8))
        }
        "ENC_VOP1" => {
            let s0_raw = (w0 & 0x1ff) as u16;
            let dst = Vgpr(((w0 >> 17) & 0xff) as u8);
            let (lit, len) = if s0_raw == u16::from(SRC_LITERAL) {
                if !has_literal_form(arch, form.mnemonic, "VOP1_INST_LITERAL") {
                    return Err(IsaError::InvalidOperandEncoding {
                        arch,
                        offset,
                        field: "SRC0",
                        raw: s0_raw,
                    });
                }
                (Some(read_u32(arch, bytes, offset, 1)?), 8)
            } else {
                (None, 4)
            };
            let src = decode_vec_src(arch, offset, "SRC0", s0_raw, lit)?;
            match form.mnemonic {
                "V_MOV_B32" => Ok((AmdInst::VMovB32 { dst, src }, len)),
                "V_PERMLANE16_SWAP_B32" | "V_PERMLANE32_SWAP_B32" => {
                    let VecSrc::Vgpr(src) = src else {
                        return Err(IsaError::InvalidOperandEncoding {
                            arch,
                            offset,
                            field: "SRC0",
                            raw: s0_raw,
                        });
                    };
                    let inst = AmdInst::PermlaneSwap {
                        dst,
                        src,
                        half_wave: form.mnemonic == "V_PERMLANE32_SWAP_B32",
                    };
                    inst.check_cooperative(arch)?;
                    Ok((inst, len))
                }
                name => {
                    let op = crate::UnaryOp::ALL
                        .into_iter()
                        .find(|x| x.mnemonic() == name)
                        .ok_or(IsaError::UnknownOpcode {
                            arch,
                            offset,
                            word0: w0,
                        })?;
                    let VecSrc::Vgpr(src) = src else {
                        return Err(IsaError::InvalidOperandEncoding {
                            arch,
                            offset,
                            field: "SRC0",
                            raw: s0_raw,
                        });
                    };
                    op.check(arch, dst, src)?;
                    Ok((AmdInst::VUnary { op, dst, src }, len))
                }
            }
        }
        "VOP2_VOP_DPP" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            let reg = Vgpr((w0 >> 17) as u8);
            let bad = || IsaError::ReservedBitsSet {
                arch,
                offset,
                encoding: "VOP2_VOP_DPP",
            };
            if (w0 >> 9) as u8 != reg.0 || w1 as u8 != reg.0 || w1 >> 24 != 0xff {
                return Err(bad());
            }
            let perm = crate::DppSum::ALL
                .into_iter()
                .find(|p| p.control() == (w1 >> 8) & 0xffff)
                .ok_or_else(bad)?;
            Ok((AmdInst::DppAdd { reg, perm }, 8))
        }
        "ENC_VOP2" => {
            let s0_raw = (w0 & 0x1ff) as u16;
            let vsrc1 = Vgpr(((w0 >> 9) & 0xff) as u8);
            let dst = Vgpr(((w0 >> 17) & 0xff) as u8);
            let (lit, len) = if s0_raw == u16::from(SRC_LITERAL) {
                if !has_literal_form(arch, form.mnemonic, "VOP2_INST_LITERAL") {
                    return Err(IsaError::InvalidOperandEncoding {
                        arch,
                        offset,
                        field: "SRC0",
                        raw: s0_raw,
                    });
                }
                (Some(read_u32(arch, bytes, offset, 1)?), 8)
            } else {
                (None, 4)
            };
            let lhs = decode_vec_src(arch, offset, "SRC0", s0_raw, lit)?;
            let inst = match form.mnemonic {
                "V_ADD_U32" | "V_ADD_NC_U32" => AmdInst::VAddU32 {
                    dst,
                    lhs,
                    rhs: vsrc1,
                },
                "V_MUL_F32" => AmdInst::VMulF32 {
                    dst,
                    lhs,
                    rhs: vsrc1,
                },
                "V_SUB_U32" => AmdInst::VSubU32 {
                    dst,
                    lhs,
                    rhs: vsrc1,
                },
                "V_ADD_F32" => AmdInst::VAddF32 {
                    dst,
                    lhs,
                    rhs: vsrc1,
                },
                "V_LSHRREV_B32" => AmdInst::VLshrrevB32 {
                    dst,
                    shift: lhs,
                    src: vsrc1,
                },
                "V_LSHLREV_B32" => AmdInst::VLshlrevB32 {
                    dst,
                    shift: lhs,
                    src: vsrc1,
                },
                "V_AND_B32" => AmdInst::VAndB32 {
                    dst,
                    lhs,
                    rhs: vsrc1,
                },
                "V_OR_B32" => AmdInst::VOrB32 {
                    dst,
                    lhs,
                    rhs: vsrc1,
                },
                "V_XOR_B32" => AmdInst::VXorB32 {
                    dst,
                    lhs,
                    rhs: vsrc1,
                },
                "V_CNDMASK_B32" => {
                    check_valu_constant_bus(
                        arch,
                        "V_CNDMASK_B32",
                        &[lhs, VecSrc::Vgpr(vsrc1)],
                        true,
                    )?;
                    AmdInst::VCndMaskB32 {
                        dst,
                        false_src: lhs,
                        true_src: vsrc1,
                    }
                }
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            Ok((inst, len))
        }
        "ENC_VOPC" => {
            let s0_raw = (w0 & 0x1ff) as u16;
            let vsrc1 = Vgpr(((w0 >> 9) & 0xff) as u8);
            let (lit, len) = if s0_raw == u16::from(SRC_LITERAL) {
                if !has_literal_form(arch, form.mnemonic, "VOPC_INST_LITERAL") {
                    return Err(IsaError::InvalidOperandEncoding {
                        arch,
                        offset,
                        field: "SRC0",
                        raw: s0_raw,
                    });
                }
                (Some(read_u32(arch, bytes, offset, 1)?), 8)
            } else {
                (None, 4)
            };
            let lhs = decode_vec_src(arch, offset, "SRC0", s0_raw, lit)?;
            let inst = match form.mnemonic {
                m @ ("V_CMPX_LT_I32" | "V_CMPX_LT_U32" | "V_CMP_LT_I32" | "V_CMP_LT_U32") => {
                    AmdInst::VCmpLt {
                        lhs,
                        rhs: vsrc1,
                        signed: m.ends_with("I32"),
                        mask: m.starts_with("V_CMPX"),
                    }
                }
                "V_CMP_EQ_U32" => AmdInst::VCmpEqU32 { lhs, rhs: vsrc1 },
                "V_CMP_NE_U32" => AmdInst::VCmpNeU32 { lhs, rhs: vsrc1 },
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            Ok((inst, len))
        }
        "ENC_VOP3" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            // Modifiers ABS/OP_SEL/CLAMP in w0[15:8] and OMOD/NEG in w1[31:27] must be 0.
            if (w0 & 0x0000_ff00) != 0 || (w1 & 0xf800_0000) != 0 {
                return Err(IsaError::ReservedBitsSet {
                    arch,
                    offset,
                    encoding: "ENC_VOP3",
                });
            }
            let s0_raw = (w1 & 0x1ff) as u16;
            let s1_raw = ((w1 >> 9) & 0x1ff) as u16;
            let s2_raw = ((w1 >> 18) & 0x1ff) as u16;
            let expected_s2 = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => 0u16,
                AmdArch::Rdna4 => SRC_INLINE_ZERO,
            };
            if let Some(op) = crate::TernaryOp::ALL
                .into_iter()
                .find(|op| op.mnemonic() == form.mnemonic)
            {
                let src = [
                    decode_vec_src(arch, offset, "SRC0", s0_raw, None)?,
                    decode_vec_src(arch, offset, "SRC1", s1_raw, None)?,
                    decode_vec_src(arch, offset, "SRC2", s2_raw, None)?,
                ];
                check_valu_constant_bus(arch, op.mnemonic(), &src, false)?;
                return Ok((
                    AmdInst::VTernary {
                        op,
                        dst: Vgpr(w0 as u8),
                        src,
                    },
                    8,
                ));
            }
            if !matches!(form.mnemonic, "V_FMA_F64" | "V_FMA_F32") && s2_raw != expected_s2 {
                return Err(IsaError::ReservedBitsSet {
                    arch,
                    offset,
                    encoding: "ENC_VOP3(SRC2)",
                });
            }
            let vdst_raw = (w0 & 0xff) as u8;
            let inst = match form.mnemonic {
                "V_FMA_F32" => {
                    let vr = |raw: u16| {
                        if raw >= 256 {
                            Ok(Vgpr(raw as u8))
                        } else {
                            Err(IsaError::InvalidOperandEncoding {
                                arch,
                                offset,
                                field: "FP32 VGPR",
                                raw,
                            })
                        }
                    };
                    AmdInst::VFmaF32 {
                        dst: Vgpr(vdst_raw),
                        a: vr(s0_raw)?,
                        b: vr(s1_raw)?,
                        c: vr(s2_raw)?,
                    }
                }
                "V_ADD_F64" | "V_MUL_F64" | "V_FMA_F64" => {
                    let vr = |raw: u16| {
                        if raw >= 256 {
                            Ok(Vgpr(raw as u8))
                        } else {
                            Err(IsaError::InvalidOperandEncoding {
                                arch,
                                offset,
                                field: "FP64 pair",
                                raw,
                            })
                        }
                    };
                    let op = match form.mnemonic {
                        "V_ADD_F64" => Fp64Op::Add,
                        "V_MUL_F64" => Fp64Op::Mul,
                        _ => Fp64Op::Fma(vr(s2_raw)?),
                    };
                    let f = AmdInst::VF64 {
                        op,
                        dst: Vgpr(vdst_raw),
                        a: vr(s0_raw)?,
                        b: vr(s1_raw)?,
                    };
                    f.check_fp64(arch)?;
                    f
                }
                "V_MUL_LO_U32" => {
                    let lhs = decode_vec_src(arch, offset, "SRC0", s0_raw, None)?;
                    let rhs = decode_vec_src(arch, offset, "SRC1", s1_raw, None)?;
                    check_valu_constant_bus(arch, "V_MUL_LO_U32", &[lhs, rhs], false)?;
                    AmdInst::VMulLoU32 {
                        dst: Vgpr(vdst_raw),
                        lhs,
                        rhs,
                    }
                }
                "V_READLANE_B32" => {
                    let dst = Sgpr(check_sgpr(arch, Sgpr(vdst_raw))?);
                    if !(256..=511).contains(&s0_raw) {
                        return Err(IsaError::InvalidOperandEncoding {
                            arch,
                            offset,
                            field: "SRC0(VGPR)",
                            raw: s0_raw,
                        });
                    }
                    if s1_raw > 255 {
                        return Err(IsaError::InvalidOperandEncoding {
                            arch,
                            offset,
                            field: "SRC1(LANESEL)",
                            raw: s1_raw,
                        });
                    }
                    let lane = decode_scalar_src(arch, offset, "SRC1", s1_raw as u8, None)?;
                    AmdInst::VReadlaneB32 {
                        dst,
                        src: Vgpr((s0_raw - 256) as u8),
                        lane,
                    }
                }
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            Ok((inst, 8))
        }
        "ENC_DS" | "ENC_VDS" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            // Check GDS/ACC bits in w0 and unused DATA1 in w1[23:16].
            let reserved_w0 = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => 0x0201_0000, // ACC (25) | GDS (16)
                AmdArch::Rdna4 => 0x0003_0000,                  // bits [17:16]
            };
            if (w0 & reserved_w0) != 0 || (w1 & 0x00ff_0000) != 0 {
                return Err(IsaError::ReservedBitsSet {
                    arch,
                    offset,
                    encoding: form.encoding,
                });
            }
            let ds_off = (w0 & 0xffff) as u16;
            let addr = Vgpr((w1 & 0xff) as u8);
            let data = Vgpr(((w1 >> 8) & 0xff) as u8);
            let dst = Vgpr(((w1 >> 24) & 0xff) as u8);
            match form.mnemonic {
                "DS_ADD_U32" | "DS_ADD_RTN_U32" | "DS_WRXCHG_RTN_B32" | "DS_INC_RTN_U32"
                | "DS_OR_RTN_B32" => {
                    let returning = form.mnemonic != "DS_ADD_U32";
                    if (!returning && dst.0 != 0) || ds_off != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: form.encoding,
                        });
                    }
                    use crate::LdsAtomic as Op;
                    let inst = if let Some(op) = [Op::Increment, Op::Exchange, Op::Or]
                        .into_iter()
                        .find(|op| op.mnemonic() == form.mnemonic)
                    {
                        AmdInst::DsAtomic {
                            op,
                            dst,
                            addr,
                            data,
                        }
                    } else if returning {
                        AmdInst::DsAddReturn { dst, addr, data }
                    } else {
                        AmdInst::DsAdd { addr, data }
                    };
                    inst.check_cooperative(arch)?;
                    Ok((inst, 8))
                }
                "DS_READ_U8" | "DS_READ_U16" | "DS_WRITE_B8" | "DS_WRITE_B16" | "DS_READ_B32"
                | "DS_WRITE_B32" | "DS_READ_B64" | "DS_WRITE_B64" | "DS_READ_B64_TR_B16" => {
                    let write = form.mnemonic.starts_with("DS_WRITE_");
                    if (if write { dst } else { data }).0 != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: form.encoding,
                        });
                    }
                    let inst = if form.mnemonic == "DS_READ_B64_TR_B16" {
                        AmdInst::DsReadTr16 {
                            addr,
                            dst,
                            offset: ds_off,
                        }
                    } else if !form.mnemonic.ends_with("B64") {
                        AmdInst::DsSingle {
                            bytes: match form.mnemonic {
                                "DS_READ_U8" | "DS_WRITE_B8" => 1,
                                "DS_READ_U16" | "DS_WRITE_B16" => 2,
                                _ => 4,
                            },
                            write,
                            addr,
                            data: if write { data } else { dst },
                            offset: ds_off,
                        }
                    } else {
                        AmdInst::Ds64 {
                            write,
                            addr,
                            data: if write { data } else { dst },
                            offset: ds_off,
                        }
                    };
                    inst.check_cooperative(arch)?;
                    Ok((inst, 8))
                }
                "DS_BPERMUTE_B32" => Ok((
                    AmdInst::DsBpermuteB32 {
                        dst,
                        addr,
                        data,
                        offset: ds_off,
                    },
                    8,
                )),
                _ => Err(IsaError::UnknownOpcode {
                    arch,
                    offset,
                    word0: w0,
                }),
            }
        }
        "ENC_FLAT_GLBL" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            // Check SVE=0 (13), SC0=1 for returning atomics only (16), NT=0 (17), SC1=0 (25), ACC=0 (w1 bit 23), high saddr bit=0
            let atomic = crate::GlobalAtomicOp::ALL
                .into_iter()
                .find(|op| op.mnemonic() == form.mnemonic);
            if (w0 & 0x0203_2000) != (u32::from(atomic.is_some()) << 16)
                || (atomic.is_some() && w0 & 0x1fff != 0)
                || (w1 & 0x0080_0000) != 0
            {
                return Err(IsaError::ReservedBitsSet {
                    arch,
                    offset,
                    encoding: "ENC_FLAT_GLBL",
                });
            }
            let off_val = sign_extend(w0 & 0x1fff, 13);
            let vaddr = Vgpr((w1 & 0xff) as u8);
            let data_raw = ((w1 >> 8) & 0xff) as u8;
            let saddr_raw = ((w1 >> 16) & 0x7f) as u8;
            let vdst_raw = ((w1 >> 24) & 0xff) as u8;
            let saddr = SgprPair(check_sgpr_pair(arch, SgprPair(saddr_raw))?);
            let inst = match form.mnemonic {
                _ if let Some(op) = atomic => {
                    op.check_data(Vgpr(data_raw))?;
                    if op.wide() {
                        op.check_data(Vgpr(vdst_raw))?;
                    }
                    AmdInst::GlobalAtomic {
                        op,
                        dst: Vgpr(vdst_raw),
                        vaddr,
                        data: Vgpr(data_raw),
                        saddr,
                    }
                }
                "GLOBAL_LOAD_LDS_DWORDX4" => {
                    if off_val != 0 || data_raw != 0 || vdst_raw != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "GLOBAL_LOAD_LDS_DWORDX4",
                        });
                    }
                    AmdInst::GlobalLoadLdsX4 { vaddr, saddr }
                }
                "GLOBAL_LOAD_UBYTE"
                | "GLOBAL_LOAD_USHORT"
                | "GLOBAL_LOAD_DWORD"
                | "GLOBAL_LOAD_DWORDX2"
                | "GLOBAL_LOAD_DWORDX4" => {
                    if data_raw != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_FLAT_GLBL(LOAD/DATA)",
                        });
                    }
                    if form.mnemonic == "GLOBAL_LOAD_UBYTE" {
                        AmdInst::GlobalLoadU8 {
                            dst: Vgpr(vdst_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    } else if form.mnemonic == "GLOBAL_LOAD_USHORT" {
                        AmdInst::GlobalLoadU16 {
                            dst: Vgpr(vdst_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    } else if form.mnemonic == "GLOBAL_LOAD_DWORDX2" {
                        AmdInst::GlobalLoadU32x2 {
                            dst: Vgpr(vdst_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    } else if form.mnemonic == "GLOBAL_LOAD_DWORDX4" {
                        AmdInst::GlobalLoadU32x4 {
                            dst: Vgpr(vdst_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    } else {
                        AmdInst::GlobalLoadU32 {
                            dst: Vgpr(vdst_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    }
                }
                "GLOBAL_STORE_BYTE"
                | "GLOBAL_STORE_SHORT"
                | "GLOBAL_STORE_DWORD"
                | "GLOBAL_STORE_DWORDX2"
                | "GLOBAL_STORE_DWORDX4" => {
                    if vdst_raw != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_FLAT_GLBL(STORE/VDST)",
                        });
                    }
                    if form.mnemonic == "GLOBAL_STORE_BYTE" {
                        AmdInst::GlobalStoreU8 {
                            data: Vgpr(data_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    } else if form.mnemonic == "GLOBAL_STORE_SHORT" {
                        AmdInst::GlobalStoreU16 {
                            data: Vgpr(data_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    } else if form.mnemonic == "GLOBAL_STORE_DWORDX2" {
                        AmdInst::GlobalStoreU32x2 {
                            data: Vgpr(data_raw),
                            vaddr,
                            saddr,
                            offset: off_val,
                        }
                    } else if form.mnemonic == "GLOBAL_STORE_DWORDX4" {
                        AmdInst::GlobalStoreU32x4 {
                            vaddr,
                            data: Vgpr(data_raw),
                            saddr,
                            offset: off_val,
                        }
                    } else {
                        AmdInst::GlobalStoreU32 {
                            vaddr,
                            data: Vgpr(data_raw),
                            saddr,
                            offset: off_val,
                        }
                    }
                }
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            inst.check_global_tuple(arch)?;
            Ok((inst, 8))
        }
        "ENC_VGLOBAL" => {
            let w1 = read_u32(arch, bytes, offset, 1)?;
            let w2 = read_u32(arch, bytes, offset, 2)?;
            // Check NV=0 (w0 bit 7), w0[13:8]=0, w0[23:22]=0, w1 middle bits [22:8]=0, w1 bit 31=0.
            if (w0 & 0x00c0_3f80) != 0 || (w1 & 0x807f_ff00) != 0 {
                return Err(IsaError::ReservedBitsSet {
                    arch,
                    offset,
                    encoding: "ENC_VGLOBAL",
                });
            }
            let saddr_raw = (w0 & 0x7f) as u8;
            let saddr = SgprPair(check_sgpr_pair(arch, SgprPair(saddr_raw))?);
            let vdst_raw = (w1 & 0xff) as u8;
            let vsrc_raw = ((w1 >> 23) & 0xff) as u8;
            let vaddr = Vgpr((w2 & 0xff) as u8);
            let off_val = sign_extend((w2 >> 8) & 0x00ff_ffff, 24);
            let inst = match form.mnemonic {
                "GLOBAL_LOAD_B32" => {
                    if vsrc_raw != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_VGLOBAL(LOAD/VSRC)",
                        });
                    }
                    AmdInst::GlobalLoadU32 {
                        dst: Vgpr(vdst_raw),
                        vaddr,
                        saddr,
                        offset: off_val,
                    }
                }
                "GLOBAL_STORE_B32" => {
                    if vdst_raw != 0 {
                        return Err(IsaError::ReservedBitsSet {
                            arch,
                            offset,
                            encoding: "ENC_VGLOBAL(STORE/VDST)",
                        });
                    }
                    AmdInst::GlobalStoreU32 {
                        vaddr,
                        data: Vgpr(vsrc_raw),
                        saddr,
                        offset: off_val,
                    }
                }
                _ => {
                    return Err(IsaError::UnknownOpcode {
                        arch,
                        offset,
                        word0: w0,
                    });
                }
            };
            Ok((inst, 12))
        }
        _ => Err(IsaError::UnknownOpcode {
            arch,
            offset,
            word0: w0,
        }),
    }
}

/// Decodes a complete instruction stream for `arch`, rejecting trailing partial bytes.
///
/// # Errors
/// Returns the first [`IsaError`] encountered with its exact byte offset.
pub fn decode_program(arch: AmdArch, bytes: &[u8]) -> Result<Vec<AmdInst>, IsaError> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        let (inst, len) = decode_inst(arch, &bytes[offset..], offset)?;
        out.push(inst);
        offset += len;
    }
    Ok(out)
}
