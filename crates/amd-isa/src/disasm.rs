// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonical AMDGPU textual disassembler matching LLVM MC syntax for CDNA3 and RDNA4.

use std::fmt::Write as _;

use crate::{AmdArch, AmdInst, Cdna3WaitCnt, ScalarSrc, SgprPair, SgprQuad, VecSrc};

fn fmt_scalar_src(src: ScalarSrc) -> String {
    match src {
        ScalarSrc::Sgpr(r) => format!("s{}", r.0),
        ScalarSrc::VccLo => "vcc_lo".to_owned(),
        ScalarSrc::VccHi => "vcc_hi".to_owned(),
        ScalarSrc::ExecLo => "exec_lo".to_owned(),
        ScalarSrc::ExecHi => "exec_hi".to_owned(),
        ScalarSrc::InlineInt(v) => format!("{v}"),
        ScalarSrc::Literal(v) => format!("{v:#x}"),
    }
}

fn fmt_vec_src(src: VecSrc) -> String {
    match src {
        VecSrc::Scalar(s) => fmt_scalar_src(s),
        VecSrc::Vgpr(v) => format!("v{}", v.0),
    }
}

fn fmt_pair(p: SgprPair) -> String {
    format!("s[{}:{}]", p.0, p.0 + 1)
}

fn fmt_quad(q: SgprQuad) -> String {
    format!("s[{}:{}]", q.0, q.0 + 3)
}

fn fmt_waitcnt(wc: Cdna3WaitCnt) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(v) = wc.vmcnt {
        parts.push(format!("vmcnt({v})"));
    }
    if let Some(e) = wc.expcnt {
        parts.push(format!("expcnt({e})"));
    }
    if let Some(l) = wc.lgkmcnt {
        parts.push(format!("lgkmcnt({l})"));
    }
    if parts.is_empty() {
        "s_waitcnt 0xcf7f".to_owned()
    } else {
        format!("s_waitcnt {}", parts.join(" "))
    }
}

fn fmt_offset_suffix(offset: i32) -> String {
    if offset == 0 {
        String::new()
    } else {
        format!(" offset:{offset}")
    }
}

fn fmt_signed_hex(offset: i32) -> String {
    if offset < 0 {
        format!("-{:#x}", offset.unsigned_abs())
    } else {
        format!("{offset:#x}")
    }
}

/// Disassembles one admitted instruction into canonical AMDGPU assembly for `arch`.
#[must_use]
pub fn disassemble_inst(arch: AmdArch, inst: AmdInst) -> String {
    let vcc = match arch {
        AmdArch::Cdna3 => "vcc",
        AmdArch::Rdna4 => "vcc_lo",
    };
    match inst {
        AmdInst::SEndpgm => "s_endpgm".to_owned(),
        AmdInst::SNop { count } => format!("s_nop {count}"),
        AmdInst::SWaitCnt(wc) => fmt_waitcnt(wc),
        AmdInst::SWaitLoadCnt(n) => format!("s_wait_loadcnt {n:#x}"),
        AmdInst::SWaitStoreCnt(n) => format!("s_wait_storecnt {n:#x}"),
        AmdInst::SWaitKmCnt(n) => format!("s_wait_kmcnt {n:#x}"),
        AmdInst::SWaitDsCnt(n) => format!("s_wait_dscnt {n:#x}"),
        AmdInst::SWaitAlu(imm) => format!("s_wait_alu {imm:#x}"),
        AmdInst::SLoad64 { dst, base, offset } => {
            let op = match arch {
                AmdArch::Cdna3 => "s_load_dwordx2",
                AmdArch::Rdna4 => "s_load_b64",
            };
            format!(
                "{op} {}, {}, {}",
                fmt_pair(dst),
                fmt_pair(base),
                fmt_signed_hex(offset)
            )
        }
        AmdInst::SLoad128 { dst, base, offset } => {
            let op = match arch {
                AmdArch::Cdna3 => "s_load_dwordx4",
                AmdArch::Rdna4 => "s_load_b128",
            };
            format!(
                "{op} {}, {}, {}",
                fmt_quad(dst),
                fmt_pair(base),
                fmt_signed_hex(offset)
            )
        }
        AmdInst::SMovB32 { dst, src } => {
            format!("s_mov_b32 s{}, {}", dst.0, fmt_scalar_src(src))
        }
        AmdInst::SAddU32 { dst, lhs, rhs } => {
            let op = match arch {
                AmdArch::Cdna3 => "s_add_u32",
                AmdArch::Rdna4 => "s_add_co_u32",
            };
            format!(
                "{op} s{}, {}, {}",
                dst.0,
                fmt_scalar_src(lhs),
                fmt_scalar_src(rhs)
            )
        }
        AmdInst::SAddcU32 { dst, lhs, rhs } => {
            let op = match arch {
                AmdArch::Cdna3 => "s_addc_u32",
                AmdArch::Rdna4 => "s_add_co_ci_u32",
            };
            format!(
                "{op} s{}, {}, {}",
                dst.0,
                fmt_scalar_src(lhs),
                fmt_scalar_src(rhs)
            )
        }
        AmdInst::SLshlB32 { dst, src, shift } => {
            format!(
                "s_lshl_b32 s{}, {}, {}",
                dst.0,
                fmt_scalar_src(src),
                fmt_scalar_src(shift)
            )
        }
        AmdInst::SAndB32 { dst, lhs, rhs } => {
            format!(
                "s_and_b32 s{}, {}, {}",
                dst.0,
                fmt_scalar_src(lhs),
                fmt_scalar_src(rhs)
            )
        }
        AmdInst::SOrB32 { dst, lhs, rhs } => {
            format!(
                "s_or_b32 s{}, {}, {}",
                dst.0,
                fmt_scalar_src(lhs),
                fmt_scalar_src(rhs)
            )
        }
        AmdInst::SXorB32 { dst, lhs, rhs } => {
            format!(
                "s_xor_b32 s{}, {}, {}",
                dst.0,
                fmt_scalar_src(lhs),
                fmt_scalar_src(rhs)
            )
        }
        AmdInst::SMulI32 { dst, lhs, rhs } => {
            format!(
                "s_mul_i32 s{}, {}, {}",
                dst.0,
                fmt_scalar_src(lhs),
                fmt_scalar_src(rhs)
            )
        }
        AmdInst::VMovB32 { dst, src } => {
            format!("v_mov_b32_e32 v{}, {}", dst.0, fmt_vec_src(src))
        }
        AmdInst::VAddU32 { dst, lhs, rhs } => {
            let op = match arch {
                AmdArch::Cdna3 => "v_add_u32_e32",
                AmdArch::Rdna4 => "v_add_nc_u32_e32",
            };
            format!("{op} v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VAddF32 { dst, lhs, rhs } => {
            format!("v_add_f32_e32 v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VLshlrevB32 { dst, shift, src } => {
            format!(
                "v_lshlrev_b32_e32 v{}, {}, v{}",
                dst.0,
                fmt_vec_src(shift),
                src.0
            )
        }
        AmdInst::VAndB32 { dst, lhs, rhs } => {
            format!("v_and_b32_e32 v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VOrB32 { dst, lhs, rhs } => {
            format!("v_or_b32_e32 v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VXorB32 { dst, lhs, rhs } => {
            format!("v_xor_b32_e32 v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VCmpEqU32 { lhs, rhs } => {
            format!("v_cmp_eq_u32_e32 {vcc}, {}, v{}", fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VCmpNeU32 { lhs, rhs } => {
            format!("v_cmp_ne_u32_e32 {vcc}, {}, v{}", fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VCndMaskB32 {
            dst,
            false_src,
            true_src,
        } => {
            format!(
                "v_cndmask_b32_e32 v{}, {}, v{}, {vcc}",
                dst.0,
                fmt_vec_src(false_src),
                true_src.0
            )
        }
        AmdInst::VMulLoU32 { dst, lhs, rhs } => {
            format!(
                "v_mul_lo_u32 v{}, {}, {}",
                dst.0,
                fmt_vec_src(lhs),
                fmt_vec_src(rhs)
            )
        }
        AmdInst::VReadlaneB32 { dst, src, lane } => {
            format!(
                "v_readlane_b32 s{}, v{}, {}",
                dst.0,
                src.0,
                fmt_scalar_src(lane)
            )
        }
        AmdInst::DsBpermuteB32 {
            dst,
            addr,
            data,
            offset,
        } => {
            let off = if offset == 0 {
                String::new()
            } else {
                format!(" offset:{offset}")
            };
            format!("ds_bpermute_b32 v{}, v{}, v{}{off}", dst.0, addr.0, data.0)
        }
        AmdInst::GlobalLoadU32 {
            dst,
            vaddr,
            saddr,
            offset,
        } => {
            let op = match arch {
                AmdArch::Cdna3 => "global_load_dword",
                AmdArch::Rdna4 => "global_load_b32",
            };
            format!(
                "{op} v{}, v{}, {}{}",
                dst.0,
                vaddr.0,
                fmt_pair(saddr),
                fmt_offset_suffix(offset)
            )
        }
        AmdInst::GlobalStoreU32 {
            vaddr,
            data,
            saddr,
            offset,
        } => {
            let op = match arch {
                AmdArch::Cdna3 => "global_store_dword",
                AmdArch::Rdna4 => "global_store_b32",
            };
            format!(
                "{op} v{}, v{}, {}{}",
                vaddr.0,
                data.0,
                fmt_pair(saddr),
                fmt_offset_suffix(offset)
            )
        }
    }
}

/// Disassembles a sequence of instructions into newline-delimited assembly.
#[must_use]
pub fn disassemble_program(arch: AmdArch, insts: &[AmdInst]) -> String {
    let mut out = String::new();
    for inst in insts {
        let _ = writeln!(out, "{}", disassemble_inst(arch, *inst));
    }
    out
}
