// SPDX-License-Identifier: MIT OR Apache-2.0
//! Canonical AMDGPU textual disassembler matching LLVM MC syntax for CDNA3/4 and RDNA4.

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
        AmdArch::Cdna3 | AmdArch::Cdna4 => "vcc",
        AmdArch::Rdna4 => "vcc_lo",
    };
    match inst {
        AmdInst::SEndpgm => "s_endpgm".to_owned(),
        AmdInst::SNop { count } => format!("s_nop {count}"),
        AmdInst::SetRound64(mode) => format!("s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), {mode}"),
        AmdInst::SBranchScc1(n) => format!("s_cbranch_scc1 {n}"),
        AmdInst::VLshrrevB32 { dst, shift, src } => format!(
            "v_lshrrev_b32_e32 v{}, {}, v{}",
            dst.0,
            fmt_vec_src(shift),
            src.0
        ),
        AmdInst::SBarrier => "s_barrier".into(),
        AmdInst::DsAtomic {
            op,
            dst,
            addr,
            data,
        } => format!(
            "{} v{}, v{}, v{}",
            op.mnemonic().to_ascii_lowercase(),
            dst.0,
            addr.0,
            data.0
        ),
        AmdInst::DsAddReturn { dst, addr, data } => {
            format!("ds_add_rtn_u32 v{}, v{}, v{}", dst.0, addr.0, data.0)
        }
        AmdInst::DsAdd { addr, data } => format!("ds_add_u32 v{}, v{}", addr.0, data.0),
        AmdInst::DsSingle {
            bytes,
            write,
            addr,
            data,
            offset,
        } => {
            let suffix = if offset == 0 {
                String::new()
            } else {
                format!(" offset:{offset}")
            };
            if write {
                format!(
                    "ds_write_b{} v{}, v{}{suffix}",
                    u16::from(bytes) * 8,
                    addr.0,
                    data.0
                )
            } else {
                format!(
                    "ds_read_{}{} v{}, v{}{suffix}",
                    if bytes == 4 { "b" } else { "u" },
                    u16::from(bytes) * 8,
                    data.0,
                    addr.0
                )
            }
        }
        AmdInst::DsReadTr16 { addr, dst, offset } => format!(
            "ds_read_b64_tr_b16 v[{}:{}], v{}{}",
            dst.0,
            u16::from(dst.0) + 1,
            addr.0,
            fmt_offset_suffix(i32::from(offset))
        ),
        AmdInst::Ds64 {
            write,
            addr,
            data,
            offset,
        } => {
            let v = format!("v[{}:{}]", data.0, u16::from(data.0) + 1);
            let extra = if offset == 0 {
                String::new()
            } else {
                format!(" offset:{offset}")
            };
            if write {
                format!("ds_write_b64 v{}, {v}{extra}", addr.0)
            } else {
                format!("ds_read_b64 {v}, v{}{extra}", addr.0)
            }
        }
        AmdInst::Matrix { kind, acc, a, b } => {
            let tuple = |r: crate::Vgpr, n: u8| {
                if n == 1 {
                    format!("v{}", r.0)
                } else {
                    format!("v[{}:{}]", r.0, u16::from(r.0) + u16::from(n) - 1)
                }
            };
            let d = tuple(acc, kind.dst_words());
            let fmt = kind.format_selector();
            let selectors = if fmt == 0 {
                String::new()
            } else {
                format!(" cbsz:{fmt} blgp:{fmt}")
            };
            format!(
                "{} {d}, {}, {}, {d}{selectors}",
                kind.mnemonic().to_ascii_lowercase(),
                tuple(a, kind.src_words()),
                tuple(b, kind.src_words())
            )
        }
        AmdInst::VF64 { op, dst, a, b } => {
            let pair = |r: crate::Vgpr| format!("v[{}:{}]", r.0, u16::from(r.0) + 1);
            let extra = op
                .addend()
                .map_or_else(String::new, |c| format!(", {}", pair(c)));
            format!(
                "{} {}, {}, {}{}",
                op.mnemonic().to_ascii_lowercase(),
                pair(dst),
                pair(a),
                pair(b),
                extra
            )
        }
        AmdInst::SWaitCnt(wc) => fmt_waitcnt(wc),
        AmdInst::SWaitLoadCnt(n) => format!("s_wait_loadcnt {n:#x}"),
        AmdInst::SWaitStoreCnt(n) => format!("s_wait_storecnt {n:#x}"),
        AmdInst::SWaitKmCnt(n) => format!("s_wait_kmcnt {n:#x}"),
        AmdInst::SWaitDsCnt(n) => format!("s_wait_dscnt {n:#x}"),
        AmdInst::SWaitAlu(imm) => format!("s_wait_alu {imm:#x}"),
        AmdInst::SLoad64 { dst, base, offset } => {
            let op = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "s_load_dwordx2",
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
                AmdArch::Cdna3 | AmdArch::Cdna4 => "s_load_dwordx4",
                AmdArch::Rdna4 => "s_load_b128",
            };
            format!(
                "{op} {}, {}, {}",
                fmt_quad(dst),
                fmt_pair(base),
                fmt_signed_hex(offset)
            )
        }
        AmdInst::ExecMove { pair, restore } => {
            let reg = format!("s[{}:{}]", pair.0, pair.0 + 1);
            if restore {
                format!("s_mov_b64 exec, {reg}")
            } else {
                format!("s_mov_b64 {reg}, exec")
            }
        }
        AmdInst::SetM0(Some(r)) => format!("s_mov_b32 m0, s{}", r.0),
        AmdInst::SetM0(None) => "s_mov_b32 m0, -1".into(),
        AmdInst::GlobalLoadLdsX4 { vaddr, saddr } => {
            format!("global_load_lds_dwordx4 v{}, {}", vaddr.0, fmt_pair(saddr))
        }
        AmdInst::SMovB32 { dst, src } => {
            format!("s_mov_b32 s{}, {}", dst.0, fmt_scalar_src(src))
        }
        AmdInst::SAddU32 { dst, lhs, rhs } => {
            let op = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "s_add_u32",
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
                AmdArch::Cdna3 | AmdArch::Cdna4 => "s_addc_u32",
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
        AmdInst::VUnary { op, dst, src } => {
            let reg = |r: crate::Vgpr, wide| {
                if wide {
                    format!("v[{}:{}]", r.0, u16::from(r.0) + 1)
                } else {
                    format!("v{}", r.0)
                }
            };
            format!(
                "{}_e32 {}, {}",
                op.mnemonic().to_ascii_lowercase(),
                reg(dst, op.wide_dst()),
                reg(src, op.wide_src())
            )
        }
        AmdInst::VMovB32 { dst, src } => {
            format!("v_mov_b32_e32 v{}, {}", dst.0, fmt_vec_src(src))
        }
        AmdInst::VAddU32 { dst, lhs, rhs } => {
            let op = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "v_add_u32_e32",
                AmdArch::Rdna4 => "v_add_nc_u32_e32",
            };
            format!("{op} v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VMulF32 { dst, lhs, rhs } => {
            format!("v_mul_f32_e32 v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::VSubU32 { dst, lhs, rhs } => {
            format!("v_sub_u32_e32 v{}, {}, v{}", dst.0, fmt_vec_src(lhs), rhs.0)
        }
        AmdInst::PermlaneSwap {
            dst,
            src,
            half_wave,
        } => format!(
            "v_permlane{}_swap_b32_e32 v{}, v{}",
            if half_wave { 32 } else { 16 },
            dst.0,
            src.0
        ),
        AmdInst::DppAdd { reg, perm } => {
            use crate::DppSum as D;
            let name = match perm {
                D::Pair => "quad_perm:[1,0,3,2]",
                D::Quad => "quad_perm:[2,3,0,1]",
                D::HalfRow => "row_half_mirror",
                D::Row => "row_mirror",
            };
            format!(
                "v_add_u32_dpp v{0}, v{0}, v{0} {name} row_mask:0xf bank_mask:0xf",
                reg.0
            )
        }
        AmdInst::PackedF32 { op, dst, a, b } => {
            let pair = |v: crate::Vgpr| format!("v[{}:{}]", v.0, u16::from(v.0) + 1);
            let extra = op
                .addend()
                .map(|r| format!(", {}", pair(r)))
                .unwrap_or_default();
            format!(
                "{} {}, {}, {}{}",
                op.mnemonic().to_ascii_lowercase(),
                pair(dst),
                pair(a),
                pair(b),
                extra
            )
        }
        AmdInst::VDot4U8 { dst, a, b, c } => {
            format!("v_dot4_u32_u8 v{}, v{}, v{}, v{}", dst.0, a.0, b.0, c.0)
        }
        AmdInst::VFmaF32 { dst, a, b, c } => {
            format!("v_fma_f32 v{}, v{}, v{}, v{}", dst.0, a.0, b.0, c.0)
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
        AmdInst::VCmpLt {
            lhs,
            rhs,
            signed,
            mask,
        } => format!(
            "v_cmp{}_lt_{}32_e32 {vcc}, {}, v{}",
            if mask { "x" } else { "" },
            if signed { "i" } else { "u" },
            fmt_vec_src(lhs),
            rhs.0
        ),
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
        AmdInst::VTernary {
            op,
            dst,
            src: [a, b, c],
        } => format!(
            "{} v{}, {}, {}, {}",
            op.mnemonic().to_ascii_lowercase(),
            dst.0,
            fmt_vec_src(a),
            fmt_vec_src(b),
            fmt_vec_src(c)
        ),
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
        AmdInst::GlobalAtomic {
            op,
            dst,
            vaddr,
            data,
            saddr,
        } => {
            let src = if op.wide() || op == crate::GlobalAtomicOp::CmpSwap {
                format!("v[{}:{}]", data.0, u16::from(data.0) + 1)
            } else {
                format!("v{}", data.0)
            };
            format!(
                "{} {}, v{}, {src}, {} sc0",
                op.mnemonic().to_ascii_lowercase(),
                if op.wide() {
                    format!("v[{}:{}]", dst.0, u16::from(dst.0) + 1)
                } else {
                    format!("v{}", dst.0)
                },
                vaddr.0,
                fmt_pair(saddr)
            )
        }
        AmdInst::GlobalLoadU32x2 {
            dst,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_load_dwordx2 v[{}:{}], v{}, {}{}",
            dst.0,
            u16::from(dst.0) + 1,
            vaddr.0,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalStoreU32x2 {
            data,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_store_dwordx2 v{}, v[{}:{}], {}{}",
            vaddr.0,
            data.0,
            u16::from(data.0) + 1,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalLoadU32x4 {
            dst,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_load_dwordx4 v[{}:{}], v{}, {}{}",
            dst.0,
            u16::from(dst.0) + 3,
            vaddr.0,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalStoreU32x4 {
            data,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_store_dwordx4 v{}, v[{}:{}], {}{}",
            vaddr.0,
            data.0,
            u16::from(data.0) + 3,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalLoadU8 {
            dst,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_load_ubyte v{}, v{}, {}{}",
            dst.0,
            vaddr.0,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalLoadU16 {
            dst,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_load_ushort v{}, v{}, {}{}",
            dst.0,
            vaddr.0,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalLoadU32 {
            dst,
            vaddr,
            saddr,
            offset,
        } => {
            let op = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "global_load_dword",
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
        AmdInst::GlobalStoreU8 {
            data,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_store_byte v{}, v{}, {}{}",
            vaddr.0,
            data.0,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalStoreU16 {
            data,
            vaddr,
            saddr,
            offset,
        } => format!(
            "global_store_short v{}, v{}, {}{}",
            vaddr.0,
            data.0,
            fmt_pair(saddr),
            fmt_offset_suffix(offset)
        ),
        AmdInst::GlobalStoreU32 {
            vaddr,
            data,
            saddr,
            offset,
        } => {
            let op = match arch {
                AmdArch::Cdna3 | AmdArch::Cdna4 => "global_store_dword",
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
