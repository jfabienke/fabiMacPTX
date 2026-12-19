// SPDX-License-Identifier: MIT OR Apache-2.0
//! Emits exhaustive admitted instruction & boundary fixtures as NDJSON (`arch`, `asm`, `hex`)
//! for independent LLVM MC cross-checking (`tools/amd-isa-gen/crosscheck_llvm.py`).

use amd_isa::{
    AmdArch, AmdInst, Cdna3WaitCnt, ScalarSrc, Sgpr, SgprPair, SgprQuad, VecSrc, Vgpr,
    disassemble_inst, encode_inst,
};

fn boundary_fixtures(arch: AmdArch) -> Vec<AmdInst> {
    let max_s = arch.max_sgpr();
    let max_pair = max_s & !1;
    let max_quad = max_s & !3;
    let mut v = vec![
        AmdInst::SEndpgm,
        AmdInst::SNop { count: 0 },
        AmdInst::SNop { count: 1 },
        AmdInst::SNop { count: 15 },
        // Scalar loads: offsets & register boundaries
        AmdInst::SLoad64 {
            dst: SgprPair(4),
            base: SgprPair(0),
            offset: 0,
        },
        AmdInst::SLoad64 {
            dst: SgprPair(max_pair - 2),
            base: SgprPair(2),
            offset: 8,
        },
        AmdInst::SLoad64 {
            dst: SgprPair(8),
            base: SgprPair(0),
            offset: 0x000f_fffc,
        },
        AmdInst::SLoad128 {
            dst: SgprQuad(4),
            base: SgprPair(0),
            offset: 0,
        },
        AmdInst::SLoad128 {
            dst: SgprQuad(max_quad - 4),
            base: SgprPair(0),
            offset: 16,
        },
        // Scalar ALU: SGPR boundaries, inline constants -16/0/64, literals
        AmdInst::SMovB32 {
            dst: Sgpr(0),
            src: ScalarSrc::InlineInt(0),
        },
        AmdInst::SMovB32 {
            dst: Sgpr(max_s),
            src: ScalarSrc::InlineInt(-16),
        },
        AmdInst::SMovB32 {
            dst: Sgpr(5),
            src: ScalarSrc::InlineInt(64),
        },
        AmdInst::SMovB32 {
            dst: Sgpr(4),
            src: ScalarSrc::Literal(0x1234_5678),
        },
        AmdInst::SAddU32 {
            dst: Sgpr(4),
            lhs: ScalarSrc::Sgpr(Sgpr(4)),
            rhs: ScalarSrc::Sgpr(Sgpr(5)),
        },
        AmdInst::SAddU32 {
            dst: Sgpr(4),
            lhs: ScalarSrc::Literal(0xdead_beef),
            rhs: ScalarSrc::Sgpr(Sgpr(5)),
        },
        AmdInst::SAddU32 {
            dst: Sgpr(4),
            lhs: ScalarSrc::Sgpr(Sgpr(5)),
            rhs: ScalarSrc::Literal(0x0000_0100),
        },
        AmdInst::SAddcU32 {
            dst: Sgpr(5),
            lhs: ScalarSrc::Sgpr(Sgpr(5)),
            rhs: ScalarSrc::InlineInt(0),
        },
        AmdInst::SLshlB32 {
            dst: Sgpr(4),
            src: ScalarSrc::Sgpr(Sgpr(2)),
            shift: ScalarSrc::InlineInt(7),
        },
        AmdInst::SLshlB32 {
            dst: Sgpr(4),
            src: ScalarSrc::Sgpr(Sgpr(2)),
            shift: ScalarSrc::Literal(0x0000_0100),
        },
        AmdInst::SAndB32 {
            dst: Sgpr(8),
            lhs: ScalarSrc::Sgpr(Sgpr(2)),
            rhs: ScalarSrc::InlineInt(63),
        },
        AmdInst::SAndB32 {
            dst: Sgpr(8),
            lhs: ScalarSrc::Literal(0xffff_ffe0),
            rhs: ScalarSrc::Sgpr(Sgpr(2)),
        },
        AmdInst::SOrB32 {
            dst: Sgpr(8),
            lhs: ScalarSrc::Sgpr(Sgpr(2)),
            rhs: ScalarSrc::InlineInt(1),
        },
        AmdInst::SXorB32 {
            dst: Sgpr(8),
            lhs: ScalarSrc::Sgpr(Sgpr(2)),
            rhs: ScalarSrc::InlineInt(32),
        },
        AmdInst::SMulI32 {
            dst: Sgpr(4),
            lhs: ScalarSrc::Sgpr(Sgpr(2)),
            rhs: ScalarSrc::InlineInt(64),
        },
        AmdInst::SMulI32 {
            dst: Sgpr(4),
            lhs: ScalarSrc::Sgpr(Sgpr(2)),
            rhs: ScalarSrc::Literal(128),
        },
        // Vector ALU, compare, select
        AmdInst::VMovB32 {
            dst: Vgpr(0),
            src: VecSrc::Scalar(ScalarSrc::InlineInt(0)),
        },
        AmdInst::VMovB32 {
            dst: Vgpr(1),
            src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(4))),
        },
        AmdInst::VMovB32 {
            dst: Vgpr(255),
            src: VecSrc::Scalar(ScalarSrc::Literal(0x0001_0000)),
        },
        AmdInst::VAddU32 {
            dst: Vgpr(0),
            lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(4))),
            rhs: Vgpr(0),
        },
        AmdInst::VAddU32 {
            dst: Vgpr(3),
            lhs: VecSrc::Vgpr(Vgpr(1)),
            rhs: Vgpr(255),
        },
        AmdInst::VAddU32 {
            dst: Vgpr(3),
            lhs: VecSrc::Scalar(ScalarSrc::Literal(1024)),
            rhs: Vgpr(2),
        },
        AmdInst::VAddF32 {
            dst: Vgpr(0),
            lhs: VecSrc::Vgpr(Vgpr(1)),
            rhs: Vgpr(2),
        },
        AmdInst::VLshlrevB32 {
            dst: Vgpr(1),
            shift: VecSrc::Scalar(ScalarSrc::InlineInt(2)),
            src: Vgpr(0),
        },
        AmdInst::VAndB32 {
            dst: Vgpr(2),
            lhs: VecSrc::Scalar(ScalarSrc::InlineInt(31)),
            rhs: Vgpr(0),
        },
        AmdInst::VAndB32 {
            dst: Vgpr(2),
            lhs: VecSrc::Scalar(ScalarSrc::Literal(0xffff_ffe0)),
            rhs: Vgpr(0),
        },
        AmdInst::VOrB32 {
            dst: Vgpr(2),
            lhs: VecSrc::Vgpr(Vgpr(1)),
            rhs: Vgpr(0),
        },
        AmdInst::VXorB32 {
            dst: Vgpr(3),
            lhs: VecSrc::Scalar(ScalarSrc::InlineInt(16)),
            rhs: Vgpr(2),
        },
        AmdInst::VXorB32 {
            dst: Vgpr(3),
            lhs: VecSrc::Scalar(ScalarSrc::Literal(0x0000_0080)),
            rhs: Vgpr(2),
        },
        AmdInst::VCmpEqU32 {
            lhs: VecSrc::Scalar(ScalarSrc::InlineInt(0)),
            rhs: Vgpr(2),
        },
        AmdInst::VCmpNeU32 {
            lhs: VecSrc::Scalar(ScalarSrc::InlineInt(0)),
            rhs: Vgpr(2),
        },
        AmdInst::VCmpNeU32 {
            lhs: VecSrc::Scalar(ScalarSrc::Literal(0x0000_0100)),
            rhs: Vgpr(2),
        },
        AmdInst::VCndMaskB32 {
            dst: Vgpr(0),
            false_src: VecSrc::Vgpr(Vgpr(1)),
            true_src: Vgpr(2),
        },
        AmdInst::VCndMaskB32 {
            dst: Vgpr(0),
            false_src: if arch == AmdArch::Rdna4 {
                VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(8)))
            } else {
                VecSrc::Scalar(ScalarSrc::InlineInt(0))
            },
            true_src: Vgpr(2),
        },
        AmdInst::VMulLoU32 {
            dst: Vgpr(2),
            lhs: VecSrc::Vgpr(Vgpr(0)),
            rhs: VecSrc::Vgpr(Vgpr(1)),
        },
        AmdInst::VMulLoU32 {
            dst: Vgpr(2),
            lhs: VecSrc::Scalar(ScalarSrc::InlineInt(4)),
            rhs: VecSrc::Vgpr(Vgpr(1)),
        },
        // Lane exchange
        AmdInst::VReadlaneB32 {
            dst: Sgpr(8),
            src: Vgpr(1),
            lane: ScalarSrc::InlineInt(0),
        },
        AmdInst::VReadlaneB32 {
            dst: Sgpr(9),
            src: Vgpr(1),
            lane: ScalarSrc::InlineInt(31),
        },
        AmdInst::VReadlaneB32 {
            dst: Sgpr(10),
            src: Vgpr(1),
            lane: ScalarSrc::InlineInt(32),
        },
        AmdInst::VReadlaneB32 {
            dst: Sgpr(11),
            src: Vgpr(255),
            lane: ScalarSrc::InlineInt(63),
        },
        AmdInst::VReadlaneB32 {
            dst: Sgpr(12),
            src: Vgpr(0),
            lane: ScalarSrc::Sgpr(Sgpr(4)),
        },
        AmdInst::DsBpermuteB32 {
            dst: Vgpr(0),
            addr: Vgpr(1),
            data: Vgpr(2),
            offset: 0,
        },
        AmdInst::DsBpermuteB32 {
            dst: Vgpr(255),
            addr: Vgpr(10),
            data: Vgpr(20),
            offset: 128,
        },
        // Global memory load/store boundaries
        AmdInst::GlobalLoadU32 {
            dst: Vgpr(1),
            vaddr: Vgpr(0),
            saddr: SgprPair(4),
            offset: 0,
        },
        AmdInst::GlobalLoadU32 {
            dst: Vgpr(255),
            vaddr: Vgpr(254),
            saddr: SgprPair(max_pair - 2),
            offset: 4092,
        },
        AmdInst::GlobalLoadU32 {
            dst: Vgpr(1),
            vaddr: Vgpr(0),
            saddr: SgprPair(4),
            offset: -4096,
        },
        AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(0),
            data: Vgpr(1),
            saddr: SgprPair(6),
            offset: 0,
        },
        AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(254),
            data: Vgpr(255),
            saddr: SgprPair(max_pair - 2),
            offset: -16,
        },
    ];

    match arch {
        AmdArch::Cdna3 => {
            v.push(AmdInst::VMulLoU32 {
                dst: Vgpr(0),
                lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(4))),
                rhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(4))),
            });
            v.push(AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)));
            v.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)));
            v.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(16)));
            v.push(AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(62)));
            v.push(AmdInst::SWaitCnt(Cdna3WaitCnt::all_zero()));
        }
        AmdArch::Rdna4 => {
            v.push(AmdInst::VMulLoU32 {
                dst: Vgpr(0),
                lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(0))),
                rhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(1))),
            });
            v.push(AmdInst::VCndMaskB32 {
                dst: Vgpr(0),
                false_src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(8))),
                true_src: Vgpr(2),
            });
            v.push(AmdInst::SWaitLoadCnt(0));
            v.push(AmdInst::SWaitLoadCnt(63));
            v.push(AmdInst::SWaitStoreCnt(0));
            v.push(AmdInst::SWaitStoreCnt(15));
            v.push(AmdInst::SWaitKmCnt(0));
            v.push(AmdInst::SWaitKmCnt(31));
            v.push(AmdInst::SWaitDsCnt(0));
            v.push(AmdInst::SWaitDsCnt(63));
            v.push(AmdInst::SWaitAlu(0));
            v.push(AmdInst::SLoad64 {
                dst: SgprPair(4),
                base: SgprPair(0),
                offset: -16,
            });
            v.push(AmdInst::GlobalLoadU32 {
                dst: Vgpr(1),
                vaddr: Vgpr(0),
                saddr: SgprPair(4),
                offset: 1_048_576,
            });
            v.push(AmdInst::GlobalStoreU32 {
                vaddr: Vgpr(0),
                data: Vgpr(1),
                saddr: SgprPair(6),
                offset: -1_048_576,
            });
        }
    }
    v
}

/// Negative fixtures that MUST be rejected by BOTH our Rust encoder AND LLVM MC.
fn negative_constant_bus_fixtures(arch: AmdArch) -> Vec<AmdInst> {
    match arch {
        AmdArch::Cdna3 => vec![
            AmdInst::VMulLoU32 {
                dst: Vgpr(0),
                lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(0))),
                rhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(1))),
            },
            AmdInst::VMulLoU32 {
                dst: Vgpr(0),
                lhs: VecSrc::Scalar(ScalarSrc::VccLo),
                rhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(0))),
            },
            AmdInst::VMulLoU32 {
                dst: Vgpr(0),
                lhs: VecSrc::Scalar(ScalarSrc::ExecLo),
                rhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(0))),
            },
            AmdInst::VCndMaskB32 {
                dst: Vgpr(0),
                false_src: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(8))),
                true_src: Vgpr(2),
            },
            AmdInst::VCndMaskB32 {
                dst: Vgpr(0),
                false_src: VecSrc::Scalar(ScalarSrc::VccLo),
                true_src: Vgpr(2),
            },
            AmdInst::VCndMaskB32 {
                dst: Vgpr(0),
                false_src: VecSrc::Scalar(ScalarSrc::Literal(0x1234_5678)),
                true_src: Vgpr(2),
            },
        ],
        AmdArch::Rdna4 => Vec::new(),
    }
}

fn main() {
    for arch in [AmdArch::Cdna3, AmdArch::Rdna4] {
        for inst in boundary_fixtures(arch) {
            let mut bytes = Vec::new();
            if let Err(e) = encode_inst(arch, inst, &mut bytes) {
                eprintln!("encode error on {}: {e}", arch.processor());
                std::process::exit(1);
            }
            let asm = disassemble_inst(arch, inst);
            let mut hex = String::with_capacity(bytes.len() * 2);
            for b in &bytes {
                use std::fmt::Write as _;
                let _ = write!(hex, "{b:02x}");
            }
            println!(
                "{{\"kind\":\"positive\",\"arch\":\"{}\",\"asm\":\"{}\",\"hex\":\"{}\"}}",
                arch.processor(),
                asm,
                hex
            );
        }
        for bad in negative_constant_bus_fixtures(arch) {
            let mut bytes = Vec::new();
            if encode_inst(arch, bad, &mut bytes).is_ok() {
                eprintln!(
                    "expected constant-bus rejection on {} for {bad:?}",
                    arch.processor()
                );
                std::process::exit(1);
            }
            let asm = disassemble_inst(arch, bad);
            println!(
                "{{\"kind\":\"negative\",\"arch\":\"{}\",\"asm\":\"{}\"}}",
                arch.processor(),
                asm
            );
        }
    }
}
