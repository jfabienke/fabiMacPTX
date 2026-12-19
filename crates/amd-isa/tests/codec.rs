// SPDX-License-Identifier: MIT OR Apache-2.0
//! AMD03: Bijective round-trip, coverage accounting, golden-vector, and negative codec tests
//! for both AMD CDNA3 (`gfx942`) and RDNA4 (`gfx1201`).

use amd_isa::{
    AmdArch, AmdInst, AmdTarget, Cdna3WaitCnt, IsaError, ScalarSrc, Sgpr, SgprPair, SgprQuad,
    VecSrc, Vgpr, decode_inst, decode_program, disassemble_inst, encode_inst, encode_program,
};

fn common_admitted_insts() -> Vec<AmdInst> {
    vec![
        AmdInst::SNop { count: 0 },
        AmdInst::SNop { count: 15 },
        AmdInst::SLoad64 {
            dst: SgprPair(4),
            base: SgprPair(0),
            offset: 0,
        },
        AmdInst::SLoad64 {
            dst: SgprPair(6),
            base: SgprPair(0),
            offset: 8,
        },
        AmdInst::SLoad128 {
            dst: SgprQuad(4),
            base: SgprPair(0),
            offset: 0,
        },
        AmdInst::SMovB32 {
            dst: Sgpr(0),
            src: ScalarSrc::InlineInt(0),
        },
        AmdInst::SMovB32 {
            dst: Sgpr(101),
            src: ScalarSrc::InlineInt(-16),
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
            shift: ScalarSrc::Literal(0x0000_0007),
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
            rhs: Vgpr(2),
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
        AmdInst::VMulLoU32 {
            dst: Vgpr(2),
            lhs: VecSrc::Vgpr(Vgpr(0)),
            rhs: VecSrc::Vgpr(Vgpr(1)),
        },
        AmdInst::VReadlaneB32 {
            dst: Sgpr(8),
            src: Vgpr(1),
            lane: ScalarSrc::InlineInt(0),
        },
        AmdInst::VReadlaneB32 {
            dst: Sgpr(9),
            src: Vgpr(1),
            lane: ScalarSrc::InlineInt(32),
        },
        AmdInst::VReadlaneB32 {
            dst: Sgpr(10),
            src: Vgpr(1),
            lane: ScalarSrc::InlineInt(63),
        },
        AmdInst::DsBpermuteB32 {
            dst: Vgpr(2),
            addr: Vgpr(1),
            data: Vgpr(0),
            offset: 0,
        },
        AmdInst::DsBpermuteB32 {
            dst: Vgpr(2),
            addr: Vgpr(1),
            data: Vgpr(0),
            offset: 16,
        },
        AmdInst::GlobalLoadU32 {
            dst: Vgpr(1),
            vaddr: Vgpr(0),
            saddr: SgprPair(4),
            offset: 0,
        },
        AmdInst::GlobalLoadU32 {
            dst: Vgpr(1),
            vaddr: Vgpr(0),
            saddr: SgprPair(4),
            offset: 16,
        },
        AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(0),
            data: Vgpr(1),
            saddr: SgprPair(6),
            offset: 0,
        },
        AmdInst::GlobalStoreU32 {
            vaddr: Vgpr(0),
            data: Vgpr(1),
            saddr: SgprPair(6),
            offset: -16,
        },
        AmdInst::SEndpgm,
    ]
}

#[test]
fn coverage_accounting_totals_match_pinned_xml() {
    for (arch, exp_recs, exp_insts, exp_encs) in [
        (AmdArch::Cdna3, 2465usize, 1150usize, 32usize),
        (AmdArch::Rdna4, 5031usize, 1264usize, 46usize),
    ] {
        let cov = arch.coverage();
        assert_eq!(cov.xml_records, exp_recs);
        assert_eq!(cov.xml_instructions, exp_insts);
        assert_eq!(cov.xml_encodings, exp_encs);
        let unsup_sum: usize = cov.unsupported_by_reason.iter().map(|(_, c)| *c).sum();
        assert_eq!(cov.admitted_forms + unsup_sum, cov.xml_records);
        assert_eq!(arch.admitted_forms().len(), cov.admitted_forms);
        assert_eq!(arch.admitted_encodings().len(), cov.admitted_encodings);
    }
}

#[test]
fn design_doc_golden_vectors_match_exact_bytes() {
    // From docs/amd-backend.md "Independent encoding checks":
    let samples = [
        (
            AmdInst::VAddF32 {
                dst: Vgpr(0),
                lhs: VecSrc::Vgpr(Vgpr(1)),
                rhs: Vgpr(2),
            },
            &[0x01u8, 0x05, 0x00, 0x02][..],
            &[0x01u8, 0x05, 0x00, 0x06][..],
        ),
        (
            AmdInst::DsBpermuteB32 {
                dst: Vgpr(0),
                addr: Vgpr(1),
                data: Vgpr(2),
                offset: 0,
            },
            &[0x00u8, 0x00, 0x7e, 0xd8, 0x01, 0x02, 0x00, 0x00][..],
            &[0x00u8, 0x00, 0xcc, 0xda, 0x01, 0x02, 0x00, 0x00][..],
        ),
        (
            AmdInst::SEndpgm,
            &[0x00u8, 0x00, 0x81, 0xbf][..],
            &[0x00u8, 0x00, 0xb0, 0xbf][..],
        ),
    ];

    for (inst, cdna3_exp, rdna4_exp) in samples {
        let mut b3 = Vec::new();
        encode_inst(AmdArch::Cdna3, inst, &mut b3).expect("cdna3 encode");
        assert_eq!(b3, cdna3_exp, "cdna3 mismatch for {inst:?}");
        let (d3, n3) = decode_inst(AmdArch::Cdna3, &b3, 0).expect("cdna3 decode");
        assert_eq!((d3, n3), (inst, b3.len()));

        let mut b4 = Vec::new();
        encode_inst(AmdArch::Rdna4, inst, &mut b4).expect("rdna4 encode");
        assert_eq!(b4, rdna4_exp, "rdna4 mismatch for {inst:?}");
        let (d4, n4) = decode_inst(AmdArch::Rdna4, &b4, 0).expect("rdna4 decode");
        assert_eq!((d4, n4), (inst, b4.len()));
    }
}

#[test]
fn bijective_round_trip_all_admitted_forms_cdna3_and_rdna4() {
    let mut cdna3_prog = common_admitted_insts();
    cdna3_prog.insert(0, AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)));
    cdna3_prog.insert(1, AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)));
    cdna3_prog.insert(2, AmdInst::SWaitCnt(Cdna3WaitCnt::all_zero()));

    let bytes3 = encode_program(AmdArch::Cdna3, &cdna3_prog).expect("cdna3 encode_program");
    let decoded3 = decode_program(AmdArch::Cdna3, &bytes3).expect("cdna3 decode_program");
    assert_eq!(decoded3, cdna3_prog);
    let reencoded3 = encode_program(AmdArch::Cdna3, &decoded3).expect("cdna3 re-encode");
    assert_eq!(reencoded3, bytes3);

    let mut rdna4_prog = common_admitted_insts();
    rdna4_prog.insert(0, AmdInst::SWaitKmCnt(0));
    rdna4_prog.insert(1, AmdInst::SWaitLoadCnt(0));
    rdna4_prog.insert(2, AmdInst::SWaitStoreCnt(0));
    rdna4_prog.insert(3, AmdInst::SWaitDsCnt(0));
    rdna4_prog.insert(4, AmdInst::SWaitAlu(0));
    // Test boundary SGPR 105 on RDNA4.
    rdna4_prog.insert(
        5,
        AmdInst::SMovB32 {
            dst: Sgpr(105),
            src: ScalarSrc::InlineInt(64),
        },
    );

    let bytes4 = encode_program(AmdArch::Rdna4, &rdna4_prog).expect("rdna4 encode_program");
    let decoded4 = decode_program(AmdArch::Rdna4, &bytes4).expect("rdna4 decode_program");
    assert_eq!(decoded4, rdna4_prog);
    let reencoded4 = encode_program(AmdArch::Rdna4, &decoded4).expect("rdna4 re-encode");
    assert_eq!(reencoded4, bytes4);

    // Disassembler produces non-empty canonical assembly for every instruction.
    for inst in &cdna3_prog {
        assert!(!disassemble_inst(AmdArch::Cdna3, *inst).is_empty());
    }
    for inst in &rdna4_prog {
        assert!(!disassemble_inst(AmdArch::Rdna4, *inst).is_empty());
    }
}

#[test]
fn negative_legality_and_corruption_cases_fail_closed() {
    // 1. Invalid wave size on CDNA3.
    assert!(matches!(
        AmdTarget::new(AmdArch::Cdna3, 32),
        Err(IsaError::InvalidTargetWaveSize { .. })
    ));
    assert!(AmdTarget::new(AmdArch::Rdna4, 32).is_ok());
    assert!(AmdTarget::new(AmdArch::Rdna4, 64).is_ok());

    // 2. Cross-target wait instructions rejected.
    let mut tmp = Vec::new();
    assert!(matches!(
        encode_inst(
            AmdArch::Rdna4,
            AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)),
            &mut tmp
        ),
        Err(IsaError::UnsupportedForTarget { .. })
    ));
    assert!(matches!(
        encode_inst(AmdArch::Cdna3, AmdInst::SWaitLoadCnt(0), &mut tmp),
        Err(IsaError::UnsupportedForTarget { .. })
    ));

    // 3. SGPR bounds and tuple alignment checks.
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::SMovB32 {
                dst: Sgpr(102),
                src: ScalarSrc::InlineInt(0)
            },
            &mut tmp
        ),
        Err(IsaError::InvalidRegister { .. })
    ));
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::SLoad64 {
                dst: SgprPair(3),
                base: SgprPair(0),
                offset: 0
            },
            &mut tmp
        ),
        Err(IsaError::UnalignedRegisterTuple { align: 2, .. })
    ));
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::SLoad128 {
                dst: SgprQuad(2),
                base: SgprPair(0),
                offset: 0
            },
            &mut tmp
        ),
        Err(IsaError::UnalignedRegisterTuple { align: 4, .. })
    ));

    // 4. Conflicting literals and disallowed literals.
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::SAddU32 {
                dst: Sgpr(4),
                lhs: ScalarSrc::Literal(1),
                rhs: ScalarSrc::Literal(2),
            },
            &mut tmp
        ),
        Err(IsaError::ConflictingLiterals { .. })
    ));
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::VReadlaneB32 {
                dst: Sgpr(4),
                src: Vgpr(0),
                lane: ScalarSrc::Literal(0),
            },
            &mut tmp
        ),
        Err(IsaError::LiteralNotAllowed { .. })
    ));
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::VAddF32 {
                dst: Vgpr(0),
                lhs: VecSrc::Scalar(ScalarSrc::Literal(0x3f80_0000)),
                rhs: Vgpr(1),
            },
            &mut tmp
        ),
        Err(IsaError::LiteralNotAllowed { .. })
    ));

    // 5. Out-of-range offsets.
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::GlobalLoadU32 {
                dst: Vgpr(0),
                vaddr: Vgpr(1),
                saddr: SgprPair(4),
                offset: 4096,
            },
            &mut tmp
        ),
        Err(IsaError::OperandOutOfRange { .. })
    ));
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::SLoad64 {
                dst: SgprPair(4),
                base: SgprPair(0),
                offset: -4,
            },
            &mut tmp
        ),
        Err(IsaError::OperandOutOfRange { .. })
    ));

    // 6. Truncated words & trailing bytes rejected.
    assert!(matches!(
        decode_program(AmdArch::Cdna3, &[0x00, 0x00]),
        Err(IsaError::TruncatedInstruction { .. })
    ));
    let mut lit_bytes = Vec::new();
    encode_inst(
        AmdArch::Cdna3,
        AmdInst::SMovB32 {
            dst: Sgpr(4),
            src: ScalarSrc::Literal(0xdead_beef),
        },
        &mut lit_bytes,
    )
    .expect("encode lit");
    assert!(matches!(
        decode_inst(AmdArch::Cdna3, &lit_bytes[..4], 0),
        Err(IsaError::TruncatedInstruction { need_bytes: 8, .. })
    ));

    // 7. Reserved bits set in S_ENDPGM, S_WAITCNT, VOP3, and GLOBAL_LOAD rejected on decode.
    assert!(matches!(
        decode_inst(AmdArch::Cdna3, &[0x01, 0x00, 0x81, 0xbf], 0),
        Err(IsaError::ReservedBitsSet { .. })
    ));
    assert!(matches!(
        decode_inst(AmdArch::Cdna3, &[0xff, 0xf0, 0x8c, 0xbf], 0),
        Err(IsaError::ReservedBitsSet { .. })
    ));
    let mut rl_bytes = Vec::new();
    encode_inst(
        AmdArch::Rdna4,
        AmdInst::VReadlaneB32 {
            dst: Sgpr(8),
            src: Vgpr(1),
            lane: ScalarSrc::InlineInt(0),
        },
        &mut rl_bytes,
    )
    .expect("encode readlane");
    // Corrupt VOP3 CLAMP bit in w0[15].
    rl_bytes[1] |= 0x80;
    assert!(matches!(
        decode_inst(AmdArch::Rdna4, &rl_bytes, 0),
        Err(IsaError::ReservedBitsSet { .. })
    ));

    // 8. Centralized scalar constant-bus legality across VALU families (encode AND decode).
    //    CDNA3 allows at most 1 distinct scalar/literal constant-bus source (implicit VCC counts as 1).
    //    RDNA4 allows up to 2 distinct constant-bus sources.
    let cdna3_cbus_reject = [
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
            false_src: VecSrc::Scalar(ScalarSrc::ExecLo),
            true_src: Vgpr(2),
        },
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
    ];
    for bad in cdna3_cbus_reject {
        tmp.clear();
        assert!(
            matches!(
                encode_inst(AmdArch::Cdna3, bad, &mut tmp),
                Err(IsaError::ConstantBusViolation { .. })
            ),
            "expected CDNA3 constant-bus rejection for {bad:?}"
        );
        // Same instruction is legal on RDNA4 (2 constant-bus ports).
        tmp.clear();
        assert!(
            encode_inst(AmdArch::Rdna4, bad, &mut tmp).is_ok(),
            "expected RDNA4 acceptance for {bad:?}"
        );
    }
    // Literal in V_CNDMASK_B32 is also rejected on CDNA3 (constant-bus violation).
    tmp.clear();
    assert!(matches!(
        encode_inst(
            AmdArch::Cdna3,
            AmdInst::VCndMaskB32 {
                dst: Vgpr(0),
                false_src: VecSrc::Scalar(ScalarSrc::Literal(0x1234_5678)),
                true_src: Vgpr(2),
            },
            &mut tmp
        ),
        Err(IsaError::ConstantBusViolation { .. })
    ));

    // Same SGPR used twice in V_MUL_LO_U32 uses 1 constant-bus port -> legal on CDNA3 too!
    tmp.clear();
    let same_sgpr_mul = AmdInst::VMulLoU32 {
        dst: Vgpr(0),
        lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(4))),
        rhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(4))),
    };
    encode_inst(AmdArch::Cdna3, same_sgpr_mul, &mut tmp).expect("same sgpr legal on cdna3");
    assert_eq!(
        decode_inst(AmdArch::Cdna3, &tmp, 0).expect("decode same sgpr"),
        (same_sgpr_mul, 8)
    );

    // Handcrafted CDNA3 raw bytes for `v_mul_lo_u32 v0, s0, s1` MUST be rejected on decode!
    // Take valid `v_mul_lo_u32 v0, s0, s0` bytes and change SRC1 (w1[17:9]) from s0 (0) to s1 (1).
    let mut bad_mul_bytes = Vec::new();
    encode_inst(
        AmdArch::Cdna3,
        AmdInst::VMulLoU32 {
            dst: Vgpr(0),
            lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(0))),
            rhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(0))),
        },
        &mut bad_mul_bytes,
    )
    .expect("encode s0, s0");
    let mut w1 = u32::from_le_bytes(bad_mul_bytes[4..8].try_into().expect("w1"));
    w1 |= 1u32 << 9; // SRC1 = s1
    bad_mul_bytes[4..8].copy_from_slice(&w1.to_le_bytes());
    assert!(matches!(
        decode_inst(AmdArch::Cdna3, &bad_mul_bytes, 0),
        Err(IsaError::ConstantBusViolation {
            arch: AmdArch::Cdna3,
            instruction: "V_MUL_LO_U32"
        })
    ));

    // Handcrafted CDNA3 raw bytes for `v_cndmask_b32_e32 v0, vcc_lo, v2, vcc` rejected on decode!
    let mut bad_cnd_bytes = Vec::new();
    encode_inst(
        AmdArch::Cdna3,
        AmdInst::VCndMaskB32 {
            dst: Vgpr(0),
            false_src: VecSrc::Scalar(ScalarSrc::InlineInt(0)),
            true_src: Vgpr(2),
        },
        &mut bad_cnd_bytes,
    )
    .expect("encode inline 0");
    let mut w0 = u32::from_le_bytes(bad_cnd_bytes[0..4].try_into().expect("w0"));
    w0 = (w0 & !0x1ff) | 106; // SRC0 = VCC_LO (106)
    bad_cnd_bytes[0..4].copy_from_slice(&w0.to_le_bytes());
    assert!(matches!(
        decode_inst(AmdArch::Cdna3, &bad_cnd_bytes, 0),
        Err(IsaError::ConstantBusViolation {
            arch: AmdArch::Cdna3,
            instruction: "V_CNDMASK_B32"
        })
    ));

    // 9. Target validation and canonical ELF flags <-> target_id feature consistency.
    assert!(matches!(
        AmdTarget::new(AmdArch::Cdna3, 32),
        Err(IsaError::InvalidTargetWaveSize { .. })
    ));
    assert!(matches!(
        AmdTarget::rx9070xt_wave32().with_sramecc(Some(true)),
        Err(IsaError::UnsupportedTargetFeature { .. })
    ));
    assert!(matches!(
        AmdTarget::rx9070xt_wave32().with_xnack(Some(false)),
        Err(IsaError::UnsupportedTargetFeature { .. })
    ));
    let mi = AmdTarget::mi300x();
    assert_eq!(mi.target_id(), "amdgcn-amd-amdhsa-unknown-gfx942:sramecc+");
    assert_eq!(mi.elf_flags(), 0xd4c);
    let mi_xnack_off = mi.with_xnack(Some(false)).expect("xnack off");
    assert_eq!(
        mi_xnack_off.target_id(),
        "amdgcn-amd-amdhsa-unknown-gfx942:sramecc+:xnack-"
    );
    assert_eq!(mi_xnack_off.elf_flags(), 0xe4c);
    assert_eq!(
        AmdTarget::rx9070xt_wave32().target_id(),
        "amdgcn-amd-amdhsa-unknown-gfx1201"
    );
    assert_eq!(AmdTarget::rx9070xt_wave32().elf_flags(), 0x4e);

    // 10. Unknown opcode rejected (never skipped).
    assert!(matches!(
        decode_inst(AmdArch::Cdna3, &[0x00, 0x00, 0xfe, 0xbf], 0),
        Err(IsaError::UnknownOpcode { .. })
    ));
}
