// SPDX-License-Identifier: MIT OR Apache-2.0
//! AMD05: Standalone HSACO V5 emission, target resource model checks against LLVM controls,
//! ELF PHDR mapping checks, ABI contract verification, and single-field corruption tests.

use amd_codegen::{
    AbiLayout, HsacoError, HsacoSpec, LaunchContract, TargetResources, emit_hsaco, verify_hsaco,
    verify_hsaco_against_contract,
};
use amd_isa::{
    AmdArch, AmdInst, AmdTarget, Cdna3WaitCnt, ScalarSrc, Sgpr, SgprPair, SgprQuad, VecSrc, Vgpr,
    encode_inst, encode_program,
};

fn build_copy_hsaco(target: AmdTarget) -> Vec<u8> {
    let (abi, insts) = match target.arch() {
        AmdArch::Cdna3 | AmdArch::Cdna4 => (
            AbiLayout::two_u32_buffers(),
            vec![
                AmdInst::SLoad128 {
                    dst: SgprQuad(4),
                    base: SgprPair(0),
                    offset: 0,
                },
                AmdInst::SLshlB32 {
                    dst: Sgpr(8),
                    src: ScalarSrc::Sgpr(Sgpr(2)),
                    shift: ScalarSrc::InlineInt(7),
                },
                AmdInst::VAddU32 {
                    dst: Vgpr(0),
                    lhs: VecSrc::Scalar(ScalarSrc::Sgpr(Sgpr(8))),
                    rhs: Vgpr(0),
                },
                AmdInst::VLshlrevB32 {
                    dst: Vgpr(1),
                    shift: VecSrc::Scalar(ScalarSrc::InlineInt(2)),
                    src: Vgpr(0),
                },
                AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)),
                AmdInst::GlobalLoadU32 {
                    dst: Vgpr(2),
                    vaddr: Vgpr(1),
                    saddr: SgprPair(4),
                    offset: 0,
                },
                AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)),
                AmdInst::GlobalStoreU32 {
                    vaddr: Vgpr(1),
                    data: Vgpr(2),
                    saddr: SgprPair(6),
                    offset: 0,
                },
                AmdInst::SWaitCnt(Cdna3WaitCnt::vmcnt(0)),
                AmdInst::SEndpgm,
            ],
        ),
        AmdArch::Rdna4 => {
            // Single-workgroup copy fixture for RDNA4 (uses v0=tid_x, s[0:1]=kernarg_ptr, no s2).
            let mut abi = AbiLayout::two_u32_buffers();
            abi.enable_workgroup_id_x = false;
            (
                abi,
                vec![
                    AmdInst::SLoad128 {
                        dst: SgprQuad(4),
                        base: SgprPair(0),
                        offset: 0,
                    },
                    AmdInst::VLshlrevB32 {
                        dst: Vgpr(1),
                        shift: VecSrc::Scalar(ScalarSrc::InlineInt(2)),
                        src: Vgpr(0),
                    },
                    AmdInst::SWaitKmCnt(0),
                    AmdInst::GlobalLoadU32 {
                        dst: Vgpr(2),
                        vaddr: Vgpr(1),
                        saddr: SgprPair(4),
                        offset: 0,
                    },
                    AmdInst::SWaitLoadCnt(0),
                    AmdInst::GlobalStoreU32 {
                        vaddr: Vgpr(1),
                        data: Vgpr(2),
                        saddr: SgprPair(6),
                        offset: 0,
                    },
                    AmdInst::SWaitStoreCnt(0),
                    AmdInst::SEndpgm,
                ],
            )
        }
    };
    let code = encode_program(target.arch(), &insts).expect("encode copy");
    emit_hsaco(&HsacoSpec {
        target,
        entry_name: "kir_main".to_owned(),
        block_x: 128,
        abi,
        sgpr_count: 9,
        vgpr_count: 3,
        group_segment_fixed_size: 0,
        private_segment_fixed_size: 0,
        code,
    })
    .expect("emit copy hsaco")
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[test]
fn minimal_exit_and_copy_hsaco_verify_for_cdna_and_rdna4() {
    for target in [
        AmdTarget::mi300x(),
        AmdTarget::mi350x(),
        AmdTarget::mi350x().with_xnack(Some(false)).expect("xnack-"),
        AmdTarget::mi300x().with_xnack(Some(false)).expect("xnack-"),
        AmdTarget::rx9070xt_wave32(),
        AmdTarget::rx9070xt_wave64(),
    ] {
        // Minimal exit (`s_endpgm`).
        let exit_code = encode_program(target.arch(), &[AmdInst::SEndpgm]).expect("encode exit");
        let exit_elf = emit_hsaco(&HsacoSpec {
            target,
            entry_name: "kir_main".to_owned(),
            block_x: 128,
            abi: AbiLayout::empty(),
            sgpr_count: 1,
            vgpr_count: 1,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            code: exit_code,
        })
        .expect("emit exit hsaco");
        let info = verify_hsaco(&exit_elf, target).expect("verify exit hsaco");
        assert_eq!(info.entry_name, "kir_main");
        assert_eq!(info.descriptor_symbol, "kir_main.kd");
        assert_eq!(info.decoded_insts, 1);
        assert_eq!(info.metadata_wave_size, target.wave_size());
        assert_eq!(info.metadata_kernarg_size, 0);
        assert_eq!(info.reqd_workgroup_size, [128, 1, 1]);

        // Two-buffer copy HSACO.
        let copy_elf = build_copy_hsaco(target);
        let cinfo = verify_hsaco(&copy_elf, target).expect("verify copy hsaco");
        assert_eq!(cinfo.metadata_kernarg_size, 16);
        assert_eq!(cinfo.metadata_kernarg_align, 8);
        assert_eq!(cinfo.metadata_arg_count, 2);
        assert_eq!(cinfo.entry_vaddr % 256, 0);
        assert_eq!(cinfo.descriptor_vaddr % 64, 0);
    }
}

#[test]
fn cdna3_and_rdna4_resource_descriptors_match_llvm_controls() {
    // AMD-R02: Exact RSRC1 allocation fields verified against LLVM 23.1.5 controls on gfx942:
    //   arch  9 SGPR, 7 VGPR -> total 15 SGPR (sgran=1), 7 VGPR (vgran=0, step=8) -> RSRC1[9:0] = 0x040, ACCUM_OFFSET = 1
    //   arch 12 SGPR, 7 VGPR -> total 18 SGPR (sgran=2), 7 VGPR (vgran=0, step=8) -> RSRC1[9:0] = 0x080, ACCUM_OFFSET = 1
    //   arch 13 SGPR, 7 VGPR -> total 19 SGPR (sgran=2), 7 VGPR (vgran=0, step=8) -> RSRC1[9:0] = 0x080, ACCUM_OFFSET = 1
    let mi300x = AmdTarget::mi300x();
    for (arch_s, arch_v, exp_rsrc1_alloc, exp_rsrc3, exp_meta_s) in [
        (1u16, 1u16, 0x000u32, 0u32, 7u16),
        (4, 4, 0x040, 0, 10),
        (9, 7, 0x040, 1, 15),
        (12, 7, 0x080, 1, 18),
        (13, 7, 0x080, 1, 19),
        (14, 8, 0x080, 1, 20),
        (14, 9, 0x081, 2, 20),
        (15, 16, 0x081, 3, 21),
        (16, 17, 0x082, 4, 22),
    ] {
        let res = TargetResources::for_target(mi300x, arch_s, arch_v, 0).expect("cdna3 res");
        let alloc_bits = res.granulated_vgpr_count | (res.granulated_sgpr_count << 6);
        assert_eq!(
            alloc_bits, exp_rsrc1_alloc,
            "CDNA3 s={arch_s} v={arch_v} RSRC1[9:0]"
        );
        assert_eq!(
            res.accum_offset_field, exp_rsrc3,
            "CDNA3 RSRC3 ACCUM_OFFSET"
        );
        assert_eq!(res.metadata_sgpr_count, exp_meta_s, "CDNA3 .sgpr_count");
    }

    // RDNA4 wave32 (VGPR step=8, sgran=0) vs wave64 (VGPR step=4, sgran=0).
    let w32 = AmdTarget::rx9070xt_wave32();
    let w64 = AmdTarget::rx9070xt_wave64();
    assert_eq!(
        TargetResources::for_target(w32, 13, 8, 0)
            .expect("w32")
            .granulated_vgpr_count,
        0
    );
    assert_eq!(
        TargetResources::for_target(w32, 13, 9, 0)
            .expect("w32")
            .granulated_vgpr_count,
        1
    );
    assert_eq!(
        TargetResources::for_target(w64, 13, 7, 0)
            .expect("w64")
            .granulated_vgpr_count,
        1
    );
    assert_eq!(
        TargetResources::for_target(w64, 13, 9, 0)
            .expect("w64")
            .granulated_vgpr_count,
        2
    );
    assert_eq!(
        TargetResources::for_target(w32, 13, 8, 0)
            .expect("w32")
            .granulated_sgpr_count,
        0
    );
}

#[test]
fn single_field_corruptions_and_abi_mapping_tampering_are_rejected() {
    let target = AmdTarget::mi300x();
    let valid = build_copy_hsaco(target);
    let info = verify_hsaco(&valid, target).expect("valid baseline");
    let contract = LaunchContract {
        entry_name: "kir_main".to_owned(),
        block_x: 128,
        max_grid_x: 4_194_303,
        elements_per_work_item: 1,
        abi: AbiLayout::two_u32_buffers(),
        requires_disjoint_buffers: true,
        logical_width: 64,
        physical_width: 64,
    };
    verify_hsaco_against_contract(&valid, target, &contract).expect("contract verify");

    let kd_off = info.descriptor_file_offset;
    let text_off = info.code_file_offset;

    // 1. Corrupt ELF magic.
    let mut bad = valid.clone();
    bad[0] = 0x00;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidElfHeader(_))
    ));

    // 2. Corrupt EI_OSABI.
    let mut bad = valid.clone();
    bad[7] = 0;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidElfHeader(_))
    ));

    // 3. Corrupt EI_ABIVERSION (COv4 instead of COv5).
    let mut bad = valid.clone();
    bad[8] = 2;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidElfHeader(_))
    ));

    // 4. Corrupt e_flags processor ID & AMD-R08 feature flag mismatch.
    let mut bad = valid.clone();
    bad[48] = 0x4e;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidElfHeader(_))
    ));
    assert!(matches!(
        verify_hsaco(&valid, target.with_xnack(Some(false)).expect("xnack-")),
        Err(HsacoError::InvalidElfHeader(_))
    ));

    // 5. Wrong target passed to verifier.
    assert!(matches!(
        verify_hsaco(&valid, AmdTarget::rx9070xt_wave64()),
        Err(HsacoError::InvalidElfHeader(_))
    ));

    // 6. Corrupt .kd reserved bytes.
    let mut bad = valid.clone();
    bad[kd_off + 12] = 0x01;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 7. Corrupt .kd kernel_code_entry_byte_offset.
    let mut bad = valid.clone();
    bad[kd_off + 16] ^= 0x04;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 8. Corrupt .kd kernarg_size (disagrees with metadata).
    let mut bad = valid.clone();
    bad[kd_off + 8] = 32;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 9. Corrupt .kd ENABLE_WAVEFRONT_SIZE32 bit on CDNA3.
    let mut bad = valid.clone();
    bad[kd_off + 57] |= 0x04;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 10. Corrupt .kd SGPR granule below shader + reserved usage.
    let mut bad = valid.clone();
    bad[kd_off + 48] &= 0x3f;
    bad[kd_off + 49] &= 0xfc;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 11. Corrupt NT_AMDGPU_METADATA note type.
    let mut bad = valid.clone();
    let note_off = 400usize;
    bad[note_off + 8] = 31;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidMetadataNote(_))
    ));

    // 12. Replace terminating S_ENDPGM with S_NOP 0.
    let mut bad = valid.clone();
    let end_off = text_off + info.code_bytes - 4;
    bad[end_off..end_off + 4].copy_from_slice(&[0x00, 0x00, 0x80, 0xbf]);
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidCode(_))
    ));

    // --- AMD-R03: ALL SIX launch-ABI tamper regressions ---

    // 13a. Disable ENABLE_SGPR_KERNARG_SEGMENT_PTR in kernel_code_properties.
    let mut bad = valid.clone();
    bad[kd_off + 56] &= !(1 << 3);
    assert!(verify_hsaco(&bad, target).is_err());
    assert!(verify_hsaco_against_contract(&bad, target, &contract).is_err());

    // 13b. Disable ENABLE_SGPR_WORKGROUP_ID_X in compute_pgm_rsrc2.
    let mut bad = valid.clone();
    bad[kd_off + 52] &= !(1 << 7);
    assert!(verify_hsaco(&bad, target).is_err());
    assert!(verify_hsaco_against_contract(&bad, target, &contract).is_err());

    // 13c. Change USER_SGPR_COUNT in compute_pgm_rsrc2 (from 2 to 4).
    let mut bad = valid.clone();
    let mut r2 = u32::from_le_bytes(bad[kd_off + 52..kd_off + 56].try_into().expect("r2"));
    r2 = (r2 & !(0x1f << 1)) | (4 << 1);
    bad[kd_off + 52..kd_off + 56].copy_from_slice(&r2.to_le_bytes());
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 13d. Overlap the two argument offsets in MessagePack metadata (second `.offset`: 8 -> 0).
    let mut bad = valid.clone();
    let mut needle = Vec::new();
    needle.push(0xa7); // fixstr len 7: ".offset"
    needle.extend_from_slice(b".offset");
    needle.push(8u8); // positive fixint 8
    let off_pos = find_subslice(&bad, &needle).expect("find second .offset=8");
    bad[off_pos + needle.len() - 1] = 0; // overlap with first arg [0..8)
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidMetadataNote(_))
    ));

    // 13e. Change .reqd_workgroup_size[0] from 128 (0xcc 0x80) to 64 (0xcc 0x40 -> wait: 128 is uint8 0xcc 0x80).
    let mut bad = valid.clone();
    let mut wg_needle = Vec::new();
    wg_needle.push(0xb4); // fixstr len 20: ".reqd_workgroup_size"
    wg_needle.extend_from_slice(b".reqd_workgroup_size");
    wg_needle.push(0x93); // fixarray len 3
    wg_needle.push(0xcc); // uint8
    wg_needle.push(128);
    let wg_pos = find_subslice(&bad, &wg_needle).expect("find .reqd_workgroup_size");
    bad[wg_pos + wg_needle.len() - 1] = 64; // disagrees with max_flat_workgroup_size=128 AND contract!
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidMetadataNote(_))
    ));

    // 13f. Change .kernarg_segment_align from 8 to 4 in MessagePack metadata.
    let mut bad = valid.clone();
    let mut align_needle = Vec::new();
    align_needle.push(0xb6); // fixstr len 22: ".kernarg_segment_align"
    align_needle.extend_from_slice(b".kernarg_segment_align");
    align_needle.push(8u8);
    let al_pos = find_subslice(&bad, &align_needle).expect("find .kernarg_segment_align");
    bad[al_pos + align_needle.len() - 1] = 4;
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidMetadataNote(_))
    ));

    // --- AMD-R04: ELF PT_LOAD VA shift & premature S_ENDPGM & deleted wait ---

    // 14a. Shift the executable PT_LOAD virtual address by +1 page (+0x1000).
    let mut bad = valid.clone();
    // Executable PT_LOAD is PHDR index 2: starts at 64 + 2*56 = 176; p_vaddr is at +16.
    let p2_va_off = 64 + 2 * 56 + 16;
    let old_va = u64::from_le_bytes(bad[p2_va_off..p2_va_off + 8].try_into().expect("va"));
    bad[p2_va_off..p2_va_off + 8].copy_from_slice(&(old_va + 0x1000).to_le_bytes());
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidProgramHeaders(_))
    ));

    // 14b. Replace an intermediate wait instruction with S_ENDPGM (premature exit).
    let mut bad = valid.clone();
    let mut endpgm_bytes = Vec::new();
    encode_inst(AmdArch::Cdna3, AmdInst::SEndpgm, &mut endpgm_bytes).expect("endpgm");
    let mut wait_bytes = Vec::new();
    encode_inst(
        AmdArch::Cdna3,
        AmdInst::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0)),
        &mut wait_bytes,
    )
    .expect("wait");
    let wait_rel = find_subslice(&bad[text_off..text_off + info.code_bytes], &wait_bytes)
        .expect("find lgkmcnt");
    bad[text_off + wait_rel..text_off + wait_rel + 4].copy_from_slice(&endpgm_bytes);
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidCode(_))
    ));

    // 14c. Replace the SMEM wait instruction with S_NOP 0 -> caught by hazard check in verify_hsaco!
    let mut bad = valid.clone();
    let mut nop_bytes = Vec::new();
    encode_inst(AmdArch::Cdna3, AmdInst::SNop { count: 0 }, &mut nop_bytes).expect("nop");
    bad[text_off + wait_rel..text_off + wait_rel + 4].copy_from_slice(&nop_bytes);
    assert!(matches!(
        verify_hsaco(&bad, target),
        Err(HsacoError::InvalidCode(_))
    ));

    // --- AMD-R12: Strict allowlist for unmodeled descriptor input flags & dimensions ---

    // 15a. Enable private segment buffer (kernel_code_properties bit 0).
    let mut bad = valid.clone();
    bad[kd_off + 56] |= 1 << 0;
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 15b. Enable dispatch pointer (kernel_code_properties bit 1).
    let mut bad = valid.clone();
    bad[kd_off + 56] |= 1 << 1;
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 15c. Enable queue pointer (kernel_code_properties bit 2).
    let mut bad = valid.clone();
    bad[kd_off + 56] |= 1 << 2;
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 15d. Enable private segment allocation (compute_pgm_rsrc2 bit 0).
    let mut bad = valid.clone();
    bad[kd_off + 52] |= 1 << 0;
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 15e. Enable workgroup ID Y (compute_pgm_rsrc2 bit 8).
    let mut bad = valid.clone();
    bad[kd_off + 53] |= 1 << 0; // bit 8 of rsrc2
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 15f. Change work-item ID dimensions (compute_pgm_rsrc2 bits [12:11] -> 1 = X,Y).
    let mut bad = valid.clone();
    bad[kd_off + 53] |= 1 << 3; // bit 11 of rsrc2
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 15g. Unmodeled RSRC3 bits outside ACCUM_OFFSET[5:0].
    let mut bad = valid.clone();
    bad[kd_off + 45] |= 0x01; // bit 8 of rsrc3
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));

    // 15h. Unmodeled RSRC1 mode bits (clear IEEE_MODE bit 23).
    let mut bad = valid.clone();
    bad[kd_off + 50] &= !(1 << 7); // bit 23 of rsrc1
    assert!(matches!(
        verify_hsaco_against_contract(&bad, target, &contract),
        Err(HsacoError::InvalidKernelDescriptor(_))
    ));
}

#[test]
fn cdna_targets_cannot_be_substituted_even_for_identical_code() {
    let a = AmdTarget::mi300x();
    let b = AmdTarget::mi350x();
    assert_eq!(b.elf_flags(), 0xd4f);
    assert_eq!(b.target_id(), "amdgcn-amd-amdhsa-unknown-gfx950:sramecc+");
    assert!(AmdTarget::new(AmdArch::Cdna4, 32).is_err());
    let mut elf = build_copy_hsaco(b);
    assert!(verify_hsaco(&elf, a).is_err());
    elf[48..52].copy_from_slice(&a.elf_flags().to_le_bytes());
    assert!(verify_hsaco(&elf, a).is_err());
    assert!(verify_hsaco(&elf, b).is_err());
}

#[test]
fn rocm_loader_requires_static_strings_and_matching_symbols() {
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let elf = build_copy_hsaco(target);
        let mut stripped = elf.clone();
        let name = find_subslice(&elf, b".strtab\0").expect("ordinary ELF string table");
        stripped[name + 1] = b'x';
        assert!(verify_hsaco(&stripped, target).is_err());

        let mut changed = elf.clone();
        let shoff = u64::from_le_bytes(elf[40..48].try_into().expect("e_shoff")) as usize;
        let sym = elf[shoff..]
            .as_chunks::<64>()
            .0
            .iter()
            .find(|sh| sh[4..8] == 2u32.to_le_bytes())
            .expect("SHT_SYMTAB");
        let off = u64::from_le_bytes(sym[24..32].try_into().expect("sh_offset")) as usize;
        changed[off + 24 + 8] ^= 1;
        assert!(verify_hsaco(&changed, target).is_err());
    }
}

#[test]
fn multi_page_shader_keeps_writable_segment_after_code() -> Result<(), Box<dyn std::error::Error>> {
    for target in [AmdTarget::mi300x(), AmdTarget::mi350x()] {
        let mut insts = vec![AmdInst::SNop { count: 0 }; 3072];
        insts.push(AmdInst::SEndpgm);
        let elf = emit_hsaco(&HsacoSpec {
            target,
            entry_name: "kir_main".into(),
            block_x: 64,
            abi: AbiLayout::empty(),
            sgpr_count: 1,
            vgpr_count: 1,
            group_segment_fixed_size: 0,
            private_segment_fixed_size: 0,
            code: encode_program(target.arch(), &insts)?,
        })?;
        let info = verify_hsaco(&elf, target)?;
        assert_eq!(info.decoded_insts, insts.len());
    }
    Ok(())
}
