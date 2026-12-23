#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Deterministic Rust ISA table generator for AMD CDNA3 (gfx942), CDNA4 (gfx950) and RDNA4 (gfx1201).

Development-only tool (Python stdlib only, never invoked by Cargo builds).
Reads pinned XML specs verified by schema.py and emits sorted, byte-reproducible
Rust tables into crates/amd-isa/src/generated/.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from schema import BitField, EncodingDef, InstructionDef, InstructionEncodingDef, IsaSpec, load_pinned_spec

GENERATOR_VERSION = "amd-isa-gen-0.1.0"

# Explicit admitted emitter/decoder forms per architecture: (InstructionName, EncodingName, ResolvedCondition)
# Every form here is derived directly from the pinned AMD XML and cross-checked in AMD03/AMD04.
ADMITTED_FORMS_CDNA3: Tuple[Tuple[str, str, str], ...] = (
    ("S_BARRIER", "ENC_SOPP", "default"),
    ("DS_READ_U8", "ENC_DS", "default"),
    ("DS_READ_U16", "ENC_DS", "default"),
    ("DS_WRITE_B8", "ENC_DS", "default"),
    ("DS_WRITE_B16", "ENC_DS", "default"),
    ("DS_ADD_U32", "ENC_DS", "default"),
    ("DS_WRXCHG_RTN_B32", "ENC_DS", "default"),
    ("DS_INC_RTN_U32", "ENC_DS", "default"),
    ("DS_OR_RTN_B32", "ENC_DS", "default"),
    ("DS_ADD_RTN_U32", "ENC_DS", "default"),
    ("DS_READ_B32", "ENC_DS", "default"),
    ("DS_WRITE_B32", "ENC_DS", "default"),
    ("DS_READ_B64", "ENC_DS", "default"),
    ("DS_WRITE_B64", "ENC_DS", "default"),
    ("V_MFMA_F64_16X16X4_F64", "VOP3P_MFMA", "default"),
    ("V_MFMA_F32_16X16X4_F32", "VOP3P_MFMA", "default"),
    ("V_MFMA_F32_16X16X16_F16", "VOP3P_MFMA", "default"),
    ("V_MFMA_F32_16X16X16_BF16", "VOP3P_MFMA", "default"),
    ("S_CBRANCH_SCC1", "ENC_SOPP", "default"),
    ("S_SETREG_IMM32_B32", "SOPK_INST_LITERAL", "default"),
    ("V_CVT_F32_U32", "ENC_VOP1", "default"),
    ("V_CVT_F32_I32", "ENC_VOP1", "default"),
    ("V_CVT_U32_F32", "ENC_VOP1", "default"),
    ("V_CVT_I32_F32", "ENC_VOP1", "default"),
    ("V_CVT_F64_F32", "ENC_VOP1", "default"),
    ("V_CVT_F32_F64", "ENC_VOP1", "default"),
    ("V_CVT_F64_U32", "ENC_VOP1", "default"),
    ("V_CVT_F64_I32", "ENC_VOP1", "default"),
    ("V_RNDNE_F32", "ENC_VOP1", "default"),
    ("V_FLOOR_F32", "ENC_VOP1", "default"),
    ("V_CEIL_F32", "ENC_VOP1", "default"),
    ("V_TRUNC_F32", "ENC_VOP1", "default"),
    ("V_SQRT_F32", "ENC_VOP1", "default"),
    ("V_RSQ_F32", "ENC_VOP1", "default"),
    ("V_EXP_F32", "ENC_VOP1", "default"),
    ("V_LOG_F32", "ENC_VOP1", "default"),
    ("V_SQRT_F64", "ENC_VOP1", "default"),
    ("V_RSQ_F64", "ENC_VOP1", "default"),
    ("V_CVT_I32_F64", "ENC_VOP1", "default"),
    ("V_CVT_U32_F64", "ENC_VOP1", "default"),
    ("V_CVT_F32_F16", "ENC_VOP1", "default"),
    ("V_CVT_F16_F32", "ENC_VOP1", "default"),
    ("V_RNDNE_F64", "ENC_VOP1", "default"),
    ("V_TRUNC_F64", "ENC_VOP1", "default"),
    ("V_FLOOR_F64", "ENC_VOP1", "default"),
    ("V_RCP_F64", "ENC_VOP1", "default"),
    ("V_MUL_F32", "ENC_VOP2", "default"),
    ("V_DOT4_U32_U8", "ENC_VOP3P", "default"),
    ("V_AND_OR_B32", "ENC_VOP3", "default"),
    ("V_OR3_B32", "ENC_VOP3", "default"),
    ("V_ADD3_U32", "ENC_VOP3", "default"),
    ("V_LSHL_ADD_U32", "ENC_VOP3", "default"),
    ("V_ADD_LSHL_U32", "ENC_VOP3", "default"),
    ("V_LSHL_OR_B32", "ENC_VOP3", "default"),
    ("V_FMA_F32", "ENC_VOP3", "default"),
    ("V_SUB_U32", "ENC_VOP2", "default"),
    ("V_CMPX_LT_U32", "ENC_VOPC", "default"),
    ("V_CMPX_LT_I32", "ENC_VOPC", "default"),
    ("V_CMP_LT_U32", "ENC_VOPC", "default"),
    ("V_CMP_LT_I32", "ENC_VOPC", "default"),
    ("V_ADD_F64", "ENC_VOP3", "default"),
    ("V_MUL_F64", "ENC_VOP3", "default"),
    ("V_FMA_F64", "ENC_VOP3", "default"),
    ("V_LSHRREV_B32", "ENC_VOP2", "default"),
    ("GLOBAL_ATOMIC_ADD", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_SWAP", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_CMPSWAP", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_SMIN", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_SMAX", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_UMIN", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_UMAX", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_INC", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_DEC", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_AND", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_OR", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_XOR", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_ADD_F64", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_ADD_X2", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_ATOMIC_ADD_F32", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_LOAD_UBYTE", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_LOAD_USHORT", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_STORE_BYTE", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_STORE_SHORT", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_LOAD_DWORDX2", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_STORE_DWORDX2", "ENC_FLAT_GLBL", "implicit_default"),
    # Control / wait
    ("S_ENDPGM", "ENC_SOPP", "default"),
    ("S_NOP", "ENC_SOPP", "default"),
    ("S_WAITCNT", "ENC_SOPP", "default"),
    # Scalar memory (kernarg loads)
    ("S_LOAD_DWORDX2", "ENC_SMEM", "default"),
    ("S_LOAD_DWORDX4", "ENC_SMEM", "default"),
    # Scalar ALU (default + literal extension)
    ("S_MOV_B64", "ENC_SOP1", "default"),
    ("S_MOV_B32", "ENC_SOP1", "default"),
    ("S_MOV_B32", "SOP1_INST_LITERAL", "has_lit_0"),
    ("S_ADD_U32", "ENC_SOP2", "default"),
    ("S_ADD_U32", "SOP2_INST_LITERAL", "has_lit_0"),
    ("S_ADD_U32", "SOP2_INST_LITERAL", "has_lit_1"),
    ("S_ADDC_U32", "ENC_SOP2", "default"),
    ("S_LSHL_B32", "ENC_SOP2", "default"),
    ("S_LSHL_B32", "SOP2_INST_LITERAL", "has_lit_1"),
    ("S_AND_B32", "ENC_SOP2", "default"),
    ("S_AND_B32", "SOP2_INST_LITERAL", "has_lit_0"),
    ("S_OR_B32", "ENC_SOP2", "default"),
    ("S_XOR_B32", "ENC_SOP2", "default"),
    ("S_MUL_I32", "ENC_SOP2", "default"),
    ("S_MUL_I32", "SOP2_INST_LITERAL", "has_lit_1"),
    # Vector ALU / compare / select (default + literal extension)
    ("V_MOV_B32", "ENC_VOP1", "default"),
    ("V_MOV_B32", "VOP1_INST_LITERAL", "has_lit"),
    ("V_ADD_U32", "ENC_VOP2", "default"),
    ("V_ADD_U32", "VOP2_INST_LITERAL", "has_lit"),
    ("V_ADD_F32", "ENC_VOP2", "default"),
    ("V_LSHLREV_B32", "ENC_VOP2", "default"),
    ("V_AND_B32", "ENC_VOP2", "default"),
    ("V_AND_B32", "VOP2_INST_LITERAL", "has_lit"),
    ("V_OR_B32", "ENC_VOP2", "default"),
    ("V_XOR_B32", "ENC_VOP2", "default"),
    ("V_XOR_B32", "VOP2_INST_LITERAL", "has_lit"),
    ("V_CMP_EQ_U32", "ENC_VOPC", "default"),
    ("V_CMP_NE_U32", "ENC_VOPC", "default"),
    ("V_CMP_NE_U32", "VOPC_INST_LITERAL", "has_lit"),
    ("V_CNDMASK_B32", "ENC_VOP2", "default"),
    ("V_MUL_LO_U32", "ENC_VOP3", "default"),
    # Lane exchange / subgroup
    ("V_READLANE_B32", "ENC_VOP3", "default"),
    ("DS_BPERMUTE_B32", "ENC_DS", "default"),
    # Global memory (32-bit aligned)
    ("GLOBAL_LOAD_DWORD", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_STORE_DWORD", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_LOAD_DWORDX4", "ENC_FLAT_GLBL", "implicit_default"),
    ("GLOBAL_STORE_DWORDX4", "ENC_FLAT_GLBL", "implicit_default"),
)

ADMITTED_FORMS_RDNA4: Tuple[Tuple[str, str, str], ...] = (
    # Control / wait (RDNA4 split counters)
    ("S_ENDPGM", "ENC_SOPP", "default"),
    ("S_NOP", "ENC_SOPP", "default"),
    ("S_WAIT_LOADCNT", "ENC_SOPP", "default"),
    ("S_WAIT_STORECNT", "ENC_SOPP", "default"),
    ("S_WAIT_KMCNT", "ENC_SOPP", "default"),
    ("S_WAIT_DSCNT", "ENC_SOPP", "default"),
    ("S_WAIT_ALU", "ENC_SOPP", "default"),
    # Scalar memory (kernarg loads)
    ("S_LOAD_B64", "ENC_SMEM", "default"),
    ("S_LOAD_B128", "ENC_SMEM", "default"),
    # Scalar ALU (default + literal extension)
    ("S_MOV_B32", "ENC_SOP1", "default"),
    ("S_MOV_B32", "SOP1_INST_LITERAL", "has_lit_0"),
    ("S_ADD_CO_U32", "ENC_SOP2", "default"),
    ("S_ADD_CO_U32", "SOP2_INST_LITERAL", "has_lit_0"),
    ("S_ADD_CO_U32", "SOP2_INST_LITERAL", "has_lit_1"),
    ("S_ADD_CO_CI_U32", "ENC_SOP2", "default"),
    ("S_LSHL_B32", "ENC_SOP2", "default"),
    ("S_LSHL_B32", "SOP2_INST_LITERAL", "has_lit_1"),
    ("S_AND_B32", "ENC_SOP2", "default"),
    ("S_AND_B32", "SOP2_INST_LITERAL", "has_lit_0"),
    ("S_OR_B32", "ENC_SOP2", "default"),
    ("S_XOR_B32", "ENC_SOP2", "default"),
    ("S_MUL_I32", "ENC_SOP2", "default"),
    ("S_MUL_I32", "SOP2_INST_LITERAL", "has_lit_1"),
    # Vector ALU / compare / select (default + literal extension)
    ("V_MOV_B32", "ENC_VOP1", "default"),
    ("V_MOV_B32", "VOP1_INST_LITERAL", "has_lit"),
    ("V_ADD_NC_U32", "ENC_VOP2", "default"),
    ("V_ADD_NC_U32", "VOP2_INST_LITERAL", "has_lit"),
    ("V_ADD_F32", "ENC_VOP2", "default"),
    ("V_LSHLREV_B32", "ENC_VOP2", "default"),
    ("V_AND_B32", "ENC_VOP2", "default"),
    ("V_AND_B32", "VOP2_INST_LITERAL", "has_lit"),
    ("V_OR_B32", "ENC_VOP2", "default"),
    ("V_XOR_B32", "ENC_VOP2", "default"),
    ("V_XOR_B32", "VOP2_INST_LITERAL", "has_lit"),
    ("V_CMP_EQ_U32", "ENC_VOPC", "default"),
    ("V_CMP_NE_U32", "ENC_VOPC", "default"),
    ("V_CMP_NE_U32", "VOPC_INST_LITERAL", "has_lit"),
    ("V_CNDMASK_B32", "ENC_VOP2", "default"),
    ("V_MUL_LO_U32", "ENC_VOP3", "default"),
    # Lane exchange / subgroup
    ("V_READLANE_B32", "ENC_VOP3", "default"),
    ("DS_BPERMUTE_B32", "ENC_VDS", "default"),
    # Global memory (32-bit aligned)
    ("GLOBAL_LOAD_B32", "ENC_VGLOBAL", "default"),
    ("GLOBAL_STORE_B32", "ENC_VGLOBAL", "default"),
)

ADMITTED_BY_KEY: Mapping[str, Tuple[Tuple[str, str, str], ...]] = {
    "cdna3": ADMITTED_FORMS_CDNA3,
    "cdna4": ADMITTED_FORMS_CDNA3 + (
        ("V_PERMLANE16_SWAP_B32", "ENC_VOP1", "default"),
        ("V_PERMLANE32_SWAP_B32", "ENC_VOP1", "default"),
        ("V_ADD_U32", "VOP2_VOP_DPP", "has_dpp"),
        ("V_PK_ADD_F32", "ENC_VOP3P", "default"),
        ("V_PK_MUL_F32", "ENC_VOP3P", "default"),
        ("V_PK_FMA_F32", "ENC_VOP3P", "default"),
        ("DS_READ_B64_TR_B16", "ENC_DS", "default"),
        ("GLOBAL_LOAD_LDS_DWORDX4", "ENC_FLAT_GLBL", "implicit_default"),
        ("V_MFMA_I32_16X16X64_I8", "VOP3P_MFMA", "default"),
        ("V_MFMA_F32_16X16X128_F8F6F4", "VOP3P_MFMA", "default"),
        ("V_MFMA_F32_16X16X32_F16", "VOP3P_MFMA", "default"),
        ("V_MFMA_F32_16X16X32_BF16", "VOP3P_MFMA", "default"),
    ),
    "rdna4": ADMITTED_FORMS_RDNA4,
}


def classify_unsupported(inst: InstructionDef, ie: InstructionEncodingDef) -> str:
    en = ie.encoding_name
    if "DPP" in en or "SDWA" in en:
        return "dpp_or_sdwa_modifier"
    if "INST_LITERAL" in en:
        return "literal_extension_outside_subset"
    if "VOPD" in en:
        return "vopd_dual_issue"
    if "MFMA" in inst.name or "WMMA" in inst.name or "SMFMAC" in inst.name or "SWMMAC" in inst.name or "VOP3P" in en:
        return "matrix_or_packed_deferred"
    if "EXPORT" in en or "MIMG" in en or "VIMAGE" in en or "VSAMPLE" in en or "IMAGE_" in inst.name:
        return "image_or_export_deferred"
    if inst.flags.is_branch or inst.flags.is_conditional_branch or inst.flags.is_indirect_branch:
        return "branch_control_flow_deferred"
    if "FLAT" in en or "SCRATCH" in en or "BUFFER" in en or "MUBUF" in en or "MTBUF" in en or "VGLOBAL" in en:
        return "memory_form_outside_subset"
    if "DS" in en:
        return "lds_or_ds_outside_subset"
    if "SMEM" in en:
        return "smem_outside_subset"
    if "FLOATING_POINT" in inst.functional_subgroups:
        return "floating_point_deferred"
    if "VOP3" in en:
        return "vop3_form_outside_subset"
    return "scalar_or_vector_outside_subset"


def encoding_base_bits_and_mask(enc: EncodingDef) -> Tuple[int, int]:
    """Extracts the invariant bit pattern and mask of an encoding's ENCODING (and SEG) fixed bits.

    Uses the intersection of all EncodingIdentifiers under EncodingIdentifierMask, excluding the OP
    field bits so each instruction form supplies its exact opcode separately.
    """
    if not enc.identifiers:
        raise ValueError(f"Encoding {enc.name} has zero EncodingIdentifiers")
    # Compute bits that take the same value across all EncodingIdentifiers within identifier_mask.
    all_ones = enc.identifier_mask
    all_zeros = enc.identifier_mask
    for ident in enc.identifiers:
        masked = ident & enc.identifier_mask
        all_ones &= masked
        all_zeros &= (~masked) & enc.identifier_mask
    invariant_mask = all_ones | all_zeros
    # Exclude OP field bits from the encoding-level fixed mask (each FormSpec supplies opcode).
    op_field = enc.fields.get("OP")
    if op_field is not None:
        for r in op_field.ranges:
            op_mask = ((1 << r.count) - 1) << r.offset
            invariant_mask &= ~op_mask
    fixed_bits = all_ones & invariant_mask
    return fixed_bits, invariant_mask


def render_mod_rs(specs: Mapping[str, IsaSpec]) -> str:
    cdna3 = specs["cdna3"]
    cdna4 = specs["cdna4"]
    rdna4 = specs["rdna4"]
    lines = [
        "// SPDX-License-Identifier: MIT OR Apache-2.0",
        f"// @generated by tools/amd-isa-gen/generate.py ({GENERATOR_VERSION}). DO NOT EDIT BY HAND.",
        "// Source data derived from AMD Machine-Readable ISA XML (MIT License, release 2026-02-20, schema 1.1.1).",
        "",
        "pub mod cdna3;",
        "pub mod cdna4;",
        "pub mod rdna4;",
        "",
        f"pub const GENERATOR_VERSION: &str = \"{GENERATOR_VERSION}\";",
        f"pub const SOURCE_RELEASE_DATE: &str = \"{cdna3.document.release_date}\";",
        f"pub const SOURCE_SCHEMA_VERSION: &str = \"{cdna3.document.schema_version}\";",
        "pub const CDNA3_XML_SHA256: &str =",
        f"    \"{cdna3.sha256}\";",
        "pub const CDNA4_XML_SHA256: &str =",
        f"    \"{cdna4.sha256}\";",
        "pub const RDNA4_XML_SHA256: &str =",
        f"    \"{rdna4.sha256}\";",
        "",
        "/// A contiguous bit slice inside an instruction encoding.",
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]",
        "pub struct BitSlice {",
        "    pub offset: u8,",
        "    pub width: u8,",
        "}",
        "",
        "/// Metadata for a single named microcode bitfield within an encoding.",
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]",
        "pub struct FieldSpec {",
        "    pub name: &'static str,",
        "    pub slice: BitSlice,",
        "    pub is_conditional: bool,",
        "}",
        "",
        "/// Encoding-level bit layout, fixed header pattern, and named fields.",
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]",
        "pub struct EncodingSpec {",
        "    pub name: &'static str,",
        "    pub bit_count: u8,",
        "    pub fixed_mask: u32,",
        "    pub fixed_bits: u32,",
        "    pub op_slice: BitSlice,",
        "    pub fields: &'static [FieldSpec],",
        "}",
        "",
        "/// A single admitted instruction encoding form.",
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]",
        "pub struct FormSpec {",
        "    pub mnemonic: &'static str,",
        "    pub encoding: &'static str,",
        "    pub condition: &'static str,",
        "    pub opcode: u16,",
        "    pub bit_count: u8,",
        "    /// Word-0 fixed mask (encoding fixed bits | opcode mask).",
        "    pub match_mask_w0: u32,",
        "    /// Word-0 expected bits (encoding fixed bits | shifted opcode).",
        "    pub match_bits_w0: u32,",
        "    pub is_terminator: bool,",
        "    pub has_literal: bool,",
        "}",
        "",
        "/// Complete coverage accounting over all XML instruction encoding records.",
        "#[derive(Clone, Copy, Debug, Eq, PartialEq)]",
        "pub struct CoverageSummary {",
        "    pub architecture: &'static str,",
        "    pub xml_sha256: &'static str,",
        "    pub xml_encodings: usize,",
        "    pub xml_instructions: usize,",
        "    pub xml_records: usize,",
        "    pub admitted_encodings: usize,",
        "    pub admitted_forms: usize,",
        "    pub unsupported_by_reason: &'static [(&'static str, usize)],",
        "}",
        "",
    ]
    return "\n".join(lines)


def render_target_rs(key: str, spec: IsaSpec, admitted_list: Sequence[Tuple[str, str, str]]) -> str:
    admitted_set: Set[Tuple[str, str, str]] = set(admitted_list)
    found_admitted: Set[Tuple[str, str, str]] = set()
    used_enc_names: Set[str] = set()
    forms: List[Tuple[str, str, str, int, int, int, int, bool, bool]] = []
    unsupported_counts: Counter[str] = Counter()

    for inst in spec.instructions:
        for ie in inst.encodings:
            triple = (inst.name, ie.encoding_name, ie.resolved_condition)
            if triple in admitted_set:
                if triple in found_admitted:
                    raise ValueError(f"{key}: duplicate admitted triple {triple}")
                found_admitted.add(triple)
                used_enc_names.add(ie.encoding_name)
                enc = spec.encodings[ie.encoding_name]
                fixed_bits, fixed_mask = encoding_base_bits_and_mask(enc)
                op_field = enc.fields.get("OP")
                if op_field is None or len(op_field.ranges) != 1 or ie.opcode is None:
                    raise ValueError(f"{key}: admitted form {triple} lacks single-range OP or opcode")
                op_r = op_field.ranges[0]
                if op_r.offset + op_r.count > 32:
                    raise ValueError(f"{key}: admitted form {triple} OP outside word 0")
                op_mask = ((1 << op_r.count) - 1) << op_r.offset
                match_mask_w0 = (fixed_mask & 0xFFFF_FFFF) | op_mask
                match_bits_w0 = (fixed_bits & 0xFFFF_FFFF) | (ie.opcode << op_r.offset)
                if ie.encoding_name == "VOP2_VOP_DPP":
                    # The XML separates this operand selector into the has_dpp
                    # condition. Distinguish it from ordinary VOP2 before decode.
                    match_mask_w0 |= 0x1FF
                    match_bits_w0 |= 0xFA
                has_lit = "LITERAL" in enc.fields
                forms.append(
                    (
                        inst.name,
                        ie.encoding_name,
                        ie.resolved_condition,
                        ie.opcode,
                        enc.bit_count,
                        match_mask_w0,
                        match_bits_w0,
                        inst.flags.is_program_terminator,
                        has_lit,
                    )
                )
            else:
                unsupported_counts[classify_unsupported(inst, ie)] += 1

    missing = sorted(admitted_set - found_admitted)
    if missing:
        raise ValueError(f"{key}: admitted forms not found in XML: {missing}")

    # Verify 100% source form accounting.
    accounted = len(forms) + sum(unsupported_counts.values())
    if accounted != spec.instruction_encoding_count:
        raise ValueError(
            f"{key}: accounting mismatch {accounted} != {spec.instruction_encoding_count}"
        )

    forms.sort(key=lambda row: (row[0], row[1], row[2]))
    sorted_enc_names = sorted(used_enc_names)

    lines: List[str] = [
        "// SPDX-License-Identifier: MIT OR Apache-2.0",
        f"// @generated by tools/amd-isa-gen/generate.py ({GENERATOR_VERSION}). DO NOT EDIT BY HAND.",
        f"// Source: {spec.source_relpath} (sha256: {spec.sha256})",
        f"// Architecture: {spec.arch_name} (release {spec.document.release_date}, schema {spec.document.schema_version})",
        "",
        "use super::{BitSlice, CoverageSummary, EncodingSpec, FieldSpec, FormSpec};",
        "",
    ]

    # Emit sorted FieldSpec slices per admitted encoding.
    for en in sorted_enc_names:
        enc = spec.encodings[en]
        const_fields = f"FIELDS_{en}"
        lines.append(f"const {const_fields}: &[FieldSpec] = &[")
        sorted_fields = sorted(enc.fields.values(), key=lambda bf: (bf.ranges[0].offset, bf.name))
        # OP_SEL_HI on VOP3P spans both instruction words. Give each
        # physical slice a unique name so field lookup stays unambiguous.
        for bf, r in ((bf, r) for bf in sorted_fields for r in bf.ranges):
            if len(bf.ranges) != 1 and (en, bf.name) != ("ENC_VOP3P", "OP_SEL_HI"):
                raise ValueError(f"{key}: admitted encoding {en} field {bf.name} has multi-range layout")
            name = bf.name if len(bf.ranges) == 1 else f"{bf.name}_W{r.offset // 32}"
            cond_lit = "true" if bf.is_conditional else "false"
            lines.extend(
                [
                    "    FieldSpec {",
                    f"        name: \"{name}\",",
                    "        slice: BitSlice {",
                    f"            offset: {r.offset},",
                    f"            width: {r.count},",
                    "        },",
                    f"        is_conditional: {cond_lit},",
                    "    },",
                ]
            )
        lines.append("];")
        lines.append("")

    # Emit sorted EncodingSpec table.
    lines.append("pub const ENCODINGS: &[EncodingSpec] = &[")
    for en in sorted_enc_names:
        enc = spec.encodings[en]
        fixed_bits, fixed_mask = encoding_base_bits_and_mask(enc)
        op_r = enc.fields["OP"].ranges[0]
        lines.extend(
            [
                "    EncodingSpec {",
                f"        name: \"{en}\",",
                f"        bit_count: {enc.bit_count},",
                f"        fixed_mask: 0x{fixed_mask & 0xFFFF_FFFF:08x},",
                f"        fixed_bits: 0x{fixed_bits & 0xFFFF_FFFF:08x},",
                "        op_slice: BitSlice {",
                f"            offset: {op_r.offset},",
                f"            width: {op_r.count},",
                "        },",
                f"        fields: FIELDS_{en},",
                "    },",
            ]
        )
    lines.append("];")
    lines.append("")

    # Emit sorted FormSpec table.
    lines.append("pub const ADMITTED_FORMS: &[FormSpec] = &[")
    for (mnemonic, en, cond, opcode, bit_count, mm, mb, is_term, has_lit) in forms:
        term_lit = "true" if is_term else "false"
        lit_lit = "true" if has_lit else "false"
        lines.extend(
            [
                "    FormSpec {",
                f"        mnemonic: \"{mnemonic}\",",
                f"        encoding: \"{en}\",",
                f"        condition: \"{cond}\",",
                f"        opcode: {opcode},",
                f"        bit_count: {bit_count},",
                f"        match_mask_w0: 0x{mm:08x},",
                f"        match_bits_w0: 0x{mb:08x},",
                f"        is_terminator: {term_lit},",
                f"        has_literal: {lit_lit},",
                "    },",
            ]
        )
    lines.append("];")
    lines.append("")

    # Emit deterministic unsupported reason counts.
    lines.append("const UNSUPPORTED_BY_REASON: &[(&str, usize)] = &[")
    for reason, cnt in sorted(unsupported_counts.items()):
        lines.append(f"    (\"{reason}\", {cnt}),")
    lines.append("];")
    lines.append("")

    lines.extend(
        [
            "pub const COVERAGE: CoverageSummary = CoverageSummary {",
            f"    architecture: \"{spec.arch_name}\",",
            f"    xml_sha256: \"{spec.sha256}\",",
            f"    xml_encodings: {len(spec.encodings)},",
            f"    xml_instructions: {len(spec.instructions)},",
            f"    xml_records: {spec.instruction_encoding_count},",
            f"    admitted_encodings: {len(sorted_enc_names)},",
            f"    admitted_forms: {len(forms)},",
            "    unsupported_by_reason: UNSUPPORTED_BY_REASON,",
            "};",
            "",
        ]
    )
    return "\n".join(lines)


def generate_all(refs_dir: Path) -> Dict[str, str]:
    specs = {
        "cdna3": load_pinned_spec(refs_dir, "isa/amdgpu_isa_cdna3.xml"),
        "cdna4": load_pinned_spec(refs_dir, "isa/amdgpu_isa_cdna4.xml"),
        "rdna4": load_pinned_spec(refs_dir, "isa/amdgpu_isa_rdna4.xml"),
    }
    out: Dict[str, str] = {}
    out["mod.rs"] = render_mod_rs(specs)
    for key in ("cdna3", "cdna4", "rdna4"):
        out[f"{key}.rs"] = render_target_rs(key, specs[key], ADMITTED_BY_KEY[key])
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic Rust ISA tables for crates/amd-isa.")
    parser.add_argument("--refs-dir", type=Path, default=Path("refs/amd"))
    parser.add_argument("--out-dir", type=Path, default=Path("crates/amd-isa/src/generated"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing generated files match fresh regeneration byte-for-byte",
    )
    args = parser.parse_args(argv)

    rendered = generate_all(args.refs_dir)
    if args.check:
        mismatches: List[str] = []
        for rel, content in sorted(rendered.items()):
            path = args.out_dir / rel
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                mismatches.append(str(path))
        if mismatches:
            print(f"ERROR: generated tables out of date: {', '.join(mismatches)}", file=sys.stderr)
            return 1
        print(f"OK: verified {len(rendered)} generated files byte-identical")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for rel, content in sorted(rendered.items()):
        (args.out_dir / rel).write_text(content, encoding="utf-8")
    print(f"Generated {len(rendered)} files into {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
