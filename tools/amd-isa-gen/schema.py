#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Strict offline importer and validator for pinned AMD machine-readable ISA XML (schema 1.1.1).

Development-only tool using Python's standard library. Never invoked by Cargo builds.
Verifies SHA-256 digests and record counts against refs/amd/manifest.json before parsing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

SUPPORTED_SCHEMA_VERSION = "1.1.1"
SUPPORTED_LICENSE = "MIT"

# Explicit, pinned allowlist of upstream condition-naming quirks in AMD XML 2026-02-20 schema 1.1.1.
# Any other missing condition reference fails schema validation immediately.
KNOWN_UPSTREAM_CONDITION_ALIASES: Mapping[Tuple[str, str, str], str] = {
    ("AMD CDNA 3", "ENC_FLAT_GLBL", "default"): "implicit_default",
    ("AMD CDNA 3", "ENC_FLAT_SCRATCH", "default"): "implicit_default",
    ("AMD CDNA 4", "ENC_FLAT_GLBL", "default"): "implicit_default",
    ("AMD CDNA 4", "ENC_FLAT_SCRATCH", "default"): "implicit_default",
    ("AMD RDNA 4", "ENC_SOP1", "Nothas_lit_0_Nothas_lit_1"): "default",
}

# In RDNA4 XML 2026-02-20, VOPDXY identifiers also populate OPY bits [21:17] (0x3e0000)
# outside EncodingIdentifierMask (0xffc00000 = ENCODING|OPX).
KNOWN_UPSTREAM_IDENTIFIER_EXTRA_BITS: Mapping[Tuple[str, str], int] = {
    ("AMD RDNA 4", "VOPDXY"): 0x003E_0000,
    ("AMD RDNA 4", "VOPDXY_INST_LITERAL"): 0x003E_0000,
}


class SchemaError(ValueError):
    """Raised when manifest verification, XML structure, or cross-reference validation fails."""


@dataclass(frozen=True)
class BitRange:
    order: int
    offset: int
    count: int


@dataclass(frozen=True)
class BitField:
    name: str
    is_conditional: bool
    ranges: Tuple[BitRange, ...]

    @property
    def total_bits(self) -> int:
        return sum(r.count for r in self.ranges)


@dataclass(frozen=True)
class EncodingDef:
    name: str
    order: int
    bit_count: int
    identifier_mask: int
    identifiers: Tuple[int, ...]
    conditions: Tuple[str, ...]
    fields: Mapping[str, BitField]


@dataclass(frozen=True)
class OperandDef:
    order: int
    field_name: Optional[str]
    data_format: Optional[str]
    operand_type: Optional[str]
    size_bits: int
    is_input: bool
    is_output: bool
    is_implicit: bool
    microcode_required: bool


@dataclass(frozen=True)
class InstructionEncodingDef:
    encoding_name: str
    condition: str
    resolved_condition: str
    opcode: Optional[int]
    operands: Tuple[OperandDef, ...]


@dataclass(frozen=True)
class InstructionFlags:
    is_branch: bool
    is_conditional_branch: bool
    is_indirect_branch: bool
    is_program_terminator: bool
    is_immediately_executed: bool


@dataclass(frozen=True)
class InstructionDef:
    name: str
    flags: InstructionFlags
    functional_group: str
    functional_subgroups: Tuple[str, ...]
    encodings: Tuple[InstructionEncodingDef, ...]


@dataclass(frozen=True)
class OperandTypeDef:
    name: str
    is_partitioned: bool
    subtypes: Tuple[str, ...]
    predefined: Tuple[Tuple[str, int], ...]


@dataclass(frozen=True)
class DocumentMeta:
    copyright: str
    license: str
    release_date: str
    schema_version: str


@dataclass(frozen=True)
class IsaSpec:
    arch_name: str
    arch_id: int
    source_relpath: str
    sha256: str
    document: DocumentMeta
    encodings: Mapping[str, EncodingDef]
    instructions: Tuple[InstructionDef, ...]
    data_formats: Tuple[str, ...]
    operand_types: Mapping[str, OperandTypeDef]
    functional_groups: Tuple[str, ...]
    functional_subgroups: Tuple[str, ...]
    instruction_encoding_count: int
    upstream_condition_aliases_used: Mapping[str, int] = field(default_factory=dict)

    def summary(self) -> Dict[str, object]:
        return {
            "architecture": self.arch_name,
            "architecture_id": self.arch_id,
            "source": self.source_relpath,
            "sha256": self.sha256,
            "release_date": self.document.release_date,
            "schema_version": self.document.schema_version,
            "license": self.document.license,
            "encodings": len(self.encodings),
            "instructions": len(self.instructions),
            "instruction_encoding_records": self.instruction_encoding_count,
            "data_formats": len(self.data_formats),
            "operand_types": len(self.operand_types),
            "functional_groups": len(self.functional_groups),
            "functional_subgroups": len(self.functional_subgroups),
            "upstream_condition_aliases": dict(sorted(self.upstream_condition_aliases_used.items())),
        }


def _req_text(elem: ET.Element, tag: str, ctx: str) -> str:
    child = elem.find(tag)
    if child is None or child.text is None or not child.text.strip():
        raise SchemaError(f"{ctx}: missing required element <{tag}>")
    return child.text.strip()


def _parse_bool_text(text: str, ctx: str) -> bool:
    up = text.upper()
    if up == "TRUE":
        return True
    if up == "FALSE":
        return False
    raise SchemaError(f"{ctx}: invalid boolean literal `{text}`")


def _parse_bool_attr(elem: ET.Element, attr: str, ctx: str) -> bool:
    raw = elem.attrib.get(attr)
    if raw is None:
        raise SchemaError(f"{ctx}: missing required attribute `{attr}`")
    low = raw.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    raise SchemaError(f"{ctx}: invalid boolean attribute `{attr}={raw}`")


def _parse_radix_int(elem: ET.Element, ctx: str) -> int:
    if elem.text is None or not elem.text.strip():
        raise SchemaError(f"{ctx}: empty numeric element <{elem.tag}>")
    radix_raw = elem.attrib.get("Radix", "10")
    try:
        radix = int(radix_raw, 10)
    except ValueError as exc:
        raise SchemaError(f"{ctx}: invalid Radix `{radix_raw}`") from exc
    if radix not in (2, 10, 16):
        raise SchemaError(f"{ctx}: unsupported Radix {radix}")
    txt = elem.text.strip()
    try:
        return int(txt, radix)
    except ValueError as exc:
        raise SchemaError(f"{ctx}: invalid base-{radix} value `{txt}`") from exc


def load_manifest(refs_dir: Path) -> Dict[str, Dict[str, object]]:
    manifest_path = refs_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SchemaError(f"missing manifest at {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = data.get("files")
    if not isinstance(files, dict):
        raise SchemaError("manifest.json missing `files` mapping")
    return files


def verify_manifest_entry(refs_dir: Path, relpath: str, files: Mapping[str, Mapping[str, object]]) -> Tuple[bytes, str]:
    entry = files.get(relpath)
    if entry is None:
        raise SchemaError(f"manifest.json has no entry for `{relpath}`")
    full = refs_dir / relpath
    if full.is_file():
        raw = full.read_bytes()
    elif entry.get("archive") == "isa/machine-readable-isa.zip" and relpath.endswith(".xml"):
        # Clean checkouts only contain the archive. Check both pins without extracting files.
        archive = "isa/machine-readable-isa.zip"
        verify_manifest_entry(refs_dir, archive, files)
        with zipfile.ZipFile(refs_dir / archive) as source:
            raw = source.read(str(entry["member"]))
    else:
        raise SchemaError(f"missing pinned file `{full}`")
    expected_bytes = entry.get("bytes")
    if expected_bytes != len(raw):
        raise SchemaError(f"{relpath}: byte size mismatch (expected {expected_bytes}, got {len(raw)})")
    digest = hashlib.sha256(raw).hexdigest()
    expected_sha = entry.get("sha256")
    if digest != expected_sha:
        raise SchemaError(f"{relpath}: SHA-256 mismatch (expected {expected_sha}, got {digest})")
    return raw, digest


def parse_isa_xml_bytes(raw: bytes, source_relpath: str, sha256: str) -> IsaSpec:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise SchemaError(f"{source_relpath}: XML parse error: {exc}") from exc

    if root.tag != "Spec":
        raise SchemaError(f"{source_relpath}: expected root <Spec>, got <{root.tag}>")

    doc_el = root.find("Document")
    if doc_el is None:
        raise SchemaError(f"{source_relpath}: missing <Document>")
    doc = DocumentMeta(
        copyright=_req_text(doc_el, "Copyright", "Document"),
        license=_req_text(doc_el, "License", "Document"),
        release_date=_req_text(doc_el, "ReleaseDate", "Document"),
        schema_version=_req_text(doc_el, "SchemaVersion", "Document"),
    )
    if doc.schema_version != SUPPORTED_SCHEMA_VERSION:
        raise SchemaError(
            f"{source_relpath}: unsupported SchemaVersion `{doc.schema_version}` "
            f"(expected `{SUPPORTED_SCHEMA_VERSION}`)"
        )
    if doc.license != SUPPORTED_LICENSE:
        raise SchemaError(f"{source_relpath}: unexpected License `{doc.license}` (expected `{SUPPORTED_LICENSE}`)")

    isa_el = root.find("ISA")
    if isa_el is None:
        raise SchemaError(f"{source_relpath}: missing <ISA>")

    arch_el = isa_el.find("Architecture")
    if arch_el is None:
        raise SchemaError(f"{source_relpath}: missing <Architecture>")
    arch_name = _req_text(arch_el, "ArchitectureName", "Architecture")
    arch_id = int(_req_text(arch_el, "ArchitectureId", "Architecture"), 10)

    # 1. DataFormats
    df_el = isa_el.find("DataFormats")
    if df_el is None:
        raise SchemaError(f"{source_relpath}: missing <DataFormats>")
    data_formats: List[str] = []
    data_format_set: Set[str] = set()
    for df in df_el.findall("DataFormat"):
        name = _req_text(df, "DataFormatName", "DataFormat")
        if name in data_format_set:
            raise SchemaError(f"{source_relpath}: duplicate DataFormat `{name}`")
        data_format_set.add(name)
        data_formats.append(name)

    # 2. FunctionalGroups and FunctionalSubgroups
    fg_el = isa_el.find("FunctionalGroups")
    fsg_el = isa_el.find("FunctionalSubgroups")
    if fg_el is None or fsg_el is None:
        raise SchemaError(f"{source_relpath}: missing <FunctionalGroups> or <FunctionalSubgroups>")
    functional_groups = tuple(_req_text(g, "Name", "FunctionalGroup") for g in fg_el.findall("FunctionalGroup"))
    functional_subgroups = tuple(
        _req_text(s, "Name", "FunctionalSubgroup") for s in fsg_el.findall("FunctionalSubgroup")
    )
    fg_set = set(functional_groups)
    fsg_set = set(functional_subgroups)

    # 3. OperandTypes
    ot_el = isa_el.find("OperandTypes")
    if ot_el is None:
        raise SchemaError(f"{source_relpath}: missing <OperandTypes>")
    operand_types: Dict[str, OperandTypeDef] = {}
    for ot in ot_el.findall("OperandType"):
        name = _req_text(ot, "OperandTypeName", "OperandType")
        if name in operand_types:
            raise SchemaError(f"{source_relpath}: duplicate OperandType `{name}`")
        is_part = _parse_bool_attr(ot, "IsPartitioned", f"OperandType({name})")
        subtypes = tuple(s.text.strip() for s in ot.findall("Subtypes/Subtype") if s.text and s.text.strip())
        predefs: List[Tuple[str, int]] = []
        for pv in ot.findall("OperandPredefinedValues/PredefinedValue"):
            pname = _req_text(pv, "Name", f"OperandType({name})/PredefinedValue")
            pval = int(_req_text(pv, "Value", f"OperandType({name})/PredefinedValue({pname})"), 10)
            predefs.append((pname, pval))
        operand_types[name] = OperandTypeDef(
            name=name,
            is_partitioned=is_part,
            subtypes=subtypes,
            predefined=tuple(predefs),
        )
    # Verify every declared Subtype exists in OperandTypes.
    for ot in operand_types.values():
        for st in ot.subtypes:
            if st not in operand_types:
                raise SchemaError(f"{source_relpath}: OperandType `{ot.name}` references unknown Subtype `{st}`")

    # 4. Encodings
    encs_el = isa_el.find("Encodings")
    if encs_el is None:
        raise SchemaError(f"{source_relpath}: missing <Encodings>")
    encodings: Dict[str, EncodingDef] = {}
    for enc in encs_el.findall("Encoding"):
        enc_name = _req_text(enc, "EncodingName", "Encoding")
        if enc_name in encodings:
            raise SchemaError(f"{source_relpath}: duplicate Encoding `{enc_name}`")
        order_raw = enc.attrib.get("Order")
        if order_raw is None:
            raise SchemaError(f"{source_relpath}: Encoding `{enc_name}` missing Order attribute")
        order = int(order_raw, 10)
        bit_count = int(_req_text(enc, "BitCount", f"Encoding({enc_name})"), 10)
        if bit_count <= 0 or bit_count % 32 != 0:
            raise SchemaError(f"{source_relpath}: Encoding `{enc_name}` invalid BitCount {bit_count}")

        mask_el = enc.find("EncodingIdentifierMask")
        if mask_el is None or mask_el.text is None:
            raise SchemaError(f"{source_relpath}: Encoding `{enc_name}` missing EncodingIdentifierMask")
        mask_txt = mask_el.text.strip()
        if mask_el.attrib.get("Radix") == "2" and len(mask_txt) != bit_count:
            raise SchemaError(
                f"{source_relpath}: Encoding `{enc_name}` mask bit length {len(mask_txt)} != BitCount {bit_count}"
            )
        id_mask = _parse_radix_int(mask_el, f"Encoding({enc_name})/EncodingIdentifierMask")

        id_vals: List[int] = []
        allowed_extra = KNOWN_UPSTREAM_IDENTIFIER_EXTRA_BITS.get((arch_name, enc_name), 0)
        for id_el in enc.findall("EncodingIdentifiers/EncodingIdentifier"):
            val = _parse_radix_int(id_el, f"Encoding({enc_name})/EncodingIdentifier")
            if (val & ~(id_mask | allowed_extra)) != 0:
                raise SchemaError(
                    f"{source_relpath}: Encoding `{enc_name}` identifier {val:#x} sets bits outside mask {id_mask:#x}"
                )
            id_vals.append(val)

        conds = tuple(
            _req_text(c, "ConditionName", f"Encoding({enc_name})/EncodingCondition")
            for c in enc.findall("EncodingConditions/EncodingCondition")
        )

        fields_map: Dict[str, BitField] = {}
        uncond_bits_owner: Dict[int, str] = {}
        for f_el in enc.findall("MicrocodeFormat/BitMap/Field"):
            fname = _req_text(f_el, "FieldName", f"Encoding({enc_name})/Field")
            if fname in fields_map:
                raise SchemaError(f"{source_relpath}: Encoding `{enc_name}` duplicate Field `{fname}`")
            is_cond = _parse_bool_attr(f_el, "IsConditional", f"Encoding({enc_name})/Field({fname})")
            layout_el = f_el.find("BitLayout")
            if layout_el is None:
                raise SchemaError(f"{source_relpath}: Encoding `{enc_name}` Field `{fname}` missing BitLayout")
            ranges: List[BitRange] = []
            for r_el in layout_el.findall("Range"):
                r_order = int(r_el.attrib.get("Order", "0"), 10)
                r_off = int(_req_text(r_el, "BitOffset", f"Encoding({enc_name})/Field({fname})/Range"), 10)
                r_cnt = int(_req_text(r_el, "BitCount", f"Encoding({enc_name})/Field({fname})/Range"), 10)
                if r_cnt <= 0 or r_off < 0 or r_off + r_cnt > bit_count:
                    raise SchemaError(
                        f"{source_relpath}: Encoding `{enc_name}` Field `{fname}` range "
                        f"[{r_off}, {r_off + r_cnt}) outside BitCount {bit_count}"
                    )
                if not is_cond:
                    for bit in range(r_off, r_off + r_cnt):
                        prev = uncond_bits_owner.get(bit)
                        if prev is not None:
                            raise SchemaError(
                                f"{source_relpath}: Encoding `{enc_name}` unconditional bit {bit} "
                                f"overlaps between `{prev}` and `{fname}`"
                            )
                        uncond_bits_owner[bit] = fname
                ranges.append(BitRange(order=r_order, offset=r_off, count=r_cnt))
            if not ranges:
                raise SchemaError(f"{source_relpath}: Encoding `{enc_name}` Field `{fname}` has zero bit ranges")
            ranges.sort(key=lambda r: r.order)
            fields_map[fname] = BitField(name=fname, is_conditional=is_cond, ranges=tuple(ranges))

        encodings[enc_name] = EncodingDef(
            name=enc_name,
            order=order,
            bit_count=bit_count,
            identifier_mask=id_mask,
            identifiers=tuple(id_vals),
            conditions=conds,
            fields=fields_map,
        )

    # 5. Instructions + strict cross-reference validation
    insts_el = isa_el.find("Instructions")
    if insts_el is None:
        raise SchemaError(f"{source_relpath}: missing <Instructions>")
    instructions: List[InstructionDef] = []
    seen_inst_names: Set[str] = set()
    ie_total = 0
    aliases_used: Dict[str, int] = {}

    for inst_el in insts_el.findall("Instruction"):
        iname = _req_text(inst_el, "InstructionName", "Instruction")
        if iname in seen_inst_names:
            raise SchemaError(f"{source_relpath}: duplicate Instruction `{iname}`")
        seen_inst_names.add(iname)

        fl_el = inst_el.find("InstructionFlags")
        if fl_el is None:
            raise SchemaError(f"{source_relpath}: Instruction `{iname}` missing InstructionFlags")
        flags = InstructionFlags(
            is_branch=_parse_bool_text(_req_text(fl_el, "IsBranch", iname), f"{iname}/IsBranch"),
            is_conditional_branch=_parse_bool_text(
                _req_text(fl_el, "IsConditionalBranch", iname), f"{iname}/IsConditionalBranch"
            ),
            is_indirect_branch=_parse_bool_text(
                _req_text(fl_el, "IsIndirectBranch", iname), f"{iname}/IsIndirectBranch"
            ),
            is_program_terminator=_parse_bool_text(
                _req_text(fl_el, "IsProgramTerminator", iname), f"{iname}/IsProgramTerminator"
            ),
            is_immediately_executed=_parse_bool_text(
                _req_text(fl_el, "IsImmediatelyExecuted", iname), f"{iname}/IsImmediatelyExecuted"
            ),
        )

        fg_name = _req_text(inst_el, "FunctionalGroup/Name", f"Instruction({iname})")
        if fg_name not in fg_set:
            raise SchemaError(f"{source_relpath}: Instruction `{iname}` unknown FunctionalGroup `{fg_name}`")
        subgroups: List[str] = []
        for sg_el in inst_el.findall("FunctionalGroup/FunctionalSubgroups/Subgroup"):
            sg_name = (sg_el.text or "").strip()
            if sg_name and sg_name != "NOT_ASSIGNED" and sg_name not in fsg_set:
                raise SchemaError(f"{source_relpath}: Instruction `{iname}` unknown FunctionalSubgroup `{sg_name}`")
            if sg_name:
                subgroups.append(sg_name)

        inst_encs: List[InstructionEncodingDef] = []
        for ie_el in inst_el.findall("InstructionEncodings/InstructionEncoding"):
            ie_total += 1
            en = _req_text(ie_el, "EncodingName", f"Instruction({iname})/InstructionEncoding")
            enc_def = encodings.get(en)
            if enc_def is None:
                raise SchemaError(f"{source_relpath}: Instruction `{iname}` references unknown Encoding `{en}`")

            cond = _req_text(ie_el, "EncodingCondition", f"Instruction({iname})/{en}")
            if cond in enc_def.conditions:
                resolved_cond = cond
            else:
                alias_key = (arch_name, en, cond)
                resolved = KNOWN_UPSTREAM_CONDITION_ALIASES.get(alias_key)
                if resolved is None:
                    raise SchemaError(
                        f"{source_relpath}: Instruction `{iname}` references unknown EncodingCondition "
                        f"`{cond}` for `{en}` (declared: {enc_def.conditions})"
                    )
                resolved_cond = resolved
                label = f"{en}:{cond}->{resolved}"
                aliases_used[label] = aliases_used.get(label, 0) + 1

            op_el = ie_el.find("Opcode")
            opcode: Optional[int] = None
            if op_el is not None and op_el.text and op_el.text.strip():
                opcode = _parse_radix_int(op_el, f"Instruction({iname})/{en}/Opcode")
                op_field = enc_def.fields.get("OP")
                if op_field is not None and opcode >= (1 << op_field.total_bits):
                    raise SchemaError(
                        f"{source_relpath}: Instruction `{iname}`/{en} opcode {opcode} exceeds "
                        f"OP field width ({op_field.total_bits} bits)"
                    )

            ops: List[OperandDef] = []
            for o_el in ie_el.findall("Operands/Operand"):
                o_order = int(o_el.attrib.get("Order", "0"), 10)
                is_in = _parse_bool_attr(o_el, "Input", f"{iname}/{en}/Operand")
                is_out = _parse_bool_attr(o_el, "Output", f"{iname}/{en}/Operand")
                is_imp = _parse_bool_attr(o_el, "IsImplicit", f"{iname}/{en}/Operand")
                mc_req = _parse_bool_attr(o_el, "IsBinaryMicrocodeRequired", f"{iname}/{en}/Operand")

                fn_el = o_el.find("FieldName")
                field_name = fn_el.text.strip() if (fn_el is not None and fn_el.text and fn_el.text.strip()) else None
                if field_name is not None and field_name not in enc_def.fields:
                    raise SchemaError(
                        f"{source_relpath}: Instruction `{iname}`/{en} references unknown Field `{field_name}`"
                    )
                if mc_req and not is_imp and field_name is None:
                    raise SchemaError(
                        f"{source_relpath}: Instruction `{iname}`/{en} explicit microcode-required operand lacks FieldName"
                    )

                df_el_op = o_el.find("DataFormatName")
                df_name = (
                    df_el_op.text.strip()
                    if (df_el_op is not None and df_el_op.text and df_el_op.text.strip())
                    else None
                )
                if df_name is not None and df_name not in data_format_set:
                    raise SchemaError(
                        f"{source_relpath}: Instruction `{iname}`/{en} references unknown DataFormat `{df_name}`"
                    )

                ot_el_op = o_el.find("OperandType")
                ot_name = (
                    ot_el_op.text.strip()
                    if (ot_el_op is not None and ot_el_op.text and ot_el_op.text.strip())
                    else None
                )
                if ot_name is not None and ot_name not in operand_types:
                    raise SchemaError(
                        f"{source_relpath}: Instruction `{iname}`/{en} references unknown OperandType `{ot_name}`"
                    )

                sz_el = o_el.find("OperandSize")
                size_bits = int(sz_el.text.strip(), 10) if (sz_el is not None and sz_el.text) else 0
                ops.append(
                    OperandDef(
                        order=o_order,
                        field_name=field_name,
                        data_format=df_name,
                        operand_type=ot_name,
                        size_bits=size_bits,
                        is_input=is_in,
                        is_output=is_out,
                        is_implicit=is_imp,
                        microcode_required=mc_req,
                    )
                )
            ops.sort(key=lambda o: o.order)
            inst_encs.append(
                InstructionEncodingDef(
                    encoding_name=en,
                    condition=cond,
                    resolved_condition=resolved_cond,
                    opcode=opcode,
                    operands=tuple(ops),
                )
            )
        if not inst_encs:
            raise SchemaError(f"{source_relpath}: Instruction `{iname}` has zero InstructionEncodings")
        instructions.append(
            InstructionDef(
                name=iname,
                flags=flags,
                functional_group=fg_name,
                functional_subgroups=tuple(subgroups),
                encodings=tuple(inst_encs),
            )
        )

    return IsaSpec(
        arch_name=arch_name,
        arch_id=arch_id,
        source_relpath=source_relpath,
        sha256=sha256,
        document=doc,
        encodings=encodings,
        instructions=tuple(instructions),
        data_formats=tuple(data_formats),
        operand_types=operand_types,
        functional_groups=functional_groups,
        functional_subgroups=functional_subgroups,
        instruction_encoding_count=ie_total,
        upstream_condition_aliases_used=aliases_used,
    )


def load_pinned_spec(refs_dir: Path, relpath: str) -> IsaSpec:
    files = load_manifest(refs_dir)
    # Also verify AMD ISA MIT license notice is intact.
    verify_manifest_entry(refs_dir, "LICENSES/AMD-ISA.txt", files)
    raw, digest = verify_manifest_entry(refs_dir, relpath, files)
    spec = parse_isa_xml_bytes(raw, relpath, digest)

    entry = files[relpath]
    if "instructions" in entry and entry["instructions"] != len(spec.instructions):
        raise SchemaError(
            f"{relpath}: instruction count mismatch (manifest={entry['instructions']}, parsed={len(spec.instructions)})"
        )
    if "encodings" in entry and entry["encodings"] != len(spec.encodings):
        raise SchemaError(
            f"{relpath}: encoding count mismatch (manifest={entry['encodings']}, parsed={len(spec.encodings)})"
        )
    if "schema" in entry and entry["schema"] != spec.document.schema_version:
        raise SchemaError(
            f"{relpath}: schema version mismatch (manifest={entry['schema']}, parsed={spec.document.schema_version})"
        )
    if "release" in entry and entry["release"] != spec.document.release_date:
        raise SchemaError(
            f"{relpath}: release date mismatch (manifest={entry['release']}, parsed={spec.document.release_date})"
        )
    return spec


PINNED_TARGETS: Tuple[Tuple[str, str], ...] = (
    ("cdna3", "isa/amdgpu_isa_cdna3.xml"),
    ("cdna4", "isa/amdgpu_isa_cdna4.xml"),
    ("rdna4", "isa/amdgpu_isa_rdna4.xml"),
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify and import pinned AMD ISA XML specifications.")
    parser.add_argument(
        "--refs-dir",
        type=Path,
        default=Path("refs/amd"),
        help="Path to refs/amd directory containing manifest.json",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = parser.parse_args(argv)

    results: Dict[str, object] = {}
    for key, relpath in PINNED_TARGETS:
        spec = load_pinned_spec(args.refs_dir, relpath)
        results[key] = spec.summary()

    if args.json:
        print(json.dumps({"ok": True, "targets": results}, indent=2, sort_keys=True))
    else:
        for key, summary in results.items():
            assert isinstance(summary, dict)
            print(
                f"{key}: {summary['architecture']} (release={summary['release_date']}, "
                f"schema={summary['schema_version']}, encodings={summary['encodings']}, "
                f"instructions={summary['instructions']}, records={summary['instruction_encoding_records']}, "
                f"sha256={summary['sha256'][:16]}...)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
