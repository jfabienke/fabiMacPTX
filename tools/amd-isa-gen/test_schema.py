#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Positive and negative schema validation tests for AMD01 (tools/amd-isa-gen/schema.py)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from schema import SchemaError, load_pinned_spec, parse_isa_xml_bytes

REPO_ROOT = Path(__file__).resolve().parents[2]
REFS_AMD = REPO_ROOT / "refs" / "amd"


MINIMAL_VALID_XML = b"""\
<Spec>
  <Document>
    <Copyright>Copyright (c) 2026 Advanced Micro Devices, Inc.</Copyright>
    <Sensitivity>AMD Public Use.</Sensitivity>
    <License>MIT</License>
    <ReleaseDate>2026-02-20</ReleaseDate>
    <SchemaVersion>1.1.1</SchemaVersion>
  </Document>
  <ISA>
    <Architecture>
      <ArchitectureName>TEST_ARCH</ArchitectureName>
      <ArchitectureId>99</ArchitectureId>
    </Architecture>
    <Encodings>
      <Encoding Order="0">
        <EncodingName>ENC_SOPP</EncodingName>
        <BitCount>32</BitCount>
        <EncodingIdentifierMask Radix="2">11111111100000000000000000000000</EncodingIdentifierMask>
        <EncodingIdentifiers>
          <EncodingIdentifier Radix="2">10111111100000000000000000000000</EncodingIdentifier>
        </EncodingIdentifiers>
        <EncodingConditions>
          <EncodingCondition>
            <ConditionName>default</ConditionName>
          </EncodingCondition>
        </EncodingConditions>
        <MicrocodeFormat>
          <BitMap>
            <Field IsConditional="false">
              <FieldName>ENCODING</FieldName>
              <BitLayout RangeCount="1">
                <Range Order="0"><BitCount>9</BitCount><BitOffset>23</BitOffset></Range>
              </BitLayout>
            </Field>
            <Field IsConditional="false">
              <FieldName>OP</FieldName>
              <BitLayout RangeCount="1">
                <Range Order="0"><BitCount>7</BitCount><BitOffset>16</BitOffset></Range>
              </BitLayout>
            </Field>
            <Field IsConditional="false">
              <FieldName>SIMM16</FieldName>
              <BitLayout RangeCount="1">
                <Range Order="0"><BitCount>16</BitCount><BitOffset>0</BitOffset></Range>
              </BitLayout>
            </Field>
          </BitMap>
        </MicrocodeFormat>
      </Encoding>
    </Encodings>
    <Instructions>
      <Instruction>
        <InstructionFlags>
          <IsBranch>FALSE</IsBranch>
          <IsConditionalBranch>FALSE</IsConditionalBranch>
          <IsIndirectBranch>FALSE</IsIndirectBranch>
          <IsProgramTerminator>TRUE</IsProgramTerminator>
          <IsImmediatelyExecuted>FALSE</IsImmediatelyExecuted>
        </InstructionFlags>
        <InstructionName>S_ENDPGM</InstructionName>
        <InstructionEncodings>
          <InstructionEncoding>
            <EncodingName>ENC_SOPP</EncodingName>
            <EncodingCondition>default</EncodingCondition>
            <Opcode Radix="10">1</Opcode>
            <Operands>
              <Operand Input="true" Output="false" IsImplicit="false" IsBinaryMicrocodeRequired="true" Order="1">
                <FieldName>SIMM16</FieldName>
                <DataFormatName>FMT_NUM_U16</DataFormatName>
                <OperandType>OPR_SIMM16</OperandType>
                <OperandSize>16</OperandSize>
              </Operand>
            </Operands>
          </InstructionEncoding>
        </InstructionEncodings>
        <FunctionalGroup>
          <Name>MESSAGE</Name>
          <FunctionalSubgroups><Subgroup>NOT_ASSIGNED</Subgroup></FunctionalSubgroups>
        </FunctionalGroup>
      </Instruction>
    </Instructions>
    <DataFormats>
      <DataFormat><DataFormatName>FMT_NUM_U16</DataFormatName></DataFormat>
    </DataFormats>
    <OperandTypes>
      <OperandType IsPartitioned="false">
        <OperandTypeName>OPR_SIMM16</OperandTypeName>
        <Subtypes/>
        <OperandPredefinedValues/>
      </OperandType>
    </OperandTypes>
    <FunctionalGroups>
      <FunctionalGroup><Name>MESSAGE</Name></FunctionalGroup>
    </FunctionalGroups>
    <FunctionalSubgroups>
      <FunctionalSubgroup><Name>NOT_ASSIGNED</Name></FunctionalSubgroup>
    </FunctionalSubgroups>
  </ISA>
</Spec>
"""


class Amd01SchemaImportTests(unittest.TestCase):
    def test_pinned_cdna3_matches_manifest_and_record_counts(self) -> None:
        spec = load_pinned_spec(REFS_AMD, "isa/amdgpu_isa_cdna3.xml")
        self.assertEqual(spec.arch_name, "AMD CDNA 3")
        self.assertEqual(
            spec.sha256,
            "af24feb95c9230a87f694c814b0035e7448a57f8503b059f0282dba1e5f20d9c",
        )
        self.assertEqual(len(spec.encodings), 32)
        self.assertEqual(len(spec.instructions), 1150)
        self.assertEqual(spec.instruction_encoding_count, 2465)
        self.assertEqual(spec.document.schema_version, "1.1.1")
        self.assertEqual(spec.document.release_date, "2026-02-20")

        by_name = {i.name: i for i in spec.instructions}
        self.assertTrue(by_name["S_ENDPGM"].flags.is_program_terminator)
        self.assertEqual(by_name["S_ENDPGM"].encodings[0].opcode, 1)
        self.assertIn("DS_BPERMUTE_B32", by_name)
        self.assertIn("V_ADD_F32", by_name)

    def test_pinned_cdna4_matches_manifest_and_record_counts(self) -> None:
        spec = load_pinned_spec(REFS_AMD, "isa/amdgpu_isa_cdna4.xml")
        self.assertEqual(spec.arch_name, "AMD CDNA 4")
        self.assertEqual((len(spec.encodings), len(spec.instructions)), (33, 1240))
        self.assertEqual(spec.instruction_encoding_count, 2568)
        self.assertEqual(sum(spec.upstream_condition_aliases_used.values()), 88)

    def test_pinned_rdna4_matches_manifest_and_record_counts(self) -> None:
        spec = load_pinned_spec(REFS_AMD, "isa/amdgpu_isa_rdna4.xml")
        self.assertEqual(spec.arch_name, "AMD RDNA 4")
        self.assertEqual(
            spec.sha256,
            "f8a290c8471e26a1071b08b61a33e4d9efa46ec6cedcdb8e5ba57d7969b60692",
        )
        self.assertEqual(len(spec.encodings), 46)
        self.assertEqual(len(spec.instructions), 1264)
        self.assertEqual(spec.instruction_encoding_count, 5031)
        self.assertEqual(spec.document.schema_version, "1.1.1")
        self.assertEqual(spec.document.release_date, "2026-02-20")

        by_name = {i.name: i for i in spec.instructions}
        self.assertTrue(by_name["S_ENDPGM"].flags.is_program_terminator)
        self.assertIn("DS_BPERMUTE_B32", by_name)
        self.assertIn("V_ADD_F32", by_name)

    def test_minimal_valid_xml_parses(self) -> None:
        spec = parse_isa_xml_bytes(MINIMAL_VALID_XML, "test.xml", "0" * 64)
        self.assertEqual(len(spec.instructions), 1)
        self.assertEqual(spec.instruction_encoding_count, 1)

    def test_rejects_unknown_schema_version(self) -> None:
        bad = MINIMAL_VALID_XML.replace(b"<SchemaVersion>1.1.1</SchemaVersion>", b"<SchemaVersion>1.2.0</SchemaVersion>")
        with self.assertRaisesRegex(SchemaError, "unsupported SchemaVersion"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_dangling_encoding_reference(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b"<EncodingName>ENC_SOPP</EncodingName>\n            <EncodingCondition>",
            b"<EncodingName>ENC_BOGUS</EncodingName>\n            <EncodingCondition>",
        )
        with self.assertRaisesRegex(SchemaError, "unknown Encoding"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_unknown_encoding_condition(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b"<EncodingCondition>default</EncodingCondition>",
            b"<EncodingCondition>bogus_cond</EncodingCondition>",
        )
        with self.assertRaisesRegex(SchemaError, "unknown EncodingCondition"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_dangling_operand_type(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b"<OperandType>OPR_SIMM16</OperandType>",
            b"<OperandType>OPR_DOES_NOT_EXIST</OperandType>",
        )
        with self.assertRaisesRegex(SchemaError, "unknown OperandType"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_dangling_data_format(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b"<DataFormatName>FMT_NUM_U16</DataFormatName>\n                <OperandType>",
            b"<DataFormatName>FMT_BOGUS</DataFormatName>\n                <OperandType>",
        )
        with self.assertRaisesRegex(SchemaError, "unknown DataFormat"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_dangling_field_name(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b"<FieldName>SIMM16</FieldName>\n                <DataFormatName>",
            b"<FieldName>NO_SUCH_FIELD</FieldName>\n                <DataFormatName>",
        )
        with self.assertRaisesRegex(SchemaError, "unknown Field"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_overlapping_unconditional_bit_ranges(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b"<BitCount>16</BitCount><BitOffset>0</BitOffset>",
            b"<BitCount>17</BitCount><BitOffset>0</BitOffset>",
        )
        with self.assertRaisesRegex(SchemaError, "overlaps"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_out_of_bounds_bit_range(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b"<BitCount>9</BitCount><BitOffset>23</BitOffset>",
            b"<BitCount>10</BitCount><BitOffset>23</BitOffset>",
        )
        with self.assertRaisesRegex(SchemaError, "outside BitCount"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_opcode_overflow(self) -> None:
        bad = MINIMAL_VALID_XML.replace(
            b'<Opcode Radix="10">1</Opcode>',
            b'<Opcode Radix="10">255</Opcode>',
        )
        with self.assertRaisesRegex(SchemaError, "exceeds OP field width"):
            parse_isa_xml_bytes(bad, "bad.xml", "0" * 64)

    def test_rejects_manifest_sha256_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "LICENSES").mkdir()
            (root / "isa").mkdir()
            shutil.copy2(REFS_AMD / "LICENSES" / "AMD-ISA.txt", root / "LICENSES" / "AMD-ISA.txt")
            (root / "isa" / "amdgpu_isa_cdna3.xml").write_bytes(MINIMAL_VALID_XML)
            manifest = json.loads((REFS_AMD / "manifest.json").read_text(encoding="utf-8"))
            manifest["files"]["isa/amdgpu_isa_cdna3.xml"]["bytes"] = len(MINIMAL_VALID_XML)
            (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(SchemaError, "SHA-256 mismatch"):
                load_pinned_spec(root, "isa/amdgpu_isa_cdna3.xml")


if __name__ == "__main__":
    unittest.main()
