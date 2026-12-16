"""Offline corruption and coverage checks for the scoped G13 qualification path."""
import json
import struct
import unittest
from unittest.mock import patch

import g13_rpc
import run
import silicon

# Frozen output from add in pointwise.ptx, O3 strict. This never goes to a device.
ADD = bytes.fromhex("""
620000000e09920500000000720d0000720530001e0d4646644206000e05
8c050000000052a84622240020c02a0000000511640e00c012000509604e
00c01200380138002a85424224004509680e00c012003800520e00000000
8800
""")


def recorded(file):
    rows = (run.HERE/"results"/file).read_text().splitlines()
    result = {r["entry"]: r for r in map(json.loads, rows)}
    if len(result) != len(rows):
        raise ValueError("duplicate launch")
    return result


class SiliconTests(unittest.TestCase):
    def test_paired_reads_require_aligned_xy_and_track_upper_register(self):
        def load(dst, index):
            return (0x32c0000e000105 | dst << 11 | index << 21).to_bytes(8, "little")

        end = bytes.fromhex("3800 8800")
        first = load(2, 0)
        self.assertRaises(ValueError, silicon.decode, first + end, 2, 6)
        self.assertEqual(silicon.decode(first + end, 2, 6, paired_sum=True)[0][2], 2)
        for offset, flip in ((6, 0x20), (6, 0x40), (3, 0x08), (1, 0x08)):
            invalid = bytearray(first)
            invalid[offset] ^= flip
            self.assertRaises(ValueError, silicon.decode, invalid + end, 2, 6, paired_sum=True)
        with self.assertRaisesRegex(ValueError, "missing wait"):
            silicon.decode(first + load(4, 3) + end, 2, 6, paired_sum=True)
        with self.assertRaisesRegex(ValueError, "eight pending pairs"):
            silicon.decode(b"".join(load(i, 0) for i in range(2, 20, 2)) + end, 5, 6, paired_sum=True)

    def test_float2_stride_only_for_heightmap_load(self):
        load = bytes.fromhex("0501a40e00c41200 3800 8800")
        self.assertRaises(ValueError, silicon.decode, load, 2, 6)
        self.assertEqual(silicon.decode(load, 2, 6, heightmap=True)[0][0], 5)
        for offset, flip in ((0, 0x40), (5, 0x04), (5, 0x08), (1, 0x01)):
            invalid = bytearray(load)
            invalid[offset] ^= flip
            self.assertRaises(ValueError, silicon.decode, invalid, 2, 6, heightmap=True)

    def setUp(self):
        self.case = json.loads(run.fixture("add", 1024)[0])
        self.module = (run.HERE/"workloads/pointwise.ptx").read_bytes()
        _, _, output = silicon.arena(self.case)
        self.access = silicon.Access(active_words=1013)
        bindings = dict(module_arena=False, relocations=[0, 8, 16],
                        uniform_hex="000100000000000000130000000000000025000000000000"
                                    "f50300000000c03f000000bf000100000100000001000000",
                        usc_hex="1d008001000000154d9000000d0c000000008d02000188")
        self.row = dict(bindings=bindings, si_hex=ADD.hex(), si_b=len(ADD), reg_grp=2, u_regs=12,
                        kernel="add", sh_b=0, sim_output_hex=output.hex(), cpu_output_hex=output.hex())

    def test_double_pop_requires_two_branches_to_one_terminal_target(self):
        compare = bytes.fromhex("52a844222400")
        outer = bytes.fromhex("20c0 14000000")
        inner = bytes.fromhex("20c0 08000000")
        terminal = bytes.fromhex("3800 521600000000 8800")
        prefix = silicon.MASK_INIT+compare
        code = prefix+outer+compare+inner+terminal
        self.assertEqual(silicon.decode(code, 2, 5)[len(code)-8][1], 0x1652)
        for invalid in (prefix+inner+terminal, prefix+inner+compare+inner+terminal,
                        code[:-2]+bytes.fromhex("3800 8800")):
            with self.assertRaisesRegex(ValueError, "double pop target"):
                silicon.decode(invalid, 2, 5)

    def test_return_only_requires_exact_shader_and_unchanged_sentinel(self):
        bindings = dict(module_arena=False, relocations=[], uniform_hex="200000000100000001000000",
                        usc_hex="1d006000000000154d9000000d0c000000008d02000188")
        case = dict(params=[], block=[32, 1, 1], grid=[1, 1, 1], bufs={"z": {"u32": [123, 456]}},
                    check={"buf": "z", "u32": [123, 456]})
        arena = silicon.arena(case)[2].hex()
        row = dict(bindings=bindings, si_hex="38008800", si_b=4, reg_grp=2, u_regs=3, sh_b=0,
                   cpu_output_hex=arena, sim_output_hex=arena)
        access = silicon.Access(return_only=True)
        self.assertEqual(silicon.verify(row, case, access)["return_only"], 1)
        with self.assertRaisesRegex(ValueError, "partial output"):
            silicon.verify(row, case, silicon.Access())
        with self.assertRaisesRegex(ValueError, "return-only"):
            silicon.verify(dict(row, si_hex="7201300038008800", si_b=8), case, access)
        with self.assertRaisesRegex(ValueError, "return-only"):
            silicon.verify(row, case, silicon.Access(return_only=True, in_place=True))
        case["check"]["u32"][0] += 1
        with self.assertRaisesRegex(ValueError, "return-only"):
            silicon.verify(row, case, access)

    def test_aggregate_fields_require_exact_relocation_offsets_and_values(self):
        _, ranges, _ = silicon.arena(self.case)
        pointers = self.case["params"][:3]
        case = dict(self.case, params=[{"fields": pointers}, *self.case["params"][3:]])
        self.assertEqual(silicon.bind(self.row, case, ranges), silicon.bind(self.row, self.case, ranges))
        case["params"][0] = {"fields": [{"u64": 256}, *pointers[1:]]}
        with self.assertRaisesRegex(ValueError, "relocation"):
            silicon.bind(self.row, case, ranges)
        case["params"][0] = {"fields": [{"u32": 0}, *pointers]}
        with self.assertRaisesRegex(ValueError, "aggregate pointer"):
            silicon.bind(self.row, case, ranges)
        case["params"][0] = {"fields": pointers[::-1]}
        with self.assertRaisesRegex(ValueError, "argument bytes"):
            silicon.bind(self.row, case, ranges)

    def test_narrow_store_and_partial_groups_check_every_byte(self):
        for width, opcode, lanes in [(1, "45", 32), (1, "45", 7), (2, "c5", 35)]:
            # Each physical lane stores its local index in an initially poisoned buffer.
            code = "72013000" + opcode + "00000e00c01200 3800 8800"
            data = b"".join(i.to_bytes(width, "little") for i in range(lanes))
            words = (len(data)+3)//4 + 1
            padded = data.ljust(words*4, b"\xff")
            case = dict(params=[{"buf": "z"}], grid=[1, 1, 1], block=[lanes, 1, 1],
                        bufs={"z": {"u32_fill": [0xffffffff, words]}},
                        check={"buf": "z", "u32": list(struct.unpack(f"<{words}I", padded))})
            bindings = dict(module_arena=False, relocations=[0],
                            uniform_hex=struct.pack("<5I", 256, 0, lanes, 1, 1).hex(),
                            usc_hex="1d00a000000000154d9000000d0c000000008d02000188")
            arena = silicon.arena(case)[2].hex()
            row = dict(bindings=bindings, si_hex=code, si_b=len(bytes.fromhex(code)),
                       reg_grp=2, u_regs=5, sh_b=0, sim_output_hex=arena, cpu_output_hex=arena)
            policy = silicon.Access(active_bytes=len(data))
            self.assertEqual(silicon.verify(row, case, policy)["store"], lanes)
            mask = "1"*len(data) + "0"*(len(padded)-len(data))
            self.assertEqual(silicon.verify(row, case, silicon.Access(write_masks={"z": mask}))["store"], lanes)
            with self.assertRaisesRegex(ValueError, "outside output mask"):
                silicon.verify(row, case, silicon.Access(write_masks={"z": "0"+mask[1:]}))
            with self.assertRaisesRegex(ValueError, "partial output"):
                silicon.verify(row, case, silicon.Access(write_masks={"z": mask[:-1]+"1"}))
            with self.assertRaisesRegex(ValueError, "inactive tail"):
                silicon.verify(row, case, silicon.Access(active_bytes=len(data)-1))
            with self.assertRaisesRegex(ValueError, "partial output"):
                silicon.verify(row, case, silicon.Access(active_bytes=len(data)+1))
            with self.assertRaisesRegex(ValueError, "ambiguous active"):
                silicon.verify(row, case, silicon.Access(words, active_bytes=len(data)))
            if lanes % 32:
                barrier = dict(row, si_hex="6800"+code, si_b=row["si_b"]+2)
                with self.assertRaisesRegex(ValueError, "lane-independent"):
                    silicon.verify(barrier, case, policy)

    def test_trailing_byte_scalar_is_zero_extended_and_range_checked(self):
        case = dict(params=[{"buf": "z"}, {"u32": 13}, {"u8": 165}],
                    block=[3, 1, 1], grid=[2, 1, 1])
        bindings = dict(module_arena=False, relocations=[0],
                        uniform_hex=struct.pack("<10I", 256, 0, 13, 165, 3, 1, 1, 2, 1, 1).hex(),
                        usc_hex="1d004001000000154d9000000d0c000000008d05000188")
        row = dict(bindings=bindings, reg_grp=5, u_regs=10, sh_b=0)
        ranges = {"z": (256, 272)}
        self.assertEqual(silicon.bind(row, case, ranges)[3], 165)
        for value in (True, -1, 256, 165.0):
            case["params"][-1] = {"u8": value}
            with self.assertRaisesRegex(ValueError, "trailing byte"):
                silicon.bind(row, case, ranges)

    def test_explicit_output_masks_reject_ambiguous_destinations(self):
        ranges = {"x": (0, 4), "w": (8, 12), "z": (16, 20)}
        for masks in ({}, {"x": "1111"}, {"z": "111"}, {"z": "0000"}, {"z": "111x"},
                      {"w": "1111"}, {"z": "1111", "x": "1111"}):
            self.assertRaises(ValueError, silicon.output_bytes, ranges, silicon.Access(write_masks=masks), None)
        masks = {"z": "1001", "w": "0110"}
        self.assertEqual(silicon.output_bytes(ranges, silicon.Access(write_masks=masks), None),
                         {9, 10, 16, 19})
        for policy in ({"atomic": True}, {"read_once": True}, {"in_place": True}):
            self.assertRaises(ValueError, silicon.output_bytes, ranges,
                              silicon.Access(write_masks=masks, **policy), None)

    def test_shuffle_encodings_and_participation(self):
        # G13X broadcast, butterfly, upward and downward shuffles.
        for code, expected in [
            ("6f5154f60100", [31]*32),
            ("6f6d50464000", [i ^ 4 for i in range(32)]),
            ("6f7d60168000", [(i-1) % 32 for i in range(32)]),
            ("6f755c068100", [(i-16) % 32 for i in range(32)]),
            ("6f755c06c100", [(i+16) % 32 for i in range(32)]),
        ]:
            op, word, *_ = silicon.decode(bytes.fromhex(code+"8800"), 8, 1)[0]
            self.assertEqual(op, 0x6f)
            self.assertEqual(list(silicon.shuffle_sources(word, range(32))), expected)
            with self.assertRaisesRegex(ValueError, "divergent SIMD shuffle"):
                silicon.shuffle_sources(word, range(31))
        for code in ("6f755cf68000", "6f755c36c000", "6f755c02c100", "6f755c06c300"):
            self.assertRaises(ValueError, silicon.decode, bytes.fromhex(code+"8800"), 8, 1)

    def test_masked_broadcast_must_be_discarded_before_observable_use(self):
        word = silicon.decode(bytes.fromhex("6f5154f60100 8800"), 8, 1)[0][1]
        sources = silicon.shuffle_sources(word, range(16), masked_reduction=True)
        self.assertNotIn(sources[0], range(16))
        missing = silicon.INACTIVE
        self.assertIs(silicon.masked_result(0x0e, 0, [8, missing]), missing)
        self.assertEqual(silicon.masked_result(0x12, 0, [0, 0, 8, missing]), 8)
        self.assertIs(silicon.masked_result(0x12, 0, [1, 0, 8, missing]), missing)
        for op in (0x12, 0x05, 0x45, 0x29, 0x69, 0x32, 0x6f):
            self.assertRaises(ValueError, silicon.masked_result, op, 0, [missing, 0, 1, 2])
        for kind in (1, 3):
            self.assertRaises(ValueError, silicon.shuffle_sources, kind << 38, range(16), True)

    def test_partial_down_requires_both_reduction_and_zero_policy(self):
        word = silicon.decode(bytes.fromhex("6f755c06c100 8800"), 8, 1)[0][1]
        for masked, zero in ((False, False), (False, True), (True, False)):
            self.assertRaises(ValueError, silicon.shuffle_sources, word, range(16), masked, zero)
        sources = silicon.shuffle_sources(word, range(16), True, True)
        self.assertEqual(sources[:16], tuple(range(16, 32)))
        self.assertRaises(ValueError, silicon.shuffle_sources, 1 << 38, range(16), True, True)

    def test_atomic_encodings_and_compare_exchange_pair(self):
        for code, op, dst, args in [
            ("d549088500f01000", 0x15, 9, (4, 5, 8)),
            ("d558088500f01c00", 0x15, 11, (4, 5, 14, 15)),
            ("19dd2800548000002c00", 0x19, 23, (20, 22)),
        ]:
            decoded = silicon.decode(bytes.fromhex(code+"38008800"), 6, 1)[0]
            self.assertEqual((decoded[0], decoded[2], decoded[3]), (op, dst, args))
            self.assertRaises(ValueError, silicon.decode, bytes.fromhex(code+"8800"), 6, 1)
        # Unaligned CAS pair, missing coherence bit and non-add shared operation.
        for code in ("d558088500f01e00", "d558088500d01c00", "19dd2808548000002c00"):
            self.assertRaises(ValueError, silicon.decode, bytes.fromhex(code+"38008800"), 6, 1)
        self.assertEqual(silicon.atomic_result(2, 1, 7), 7)
        self.assertEqual(silicon.atomic_result(5, 0xffffffff, 7), 0xffffffff)
        self.assertEqual(silicon.atomic_result(8, 6, 3), 2)
        self.assertEqual(silicon.atomic_result(9, 6, 3), 7)
        self.assertEqual(silicon.atomic_result(10, 6, 3), 5)
        self.assertEqual(silicon.atomic_result(3, 10, 4, 10), 4)
        self.assertEqual(silicon.atomic_result(3, 10, 4, 4), 10)
        self.assertEqual(silicon.atomic_result(7, 0xffffffff, 7), 7)
        self.assertEqual(silicon.atomic_result(0, 0xffffffff, 1), 0)

    def test_device_fence_is_an_indivisible_sequence(self):
        code = silicon.DEVICE_FENCE + bytes.fromhex("8800")
        self.assertEqual(silicon.decode(code, 2, 1)[0][-1], 14)
        for off in range(0, 14, 2):
            self.assertRaises(ValueError, silicon.decode, code[:off]+code[off+2:], 2, 1)

    def test_two_block_publication_rejects_early_merge_and_reset(self):
        case = dict(grid=[2, 1, 1], block=[32, 1, 1], dynamic_shared=128,
                    params=[{}, {}, {"u32": 127}], bufs={"x": {"f32_lin": [1, 1, 127]}})
        p = silicon.Publication(case, {"x": (0, 508), "z": (512, 520)},
                                silicon.Access(read_once=True, shared_bytes=144))
        p.output(1, 0, 0x45, 1, [0, 0, 0, silicon.bits(sum(range(65, 128)))])
        with self.assertRaisesRegex(ValueError, "before fenced"):
            p.counter(1, 0, 0x15, 3, [0, 0, 1, 0])
        p.fenced.add(1)
        self.assertEqual(p.counter(1, 0, 0x15, 3, [0, 0, 1, 0]), 0)
        with self.assertRaisesRegex(ValueError, "unpublished"):
            p.output(1, 0, 5, 1, [])
        with self.assertRaisesRegex(ValueError, "reset"):
            p.counter(1, 0, 0x45, None, [0, 0, 0, 0])

    def test_scan_bit_reverse_keeps_the_high_and_low_bits(self):
        op, word, dst, args, _ = silicon.decode(bytes.fromhex("3e2d5a060014 8800"), 12, 1)[0]
        self.assertEqual((op, dst, args), (0x3e, 43, (45,)))
        self.assertEqual(silicon.alu(op, word, 0x80000007), 0xe0000001)
        self.assertRaises(ValueError, silicon.decode, bytes.fromhex("3e2d5a0e0014 8800"), 12, 1)

    def test_two_byte_functors_share_a_word_before_the_count(self):
        case = dict(params=[{"buf": "z"}, {"u8": 5}, {"u8": 12}, {"u32": 37}],
                    block=[32, 1, 1], grid=[1, 1, 1])
        bindings = dict(module_arena=False, relocations=[0],
                        uniform_hex=struct.pack("<7I", 256, 0, 0xc05, 37, 32, 1, 1).hex(),
                        usc_hex="1d00e000000000154d9000000d0c000000008d02000188")
        row = dict(bindings=bindings, reg_grp=2, u_regs=7, sh_b=0)
        self.assertEqual(silicon.bind(row, case, {"z": (256, 272)})[2], 0xc05)
        for bad in (True, -1, 256):
            case["params"][2]["u8"] = bad
            with self.assertRaisesRegex(ValueError, "packed byte"):
                silicon.bind(row, case, {"z": (256, 272)})

    def test_fp64_normalization_popcount(self):
        code = bytes.fromhex("3e1d4a0a0014 8800")
        op, word, dst, args, _ = silicon.decode(code, 10, 1)[0]
        self.assertEqual((op, dst, args), (0x3e, 39, (37,)))
        self.assertEqual(silicon.alu(op, word, 0x80000007), 4)
        self.assertRaises(ValueError, silicon.decode, code, 9, 1)
        self.assertRaises(ValueError, silicon.decode, bytes.fromhex("3e1d4a0b0014 8800"), 10, 1)

    def test_ballot_extensions_and_comparison_flags(self):
        code = bytes.fromhex("3205400200940100 8800")
        op, _, dst, args, _ = silicon.decode(code, 9, 1)[0]
        self.assertEqual((op, dst, args), (0x32, 33, (32,)))
        self.assertRaises(ValueError, silicon.decode, code, 8, 1)
        for bit in (26, 40, 47, 48, 49):
            damaged = (int.from_bytes(code, "little") ^ (1 << bit)).to_bytes(len(code), "little")
            self.assertRaises(ValueError, silicon.decode, damaged, 9, 1)

    def test_reduction_checks_for_missing_or_duplicate_input_words(self):
        policy = silicon.Access(read_once=True)
        # ADD only reads 1,013 of 1,024 words from each input.
        with self.assertRaisesRegex(ValueError, "incomplete reduction inputs"):
            silicon.verify(self.row, self.case, policy)
        # Repoint the first load to the second input.
        code = bytearray(ADD)
        code[0x32] = 0x60
        with self.assertRaisesRegex(ValueError, "repeated or narrow"):
            silicon.verify(dict(self.row, si_hex=code.hex()), self.case, policy)
        with self.assertRaisesRegex(ValueError, "separate full buffers"):
            silicon.verify(self.row, self.case, silicon.Access(in_place=True, read_once=True))

    def test_shared_store_same_word_in_multiple_lanes_fails(self):
        # All 32 lanes execute a store to shared offset zero.
        code = bytes.fromhex("620100000000 2981000214000000 3800 8800")
        case = dict(params=[{"buf": "z"}], grid=[1, 1, 1], block=[32, 1, 1],
                    bufs={"z": {"zeros": 4}}, check={"buf": "z", "u32": [0]})
        bindings = dict(module_arena=False, relocations=[0],
                        uniform_hex=struct.pack("<5I", 256, 0, 32, 1, 1).hex(),
                        usc_hex="1d00a000000000154d9100010d0c000000008d02000188")
        row = dict(bindings=bindings, si_hex=code.hex(), si_b=len(code), reg_grp=2, u_regs=5, sh_b=256)
        with self.assertRaisesRegex(ValueError, "simultaneous shared stores"):
            silicon.verify(row, case, silicon.Access(shared_bytes=4))

    def test_instruction_and_wait_corruption(self):
        self.assertEqual(len(silicon.decode(ADD, 2, 12)), 16)
        for offset, value in [(4, 255), (0x2c, 41), (0x30, 0x85), (0x41, 0),
                              (0x53, 1), (0x54, 0), (0x5a, 0x38)]:
            with self.subTest(offset=offset):
                damaged = bytearray(ADD)
                damaged[offset] = value
                self.assertRaises(ValueError, silicon.decode, damaged, 2, 12)
        self.assertRaises(ValueError, silicon.decode, ADD[:-1], 2, 12)
        self.assertRaises(ValueError, silicon.decode, ADD, 2, 9)

    def test_replay_rejects_stray_access_and_changed_reference(self):
        trace = silicon.verify(self.row, self.case, self.access)
        self.assertEqual((trace["load"], trace["store"]), (2026, 1013))
        # Redirect the store to x, leaving the instruction well-formed.
        damaged = bytearray(ADD)
        damaged[0x4c] = 0x60
        with self.assertRaisesRegex(ValueError, "global access"):
            silicon.verify(dict(self.row, si_hex=damaged.hex()), self.case, self.access)
        with self.assertRaisesRegex(ValueError, "differ"):
            silicon.verify(dict(self.row, sim_output_hex="00"), self.case, self.access)
        self.case["bufs"]["x"] = {"zeros": 3844}
        with self.assertRaisesRegex(ValueError, "global access"):
            silicon.verify(self.row, self.case, self.access)

    def test_binding_and_tail_validation(self):
        for field, value in [("uniform_hex", "00"), ("module_arena", True),
                             ("relocations", [0, 8]), ("usc_hex", "00")]:
            row = dict(self.row, bindings=dict(self.row["bindings"], **{field: value}))
            self.assertRaises(ValueError, silicon.verify, row, self.case, self.access)
        with self.assertRaisesRegex(ValueError, "inactive tail"):
            silicon.verify(self.row, self.case, silicon.Access(1012))
        with self.assertRaisesRegex(ValueError, "partial output"):
            silicon.verify(self.row, self.case, silicon.Access(1014))

    @patch("g13_rpc.subprocess.check_output", return_value=b"Mac13,2")
    def test_rejects_changed_code_case_or_hardware_evidence(self, _host):
        native = recorded("n02-preflight.jsonl")["add"]["native"]
        args = ("add", self.module, self.case)
        g13_rpc.authorize(*args, native)
        self.assertRaises(ValueError, g13_rpc.authorize, *args, dict(native, trace={}))
        self.assertTrue(g13_rpc.reviewed(*args, native["shader"]))
        self.assertFalse(g13_rpc.reviewed("add", self.module, dict(self.case, grid=[5,1,1]), native["shader"]))
        record = recorded("n07-live.jsonl")["add"]
        self.assertTrue(g13_rpc.evidence_matches(record, *args, native))
        record["native"]["live"]["guards"] = False
        self.assertFalse(g13_rpc.evidence_matches(record, *args, native))

    def test_progress_and_replays_cover_every_reviewed_entry(self):
        pins = recorded("n02-preflight.jsonl")
        initial = recorded("n03-n06-qualification.jsonl")
        final = recorded("n07-live.jsonl")
        repeat = recorded("n07-repeat.jsonl")
        baseline = recorded("m25-g13-sim.jsonl")
        self.assertEqual(list(initial), list(g13_rpc.CONTROLS.values()))
        self.assertEqual(set(final), set(run.OPS) | set(initial))
        self.assertEqual(set(final), set(pins))
        self.assertEqual(set(repeat), set(final))
        self.assertEqual(len(final), 13)
        for rows, count in [(initial, 8), (final, 128), (repeat, 128)]:
            for name, row in rows.items():
                hw = row["native"]["live"]
                self.assertEqual({k:v for k,v in row["native"].items() if k != "live"}, pins[name]["native"])
                for key in ["file", "ptx_sha256", "case_sha256", "expected_sha256", "grid", "block", "shared"]:
                    self.assertEqual(row[key], baseline[name][key])
                self.assertEqual(row["backend"], "orbstack-g13-live")
                self.assertTrue(row["ok"] and row["device"]["guards"] and hw["ok"] and hw["guards"])
                self.assertEqual(row["output_sha256"], row["expected_sha256"])
                self.assertEqual((hw["iters"], hw["live_ulp"], hw["mismatches"], hw["rc_delta"]), (count,0,0,0))
                self.assertTrue(0 < hw["min_ns"] <= hw["p50_ns"] <= hw["p90_ns"] <= hw["p99_ns"])

    def test_corpus_counts_file_and_entry_once(self):
        results = run.HERE/"results"
        original = json.loads((results/"qualification.json").read_text())["results"]
        recheck = list(map(json.loads, (results/"n07-m06-recheck.jsonl").read_text().splitlines()))
        entries = set()
        for before, after in zip(original, recheck, strict=True):
            for key in ("file", "entry", "ptx_sha256", "case_sha256", "shader", "size"):
                self.assertEqual(before[key], after[key])
            hw = after["live"]
            self.assertTrue(hw["ok"] and hw["guards"])
            self.assertEqual((hw["iters"], hw["live_ulp"], hw["mismatches"], hw["rc_delta"]), (16,0,0,0))
            entries.add((after["file"], after["entry"]))
        self.assertEqual(len(entries), 5)
        for row in recorded("n07-live.jsonl").values():
            if row["file"] != "pointwise.ptx":
                entries.add((row["file"], row["entry"]))
        self.assertEqual(len(entries), 9)
