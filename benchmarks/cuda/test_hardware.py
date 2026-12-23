"""No device or corpus is required to exercise the promotion and stop rules."""
from collections import Counter
import json
import math
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import execution_cases
import guarded
import hardware
import monte_carlo
import nbody
import eigen
import jacobi
import grid_barrier
import conjugate
import dxtc
import tensor_gemm
import pipeline
import marching
import print_cases
import quasirandom
import pricing
import silicon
import spill


class HardwareTests(unittest.TestCase):
    def setUp(self):
        self.pins = hardware.records(hardware.PINS)
        self.jobs = [(row, Mock()) for row in self.pins]

    def test_preflight_serializes_enabled_paired_sum(self):
        self.assertTrue(hardware.manifest_access(silicon.Access(paired_sum=True))["paired_sum"])

    def test_offline_preflights_require_byte_identical_records(self):
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(hardware, "preflight", return_value=self.jobs):
            out = Path(tmp)
            hardware.check_cohort(None, None, out, "h02")
            self.assertEqual((out/hardware.PINS.name).read_bytes(), hardware.PINS.read_bytes())
            self.jobs.pop()
            with self.assertRaisesRegex(ValueError, "h02 preflight differs"):
                hardware.check_cohort(None, None, out, "h02")
            with self.assertRaisesRegex(ValueError, "separate diagnostics"):
                hardware.check_cohort(None, None, hardware.PINS.parent, "h02")

    def test_straight_line_shader_can_read_register_zero(self):
        code = bytes.fromhex("72013000 4501000e00c01200 3800 8800")
        ops = silicon.decode(code, 2, 5)
        self.assertEqual(ops[0][2], 0)
        self.assertEqual(ops[4][3], (128, 129, 0, 0))
        # R0 is unavailable for data when the mask stack is enabled.
        self.assertRaises(ValueError, silicon.decode, silicon.MASK_INIT+code, 2, 5)
        self.assertRaises(ValueError, silicon.decode, code[:-6]+code[-2:], 2, 5)

    def test_tensor_inputs_and_result_strides(self):
        for kind in set(tensor_gemm.ENTRIES.values()):
            with self.subTest(kind=kind):
                name = next(key for key, value in tensor_gemm.ENTRIES.items() if value == kind)
                case = tensor_gemm.case(name)
                n, k, tile = tensor_gemm.shape(kind)
                self.assertEqual(case["logical_grid_x"]*tile*tile, n*n)
                self.assertEqual(case["block"], [256, 1, 1])
                buffers, output = tensor_gemm.layout(case)
                fmt = {"imma": "B", "cuda": "e", "bf16": "H", "tf32": "f", "dmma": "d"}[kind]
                def vector(key, i):
                    data = struct.unpack_from(f"<{k}{fmt}", buffers[key], i*k*struct.calcsize(fmt))
                    if kind == "bf16":
                        return [struct.unpack("<f", struct.pack("<I", x << 16))[0] for x in data]
                    return data
                out = {"imma": "I", "dmma": "d"}.get(kind, "f")
                for i, j in [(0, 0), (3, 5), (tile-1, tile-1)]:
                    a, b = vector("a", i), vector("b", j)
                    offset = (i*n+j)*struct.calcsize(out)
                    c, = struct.unpack_from("<"+out, buffers["c"], offset)
                    dot = sum(x*y for x, y in zip(a, b, strict=True))
                    self.assertEqual(struct.unpack_from("<"+out, output, offset), (2*(dot+c),))
                self.assertEqual(output[tile*struct.calcsize(out):n*struct.calcsize(out)],
                                 bytes((n-tile)*struct.calcsize(out)))
        self.assertRaises(ValueError, silicon.dynamic_layout, dict(case, logical_grid_x=2))
        self.assertRaises(ValueError, silicon.dynamic_layout, dict(case, step_limit=0))

    def test_tensor_pins_cover_the_complete_tile_and_full_reduction(self):
        for cohort in tensor_gemm.cohorts(silicon.Access):
            with self.subTest(cohort=cohort):
                row, = hardware.records(hardware.manifest(cohort))
                name = row["entry"]
                kind = tensor_gemm.ENTRIES[name]
                n, k, tile = tensor_gemm.shape(kind)
                trace = row["native"]["trace"]
                self.assertEqual(trace["logical_grid_x"], (n//tile)**2)
                self.assertEqual((trace["tile"], trace["reduction"]), (tile, k))
                self.assertEqual(trace["barriers"], 68 if kind == "imma" else 132)
                self.assertEqual(trace["stores"], tile*tile*(2 if kind == "dmma" else 1))
                size = {"imma": 1, "cuda": 2, "bf16": 2, "tf32": 4, "dmma": 8}[kind]
                self.assertEqual(trace["loads"], 2*tile*k*size//4+trace["stores"])
                self.assertEqual(len(trace["warp_steps"]), 8)
                self.assertLess(max(trace["warp_steps"]), 16_000_000)
                waits = 66 if "_cg_" in name else 65 if "_async_" in name else 0
                self.assertEqual(trace.get("copy_waits", 0), waits*256)

    def test_pipeline_separates_producers_consumers_and_teardown(self):
        (_, _, _, case, access), = hardware.fixtures(hardware.HERE, "h94a")
        self.assertEqual(case["block"], [16, 18, 1])
        self.assertEqual(access.warp_repeats, [[0]*11]*8+[[0, 0, 0, 0, 7, 4, 0, 0, 0, 0, 0]])
        for last in (0, 256):
            events = [list(pipeline.events(i, case, last)) for i in range(288)]
            for key in ("x", "y"):
                words = [e[2] for lane in events[256:] for e in lane if e[1] == key]
                self.assertEqual(sorted(words), list(range(0, 1024, 4)))
            for i, lane in enumerate(events[:256]):
                self.assertEqual(sum(e[:2] == (4, "shared") for e in lane), 34)
                self.assertEqual([e[2] for e in lane if e[1] == "z"], [4*i])
            self.assertEqual([i for i, lane in enumerate(events) if (5, "shared", 8192, 0) in lane], [last])
        replay = pipeline.Replay(case, False)
        self.assertRaises(ValueError, replay.event, 256, 3, "shared", 8204, None)

    def test_dxt1_checks_partition_winner_and_private_spills(self):
        (_, _, _, case, access), = hardware.fixtures(hardware.HERE, "h93a")
        self.assertEqual(access.warp_repeats, dxtc.REPEATS)
        words = case["bufs"]["a"]["u32"]
        self.assertEqual(len(words), 1024)
        self.assertEqual(words.index(0x55550000), 43)
        self.assertEqual(case["check"]["u32"], [0xf800, 0x44444444])
        scores = [1.]*64
        self.assertRaises(ValueError, dxtc.tournament, scores)
        scores[43] = 0.
        self.assertEqual(list(dxtc.tournament(scores)[43])[-1], (16, 1788, None))
        mem, ranges, _ = silicon.arena(case)
        abi = dict(module_arena=True, scratch_stride=5756, cta_stride=0,
                   param_hex=struct.pack("<3QI", 256, 4864, 5632, 0).hex(), arena_bytes=375040)
        replay = dxtc.Replay(abi, ranges, len(mem))
        counts = Counter()
        self.assertRaises(ValueError, replay.memory, 0, replay.frames, 8, None, counts)
        replay.memory(0, replay.frames, 8, 7, counts)
        self.assertEqual(replay.memory(0, replay.frames, 8, None, counts), 7)
        self.assertRaises(ValueError, replay.memory, 1, replay.frames, 8, 7, counts)
        self.assertRaises(ValueError, replay.memory, 0, replay.constant, 4, 7, counts)

    def test_conjugate_gradient_checks_the_iteration_and_one_device(self):
        for label, name, _, case, access in hardware.fixtures(hardware.HERE, "h92a"):
            peer = label == "device"
            self.assertEqual(access, silicon.conjugate_access(name))
            self.assertEqual(sum(access.loop_repeats), 54)
            solution = case["check"]["f32"]
            self.assertEqual([2*x for x in solution], [1]*32 if peer else [1.5, -1.5]*16)
            events = list(conjugate.events(peer))
            self.assertEqual(sum(e[1] == "barrier" for e in events), 43 if peer else 21)
            self.assertEqual(sum(e[1] == "token" for e in events), 7 if peer else 0)
            self.assertEqual([e[4] for e in events if e[1] == "shared" and e[3] == 4 and e[4] is not None],
                             [0x40400000, 0x40500000, 0])
            self.assertFalse(any(e[1] == "flags" for e in events))
            replay = conjugate.Replay(peer, 4096)
            self.assertRaises(ValueError, replay.exchange, 0, 1, replay.constant-4, 1)
            self.assertRaises(ValueError, replay.finish)
            if peer:
                case["params"][-1]["fields"][1] = {"u32": 2}
                self.assertRaises(ValueError, silicon.dynamic_layout, case)

    def test_marching_cubes_trace_checks_clamped_voxels_and_triangle_edges(self):
        for label, name, _, case, access in hardware.fixtures(hardware.HERE, "h91a"):
            self.assertEqual(access, silicon.marching_access(name))
            if label == "classify":
                self.assertEqual(case["check"]["u32"], [3]+[0]*7)
                self.assertEqual(case["check_buffers"]["w"]["u32"], [1]+[0]*7)
                self.assertEqual(list(marching.events(name, 7))[:48], list(marching.fetch(0, "v", 7))*8)
                continue
            events = list(marching.events(name, 0))
            reads = [off for phase, key, off, store in events if phase == 1 and key == "shared" and not store]
            self.assertEqual({off//384 % 12 for off in reads}, {0, 3, 8} if label == "flat" else {5, 6, 10})
            self.assertEqual(sum(store and key in ("z", "w") for _, key, _, store in events), 24)
            points = case["check"]["f32"]
            normals = case["check_buffers"]["w"]["f32"]
            self.assertEqual(points[12:]+normals[12:], [0]*8)
            for i in range(0, 12, 4):
                self.assertEqual((points[i+3], normals[i+3]), (1, 0))
                self.assertAlmostEqual(sum(points[i:i+3]), -2.5 if label == "flat" else -.5, places=6)
                if label == "smooth":
                    self.assertAlmostEqual(min(normals[i:i+3]), -.02336049, places=7)
            fake = {"module_arena": True, "param_hex": ""}
            ranges = silicon.arena(case)[1]
            self.assertRaises(ValueError, marching.Arguments, name, fake, ranges, 0)

    def test_normalization_preserves_both_vectors_and_grid_phases(self):
        case = grid_barrier.normalize()
        data = case["bufs"]["a"]["f32"]
        norm = math.sqrt(math.fsum(x*y for x, y in zip(data[:64], data[64:], strict=True)))
        self.assertEqual(norm, 8.)
        mem, ranges, output = silicon.arena(case)
        sync = slice(*ranges["sync"])
        self.assertEqual(mem[sync], output[sync])
        self.assertEqual(output[slice(*ranges["z"])], struct.pack("<d", norm))
        self.assertEqual(output[slice(*ranges["a"])], struct.pack("<128f", *(x/norm for x in data)))
        events = list(grid_barrier.normalize_events(case))
        self.assertEqual([e[0] for e in events if e[1] == "barrier"], list(range(7)))
        self.assertEqual([e[0] for e in events if e[1] == "sync"], [3, 3, 6, 6])
        self.assertRaises(ValueError, grid_barrier.Replay, dict(case, split_barrier="partial"), True)
        self.assertRaises(ValueError, grid_barrier.Replay, dict(case, block=[16, 1, 1]), True)

    def test_grid_counter_requires_one_release_and_one_acquire(self):
        case = grid_barrier.reduction()
        self.assertEqual(sum(case["bufs"]["a"]["f32"]), case["check"]["f32"][0])
        mem, ranges, output = silicon.arena(case)
        sync = slice(*ranges["sync"])
        self.assertEqual(mem[sync], bytes(8))
        self.assertEqual(output[sync], struct.pack("<II", 0, 1 << 31))
        for wrong in (dict(case, grid=[2, 1, 1]), dict(case, grid_sync="z")):
            self.assertRaises(ValueError, silicon.arena, wrong)
        toggle = list(grid_barrier.toggle(4))
        self.assertEqual(toggle[1:3], [(4, "sync", 0, 4, "add", 1 << 31), (4, "sync", 0, 4, "load", None)])
        replay = grid_barrier.Replay(case)
        replay.events = iter(toggle)
        replay.event(4, "device", 1)
        self.assertRaises(ValueError, replay.event, 4, "sync", 1, 4, "add", 1 << 31)
        self.assertRaises(ValueError, replay.finish)

    def test_rank_sums_check_both_printf_reservation_orders(self):
        messages = print_cases.group_messages()
        self.assertEqual(len(messages), 4)
        self.assertEqual(messages[2], messages[3])
        self.assertRaises(ValueError, print_cases.GroupLog, print_cases.group_case(), messages[:3], False)
        for reverse in (False, True):
            log = print_cases.GroupLog(print_cases.group_case(), messages, reverse)
            offsets = {}
            for event in print_cases.group_events():
                if event[0] == "reserve":
                    lane = event[1]
                    record = log.access(208, 4, 0x15, 0, 1, lane)
                    offsets[lane] = 212+16*record
                elif event[0] == "field":
                    _, lane, slot, word = event
                    log.access(offsets[lane]+4*slot, 4, 0x45, None, word, lane)
                else:
                    log.event(*event)
            self.assertEqual(offsets[16], 244 if reverse else 260)
            self.assertEqual(struct.unpack("<17I", log.complete()),
                             (4, 1, 31, 496, 496, 67, 2, 0, 0, 119, 120, 120, 0, 119, 120, 120, 0))

    def test_black_scholes_prices_and_precise_replay(self):
        case = pricing.black_case()
        x, k, t = [case["bufs"][key]["f32"] for key in "xkt"]
        volatility = case["params"][6]["f32"]
        for i, call in enumerate(case["check"]["f32"]):
            put = case["check_buffers"]["p"]["f32"][i]
            self.assertEqual(call-put, x[i]-k[i])
            width = volatility*math.sqrt(t[i])
            d1 = math.log(x[i]/k[i])/width+width/2
            cdf = lambda v: math.erfc(-v/math.sqrt(2))/2
            self.assertAlmostEqual(call, x[i]*cdf(d1)-k[i]*cdf(d1-width), delta=2e-6)
        failed = json.loads((hardware.RESULTS/"h86-strict-mismatch.json").read_text())
        self.assertFalse(guarded.valid_live(failed["live"], hardware.ITERS))
        pin, = hardware.records(hardware.manifest("h86a"))
        for field in ("ptx_sha256", "case_sha256", "expected_sha256"):
            self.assertEqual(pin[field], failed["preflight"][field])
        self.assertEqual(guarded.fp_policy(pricing.BLACK), "strict-exp2")
        self.assertEqual(pin["native"]["fp"], "strict-exp2")
        self.assertEqual(failed["preflight"]["native"]["trace"]["exp2"], 6)
        self.assertNotIn("exp2", pin["native"]["trace"])

    def test_binomial_price_and_exchange_boundaries(self):
        case = pricing.binomial_case()
        value, *unused = case["check_globals"]["d_CallValue"]["f32"]
        self.assertAlmostEqual(value, 2*(2047/2048)**2048, delta=1e-6)
        self.assertFalse(any(unused))
        tree = pricing.Binomial(case)
        self.assertRaises(ValueError, tree.access, 0, 0, 0, tree.values[0])
        for offset in range(0, 20, 4):
            tree.load(0, offset)
        self.assertRaises(ValueError, tree.load, 0, 4)
        self.assertRaises(ValueError, tree.load, 1, 20)
        tree.access(0, 0, 512, tree.values[0])
        self.assertRaises(ValueError, tree.access, 0, 0, 0, tree.values[1])
        tree.access(0, 0, 0, tree.values[0])
        self.assertRaises(ValueError, tree.access, 1, 0, 0, None)
        tree.access(1, 0, 4, None)
        self.assertRaises(ValueError, tree.store, 4095, 0, 0, tree.values[-1])
        self.assertRaises(ValueError, tree.store, 4096, 1, 0, tree.values[-1])
        self.assertRaises(ValueError, tree.store, 4096, 0, 4, tree.values[-1])
        self.assertRaises(ValueError, tree.finish)

    def test_jacobi_expected_values_from_matrix_and_residual(self):
        for name in (jacobi.FINAL, jacobi.UPDATE):
            case = jacobi.case(name)
            inputs, expected = silicon.dynamic_layout(case)
            x = struct.unpack("<512d", inputs["x"])
            if name == jacobi.FINAL:
                corrections = [v-1 for v in x]
            else:
                a = struct.unpack("<4096f", inputs["a"])
                b = struct.unpack("<8d", inputs["b"])
                corrections = []
                for i, rhs in enumerate(b):
                    row = a[512*i:512*(i+1)]
                    residual = rhs-math.fsum(v*w for v, w in zip(row, x, strict=True))
                    corrections.append(residual/row[i])
                y = [x[i]+v for i, v in enumerate(corrections)]
                self.assertEqual(case["check_buffers"]["y"], jacobi.doubles(y))
            self.assertLess(min(corrections), 0)
            self.assertGreater(max(corrections), 0)
            initial, = struct.unpack("<d", inputs["z"])
            self.assertEqual(expected, struct.pack("<d", initial+math.fsum(map(abs, corrections))))

    def test_jacobi_lock_is_private_and_requires_fences(self):
        case = jacobi.case(jacobi.FINAL)
        self.assertRaises(ValueError, jacobi.Replay, jacobi.FINAL, dict(case, block=[64, 1, 1]), 5376)
        for lane, address, kind, value in ((1, 5372, 2, 1), (0, 5368, 2, 1), (0, 5372, 0, 1), (0, 5372, 2, 0)):
            replay = jacobi.Replay(jacobi.FINAL, case, 5376)
            replay.pending = jacobi.add(1, "z", 0)
            self.assertRaises(ValueError, replay.exchange, 1, lane, address, kind, value)
        replay = jacobi.Replay(jacobi.FINAL, case, 5376)
        replay.pending = jacobi.add(1, "z", 0)
        self.assertEqual(replay.exchange(1, 0, 5372, 2, 1), 0)
        self.assertRaises(ValueError, replay.exchange, 1, 0, 5372, 2, 1)
        self.assertRaises(ValueError, replay.finish)
        self.assertRaisesRegex(ValueError, "device", replay.event, 1, "z", 0, 0, False)

    def test_compaction_rejects_bad_width_conflicts_and_missing_exchanges(self):
        scratch = eigen.Compaction(True)
        self.assertRaisesRegex(ValueError, "width", scratch.shared, 0, 0, 4104, 4, 1, False)
        self.assertRaisesRegex(ValueError, "uninitialized", scratch.shared, 0, 0, 0, 4, None, False)
        scratch.shared(1, 0, 4104, 2, 0x10003, False)
        self.assertRaisesRegex(ValueError, "conflict", scratch.shared, 1, 1, 4104, 2, None, False)
        for lane in (0, 1):
            self.assertEqual(scratch.shared(2, lane, 4104, 2, None, False), 3)
        self.assertRaisesRegex(ValueError, "conflict", scratch.shared, 2, 1, 4104, 2, 0, False)
        scratch.shared(1, 0, 7188, 4, 1, False)
        scratch.shared(2, 0, 7188, 4, 0, True)
        self.assertRaisesRegex(ValueError, "exchange", scratch.shared, 2, 0, 7188, 4, 0, True)
        self.assertRaisesRegex(ValueError, "unfenced", scratch.shared, 2, 1, 7188, 4, None, False)
        scratch.accesses = [187, 137]
        for events in scratch.global_events:
            list(events)
        self.assertRaisesRegex(ValueError, "incomplete", scratch.finish, dict(shared_fences=43, barriers=43))

    def test_partition_abi_and_singleton_ownership(self):
        case = eigen.partition()
        memory, ranges, expected = silicon.arena(case)
        data = struct.pack("<QQIffIIf11Q", ranges["a"][0], ranges["b"][0]+4,
                           4, 1., 5., 0, 4, 0.0001, *(ranges[k][0] for k in eigen.LISTS))
        base = ((len(memory)+12+255) & ~255)+256
        abi = dict(module_arena=True, param_hex=data.hex(), scratch_stride=0,
                   cta_stride=0, arena_bytes=base+128)
        args = eigen.PartitionArgs(abi, ranges, len(memory))
        self.assertEqual(args.read(0, 0, base), ranges["a"][0])
        self.assertRaises(ValueError, args.read, 0, 1, base+4)
        self.assertRaises(ValueError, eigen.PartitionArgs, dict(abi, param_hex=data[4:].hex()), ranges, len(memory))
        for key in ("a", "b", "multi_l", "multi_r", "multi_lo", "multi_hi"):
            region = slice(*ranges[key])
            self.assertEqual(memory[region], expected[region])
        roots = case["bufs"]["a"]["f32"]
        checks = case["check_buffers"]
        ranks = checks["single_pos"]["u32"]
        self.assertEqual(sorted(ranks), [1, 2, 3, 4])
        for i, rank in enumerate(ranks):
            lo, hi = (checks[key]["f32"][i] for key in ("single_l", "single_r"))
            self.assertEqual([x for x in roots if lo < x < hi], [roots[rank-1]])

    def test_multi_interval_roots_and_ranks(self):
        case = eigen.multi()
        a, d = case["bufs"]["a"]["f32"]
        b = case["bufs"]["b"]["f32"][1]
        x, y = case["check"]["f32"]
        self.assertLess(x, y)
        self.assertEqual((x+y, x*y), (a+d, a*d-b*b))
        self.assertEqual(case["check_buffers"]["w"]["u32"], [1, 2])

    def test_eigenvalue_offsets_and_characteristic_polynomial(self):
        case = eigen.one()
        ranges = silicon.arena(case)[1]
        tag, value = next(iter(case["params"][1].items()))
        self.assertEqual(silicon.buffer_address(tag, value, ranges, None), ranges["b"][0]+4)
        self.assertEqual(silicon.buffer_address(tag, value, ranges, (256, 4096)), ranges["b"][0]+260)
        for arg in (["b", 8], ["b", -1], ["b", True], ["b", 0.25], ["missing", 0], ["b"]):
            self.assertRaises(ValueError, silicon.buffer_address, "buf_at", arg, ranges, None)
        a, d = case["bufs"]["a"]["f32"]
        b = case["bufs"]["b"]["f32"][1]
        x, y = case["check"]["f32"]
        self.assertLess(x, y)
        self.assertEqual(x+y, a+d)
        self.assertEqual(x*y, a*d-b*b)

    def test_pair_force_and_velocity_writes_in_both_precisions(self):
        for bits in (32, 64):
            case = nbody.case(bits)
            fmt = "<8f" if bits == 32 else "<8d"
            _, ranges, expected = silicon.arena(case)
            self.assertEqual(struct.unpack_from(fmt, expected, ranges["z"][0]),
                             (0.3125, -0.4375, 0.0625, 2., 0.96875, 1.21875, 1.46875, 4.))
            self.assertEqual(struct.unpack_from(fmt, expected, ranges["v"][0]),
                             (0.625, -0.875, 0.125, 7., -0.0625, 0.4375, 0.9375, 8.))
            for lane in (0, 1):
                for key, phase, off, store in nbody.events(bits, lane):
                    if store is not None:
                        self.assertEqual(off//(bits//2), lane)
                        self.assertEqual(phase, 0 if key == "shared" else 2)

    def test_direction_table_and_unsigned_endpoint(self):
        case = quasirandom.generate_case()
        table = case["constants"]["c_Table"]["u32"]
        self.assertEqual(len(table), 93)
        self.assertEqual(table[:31], [1 << i for i in reversed(range(31))])
        self.assertEqual(table[31:35], [0x40000000, 0x60000000, 0x50000000, 0x78000000])
        self.assertEqual(table[62:65], [0x60000000, 0x48000000, 0x38000000])
        boundary = quasirandom.generate_case(0x7fffffe0)["check"]["f32"]
        self.assertEqual([boundary[31], boundary[63]], [1., 1.])

    def test_inverse_quantiles_require_nonzero_input_and_central_region(self):
        case = quasirandom.inverse_case()
        self.assertTrue(case["buffer_guards"])
        self.assertGreater(silicon.arena(case)[1]["x"][0], 0)
        quantiles = case["check"]["f32"]
        self.assertEqual(quantiles, sorted(quantiles))
        self.assertEqual(quantiles, [-x for x in reversed(quantiles)])
        self.assertRaises(ValueError, quasirandom.central_quantile, 0)
        self.assertRaises(ValueError, quasirandom.central_quantile, 0xffffffff)

    def test_xorwow_initialization_owns_each_record_and_preserves_padding(self):
        case = monte_carlo.init_case()
        self.assertEqual(case["check"]["u32"][:6], [
            3912863488, 379486205, 450422541, 4171507460, 3705206908, 261812737])
        words = case["bufs"]["z"]["u32"].copy()
        for lane in (0, 1):
            matrix = []
            for op, off, value in monte_carlo.init_events(lane):
                if op == "matrix":
                    matrix.append(off)
                    continue
                self.assertEqual(off//48, lane)
                self.assertNotEqual(off%48, 36)
                if op == "load":
                    self.assertEqual(words[off//4], value)
                else:
                    words[off//4] = value
            self.assertEqual(len(matrix), 420*lane)
            self.assertEqual(matrix, sorted(set(matrix)))
        self.assertEqual(words, case["check"]["u32"])
        self.assertRaises(ValueError, monte_carlo.verify_subsequence, b"")
        self.assertRaises(ValueError, monte_carlo.verify_subsequence,
                          b"precalc_xorwow_matrix[102400] = {" + b"0,"*102399 + b"0}")

    def test_xorwow_estimators_reduce_actual_hit_counts(self):
        for bits, totals in [(32, (20, 23)), (64, (19, 20))]:
            for n, result in zip((21, 24), totals, strict=True):
                case = monte_carlo.estimate_case(bits, n)
                self.assertEqual(case["check"]["u32"], [result])
            for lane in range(8):
                events = list(monte_carlo.estimate_events(bits, lane))
                self.assertEqual(events[:6], [("x", 0, lane*48+4*i, None) for i in range(6)])
                self.assertEqual([e for e in events if e[0] == "z"],
                                 [] if lane else [("z", 4, 0, totals[1])])

    def test_split_tile_producers_and_consumers(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h78a")
        self.assertRaises(ValueError, silicon.dynamic_layout, dict(case, split_barrier="partial"))
        words = Counter()
        for lane in range(256):
            events = list(silicon.split_tile_events(lane))
            self.assertEqual(events.pop(), (3, "z", lane*4, True))
            self.assertEqual(len(events), 48 if lane % 16 < 4 else 32)
            for phase, key, off, store in events:
                if key == "shared":
                    self.assertEqual(phase, 1 if store else 2)
                    words[store, off] += 1
        self.assertEqual(words, Counter({(write, off): 1 if write else 16
                                        for write in (False, True) for off in range(16, 2064, 4)}))

    def test_cache_counter_loop_updates_only_three_words(self):
        (_, _, _, case, access), = hardware.fixtures(hardware.HERE, "h68a")
        self.assertEqual(case["grid"], [2, 1, 1])
        self.assertEqual(case["block"], [1, 1, 1])
        self.assertEqual(access.warp_repeats, [[93, 93, 0, 0, 2], [0, 0, 93, 93, 2]])
        even, odd = list(range(11, 28)), list(range(21, 40))
        # The third random value sets the sign bit. The signed difference
        # wraps before abs, so its index differs from an unsigned distance.
        for random in (270369, 67634689, 2647435461):
            even[0] *= 2
            source = abs(silicon.signed((1-random) & 0xffffffff)) % 19
            odd[random % 19] += odd[source]
        self.assertEqual(even, case["check"]["u32"])
        self.assertEqual(odd, case["check_buffers"]["w"]["u32"])
        self.assertEqual([i for i, v in enumerate(odd) if v != i+21], [9, 18])

    def test_box_callback_rejects_bad_frame_and_function_accesses(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h65a")
        mem, ranges, _ = silicon.arena(case)
        params = struct.pack("<Q5H2xfI4xQQ", 1280, 4, 1, 12, 4, 2, 1, 1, 0, 512)
        abi = dict(module_arena=True, cta_stride=0, scratch_stride=5916, arena_bytes=8220,
                   param_hex=params.hex())
        tile = spill.SobelTile(abi, case, ranges, len(mem))
        self.assertRaises(ValueError, spill.SobelTile, dict(abi, scratch_stride=5912), case, ranges, len(mem))
        counts = Counter()
        self.assertRaises(ValueError, tile.memory, 1, 2304, 4, None, counts)
        self.assertRaises(ValueError, tile.memory, 1, 8220, 4, 123, counts)
        self.assertRaises(ValueError, tile.memory, 1, 2048, 4, 0, counts)
        tile.memory(1, 2304, 4, 0x12345678, counts)
        self.assertEqual(tile.memory(2, 2305, 1, None, counts), 0x56)
        self.assertEqual(tile.memory(2, 24, 4, None, counts), 2)
        self.assertEqual(tile.memory(2, 28, 4, None, counts), 0)
        self.assertRaises(ValueError, tile.memory, 2, 0, 4, 1, counts)
        self.assertRaises(ValueError, tile.finish, counts)

    def test_threshold_callback_uses_checked_table_and_clamped_pixels(self):
        (_, _, _, case, _), = hardware.fixtures(hardware.HERE, "h64a")
        _, output = silicon.dynamic_layout(case)
        self.assertEqual((output.count(255), output.count(0)), (100, 28))
        self.assertEqual(list(silicon.sobel_fetches(0, 0))[3::7], [16, 16, 32, 16, 16, 32, 528, 528, 544])
        self.assertRaises(ValueError, hardware.reference.layout, case)
        case["globals"]["blockFunction_table"]["u32"][0] = 2
        self.assertRaises(ValueError, silicon.dynamic_layout, case)

    def test_multiply_zero_sign_matches_g13x(self):
        negative = 0x80000000
        one = 0x3f800000
        for zero in (0, negative):
            for factor in (one, one | negative):
                sign = (zero ^ factor) & negative
                self.assertEqual(silicon.alu(0x1a, 0, zero, factor), sign)
                self.assertEqual(silicon.alu(0x1a, 0, factor, zero), sign)
                self.assertEqual(silicon.alu(0x3a, 0, zero, factor, 0), 0)

    def test_inline_constant_and_shifted_add(self):
        for hexbytes, pair, expected in [
            ("0e05421600000000", (1, -2), 8),
            ("0e050020e4000000", (-1, 1), 14),
        ]:
            op, shift, _, args, _ = silicon.decode(bytes.fromhex(hexbytes+"38008800"), 2, 5)[0]
            self.assertEqual(args, pair)
            self.assertEqual(silicon.alu(op, shift, *(7 if a == 1 else -1-a for a in args)), expected)

    def test_changed_last_case_stops_before_first_submission(self):
        self.pins[-1]["bindings_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            list(hardware.run_live(self.jobs, "double"))
        for _, job in self.jobs:
            job.dispatch.assert_not_called()

    @patch("hardware.subprocess.check_output", side_effect=[b"Mac13,2", b"26B131"])
    def test_failed_dispatch_stops_all_remaining_cases(self, _host):
        self.jobs[0][1].dispatch.side_effect = ValueError("device mismatch")
        with self.assertRaisesRegex(ValueError, "device mismatch"):
            list(hardware.run_live(self.jobs, None))
        for _, job in self.jobs[1:]:
            job.dispatch.assert_not_called()

    def test_rejects_recovery_and_guard_failures(self):
        status = hardware.records(hardware.RESULTS/"n07-repeat.jsonl")[0]["native"]["live"]
        self.assertTrue(guarded.valid_live(status, 128))
        for key, value in [("guards", False), ("rc_delta", 1), ("iters", 127),
                           ("mismatches", 1), ("live_ulp", 1)]:
            self.assertFalse(guarded.valid_live(dict(status, **{key: value}), 128))

    def test_option_moments_reduce_per_warp_before_the_final_merge(self):
        state, expected = silicon.dynamic_layout(pricing.price_case())
        spot, strike, drift, vol = struct.unpack("<4f", state["option"])
        self.assertEqual(vol, 0)
        payoff = max(0, spot*math.exp(drift)-strike)
        self.assertEqual(expected, struct.pack("<ff", 256*payoff, 256*payoff**2))
        for lane in range(256):
            events = list(pricing.price_events(lane))
            self.assertEqual(events.count("warp"), 5)
            self.assertEqual(events.count("block"), 3)
            merge = events[events.index("block", events.index("warp"))+1:-1]
            self.assertEqual(len(merge), 18 if lane == 0 else 0)
            if lane == 0:
                self.assertEqual([offset for _, offset, _ in merge[:-2:2]], list(range(0, 1024, 128)))

    def test_single_lane_atomics_wrap_and_retry_only_after_a_miss(self):
        _, _, _, case, _ = next(hardware.fixtures(hardware.HERE, "h74a"))
        state = [0]*10
        attempts = Counter()
        for word, kind, *args in silicon.private_atomic_events():
            attempts[word] += 1
            if word in (4, 5) and args[-1]:
                self.assertEqual(state[word], args[-1])
            state[word] = silicon.atomic_result(kind, state[word], *args)
        self.assertEqual([attempts[i] for i in range(10)], [50]*4+[97, 99]+[50]*4)
        self.assertEqual(state, case["check"]["u32"])

    def test_asian_paths_keep_lane_state_private_and_write_each_time_step(self):
        for group, fmt in [("h73a", "f"), ("h73b", "d")]:
            _, _, _, case, _ = next(hardware.fixtures(hardware.HERE, group))
            size = struct.calcsize("<"+fmt)
            buffers, expected = silicon.dynamic_layout(case)
            self.assertFalse(any(buffers["rng"]+buffers["option"]))
            self.assertEqual(expected, struct.pack("<"+fmt, 1.0)*6)
            for lane in range(2):
                trace = list(pricing.path_events(size, lane))
                self.assertEqual({off//48 for key, off, _ in trace if key == "rng"}, {lane})
                self.assertEqual([off for key, off, _ in trace if key == "z"],
                                 [off for off in range(0, len(expected), 4) if off//size % 2 == lane])

    def test_payoff_reduction_tracks_each_path_and_shared_round(self):
        for group, fmt in [("h72a", "f"), ("h72b", "d")]:
            _, _, _, case, access = next(hardware.fixtures(hardware.HERE, group))
            buffers, expected = silicon.dynamic_layout(case)
            size = struct.calcsize("<"+fmt)
            spot, strike = struct.unpack_from("<2"+fmt, buffers["option"])
            paths = struct.unpack("<40"+fmt, buffers["prices"])
            values = [max(0, spot*math.fsum(paths[i::8])/5-strike) for i in range(8)]
            self.assertEqual(expected, struct.pack("<"+fmt, sum(values)))
            self.assertEqual(access.shared_bytes, size*8)
            for lane, value in enumerate(values):
                trace = list(pricing.payoff_events(size, lane))
                partial = [word for space, phase, _, word in trace if space == "shared" and phase == 0]
                self.assertEqual(struct.pack(f"<{len(partial)}I", *partial), struct.pack("<"+fmt, value))
                self.assertEqual(sum(event[0] == "z" for event in trace), 0 if lane else size//4)

    def test_h02_stores_cover_active_words_and_preserve_order(self):
        cases = list(hardware.fixtures(hardware.HERE))
        for pin, (_, _, _, case, access) in zip(self.pins, cases, strict=True):
            self.assertEqual(pin["native"]["trace"]["store"], access.active_words or
                             len(hardware.reference.layout(case)[1])//4)
        self.assertRaises(ValueError, hardware.check_pins, self.pins[:-1])
        self.assertRaises(ValueError, hardware.check_pins, self.pins[::-1])

    def test_cohorts_match_independent_inputs_and_recompute_every_increment(self):
        self.assertEqual(list(hardware.COHORTS), sorted(hardware.COHORTS))
        previous = 9
        timed = dict.fromkeys((f"h{i:02}" for i in range(3, 96)), 0)
        for cohort in hardware.COHORTS:
            with self.subTest(cohort=cohort):
                pins = hardware.records(hardware.manifest(cohort))
                cases = hardware.fixtures(hardware.HERE, cohort)
                for pin, (label, name, path, case, access) in zip(pins, cases, strict=True):
                    self.assertEqual((pin["label"], pin["entry"], pin["file"]), (label, name, path.name))
                    self.assertEqual(pin["case_sha256"], hardware.digest(hardware.encode(case)))
                    self.assertEqual(pin["expected_sha256"], hardware.digest(silicon.dynamic_layout(case)[1]))
                    self.assertEqual(silicon.Access(**pin["access"]), access)
                    self.assertEqual(hardware.manifest_access(access), pin["access"])
                rows = hardware.records(hardware.RESULTS/f"{cohort}-live.jsonl")
                summary = hardware.summarize(rows, cohort)
                expected = json.loads((hardware.RESULTS/f"{cohort}-coverage.json").read_text())
                self.assertEqual(summary, expected)
                self.assertEqual(summary["before"], previous)
                gain = 0 if cohort in ("h46a", "h46b") else len(pins)
                self.assertEqual(summary["after"], previous+gain)
                previous = summary["after"]
                if cohort[:3] in timed:
                    timed[cohort[:3]] += summary["timed_replays"]
        self.assertEqual(previous, 634)
        self.assertEqual(timed, {"h03": 1536, "h04": 2048, "h05": 1024,
                                 "h06": 3200, "h07": 832, "h08": 704, "h09": 352,
                                 "h10": 288, "h11": 640, "h12": 192, "h13": 192,
                                 "h14": 288, "h15": 384, "h16": 320, "h17": 192,
                                 "h18": 0, "h19": 192, "h20": 448, "h21": 128, "h22": 416,
                                 "h23": 256, "h24": 192, "h25": 128, "h26": 96,
                                 "h27": 160, "h28": 128, "h29": 64, "h30": 128, "h31": 192,
                                 "h32": 32, "h33": 128, "h34": 128,
                                 "h35": 128, "h36": 64, "h37": 96, "h38": 96,
                                 "h39": 96, "h40": 64, "h41": 128, "h42": 64,
                                 "h43": 128, "h44": 128, "h45": 32, "h46": 128, "h47": 64, "h48": 160,
                                 "h49": 64, "h50": 128, "h51": 96, "h52": 128, "h53": 64,
                                 "h54": 64, "h55": 64, "h56": 64, "h57": 64, "h58": 96,
                                 "h59": 32, "h60": 64, "h61": 96, "h62": 160, "h63": 32,
                                 "h64": 32, "h65": 32, "h66": 192, "h67": 64, "h68": 32,
                                 "h69": 352, "h70": 96, "h71": 64, "h72": 64, "h73": 64, "h74": 32, "h75": 32, "h76": 32, "h77": 32, "h78": 32,
                                 "h79": 96, "h80": 64, "h81": 64, "h82": 64, "h83": 64, "h84": 64, "h85": 64,
                                 "h86": 32, "h87": 32, "h88": 32, "h89": 32, "h90": 32, "h91": 96, "h92": 64, "h93": 32, "h94": 32, "h95": 288})

    def test_cycle_removal_has_one_writer_per_pair(self):
        (_, _, _, case, access), = hardware.fixtures(hardware.HERE, "h32a")
        links = case["bufs"]["z"]["u32"]
        self.assertEqual(case["grid"], [1, 1, 1])
        self.assertEqual(case["block"], [32, 1, 1])
        self.assertEqual(sorted(links[:32]), list(range(32, 64)))
        self.assertEqual(sorted(links[32:]), list(range(32)))
        expected = links.copy()
        for i, peer in enumerate(links[:32]):
            if links[peer] == i:
                expected[i] = i
        self.assertEqual(expected, case["check"]["u32"])
        writes = silicon.output_bytes({"z": (0, 256)}, access, None)
        self.assertEqual(writes, {4*i+b for i in range(64) if expected[i] != links[i] for b in range(4)})
        pin, = hardware.records(hardware.manifest("h32a"))
        trace = pin["native"]["trace"]
        self.assertEqual((trace["load"], trace["store"]), (64, 16))

    def test_pi_reductions_cover_each_pair_once_in_grid_stride_order(self):
        for group in ("h30a", "h30b"):
            cases = hardware.fixtures(hardware.HERE, group)
            for pin, (_, name, _, case, _) in zip(hardware.records(hardware.manifest(group)), cases, strict=True):
                buffers, expected = hardware.reference.layout(case)
                coords = struct.unpack("<768d" if "IdE" in name else "<768f", buffers["x"])
                hits = [math.hypot(x, y) < 1 for x, y in zip(coords[:384], coords[384:], strict=True)]
                counts = tuple(sum(hits[j*64+i] for j in range(block, 6, 2) for i in range(64))
                               for block in (0, 1))
                self.assertEqual(counts, (158, 155))
                self.assertEqual(struct.unpack("<II", expected), counts)
                trace = pin["native"]["trace"]
                self.assertEqual(trace["load"]*4, len(buffers["x"]))
                self.assertEqual((trace["barriers"], trace["backedges"], trace["store"]), (14, 28, 2))

    def test_box_filters_agree_across_memory_paths_and_clamp_rgba_edges(self):
        def outputs(group):
            return [hardware.reference.layout(case) for _, _, _, case, _ in hardware.fixtures(hardware.HERE, group)]

        direct, texture = outputs("h31a"), outputs("h31b")
        self.assertNotEqual(direct[0][1], direct[1][1])
        for (_, a), (_, b) in zip(direct, texture, strict=True):
            self.assertEqual(a, b)
        for axis, (buffers, expected) in zip("xy", outputs("h31c"), strict=True):
            image = buffers["x"]
            if axis == "x":
                channels = struct.unpack_from("<4096f", image, 16)
            else:
                channels = [v/255 for v in image]
            for y in range(32):
                for x in range(32):
                    i = y*32+x
                    pos, stride = (x, 1) if axis == "x" else (y, 32)
                    left = i-stride if pos else i
                    right = i+stride if pos < 31 else i
                    pixel = bytes(int(sum(channels[j*4+c] for j in (left, i, right))*85) for c in range(4))
                    self.assertEqual(expected[4*i:4*i+4], pixel)

    def test_find_reductions_preserve_padding_and_carry_the_index(self):
        for group in ("h23b", "h23c", "h23d"):
            for _, _, _, case, access in hardware.fixtures(hardware.HERE, group):
                inputs, result = hardware.reference.layout(case)
                self.assertEqual(struct.unpack("<B7xQ", result), (1, 0xffffff80+233))
                self.assertEqual(inputs["z"][1:8], result[1:8])
                self.assertTrue(access.read_once)
                ranges = {"z": (64, 80), "w": (0, 16)}
                self.assertEqual(silicon.output_bytes(ranges, access, None), {64, *range(72, 80)})
                paired = silicon.Access(read_once=True, write_masks=dict.fromkeys("zw", "1"*16))
                self.assertRaises(ValueError, silicon.output_bytes, ranges, paired, None)

    def test_histograms_publish_only_eight_bins_with_carry(self):
        for group in ("h24a", "h24b", "h24c"):
            cases = hardware.fixtures(hardware.HERE, group)
            for pin, (_, _, _, case, _) in zip(hardware.records(hardware.manifest(group)), cases, strict=True):
                trace = pin["native"]["trace"]
                self.assertEqual((trace["load"], trace["shared_adds"], trace["barriers"]), (2048, 8192, 4))
                for event in ("bin_reads", "store", "lock_exchanges", "device_fences"):
                    self.assertEqual(trace[event], 16)
                bins = struct.unpack("<1024Q", hardware.reference.layout(case)[1])
                for i in range(0, 1024, 256):
                    counts = [v-0xffffff00 for v in bins[i:i+256]]
                    self.assertEqual(sum(counts), 2048)
                    self.assertEqual([j for j, v in enumerate(counts) if v], [5, 133])
                    self.assertGreaterEqual(min(counts[5], counts[133]), 256)

    def test_merge_warp_counts_and_pair_order(self):
        for group in ("h25a", "h25b"):
            cases = hardware.fixtures(hardware.HERE, group)
            for pin, (_, _, _, case, access) in zip(hardware.records(hardware.manifest(group)), cases, strict=True):
                trace = pin["native"]["trace"]
                self.assertEqual(len(access.warp_repeats), 8*case["grid"][0])
                self.assertEqual(sum(map(sum, access.warp_repeats)), trace["backedges"])
                self.assertEqual(trace.get("zeroed_words", 0), 8456 if group == "h25b" else 0)
                data, result = hardware.reference.layout(case)
                words = [struct.unpack(f"<{len(result)//8}I", data[key]) for key in ("x", "y")]
                self.assertEqual(list(struct.iter_unpack("<II", result)), sorted(zip(*words)))

    def test_invalidate_loops_only_overwrites_internal_edges(self):
        _, _, _, case, access = next(hardware.fixtures(hardware.HERE, "h26a"))
        inputs, output = hardware.reference.layout(case)
        x, labels, z = (struct.unpack("<32I", inputs[key]) for key in "xyz")
        changed = silicon.output_bytes({"z": (0, 128)}, access, None)
        for i, (word,) in enumerate(struct.iter_unpack("<I", output)):
            internal = i < 29 and labels[x[i]] == labels[z[i]]
            self.assertEqual(word, 0xffffffff if internal else z[i])
            self.assertEqual(4*i in changed, internal)
        self.assertEqual(len(changed), 60)

    def test_scan_loop_counts_and_barriers(self):
        for group, stats in (("h26b", (58, 29, 10, 4)), ("h26c", (64, 64, 2, 166))):
            pin, = hardware.records(hardware.manifest(group))
            trace = pin["native"]["trace"]
            self.assertEqual(tuple(trace[k] for k in ("load", "store", "barriers", "backedges")), stats)
            if group == "h26c":
                self.assertEqual(trace["inactive_broadcasts"], 60)

    def test_sweeps_check_every_output_and_no_predecessors(self):
        for group in ("h27a", "h27b", "h27c"):
            cases = hardware.fixtures(hardware.HERE, group)
            for pin, (_, _, _, case, _) in zip(hardware.records(hardware.manifest(group)), cases, strict=True):
                buffers, primary = hardware.reference.layout(case)
                aux = {k: hardware.reference.pack(spec) for k, spec in case["check_buffers"].items()}
                trace = pin["native"]["trace"]
                self.assertEqual(trace["store"]*4, len(primary)+sum(map(len, aux.values())))
                self.assertEqual(trace["unique_inputs"]*4, sum(len(buffers[k]) for k in ("x", "y", "keys")
                                                               if k in buffers))
                if "count" in aux:
                    self.assertEqual(int.from_bytes(aux["count"], "little"), len(primary)//4)
                else:
                    self.assertEqual(len(aux["w"]), len(primary))
                for key in aux:
                    self.assertNotEqual(aux[key], buffers[key])
                    invalid = dict(case, check_buffers={key: {"zeros": 0}})
                    self.assertRaises(ValueError, silicon.arena, invalid)

    def test_radix_sweeps_publish_one_ticket_and_stable_order(self):
        for group in ("h28a", "h28b", "h28c", "h29a", "h29b"):
            cases = hardware.fixtures(hardware.HERE, group)
            for pin, (_, _, _, case, access) in zip(hardware.records(hardware.manifest(group)), cases, strict=True):
                trace = pin["native"]["trace"]
                self.assertEqual((trace["atomic"], trace["published_bins"], trace["vote_lanes"]), (1, 256, 384))
                checks = case["check_buffers"]
                keys = case["bufs"]["x"]["u32"]
                ranks = [[] for _ in range(256)]
                for i, key in enumerate(keys):
                    digit = key & 255
                    if case["params"][9]["u32"]:
                        digit = 255-(key >> 24) if key >> 31 else 128+(key >> 24)
                    ranks[digit].append(i)
                order = [i for bucket in ranks for i in bucket]
                self.assertEqual(checks["look"]["u32"], [0x80000000+len(b) for b in ranks])
                self.assertEqual(case["check"]["u32"], [keys[i] for i in order])
                self.assertEqual(trace["rank_items"], len(keys))
                if access.radix_frame:
                    self.assertEqual(trace["frame_peak"], access.radix_frame)
                    self.assertEqual((trace["tile_peak"], trace["device_fences"]), (34304, 152))
                else:
                    self.assertEqual(checks["w"]["u32"], [100+i for i in order])

    def test_device_messages_are_distinct_and_conditions_are_stored(self):
        messages = set()
        for cohort in ("h22a", "h22b", "h22c", "h22d"):
            for pin in hardware.records(hardware.manifest(cohort)):
                trace = pin["native"]["trace"]
                self.assertEqual(pin["block"], [1, 1, 1])
                self.assertEqual(len(trace["record_sha256"]), 64)
                messages.add(trace["message_sha256"])
                expected = 0 if cohort != "h22c" else 2 if "counter" in pin["label"] else 1
                self.assertEqual(trace.get("store", 0), expected)
        self.assertEqual(len(messages), 13)

    def test_exact_loop_counts_and_argument_coverage(self):
        for group in ("h21a", "h21b", "h21c"):
            for pin in hardware.records(hardware.manifest(group)):
                trace = pin["native"]["trace"]
                warps = 8 if group == "h21b" else 1
                self.assertEqual(trace["backedges"], warps*sum(pin["access"]["loop_repeats"]))
                if group == "h21c":
                    self.assertEqual(trace["param_loads"], pin["access"]["param_words"]+2)
                    self.assertEqual(trace["param_loads"]+trace.get("constant_reads", 0), 8002)
                elif group == "h21b":
                    self.assertEqual((trace["barriers"], trace["shared_high_water"]), (24, 4608))
                else:
                    self.assertEqual((trace["load"], trace["store"]), (384, 128))

    def test_surface_payload_and_image_module_identity(self):
        for pin in hardware.records(hardware.manifest("h20e")):
            trace = pin["native"]["trace"]
            self.assertEqual(trace["header_reads"], 32 if pin["label"] == "surface_write" else 64)
            self.assertEqual(trace["store"], 8)
            self.assertEqual(trace["load"]-trace["header_reads"], 8)
        for group in ("h20c", "h20d"):
            first, second, _ = hardware.records(hardware.manifest(group))
            self.assertEqual(first["entry"], second["entry"])
            self.assertNotEqual(first["ptx_sha256"], second["ptx_sha256"])

    def test_radix_frames_and_tile_fences(self):
        for cohort in ("h19a", "h19b", "h19c", "h19d"):
            paired = cohort != "h19a"
            for pin in hardware.records(hardware.manifest(cohort)):
                trace = pin["native"]["trace"]
                self.assertEqual(trace["frame_peak"], pin["access"]["radix_frame"])
                self.assertEqual(trace["tile_peak"], 33836)
                self.assertEqual(trace["param_loads"], 3072 if paired else 2048)
                self.assertEqual(trace["barriers"], 55 if paired else 42)
                self.assertEqual(trace["device_fences"], 8*trace["barriers"])
                self.assertEqual(trace["load"], 9728 if paired else 521)
                self.assertEqual(trace["store"], trace["load"])

    def test_isolated_atomics_and_histogram_counts(self):
        for pin in hardware.records(hardware.manifest("h10b")):
            trace = pin["native"]["trace"]
            increments = pin["label"].startswith("increment")
            self.assertEqual(trace["atomic"], 10)
            self.assertEqual(trace["sc_exchanges"], 10 if increments else 20)
            self.assertEqual(trace["device_fences"], 3 if increments else 6)
        for cohort, bins in (("h10c", 256), ("h13a", 64)):
            [(_, _, _, case, _)] = hardware.fixtures(hardware.HERE, cohort)
            buffers, expected = hardware.reference.layout(case)
            counts = [0]*bins
            for value in buffers["x"]:
                counts[value*bins//256] += 1
            self.assertEqual(list(struct.unpack(f"<{bins}I", expected)), counts)
            [pin] = hardware.records(hardware.manifest(cohort))
            trace = pin["native"]["trace"]
            self.assertEqual(trace["shared_adds" if bins == 256 else "byte_stores"], len(buffers["x"]))

    def test_two_block_publication_counts_and_shared_initialization(self):
        for group in ("h11a", "h11b", "h11c"):
            for row in hardware.records(hardware.manifest(group)):
                trace = row["native"]["trace"]
                threads = row["block"][0]
                self.assertEqual(trace["arrival_orders"], 2)
                self.assertEqual(trace["device_fences"], 2*max(1, threads//32))
                self.assertEqual((trace["atomic"], trace["flags"], trace["resets"]), (3, 2, 1))
                self.assertEqual((trace["store"], trace["partial_reads"]), (3, 2))
                self.assertEqual(trace.get("zeroed_words", 0), 72 if threads < 32 else 0)

    def test_radix_scans_reset_each_tile_and_carry_across_words(self):
        for group in ("h12a", "h12b"):
            for _, _, _, case, _ in hardware.fixtures(hardware.HERE, group):
                buffers, expected = hardware.reference.layout(case)
                data = struct.unpack("<512Q", buffers["z"])
                sums = struct.unpack("<512Q", expected)
                self.assertNotEqual(data[0], data[256])
                self.assertGreater(sums[2], 0xffffffff)
                for i, value in enumerate(sums):
                    self.assertEqual(value, sum(data[i//256*256:i]))

    def test_segment_flags_cross_tile_boundary_and_cover_tail(self):
        for label, _, _, case, _ in hardware.fixtures(hardware.HERE, "h13b"):
            if label == "boundaries":
                continue
            x = case["bufs"]["x"]["u32"]
            flags = case["check"]["u32"]
            self.assertEqual(len(flags), 1509)
            self.assertEqual(flags[896], 0)
            self.assertEqual([i for i, f in enumerate(flags) if f],
                             [i for i in range(len(x)) if not i or x[i] != x[i-1]])

    def test_networks_permute_both_keys_and_original_positions(self):
        for group in ("h14b", "h14c"):
            for label, _, _, case, access in hardware.fixtures(hardware.HERE, group):
                keys = case["bufs"]["x"]["u32"]
                values = case["bufs"]["y"]["u32"]
                result = case["check"]["u32"]
                positions = case["bufs"]["w"]["u32"]
                self.assertCountEqual(zip(keys, values, strict=True), zip(result, positions, strict=True))
                self.assertEqual(access.write_masks, dict.fromkeys("zw", "1"*(4*len(result))))
                if label == "global_stage":
                    self.assertEqual(sum(a != b for a, b in zip(keys, result, strict=True)), 32)
                    self.assertTrue(all(result[i] < result[i+32] for i in range(32)))
                else:
                    width = 32 if label in ("odd_even", "bitonic") else 1024
                    for start in range(0, 1024, width):
                        self.assertEqual(result[start:start+width],
                                         sorted(keys[start:start+width], reverse=label == "descending"))

    def test_scan_by_key_preserves_slot_zero_and_copies_boundary_keys(self):
        for _, _, _, case, access in hardware.fixtures(hardware.HERE, "h15c"):
            buffers = case["bufs"]
            self.assertEqual(buffers["w"]["u32"], [444]+buffers["x"]["u32"][1::2])
            self.assertEqual(access.write_masks["w"], "0000"+"1"*144)
            self.assertEqual(case["check"]["u32"], [0]*32+[99]*37)

    def test_marker_policy_rejects_nonempty_ptx_before_invoking_cli(self):
        for body in (b"bar.sync 0; ret;", b"call other; ret;", b""):
            module = b".visible .entry marker() { "+body+b" }"
            with self.assertRaisesRegex(ValueError, "bare PTX return"):
                guarded.prepare(None, None, module, "marker", {}, silicon.Access(return_only=True))

    def test_single_tile_scans_cover_all_inputs_and_every_prefix(self):
        for group in ("h17a", "h17b", "h17c"):
            cases = hardware.fixtures(hardware.HERE, group)
            for pin, (_, _, _, case, _) in zip(hardware.records(hardware.manifest(group)), cases, strict=True):
                trace = pin["native"]["trace"]
                self.assertEqual((trace["unique_inputs"], trace["store"], trace["barriers"]), (1509, 1509, 4))
                fmt = "f32" if group == "h17c" else "u32"
                x = case["bufs"]["x"][fmt]
                y = case["check"][fmt]
                self.assertEqual(len(y), 1509)
                for i, value in enumerate(y):
                    if group == "h17a":
                        self.assertEqual(value, sum(x[:i+1]))
                    elif group == "h17b":
                        self.assertEqual(value, 13+sum(x[:i]))
                    else:
                        self.assertEqual(value, max(x[:i+1]))

    def test_radix_fixtures_check_sorted_keys_and_stable_positions_separately(self):
        cases = {}
        def capture(path, name, case):
            cases.setdefault((path.name, name), []).append(case)

        execution_cases.radix_sorts(execution_cases.workload(hardware.HERE, {}, capture))
        self.assertEqual(len(cases), 6)
        self.assertEqual(sum(map(len, cases.values())), 10)
        for group in cases.values():
            first = group[0]
            key_type, keys = next(iter(first["bufs"]["x"].items()))
            self.assertEqual(first["check"][key_type], sorted(keys))
            if len(group) == 1:
                self.assertEqual(len(keys), 521)
                continue
            self.assertEqual(len(keys), 4864)
            self.assertLess(len(set(keys)), len(keys))
            payload_type, values = next(iter(first["bufs"]["y"].items()))
            pairs = list(zip(first["check"][key_type], group[1]["check"][payload_type], strict=True))
            self.assertEqual(pairs, sorted(zip(keys, values, strict=True)))
            self.assertEqual(first["params"][3], {"buf": "w"})
            self.assertEqual(group[1]["params"][3], {"buf": "z"})

    def test_inventory_partitions_the_pinned_corpus(self):
        report = hardware.inventory()
        self.assertEqual(report, json.loads((hardware.RESULTS/"hardware-inventory.json").read_text()))
        seen = set()
        for stage in ("hardware", "simulation_only", "no_fixture"):
            pairs = {(file, name) for file, module in report["modules"].items() for name in module[stage]}
            self.assertEqual(len(pairs), report[stage])
            self.assertTrue(pairs.isdisjoint(seen))
            seen.update(pairs)
        self.assertEqual(len(seen), report["entries"])
        self.assertEqual(len(report["modules"]), 136)

    def test_graph_modules_are_distinct_and_passes_agree(self):
        capture = hardware.records(hardware.manifest("h08b"))[1:]
        explicit = hardware.records(hardware.manifest("h08c"))
        for a, b in zip(capture, explicit, strict=True):
            self.assertNotEqual(a["file"], b["file"])
            self.assertNotEqual(a["ptx_sha256"], b["ptx_sha256"])
            for key in ("entry", "case_sha256", "expected_sha256"):
                self.assertEqual(a[key], b[key])
        for cohort in ("h08b", "h08c", "h08d", "h08e", "h08f"):
            for row in hardware.records(hardware.manifest(cohort)):
                self.assertTrue(row["access"]["read_once"])
                trace = row["native"]["trace"]
                self.assertEqual(trace["shared_high_water"], row["access"]["shared_bytes"])
                self.assertGreaterEqual(trace["barriers"], row["grid"][0])
                if cohort in ("h08e", "h08f"):
                    n = row["block"][0]
                    self.assertEqual((trace["load"], trace["store"]), (2*n*n, n*n))

    def test_paired_stores_cover_both_independently_checked_arrays(self):
        pins = hardware.records(hardware.manifest("h09d"))
        cases = hardware.fixtures(hardware.HERE, "h09d")
        for row, (_, name, _, case, access) in zip(pins, cases, strict=True):
            # The complementary fixture names w as its checked output.
            [(inputs, expected)] = [(inputs, expected)
                for entry, params, inputs, expected in hardware.check_samples.cases()
                if entry == name and params.index("w") < params.index("z")]
            self.assertEqual(case["bufs"]["w"]["u32"], expected)
            self.assertEqual(case["check"]["u32"], inputs["w"])
            self.assertEqual(set(access.write_masks), {"z", "w"})
            self.assertEqual(row["native"]["trace"]["store"]*4,
                             sum(mask.count("1") for mask in access.write_masks.values()))

    def test_partial_warp_policy_is_confined_to_original_probes(self):
        probes = dict(hardware.check_samples.reduction_cases(probe=True))
        self.assertEqual(len(probes), 100)
        for cohort in ("h06a", "h06b", "h06c", "h06d", "h06e", "h07a", "h07b", "h07c"):
            pins = hardware.records(hardware.manifest(cohort))
            cases = hardware.fixtures(hardware.HERE, cohort)
            for pin, (label, name, _, case, access) in zip(pins, cases, strict=True):
                with self.subTest(case=label):
                    trace = pin["native"]["trace"]
                    if cohort.startswith("h06"):
                        self.assertEqual(case, dict(probes.pop(name), inactive_shuffle_down="zero"))
                        counter = "inactive_broadcasts" if "reduce7" in name else "inactive_down"
                        self.assertGreater(trace[counter], 0)
                    else:
                        self.assertNotIn("inactive_shuffle_down", case)
                        self.assertNotIn("inactive_broadcasts", trace)
                        self.assertNotIn("inactive_down", trace)
                    n = case["params"][2]["u32"]
                    groups = case["grid"][0]
                    words = 2 if "Id" in name else 1
                    self.assertTrue(access.read_once)
                    self.assertEqual((trace["load"], trace["store"]), (n*words, groups*words))
                    self.assertGreaterEqual(trace["barriers"], groups)
                    self.assertTrue(0 < trace["shared_high_water"] <= access.shared_bytes)
                    check = case["check"]
                    sums = check.get("u32", check.get("f32"))
                    if words == 2:
                        sums = struct.unpack(f"<{groups}d", hardware.reference.layout(case)[1])
                    self.assertEqual(sum(sums), n*(n+1)//2)
        self.assertFalse(probes)

    def test_h04_full_warp_sums_and_trace_limits(self):
        for cohort in ("h04a", "h04b", "h04c", "h04d", "h04e", "h04f"):
            pins = hardware.records(hardware.manifest(cohort))
            cases = hardware.fixtures(hardware.HERE, cohort)
            for pin, (label, _, _, case, access) in zip(pins, cases, strict=True):
                with self.subTest(case=label):
                    self.assertTrue(access.read_once)
                    self.assertEqual(case["block"][0] % 32, 0)
                    trace = pin["native"]["trace"]
                    self.assertTrue(0 < trace["shared_high_water"] <= access.shared_bytes)
                    self.assertGreaterEqual(trace["barriers"], case["grid"][0])
                    buffers, expected = hardware.reference.layout(case)
                    size = sum(len(v) for key, v in buffers.items() if key != "z")
                    self.assertEqual(trace["load"]*4, size)
                    self.assertEqual(trace["store"]*4, len(expected))
                    if cohort != "h04f":
                        n = case["params"][2]["u32"]
                        check = case["check"]
                        sums = check.get("u32", check.get("f32"))
                        self.assertEqual(sum(sums), n*(n+1)//2)
                    if cohort in ("h04b", "h04c"):
                        self.assertEqual(trace["down"], 10)
                    if cohort == "h04e":
                        exchanges = 2 if label.startswith("multi") else 1
                        if label.endswith("_i"):
                            self.assertEqual(trace["broadcast"], 32*exchanges)
                        else:
                            self.assertEqual(trace["xor"], 5*exchanges)

    def test_h05_masked_reductions_and_clear_coverage(self):
        for cohort in ("h05a", "h05b", "h05c", "h05d"):
            pins = hardware.records(hardware.manifest(cohort))
            cases = hardware.fixtures(hardware.HERE, cohort)
            for pin, (label, _, _, case, access) in zip(pins, cases, strict=True):
                with self.subTest(case=label):
                    threads = case["block"][0]
                    trace = pin["native"]["trace"]
                    n = case["params"][2]["u32"]
                    check = case["check"]
                    self.assertEqual(sum(check.get("u32", check.get("f32"))), n*(n+1)//2)
                    self.assertTrue(access.read_once)
                    self.assertEqual((trace["load"], trace["store"]), (n, 2))
                    self.assertEqual(trace["barriers"], 6 if cohort == "h05d" else 2)
                    if cohort == "h05d":
                        self.assertTrue(case["zero_shared"])
                        self.assertEqual(trace["zeroed_words"], 64)
                        self.assertEqual(trace["shared_high_water"], 128)
                    elif cohort == "h05c":
                        self.assertNotIn("inactive_broadcasts", trace)
                    else:
                        warps = (threads+31)//32
                        self.assertEqual(trace["broadcast"], 64*(warps+1))
                        self.assertEqual(trace["inactive_broadcasts"], 2*(32*warps-threads+32-warps))

    def test_later_summary_rejects_bad_earlier_evidence_and_duplicate_entries(self):
        earlier = hardware.RESULTS/"h03b-live.jsonl"
        final = hardware.records(hardware.RESULTS/"h04f-live.jsonl")
        original = hardware.records

        def damaged(path):
            rows = original(path)
            if path == earlier:
                rows[-1]["live"]["guards"] = False
            return rows

        with patch("hardware.records", side_effect=damaged):
            with self.assertRaisesRegex(ValueError, "failed live evidence"):
                hardware.summarize(final, "h04f")
        previous = {hardware.key(final[0]["reviewed"])}
        with self.assertRaisesRegex(ValueError, "previously counted"):
            hardware.verified_steps(final, "h04f", previous, 634)
        self.assertRaises(ValueError, hardware.summarize, final, "h04e")
        self.assertRaises(ValueError, hardware.summarize, final[:-1], "h04f")

    def test_excess_residency_rejected_before_replay(self):
        case = {"block": [32, 32, 1]}
        with tempfile.TemporaryDirectory() as tmp, patch("guarded.invoke", return_value={"simds": 28}):
            with self.assertRaisesRegex(ValueError, "resident capacity"):
                guarded.prepare(Path(tmp), "cli", b"module", "gemm", case, silicon.Access())

    def test_summary_requires_all_distinct_verified_entries(self):
        rows = hardware.records(hardware.RESULTS/"h02-live.jsonl")
        summary = hardware.summarize(rows)
        self.assertEqual(summary, json.loads((hardware.RESULTS/"h02-coverage.json").read_text()))
        self.assertEqual((summary["before"], summary["after"], summary["entries"]), (9, 16, 634))
        self.assertRaises(ValueError, hardware.summarize, rows[:-1])
        self.assertRaises(ValueError, hardware.summarize, rows[:-1]+rows[:1])
        rows[0]["live"]["rc_delta"] = 1
        self.assertRaises(ValueError, hardware.summarize, rows)
