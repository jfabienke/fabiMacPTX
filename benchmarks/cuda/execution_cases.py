"""Offline CUDA execution cases with independently computed output buffers."""
from itertools import accumulate
import math
import struct


RADIX_STEM = "2_Concepts_and_Techniques_radixSortThrust_radixSortThrust"
TREE_STEM = "2_Concepts_and_Techniques_segmentationTreeThrust_segmentationTree"
RADIX_POLICIES = ("fNS0_8NullTypeE", "fj", "ff", "jNS0_8NullTypeE", "jj")
ADJACENT = "_ZN3cub17CUB_300102_SM_8906detail19adjacent_difference"
ADJACENT_INIT = ADJACENT + "34DeviceAdjacentDifferenceInitKernelINS2_19AgentDifferenceInitIPjjlLb1EEES5_jlEEvT0_PT1_T2_i"


def adjacent_name(alias, width):
    offset = "i" if width == 32 else "l"
    return (ADJACENT + "40DeviceAdjacentDifferenceDifferenceKernelINS2_10policy_hubI"
            f"PjLb{alias}EE9Policy500ES5_S5_N4cuda3std3__412not_equal_toIjEE{offset}j"
            f"Lb{alias}ELb1EEEvT0_PT4_T1_T2_T3_")


def adjacent_differences(run):
    # Each tile after the first needs the previous tile's last value.
    # Preserve the sentinel in slot zero, including across a partial CTA.
    run(ADJACENT_INIT, ["x", "z", {"u64": 35}, 2],
        {"x": {"u32_lin": [17, 2, 68]}, "z": {"u32_fill": [444, 35]}},
        [444]+[17+2*(2*i-1) for i in range(1, 35)], block=[32, 1, 1], grid=[2, 1, 1])
    # Segment heads are booleans. A run spans the 896-element tile boundary.
    count = 896+613
    data = [37+(i//3+i//19) % 11 for i in range(count)]
    heads = [int(x != previous) for x, previous in zip(data, [0]+data[:-1], strict=True)]
    for alias in (0, 1):
        for width in (32, 64):
            run(adjacent_name(alias, width),
                ["x", "boundary", "z", {"u8": 0}, {f"u{width}": count}],
                {"x": {"u32": data}, "boundary": {"u32": [0, data[895]]},
                 "z": {"u32_fill": [222, count]}}, heads, block=[128, 1, 1], grid=[2, 1, 1])


def radix_sum_name(policy):
    return ("_ZN3cub17CUB_300102_SM_8906detail10radix_sort33DeviceRadixSortExclusiveSumKernel"
            f"INS1_5radix10policy_hubI{policy}yE10Policy1000EyEEvPT0_")


def radix_sums(run):
    # Each CTA scans its own histogram in place. Force carries into the
    # high word and distinguish a new tile from a continuation of tile 0.
    inputs, expected = [], []
    for group in range(2):
        total = 0
        for i in range(256):
            value = ((i+group) % 3 << 32) + 0xfffffff0 + (i*7+group) % 29
            inputs.extend((value & 0xffffffff, value >> 32))
            expected.extend((total & 0xffffffff, total >> 32))
            total += value
    for stem, policies in ((RADIX_STEM, RADIX_POLICIES), (TREE_STEM, ("jj",))):
        for policy in policies:
            run(radix_sum_name(policy), ["z"], {"z": {"u32": inputs}}, expected,
                block=[256, 1, 1], grid=[2, 1, 1], file=f"cuda-samples_cpp_{stem}.ptx")


def workload(directory, index, evaluate):
    """Use a named check so every other buffer and its padding must be preserved."""
    def run(name, params, bufs, expected, *, block, grid=(1, 1, 1), shared=0,
            fmt="u32", file=None, zero_shared=False, check_buffers=None, constants=None,
            module_globals=None, check_globals=None):
        path = directory / (file or index[name])
        args = [{"buf": p} if isinstance(p, str) else {"u32": p}
                if isinstance(p, int) else p for p in params]
        buffers = dict(bufs)
        buffers.setdefault("z", {"u32_fill": [0xdeadbeef, len(expected)]})
        case = dict(grid=grid, block=block, dynamic_shared=shared, params=args, bufs=buffers,
                    check={"buf": "z", fmt: expected, "max_ulp": 0})
        if check_globals:
            case["check_globals"] = check_globals
        if module_globals:
            case["globals"] = module_globals
        if constants:
            case["constants"] = constants
        if check_buffers:
            case["check_buffers"] = check_buffers
        if zero_shared:
            case["zero_shared"] = True
        evaluate(path, name, case)
    return run


def tiles(run):
    for name, n in [
        ("matrixMul_bs8_64bit", 8),
        ("matrixMul_bs16_64bit", 16),
        ("matrixMul_bs32_64bit", 32),
        ("_Z13MatrixMulCUDAILi16EEvPfS0_S0_ii", 16),
        ("_Z13MatrixMulCUDAILi32EEvPfS0_S0_ii", 32),
        ("_Z14MatrixMulNaiveILi16EEvPfS0_S0_ii", 16),
        ("_Z24MatrixMulNaiveLargeChunkILi16EEvPfS0_S0_ii", 16),
        ("_Z20matrixMultiplyKernelPfS_S_j", 32),
    ]:
        # Distinct signed matrices expose operand order and indexing mistakes.
        a = [(3*i + k) % 7 - 3 for i in range(n) for k in range(n)]
        b = [(k + 5*j) % 11 - 5 for k in range(n) for j in range(n)]
        product = [sum(a[i*n+k] * b[k*n+j] for k in range(n))
                   for i in range(n) for j in range(n)]
        dims = [{"u64": n}]*2 if name.endswith("64bit") else [n] if name.endswith("_j") else [n, n]
        run(name, ["z", "a", "b", *dims], {"a": {"f32": a}, "b": {"f32": b}},
            product, block=[n, n, 1], fmt="f32")

    # Four tiles separate within-tile and tile-grid permutations.
    n = 64
    data = list(range(n*n))
    for name in [
        "_Z13copySharedMemPfS_ii", "_Z14transposeNaivePfS_ii",
        "_Z18transposeCoalescedPfS_ii", "_Z24transposeNoBankConflictsPfS_ii",
        "_Z17transposeDiagonalPfS_ii", "_Z20transposeFineGrainedPfS_ii",
        "_Z22transposeCoarseGrainedPfS_ii", "_Z11d_transposePjS_ii",
    ]:
        expected = []
        for y in range(n):
            for x in range(n):
                if "Fine" in name:
                    src = (y//32*32 + x%32)*n + x//32*32 + y%32
                elif "Coarse" in name:
                    src = (x//32*32 + y%32)*n + y//32*32 + x%32
                elif "copy" in name:
                    src = y*n + x
                else:
                    src = x*n + y
                expected.append(data[src])
        tile = 16 if "d_transpose" in name else 32
        run(name, ["z", "x", n, n], {"x": {"u32": data}}, expected,
            block=[tile, 16, 1], grid=[n//tile, n//tile, 1])


PIPELINE_TILE = "_Z39MatrixMulAsyncCopyMultiStageSharedStateILi16EEvPfPKfS2_ii"
SPLIT_TILE = "_Z37MatrixMulAsyncCopyLargeChunkAWBarrierILi16EEvPfPKfS2_ii"


ASIAN_STEM = "2_Concepts_and_Techniques_MC_SingleAsianOptionP_src_pricingengine"
ASIAN_PATH = {kind: f"_Z13generatePathsI{kind}EvPT_P17curandStateXORWOWPK11AsianOptionIS0_Ejj" for kind in "fd"}
ASIAN_VALUE = {kind: f"_Z12computeValueI{kind}EvPT_PKS0_PK11AsianOptionIS0_Ejj" for kind in "fd"}


def asian_payoffs(run):
    """Eight paths, five time steps, four positive call payoffs and one at the strike."""
    prices = [((5*i % 8) + 2*t + 4)/16 for t in range(5) for i in range(8)]
    payoff = sum(max(0, 80*sum(prices[i::8])/5-55) for i in range(8))
    for kind, name in ASIAN_VALUE.items():
        size = struct.calcsize("<"+kind)

        def pack(values):
            return words(struct.pack(f"<{len(values)}{kind}", *values))

        run(name, ["z", "prices", "option", 8, 5],
            {"prices": {"u32": pack(prices)}, "option": {"u32": pack([80, 55])+[0]*(2*size+1)}},
            pack([payoff]), block=[8, 1, 1], grid=[1, 1, 1], shared=8*size)


SOBOL_DRAW = {32: "_Z12computeValueIf18curandStateSobol32EvPjPT0_j",
              64: "_Z12computeValueId18curandStateSobol64EvPjPT0_j"}


def scratch_and_warps(run):
    # Two independent Sobol state arrays are copied to private storage. Three
    # draws visit x, x XOR 8 and x XOR 12 on a grid with denominator 16.
    # No point lies on the circle, so integer arithmetic is an exact oracle.
    lanes = 16
    draws = 3*lanes - 5
    x = [(3*i+1) % 16 for i in range(lanes)]
    y = [(5*i+2) % 16 for i in range(lanes)]
    hits = [0, 0]
    for i in range(draws):
        lane = i % lanes
        mask = (0, 8, 12)[i//lanes]
        radius = (x[lane] ^ mask)**2 + (y[lane] ^ mask)**2
        assert radius != 256
        hits[lane//8] += int(radius < 256)
    for bits, name in SOBOL_DRAW.items():
        words = []
        for value in x + y:
            state = [0, value << (bits-4), 0] + [1 << j for j in reversed(range(bits))]
            for word in state:
                words.extend([word] if bits == 32 else [word & 0xffffffff, word >> 32])
        run(name, ["z", "states", draws], {"states": {"u32": words}}, hits,
            block=[8, 1, 1], grid=[2, 1, 1], shared=32)

    # Four warps compute distinct 16x16 tiles. Both the K loop and the
    # row/column offsets matter. All inputs are exactly representable in TF32.
    n = 32
    a = [(3*i + k) % 7 - 3 for i in range(n) for k in range(n)]
    b = [(2*j + k) % 11 - 5 for j in range(n) for k in range(n)]
    c = [i % 13 for i in range(n*n)]
    expected = [sum(a[i*n+k]*b[j*n+k] for k in range(n)) - c[i*n+j]
                for i in range(n) for j in range(n)]
    run("_Z20simple_wmma_tf32gemmPfS_S_S_iiiff",
        ["a", "b", "c", "z", n, n, n, {"f32": 1}, {"f32": -1}],
        {"a": {"f32": a}, "b": {"f32": b}, "c": {"f32": c}},
        expected, block=[64, 2, 1], fmt="f32")


def words(data):
    return list(struct.unpack(f"<{len(data)//4}I", data))


def vectors(run):
    # The last five physical lanes must preserve the output sentinel.
    n = 59
    x = [i-26 for i in range(64)]
    y = [2*i+1 for i in range(64)]
    shape = dict(block=[32, 1, 1], grid=[2, 1, 1])
    xy = {"x": {"f32": x}, "y": {"f32": y}}
    tail = [-777]*5
    output = {"z": {"f32_fill": [-777, 64]}}
    for name in ("_Z12vectorAddGPUPfS_S_i", "vectorAdd", "_Z6vecAddPfS_S_i",
                 "_Z12vectorAddGPUPKfS0_Pfi", "_Z9AddKernelPKfS0_iPf"):
        args = ["x", "y", n, "z"] if "AddKernel" in name else ["x", "y", "z", n]
        run(name, args, xy | output, [x[i]+y[i] for i in range(n)]+tail,
            fmt="f32", **shape)
    for name in ("_Z13square_kernelPKfPfi", "_Z11squareArrayPKfPfi"):
        run(name, ["x", "z", n], {"x": xy["x"]} | output,
            [v*v for v in x[:n]]+tail, fmt="f32", **shape)
    run("_Z12SimpleKernelPfS_", ["x", "z"], {"x": xy["x"]},
        [2*v for v in x], fmt="f32", **shape)
    run("_Z5saxpyfPK6float4S1_PS_m", [{"f32": -2}, "x", "y", "z", {"u64": 16}],
        xy, [b-2*a for a, b in zip(x, y)], fmt="f32", block=[7, 1, 1])
    run("_Z14modulateKernelPfS_i", ["z", "y", 64], {"z": xy["x"], "y": xy["y"]},
        [a*b/64 for a, b in zip(x, y)], fmt="f32", block=[11, 1, 1])
    run("_Z8r1_div_xPfS_S_", ["x", "y", "z"], {"x": {"f32": [7]}, "y": {"f32": [4]}},
        [1.75], block=[32, 1, 1], fmt="f32")
    run("_Z9initValuePff", ["z", {"f32": -3.25}], {}, [-3.25]*64, fmt="f32", **shape)

    # Verify both destinations from a sentinel, one per fixture. Initialize
    # the other to its final value so the named check covers both buffers.
    for name, args, pair in [
            ("_Z4initP6float4S0_fm", [{"f32": -2}, {"u64": 16}], (-2, -2)),
            ("_Z11initVectorsPfS_i", [64], (1, 0))]:
        for dst in (0, 1):
            pointers = ["z", "w"] if dst == 0 else ["w", "z"]
            run(name, [*pointers, *args], {"w": {"f32_fill": [pair[1-dst], 64]}},
                [pair[dst]]*64, fmt="f32", block=[13, 1, 1])


def memory(run):
    shape = dict(block=[32, 1, 1], grid=[2, 1, 1])
    # Each lane owns its own bin in these non-atomic sample variants.
    for name, initial, expected in [
            ("_Z9incrementPi", [0xffffffff]*10, [0]*10),
            ("_Z3maxPi", [0xffffffff]*10, list(range(10))),
            ("_Z3casPi", [25]*10, [26]*10)]:
        run(name, ["z"], {"z": {"u32": initial}}, expected, block=[10, 1, 1])

    run("_Z15incrementKernelPii", ["z", 59], {"z": {"u32_lin": [0, 1, 64]}},
        list(range(1, 60))+list(range(59, 64)), **shape)
    run("_Z12sequence_gpuPii", ["z", 59], {}, [i % 32 for i in range(59)]+[0xdeadbeef]*5,
        block=[64, 1, 1])
    run("myKernel", ["z"], {}, list(range(64)), **shape)
    run("_Z15copyP2PAndScalePKiPii", ["x", "z", 59], {"x": {"u32_lin": [1, 1, 64]}},
        [2*i for i in range(1, 60)]+[0xdeadbeef]*5, **shape)
    run("_Z13memcpy_kernelPiS_m", ["z", "x", {"u64": 129*4}],
        {"x": {"u32_lin": [3, 5, 129]}}, [3+5*i for i in range(129)], **shape)
    run("memMapIpc_kernel", ["z", 137, {"u8": 165}], {"z": {"zeros": 140}},
        words(bytes([165])*137+bytes(3)), **shape)
    run("_Z18writePatternKernelPiii", ["z", 17, 59], {}, list(range(17, 76))+[0xdeadbeef]*5,
        **shape)
    data = list(range(17, 81))
    for i in (0, 37, 58, 60):
        data[i] ^= 1
    run("_Z19verifyPatternKernelPiiiS_", ["x", 17, 59, "z"],
        {"x": {"u32": data}, "z": {"zeros": 4}}, [3], **shape)


def segmented_prefix(run):
    # A full warp handles 29 valid segments. The tail participates in all
    # barriers but cannot read or write past the last segment.
    count = 29
    data = [(i*5+3) % 17 for i in range(1024*count)]
    prefixes = []
    carries = []
    total = 0
    for i, value in enumerate(data):
        if i % 1024 == 0:
            carries.append(total)
            partial = 0
        prefixes.append(partial)
        partial += value
        total += value
    run("_Z20scanExclusiveShared2PjS_S_jj", ["z", "p", "x", count, 32],
        {"p": {"u32": prefixes}, "x": {"u32": data}}, carries,
        block=[32, 1, 1], grid=[1, 1, 1])


def remove_cycles(run):
    # Launch the low half of a bipartite graph. Each lane owns one
    # pair of entries. A full grid would race both ends of a two-cycle.
    partners = [32+(11*i+5) % 32 for i in range(32)]
    links = partners + [0]*32
    for i, peer in enumerate(partners):
        links[peer] = i if i < 16 else i ^ 1
    expected = list(range(16)) + links[16:]
    run("_Z12removeCyclesPjj", ["z", 64], {"z": {"u32": links}}, expected,
        block=[32, 1, 1], grid=[1, 1, 1])


def invalidate_loops(run):
    # Some edges stay inside a component, including a self-loop. The last
    # three edges are outside the launch extent and must remain unchanged.
    labels = [i//4 for i in range(32)]
    sources = [i*11 % 32 for i in range(32)]
    targets = [(v+(0, -1, 4, 7)[i % 4]) % 32 for i, v in enumerate(sources)]
    expected = [0xffffffff if i < 29 and labels[u] == labels[v] else v
                for i, (u, v) in enumerate(zip(sources, targets))]
    run("_Z15invalidateLoopsPKjS0_Pjj", ["x", "y", "z", 29],
        {"x": {"u32": sources}, "y": {"u32": labels}, "z": {"u32": targets}},
        expected, block=[32, 1, 1], grid=[1, 1, 1])


def collectives(run):
    # Three warps cover unanimously false, mixed and unanimously true.
    values = [0]*32 + [0, 1]*16 + [1]*32
    for name, result in [("_Z14VoteAnyKernel1PjS_i", [0]*32+[1]*64),
                         ("_Z14VoteAllKernel2PjS_i", [0]*64+[1]*32)]:
        run(name, ["x", "z", 96], {"x": {"u32": values}}, result, block=[96, 1, 1])
    votes = bytes(v for i in range(96) for v in (i >= 32, i >= 48, i >= 64))
    run("_Z14VoteAnyKernel3Pbi", ["z", 32], {"z": {"zeros": 288}}, words(votes),
        block=[96, 1, 1])

    data = [(i*5+3) % 17 for i in range(1024)]
    partial = []
    total = 0
    for value in data:
        partial.append(total)
        total += value
    run("_Z19scanExclusiveSharedP5uint4S0_j", ["z", "x", 1024],
        {"x": {"u32": data}}, partial, block=[256, 1, 1])

    # The second pass reads the last prefix and last input of each 1024-word
    # segment. Pad inactive lanes to a complete group of eight.
    last = [3, 5, 2, 1, 7]
    sums = [partial[-1]+value for value in last]
    run("_Z20scanExclusiveShared2PjS_S_jj", ["z", "p", "x", len(last), 8],
        {"p": {"u32": partial*len(last)},
         "x": {"u32": [v for k in last for v in data[:-1]+[k]]}},
        [sum(sums[:i]) for i in range(len(sums))], block=[8, 1, 1])

    for name, scale, extra in [("_Z13uniformUpdateP5uint4Pj", 4, []),
                               ("_Z11uniform_addPiS_i", 1, [63])]:
        offset = [7, 42]
        run(name, ["z", "base", *extra],
            {"z": {"u32_lin": [1, 1, 64*scale]}, "base": {"u32": offset}},
            [i+1+offset[i//(32*scale)] for i in range(64*scale)],
            block=[32, 1, 1], grid=[2, 1, 1])
    run("_Z14shfl_scan_testPiiS_", ["z", 32, {"u64": 0}],
        {"z": {"u32": data[:64]}}, partial[1:65], block=[64, 1, 1], grid=[1, 1, 1], shared=8)

    # Compress two trees with different path lengths, then compact the
    # occupied voxel indices using their exclusive prefix as the scatter map.
    parents = [0, 0, 1, 2, 5, 5, 4, 6]
    run("_Z18getRepresentativesPKjPjj", ["x", "z", 8], {"x": {"u32": parents}},
        [0]*4+[5]*4, block=[12, 1, 1])
    present = [int(i % 5 in (0, 2)) for i in range(32)]
    prefix = [sum(present[:i]) for i in range(32)]
    run("_Z13compactVoxelsPjS_S_j", ["z", "x", "p", 32],
        {"x": {"u32": present}, "p": {"u32": prefix}},
        [i for i, v in enumerate(present) if v], block=[16, 1, 1], grid=[2, 1, 1])


def block_sums(run):
    # Partial histograms are stored consecutively. Each block merges one bin.
    for bins, symbol in [(64, "_Z22mergeHistogram64KernelPjS_j"),
                         (256, "_Z23mergeHistogram256KernelPjS_j")]:
        histograms = [[(i*7+j*3) % 17 for i in range(bins)] for j in range(5)]
        run(symbol,
            ["z", "x", 5], {"x": {"u32": [v for h in histograms for v in h]}},
            list(map(sum, zip(*histograms))), block=[256, 1, 1], grid=[bins, 1, 1])
    pixels = bytes((i*i+3*i+11) % 256 for i in range(16*75))
    counts = [0]*64
    for v in pixels:
        counts[v >> 2] += 1
    run("_Z17histogram64KernelPjP5uint4j", ["z", "x", 75],
        {"x": {"u32": words(pixels)}}, counts, block=[64, 1, 1])

    length = 1031
    a = [(3*i) % 19 - 8 for i in range(2*length)]
    b = [(2*i) % 11 - 4 for i in range(2*length)]
    dots = [sum(a[i]*b[i] for i in range(j, j+length)) for j in (0, length)]
    run("_Z13scalarProdGPUPfS_S_ii", ["z", "x", "y", 2, length],
        {"x": {"f32": a}, "y": {"f32": b}}, dots, block=[256, 1, 1],
        grid=[2, 1, 1], fmt="f32")
    run("_Z12reduceKernelPfPKfi", ["z", "x", length], {"x": {"f32": a[:length]}},
        [sum(a[i] for i in range(length) if i//256 % 2 == group) for group in range(2)],
        block=[256, 1, 1], grid=[2, 1, 1], fmt="f32")

    # The captured and explicit graphs contain separately compiled copies.
    # Check each pass against the CPU sum, without assuming resident storage.
    def doubles(values):
        return words(struct.pack(f"<{len(values)}d", *values))

    sums = [sum(a[i] for i in range(length) if i//512 % 2 == group) for group in range(2)]
    for variant in ("capture", "explicit"):
        file = f"cuda-samples_cpp_3_CUDA_Features_simpleCudaGraphs_simpleCudaGraphs_{variant}.ptx"
        run("_Z6reducePfPdmm", ["x", "z", {"u64": length}, {"u64": 2}],
            {"x": {"f32": a[:length]}}, doubles(sums), file=file,
            block=[512, 1, 1], grid=[2, 1, 1])
        run("_Z11reduceFinalPdS_m", ["x", "z", {"u64": 2}],
            {"x": {"u32": doubles(sums)}}, doubles([sum(a[:length])]),
            block=[512, 1, 1], file=file)


def images(run):
    n = 64
    pattern = [(100 << 16 if x & 32 else 0) | (100 if y & 32 else 0)
               for y in range(n) for x in range(n)]
    run("_Z11cudaProcessPji", ["z", n], {}, pattern, block=[16, 16, 1], grid=[4, 4, 1])

    # Distinct real and imaginary parts expose incorrect component selection.
    width, height = 8, 4
    field = [x*x+3*y+1 for y in range(height) for x in range(width)]
    values = [v for h in field for v in (123, h)]
    signs = [(-1)**(x+y) for y in range(height) for x in range(width)]
    run("_Z23updateHeightmapKernel_yPfP6float2j", ["z", "x", width],
        {"x": {"f32": values}}, [s*v for s, v in zip(signs, field)],
        fmt="f32", block=[width, height, 1])
    slopes = []
    for y in range(height):
        for x in range(width):
            slopes.extend((4*x, 6) if 0 < x < width-1 and 0 < y < height-1 else (0, 0))
    run("_Z20calculateSlopeKernelPfP6float2jj", ["x", "z", width, height],
        {"x": {"f32": field}}, slopes, fmt="f32", block=[width, height, 1])


def contended_atomic(run):
    # The sum in each bin is invariant under any ordering of the 192 adds.
    run("_Z16increment_atomicPi", ["z"], {"z": {"zeros": 40}},
        [20]*2+[19]*8, block=[64, 1, 1], grid=[3, 1, 1])


def sorting_networks(run):
    """Keep original positions attached to distinct unsigned keys through each network."""
    def paired(name, keys, order, *args):
        values = [10000+i for i in range(len(keys))]
        # Replay requires an actual store to every byte of both destinations.
        run(name, ["z", "w", "x", "y", *args],
            {"x": {"u32": keys}, "y": {"u32": values},
             "w": {"u32": [values[i] for i in order]}},
            [keys[i] for i in order], block=[len(keys)//2, 1, 1])

    # The global stage compares matching positions across two sorted runs.
    left = [4*i+j for i in range(16) for j in (0, 3)]
    right = [4*i+j for i in range(16) for j in (1, 2)]
    keys = left+right
    pairs = [sorted((j, j+32), key=keys.__getitem__) for j in range(32)]
    order = [pair[rank] for rank in (0, 1) for pair in pairs]
    paired("_Z18oddEvenMergeGlobalPjS_S_S_jjjj", keys, order, 64, 64, 32, 1)

    # Each CTA sorts 32 independent runs, or one full 1024-element tile.
    keys = [((137*i+87) % 1024) << 22 for i in range(1024)]
    runs = [i for base in range(0, 1024, 32)
            for i in sorted(range(base, base+32), key=keys.__getitem__)]
    for name in ("_Z17bitonicSortSharedPjS_S_S_jj", "_Z22oddEvenMergeSortSharedPjS_S_S_jj"):
        paired(name, keys, runs, 32, 1)
    paired("_Z18bitonicSortShared1PjS_S_S_", keys,
           sorted(range(1024), key=keys.__getitem__, reverse=True))
    bitonic = list(range(0, 1024, 2))+list(range(1023, 0, -2))
    paired("_Z18bitonicMergeSharedPjS_S_S_jjj", bitonic,
           sorted(range(1024), key=bitonic.__getitem__), 1024, 1024, 1)


CUB = "_ZN3cub17CUB_300102_SM_8906detail"
SIGHT = "4_CUDA_Libraries_lineOfSight_lineOfSight"
CUBES = "5_Domain_Specific_marchingCubes_marchingCubes_kernel"
SCAN_INIT = CUB+"4scan20DeviceScanInitKernelINS0_13ScanTileStateI{}Lb1EEEEEvT_i"
COMPACT_INIT = CUB+"4scan23DeviceCompactInitKernelINS0_13ScanTileStateI{}Lb1EEEP{}EEvT_iT0_"
KEY_INIT = (CUB+"11scan_by_key25DeviceScanByKeyInitKernelINS0_24ReduceByKeyScanTileState"
            "IN4cuda3std3__45tupleIJfjEEEiLb0EEEPj{}EEvT_T0_PNS7_15iterator_traitsISD_vE10value_typeET1_i")
FOR_EACH = (CUB+"8for_each13static_kernelINS2_12policy_hub_t12policy_500_tE{}"
            "N6thrust23THRUST_300102_SM_890_NS8cuda_cub")
TABULATE = (FOR_EACH.format("l")+"10__tabulate7functorINS7_10device_ptrIjEENS7_6system6detail"
            "7generic6detail22compute_sequence_valueIjEEEEEEvT0_T1_")
FILL = FOR_EACH.format("l")+"6__fill7functorINS7_10device_ptrIjEEiEEEEvT0_T1_"
UNINITIALIZED = FOR_EACH.format("m")+"20__uninitialized_fill7functorINS7_10device_ptrI{}EE{}EEEEvT0_T1_"


IMAGE_SCAN_MODULE = "2_Concepts_and_Techniques_shfl_scan_shfl_scan"
ROW_SCAN = "_Z18shfl_intimage_rowsPK5uint4PS_"
COLUMN_SCAN = "_Z18shfl_vertical_shflPjii"


def image_scans(run):
    # Three complete warps process one 1,536-byte row. The first warp
    # scans 32 shared totals, including unused slots initialized to zero.
    data = bytes((17*i+i//7) % 256 for i in range(1536))
    run(ROW_SCAN, ["x", "z"], {"x": {"u32": list(struct.unpack("<384I", data))}},
        list(accumulate(data)), block=[96, 1, 1], grid=[1, 1, 1], zero_shared=True)

    # The PTX unrolls four eight-row bands and stops after band 135.
    words = [(i*11+i//29+37) % 1337 for i in range(32*1080)]
    cols = [accumulate(words[x::32]) for x in range(32)]
    run(COLUMN_SCAN, ["z", 32, 1080], {"z": {"u32": words}},
        [v for row in zip(*cols, strict=True) for v in row],
        block=[32, 8, 1], grid=[1, 1, 1])


def scan_initializers(run):
    # A full padding warp precedes 37 logical tiles, five in the second CTA.
    shape = dict(block=[32, 1, 1], grid=[2, 1, 1])
    tile_state = {"fields": [{"buf": "z"}]}
    for stem, fmt in ((TREE_STEM, "j"), (SIGHT, "f"), (CUBES, "j")):
        run(SCAN_INIT.format(fmt), [tile_state, 37], {}, [0]*64+[99, 0]*37,
            file=f"cuda-samples_cpp_{stem}.ptx", **shape)
    for state, counter in (("i", "l"), ("j", "j"), ("y", "m")):
        width = 4 if state == "y" else 2
        run(COMPACT_INIT.format(state, counter), [tile_state, 37, "w"],
            {"w": {"zeros": 4 if counter == "j" else 8}},
            [0]*(width*32)+([99]+[0]*(width-1))*37, **shape)
    # Scan by key also copies the preceding tile's last key, leaving slot zero intact.
    state = {"fields": [{"buf": "z"}, {"u64": 0}, {"u64": 0}]}
    keys = [17+2*i for i in range(72)]
    for fmt, size in (("j", "u32"), ("m", "u64")):
        run(KEY_INIT.format(fmt), [state, "x", "w", {size: 2}, 37],
            {"x": {"u32": keys}, "w": {"u32": [444]+keys[1::2]}}, [0]*32+[99]*37, **shape)


def thrust_vectors(run):
    # A full 512-element tile and a tail requiring both stores in some lanes.
    count = 820
    for name, value, step in ((TABULATE, 17, 5), (FILL, 0xfedcba98, 0),
                              (UNINITIALIZED.format("f", "f"), 0xc0500000, 0),
                              (UNINITIALIZED.format("h", "h"), 0x5a, 0)):
        args = [{"u64": count}, {"fields": [{"buf": "z"}, {"u32": value}, {"u32": step}]}]
        expected = (words(bytes([value])*count) if name == UNINITIALIZED.format("h", "h")
                    else [value+step*i for i in range(count)])
        run(name, args, {}, expected, block=[256, 1, 1], grid=[2, 1, 1])


# Actual return-only entry points. Other "empty" samples that print or
# manipulate graph state are deliberately absent.
GRAPH_MARKERS = {
    label: (name, "6_Performance_cudaGraphsPerfScaling_cudaGraphPerfScaling")
    for label, name in (("empty", "_Z5emptyv"), ("pre_upload", "_Z19preUploadAnnotationv"),
                        ("post_upload", "_Z20postUploadAnnotationv"))
}
CUB_MARKERS = {
    label: (CUB+"11EmptyKernelIvEEvv", stem)
    for label, stem in (
        ("multi_gpu", "0_Introduction_simpleMultiGPU_simpleMultiGPU"),
        ("radix", RADIX_STEM), ("tree", TREE_STEM), ("sight", SIGHT), ("cubes", CUBES),
        ("capture", "3_CUDA_Features_simpleCudaGraphs_simpleCudaGraphs_capture"),
        ("explicit", "3_CUDA_Features_simpleCudaGraphs_simpleCudaGraphs_explicit"),
    )
}


def marker_case():
    # Unbound sentinel exercises the full readback and guard path.
    return dict(block=[32, 1, 1], grid=[1, 1, 1], params=[], bufs={"z": {"u32": [123, 456]}},
                check={"buf": "z", "u32": [123, 456]})


def scan_name(operation, index):
    prefix = CUB+"4scan16DeviceScanKernelINS2_10policy_hubI"
    suffix = "EEvT0_T1_T2_iT3_T4_T5_"
    if operation == "maximum":
        return (prefix+f"fff{index}N4cuda3__47maximumIfEEE10Policy1000EN6thrust23THRUST_300102_SM_890_"
                "NS6detail15normal_iteratorINSC_10device_ptrIfEEEESH_NS0_13ScanTileStateIfLb1EEES8_"
                f"NS0_8NullTypeE{index}fLb0ESK_"+suffix)
    seed = (f"NS1_10InputValueIjPjEE{index}jLb0Ej" if operation == "exclusive"
            else f"NS0_8NullTypeE{index}jLb0ESI_")
    return (prefix+f"jjj{index}N4cuda3std3__44plusIvEEE10Policy1000EN6thrust23THRUST_300102_SM_890_"
            "NS10device_ptrIjEESF_NS0_13ScanTileStateIjLb1EEES9_"+seed+suffix)


def single_tile_scans(run):
    from itertools import accumulate

    values = [(i*7+1) % 13+i//120 for i in range(1509)]
    # Only tile zero is dispatched. The initialized lookback state must remain untouched.
    pointers = [{"fields": [{"buf": key}]} for key in ("x", "z", "state")]
    for operation, expected in (("inclusive", list(accumulate(values))),
                                ("exclusive", list(accumulate(values, initial=13))[:-1]),
                                ("maximum", list(accumulate(values, max)))):
        fmt = "f32" if operation == "maximum" else "u32"
        seed = {"fields": [{"u64": 0}, {"u64": 13}]} if operation == "exclusive" else {"u8": 0}
        for index, width in (("j", "u32"), ("m", "u64")):
            run(scan_name(operation, index), [*pointers, 0, {"u8": 0}, seed, {width: len(values)}],
                {"x": {fmt: values}, "state": {"u32": [0]*64+[99, 0]}},
                expected, fmt=fmt, block=[128, 1, 1], grid=[1, 1, 1])


def radix_sort_name(policy):
    key, value = policy[0], policy[1:]
    bare = value == "NS0_8NullTypeE"
    types = key+("S6_" if bare else value)
    pointers = "PSB_PKT2_PSF_" if bare else "PSA_PKT2_PSE_"
    return (CUB+"10radix_sort31DeviceRadixSortSingleTileKernelINS1_5radix10policy_hubI"
            f"{policy}yE10Policy1000ELNS0_9SortOrderE0E{types}yNS1_21identity_decomposer_t"
            f"EEEvPKT1_{pointers}T3_iiT4_")


def radix_sorts(run):
    """Check all four radix bytes and the original order of equal keys."""
    for stem, policies in ((RADIX_STEM, RADIX_POLICIES), (TREE_STEM, ("jj",))):
        for policy in policies:
            paired = len(policy) == 2
            # Pair variants leave inactive payloads undefined on a short tile.
            count = 256*19 if paired else 521
            fmt = "f32" if policy[0] == "f" else "u32"
            keys = [(7*i+1) % 113-(50 if fmt == "f32" else 0) for i in range(count)]
            shape = dict(block=[256, 1, 1], grid=[1, 1, 1], file=f"cuda-samples_cpp_{stem}.ptx")
            args = [{"u64": count}, 0, 32, {"u8": 0}]
            name = radix_sort_name(policy)
            if not paired:
                run(name, ["x", "z", {"u64": 0}, {"u64": 0}, *args],
                    {"x": {fmt: keys}}, sorted(keys), fmt=fmt, **shape)
                continue
            payload = "f32" if policy[1] == "f" else "u32"
            positions = [1000+i for i in range(count)]
            data = {"x": {fmt: keys}, "y": {payload: positions}}
            stable = [positions[i] for i in sorted(range(count), key=keys.__getitem__)]
            # Poison each destination in turn, requiring the other to stay exact.
            run(name, ["x", "z", "y", "w", *args], data | {"w": {payload: stable}},
                sorted(keys), fmt=fmt, **shape)
            run(name, ["x", "w", "y", "z", *args], data | {"w": {fmt: sorted(keys)}},
                stable, fmt=payload, **shape)


ROTATIONS = [("_Z15transformKernelPfiify", "simpleTexture_simpleTexture"),
             ("_Z15transformKernelPfiify", "simpleSurfaceWrite_simpleSurfaceWrite"),
             ("transformKernel", "simpleTextureDrv_simpleTexture_kernel")]
SOBEL_COPY = "_Z14SobelCopyImagePhjiify"
SOBEL_MODULES = ("2_Concepts_and_Techniques_FunctionPointers_FunctionPointers_kernels",
                 "5_Domain_Specific_SobelFilter_SobelFilter_kernels")


def sampled_images(run):
    """Distinguish channels, layers, row strides and clamped byte conversion."""
    shape = [4, 2]
    rgba = [v for i in range(16) for v in (i/16, (15-i)/16, (3*i % 16)/16, 1)]
    volume = {"texture": {"shape": [4, 2, 2], "coordinates": "normalized", "rgba_f32": rgba}}
    run("_Z8d_renderPjjjfy", ["z", 4, 2, {"f32": 0.75}, "x"], {"x": volume},
        [i*255//16 for i in range(8, 16)], block=[4, 2, 1])
    run("_Z15transformKernelPfiiiy", ["z", 4, 2, 1, "x"],
        {"x": volume, "z": {"f32_fill": [-2, 16]}}, [-2]*8+[1-i/16 for i in range(8, 16)],
        block=[4, 2, 1], fmt="f32")
    rgb = [sum((int(rgba[4*i+j]*255) << (j*8)) for j in range(3)) for i in range(8)]
    run("_Z4CopyPjiiy", ["z", 4, 2, "x"],
        {"x": {"texture": {"shape": shape, "rgba_f32": rgba[:32]}}}, rgb, block=[4, 2, 1])
    pixels = [(17*i+5) % 256 for i in range(24)]
    image = {"texture": {"shape": [8, 3], "rgba_u32": [v for x in pixels for v in (x, 7, 9, 0)]}}
    words = list(struct.unpack("<6I", bytes(min(255, 2*x) for x in pixels)))
    for stem in SOBEL_MODULES:
        run(SOBEL_COPY, ["z", 8, 8, 3, {"f32": 2}, "x"], {"x": image}, words,
            block=[8, 1, 1], grid=[3, 1, 1], file=f"cuda-samples_cpp_{stem}.ptx")

    # A zero rotation maps the normalized input coordinates back to the same pixel.
    for name, stem in ROTATIONS:
        tex = {"texture": {"shape": shape, "coordinates": "normalized", "rgba_f32": rgba[:32]}}
        run(name, ["z", 4, 2, {"f32": 0}, "x"], {"x": tex}, rgba[:32:4], fmt="f32",
            block=[4, 2, 1], file=f"cuda-samples_cpp_0_Introduction_{stem}.ptx")


def walsh_haar(run):
    data = [(i*i+3*i+11*(i//9)) % 59-29 for i in range(256)]

    # Evaluate the transform directly from the Hadamard matrix signs.
    def dot(line, k):
        return sum(-v if (k & i).bit_count() % 2 else v for i, v in enumerate(line))

    full = [dot(data[b:b+128], k) for b in (0, 128) for k in range(128)]
    run("_Z15fwtBatch1KernelPfS_i", ["z", "x", 7], {"x": {"f32": data}}, full,
        block=[32, 1, 1], grid=[2, 1, 1], shared=512, fmt="f32")
    partial = [dot(data[b+i:b+i+128:32], k) for b in (0, 128) for k in range(4) for i in range(32)]
    run("_Z15fwtBatch2KernelPfS_i", ["z", "x", 32], {"x": {"f32": data}}, partial,
        block=[32, 1, 1], grid=[1, 2, 1], fmt="f32")

    def f32(value):
        return struct.unpack("<f", struct.pack("<f", value))[0]

    # The PTX rounds each pair sum and difference before scaling. The
    # final approximation occupies word 0 and the details occupy 1..63.
    scale = f32(1/math.sqrt(2))
    seq = data[:64]
    coeff = []
    while len(seq) > 1:
        pairs = list(zip(seq[::2], seq[1::2], strict=True))
        coeff = [f32(f32(a-b)*scale) for a, b in pairs]+coeff
        seq = [f32(f32(a+b)*scale) for a, b in pairs]
    run("_Z9dwtHaar1DPfS_S_jji", ["x", "z", "z", 6, 32, 32], {"x": {"f32": data[:64]}},
        seq+coeff, block=[32, 1, 1], grid=[1, 1, 1], shared=256, fmt="f32")


CACHE_SEGMENT = "_Z20kernCacheSegmentTestPiiS_ii"


def cache_segments(run):
    # One lane per block isolates the hit counters. Block 0 doubles its
    # first word. Block 1 runs xorshift32 and takes a signed distance.
    odd = list(range(21, 40))
    state = 1
    for _ in range(3):
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        distance = min(state-1, (1 << 32)+1-state)
        odd[state % 19] += odd[distance % 19]
    run(CACHE_SEGMENT, ["z", 17, "w", 19, 3],
        {"z": {"u32_lin": [11, 1, 17]}, "w": {"u32_lin": [21, 1, 19]}},
        [88, *range(12, 28)], block=[1, 1, 1], grid=[2, 1, 1], check_buffers={"w": {"u32": odd}})


SOBOL_INIT = {32: "_Z7initRNGI18curandStateSobol32A32_jEvPT_PT0_j",
              64: "_Z7initRNGI18curandStateSobol64A64_yEvPT_PT0_j"}


def sobol_directions(bits):
    first = [1 << (bits-1-j) for j in range(bits)]
    second = [1 << (bits-1)]
    for _ in range(bits-1):
        second.append(second[-1] ^ (second[-1] >> 1))
    return first, second


def sobol_initializers(run):
    # Each lane starts at a multiple of ceil(95 / 32). Advance the sequence
    # incrementally so the oracle does not use the kernel's Gray-code skip.
    for bits, name in SOBOL_INIT.items():
        def words(values):
            return [v >> shift & 0xffffffff for v in values for shift in range(0, bits, 32)]
        inputs, states = [], []
        for table in sobol_directions(bits):
            inputs.extend(words(table))
            point = 0
            for index in range(94):
                if index:
                    point ^= table[(index & -index).bit_length()-1]
                if index % 3 == 0:
                    states.extend(words([index, point, 0, *table]))
        run(name, ["z", "x", 95], {"x": {"u32": inputs}}, states, block=[32, 1, 1], grid=[1, 1, 1])


def sobol_points(run):
    # Generate both dimensions directly from the Gray code of each point.
    first, second = sobol_directions(32)
    seq = []
    for directions in (first, second):
        for i in range(128):
            v = 0
            for j in range(7):
                if ((i ^ (i >> 1)) >> j) & 1:
                    v ^= directions[j]
            seq.append(v/2**32)
    run("_Z15sobolGPU_kerneljjPjPf", [128, 2, "x", "z"], {"x": {"u32": first+second}},
        seq, block=[32, 1, 1], grid=[1, 2, 1], fmt="f32")


def ray_angles(run):
    # Unit steps from (0, 0, 3) give distances 1..32. The sampled heights
    # produce both signs and exercise the reciprocal branch above slope 1.
    # The fixture ID includes binary64 JSON values. Darwin and glibc atan
    # differ by one ulp here even though their f32 results agree. Retain the
    # original H49a values. test_denoise recomputes all 32 f32s with atan2.
    slopes = [-0.5, -0.25, 0.125, 0.25, 0.5, 0.75, 1, 2]*4
    expected = [-0.46364760900080615, -0.24497866312686414, 0.12435499454676144,
                0.24497866312686414, 0.46364760900080615, 0.6435011087932844,
                0.7853981633974483, 1.1071487177940906]*4
    rgba = [c for i, v in enumerate([0]+slopes) for c in (3+i*v, 2, 4, 1)]
    ray = {"fields": [{"f32": v} for v in (0, 0, 3, 0, 32, 0)]+[{"u32": 32}, {"f32": 1/32}]}
    run("_Z20computeAngles_kernel3RayPfy", [ray, "z", "x"],
        {"x": {"texture": {"shape": [33, 1], "rgba_f32": rgba}}},
        expected, block=[32, 1, 1], grid=[1, 1, 1], fmt="f32")


def output_masks(run):
    # A partial final block, with ties exactly at previous visibility peaks.
    angles = [(7*i % 13)-6 for i in range(61)]
    peaks = [max(angles[:i+1]) for i in range(len(angles))]
    flags = bytes(int(a == b) for a, b in zip(angles, peaks, strict=True))
    run("_Z26computeVisibilities_kernelPKfS0_iPh", ["x", "y", 61, "z"],
        {"x": {"f32": angles}, "y": {"f32": peaks}},
        list(struct.unpack("<16I", flags+b"\xbe\xad\xde")), block=[32, 1, 1], grid=[2, 1, 1])

    # The PTX writes a single error flag. Exactly one lane is out of tolerance.
    reference = [-(i+1)**2 for i in range(61)]
    measured = reference.copy()
    measured[18] += 0.125
    measured[45] *= 2
    arrays = {"fields": [{"buf": "x"}, {"buf": "x"}, {"buf": "y"}, {"u32": 61}, {"u32": 0}, {"u64": 0}, {"u64": 0}]}
    run("_Z11validateGPUPf15negSquareArraysPb", ["x", arrays, "z"],
        {"x": {"f32": measured}, "y": {"f32": reference}, "z": {"u32": [0xaabbcc00]}},
        [0xaabbcc01], block=[32, 1, 1], grid=[2, 1, 1])


def fft_padding(run):
    real = [i-31.5 for i in range(64)]
    spectrum = [v for i, x in enumerate(real) for v in (x, 200+i)]
    run("_Z21updateHeightmapKernelPfP6float2j", ["z", "x", 8], {"x": {"f32": spectrum}},
        [x*(-1)**(i%8+i//8) for i, x in enumerate(real)],
        block=[8, 4, 1], grid=[1, 2, 1], fmt="f32")

    def source(n):
        values = [i-9.5 for i in range(n)]
        texture = {"shape": [n], "rgba_f32": [c for v in values for c in (v, 3, 5, 1)]}
        return values, {"x": {"f32": values}, "t": {"texture": texture}}

    # Center the 5x3 kernel at the FFT origin. Unwritten cells remain zero.
    kernel, buffers = source(15)
    shifted = [0]*64
    for i, value in enumerate(kernel):
        shifted[((i//5-1) % 8)*8+(i%5-2) % 8] = value
    buffers["z"] = {"zeros": 256}
    run("_Z16padKernel_kernelPfS_iiiiiiy", ["z", "x", 8, 8, 3, 5, 1, 2, "t"],
        buffers, shifted, block=[8, 4, 1], grid=[1, 1, 1], fmt="f32")

    data, buffers = source(25)
    rows = (0, 1, 2, 3, 4, 4, 0, 0)
    cols = (0, 1, 2, 3, 4, 4, 4, 0)
    run("_Z27padDataClampToBorder_kernelPfS_iiiiiiiiy",
        ["z", "x", 8, 8, 5, 5, 3, 5, 1, 2, "t"], buffers,
        [data[y*5+x] for y in rows for x in cols], block=[8, 4, 1], grid=[1, 2, 1], fmt="f32")


SHARED_CALLBACK = "_Z11SobelSharedP6uchar4tssssfiPFhhfEy"


def shared_callback(run):
    # Every active lane writes blockFunction, so launch exactly one.
    # The upper row is clamped. A zeroed third shared row supplies the
    # lower neighbor, matching the all-black second row in the texture.
    pixels = [36, 129, 210, 90]
    data = {"texture": {"shape": [4, 2], "rgba_u32": [c for v in pixels+[0]*4 for c in (v, 3, 5, 1)]}}
    box = [2*sum(pixels[min(3, max(0, i+j))] for j in (-1, 0, 1))//9 for i in range(4)]
    dims = [{"u16": n} for n in (4, 1, 12, 4, 2)]
    run(SHARED_CALLBACK, ["z", *dims, {"f32": 1}, 1, {"u64": 0}, "x"],
        {"x": data}, [int.from_bytes(bytes(box), "little")], block=[1, 1, 1], grid=[1, 1, 1],
        shared=36, zero_shared=True, module_globals=callback_table(),
        check_globals={"blockFunction": {"u32": [2, 0]}})


SOBEL_CALLBACK = "_Z8SobelTexPhjiifiPFhhfEy"


def callback_table():
    # PTX function IDs 1 and 2 select Sobel and box. Point ID 3 thresholds.
    return {"blockFunction_table": {"u32": [1, 0, 2, 0]}}


def sobel(run, *, callback=False):
    width, height = 32, 4
    pixels = [(x, y) for y in range(height) for x in range(width)]
    values = [(x*x+17*y+9*x*y+51*(x >= 15)) % 256 for x, y in pixels]
    tex = {"texture": {"shape": [width, height], "rgba_u32": [c for v in values for c in (v, 3, 5, 1)]}}

    def point(x, y):
        return values[min(height-1, max(y, 0))*width+min(width-1, max(x, 0))]

    def edge(x, y):
        dx = sum((point(x+1, y+j)-point(x-1, y+j))*(2-abs(j)) for j in (-1, 0, 1))
        dy = sum((point(x+j, y+1)-point(x+j, y-1))*(2-abs(j)) for j in (-1, 0, 1))
        return min(255, (abs(dx)+abs(dy))//2)

    if callback:
        threshold = bytes(255 if edge(x, y) > 150 else 0 for x, y in pixels)
        run(SOBEL_CALLBACK, ["z", width, width, height, {"f32": 0.5}, 0, {"u64": 3}, "x"],
            {"x": tex}, list(struct.unpack("<32I", threshold)), block=[32, 1, 1], grid=[4, 1, 1],
            module_globals=callback_table())
        return
    output = list(struct.unpack("<32I", bytes(edge(x, y) for x, y in pixels)))
    run("_Z8SobelTexPhjiify", ["z", width, width, height, {"f32": 0.5}, "x"],
        {"x": tex}, output, block=[32, 1, 1], grid=[4, 1, 1])
    dims = [{"u16": n} for n in (width, 8, 40, width, height)]
    run("_Z11SobelSharedP6uchar4tssssfy", ["z", *dims, {"f32": 0.5}, "x"],
        {"x": tex}, output, block=[16, 2, 1], grid=[1, 2, 1], shared=160)


def surface_images(run):
    # The descriptor prefix is read-only. Write the full byte payload after it.
    for write in (True, False):
        name = "_Z18surfaceWriteKernelPfiiy" if write else "_Z15flipSurfaceBitsyii"
        width = 16 if write else 4
        data = [13+i for i in range(width*2)]
        bufs = {"z": {"surface": {"shape": [width, 2], "bytes": data}}}
        if write:
            output = list(range(101, 109))
            bufs["x"] = {"u32": output}
            params = ["x", 4, 2, "z"]
        else:
            output = list(struct.unpack("<II", bytes(255-x for x in data)))
            params = ["z", 4, 2]
        run(name, params, bufs, [width, 2, 1, 0x4b530001, *output], block=[4, 2, 1])


def complex_product(run):
    a = [complex(i+1, 2-i) for i in range(32)]
    b = [complex(3, 5+i) for i in range(32)]

    def pairs(xs):
        return [v for x in xs for v in (x.real, x.imag)]

    run("_Z27modulateAndNormalize_kernelP6float2S0_if", ["z", "x", 32, {"f32": 0.25}],
        {"x": {"f32": pairs(a)}, "z": {"f32": pairs(b)}},
        pairs(x*y/4 for x, y in zip(a, b, strict=True)), block=[32, 1, 1], fmt="f32")


def large_parameters(run):
    # The default entry sums an additional 6,976 zero-initialized constant words.
    for name, count in (("_Z13kernelDefault7param_tPi", 1024),
                        ("_Z16kernelLargeParam13param_large_tPi", 8000)):
        values = [(i*157+37) % 8191 for i in range(count)]
        payload = list(struct.pack(f"<{count}I", *values))
        run(name, [{"bytes": payload}, "z"], {}, [sum(values)],
            block=[1, 1, 1], grid=[1, 1, 1])


def find_name(stage, wide):
    """The final pass takes partial tuples even for the 64-bit index policy."""
    index = "y" if wide else "j"
    op = "18DeviceReduceKernel" if stage == "grid" else "28DeviceReduceSingleTileKernel"
    prefix = (CUB+"6reduce"+op+"INS2_10policy_hubIN4cuda3std3__45tupleIJblEEE"+index+
              "N6thrust23THRUST_300102_SM_890_NS8cuda_cub9__find_if7functorIS9_EEE10Policy1000E")
    iterator = ("NSB_12zip_iteratorINS8_IJNSD_26transform_input_iterator_tIbNSB_10device_ptrIjEE"
                "18IsGreaterEqualThanIjEEENSB_17counting_iteratorIlNSB_11use_defaultESQ_SQ_NSB_"
                "18compile_time_valueILi1EEEEEEEEEE")
    if stage == "grid":
        return prefix+iterator+index+"SF_S9_NS7_8identityEEEvT0_PT3_T1_NS0_13GridEvenShareIS10_EET2_T4_"
    inputs = iterator+"PS9_"+index if stage == "single" else "PS9_SI_i"
    return prefix+inputs+"SF_S9_S9_NS7_8identityEEEvT0_T1_T2_T3_T4_T6_"


def find_reductions(run):
    # Later matches occupy lower lane numbers. Reducing the tuple must choose
    # the earliest matching index even when its high word carries.
    count, first, threshold = 511, 0xffffff80, 94
    data = [threshold if i in (233, 277, 409) else i % threshold for i in range(count)]
    flags = [int(x >= threshold) for x in data]
    index = first+flags.index(1)
    result = [0xdeadbe01, 0xdeadbeef, index & 0xffffffff, index >> 32]
    partials = [x for i, flag in enumerate(flags)
                for x in (flag, 0, (first+i) & 0xffffffff, (first+i) >> 32)]
    iterator = {"fields": [{"buf": "x"}, {"u32": threshold}, {"u32": 0}, {"u64": first}]}
    seed = {"fields": [{"u64": 0}, {"u64": first+count}]}
    for wide in (False, True):
        size = {"u64" if wide else "u32": count}
        # GridEvenShare carries the end offset and grid size for a single CTA.
        share = [0]*(18 if wide else 10)
        share[8 if wide else 5] = count
        share[10 if wide else 6] = 1
        grid = {"fields": [{"u32": value} for value in share]}
        for stage, source, args in (
            ("single", data, [iterator, "z", size, {"u8": 0}, seed, {"u8": 0}]),
            ("final", partials, ["x", "z", count, {"u8": 0}, seed, {"u8": 0}]),
            ("grid", data, [iterator, "z", size, grid, {"u8": 0}, {"u8": 0}]),
        ):
            run(find_name(stage, wide), args, {"x": {"u32": source}}, result,
                block=[256, 1, 1], grid=[1, 1, 1])


def partition_name(wide):
    return (CUB+"10merge_sort30DeviceMergeSortPartitionKernelIN6thrust23THRUST_300102_SM_890_NS"
            "12zip_iteratorIN4cuda3std3__45tupleIJNS5_10device_ptrIjEESC_EEEEE"+("m" if wide else "j")+
            "NS9_4lessINSA_IJjjEEEEESG_EEvbT_PT2_T0_SL_PSL_T1_SL_i")


def merge_partitions(run):
    # Four tiles on the left, three on the right, with a partial final tile.
    items = [(i % 11, 31*i % 37) for i in range(110)]
    halves = sorted(items[:64])+sorted(items[64:])
    order = sorted(range(len(halves)), key=halves.__getitem__)
    left_counts = [sum(i < 64 for i in order[:j*16]) for j in range(8)]
    inputs = {"x": {"u32": [a for a, _ in halves]}, "y": {"u32": [b for _, b in halves]}}
    keys = {"fields": [{"buf": "x"}, {"buf": "y"}]}
    for wide in (False, True):
        kind = "u64" if wide else "u32"
        args = [{"u8": 1}, keys, {"u64": 0}, {kind: len(items)}, {kind: 8},
                "z", {"u8": 0}, {kind: 8}, 16]
        result = [v for i in left_counts for v in (i, 0)] if wide else left_counts
        run(partition_name(wide), args, inputs, result, block=[32, 1, 1], grid=[1, 1, 1])


def merge_name(merge, wide):
    kernel = "26DeviceMergeSortMergeKernel" if merge else "30DeviceMergeSortBlockSortKernel"
    args = "T2_T3_T4_PT6_PT7_T5_PSQ_SQ_" if merge else "T0_T1_T2_T3_T4_PT6_PT7_T5_"
    return (CUB+"10merge_sort"+kernel+"INS2_10policy_hubIN6thrust23THRUST_300102_SM_890_NS"
            "12zip_iteratorIN4cuda3std3__45tupleIJNS6_10device_ptrIjEESD_EEEEEE9Policy600ESF_"
            "PNS0_8NullTypeESF_SJ_"+("m" if wide else "j")+
            "NSA_4lessINSB_IJjjEEEEESL_SI_NS2_11VSMemHelperEEEvb"+args+"NS1_7vsmem_tE")


def merge_tiles(run):
    """Sort one complete tile or merge two sorted runs of pairs across two CTAs."""
    tile = 2048
    keys = {"fields": [{"buf": "x"}, {"buf": "y"}]}
    null = {"u64": 0}
    for merge in (False, True):
        blocks = 2 if merge else 1
        items = [(i*37 % 509, (i*7+1)*0x103005 & 0xffffffff) for i in range(tile*blocks)]
        if merge:
            items = sorted(items[:tile])+sorted(items[tile:])
            order = sorted(range(len(items)), key=items.__getitem__)
            cuts = [0, sum(i < tile for i in order[:tile]), tile]
        result = [word for pair in sorted(items) for word in pair]
        for wide in (False, True):
            inputs = {"x": {"u32": [a for a, _ in items]}, "y": {"u32": [b for _, b in items]}}
            kind = "u64" if wide else "u32"
            args = [{"u8": int(merge)}, keys, null]
            if not merge:
                args.extend([{"fields": [null, null]}, null])
            args.extend([{kind: len(items)}, "z", null, {"u8": 0}])
            if merge:
                inputs["p"] = {"u32": [v for i in cuts for v in (i, 0)] if wide else cuts}
                args.extend(["p", {kind: blocks}])
            args.append({"fields": [null]})
            # The merge prefetches one pair beyond the populated shared tile.
            run(merge_name(merge, wide), args, inputs, result, block=[256, 1, 1],
                grid=[blocks, 1, 1], zero_shared=merge)


def histogram_name(policy):
    pointer = "SB" if "NullType" in policy else "SA"
    return (CUB+"10radix_sort30DeviceRadixSortHistogramKernelINS1_5radix10policy_hubI"+
            policy+"yE10Policy1000ELNS0_9SortOrderE0E"+policy[0]+
            "yNS1_21identity_decomposer_tEEEvPT2_PKT1_"+pointer+"_iiT3_")


def radix_histograms(run, *, spread=False):
    """Four digit histograms. Each global bin accumulates into a 64-bit seed."""
    for stem, policies in ((RADIX_STEM, RADIX_POLICIES), (TREE_STEM, ("jj",))):
        for policy in policies:
            # One complete 2,048-key tile. In the hardware cases only thread
            # five drains nonempty bins (5 and 133) for each byte position.
            count = 2048
            if spread:
                keys = [((i*0x857347) & 0xffffffff) for i in range(count)]
                if policy[0] == "f":
                    keys = [struct.unpack("<I", struct.pack("<f", i-1024))[0] for i in range(count)]
            else:
                digits = [sum((5+128*int(i % (j+3) == 0)) << (8*j) for j in range(4))
                          for i in range(count)]
                keys = [d ^ (0x80000000 if d >> 31 else 0xffffffff) for d in digits] if policy[0] == "f" else digits
            bins = [0xffffff00]*1024
            for key in keys:
                if policy[0] == "f":
                    key ^= 0xffffffff if key >> 31 else 0x80000000
                for j, digit in enumerate(key.to_bytes(4, "little")):
                    bins[256*j+digit] += 1
            result = [v for b in bins for v in (b & 0xffffffff, b >> 32)]
            run(histogram_name(policy), ["z", "x", {"u64": count}, 0, 32, {"u8": 0}],
                {"x": {"u32": keys}, "z": {"u32": [0xffffff00, 0]*1024}}, result,
                block=[128, 1, 1], grid=[1, 1, 1], file=f"cuda-samples_cpp_{stem}.ptx")


UNIQUE_SWEEP = CUB+(
    "13unique_by_key28DeviceUniqueByKeySweepKernelINS2_10policy_hubIjiE10Policy1000EN6thrust2"
    "3THRUST_300102_SM_890_NS10device_ptrIjEENS8_17counting_iteratorIiNS8_11use_defaultESC_SC"
    "_NS8_18compile_time_valueILi1EEEEENS8_16discard_iteratorISC_EESA_P{}NS0_13ScanTileStateI"
    "{}Lb1EEEN4cuda3std3__48equal_toIjEE{}NS2_11VSMemHelperEEEvT0_T1_T2_T3_T4_T5_T6_T7_iNS1_7"
    "vsmem_tE"
)
SEGMENTED_SWEEP = CUB+(
    "11scan_by_key21DeviceScanByKeyKernelINS2_10policy_hubIPjN4cuda3std3__45tupleIJfjEEESA_NS"
    "6_3__47minimumISA_EEE10Policy1000ES5_N6thrust23THRUST_300102_SM_890_NS12zip_iteratorINS9"
    "_IJNSH_10device_ptrIfEENSJ_IjEEEEEEESN_NS0_24ReduceByKeyScanTileStateISA_iLb0EEENS8_13gr"
    "eater_equalIjEESD_NS0_8NullTypeE{}SA_jEEvT0_PT9_T1_T2_T3_iT4_T5_T6_T7_"
)
SELECT_SWEEP = CUB+(
    "6select23DeviceSelectSweepKernelINS2_10policy_hubIjjiLb0ELNS0_10SelectImplE0EE10Policy10"
    "00EN6thrust23THRUST_300102_SM_890_NS17counting_iteratorIjNS9_11use_defaultESB_SB_NS9_18c"
    "ompile_time_valueILi1EEEEENS9_10device_ptrIjEESG_PlNS0_13ScanTileStateIiLb1EEEN4cuda3std"
    "3__48identityENS0_8NullTypeEiNS2_19streaming_context_tIlLb1EEELS5_0EEEvT0_T1_T2_T3_T4_T5"
    "_T6_T7_iT8_NS1_7vsmem_tE"
)


def tree_sweeps(run):
    """Single-CTA sweeps. The lookback state must remain untouched."""
    null = {"u64": 0}
    empty = {"u8": 0}

    def fields(*args):
        return {"fields": [{"buf": item} if isinstance(item, str) else item for item in args]}

    for wide in (False, True):
        size = "u64" if wide else "u32"
        index = "m" if wide else "j"
        value = "y" if wide else "j"
        # Seven inactive items in a 704-item tile. The counting iterator
        # starts at 17, so an output index of zero is never a valid result.
        keys = [(i//(3+(i//24) % 2)) % 13 for i in range(697)]
        positions = [i+17 for i, key in enumerate(keys) if i == 0 or key != keys[i-1]]
        count = [len(positions), 0] if wide else [len(positions)]
        state = [0]*(128 if wide else 64)+([99, 0, 0, 0] if wide else [99, 0])
        args = [fields("x"), 17, fields(null, null), fields("z"), "count", fields("state"),
                empty, {size: len(keys)}, 1, fields(null)]
        run(UNIQUE_SWEEP.format(index, value, value), args,
            {"x": {"u32": keys}, "count": {"zeros": 4*len(count)}, "state": {"u32": state}},
            positions, block=[64, 1, 1], grid=[1, 1, 1], check_buffers={"count": {"u32": count}})

        # Lexicographic prefix minima reset at each change of key.
        keys = [i//37 for i in range(2304)]
        costs = [(i*7+1) % 11 for i in range(len(keys))]
        ids = [(i*3 % 11)*len(keys)+i for i in range(len(keys))]
        result = []
        for i, key in enumerate(keys):
            pair = costs[i], ids[i]
            result.append(pair if not i or key != keys[i-1] else min(pair, result[-1]))
        args = ["keys", "prev", fields("x", "y"), fields("z", "w"),
                fields("state", null, null), 0, empty, empty, empty, {size: len(keys)}]
        run(SEGMENTED_SWEEP.format(index), args,
            {"keys": {"u32": keys}, "prev": {"u32": [0]}, "state": {"u32": [0]*32+[99]},
             "x": {"f32": costs}, "y": {"u32": ids}, "w": {"u32_fill": [0xdeadbeef, len(keys)]}},
            [a for a, _ in result], fmt="f32", block=[256, 1, 1], grid=[1, 1, 1],
            check_buffers={"w": {"u32": [b for _, b in result]}})

    select_flags(run, 1280)


def select_flags(run, count):
    def pointer(name):
        return {"fields": [{"buf": name}]}

    empty = {"u8": 0}
    # The first and last streaming flags share the low two bytes.
    flags = [int(i % 7 in (0, 1, 4)) for i in range(count)]
    positions = [i+17 for i, flag in enumerate(flags) if flag]
    context = {"fields": [{"u64": 257}]+[{"u64": 0}]*4}
    args = [17, pointer("x"), pointer("z"), "count", pointer("state"),
            empty, empty, count, 1, context, {"fields": [{"u64": 0}]}]
    run(SELECT_SWEEP, args,
        {"x": {"u32": flags}, "count": {"zeros": 8}, "state": {"u32": [0]*64+[99, 0]}},
        positions, block=[128, 1, 1], grid=[1, 1, 1], check_buffers={"count": {"u32": [len(positions), 0]}})


def onesweep_name(policy):
    key, value = policy[0], policy[1:]
    bare = value == "NS0_8NullTypeE"
    types = key+("S6_" if bare else value)
    pointers = "SC_PT3_PKSD_PT1_PKSH_PT2_PKSL" if bare else "SB_PT3_PKSC_PT1_PKSG_PT2_PKSK"
    return (CUB+"10radix_sort29DeviceRadixSortOnesweepKernelINS1_5radix10policy_hubI"
            f"{policy}yE10Policy1000ELNS0_9SortOrderE0E{types}yiiNS1_21identity_decomposer_t"
            f"EEEvPT5_{pointers}_T4_iiT6_")


def radix_sweeps(run, *, paired=True):
    """One full tile per launch. Check all writes, including the publication state."""
    for stem, policies in ((RADIX_STEM, RADIX_POLICIES), (TREE_STEM, ("jj",))):
        for policy in policies:
            if (len(policy) == 2) != paired:
                continue
            n = 6528 if paired else 8064
            floating = policy[0] == "f"
            keys = [(i*53+7) % 113-(50 if floating else 0) for i in range(n)]
            shift = 24 if floating else 0
            if floating:
                keys = [struct.unpack("<I", struct.pack("<f", k))[0] for k in keys]
                digits = [(k ^ (0xffffffff if k >> 31 else 0x80000000)) >> shift for k in keys]
            else:
                digits = [k & 255 for k in keys]
            order = sorted(range(n), key=digits.__getitem__)
            bins = [0]*256
            for digit in digits:
                bins[digit] += 1
            offsets = [word for j in range(256) for word in (sum(bins[:j]), 0)]
            args = ["look", "counter", {"u64": 0}, "offsets", "z", "x"]
            buffers = {"look": {"zeros": 1024}, "counter": {"zeros": 4},
                       "offsets": {"u32": offsets}, "x": {"u32": keys}}
            checks = {"look": {"u32": [0x80000000+count for count in bins]}, "counter": {"u32": [1]}}
            if paired:
                args.extend(["w", "y"])
                buffers.update(w={"u32_fill": [0xdeadbeef, n]}, y={"u32_lin": [100, 1, n]})
                checks["w"] = {"u32": [100+i for i in order]}
            else:
                args.extend([{"u64": 0}, {"u64": 0}])
            args.extend([n, shift, 8, {"u8": 0}])
            run(onesweep_name(policy), args, buffers, [keys[i] for i in order],
                block=[384, 1, 1], grid=[1, 1, 1], check_buffers=checks,
                file=f"cuda-samples_cpp_{stem}.ptx")


PI_STEM = "2_Concepts_and_Techniques_MC_EstimatePi{}_src_piestimator"


def pi_counts(run):
    # Three grid-stride iterations. Integer squared distances are an
    # independent oracle for the exactly representable binary fractions.
    count = 384
    x = [(7*i+i//17+3) % 32 for i in range(count)]
    y = [(13*i+i//7) % 32 for i in range(count)]
    hits = [0, 0]
    for i, (a, b) in enumerate(zip(x, y)):
        hits[i//64 % 2] += int(a*a+b*b < 32*32)
    coords = [v/32 for v in x+y]
    doubles = words(struct.pack(f"<{len(coords)}d", *coords))
    for variant in "PQ":
        for kind, data in (("f", {"f32": coords}), ("d", {"u32": doubles})):
            run(f"_Z12computeValueI{kind}EvPjPKT_j", ["z", "x", count], {"x": data}, hits,
                file=f"cuda-samples_cpp_{PI_STEM.format(variant)}.ptx",
                block=[64, 1, 1], grid=[2, 1, 1], shared=256)


def box_filters(run):
    """Check each radius-one sliding sum against independently clamped neighborhoods."""
    n = 32
    pixels = [(7*x + 11*y + x*y) % 17 for y in range(n) for x in range(n)]
    # Multiples of three give exactly representable FP32 means.
    values = [3*(v-8) for v in pixels]
    dims = [n, n, 1]
    tex = {"texture": {"shape": [n, n], "rgba_f32": [v for x in values for v in (x, 1, 2, 3)]}}
    for axis, step in (("x", 1), ("y", n)):
        def window(i):
            return [i+step*d if 0 <= i//step%n+d < n else i for d in (-1, 0, 1)]

        expected = [sum(values[j] for j in window(i))//3 for i in range(n*n)]
        run(f"_Z20d_boxfilter_{axis}_globalPfS_iii", ["x", "z", *dims], {"x": {"f32": values}},
            expected, fmt="f32", block=[n, 1, 1])
        run(f"_Z17d_boxfilter_{axis}_texPfiiiy", ["z", *dims, "x"], {"x": tex},
            expected, fmt="f32", block=[n, 1, 1])

        # The horizontal kernel samples normalized floats. The vertical one
        # unpacks bytes. Use distinct binary planes so byte normalization is exact.
        if axis == "x":
            rgba = [[(x+c*5) % 16 for c in range(4)] for x in pixels]
            source = {"texture": {"shape": [n, n], "rgba_f32": [v/16 for p in rgba for v in p]}}
            args = ["z", *dims, "x"]
            name = "_Z18d_boxfilter_rgba_xPjiiiy"
        else:
            rgba = [[16*((x >> c) & 1) for c in range(4)] for x in pixels]
            source = {"u32": [sum((255*v//16) << (8*c) for c, v in enumerate(p)) for p in rgba]}
            args = ["x", "z", *dims]
            name = "_Z18d_boxfilter_rgba_yPjS_iii"
        packed = [sum((sum(rgba[j][c] for j in window(i))*255//48) << (8*c)
                      for c in range(4)) for i in range(n*n)]
        run(name, args, {"x": source}, packed, block=[n, 1, 1])


MANDELBROT = {
    "f32": "_Z11Mandelbrot0IfEvP6uchar4iiiT_S2_S2_S2_S2_S0_iiiib",
    "ds": "_Z13MandelbrotDS0P6uchar4iiifffffffS_iiiib",
    "f64": "_Z11Mandelbrot0IdEvP6uchar4iiiT_S2_S2_S2_S2_S0_iiiib",
}


MANDEL_REFINE = {kind: name.replace("0I", "1I").replace("DS0", "DS1")
                 for kind, name in MANDELBROT.items()}


def mandelbrot(run, *, refine=False):
    """Render a tile crossing the boundary with all three coordinate formats."""
    width, height, limit = 8, 4, 40
    base_x, base_y, zoom = -2.125, -0.875, 0.5
    palette = [11, 23, 37]

    def pixel(x, y):
        c = complex(base_x+x*zoom, base_y+y*zoom)
        z = 0j
        # The sample tests the initial zero and adds a palette offset of 3.
        for n in range(1, limit-1):
            z = z*z+c
            if abs(z) > 2:
                return sum(((n+1+3)*v % 256) << (8*i) for i, v in enumerate(palette))
        return 0

    expected = [pixel(x, y) for y in range(height) for x in range(width)]
    bufs = {}
    if refine:
        # A vertical edge after 31 samples. Each update changes a channel
        # by at most eight, below the edge detector's strict >10 threshold.
        # Distinct alpha bytes must survive both partial RGB stores.
        old = [(0x000402 if i % width < 4 else 0xfffcfa) | (i << 24) for i in range(width*height)]
        bufs["z"] = {"u32": old}

        def blend(i, color):
            if i % width not in (3, 4):
                return old[i]
            return (old[i] & 0xff000000) | sum(
                ((31*((old[i] >> j) & 255)+((color >> j) & 255)+16)//32) << j for j in (0, 8, 16))

        expected = [blend(i, color) for i, color in enumerate(expected)]
    for precision, name in (MANDEL_REFINE if refine else MANDELBROT).items():
        coords = [base_x, base_y, 0, 0, zoom]
        if precision == "ds":
            # The double-single offsets are split into high and low FP32 words.
            coords = [base_x, 0, base_y, 0, 0, 0, zoom]
        params = [{"u64": int.from_bytes(struct.pack("<d", v), "little")} if precision == "f64"
                  else {"f32": v} for v in coords]
        run(name, ["z", width, height, limit, *params, int.from_bytes(bytes(palette), "little"),
                   31 if refine else 0, 3, 1, 1, {"u8": 0}], bufs, expected,
            block=[width, height, 1], grid=[1, 1, 1])
