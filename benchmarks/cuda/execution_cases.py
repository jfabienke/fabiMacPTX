"""Offline CUDA execution cases with independently computed output buffers."""
import struct


def workload(directory, index, evaluate):
    """Use a named check so every other buffer and its padding must be preserved."""
    def run(name, params, bufs, expected, *, block, grid=(1, 1, 1), shared=0,
            fmt="u32", file=None):
        path = directory / (file or index[name])
        args = [{"buf": p} if isinstance(p, str) else {"u32": p}
                if isinstance(p, int) else p for p in params]
        buffers = dict(bufs)
        buffers.setdefault("z", {"u32_fill": [0xdeadbeef, len(expected)]})
        evaluate(path, name, dict(grid=grid, block=block, dynamic_shared=shared,
                                  params=args, bufs=buffers,
                                  check={"buf": "z", fmt: expected, "max_ulp": 0}))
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
    for bits, name in [(32, "_Z12computeValueIf18curandStateSobol32EvPjPT0_j"),
                       (64, "_Z12computeValueId18curandStateSobol64EvPjPT0_j")]:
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
        {"z": {"u32": data[:64]}}, partial[1:65], block=[64, 1, 1], shared=8)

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
